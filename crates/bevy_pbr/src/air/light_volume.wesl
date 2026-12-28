import bevy_render::view::View;
import package::air::light::{air_phases, air_step};
import package::air::path::{Air, air_height, air_span, mean_exponential};
import package::air::volume::{air_layers, distance_of_layer};
import package::render::mesh_view_types::{DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT, Lights};

// The light in the air before a surface, for each direction of a camera and each distance.
//
// A texel has the mean luminance of the air over its ray: the light that the air adds over the
// distance, divided by the part of the light that it takes away there. This mean changes little
// from texel to texel even where the light itself does, at the horizon and in low, thick air, so a
// small volume is enough. `haze.wesl` computes the exact part for each fragment.
//
// The scene throws its shadows into the air as far as the shadow map of the Sun goes. A texel is
// more than a degree wide, so only the shadows of large things have an edge.

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> air: Air;
@group(0) @binding(2) var air_light: texture_storage_3d<rgba16float, write>;

@group(0) @binding(3) var<uniform> lights: Lights;
@group(0) @binding(4) var sun_shadows: texture_depth_2d_array;
@group(0) @binding(5) var sun_shadow_sampler: sampler_comparison;

const NO_SUN: u32 = 0xFFFFFFFFu;
/// Rays of a texel that look for shadows, in a square, each at its own part of a layer.
const SHADOW_RAYS: u32 = 4u;
const SHADOW_RAY_PLACES = array<vec2<f32>, 4>(vec2(-0.25, -0.25), vec2(0.25, -0.25), vec2(-0.25, 0.25), vec2(0.25, 0.25));
const SHADOW_RAY_DEPTHS = array<f32, 4>(0.125, 0.625, 0.875, 0.375);

// The largest number of a half float is 65504.
const BRIGHTEST = 6.0e4;

struct ViewRay {
    origin: vec3<f32>,
    direction: vec3<f32>,
}

/// The ray through a place of the picture, from 0 to 1.
fn view_ray(place: vec2<f32>) -> ViewRay {
    // In the space of the view, where the near plane has the full precision of single floats
    let across = place * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = view.view_from_clip * vec4(across, 1.0, 1.0);
    let orthographic = view.clip_from_view[3].w == 1.0;
    let in_view = select(vec4(near.xyz / near.w, 0.0), vec4(0.0, 0.0, -1.0, 0.0), orthographic);
    let start = select(vec4(0.0, 0.0, 0.0, 1.0), vec4(near.xy / near.w, 0.0, 1.0), orthographic);
    return ViewRay((view.world_from_view * start).xyz, normalize((view.world_from_view * in_view).xyz));
}

/// The place in `lights` of the light that the air dims, if it has shadows.
fn shadowed_sun() -> u32 {
    for (var i = 0u; i < lights.n_directional_lights; i++) {
        let light = &lights.directional_lights[i];
        if (*light).color_outside_air.a > 0.0 && ((*light).flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u && (*light).num_cascades > 0u {
            return i;
        }
    }
    return NO_SUN;
}

/// The part of the Sun's light that nothing stops before `position`. It is 1 where the shadow map ends.
fn sun_shadow(sun: u32, position: vec3<f32>) -> f32 {
    let light = &lights.directional_lights[sun];
    let depth = dot(view.world_position - position, view.world_from_view[2].xyz);
    for (var i = 0u; i < (*light).num_cascades; i++) {
        let cascade = &(*light).cascades[i];
        if depth > (*cascade).far_bound { continue; }
        let at_clip = (*cascade).clip_from_world * vec4(position, 1.0);
        // A cascade may be smaller than its part of the view. The next one is larger
        if any(abs(at_clip.xy) > vec2(1.0)) || at_clip.z < 0.0 || at_clip.z > 1.0 { continue; }
        return textureSampleCompareLevel(
            sun_shadows,
            sun_shadow_sampler,
            at_clip.xy * vec2(0.5, -0.5) + 0.5,
            (*light).depth_texture_base_index + i,
            at_clip.z,
        );
    }
    return 1.0;
}

@compute
@workgroup_size(8, 8, 1)
fn light_volume(@builtin(global_invocation_id) texel: vec3<u32>) {
    let size = textureDimensions(air_light);
    if any(texel.xy >= size.xy) { return; }

    let center = vec2<f32>(texel.xy) + 0.5;
    let ray = view_ray(center / vec2<f32>(size.xy));
    let origin = ray.origin;
    let direction = ray.direction;

    let sun = shadowed_sun();
    var shadow_reach = 0.0;
    var shadow_rays: array<ViewRay, SHADOW_RAYS>;
    if sun != NO_SUN {
        let light = &lights.directional_lights[sun];
        // Along the view, and a ray is longer than its part along the view
        shadow_reach = (*light).cascades[(*light).num_cascades - 1u].far_bound / max(-dot(direction, view.world_from_view[2].xyz), 1.0e-3);
        for (var i = 0u; i < SHADOW_RAYS; i++) {
            shadow_rays[i] = view_ray((center + SHADOW_RAY_PLACES[i]) / vec2<f32>(size.xy));
        }
    }

    let layers = air_layers(air, air_height(air, view.world_position));
    let span = air_span(air, origin, direction, 1.0e9);
    // Rays past the air have no light and no weight, so that their neighbours keep theirs
    let weight = select(0.0, 1.0, span.end > span.start);
    let phases = air_phases(air, direction);

    var light = vec3(0.0);
    var depth = vec3(0.0);
    var previous = span.start;
    var previous_height = air_height(air, origin + previous * direction);
    for (var layer = 0u; layer < size.z; layer++) {
        let place = (f32(layer) + 0.5) / f32(size.z);
        let next = min(span.start + distance_of_layer(layers, place), span.end);
        if next > previous {
            let height = air_height(air, origin + next * direction);
            let step = air_step(air, origin, direction, phases, previous, next, previous_height, height);
            var sunlit = step.sunlit;
            if previous < shadow_reach {
                var lit = 0.0;
                for (var i = 0u; i < SHADOW_RAYS; i++) {
                    lit += sun_shadow(sun, shadow_rays[i].origin + mix(previous, next, SHADOW_RAY_DEPTHS[i]) * shadow_rays[i].direction);
                }
                sunlit *= lit / f32(SHADOW_RAYS);
            }
            light += exp(-depth) * (step.scattered + sunlit);
            depth += step.optical_depth;
            previous = next;
            previous_height = height;
        }
        // 1 - exp(-depth), exact for thin air too
        let taken = depth * mean_exponential(depth);
        let mean = light / max(taken, vec3(1.0e-20)) * view.exposure;
        textureStore(air_light, vec3(texel.xy, layer), vec4(min(mean, vec3(BRIGHTEST)) * weight, weight));
    }
}
