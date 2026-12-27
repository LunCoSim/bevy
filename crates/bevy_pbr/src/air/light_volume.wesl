import bevy_render::view::View;
import package::air::light::{air_phases, air_step};
import package::air::path::{Air, air_height, air_span, mean_exponential};
import package::air::volume::{air_layers, distance_of_layer};

// The light in the air before a surface, for each direction of a camera and each distance.
//
// A texel has the mean luminance of the air over its ray: the light that the air adds over the
// distance, divided by the part of the light that it takes away there. This mean changes little
// from texel to texel even where the light itself does, at the horizon and in low, thick air, so a
// small volume is enough. `haze.wesl` computes the exact part for each fragment.

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> air: Air;
@group(0) @binding(2) var air_light: texture_storage_3d<rgba16float, write>;

// The largest number of a half float is 65504.
const BRIGHTEST = 6.0e4;

@compute
@workgroup_size(8, 8, 1)
fn light_volume(@builtin(global_invocation_id) texel: vec3<u32>) {
    let size = textureDimensions(air_light);
    if any(texel.xy >= size.xy) { return; }

    // In the space of the view, where the near plane has the full precision of single floats
    let across = (vec2<f32>(texel.xy) + 0.5) / vec2<f32>(size.xy) * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = view.view_from_clip * vec4(across, 1.0, 1.0);
    let orthographic = view.clip_from_view[3].w == 1.0;
    let in_view = select(vec4(near.xyz / near.w, 0.0), vec4(0.0, 0.0, -1.0, 0.0), orthographic);
    let start = select(vec4(0.0, 0.0, 0.0, 1.0), vec4(near.xy / near.w, 0.0, 1.0), orthographic);
    let direction = normalize((view.world_from_view * in_view).xyz);
    let origin = (view.world_from_view * start).xyz;

    let layers = air_layers(air, air_height(air, view.world_position));
    let span = air_span(air, origin, direction, 1.0e9, 1u);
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
            light += exp(-depth) * (step.scattered + step.sunlit);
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
