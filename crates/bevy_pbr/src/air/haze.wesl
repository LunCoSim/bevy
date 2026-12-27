import package::air::path::{air_depth_along, air_height, air_span, mean_exponential};
import package::air::volume::{air_layers, layer_of_distance};
import package::render::mesh_view_bindings::view;
@if(PLANET_AIR)
import package::render::mesh_view_bindings::{air_light, air_light_sampler, planet_air};

// The air between the camera and a surface, for the fragment shaders of the main pass.

// Steps to each side of the densest point of a ray. The transmittance is within 0.015 of the exact one.
const HAZE_STEPS = 4u;

/// A colour as the camera sees it through the air from `position` in the world. `cover` is the part of
/// what is behind that the colour takes the place of, if the colour is multiplied by it already, and
/// 1 if it is not. What is behind has the air before it already, and this gives only the part that
/// belongs to the colour: a light that covers nothing is dimmed and gets no light of the air.
///
/// The alpha stays as it is. A picture without air stays as it is.
fn through_air(color: vec4<f32>, position: vec3<f32>, cover: f32) -> vec4<f32> {
@if(!PLANET_AIR) return color;
@if(PLANET_AIR) {
    let orthographic = view.clip_from_view[3].w == 1.0;
    let to_surface = position - view.world_position;
    let forward = -view.world_from_view[2].xyz;
    let distance = select(length(to_surface), dot(to_surface, forward), orthographic);
    if !(distance > 0.0) { return color; }
    let direction = select(to_surface / distance, forward, orthographic);
    let origin = select(view.world_position, position - distance * forward, orthographic);

    let depth = air_depth_along(planet_air, origin, direction, distance, HAZE_STEPS);
    let taken = depth * mean_exponential(depth);

    let at_clip = view.clip_from_world * vec4(position, 1.0);
    let across = at_clip.xy / at_clip.w * vec2(0.5, -0.5) + 0.5;
    let layers = air_layers(planet_air, air_height(planet_air, view.world_position));
    let start = air_span(planet_air, origin, direction, distance, 1u).start;
    let light = textureSampleLevel(air_light, air_light_sampler, vec3(across, layer_of_distance(layers, distance - start)), 0.0);
    // Next to rays past the air the weight is less than 1
    let mean = light.rgb / max(light.a, 1.0e-3);
    return vec4(color.rgb * exp(-depth) + cover * mean * taken, color.a);
}
}

/// The same for a colour that is multiplied by its alpha: smoke with its alpha, a flame with 0.
fn premultiplied_through_air(color: vec4<f32>, position: vec3<f32>) -> vec4<f32> {
    return through_air(color, position, color.a);
}
