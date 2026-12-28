import package::air::path::{air_height, air_way, mean_exponential, sun_ray_to};
import package::air::volume::{air_layers, layer_of_distance};
import package::render::mesh_view_bindings::view;
@if(PLANET_AIR)
import package::render::mesh_view_bindings::{air_light, air_light_sampler, air_transmittance, planet_air};

// The air between the camera and a surface, for the fragment shaders of the main pass.

/// What the air between the camera and a point does.
struct AirBefore {
    /// The part of the light from there that passes
    transmittance: vec3<f32>,
    /// What the air adds, with the exposure of the camera
    light: vec3<f32>,
}

@if(PLANET_AIR)
fn air_before(position: vec3<f32>) -> AirBefore {
    let orthographic = view.clip_from_view[3].w == 1.0;
    let to_surface = position - view.world_position;
    let forward = -view.world_from_view[2].xyz;
    let distance = select(length(to_surface), dot(to_surface, forward), orthographic);
    if !(distance > 0.0) { return AirBefore(vec3(1.0), vec3(0.0)); }
    let direction = select(to_surface / distance, forward, orthographic);
    let origin = select(view.world_position, position - distance * forward, orthographic);

    let way = air_way(planet_air, origin, direction, distance);
    if !(way.length > 0.0) { return AirBefore(vec3(1.0), vec3(0.0)); }
    let depth = way.optical_depth;
    let taken = depth * mean_exponential(depth);

    let at_clip = view.clip_from_world * vec4(position, 1.0);
    let across = at_clip.xy / at_clip.w * vec2(0.5, -0.5) + 0.5;
    let layers = air_layers(planet_air, air_height(planet_air, view.world_position));
    let light = textureSampleLevel(air_light, air_light_sampler, vec3(across, layer_of_distance(layers, way.length)), 0.0);
    // Next to rays past the air the weight is less than 1
    return AirBefore(exp(-depth), light.rgb / max(light.a, 1.0e-3) * taken);
}

/// A colour as the camera sees it through the air from `position` in the world. `cover` is the part of
/// what is behind that the colour takes the place of, if the colour is multiplied by it already, and
/// 1 if it is not. What is behind has the air before it already, and this gives only the part that
/// belongs to the colour: a light that covers nothing is dimmed and gets no light of the air.
///
/// The alpha stays as it is. A picture without air stays as it is.
fn through_air(color: vec4<f32>, position: vec3<f32>, cover: f32) -> vec4<f32> {
@if(!PLANET_AIR) return color;
@if(PLANET_AIR) {
    let air = air_before(position);
    return vec4(color.rgb * air.transmittance + cover * air.light, color.a);
}
}

/// The inverse for a colour of the picture: what a surface at `position` gets of the light behind it,
/// before the air between the surface and the camera.
fn without_air(color: vec3<f32>, position: vec3<f32>) -> vec3<f32> {
@if(!PLANET_AIR) return color;
@if(PLANET_AIR) {
    let air = air_before(position);
    // The air before the surface goes over the result again, so an error of thick air stays small
    return max(color - air.light, vec3(0.0)) / max(air.transmittance, vec3(1.0e-3));
}
}

/// The part of the Sun's light outside the air that reaches `position`.
@if(PLANET_AIR)
fn sunlight_on(position: vec3<f32>) -> vec3<f32> {
    let ray = sun_ray_to(planet_air, position);
    let size = vec2<f32>(planet_air.transmittance_size);
    return ray.above * textureSampleLevel(air_transmittance, air_light_sampler, (saturate(ray.place) * (size - 1.0) + 0.5) / size, 0.0).rgb;
}

/// The same for a colour that is multiplied by its alpha: smoke with its alpha, a flame with 0.
fn premultiplied_through_air(color: vec4<f32>, position: vec3<f32>) -> vec4<f32> {
    return through_air(color, position, color.a);
}
