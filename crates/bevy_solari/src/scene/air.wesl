import bevy_pbr::air::light::{air_phases, air_step};
import bevy_pbr::air::path::{air_depth_along, air_height, air_span, air_step_end};
import bevy_pbr::render::utils::rand_f;
import package::scene::bindings::air;

// The air of the scene for the rays of the path tracer. The model is in `bevy_pbr::air`.

const AIR_STEPS = 8u;

/// What the air does to the light along a ray.
struct AirSegment {
    /// The part that passes the whole length
    transmittance: vec3<f32>,
    /// Light of the sky and the ground that the air scatters toward the origin, in cd/m2
    scattered: vec3<f32>,
    /// Light of the Sun that it does, if the Sun shines on the point at `sunlit_distance`. The point
    /// is chosen by its part of the light, so this is the light of the whole length
    sunlit: vec3<f32>,
    sunlit_distance: f32,
}

fn has_air() -> bool {
    return air.top_height > 0.0;
}

/// The part of the light that the air lets through over `distance` metres from `origin`.
fn air_transmittance(origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> vec3<f32> {
    return exp(-air_depth_along(air, origin, direction, distance, AIR_STEPS));
}

/// The light that the air dims and adds over `distance` metres from `origin`.
fn sample_air(origin: vec3<f32>, direction: vec3<f32>, distance: f32, rng: ptr<function, u32>) -> AirSegment {
    var segment = AirSegment(vec3(1.0), vec3(0.0), vec3(0.0), 0.0);
    let span = air_span(air, origin, direction, distance, AIR_STEPS);
    let phases = air_phases(air, direction);

    // One step is kept, with a chance equal to its part of the sunlight so far
    var sunlight = 0.0;
    var chosen_light = vec3(0.0);
    var chosen_step = vec2(0.0);

    var previous = span.start;
    var previous_height = air_height(air, origin + previous * direction);
    for (var i = 0u; i < 2u * span.steps; i++) {
        let next = air_step_end(span, i);
        if !(next > previous) { continue; }
        let height = air_height(air, origin + next * direction);
        let step = air_step(air, origin, direction, phases, previous, next, previous_height, height);

        segment.scattered += segment.transmittance * step.scattered;
        let sunlit = segment.transmittance * step.sunlit;
        let weight = sunlit.x + sunlit.y + sunlit.z;
        if weight > 0.0 {
            sunlight += weight;
            if rand_f(rng) * sunlight <= weight {
                chosen_light = sunlit / weight;
                chosen_step = vec2(previous, next);
            }
        }

        segment.transmittance *= exp(-step.optical_depth);
        previous = next;
        previous_height = height;
    }
    segment.sunlit = chosen_light * sunlight;
    segment.sunlit_distance = mix(chosen_step.x, chosen_step.y, rand_f(rng));
    return segment;
}
