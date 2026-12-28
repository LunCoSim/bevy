import bevy_pbr::air::light::{air_phases, air_step};
import bevy_pbr::air::path::{AirSpan, air_depth_over, air_height, air_span};
import bevy_pbr::render::utils::rand_f;
import package::scene::bindings::air;

// The air of the scene for the rays of the path tracer. The model is in `bevy_pbr::air`.

// To each side of the densest point of a ray, shorter toward it
const AIR_STEPS = 8u;
// Over this length, in metres, the height of a straight ray bends by 8 cm, and one step is exact.
const AIR_ONE_STEP_LENGTH = 2000.0;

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
    let span = air_span(air, origin, direction, distance);
    if !(span.end > span.start) { return vec3(1.0); }
    return exp(-air_depth_over(air, origin, direction, span));
}

/// The end of step `i` of the `2 * steps`. Steps to a side without a length end where they start.
fn air_step_end(span: AirSpan, steps: u32, i: u32) -> f32 {
    if i < steps {
        let left = 1.0 - f32(i + 1u) / f32(steps);
        return span.densest - (span.densest - span.start) * left * left;
    }
    let part = f32(i + 1u - steps) / f32(steps);
    return span.densest + (span.end - span.densest) * part * part;
}

/// The light that the air dims and adds over `distance` metres from `origin`.
fn sample_air(origin: vec3<f32>, direction: vec3<f32>, distance: f32, rng: ptr<function, u32>) -> AirSegment {
    var segment = AirSegment(vec3(1.0), vec3(0.0), vec3(0.0), 0.0);
    let span = air_span(air, origin, direction, distance);
    let steps = select(AIR_STEPS, 1u, span.end - span.start < AIR_ONE_STEP_LENGTH);
    let phases = air_phases(air, direction);

    // One step is kept, with a chance equal to its part of the sunlight so far
    var sunlight = 0.0;
    var chosen_light = vec3(0.0);
    var chosen_step = vec2(0.0);

    var previous = span.start;
    var previous_height = air_height(air, origin + previous * direction);
    for (var i = 0u; i < 2u * steps; i++) {
        let next = air_step_end(span, steps, i);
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
