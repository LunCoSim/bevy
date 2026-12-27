import bevy_pbr::render::utils::rand_f;
import bevy_render::maths::PI;
import package::scene::bindings::{air, air_tables};

// The air of a planet: a shell of gas, aerosol and ozone, whose densities depend on the height alone.
//
// The model is the one that the sky in the environment map is computed with (Hillaire, A Scalable and
// Production Ready Sky and Atmosphere Rendering Technique, EGSR 2020), so a surface far away takes
// the colour of the sky behind it. That sky is all the light of the air along a ray that leaves the
// scene. These functions are for the rays that something ends before.

// Steps to each side of the densest point of a ray, shorter toward it.
const AIR_STEPS = 8u;
// Over this length, in metres, the height of a straight ray bends by 8 cm, and one step is exact.
const AIR_ONE_STEP_LENGTH = 2000.0;

/// The part of a ray inside the air, in metres along the ray.
struct AirSpan {
    start: f32,
    end: f32,
    /// Where the air is densest
    densest: f32,
    /// To each side of it
    steps: u32,
}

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

/// Metres above the datum. The result has the precision of the distance from the camera and not of
/// the radius of the planet, because the two radii are never subtracted.
fn air_height(position: vec3<f32>) -> f32 {
    let offset = position - air.eye;
    let rise = dot(offset, air.up);
    let across = offset - rise * air.up;
    // From the centre of the planet, along `up` and in a straight line
    let along_up = air.ground_radius + air.eye_height + rise;
    let radius = sqrt(along_up * along_up + dot(across, across));
    // The other side of the planet
    if !(along_up > 0.0) { return radius - air.ground_radius; }
    return air.eye_height + rise + dot(across, across) / (radius + along_up);
}

/// The cosine of the angle between `direction` and the vertical at a point.
fn vertical_cosine(position: vec3<f32>, height: f32, direction: vec3<f32>) -> f32 {
    let to_eye = air.ground_radius + air.eye_height;
    return clamp((dot(position - air.eye, direction) + to_eye * dot(air.up, direction)) / (air.ground_radius + height), -1.0, 1.0);
}

fn air_span(origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> AirSpan {
    let height = air_height(origin);
    // The ray, measured from its point nearest to the centre of the planet
    let along = (air.ground_radius + height) * vertical_cosine(origin, height, direction);
    // Of half the chord through the shell, squared
    let chord = (air.top_height - height) * (2.0 * air.ground_radius + height + air.top_height) + along * along;
    if !(chord > 0.0) { return AirSpan(0.0, 0.0, 0.0, 0u); }
    let half_chord = sqrt(chord);
    let start = max(-along - half_chord, 0.0);
    let end = min(half_chord - along, distance);
    if !(end > start) { return AirSpan(0.0, 0.0, 0.0, 0u); }
    let steps = select(AIR_STEPS, 1u, end - start < AIR_ONE_STEP_LENGTH);
    return AirSpan(start, end, clamp(-along, start, end), steps);
}

/// The end of step `i` of the `2 * span.steps`. Steps to a side without a length end where they start.
fn air_step_end(span: AirSpan, i: u32) -> f32 {
    let steps = f32(span.steps);
    if i < span.steps {
        let left = 1.0 - f32(i + 1u) / steps;
        return span.densest - (span.densest - span.start) * left * left;
    }
    let part = f32(i + 1u - span.steps) / steps;
    return span.densest + (span.end - span.densest) * part * part;
}

/// The mean of exp(-s) for s from 0 to x.
fn mean_exponential(x: vec3<f32>) -> vec3<f32> {
    let series = 1.0 - x * (0.5 - x / 6.0);
    return select((1.0 - exp(-x)) / max(x, vec3(1.0e-6)), series, x < vec3(0.01));
}

/// Metres at the density of the datum that hold as much gas, aerosol and ozone as `length` metres
/// between two heights. Exact for a height that changes evenly.
fn air_column(from_height: f32, to_height: f32, length: f32) -> vec3<f32> {
    let low = max(min(from_height, to_height), 0.0);
    let high = max(max(from_height, to_height), 0.0);
    let scales = vec3(air.gas_scale_height, air.aerosol_scale_height, 1.0);
    let mean = exp(-low / scales) * mean_exponential((high - low) / scales);
    let ozone = saturate(1.0 - abs(vec2(low, high) - air.ozone_center) / air.ozone_half_width);
    return length * vec3(mean.xy, 0.5 * (ozone.x + ozone.y));
}

fn air_optical_depth(column: vec3<f32>) -> vec3<f32> {
    return column.x * air.gas_scattering + column.y * air.aerosol_extinction + column.z * air.ozone_absorption;
}

/// The part of the light that the air lets through over `distance` metres from `origin`.
fn air_transmittance(origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> vec3<f32> {
    let span = air_span(origin, direction, distance);
    var column = vec3(0.0);
    var previous = span.start;
    var previous_height = air_height(origin + previous * direction);
    for (var i = 0u; i < 2u * AIR_STEPS; i++) {
        if i >= 2u * span.steps { break; }
        let next = air_step_end(span, i);
        if !(next > previous) { continue; }
        let height = air_height(origin + next * direction);
        column += air_column(previous_height, height, next - previous);
        previous = next;
        previous_height = height;
    }
    return exp(-air_optical_depth(column));
}

/// The light that the air dims and adds over `distance` metres from `origin`.
fn sample_air(origin: vec3<f32>, direction: vec3<f32>, distance: f32, rng: ptr<function, u32>) -> AirSegment {
    var segment = AirSegment(vec3(1.0), vec3(0.0), vec3(0.0), 0.0);
    let span = air_span(origin, direction, distance);
    let toward_sun = dot(direction, air.to_sun);
    let gas_phase = 3.0 / (16.0 * PI) * (1.0 + toward_sun * toward_sun);
    let aerosol_phase = aerosol_phase_function(toward_sun);

    // One step is kept, with a chance equal to its part of the sunlight so far
    var sunlight = 0.0;
    var chosen_light = vec3(0.0);
    var chosen_step = vec2(0.0);

    var previous = span.start;
    var previous_height = air_height(origin + previous * direction);
    for (var i = 0u; i < 2u * AIR_STEPS; i++) {
        if i >= 2u * span.steps { break; }
        let next = air_step_end(span, i);
        if !(next > previous) { continue; }
        let height = air_height(origin + next * direction);
        let column = air_column(previous_height, height, next - previous);
        let depth = air_optical_depth(column);
        let gas = column.x * air.gas_scattering;
        let aerosol = column.y * air.aerosol_scattering;

        let middle = origin + 0.5 * (previous + next) * direction;
        let middle_height = clamp(air_height(middle), 0.0, air.top_height);
        let sun_cosine = vertical_cosine(middle, middle_height, air.to_sun);
        let arriving = segment.transmittance * mean_exponential(depth) * air.solar_illuminance;

        segment.scattered += arriving * (gas + aerosol) * multiple_scattering(middle_height, sun_cosine);
        let sunlit = arriving * sunlight_through_air(middle_height, sun_cosine) * (gas * gas_phase + aerosol * aerosol_phase);
        let weight = sunlit.x + sunlit.y + sunlit.z;
        if weight > 0.0 {
            sunlight += weight;
            if rand_f(rng) * sunlight <= weight {
                chosen_light = sunlit / weight;
                chosen_step = vec2(previous, next);
            }
        }

        segment.transmittance *= exp(-depth);
        previous = next;
        previous_height = height;
    }
    segment.sunlit = chosen_light * sunlight;
    segment.sunlit_distance = mix(chosen_step.x, chosen_step.y, rand_f(rng));
    return segment;
}

/// Cornette-Shanks, per steradian.
fn aerosol_phase_function(cos_theta: f32) -> f32 {
    let g = air.aerosol_asymmetry;
    let g2 = g * g;
    let s = max(1.0 + g2 - 2.0 * g * cos_theta, 1.0e-6);
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + cos_theta * cos_theta) / ((2.0 + g2) * s * sqrt(s));
}

// The tables and their coordinates are those of the sky. Heights are from 0 to `air.top_height`.

/// The part of the Sun's light that reaches a height: what the air lets through, times the part of
/// the disc above the horizon.
fn sunlight_through_air(height: f32, sun_cosine: f32) -> vec3<f32> {
    let radius = air.ground_radius + height;
    let horizon = -sqrt(height * (2.0 * air.ground_radius + height)) / radius;
    let reach = max(air.sun_angular_radius * air.ground_radius / radius, 1.0e-6);
    let above = smoothstep(-1.0, 1.0, (sun_cosine - horizon) / reach);
    if above == 0.0 { return vec3(0.0); }
    return above * transmittance_to_top(height, max(sun_cosine, horizon));
}

fn transmittance_to_top(height: f32, cosine: f32) -> vec3<f32> {
    // Differences of squared radii are products, which keep the precision of the height
    let ground = air.ground_radius;
    let to_horizon_of_top = sqrt(air.top_height * (2.0 * ground + air.top_height));
    let to_horizon = sqrt(height * (2.0 * ground + height));
    let along = (ground + height) * cosine;
    let below_top = (air.top_height - height) * (2.0 * ground + height + air.top_height);
    let half_chord = sqrt(below_top + along * along);
    let distance = select(half_chord - along, below_top / max(half_chord + along, 1.0e-6), along > 0.0);
    let nearest = air.top_height - height;
    let at = vec2((distance - nearest) / (to_horizon + to_horizon_of_top - nearest), to_horizon / to_horizon_of_top);
    return read_air_table(0u, air.transmittance_size, at);
}

/// The light that has been scattered before, as an even luminance per unit of solar illuminance.
fn multiple_scattering(height: f32, sun_cosine: f32) -> vec3<f32> {
    let at = vec2(0.5 * (sign(sun_cosine) * sqrt(abs(sun_cosine)) + 1.0), sqrt(height / air.top_height));
    return read_air_table(air.transmittance_size.x * air.transmittance_size.y, air.multiple_size, at);
}

/// The table that starts at `first`, between its samples. `at` runs from 0 to 1.
fn read_air_table(first: u32, size: vec2<u32>, at: vec2<f32>) -> vec3<f32> {
    let place = saturate(at) * vec2<f32>(size - 1u);
    let corner = min(vec2<u32>(place), size - 2u);
    let part = place - vec2<f32>(corner);
    let i = first + corner.y * size.x + corner.x;
    let low = mix(air_tables[i].rgb, air_tables[i + 1u].rgb, part.x);
    let high = mix(air_tables[i + size.x].rgb, air_tables[i + size.x + 1u].rgb, part.x);
    return mix(low, high, part.y);
}
