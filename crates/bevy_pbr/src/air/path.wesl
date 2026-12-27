// The air of a planet: a shell of gas, aerosol and ozone, whose densities depend on the height alone.
//
// This file has the way of a ray through the air and what the air lets through. `light.wesl` has the
// light that the air scatters. The path tracer and the rasterizer both use them.
//
// The model is Hillaire, A Scalable and Production Ready Sky and Atmosphere Rendering Technique,
// EGSR 2020. An application computes the sky behind the scene with the same model, so a surface far
// away takes the colour of the sky behind it. That sky is all the light of the air along a ray that
// leaves the scene. These functions are for the rays that something ends before.

/// The air of a planet: `GpuAir` in `mod.rs`. Lengths are in metres and coefficients in 1/m at
/// the datum, where the densities are 1.
struct Air {
    /// A point of the world, its height above the datum, and the vertical there
    eye: vec3<f32>,
    eye_height: f32,
    up: vec3<f32>,
    ground_radius: f32,
    to_sun: vec3<f32>,
    /// Where the air ends. Zero in a scene without air
    top_height: f32,
    /// Outside the air, in lux
    solar_illuminance: vec3<f32>,
    /// Radians
    sun_angular_radius: f32,
    gas_scattering: vec3<f32>,
    gas_scale_height: f32,
    aerosol_extinction: vec3<f32>,
    aerosol_scale_height: f32,
    aerosol_scattering: vec3<f32>,
    aerosol_asymmetry: f32,
    ozone_absorption: vec3<f32>,
    ozone_center: f32,
    ozone_half_width: f32,
    /// Columns and rows
    transmittance_size: vec2<u32>,
    multiple_size: vec2<u32>,
}

// Over this length, in metres, the height of a straight ray bends by 8 cm, and one step is exact.
const AIR_ONE_STEP_LENGTH = 2000.0;

/// The part of a ray inside the air, in metres along the ray.
struct AirSpan {
    start: f32,
    end: f32,
    /// Where the air is densest
    densest: f32,
    /// To each side of it, shorter toward it
    steps: u32,
}

/// Metres above the datum. The result has the precision of the distance from the camera and not of
/// the radius of the planet, because the two radii are never subtracted.
fn air_height(air: Air, position: vec3<f32>) -> f32 {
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
fn vertical_cosine(air: Air, position: vec3<f32>, height: f32, direction: vec3<f32>) -> f32 {
    let to_eye = air.ground_radius + air.eye_height;
    return clamp((dot(position - air.eye, direction) + to_eye * dot(air.up, direction)) / (air.ground_radius + height), -1.0, 1.0);
}

fn air_span(air: Air, origin: vec3<f32>, direction: vec3<f32>, distance: f32, steps_to_a_side: u32) -> AirSpan {
    let height = air_height(air, origin);
    // The ray, measured from its point nearest to the centre of the planet
    let along = (air.ground_radius + height) * vertical_cosine(air, origin, height, direction);
    // Of half the chord through the shell, squared
    let chord = (air.top_height - height) * (2.0 * air.ground_radius + height + air.top_height) + along * along;
    if !(chord > 0.0) { return AirSpan(0.0, 0.0, 0.0, 0u); }
    let half_chord = sqrt(chord);
    let start = max(-along - half_chord, 0.0);
    let end = min(half_chord - along, distance);
    if !(end > start) { return AirSpan(0.0, 0.0, 0.0, 0u); }
    let steps = select(steps_to_a_side, 1u, end - start < AIR_ONE_STEP_LENGTH);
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
fn air_column(air: Air, from_height: f32, to_height: f32, length: f32) -> vec3<f32> {
    let low = max(min(from_height, to_height), 0.0);
    let high = max(max(from_height, to_height), 0.0);
    let scales = vec3(air.gas_scale_height, air.aerosol_scale_height, 1.0);
    let mean = exp(-low / scales) * mean_exponential((high - low) / scales);
    return length * vec3(mean.xy, mean_ozone(air, low, high));
}

/// The mean density of ozone between two heights, `low` below `high`.
fn mean_ozone(air: Air, low: f32, high: f32) -> f32 {
    let at = clamp((vec2(low, high) - air.ozone_center) / air.ozone_half_width, vec2(-1.0), vec2(1.0));
    // Of the triangle, from its centre
    let area = at * (1.0 - 0.5 * abs(at));
    let rise = high - low;
    // The difference of two areas loses its precision over a small rise
    if rise < 0.01 * air.ozone_half_width {
        return saturate(1.0 - abs(0.5 * (low + high) - air.ozone_center) / air.ozone_half_width);
    }
    return (area.y - area.x) * air.ozone_half_width / rise;
}

fn air_optical_depth(air: Air, column: vec3<f32>) -> vec3<f32> {
    return column.x * air.gas_scattering + column.y * air.aerosol_extinction + column.z * air.ozone_absorption;
}

/// The optical depth of the air over `distance` metres from `origin`.
fn air_depth_along(air: Air, origin: vec3<f32>, direction: vec3<f32>, distance: f32, steps_to_a_side: u32) -> vec3<f32> {
    let span = air_span(air, origin, direction, distance, steps_to_a_side);
    var column = vec3(0.0);
    var previous = span.start;
    var previous_height = air_height(air, origin + previous * direction);
    for (var i = 0u; i < 2u * span.steps; i++) {
        let next = air_step_end(span, i);
        if !(next > previous) { continue; }
        let height = air_height(air, origin + next * direction);
        column += air_column(air, previous_height, height, next - previous);
        previous = next;
        previous_height = height;
    }
    return air_optical_depth(air, column);
}
