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

/// The part of a ray inside the air, in metres along the ray.
struct AirSpan {
    start: f32,
    end: f32,
    /// Where the air is densest
    densest: f32,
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

fn air_span(air: Air, origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> AirSpan {
    let height = air_height(air, origin);
    // The ray, measured from its point nearest to the centre of the planet
    let along = (air.ground_radius + height) * vertical_cosine(air, origin, height, direction);
    // Of half the chord through the shell, squared
    let chord = (air.top_height - height) * (2.0 * air.ground_radius + height + air.top_height) + along * along;
    if !(chord > 0.0) { return AirSpan(0.0, 0.0, 0.0); }
    let half_chord = sqrt(chord);
    let start = max(-along - half_chord, 0.0);
    let end = min(half_chord - along, distance);
    if !(end > start) { return AirSpan(0.0, 0.0, 0.0); }
    return AirSpan(start, end, clamp(-along, start, end));
}

/// The way of the Sun's light to a point: the part of the disc above the horizon, and the place in the
/// table of transmittance, from 0 to 1 along its columns and rows.
struct SunRay {
    above: f32,
    place: vec2<f32>,
}

/// For a point inside the air.
fn sun_ray(air: Air, height: f32, sun_cosine: f32) -> SunRay {
    let radius = air.ground_radius + height;
    let horizon = -sqrt(height * (2.0 * air.ground_radius + height)) / radius;
    let reach = max(air.sun_angular_radius * air.ground_radius / radius, 1.0e-6);
    let above = smoothstep(-1.0, 1.0, (sun_cosine - horizon) / reach);
    return SunRay(above, transmittance_place(air, height, max(sun_cosine, horizon)));
}

/// For any point, also above the air and below the datum.
fn sun_ray_to(air: Air, position: vec3<f32>) -> SunRay {
    let height = air_height(air, position);
    let cosine = vertical_cosine(air, position, height, air.to_sun);
    if height <= air.top_height { return sun_ray(air, max(height, 0.0), cosine); }
    // Above the air the light meets it only on a way that comes from below
    let ground = air.ground_radius;
    let ratio = (ground + height) / (ground + air.top_height);
    let entry = 1.0 - ratio * ratio * (1.0 - cosine) * (1.0 + cosine);
    if cosine >= 0.0 || entry <= 0.0 { return SunRay(1.0, vec2(0.0, 1.0)); }
    // It leaves the air as steeply as it came in, and its shadow is that of the ground
    return SunRay(sun_ray(air, height, cosine).above, transmittance_place(air, air.top_height, -sqrt(entry)));
}

/// The place of a height and a zenith angle in the table of transmittance, whose heights are from 0
/// to `air.top_height`.
fn transmittance_place(air: Air, height: f32, cosine: f32) -> vec2<f32> {
    // Differences of squared radii are products, which keep the precision of the height
    let ground = air.ground_radius;
    let to_horizon_of_top = sqrt(air.top_height * (2.0 * ground + air.top_height));
    let to_horizon = sqrt(height * (2.0 * ground + height));
    let along = (ground + height) * cosine;
    let below_top = (air.top_height - height) * (2.0 * ground + height + air.top_height);
    let half_chord = sqrt(max(below_top + along * along, 0.0));
    let distance = select(half_chord - along, below_top / max(half_chord + along, 1.0e-6), along > 0.0);
    let nearest = air.top_height - height;
    return vec2((distance - nearest) / (to_horizon + to_horizon_of_top - nearest), to_horizon / to_horizon_of_top);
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

/// The air on a ray up to a distance.
struct AirWay {
    /// Metres inside the air
    length: f32,
    optical_depth: vec3<f32>,
}

// Up to these limits, in metres, the short form of `air_way` is as good as the long one.
const SHORT_WAY: f32 = 50000.0;
const SHORT_RISE: f32 = 2000.0;

/// The optical depth is good for a transmittance within 0.0005 of the exact one, from the ground to
/// orbit. It takes no steps.
fn air_way(air: Air, origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> AirWay {
    // Most of what a camera on the ground sees is near enough that the density changes little on the
    // way. Then the mean of exp(-height / scale) is that of its middle, with a series for the rise.
    let middle = origin + 0.5 * distance * direction;
    let height = air_height(air, middle);
    let rise = distance * vertical_cosine(air, middle, height, direction);
    let highest = height + 0.5 * abs(rise);
    if distance < SHORT_WAY && abs(rise) < SHORT_RISE && highest < min(air.top_height, air.ozone_center - air.ozone_half_width) {
        let scales = vec2(air.gas_scale_height, air.aerosol_scale_height);
        // The ends of a straight ray are higher than its middle, by the bend of the ground
        let mean_height = height + distance * distance / (24.0 * air.ground_radius);
        let steep = rise * rise / (scales * scales);
        let column = distance * exp(-max(mean_height, 0.0) / scales) * (1.0 + steep / 24.0 * (1.0 + steep / 80.0 * (1.0 + steep / 168.0)));
        return AirWay(distance, column.x * air.gas_scattering + column.y * air.aerosol_extinction);
    }
    let span = air_span(air, origin, direction, distance);
    if !(span.end > span.start) { return AirWay(0.0, vec3(0.0)); }
    return AirWay(span.end - span.start, air_depth_over(air, origin, direction, span));
}

/// The integral of exp(-t^2 - 2 u t) over t from 0 on, for u from 0 on. Within 0.006 %.
fn exponential_tail(u: vec2<f32>) -> vec2<f32> {
    let q = (1.2732395 + u * (1.5823463 + 0.7248143 * u)) / (1.0 + u * (0.7612535 + 0.3624071 * u));
    return 1.0 / (u + sqrt(u * u + q));
}

/// The optical depth of the air over a part of a ray.
///
/// Around its densest point the height of a straight ray over a sphere is a parabola of the distance
/// from there. It departs from it only where the ray has left the dense air, so the integral of an
/// exponential density has a closed form, to each side of that point. The transmittance is within
/// 0.0005 of the exact one, from the ground to orbit.
fn air_depth_over(air: Air, origin: vec3<f32>, direction: vec3<f32>, span: AirSpan) -> vec3<f32> {
    let densest = origin + span.densest * direction;
    let height = air_height(air, densest);
    // The height at a distance s to a side is height + s (slope + s bend / 2). A ray that goes
    // straight up has no bend, and the least one here is lost in the slope
    let slope = abs(vertical_cosine(air, densest, height, direction));
    let bend = max((1.0 - slope) * (1.0 + slope), 1.0e-6) / (air.ground_radius + height);
    let before = span.densest - span.start;
    let after = span.end - span.densest;
    let lengths = vec2(max(before, after), min(before, after));

    // Gas and aerosol
    let scales = vec2(air.gas_scale_height, air.aerosol_scale_height);
    let rate = sqrt(0.5 * bend / scales);
    let first = 0.5 * slope / (scales * rate);
    let whole = exponential_tail(first);
    let risen = lengths.x * (slope + 0.5 * bend * lengths.x);
    var parts = max(whole - exp(-risen / scales) * exponential_tail(first + rate * lengths.x), vec2(0.0));
    // Only a ray with its densest point between its ends has two sides
    if lengths.y > 0.0 {
        let risen = lengths.y * (slope + 0.5 * bend * lengths.y);
        parts += max(whole - exp(-risen / scales) * exponential_tail(first + rate * lengths.y), vec2(0.0));
    }
    let column = exp(-max(height, 0.0) / scales) / rate * parts;
    var depth = column.x * air.gas_scattering + column.y * air.aerosol_extinction;

    if height + risen > air.ozone_center - air.ozone_half_width {
        depth += air.ozone_absorption * ozone_column(air, height, slope, bend, lengths);
    }
    return depth;
}

/// Metres at the density of the datum that hold as much ozone as both sides of the densest point of a
/// ray, for the heights of `air_depth_over`.
fn ozone_column(air: Air, height: f32, slope: f32, bend: f32, lengths: vec2<f32>) -> f32 {
    // Where the ray comes to the lower end, the centre and the upper end of the ozone
    let rise = max(air.ozone_center + air.ozone_half_width * vec3(-1.0, 0.0, 1.0) - height, vec3(0.0));
    let way = 2.0 * rise / max(slope + sqrt(slope * slope + 2.0 * bend * rise), vec3(1.0e-9));
    var column = 0.0;
    for (var side = 0u; side < 2u; side++) {
        let at = min(way, vec3(lengths[side]));
        // The integral of the height over the centre
        let area = at * (height - air.ozone_center + at * (0.5 * slope + at * bend / 6.0));
        column += max(at.z - at.x + (2.0 * area.y - area.x - area.z) / air.ozone_half_width, 0.0);
    }
    return column;
}
