import bevy_render::maths::PI;
import package::air::path::{Air, SunRay, air_column, air_height, air_optical_depth, mean_exponential, sun_ray, sun_ray_to, vertical_cosine};

// The light that the air of a planet scatters toward the origin of a ray.

/// The rows of the table of transmittance and then those of multiple scattering. The fourth number
/// is not used. Each pipeline that lights the air binds them here.
@group(0) @binding(24) var<storage> air_tables: array<vec4<f32>>;

/// What one step along a ray adds, before the air nearer to the origin dims it.
struct AirStep {
    optical_depth: vec3<f32>,
    /// Light of the sky and the ground, in cd/m2
    scattered: vec3<f32>,
    /// Light of the Sun, if it shines there
    sunlit: vec3<f32>,
}

/// The phase functions of gas and aerosol for a ray that goes along `direction`, per steradian.
fn air_phases(air: Air, direction: vec3<f32>) -> vec2<f32> {
    let toward_sun = dot(direction, air.to_sun);
    return vec2(3.0 / (16.0 * PI) * (1.0 + toward_sun * toward_sun), aerosol_phase_function(air, toward_sun));
}

/// The step from `previous` to `next` metres along the ray, whose ends have these heights.
fn air_step(
    air: Air,
    origin: vec3<f32>,
    direction: vec3<f32>,
    phases: vec2<f32>,
    previous: f32,
    next: f32,
    previous_height: f32,
    height: f32,
) -> AirStep {
    let column = air_column(air, previous_height, height, next - previous);
    let depth = air_optical_depth(air, column);
    let gas = column.x * air.gas_scattering;
    let aerosol = column.y * air.aerosol_scattering;

    let middle = origin + 0.5 * (previous + next) * direction;
    let middle_height = clamp(air_height(air, middle), 0.0, air.top_height);
    let sun_cosine = vertical_cosine(air, middle, middle_height, air.to_sun);
    let arriving = mean_exponential(depth) * air.solar_illuminance;
    return AirStep(
        depth,
        arriving * (gas + aerosol) * multiple_scattering(air, middle_height, sun_cosine),
        arriving * sunlight_through_air(air, middle_height, sun_cosine) * (gas * phases.x + aerosol * phases.y),
    );
}

/// Cornette-Shanks, per steradian.
fn aerosol_phase_function(air: Air, cos_theta: f32) -> f32 {
    let g = air.aerosol_asymmetry;
    let g2 = g * g;
    let s = max(1.0 + g2 - 2.0 * g * cos_theta, 1.0e-6);
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + cos_theta * cos_theta) / ((2.0 + g2) * s * sqrt(s));
}

// The tables and their coordinates are those of the sky. Heights are from 0 to `air.top_height`.

/// The part of the Sun's light that reaches a height: what the air lets through, times the part of
/// the disc above the horizon.
fn sunlight_through_air(air: Air, height: f32, sun_cosine: f32) -> vec3<f32> {
    return sunlight_of(air, sun_ray(air, height, sun_cosine));
}

/// The same for any point of the world.
fn sunlight_at(air: Air, position: vec3<f32>) -> vec3<f32> {
    return sunlight_of(air, sun_ray_to(air, position));
}

fn sunlight_of(air: Air, ray: SunRay) -> vec3<f32> {
    if ray.above == 0.0 { return vec3(0.0); }
    return ray.above * read_air_table(0u, air.transmittance_size, ray.place);
}

/// The light that has been scattered before, as an even luminance per unit of solar illuminance.
fn multiple_scattering(air: Air, height: f32, sun_cosine: f32) -> vec3<f32> {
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
