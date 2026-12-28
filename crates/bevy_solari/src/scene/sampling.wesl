import bevy_pbr::render::pbr_lighting::D_GGX;
import bevy_pbr::render::utils::{rand_vec2f, rand_u, rand_range_u};
import bevy_pbr::air::light::sunlight_at;
import bevy_render::maths::{PI_2, orthonormalize};
import package::scene::bindings::{air, trace_ray_previous_frame, RAY_T_MIN, RAY_T_MAX, light_sources, directional_lights, environment_map, environment_map_sampler, environment_map_light, local_lights, LightSource, LocalLight, LIGHT_SOURCE_KIND_DIRECTIONAL, LIGHT_SOURCE_KIND_LOCAL_SPHERE, LIGHT_SOURCE_KIND_LOCAL_RECT, LIGHT_SOURCE_KIND_NONE, LIGHT_SOURCE_KIND_MEDIUM, media, resolve_triangle_data_full, ResolvedRayHitFull, MIRROR_ROUGHNESS_THRESHOLD, RAY_OFFSET_PER_UNIT, largest_coordinate};
import package::scene::air::has_air;
import package::scene::surfaces::{is_blocked, trace_to_surface};
import package::scene::media::{media_transmittance, transmittance, medium_interval, medium_light_direction, medium_light_pdf, medium_light_radiance};

enable wgpu_ray_query;

fn power_heuristic(f: f32, g: f32) -> f32 {
    return balance_heuristic(f * f, g * g);
}

fn balance_heuristic(f: f32, g: f32) -> f32 {
    // Need to guard against NaNs since ReSTIR reservoirs can have UCW=0
    if f == 0.0 {
        return 0.0;
    }
    // When NaN, fall back to even weights of 0.5 : 0.5
    let weight = 1.0 / (1.0 + (g / f));
    return select(weight, 0.5, isnan(weight));
}

/// https://gpuopen.com/download/Bounded_VNDF_Sampling_for_Smith-GGX_Reflections.pdf (Listing 1)
/// Result is invalid when output.z <= 0.0, and must be discarded
fn sample_ggx_vndf(wi_tangent: vec3<f32>, roughness: f32, rng: ptr<function, u32>) -> vec3<f32> {
    // Mirror BRDF case
    if roughness <= MIRROR_ROUGHNESS_THRESHOLD {
        return vec3(-wi_tangent.xy, wi_tangent.z);
    }

    let i = wi_tangent;
    let rand = rand_vec2f(rng);
    let i_std = normalize(vec3(i.xy * roughness, i.z));
    let phi = PI_2 * rand.x;
    let a = roughness;
    let s = 1.0 + length(vec2(i.xy));
    let a2 = a * a;
    let s2 = s * s;
    let k = (1.0 - a2) * s2 / (s2 + a2 * i.z * i.z);
    let b = select(i_std.z, k * i_std.z, i.z > 0.0);
    let z = fma(1.0 - rand.y, 1.0 + b, -b);
    let sin_theta = sqrt(saturate(1.0 - z * z));
    let o_std = vec3(sin_theta * cos(phi), sin_theta * sin(phi), z);
    let m_std = i_std + o_std;
    let m = normalize(vec3(m_std.xy * roughness, m_std.z));
    return 2.0 * dot(i, m) * m - i;
}

fn ggx_vndf_sample_invalid(ray_tangent: vec3<f32>) -> bool {
    return !(ray_tangent.z > 0.0);
}

/// https://gpuopen.com/download/Bounded_VNDF_Sampling_for_Smith-GGX_Reflections.pdf (Listing 2)
fn ggx_vndf_pdf(wi_tangent: vec3<f32>, wo_tangent: vec3<f32>, roughness: f32) -> f32 {
    // Mirror BRDF case
    if roughness <= MIRROR_ROUGHNESS_THRESHOLD {
        let mirror_wo = vec3(-wi_tangent.xy, wi_tangent.z);
        if distance(mirror_wo, wo_tangent) < 0.0001 {
            return bitcast<f32>(0x7F800000u); // INF
        } else {
            return 0.0;
        }
    }

    let i = wi_tangent;
    let o = wo_tangent;
    let m = normalize(i + o);
    let ndf = D_GGX(roughness, saturate(m.z));
    let ai = roughness * i.xy;
    let len2 = dot(ai, ai);
    let t = sqrt(len2 + i.z * i.z);
    var pdf: f32;
    if i.z >= 0.0 {
        let a = roughness;
        let s = 1.0 + length(i.xy);
        let a2 = a * a;
        let s2 = s * s;
        let k = (1.0 - a2) * s2 / (s2 + a2 * i.z * i.z);
        pdf = ndf / (2.0 * (k * i.z + t));
    } else {
        pdf = ndf * (t - i.z) / (2.0 * len2);
    }

    return select(pdf, 0.0, isnan(pdf));
}

fn isinf(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u;
}

fn isnan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

const NULL_LIGHT_ID = 0xFFFFFFFFu;

struct LightSample {
    light_id: u32,
    seed: u32,
}

struct ResolvedLightSample {
    world_position: vec4<f32>,
    world_normal: vec3<f32>,
    radiance: vec3<f32>,
    inverse_pdf: f32,
}

struct LightContribution {
    radiance: vec3<f32>,
    inverse_pdf: f32,
    /// inverse_pdf may not be in solid angle measure (e.g. area measure)
    /// but inverse_solid_angle_pdf is always in solid angle measure
    /// for cases where it's required, e.g. MIS between light sampling techniques
    inverse_solid_angle_pdf: f32,
    wi: vec3<f32>,
    brdf_rays_can_hit: bool,
}

struct GenerateRandomLightSampleResult {
    light_sample: LightSample,
    resolved_light_sample: ResolvedLightSample,
}

fn sample_random_light(ray_origin: vec3<f32>, origin_world_normal: vec3<f32>, rng: ptr<function, u32>) -> LightContribution {
    let light_count = arrayLength(&light_sources);
    let light_id = rand_range_u(light_count, rng);
    let light_source = light_sources[light_id];

    if light_source.kind == LIGHT_SOURCE_KIND_NONE {
        return LightContribution(vec3(0.0), 0.0, 0.0, origin_world_normal, false);
    }
    if light_source.kind == LIGHT_SOURCE_KIND_LOCAL_SPHERE {
        return sample_local_sphere(local_lights[light_source.id], f32(light_count), ray_origin, rng);
    }
    if light_source.kind == LIGHT_SOURCE_KIND_LOCAL_RECT {
        return sample_local_rect(local_lights[light_source.id], f32(light_count), ray_origin, rng);
    }
    if light_source.kind == LIGHT_SOURCE_KIND_MEDIUM {
        return sample_medium_light(light_source.id, f32(light_count), ray_origin, rng);
    }

    let sample = generate_light_sample(light_id, light_source, light_count, rng);
    var light_contribution = calculate_resolved_light_contribution(sample.resolved_light_sample, ray_origin, origin_world_normal);
    let world_position = sample.resolved_light_sample.world_position;
    if light_source.kind == LIGHT_SOURCE_KIND_DIRECTIONAL && directional_lights[light_source.id].dimmed_by_air != 0u && has_air() {
        // Each point has the sunlight of its own height
        light_contribution.radiance = directional_lights[light_source.id].luminance_outside_air * sunlight_at(air, ray_origin);
    }
    light_contribution.radiance *= trace_visibility(ray_origin, world_position);
    if !any(light_contribution.radiance > vec3(0.0)) { return light_contribution; }
    if world_position.w == 1.0 {
        let light_distance = distance(world_position.xyz, ray_origin);
        light_contribution.radiance *= transmittance(ray_origin, light_contribution.wi, light_distance, rng);
    } else if media.count > 0u {
        // `radiance` already is the one below the air
        light_contribution.radiance *= media_transmittance(ray_origin, light_contribution.wi, RAY_T_MAX, rng);
    }
    return light_contribution;
}

/// The range and the cone, both by the light's centre as the rasterizer has them.
/// `axis` points from the lit position to the centre.
fn local_light_attenuation(light: LocalLight, axis: vec3<f32>, distance_squared: f32) -> f32 {
    let ratio = distance_squared * light.inverse_square_range;
    let range = saturate(1.0 - ratio * ratio);
    let cone = saturate(dot(-axis, light.direction) * light.spot_scale + light.spot_offset);
    return range * range * cone * cone;
}

/// 1 when nothing stands between `ray_origin` and `light_distance` metres along `wi`.
/// The ray ends short of the light by the precision of the light's position, so a surface the light
/// lies on does not hide it.
fn local_light_visibility(ray_origin: vec3<f32>, wi: vec3<f32>, light_distance: f32, light: LocalLight) -> f32 {
    let ray_t_max = light_distance - max(RAY_T_MIN, RAY_OFFSET_PER_UNIT * largest_coordinate(light.position));
    // The negated comparison also keeps a distance that is not a number away from the ray
    if !(ray_t_max > RAY_T_MIN) { return 1.0; }

    return f32(!is_blocked(ray_origin, wi, RAY_T_MIN, ray_t_max));
}

/// A point or spot light: a sphere of even luminance `intensity / (pi * radius^2)`, sampled over
/// the solid angle it covers. Its illuminance is `intensity / distance^2` for any radius, which is
/// what the rasterizer gives.
fn sample_local_sphere(light: LocalLight, light_count: f32, ray_origin: vec3<f32>, rng: ptr<function, u32>) -> LightContribution {
    let random = rand_vec2f(rng);
    let to_center = light.position - ray_origin;
    let distance_squared = dot(to_center, to_center);
    let center_distance = sqrt(distance_squared);
    let axis = to_center / max(center_distance, 1.0e-6);
    let radius_squared = light.radius * light.radius;

    // A light without a size, or a position inside the sphere: all light comes from the centre
    var wi = axis;
    var light_distance = center_distance;
    var radiance = light.intensity / max(distance_squared, max(radius_squared, 1.0e-4));
    var inverse_pdf = 1.0;

    if radius_squared > 0.0 && distance_squared > radius_squared {
        // Keep 1 - cos(theta) as such: computed from the cosine, it is lost in the rounding for a
        // small or distant light
        let sin_squared_max = radius_squared / distance_squared;
        let one_minus_cos_max = sin_squared_max / (1.0 + sqrt(1.0 - sin_squared_max));
        let one_minus_cos = random.x * one_minus_cos_max;
        let cos_theta = 1.0 - one_minus_cos;
        let sin_squared = one_minus_cos * (2.0 - one_minus_cos);
        let sin_theta = sqrt(sin_squared);
        let phi = random.y * PI_2;
        wi = orthonormalize(axis) * vec3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
        // Where the ray enters the sphere
        light_distance = center_distance * cos_theta - sqrt(max(radius_squared - distance_squared * sin_squared, 0.0));
        radiance = light.intensity / (0.5 * PI_2 * radius_squared);
        inverse_pdf = PI_2 * one_minus_cos_max;
    }

    radiance *= local_light_attenuation(light, axis, distance_squared);
    inverse_pdf *= light_count;
    // Also ends here when the radiance is not a number
    if !any(radiance > vec3(0.0)) {
        return LightContribution(vec3(0.0), inverse_pdf, inverse_pdf, wi, false);
    }

    radiance *= local_light_visibility(ray_origin, wi, min(light_distance, center_distance - light.shadow_near), light);
    if any(radiance > vec3(0.0)) { radiance *= transmittance(ray_origin, wi, light_distance, rng); }
    return LightContribution(radiance, inverse_pdf, inverse_pdf, wi, false);
}

/// A rectangle light, sampled over its area. It shines from one side.
fn sample_local_rect(light: LocalLight, light_count: f32, ray_origin: vec3<f32>, rng: ptr<function, u32>) -> LightContribution {
    let random = rand_vec2f(rng) * 2.0 - 1.0;
    let to_light = light.position + random.x * light.half_x + random.y * light.half_y - ray_origin;
    let distance_squared = dot(to_light, to_light);
    let light_distance = sqrt(distance_squared);
    let wi = to_light / max(light_distance, 1.0e-6);

    let to_center = light.position - ray_origin;
    let center_distance_squared = dot(to_center, to_center);
    let axis = to_center / max(sqrt(center_distance_squared), 1.0e-6);

    // From the area of the light to the solid angle it covers. Zero behind the light.
    let area_to_solid_angle = saturate(dot(-wi, light.direction)) / max(distance_squared, 1.0e-4);
    let area = 4.0 * length(light.half_x) * length(light.half_y);
    let inverse_pdf = area * light_count;

    var radiance = light.intensity * (area_to_solid_angle * local_light_attenuation(light, axis, center_distance_squared));
    // Also ends here when the radiance is not a number
    if !any(radiance > vec3(0.0)) {
        return LightContribution(vec3(0.0), inverse_pdf, 0.0, wi, false);
    }

    radiance *= local_light_visibility(ray_origin, wi, light_distance, light);
    if any(radiance > vec3(0.0)) { radiance *= transmittance(ray_origin, wi, light_distance, rng); }
    return LightContribution(radiance, inverse_pdf, inverse_pdf * area_to_solid_angle, wi, false);
}

/// The emission of medium `i`, over the solid angle that its bound covers. A scattered ray finds the
/// same light, and `sample_media` gives it the other part of the weight.
fn sample_medium_light(i: u32, light_count: f32, ray_origin: vec3<f32>, rng: ptr<function, u32>) -> LightContribution {
    let wi = medium_light_direction(i, ray_origin, rng);
    var interval = medium_interval(media.items[i], ray_origin, wi, RAY_T_MAX);
    let pdf = medium_light_pdf(i, interval);
    // Zero where the rounding puts the ray beside the bound. Also ends here when it is not a number
    if !(pdf > 0.0) {
        return LightContribution(vec3(0.0), 0.0, 0.0, wi, false);
    }

    let ray_hit = trace_to_surface(ray_origin, wi, RAY_T_MIN, interval.y);
    if ray_hit.kind != RAY_QUERY_INTERSECTION_NONE {
        interval.y = ray_hit.t;
    }
    let radiance = medium_light_radiance(i, ray_origin, wi, interval, rng);
    let inverse_pdf = light_count / pdf;
    return LightContribution(radiance, inverse_pdf, inverse_pdf, wi, true);
}

fn random_emissive_light_pdf(hit: ResolvedRayHitFull, ray_distance: f32, NdotV: f32) -> f32 {
    let light_count = arrayLength(&light_sources);
    let area_pdf = 1.0 / (f32(light_count) * f32(hit.triangle_count) * hit.triangle_area);
    return area_pdf * (ray_distance * ray_distance) / NdotV;
}

fn sample_environment_map_light(world_direction: vec3<f32>) -> vec3<f32> {
    if environment_map_light.intensity == 0.0 { return vec3(0.0); }

    var sample_direction = environment_map_light.light_from_world * world_direction;
    sample_direction.z = -sample_direction.z;

    // Hardcoded to sample mip 0 (unfiltered radiance)
    return textureSampleLevel(environment_map, environment_map_sampler, sample_direction, 0.0).rgb * environment_map_light.intensity;
}

fn generate_random_light_sample(rng: ptr<function, u32>) -> GenerateRandomLightSampleResult {
    let light_count = arrayLength(&light_sources);
    let light_id = rand_range_u(light_count, rng);
    return generate_light_sample(light_id, light_sources[light_id], light_count, rng);
}

/// A sample of one directional light or emissive mesh out of `light_count` lights.
fn generate_light_sample(light_id: u32, light_source: LightSource, light_count: u32, rng: ptr<function, u32>) -> GenerateRandomLightSampleResult {
    var triangle_id = 0u;
    if light_source.kind != LIGHT_SOURCE_KIND_DIRECTIONAL {
        let triangle_count = light_source.kind >> 1u;
        triangle_id = rand_range_u(triangle_count, rng);
    }

    let seed = rand_u(rng);
    let light_sample = LightSample((light_id << 16u) | triangle_id, seed);

    var resolved_light_sample = resolve_light_sample(light_sample, light_source);
    resolved_light_sample.inverse_pdf *= f32(light_count);

    return GenerateRandomLightSampleResult(light_sample, resolved_light_sample);
}

fn resolve_light_sample(light_sample: LightSample, light_source: LightSource) -> ResolvedLightSample {
    if light_source.kind == LIGHT_SOURCE_KIND_DIRECTIONAL {
        let directional_light = directional_lights[light_source.id];

        var direction_to_light: vec3<f32>;
@if(!NO_DIRECTIONAL_LIGHT_SOFT_SHADOWS) {
        // Sample a random direction within a cone whose base is the sun approximated as a disk
        // https://www.realtimerendering.com/raytracinggems/unofficial_RayTracingGems_v1.9.pdf#0004286901.INDD%3ASec30%3A305
        var rng = light_sample.seed;
        let random = rand_vec2f(&rng);
        let cos_theta = (1.0 - random.x) + random.x * directional_light.cos_theta_max;
        let sin_theta = sqrt(1.0 - cos_theta * cos_theta);
        let phi = random.y * PI_2;
        let x = cos(phi) * sin_theta;
        let y = sin(phi) * sin_theta;
        direction_to_light = vec3(x, y, cos_theta);

        // Rotate the ray so that the cone it was sampled from is aligned with the light direction
        direction_to_light = orthonormalize(directional_light.direction_to_light) * direction_to_light;
} @else {
        direction_to_light = directional_light.direction_to_light;
}

        return ResolvedLightSample(
        vec4(direction_to_light, 0.0),
        -direction_to_light,
        directional_light.luminance,
        directional_light.inverse_pdf,
    );
} else {
        let triangle_count = light_source.kind >> 1u;
        let triangle_id = light_sample.light_id & 0xFFFFu;
        let barycentrics = triangle_barycentrics(light_sample.seed);
        let triangle_data = resolve_triangle_data_full(light_source.id, triangle_id, barycentrics);

        return ResolvedLightSample(
            vec4(triangle_data.world_position, 1.0),
            triangle_data.world_normal,
            triangle_data.material.emissive.rgb,
            f32(triangle_count) * triangle_data.triangle_area,
        );
    }
}

fn calculate_resolved_light_contribution(resolved_light_sample: ResolvedLightSample, ray_origin: vec3<f32>, origin_world_normal: vec3<f32>) -> LightContribution {
    let ray = resolved_light_sample.world_position.xyz - (resolved_light_sample.world_position.w * ray_origin);
    let light_distance = length(ray);
    let wi = ray / light_distance;

    let cos_theta_light = saturate(dot(-wi, resolved_light_sample.world_normal));
    let light_distance_squared = light_distance * light_distance;
    let denominator = cos_theta_light / light_distance_squared;

    let radiance = resolved_light_sample.radiance * denominator;
    let inverse_solid_angle_pdf = resolved_light_sample.inverse_pdf * denominator;

    return LightContribution(radiance, resolved_light_sample.inverse_pdf, inverse_solid_angle_pdf, wi, resolved_light_sample.world_position.w == 1.0);
}

fn trace_visibility(ray_origin: vec3<f32>, point: vec4<f32>) -> f32 {
    var ray_direction = point.xyz;
    var ray_t_max = RAY_T_MAX;

    if point.w == 1.0 {
        let ray = ray_direction - ray_origin;
        let dist = length(ray);
        ray_direction = ray / dist;
        ray_t_max = dist - RAY_T_MIN;
    }

    if ray_t_max < RAY_T_MIN { return 0.0; }

    return f32(!is_blocked(ray_origin, ray_direction, RAY_T_MIN, ray_t_max));
}

fn trace_visibility_previous_frame(ray_origin: vec3<f32>, point: vec4<f32>) -> f32 {
    var ray_direction = point.xyz;
    var ray_t_max = RAY_T_MAX;

    if point.w == 1.0 {
        let ray = ray_direction - ray_origin;
        let dist = length(ray);
        ray_direction = ray / dist;
        ray_t_max = dist - RAY_T_MIN;
    }

    if ray_t_max < RAY_T_MIN { return 0.0; }

    let ray_hit = trace_ray_previous_frame(ray_origin, ray_direction, RAY_T_MIN, ray_t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
    return f32(ray_hit.kind == RAY_QUERY_INTERSECTION_NONE);
}

/// https://www.realtimerendering.com/raytracinggems/unofficial_RayTracingGems_v1.9.pdf#0004286901.INDD%3ASec22%3A297
fn triangle_barycentrics(seed: u32) -> vec3<f32> {
    var rng = seed;
    var barycentrics = rand_vec2f(&rng);
    if barycentrics.x + barycentrics.y > 1.0 { barycentrics = 1.0 - barycentrics; }
    return vec3(1.0 - barycentrics.x - barycentrics.y, barycentrics);
}
