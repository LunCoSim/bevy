import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::utils::{rand_f, rand_u, rand_vec2f};
import bevy_render::view::View;
import package::scene::brdf::{evaluate_brdf, evaluate_and_sample_brdf, brdf_pdf, F_AB};
import package::scene::sampling::{sample_random_light, random_emissive_light_pdf, power_heuristic, sample_environment_map_light};
import package::scene::air::{has_air, sample_air};
import package::scene::media::{sample_media, media_transmittance, phase_function, sample_phase_function, field_evaluations_spent, medium_problems, NO_MEDIUM, CAMERA_EMISSION_POINTS, BOUNCE_EMISSION_POINTS, PROBLEM_TRACKING_STEPS, PROBLEM_ABOVE_MAJORANT, PROBLEM_INVALID_SAMPLE, PROBLEM_TOO_THICK};
import package::scene::surfaces::{is_blocked, trace_to_surface, resolve_surface, surface_with_wrong_value, cut_outs_spent};
import package::scene::bindings::{air, media, MAX_MEDIA, SURFACE_NONE, RAY_T_MIN, RAY_T_MAX, MIRROR_ROUGHNESS_THRESHOLD};

enable wgpu_ray_query;

@group(1) @binding(0) var accumulation_texture: texture_storage_2d<rgba32float, read_write>;
@group(1) @binding(1) var view_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var<uniform> view: View;

// A shader has no other limit on its loops, and a dispatch that does not end resets the GPU.
// Roulette ends a path long before: it lives through 256 events with a chance below 0.95^256 = 2e-6.
const MAX_PATH_EVENTS = 256u;
// Backs of one-sided surfaces that one camera ray goes through.
const MAX_PASSED_BACKS = 64u;

struct Lens {
    aperture_radius: f32,
    focus_distance: f32,
}
@group(1) @binding(3) var<uniform> lens: Lens;

/// The paths that met a problem in one medium. `MediumOverruns` in `prepare.rs`.
struct MediumStatus {
    tracking_steps: atomic<u32>,
    above_majorant: atomic<u32>,
    invalid_samples: atomic<u32>,
    too_thick: atomic<u32>,
}

/// What the paths since the last reset could not finish. `PathtracerOverruns` in `prepare.rs`.
struct Status {
    passed_backs: atomic<u32>,
    field_evaluations: atomic<u32>,
    cut_outs: atomic<u32>,
    wrong_surfaces: atomic<u32>,
    wrong_surface: atomic<u32>,
    media: array<MediumStatus, MAX_MEDIA>,
}
@group(1) @binding(4) var<storage, read_write> status: Status;

@compute @workgroup_size(8, 8, 1)
fn pathtrace(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if any(global_id.xy >= vec2u(view.viewport.zw)) {
        return;
    }

    let old_color = textureLoad(accumulation_texture, global_id.xy);

    // Setup RNG. The pixel index is scrambled before the sample number enters. In a plain sum, the
    // seed of one pixel and sample would be that of another pixel in the next sample, as soon as
    // the picture has more pixels than the step between samples.
    var pixel_seed = global_id.x + global_id.y * u32(view.viewport.z);
    let frame_index = u32(old_color.a) * 5782582u;
    var rng = rand_u(&pixel_seed) ^ frame_index;

    // Shoot the first ray from the camera
    let pixel_center = vec2<f32>(global_id.xy) + 0.5;
    let jitter = rand_vec2f(&rng) - 0.5;
    let pixel_uv = (pixel_center + jitter) / view.viewport.zw;
    let pixel_ndc = (pixel_uv * 2.0) - 1.0;
    let primary_ray_target = view.world_from_clip * vec4(pixel_ndc.x, -pixel_ndc.y, 1.0, 1.0);
    var ray_origin = view.world_position;
    var ray_direction = normalize((primary_ray_target.xyz / primary_ray_target.w) - ray_origin);
    var ray_t_min = 0.0;

    // A lens with an opening. The pinhole ray fixes the point of the focus plane this pixel sees;
    // the ray then leaves from a random point of the opening toward that point. Rays of one pixel
    // meet in the focus plane and spread before and behind it, which is depth of field.
    if lens.aperture_radius > 0.0 && lens.focus_distance > 0.0 {
        let right = normalize(view.world_from_view[0].xyz);
        let up = normalize(view.world_from_view[1].xyz);
        let forward = -normalize(view.world_from_view[2].xyz);
        let focus_point = ray_origin + ray_direction * (lens.focus_distance / dot(ray_direction, forward));
        let disk = rand_vec2f(&rng);
        let radius = lens.aperture_radius * sqrt(disk.x);
        let angle = 6.28318530718 * disk.y;
        ray_origin += right * (radius * cos(angle)) + up * (radius * sin(angle));
        ray_direction = normalize(focus_point - ray_origin);
    }

    // Path trace
    var radiance = vec3(0.0);
    var throughput = vec3(1.0);
    var p_bounce = 0.0;
    var passed_backs = 0u;
    // Metres that this ray went through the backs of surfaces before `ray_origin`
    var gone_before = 0.0;
    // The counter bounds the loop for every input, also for one that is not a number
    for (var path_event = 0u; path_event < MAX_PATH_EVENTS; path_event++) {
        let ray = trace_to_surface(ray_origin, ray_direction, ray_t_min, RAY_T_MAX);

        if media.count > 0u {
            let surface_distance = select(RAY_T_MAX, ray.t, ray.kind != RAY_QUERY_INTERSECTION_NONE);
            let emission_points = select(BOUNCE_EMISSION_POINTS, CAMERA_EMISSION_POINTS, p_bounce == 0.0);
            let segment = sample_media(ray_origin, ray_direction, surface_distance, p_bounce, emission_points, &rng);
            radiance += throughput * segment.emission;
            if field_evaluations_spent() { break; }

            if segment.medium != NO_MEDIUM {
                if has_air() {
                    radiance += go_through_air(ray_origin - gone_before * ray_direction, ray_direction, gone_before + segment.distance, &throughput, &rng);
                    gone_before = 0.0;
                }
                ray_origin += ray_direction * segment.distance;
                throughput *= segment.albedo;

                let direct_lighting = sample_random_light(ray_origin, ray_direction, &rng);
                let phase = phase_function(segment.asymmetry, dot(ray_direction, direct_lighting.wi));
                var mis_weight = 1.0;
                if direct_lighting.brdf_rays_can_hit {
                    mis_weight = power_heuristic(1.0 / direct_lighting.inverse_solid_angle_pdf, phase);
                }
                radiance += mis_weight * throughput * direct_lighting.radiance * direct_lighting.inverse_pdf * phase;

                // The phase function is sampled exactly, so the throughput keeps its value
                let next_direction = sample_phase_function(segment.asymmetry, ray_direction, &rng);
                p_bounce = phase_function(segment.asymmetry, dot(ray_direction, next_direction));
                ray_direction = next_direction;
                // There is no surface here that the ray could meet again
                ray_t_min = 0.0;

                let rr = min(saturate(luminance(throughput)), 0.95);
                if !(rand_f(&rng) < rr) { break; }
                throughput /= rr;
                continue;
            }
        }

        if ray.kind != RAY_QUERY_INTERSECTION_NONE {
            var ray_hit = resolve_surface(ray).hit;
            let wo = -ray_direction;

            // A surface has two sides. The rasterizer does not draw the back of a one-sided surface,
            // so a camera ray goes on through it. Every other ray that arrives at a back is lit as
            // the rasterizer lights the back of a two-sided surface: with the normal turned round.
            let from_behind = dot(ray_hit.face_world_normal, wo) < 0.0;
            if from_behind && !ray_hit.double_sided && p_bounce == 0.0 {
                ray_origin = ray_hit.world_position + ray_hit.face_world_normal * ray_hit.ray_offset;
                ray_t_min = RAY_T_MIN;
                gone_before += ray.t;
                passed_backs++;
                if passed_backs > MAX_PASSED_BACKS {
                    atomicAdd(&status.passed_backs, 1u);
                    break;
                }
                continue;
            }
            // Only here is it known that the ray ends. One that leaves the scene has the light of the
            // air from the environment map
            if has_air() {
                radiance += go_through_air(ray_origin - gone_before * ray_direction, ray_direction, gone_before + ray.t, &throughput, &rng);
                gone_before = 0.0;
            }

            // The side the ray arrives at, and the shading normal on that side. Near a silhouette a
            // smooth normal may still lean away from the ray; that is not the other side.
            let near_side = select(ray_hit.face_world_normal, -ray_hit.face_world_normal, from_behind);
            if dot(ray_hit.world_normal, near_side) < 0.0 {
                ray_hit.world_normal = -ray_hit.world_normal;
            }
            let NdotV = max(dot(ray_hit.world_normal, wo), 0.0001);
            let F_ab = F_AB(ray_hit.material.perceptual_roughness, NdotV);

            // Emissive contribution
            var mis_weight = 1.0;
            // Light sampling picks an emitter by its front, so the back of a two-sided one is found
            // by this ray alone. So is all light of a surface that is a function.
            if p_bounce != 0.0 && !from_behind && ray_hit.surface == SURFACE_NONE { // Not first bounce
                let p_light = random_emissive_light_pdf(ray_hit, ray.t, NdotV);
                mis_weight = power_heuristic(p_bounce, p_light);
            }
            if (!from_behind || ray_hit.double_sided) && dot(ray_hit.world_normal, wo) > 0.0 {
                radiance += mis_weight * throughput * ray_hit.material.emissive;
            }

            // Sample direct lighting, but only if the surface is not mirror-like
            let is_perfectly_specular = ray_hit.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD && ray_hit.material.metallic > 0.9999;
            if !is_perfectly_specular {
                // The ray to the light starts clear of the surface, on the side it is seen from.
                let lit_position = ray_hit.world_position + near_side * ray_hit.ray_offset;
                let direct_lighting = sample_random_light(lit_position, ray_hit.world_normal, &rng);

                mis_weight = 1.0;
                if direct_lighting.brdf_rays_can_hit {
                    let pdf_of_bounce = brdf_pdf(wo, direct_lighting.wi, ray_hit.world_normal, ray_hit.material, F_ab);
                    mis_weight = power_heuristic(1.0 / direct_lighting.inverse_solid_angle_pdf, pdf_of_bounce);
                }

                let direct_lighting_brdf = evaluate_brdf(wo, direct_lighting.wi, ray_hit.world_normal, ray_hit.material, F_ab);
                radiance += mis_weight * throughput * direct_lighting.radiance * direct_lighting.inverse_pdf * direct_lighting_brdf;
            }

            // Sample new ray direction from the material BRDF for next bounce and apply BRDF
            let next_bounce = evaluate_and_sample_brdf(wo, ray_hit.world_normal, ray_hit.material, F_ab, &rng);
            if next_bounce.pdf == 0.0 { break; }
            ray_direction = next_bounce.wi;
            // The next ray starts clear of the surface, on the side it leaves from.
            let leaving_side = select(-1.0, 1.0, dot(near_side, ray_direction) >= 0.0);
            ray_origin = ray_hit.world_position + near_side * (leaving_side * ray_hit.ray_offset);
            ray_t_min = RAY_T_MIN;
            p_bounce = next_bounce.pdf;
            throughput *= next_bounce.throughput;

            // Russian roulette for early termination. The survival chance stays
            // below one, so a path between lossless mirrors also ends, and the
            // negated comparison ends a path whose throughput is not a number.
            let rr = min(saturate(luminance(throughput)), 0.95);
            if !(rand_f(&rng) < rr) { break; }
            throughput /= rr;
        } else {
            radiance += throughput * sample_environment_map_light(ray_direction);
            break;
        }
    }

    count_medium_problems();
    if cut_outs_spent { atomicAdd(&status.cut_outs, 1u); }
    if surface_with_wrong_value != SURFACE_NONE {
        atomicAdd(&status.wrong_surfaces, 1u);
        atomicMax(&status.wrong_surface, surface_with_wrong_value);
    }

    // Camera exposure
    radiance *= view.exposure;

    // Accumulation over time via running average
    let new_color = mix(old_color.rgb, radiance, 1.0 / (old_color.a + 1.0));
    textureStore(accumulation_texture, global_id.xy, vec4(new_color, old_color.a + 1.0));
    textureStore(view_output, global_id.xy, vec4(new_color, 1.0));
}

/// The light that the air adds to a ray over the `distance` metres to where it ends, and dims what comes
/// from there. Surfaces and media throw their shadows into the air.
fn go_through_air(origin: vec3<f32>, direction: vec3<f32>, distance: f32, throughput: ptr<function, vec3<f32>>, rng: ptr<function, u32>) -> vec3<f32> {
    let segment = sample_air(origin, direction, distance, rng);
    var light = segment.scattered;
    if any(segment.sunlit > vec3(0.0)) {
        let lit = origin + segment.sunlit_distance * direction;
        if !is_blocked(lit, air.to_sun, RAY_T_MIN, RAY_T_MAX) {
            var sunlit = segment.sunlit;
            if media.count > 0u { sunlit *= media_transmittance(lit, air.to_sun, RAY_T_MAX, rng); }
            light += sunlit;
        }
    }
    light *= *throughput;
    *throughput *= segment.transmittance;
    return light;
}

/// Adds what this path met in the media to the status, once for each kind of problem.
fn count_medium_problems() {
    if field_evaluations_spent() { atomicAdd(&status.field_evaluations, 1u); }
    for (var i = 0u; i < MAX_MEDIA; i++) {
        let problems = medium_problems[i];
        if problems == 0u { continue; }
        if (problems & PROBLEM_TRACKING_STEPS) != 0u { atomicAdd(&status.media[i].tracking_steps, 1u); }
        if (problems & PROBLEM_ABOVE_MAJORANT) != 0u { atomicAdd(&status.media[i].above_majorant, 1u); }
        if (problems & PROBLEM_INVALID_SAMPLE) != 0u { atomicAdd(&status.media[i].invalid_samples, 1u); }
        if (problems & PROBLEM_TOO_THICK) != 0u { atomicAdd(&status.media[i].too_thick, 1u); }
    }
}
