import package::scene::bindings::{trace_ray, resolve_ray_hit_full, material_ids, surfaces, transforms, ResolvedMaterial, ResolvedRayHitFull, SurfacePoint, SurfaceSample, SURFACE_FUNCTION, SURFACE_NONE};
import package::scene::surface_functions::surface_function;

enable wgpu_ray_query;

// Surfaces that a function describes, and the holes that it leaves in them. The acceleration
// structure knows no holes: a ray that meets one is traced again from there, with the same origin, so
// that its distances stay those of one ray.

// Holes that one ray goes through.
const MAX_CUT_OUTS = 64u;
const MAX_FINITE = 3.4e38;

/// The place in `surfaces` of a function that gave a value which is not allowed to the path of this
/// invocation, or SURFACE_NONE.
var<private> surface_with_wrong_value: u32 = SURFACE_NONE;
/// A ray of this invocation met more than MAX_CUT_OUTS holes.
var<private> cut_outs_spent: bool;

struct SurfaceHit {
    /// There is a hole here
    cut: bool,
    hit: ResolvedRayHitFull,
}

/// A number that is not one fails every comparison.
fn is_amount(v: vec3<f32>) -> bool {
    return all(v >= vec3(0.0)) && all(v <= vec3(MAX_FINITE));
}

fn is_valid(sample: SurfaceSample) -> bool {
    let normal_squared = dot(sample.world_normal, sample.world_normal);
    return is_amount(sample.base_color) && is_amount(sample.emission)
        && is_amount(vec3(sample.perceptual_roughness, sample.metallic, sample.reflectance))
        && normal_squared > 1.0e-12 && normal_squared <= MAX_FINITE;
}

/// What a ray hit, with the material of its function if it has one.
fn resolve_surface(ray: RayIntersection) -> SurfaceHit {
    var hit = resolve_ray_hit_full(ray);
    if hit.surface == SURFACE_NONE { return SurfaceHit(false, hit); }

    // The rows of the matrix are the world axes, so its columns are here one element of each row
    let transform = transforms[ray.instance_custom_data];
    let axes = transpose(mat3x3(transform[0].xyz, transform[1].xyz, transform[2].xyz));
    let scale = vec3(length(axes[0]), length(axes[1]), length(axes[2]));
    let point = SurfacePoint(
        hit.world_position,
        hit.local_position,
        mat3x3(axes[0] / scale.x, axes[1] / scale.y, axes[2] / scale.z),
        scale,
        hit.world_normal,
        hit.uv,
    );
    let sample = surface_function(surfaces[hit.surface].kind, hit.surface, point);
    if sample.cut { return SurfaceHit(true, hit); }
    if !is_valid(sample) {
        surface_with_wrong_value = hit.surface;
        return SurfaceHit(false, hit);
    }
    // The limits of a StandardMaterial
    let perceptual_roughness = min(sample.perceptual_roughness, 1.0);
    hit.material = ResolvedMaterial(
        sample.base_color,
        sample.emission,
        sample.reflectance,
        perceptual_roughness,
        perceptual_roughness * perceptual_roughness,
        min(sample.metallic, 1.0),
    );
    hit.world_normal = normalize(sample.world_normal);
    return SurfaceHit(false, hit);
}

/// Only a function leaves holes, so nothing else needs its material to find the first surface.
fn may_be_cut(ray: RayIntersection) -> bool {
    return ray.kind != RAY_QUERY_INTERSECTION_NONE
        && (material_ids[ray.instance_custom_data] & SURFACE_FUNCTION) != 0u;
}

/// The first surface on a ray, past the holes.
fn trace_to_surface(origin: vec3<f32>, direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32) -> RayIntersection {
    var ray = trace_ray(origin, direction, ray_t_min, ray_t_max, RAY_FLAG_NONE);
    for (var cut_outs = 0u; may_be_cut(ray); cut_outs++) {
        let surface = resolve_surface(ray);
        if !surface.cut { break; }
        if cut_outs == MAX_CUT_OUTS {
            cut_outs_spent = true;
            break;
        }
        let next_t_min = ray.t + surface.hit.ray_offset;
        // The negated comparison also ends a distance that is not a number
        if !(next_t_min < ray_t_max) {
            ray.kind = RAY_QUERY_INTERSECTION_NONE;
            break;
        }
        ray = trace_ray(origin, direction, next_t_min, ray_t_max, RAY_FLAG_NONE);
    }
    return ray;
}

/// Whether a surface lies on a ray. The ray to a light needs no more than that.
fn is_blocked(origin: vec3<f32>, direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32) -> bool {
    // Any hit will do, unless it is a hole
    let ray = trace_ray(origin, direction, ray_t_min, ray_t_max, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
    if ray.kind == RAY_QUERY_INTERSECTION_NONE { return false; }
    if !may_be_cut(ray) || !resolve_surface(ray).cut { return true; }
    return trace_to_surface(origin, direction, ray_t_min, ray_t_max).kind != RAY_QUERY_INTERSECTION_NONE;
}
