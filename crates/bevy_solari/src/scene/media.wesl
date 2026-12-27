import bevy_pbr::render::utils::{rand_f, rand_vec2f};
import bevy_render::maths::{PI, PI_2, orthonormalize};
import package::scene::bindings::{media, Medium, MAX_MEDIA, MEDIUM_SHAPE_SPHERE, MEDIUM_SHAPE_CYLINDER};

enable wgpu_ray_query;

// Every medium is even, so its light is known in closed form: over a length L inside, exp(-extinction * L)
// passes. Where media overlap, each acts as if it were alone, which is exact.

const NO_MEDIUM = 0xFFFFFFFFu;

/// What a ray meets on its way through the media, up to a surface.
struct MediaSegment {
    /// Where the light is scattered or absorbed, in metres along the ray, or the end of the segment
    distance: f32,
    /// The medium that does so, or NO_MEDIUM
    medium: u32,
    /// cd/m2
    emission: vec3<f32>,
}

/// Follows a ray for `end` metres, or to the first collision.
///
/// Each medium draws its own free flight and the nearest collision wins. The emission is that of the
/// path up to the collision: its mean over all flights is the emission dimmed by the media before it.
fn sample_media(origin: vec3<f32>, direction: vec3<f32>, end: f32, rng: ptr<function, u32>) -> MediaSegment {
    var segment = MediaSegment(end, NO_MEDIUM, vec3(0.0));
    var intervals: array<vec2<f32>, MAX_MEDIA>;

    for (var i = 0u; i < MAX_MEDIA; i++) {
        if i >= media.count { break; }
        let interval = medium_interval(media.items[i], origin, direction, end);
        intervals[i] = interval;

        let extinction = media.items[i].extinction;
        if extinction > 0.0 && interval.y > interval.x {
            // The limit keeps the logarithm of the largest random number, 1, finite
            let collision = interval.x - log(max(1.0 - rand_f(rng), 1.0e-10)) / extinction;
            if collision < interval.y && collision < segment.distance {
                segment.distance = collision;
                segment.medium = i;
            }
        }
    }

    for (var i = 0u; i < MAX_MEDIA; i++) {
        if i >= media.count { break; }
        let length_inside = max(min(intervals[i].y, segment.distance) - intervals[i].x, 0.0);
        segment.emission += media.items[i].emission * length_inside;
    }
    return segment;
}

/// The part of the light that all media let through over `distance` metres from `origin`.
fn media_transmittance(origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> f32 {
    var optical_depth = 0.0;
    for (var i = 0u; i < MAX_MEDIA; i++) {
        if i >= media.count { break; }
        let interval = medium_interval(media.items[i], origin, direction, distance);
        optical_depth += media.items[i].extinction * (interval.y - interval.x);
    }
    return exp(-optical_depth);
}

/// The part of the ray from 0 to `end` that lies in the bound, or two equal numbers.
/// The direction is not normalized in the space of the unit shape, so distances stay metres.
fn medium_interval(medium: Medium, origin: vec3<f32>, direction: vec3<f32>, end: f32) -> vec2<f32> {
    let from_center = origin - medium.center;
    let o = vec3(dot(medium.unit_from_world_x, from_center), dot(medium.unit_from_world_y, from_center), dot(medium.unit_from_world_z, from_center));
    let d = vec3(dot(medium.unit_from_world_x, direction), dot(medium.unit_from_world_y, direction), dot(medium.unit_from_world_z, direction));

    var interval = vec2(0.0, end);
    if medium.shape == MEDIUM_SHAPE_SPHERE {
        interval = clip_to_round(o, d, interval);
    } else if medium.shape == MEDIUM_SHAPE_CYLINDER {
        interval = clip_to_round(vec3(o.x, 0.0, o.z), vec3(d.x, 0.0, d.z), interval);
        interval = clip_to_slab(o.y, d.y, interval);
    } else {
        interval = clip_to_slab(o.x, d.x, interval);
        interval = clip_to_slab(o.y, d.y, interval);
        interval = clip_to_slab(o.z, d.z, interval);
    }
    // The negated comparison also ends an interval that is not a number
    if !(interval.y > interval.x) { return vec2(0.0); }
    return interval;
}

/// Clips to |o + t d| < 1. Measured from the point nearest to the centre, which keeps the precision of
/// a bound that is small for its distance.
fn clip_to_round(o: vec3<f32>, d: vec3<f32>, interval: vec2<f32>) -> vec2<f32> {
    let speed_squared = dot(d, d);
    // Along the axis of a cylinder, the distance to it does not change
    if !(speed_squared > 1.0e-30) {
        return select(vec2<f32>(0.0), interval, dot(o, o) < 1.0);
    }
    let nearest = -dot(o, d) / speed_squared;
    let offset = o + nearest * d;
    let inside = 1.0 - dot(offset, offset);
    if !(inside > 0.0) { return vec2(0.0); }
    let half_length = sqrt(inside / speed_squared);
    return vec2(max(interval.x, nearest - half_length), min(interval.y, nearest + half_length));
}

/// Clips to -1 < o + t d < 1.
fn clip_to_slab(o: f32, d: f32, interval: vec2<f32>) -> vec2<f32> {
    if !(abs(d) > 1.0e-20) {
        return select(vec2<f32>(0.0), interval, abs(o) < 1.0);
    }
    let a = (-1.0 - o) / d;
    let b = (1.0 - o) / d;
    return vec2(max(interval.x, min(a, b)), min(interval.y, max(a, b)));
}

/// Henyey-Greenstein, per steradian. `cos_theta` is between the directions of travel before and after.
fn phase_function(asymmetry: f32, cos_theta: f32) -> f32 {
    let g = asymmetry;
    // At least (1 - 0.95)^2
    let s = 1.0 + g * g - 2.0 * g * cos_theta;
    return (1.0 - g * g) / (4.0 * PI * s * sqrt(s));
}

/// A direction of travel after a scattering, with `phase_function` as its density.
fn sample_phase_function(asymmetry: f32, direction: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let random = rand_vec2f(rng);
    let g = asymmetry;
    var cos_theta = 1.0 - 2.0 * random.x;
    if g != 0.0 {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * random.x);
        cos_theta = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let phi = PI_2 * random.y;
    return normalize(orthonormalize(direction) * vec3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta));
}
