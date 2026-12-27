import bevy_pbr::render::utils::{rand_f, rand_vec2f};
import bevy_render::maths::{PI, PI_2, orthonormalize};
import package::scene::bindings::{media, light_sources, RAY_T_MAX, Medium, MediumSample, MAX_MEDIA, MEDIUM_KIND_EVEN, MEDIUM_SHAPE_SPHERE, MEDIUM_SHAPE_CYLINDER};
import package::scene::air::{has_air, air_transmittance};
import package::scene::media_fields::{medium_field, medium_majorant};

enable wgpu_ray_query;

// Where media overlap, each acts as if it were alone, which is exact.
//
// The light of an even medium is known in closed form: over a length L inside, exp(-extinction * L)
// passes. The extinction of any other medium is a function that is known only point by point, and
// `medium_majorant` limits it. The ray is stepped as through an even medium of that extinction, and
// at each step the part that the medium lacks does nothing. The result is exact in the mean for
// every majorant that the extinction does not exceed (Novak et al., Monte Carlo Methods for
// Volumetric Light Transport Simulation, 2018).

const NO_MEDIUM = 0xFFFFFFFFu;

// The mean number of steps is the majorant times the length, so a path through the largest optical
// depth has 256 of them, and more than 512 with a chance below 1e-44.
const MAX_MAJORANT_DEPTH = 256.0;
const MAX_TRACKING_STEPS = 512u;
// Calls of `medium_field` in one path: sixteen rays through the largest optical depth. A path that
// scatters often in a dense medium starts most of its rays inside it, and spends a few hundred.
const MAX_FIELD_EVALUATIONS = 4096u;
// Points at which a camera ray, and every later one, reads the emission of a medium.
const CAMERA_EMISSION_POINTS = 4u;
const BOUNCE_EMISSION_POINTS = 1u;
// The extinction may exceed the majorant by the rounding of the two.
const MAJORANT_TOLERANCE = 1.0001;

// Bits of `medium_problems`, in the order of `MediumStatus` in `pathtracer.wesl`.
const PROBLEM_TRACKING_STEPS = 1u;
const PROBLEM_ABOVE_MAJORANT = 2u;
const PROBLEM_INVALID_SAMPLE = 4u;
const PROBLEM_TOO_THICK = 8u;

/// The problems that the path of this invocation met in each medium.
var<private> medium_problems: array<u32, MAX_MEDIA>;
/// The calls of `medium_field` in the path of this invocation.
var<private> field_evaluations: u32;

/// What a ray meets on its way through the media, up to a surface.
struct MediaSegment {
    /// Where the light is scattered or absorbed, in metres along the ray, or the end of the segment
    distance: f32,
    /// The medium that does so, or NO_MEDIUM
    medium: u32,
    /// Of that medium at that point
    asymmetry: f32,
    albedo: vec3<f32>,
    /// cd/m2
    emission: vec3<f32>,
}

/// The part of a ray inside a medium that a function describes.
struct FieldRay {
    medium: u32,
    majorant: f32,
    /// In metres
    length: f32,
    /// Where the ray enters, and its direction per metre, in local metres of the bound
    entry: vec3<f32>,
    direction: vec3<f32>,
}

/// Follows a ray for `end` metres, or to the first collision.
///
/// Each medium draws its own free flight and the nearest collision wins. The emission is that of the
/// path up to the collision: its mean over all flights is the emission dimmed by the media before it.
///
/// `direction_pdf` is the density per steradian with which a scattering at `origin` chose the
/// direction, or 0 for a ray of the camera. The emission of a medium that is a light source is
/// weighted with it, because `sample_medium_light` finds the same light.
fn sample_media(origin: vec3<f32>, direction: vec3<f32>, end: f32, direction_pdf: f32, emission_points: u32, rng: ptr<function, u32>) -> MediaSegment {
    var segment = MediaSegment(end, NO_MEDIUM, 0.0, vec3(0.0), vec3(0.0));
    var intervals: array<vec2<f32>, MAX_MEDIA>;

    for (var i = 0u; i < MAX_MEDIA; i++) {
        if i >= media.count { break; }
        let interval = medium_interval(media.items[i], origin, direction, end);
        intervals[i] = interval;
        if !(interval.y > interval.x) { continue; }

        if media.items[i].kind != MEDIUM_KIND_EVEN {
            // A collision behind the nearest one so far does not count, so the ray ends there
            let clipped = vec2(interval.x, min(interval.y, segment.distance));
            if clipped.y > clipped.x {
                track_collision(field_ray(i, origin, direction, clipped), clipped.x, &segment, rng);
            }
            continue;
        }

        let extinction = media.items[i].extinction;
        if extinction > 0.0 {
            let collision = interval.x + free_flight(extinction, rng);
            if collision < interval.y && collision < segment.distance {
                segment.distance = collision;
                segment.medium = i;
                segment.asymmetry = media.items[i].asymmetry;
                segment.albedo = media.items[i].albedo;
            }
        }
    }

    for (var i = 0u; i < MAX_MEDIA; i++) {
        if i >= media.count { break; }
        let inside = vec2(intervals[i].x, min(intervals[i].y, segment.distance));
        if !(inside.y > inside.x) { continue; }
        var emission: vec3<f32>;
        if media.items[i].kind == MEDIUM_KIND_EVEN {
            emission = media.items[i].emission * (inside.y - inside.x);
        } else {
            emission = field_emission(field_ray(i, origin, direction, inside), emission_points, rng);
        }
        if !any(emission > vec3(0.0)) { continue; }
        // The bound is small for the air, so its near side stands for all of it
        if has_air() { emission *= air_transmittance(origin, direction, inside.x); }
        segment.emission += gathered_emission_weight(i, origin, direction, direction_pdf) * emission;
    }
    return segment;
}

// A medium that is a light source is sampled through a point chosen evenly in its bound. The ray
// goes on through the whole bound, so the light has no 1 / distance^2, and the density of the ray's
// direction is the volume that a cone about it cuts out of the bound: the integral of t^2 / volume
// over the interval inside. This holds for a position inside the bound too.

/// The part of the emission of medium `i` on a ray that counts, where the ray was not aimed at it.
/// The power heuristic, as `power_heuristic(direction_pdf, light density)`. The light samples have
/// the rest.
fn gathered_emission_weight(i: u32, origin: vec3<f32>, direction: vec3<f32>, direction_pdf: f32) -> f32 {
    if !(direction_pdf > 0.0) || media.items[i].light_volume == 0.0 { return 1.0; }
    let interval = medium_interval(media.items[i], origin, direction, RAY_T_MAX);
    let light_pdf = medium_light_pdf(i, interval) / f32(arrayLength(&light_sources));
    let ratio = light_pdf / direction_pdf;
    return 1.0 / (1.0 + ratio * ratio);
}

/// The density per steradian of a direction from `medium_light_direction`, once medium `i` is
/// chosen. `interval` is where the ray is inside the bound, whatever surface stands before it.
fn medium_light_pdf(i: u32, interval: vec2<f32>) -> f32 {
    let t2 = interval.x * interval.x + interval.x * interval.y + interval.y * interval.y;
    return (interval.y - interval.x) * t2 / (3.0 * media.items[i].light_volume);
}

/// The direction from `origin` to a point chosen evenly in the bound of medium `i`.
fn medium_light_direction(i: u32, origin: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let medium = media.items[i];
    let random = rand_vec2f(rng);
    let along = 2.0 * rand_f(rng) - 1.0;
    let phi = PI_2 * random.x;

    var point: vec3<f32>;
    if medium.shape == MEDIUM_SHAPE_SPHERE {
        let radius = pow(random.y, 1.0 / 3.0);
        let ring = radius * sqrt(max(1.0 - along * along, 0.0));
        point = vec3(ring * cos(phi), radius * along, ring * sin(phi));
    } else if medium.shape == MEDIUM_SHAPE_CYLINDER {
        let ring = sqrt(random.y);
        point = vec3(ring * cos(phi), along, ring * sin(phi));
    } else {
        point = vec3(2.0 * random - 1.0, along);
    }
    return normalize(medium.center - origin + from_unit(medium, point));
}

/// The light of medium `i` alone that arrives at `origin` from the part `interval` of a ray: its
/// emission at one random point, dimmed by all media on the way.
fn medium_light_radiance(i: u32, origin: vec3<f32>, direction: vec3<f32>, interval: vec2<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let chord = interval.y - interval.x;
    if !(chord > 0.0) || field_evaluations_spent() { return vec3(0.0); }
    let travelled = rand_f(rng) * chord;
    var emission = media.items[i].emission;
    if media.items[i].kind != MEDIUM_KIND_EVEN {
        emission = evaluate_field(field_ray(i, origin, direction, interval), travelled).emission;
    }
    if !any(emission > vec3(0.0)) { return vec3(0.0); }
    return emission * chord * transmittance(origin, direction, interval.x + travelled, rng);
}

/// The part of the light that the media and the air let through over `distance` metres from `origin`.
fn transmittance(origin: vec3<f32>, direction: vec3<f32>, distance: f32, rng: ptr<function, u32>) -> vec3<f32> {
    var passed = vec3(1.0);
    if media.count > 0u { passed *= media_transmittance(origin, direction, distance, rng); }
    if has_air() { passed *= air_transmittance(origin, direction, distance); }
    return passed;
}

/// The part of the light that all media let through over `distance` metres from `origin`. Exact for
/// even media, and a random number with the right mean for the others.
fn media_transmittance(origin: vec3<f32>, direction: vec3<f32>, distance: f32, rng: ptr<function, u32>) -> f32 {
    var optical_depth = 0.0;
    var tracked = 1.0;
    for (var i = 0u; i < MAX_MEDIA; i++) {
        if i >= media.count { break; }
        let interval = medium_interval(media.items[i], origin, direction, distance);
        if !(interval.y > interval.x) { continue; }
        if media.items[i].kind == MEDIUM_KIND_EVEN {
            optical_depth += media.items[i].extinction * (interval.y - interval.x);
        } else if tracked > 0.0 {
            tracked *= track_transmittance(field_ray(i, origin, direction, interval), rng);
        }
    }
    return exp(-optical_depth) * tracked;
}

/// The path has no calls of `medium_field` left. Its light is then incomplete.
fn field_evaluations_spent() -> bool {
    return field_evaluations >= MAX_FIELD_EVALUATIONS;
}

/// The length of a free flight through an even extinction.
/// The limit keeps the logarithm of the largest random number, 1, finite.
fn free_flight(extinction: f32, rng: ptr<function, u32>) -> f32 {
    return -log(max(1.0 - rand_f(rng), 1.0e-10)) / extinction;
}

/// The ray over an interval of `medium_interval`. The majorant is 0 where it cannot be followed.
fn field_ray(i: u32, origin: vec3<f32>, direction: vec3<f32>, interval: vec2<f32>) -> FieldRay {
    let medium = media.items[i];
    let entry = to_unit(medium, origin - medium.center) + interval.x * to_unit(medium, direction);
    var ray = FieldRay(i, medium_majorant(medium.kind, i), interval.y - interval.x, entry * medium.half_size, to_unit(medium, direction) * medium.half_size);
    if !(is_number(ray.majorant) && ray.majorant >= 0.0) {
        medium_problems[i] |= PROBLEM_INVALID_SAMPLE;
        ray.majorant = 0.0;
    } else if ray.majorant * ray.length > MAX_MAJORANT_DEPTH {
        medium_problems[i] |= PROBLEM_TOO_THICK;
        ray.majorant = 0.0;
    }
    return ray;
}

/// Delta tracking: puts the first collision on the ray into `segment`. `start` is the distance at
/// which the ray enters.
fn track_collision(ray: FieldRay, start: f32, segment: ptr<function, MediaSegment>, rng: ptr<function, u32>) {
    if !(ray.majorant > 0.0) { return; }
    var travelled = 0.0;
    for (var i = 0u; i < MAX_TRACKING_STEPS; i++) {
        travelled += free_flight(ray.majorant, rng);
        if !(travelled < ray.length) || field_evaluations_spent() { return; }
        let sample = evaluate_field(ray, travelled);
        if rand_f(rng) * ray.majorant < sample.extinction {
            (*segment).distance = start + travelled;
            (*segment).medium = ray.medium;
            (*segment).asymmetry = sample.asymmetry;
            (*segment).albedo = sample.albedo;
            return;
        }
    }
    medium_problems[ray.medium] |= PROBLEM_TRACKING_STEPS;
}

/// Ratio tracking: the light that passes the whole ray.
fn track_transmittance(ray: FieldRay, rng: ptr<function, u32>) -> f32 {
    if !(ray.majorant > 0.0) { return 1.0; }
    var transmittance = 1.0;
    var travelled = 0.0;
    for (var i = 0u; i < MAX_TRACKING_STEPS; i++) {
        travelled += free_flight(ray.majorant, rng);
        if !(travelled < ray.length) || field_evaluations_spent() { return transmittance; }
        transmittance *= 1.0 - evaluate_field(ray, travelled).extinction / ray.majorant;
        if !(transmittance > 0.0) { return 0.0; }
    }
    medium_problems[ray.medium] |= PROBLEM_TRACKING_STEPS;
    return transmittance;
}

/// The emission along the whole ray, from one random point in each of `points` equal parts.
fn field_emission(ray: FieldRay, points: u32, rng: ptr<function, u32>) -> vec3<f32> {
    var emission = vec3(0.0);
    let part = ray.length / f32(points);
    for (var i = 0u; i < CAMERA_EMISSION_POINTS; i++) {
        if i >= points || field_evaluations_spent() { break; }
        emission += evaluate_field(ray, (f32(i) + rand_f(rng)) * part).emission * part;
    }
    return emission;
}

/// The medium at `travelled` metres from where the ray enters. A value that is not allowed becomes a
/// medium that does nothing, and is counted.
fn evaluate_field(ray: FieldRay, travelled: f32) -> MediumSample {
    field_evaluations++;
    var sample = medium_field(media.items[ray.medium].kind, ray.medium, ray.entry + travelled * ray.direction);

    let numbers = is_number(sample.extinction) && is_number(sample.asymmetry) && are_numbers(sample.albedo) && are_numbers(sample.emission);
    let in_range = sample.extinction >= 0.0 && abs(sample.asymmetry) <= 0.95
        && all(sample.albedo >= vec3(0.0)) && all(sample.albedo <= vec3(1.0)) && all(sample.emission >= vec3(0.0));
    if !(numbers && in_range) {
        medium_problems[ray.medium] |= PROBLEM_INVALID_SAMPLE;
        return MediumSample(0.0, 0.0, vec3(0.0), vec3(0.0));
    }
    // Without a majorant the ray was refused, or the medium only emits
    if sample.extinction > ray.majorant * MAJORANT_TOLERANCE && (medium_problems[ray.medium] & PROBLEM_TOO_THICK) == 0u {
        medium_problems[ray.medium] |= PROBLEM_ABOVE_MAJORANT;
    }
    sample.extinction = min(sample.extinction, ray.majorant);
    // The inverse of the phase function divides by it
    if abs(sample.asymmetry) < 0.001 { sample.asymmetry = 0.0; }
    return sample;
}

/// By the bits: a comparison with a value that is not a number may be optimized away.
fn is_number(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7F800000u) != 0x7F800000u;
}

fn are_numbers(value: vec3<f32>) -> bool {
    return is_number(value.x) && is_number(value.y) && is_number(value.z);
}

/// A vector of the world in the space of the unit shape.
fn to_unit(medium: Medium, vector: vec3<f32>) -> vec3<f32> {
    return vec3(dot(medium.unit_from_world_x, vector), dot(medium.unit_from_world_y, vector), dot(medium.unit_from_world_z, vector));
}

/// A vector in the space of the unit shape, in the world: the inverse of `to_unit`.
fn from_unit(medium: Medium, vector: vec3<f32>) -> vec3<f32> {
    let x = cross(medium.unit_from_world_y, medium.unit_from_world_z);
    let y = cross(medium.unit_from_world_z, medium.unit_from_world_x);
    let z = cross(medium.unit_from_world_x, medium.unit_from_world_y);
    return (vector.x * x + vector.y * y + vector.z * z) / dot(medium.unit_from_world_x, x);
}

/// The part of the ray from 0 to `end` that lies in the bound, or two equal numbers.
/// The direction is not normalized in the space of the unit shape, so distances stay metres.
fn medium_interval(medium: Medium, origin: vec3<f32>, direction: vec3<f32>, end: f32) -> vec2<f32> {
    let o = to_unit(medium, origin - medium.center);
    let d = to_unit(medium, direction);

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
