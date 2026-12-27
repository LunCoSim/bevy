import bevy_pbr::render::pbr_functions::calculate_tbn_mikktspace;
import bevy_render::maths::affine3_to_square;

enable wgpu_ray_query;
enable wgpu_binding_array;

struct InstanceGeometryIds {
    vertex_buffer_id: u32,
    vertex_buffer_offset: u32,
    index_buffer_id: u32,
    index_buffer_offset: u32,
    triangle_count: u32,
}

struct VertexBuffer { vertices: array<PackedVertex> }

struct IndexBuffer { indices: array<u32> }

struct PackedVertex {
    a: vec4<f32>,
    b: vec4<f32>,
    tangent: vec4<f32>,
}

struct Vertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    tangent: vec4<f32>,
}

fn unpack_vertex(packed: PackedVertex) -> Vertex {
    var vertex: Vertex;
    vertex.position = packed.a.xyz;
    vertex.normal = vec3(packed.a.w, packed.b.xy);
    vertex.uv = packed.b.zw;
    vertex.tangent = packed.tangent;
    return vertex;
}

struct Material {
    normal_map_texture_id: u32,
    base_color_texture_id: u32,
    emissive_texture_id: u32,
    metallic_roughness_texture_id: u32,

    base_color: vec3<f32>,
    perceptual_roughness: f32,
    emissive: vec3<f32>,
    metallic: f32,
    flags: u32,
    _padding0: u32,
    _padding1: u32,
    reflectance: f32,
}

/// The material is drawn on both of its sides (`StandardMaterial::double_sided`).
const MATERIAL_DOUBLE_SIDED = 1u;

const TEXTURE_MAP_NONE = 0xFFFFFFFFu;

/// The bit of `material_ids` that says the rest is a place in `surfaces`, not in `materials`.
const SURFACE_FUNCTION = 0x80000000u;
const SURFACE_NONE = 0xFFFFFFFFu;
/// `flags` of a `Surface`: it is drawn on both of its sides.
const SURFACE_DOUBLE_SIDED = 1u;

/// A surface that a function in `surface_functions.wesl` describes. `GpuSurface` in
/// `binder/instances.rs` has the same layout.
struct Surface {
    /// Selects the function
    kind: u32,
    flags: u32,
    _padding0: u32,
    _padding1: u32,
    /// The parameters of the function. As bits, because they may hold integers
    parameters: array<vec4<u32>, 32>,
}

/// Where a ray meets a surface that is a function.
struct SurfacePoint {
    world_position: vec3<f32>,
    /// In the units and axes of the mesh
    local_position: vec3<f32>,
    /// The directions of the mesh's axes in the world, each of length 1
    world_from_local: mat3x3<f32>,
    /// World units per unit of the mesh, along each of its axes
    local_scale: vec3<f32>,
    /// The smooth normal of the mesh, on its front, of length 1
    world_normal: vec3<f32>,
    uv: vec2<f32>,
}

/// What the function gives for that point.
struct SurfaceSample {
    /// There is a hole here
    cut: bool,
    base_color: vec3<f32>,
    perceptual_roughness: f32,
    metallic: f32,
    reflectance: f32,
    /// On the front, like `SurfacePoint::world_normal`
    world_normal: vec3<f32>,
    /// cd/m2
    emission: vec3<f32>,
}

const MIRROR_ROUGHNESS_THRESHOLD = 0.001f;

struct LightSource {
    kind: u32, // 1 bit for kind, 31 bits for extra data
    id: u32,
}

// An even kind is an emissive mesh. The other kinds are odd.
const LIGHT_SOURCE_KIND_EMISSIVE_MESH = 0u;
const LIGHT_SOURCE_KIND_DIRECTIONAL = 1u;
const LIGHT_SOURCE_KIND_LOCAL_SPHERE = 3u; // point and spot lights
const LIGHT_SOURCE_KIND_LOCAL_RECT = 5u;
const LIGHT_SOURCE_KIND_NONE = 7u; // the one element of a scene without lights
const LIGHT_SOURCE_KIND_MEDIUM = 9u; // `id` is a place in `media.items`

struct DirectionalLight {
    direction_to_light: vec3<f32>,
    cos_theta_max: f32,
    luminance: vec3<f32>,
    inverse_pdf: f32,
}

/// A point, spot or rectangle light: `GpuLocalLight` in `binder/lights.rs`.
struct LocalLight {
    position: vec3<f32>,
    radius: f32,
    intensity: vec3<f32>, // cd for a point or spot light, cd/m2 for a rectangle
    inverse_square_range: f32,
    direction: vec3<f32>,
    spot_scale: f32,
    half_x: vec3<f32>,
    spot_offset: f32,
    half_y: vec3<f32>,
    shadow_near: f32,
}

struct EnvironmentMapLight {
    light_from_world: mat3x3<f32>,
    intensity: f32,
}

const LIGHT_NOT_PRESENT_THIS_FRAME = 0xFFFFFFFFu;

@group(0) @binding(0) var<storage> vertex_buffers: binding_array<VertexBuffer>;
@group(0) @binding(1) var<storage> index_buffers: binding_array<IndexBuffer>;
@group(0) @binding(2) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(3) var samplers: binding_array<sampler>;
@group(0) @binding(4) var<storage> materials: array<Material>;
@group(0) @binding(5) var tlas: acceleration_structure;
@group(0) @binding(6) var previous_frame_tlas: acceleration_structure;
@group(0) @binding(7) var<storage> transforms: array<mat3x4<f32>>;
@group(0) @binding(8) var<storage> previous_frame_transforms: array<mat3x4<f32>>;
@group(0) @binding(9) var<storage> geometry_ids: array<InstanceGeometryIds>;
/// Places in `materials`, or in `surfaces` with SURFACE_FUNCTION.
@group(0) @binding(10) var<storage> material_ids: array<u32>;
@group(0) @binding(11) var<storage> light_sources: array<LightSource>;
@group(0) @binding(12) var<storage> directional_lights: array<DirectionalLight>;
@group(0) @binding(13) var<storage> previous_frame_light_id_translations: array<u32>;
@group(0) @binding(14) var brdf_dfg_lut: texture_2d<f32>;
@group(0) @binding(15) var brdf_dfg_lut_sampler: sampler;
@group(0) @binding(16) var environment_map: texture_cube<f32>;
@group(0) @binding(17) var environment_map_sampler: sampler;
@group(0) @binding(18) var<storage> environment_map_light: EnvironmentMapLight;
@group(0) @binding(19) var<storage> local_lights: array<LocalLight>;
@group(0) @binding(20) var<storage> media: Media;
/// The parameters of the functions in `media_fields.wesl`, one block for each of `media.items`. As
/// bits, because a block may hold integers.
@group(0) @binding(21) var<storage> medium_parameters: array<array<vec4<u32>, 32>, MAX_MEDIA>;
@group(0) @binding(22) var<storage> surfaces: array<Surface>;
@group(0) @binding(23) var<storage> air: Air;
/// The rows of the table of transmittance and then those of multiple scattering. The fourth number
/// is not used.
@group(0) @binding(24) var<storage> air_tables: array<vec4<f32>>;

const MAX_MEDIA = 32u;
const MEDIUM_SHAPE_SPHERE = 0u;
const MEDIUM_SHAPE_CYLINDER = 1u;
const MEDIUM_SHAPE_CUBOID = 2u;

// A medium with the values of its `Medium`. Every other kind names a function in `media_fields.wesl`.
const MEDIUM_KIND_EVEN = 0u;

/// A medium in a bound. `GpuMedium` in `binder/media.rs` has the same layout.
/// Extinction, asymmetry, albedo and emission are those of an even medium.
struct Medium {
    /// The rows of the matrix from the world to the space in which the bound is the unit sphere,
    /// the cylinder of radius 1 and height -1 to 1 about Y, or the cube from -1 to 1
    unit_from_world_x: vec3<f32>,
    shape: u32,
    unit_from_world_y: vec3<f32>,
    /// 1/m
    extinction: f32,
    unit_from_world_z: vec3<f32>,
    /// The Henyey-Greenstein g: 0, or at least 0.001 away from it
    asymmetry: f32,
    center: vec3<f32>,
    kind: u32,
    albedo: vec3<f32>,
    /// The volume of the bound in the world, in m3, if the medium is one of `light_sources`, else 0
    light_volume: f32,
    /// cd/m2 per metre of path
    emission: vec3<f32>,
    /// Half the size of the bound along its local axes, in local metres
    half_size: vec3<f32>,
}

/// A medium at one point. The units are those of `Medium`.
struct MediumSample {
    extinction: f32,
    asymmetry: f32,
    albedo: vec3<f32>,
    emission: vec3<f32>,
}

struct Media {
    count: u32,
    items: array<Medium, MAX_MEDIA>,
}

/// The air of a planet: `GpuAir` in `binder/air.rs`. Lengths are in metres and coefficients in 1/m at
/// the datum, where the densities are 1. `air.wesl` has the model.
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

const RAY_T_MIN = 0.001f;
// Farther than the Moon is from the Earth: a scene's far bodies are geometry like its near ones.
const RAY_T_MAX = 1.0e9f;
// A single-precision position is exact to a few units in the last place of its largest coordinate,
// in the world and in its mesh: 32 of them are 4 parts in a million. A ray that leaves a surface
// starts that far off it, and never less than RAY_T_MIN, or it would start under the surface a few
// kilometres from the origin and meet it again (Waechter and Binder, Ray Tracing Gems, chapter 6).
const RAY_OFFSET_PER_UNIT = 4.0e-6f;

fn largest_coordinate(v: vec3<f32>) -> f32 {
    let a = abs(v);
    return max(a.x, max(a.y, a.z));
}

const RAY_NO_CULL = 0xFFu;

fn trace_ray(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, RAY_NO_CULL, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, ray);
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq);
}

fn trace_ray_previous_frame(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, RAY_NO_CULL, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, previous_frame_tlas, ray);
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq);
}

fn sample_texture(id: u32, uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(textures[id], samplers[id], uv, 0.0).rgb; // TODO: Mipmap
}

struct ResolvedMaterial {
    base_color: vec3<f32>,
    emissive: vec3<f32>,
    reflectance: f32,
    perceptual_roughness: f32,
    roughness: f32,
    metallic: f32,
}

struct ResolvedRayHitFull {
    world_position: vec3<f32>,
    previous_frame_world_position: vec3<f32>,
    world_normal: vec3<f32>,
    geometric_world_normal: vec3<f32>,
    world_tangent: vec4<f32>,
    uv: vec2<f32>,
    triangle_area: f32,
    triangle_count: u32,
    material: ResolvedMaterial,
    /// How far off `world_position`, along the geometric normal, a ray starts to be clear of this surface.
    ray_offset: f32,
    /// The triangle's own normal, on the side its winding makes its front.
    face_world_normal: vec3<f32>,
    /// The material is drawn on both of its sides.
    double_sided: bool,
    /// The place in `surfaces`, or SURFACE_NONE. `material` is then black: `surfaces.wesl` has the
    /// function that gives it.
    surface: u32,
    /// In the units and axes of the mesh.
    local_position: vec3<f32>,
}

fn resolve_material(material: Material, uv: vec2<f32>) -> ResolvedMaterial {
    var m: ResolvedMaterial;

    m.base_color = material.base_color.rgb;
    if material.base_color_texture_id != TEXTURE_MAP_NONE {
        m.base_color *= sample_texture(material.base_color_texture_id, uv);
    }

    m.emissive = material.emissive.rgb;
    if material.emissive_texture_id != TEXTURE_MAP_NONE {
        m.emissive *= sample_texture(material.emissive_texture_id, uv);
    }

    m.reflectance = material.reflectance;

    m.perceptual_roughness = material.perceptual_roughness;
    m.metallic = material.metallic;
    if material.metallic_roughness_texture_id != TEXTURE_MAP_NONE {
        let metallic_roughness = sample_texture(material.metallic_roughness_texture_id, uv);
        m.perceptual_roughness *= metallic_roughness.g;
        m.metallic *= metallic_roughness.b;
    }

    m.roughness = m.perceptual_roughness * m.perceptual_roughness;

    return m;
}

fn resolve_ray_hit_full(ray_hit: RayIntersection) -> ResolvedRayHitFull {
    let barycentrics = vec3(1.0 - ray_hit.barycentrics.x - ray_hit.barycentrics.y, ray_hit.barycentrics);
    return resolve_triangle_data_full(ray_hit.instance_custom_data, ray_hit.primitive_index, barycentrics);
}

fn load_vertices(instance_geometry_ids: InstanceGeometryIds, triangle_id: u32) -> array<Vertex, 3> {
    let index_buffer = &index_buffers[instance_geometry_ids.index_buffer_id].indices;
    let vertex_buffer = &vertex_buffers[instance_geometry_ids.vertex_buffer_id].vertices;

    let indices_i = (triangle_id * 3u) + vec3(0u, 1u, 2u) + instance_geometry_ids.index_buffer_offset;
    let indices = vec3((*index_buffer)[indices_i.x], (*index_buffer)[indices_i.y], (*index_buffer)[indices_i.z]) + instance_geometry_ids.vertex_buffer_offset;

    return array<Vertex, 3>(
        unpack_vertex((*vertex_buffer)[indices.x]),
        unpack_vertex((*vertex_buffer)[indices.y]),
        unpack_vertex((*vertex_buffer)[indices.z])
    );
}

fn transform_positions(transform: mat4x4<f32>, vertices: array<Vertex, 3>) -> array<vec3<f32>, 3> {
    return array<vec3<f32>, 3>(
        (transform * vec4(vertices[0].position, 1.0)).xyz,
        (transform * vec4(vertices[1].position, 1.0)).xyz,
        (transform * vec4(vertices[2].position, 1.0)).xyz
    );
}

fn resolve_triangle_data_full(instance_id: u32, triangle_id: u32, barycentrics: vec3<f32>) -> ResolvedRayHitFull {
    let material_id = material_ids[instance_id];
    let is_function = (material_id & SURFACE_FUNCTION) != 0u;
    let surface = select(SURFACE_NONE, material_id & ~SURFACE_FUNCTION, is_function);
    let material = materials[select(material_id, 0u, is_function)];

    let transform = affine3_to_square(transforms[instance_id]);
    let previous_frame_transform = affine3_to_square(previous_frame_transforms[instance_id]);

    let instance_geometry_ids = geometry_ids[instance_id];
    let vertices = load_vertices(instance_geometry_ids, triangle_id);

    let world_vertices = transform_positions(transform, vertices);
    let world_position = mat3x3(world_vertices[0], world_vertices[1], world_vertices[2]) * barycentrics;

    let previous_frame_world_vertices = transform_positions(previous_frame_transform, vertices);
    let previous_frame_world_position = mat3x3(previous_frame_world_vertices[0], previous_frame_world_vertices[1], previous_frame_world_vertices[2]) * barycentrics;

    let uv = mat3x2(vertices[0].uv, vertices[1].uv, vertices[2].uv) * barycentrics;

    let transform_3x3 = mat3x3(transform[0].xyz, transform[1].xyz, transform[2].xyz);

    let cofactor = mat3x3(cross(transform_3x3[1], transform_3x3[2]), cross(transform_3x3[2], transform_3x3[0]), cross(transform_3x3[0], transform_3x3[1]));
    let determinant = dot(transform_3x3[0], cofactor[0]);
    let determinant_sign = select(sign(determinant), 1.0, determinant == 0.0);

    let local_tangent = mat3x3(vertices[0].tangent.xyz, vertices[1].tangent.xyz, vertices[2].tangent.xyz) * barycentrics;
    let world_tangent = vec4(normalize(transform_3x3 * local_tangent), vertices[0].tangent.w * determinant_sign);

    let local_normal = mat3x3(vertices[0].normal, vertices[1].normal, vertices[2].normal) * barycentrics; // TODO: Use barycentric lerp, ray_hit.object_to_world, cross product geo normal
    var world_normal = normalize(determinant_sign * (cofactor * local_normal));

    let geometric_world_normal = world_normal;
    let local_face_normal = cross(vertices[1].position - vertices[0].position, vertices[2].position - vertices[0].position);
    let face_world_normal = normalize(determinant_sign * (cofactor * local_face_normal));
    if !is_function && material.normal_map_texture_id != TEXTURE_MAP_NONE {
        let TBN = calculate_tbn_mikktspace(world_normal, world_tangent);
        let T = TBN[0];
        let B = TBN[1];
        let N = TBN[2];
        var Nt = sample_texture(material.normal_map_texture_id, uv) * 2.0 - 1.0;
        Nt.z = sqrt(max(1.0 - dot(Nt.xy, Nt.xy), 0.0)); // Reconstruct Z to support two-channel normal maps
        world_normal = normalize(Nt.x * T + Nt.y * B + Nt.z * N);
    }

    let world_size = max(largest_coordinate(world_vertices[0]), max(largest_coordinate(world_vertices[1]), largest_coordinate(world_vertices[2])));
    let mesh_size = max(largest_coordinate(vertices[0].position), max(largest_coordinate(vertices[1].position), largest_coordinate(vertices[2].position)));
    let mesh_scale = max(length(transform_3x3[0]), max(length(transform_3x3[1]), length(transform_3x3[2])));
    let ray_offset = max(RAY_T_MIN, RAY_OFFSET_PER_UNIT * max(world_size, mesh_size * mesh_scale));

    let triangle_edge0 = world_vertices[0] - world_vertices[1];
    let triangle_edge1 = world_vertices[0] - world_vertices[2];
    let triangle_area = length(cross(triangle_edge0, triangle_edge1)) / 2.0;

    let local_position = mat3x3(vertices[0].position, vertices[1].position, vertices[2].position) * barycentrics;

    var resolved_material: ResolvedMaterial;
    var double_sided: bool;
    if is_function {
        double_sided = (surfaces[surface].flags & SURFACE_DOUBLE_SIDED) != 0u;
    } else {
        resolved_material = resolve_material(material, uv);
        double_sided = (material.flags & MATERIAL_DOUBLE_SIDED) != 0u;
    }

    return ResolvedRayHitFull(
        world_position,
        previous_frame_world_position,
        world_normal,
        geometric_world_normal,
        world_tangent,
        uv,
        triangle_area,
        instance_geometry_ids.triangle_count,
        resolved_material,
        ray_offset,
        face_world_normal,
        double_sided,
        surface,
        local_position,
    );
}
