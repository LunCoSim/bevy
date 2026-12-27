use bevy_asset::Handle;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, prelude::ReflectComponent, template::FromTemplate};
use bevy_math::{UVec4, Vec3};
use bevy_mesh::Mesh;
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
use bevy_reflect::{prelude::ReflectDefault, Reflect};
use bevy_render::sync_world::SyncToRenderWorld;
use bevy_transform::components::Transform;
use derive_more::derive::From;

/// A mesh component used for raytracing.
///
/// The mesh used in this component must have [`Mesh::enable_raytracing`] set to true,
/// use the following set of vertex attributes: `{POSITION, NORMAL, UV_0, TANGENT}`, use [`bevy_mesh::PrimitiveTopology::TriangleList`],
/// and use [`bevy_mesh::Indices::U32`].
///
/// The entity also has a [`MeshMaterial3d<StandardMaterial>`], or a [`RaytracingSurface`] in its place.
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(Transform, SyncToRenderWorld)]
pub struct RaytracingMesh3d(pub Handle<Mesh>);

/// The number of four-word vectors in the parameters of a [`RaytracingSurface`].
pub const SURFACE_PARAMETER_VECTORS: usize = 32;

/// What a [`RaytracingMesh3d`] is made of, given by a shader function of the point that a ray hits.
/// It takes precedence over a [`MeshMaterial3d<StandardMaterial>`] on the same entity.
///
/// The function is in the asset at
/// [`SURFACE_FUNCTIONS_SHADER_PATH`](crate::scene::SURFACE_FUNCTIONS_SHADER_PATH), and may leave
/// holes in the mesh. What it emits is known on the GPU only, so the surface is no light source:
/// scattered rays find its light, and light samples do not. The realtime lighting takes such a
/// surface as black.
#[derive(Component, Clone, Copy, Debug, Reflect, PartialEq, Eq)]
#[reflect(Component, Clone, PartialEq)]
#[require(SyncToRenderWorld)]
pub struct RaytracingSurface {
    /// The number by which the shader selects the function.
    pub kind: u32,
    /// The surface is drawn on both of its sides, as with
    /// [`StandardMaterial::double_sided`].
    pub double_sided: bool,
    /// The parameters of the function, as bits.
    pub parameters: [UVec4; SURFACE_PARAMETER_VECTORS],
}

/// Why an instance with a [`RaytracingMesh3d`] is not in the raytraced scene, so that no ray hits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnresolvedInstance {
    /// Its mesh is not on the GPU, or has no acceleration structure.
    Mesh,
    /// It has no material, its material does not exist, or a texture of it is not on the GPU.
    Material,
    /// The meshes of the scene fill more than `limit` buffers.
    TooManyMeshBuffers { limit: u32 },
    /// The materials of the scene use more than `limit` textures.
    TooManyTextures { limit: u32 },
}

/// Marks a [`PointLight`](bevy_light::PointLight), [`SpotLight`](bevy_light::SpotLight) or
/// [`RectLight`](bevy_light::RectLight) as part of the raytraced scene.
///
/// The [`Pathtracer`](crate::pathtracer::Pathtracer) samples the light with the photometry of the
/// rasterizer, including `range`. Visible or not, the light is traced while it has this component.
/// It always casts shadows, whatever `shadow_maps_enabled` says; geometry nearer to its centre than
/// `shadow_map_near_z` casts none. An entity holds one of the three lights.
///
/// Light textures are not supported, and neither are these lights in the realtime lighting.
/// Directional lights need no marker.
#[derive(Component, Clone, Copy, Debug, Default, Reflect, PartialEq, Eq)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(SyncToRenderWorld)]
pub struct RaytracingLight;

/// The bound of a [`RaytracingMedium`], centred on the origin of its entity.
///
/// Lengths are in the local space of the entity, whose transform may scale, shear or mirror them.
#[derive(Clone, Copy, Debug, Reflect, PartialEq)]
#[reflect(Clone, PartialEq)]
pub enum RaytracingMediumShape {
    Sphere { radius: f32 },
    /// A cylinder along the local Y axis.
    Cylinder { radius: f32, half_height: f32 },
    Cuboid { half_size: Vec3 },
}

/// What fills the bound of a [`RaytracingMedium`].
#[derive(Clone, Copy, Debug, Reflect, PartialEq)]
#[reflect(Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "A scene holds a few media, and each is copied to the GPU as it is."
)]
pub enum RaytracingMediumContent {
    /// The same everywhere in the bound. Zero extinction and zero emission together are no medium.
    Even {
        /// Part of the light that is scattered or absorbed per metre of path, in world space.
        extinction: f32,
        /// Part of the extinction that is scattering, for linear red, green and blue. 0 to 1.
        albedo: Vec3,
        /// Mean cosine of the scattering angle in the Henyey-Greenstein phase function: 0 scatters
        /// evenly, positive values forward. Between -[`MAX_MEDIUM_ASYMMETRY`] and that.
        asymmetry: f32,
        /// Luminance gained per metre of path, in cd/m2 per metre. Independent of the extinction.
        emission: Vec3,
    },
    /// Read from a shader function that gives these four at each point, and from one that gives the
    /// majorant, the upper limit of the extinction in the bound.
    ///
    /// The application supplies both in the shader at
    /// [`MEDIUM_FIELDS_SHADER_PATH`](crate::scene::MEDIUM_FIELDS_SHADER_PATH). What they return is
    /// checked on the GPU: [`PathtracerStatus`](crate::pathtracer::PathtracerStatus).
    Field {
        /// The number by which the shader selects the functions. Zero is an even medium.
        kind: u32,
        /// `medium_parameters` of the shader, as bits.
        parameters: [UVec4; MEDIUM_PARAMETER_VECTORS],
    },
}

/// A volume that scatters, absorbs and emits light in its bound: fog, smoke, a flame.
///
/// Only the [`Pathtracer`](crate::pathtracer::Pathtracer) sees it. Media may overlap each other and
/// geometry, and the camera may be inside one. A mesh on the same entity is not needed, and should
/// have no [`RaytracingMesh3d`], which would make the bound a surface.
///
/// A medium that [`check`](Self::check) refuses is not traced and logs an error, and so is each one
/// after the first [`MAX_RAYTRACING_MEDIA`].
#[derive(Component, Clone, Copy, Debug, Reflect, PartialEq)]
#[reflect(Component, Clone, PartialEq)]
#[require(Transform)]
pub struct RaytracingMedium {
    pub shape: RaytracingMediumShape,
    pub content: RaytracingMediumContent,
    /// Rays are sent toward the medium for its emission, as toward a lamp.
    ///
    /// The picture has the same mean either way, because a ray that crosses the medium by chance
    /// gathers the same light. A flame that is small as seen from what it lights has far less noise
    /// with this. It costs a part of the light samples, so a medium that emits little is better
    /// without.
    pub sampled_as_light: bool,
}

/// The number of four-word vectors in the parameters of a [`RaytracingMediumContent::Field`].
pub const MEDIUM_PARAMETER_VECTORS: usize = 32;

/// The most media that one raytraced scene holds.
pub const MAX_RAYTRACING_MEDIA: usize = 32;

/// The strongest asymmetry of a [`RaytracingMedium`].
pub const MAX_MEDIUM_ASYMMETRY: f32 = 0.95;

/// Puts the lights and media of the raytraced scene in an order that does not depend on the order
/// their entities came in, so that two runs of one scene have the same noise.
///
/// The keys are compared as text. Lights and media without a key come after those with one, in the
/// order they arrived. Give each entity its own key: equal keys also keep their order of arrival.
#[derive(Component, Clone, Debug, Default, Reflect, PartialEq, Eq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct RaytracingOrder(pub String);
