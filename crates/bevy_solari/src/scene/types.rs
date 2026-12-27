use bevy_asset::Handle;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, prelude::ReflectComponent, template::FromTemplate};
use bevy_math::Vec3;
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
/// The material used for this entity must be [`MeshMaterial3d<StandardMaterial>`].
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(MeshMaterial3d<StandardMaterial>, Transform, SyncToRenderWorld)]
pub struct RaytracingMesh3d(pub Handle<Mesh>);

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

/// A volume that scatters, absorbs and emits light evenly throughout its bound: fog, smoke, a glow.
///
/// Only the [`Pathtracer`](crate::pathtracer::Pathtracer) sees it. Media may overlap each other and
/// geometry, and the camera may be inside one. A mesh on the same entity is not needed, and should
/// have no [`RaytracingMesh3d`], which would make the bound a surface.
///
/// A medium that [`check`](Self::check) refuses is not traced and logs an error, and so is each one
/// after the first [`MAX_RAYTRACING_MEDIA`]. Zero extinction and zero emission together are no
/// medium.
#[derive(Component, Clone, Copy, Debug, Reflect, PartialEq)]
#[reflect(Component, Clone, PartialEq)]
#[require(Transform)]
pub struct RaytracingMedium {
    pub shape: RaytracingMediumShape,
    /// Part of the light that is scattered or absorbed per metre of path, in world space.
    pub extinction: f32,
    /// Part of the extinction that is scattering, for linear red, green and blue. 0 to 1.
    pub albedo: Vec3,
    /// Mean cosine of the scattering angle in the Henyey-Greenstein phase function: 0 scatters
    /// evenly, positive values forward. Between -[`MAX_MEDIUM_ASYMMETRY`] and that.
    pub asymmetry: f32,
    /// Luminance gained per metre of path, in cd/m2 per metre. Independent of the extinction.
    pub emission: Vec3,
}

/// The most media that one raytraced scene holds.
pub const MAX_RAYTRACING_MEDIA: usize = 16;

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
