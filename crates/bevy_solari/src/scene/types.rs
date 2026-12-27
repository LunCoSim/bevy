use bevy_asset::Handle;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, prelude::ReflectComponent, template::FromTemplate};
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
pub struct RaytracingLight;
