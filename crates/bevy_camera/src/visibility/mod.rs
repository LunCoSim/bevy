//! Components that control the visibility of entities.
//!
//! ## What is the difference between visibility components
//!
//! There are three components that indicate various kinds
//! of visibility modes of an entity:
//! - [`Visibility`]
//! - [`InheritedVisibility`]
//! - [`ViewVisibility`]
//!
//! [`Visibility`] is the user-defined visibility.
//! It is the only component that users should typically add to an entity[^1],
//! the other two are then added automatically.
//!
//! [`InheritedVisibility`] is computed by propagation through the entity hierarchy.
//! Entities with [`Visibility::Inherited`] copy the visibility
//! of their parent entities. If they have no [`ChildOf`] component, they are visible.
//! The propagation is done in `visibility_propagate_system`, which runs
//! in the [`PostUpdate`] schedule.
//!
//! [`ViewVisibility`] indicates whether the entity should be
//! extracted for rendering. This component is recomputed in every frame
//! in the [`PostUpdate`] schedule.
//!
//! [^1]: If at all -- most components that go together with [`Visibility`]
//! already [require](bevy_ecs::component::Component#required-components) it,
//! so users only need to explicitly add it if they wish to override
//! the default value of [`Visibility::Inherited`].

#[doc(hidden)]
pub mod culling;
mod range;
mod render_layers;

use core::any::TypeId;

use bevy_ecs::entity::EntityHashMap;
use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::world::DeferredWorld;
use bevy_mesh::skinning::{
    entity_aabb_from_skinned_mesh_bounds, SkinnedMesh, SkinnedMeshInverseBindposes,
};
use bevy_shape::ViewFrustum;
use bevy_utils::Parallel;
use culling::{CullingBounds, CullingFaces, CullingObject, CullingTable, Near, Planes};
use derive_more::derive::{Deref, DerefMut};
pub use range::*;
pub use render_layers::*;

use bevy_app::{Plugin, PostUpdate, ValidateParentHasComponentPlugin};
use bevy_asset::prelude::AssetChanged;
use bevy_asset::{AssetEventSystems, Assets};
use bevy_ecs::prelude::*;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_transform::{components::GlobalTransform, TransformSystems};
use bevy_utils::TypeIdHashMap;
use smallvec::SmallVec;

use crate::{
    camera::Camera,
    primitives::{Aabb, Frustum, MeshAabb, Sphere},
    Projection,
};
use bevy_mesh::{mark_3d_meshes_as_changed_if_their_assets_changed, Mesh, Mesh2d, Mesh3d};

/// Use this component to opt-out of the built-in CPU frustum culling, see
/// [`Frustum`]. This can be attached to a [`Camera`] or to individual entities.
///
/// It can be used for example:
/// - disabling CPU culling completely for a [`Camera`], using only GPU culling.
/// - when overwriting a [`Mesh`]'s transform on the GPU side (e.g. overwriting `MeshInputUniform`'s
///   `world_from_local`), resulting in stale CPU-side positions.
#[derive(Component, Default)]
pub struct NoCpuCulling;

/// User indication of whether an entity is visible. Propagates down the entity hierarchy.
///
/// If an entity is hidden in this way, all [`Children`] (and all of their children and so on) who
/// are set to [`Inherited`](Self::Inherited) will also be hidden.
///
/// Users should set this component if they wish to change the visibility of an entity.
///
/// To read the visibility of an entity, query for its [`InheritedVisibility`] instead.
/// For more information, see [module level documentation](self#what-is-the-difference-between-visibility-components).
#[derive(Component, Clone, Copy, Reflect, Debug, PartialEq, Eq, Default)]
#[reflect(Component, Default, Debug, PartialEq, Clone)]
#[require(InheritedVisibility, ViewVisibility)]
pub enum Visibility {
    /// An entity with `Visibility::Inherited` will inherit the Visibility of its [`ChildOf`] target.
    ///
    /// A root-level entity that is set to `Inherited` will be visible.
    #[default]
    Inherited,
    /// An entity with `Visibility::Hidden` will be unconditionally hidden.
    Hidden,
    /// An entity with `Visibility::Visible` will be unconditionally visible.
    ///
    /// Note that an entity with `Visibility::Visible` will be visible regardless of whether the
    /// [`ChildOf`] target entity is hidden.
    Visible,
}

impl Visibility {
    /// Toggles between `Visibility::Inherited` and `Visibility::Visible`.
    /// If the value is `Visibility::Hidden`, it remains unaffected.
    #[inline]
    pub fn toggle_inherited_visible(&mut self) {
        *self = match *self {
            Visibility::Inherited => Visibility::Visible,
            Visibility::Visible => Visibility::Inherited,
            _ => *self,
        };
    }
    /// Toggles between `Visibility::Inherited` and `Visibility::Hidden`.
    /// If the value is `Visibility::Visible`, it remains unaffected.
    #[inline]
    pub fn toggle_inherited_hidden(&mut self) {
        *self = match *self {
            Visibility::Inherited => Visibility::Hidden,
            Visibility::Hidden => Visibility::Inherited,
            _ => *self,
        };
    }
    /// Toggles between `Visibility::Visible` and `Visibility::Hidden`.
    /// If the value is `Visibility::Inherited`, it remains unaffected.
    #[inline]
    pub fn toggle_visible_hidden(&mut self) {
        *self = match *self {
            Visibility::Visible => Visibility::Hidden,
            Visibility::Hidden => Visibility::Visible,
            _ => *self,
        };
    }
}

// Allows `&Visibility == Visibility`
impl PartialEq<Visibility> for &Visibility {
    #[inline]
    fn eq(&self, other: &Visibility) -> bool {
        // Use the base Visibility == Visibility implementation.
        <Visibility as PartialEq<Visibility>>::eq(*self, other)
    }
}

// Allows `Visibility == &Visibility`
impl PartialEq<&Visibility> for Visibility {
    #[inline]
    fn eq(&self, other: &&Visibility) -> bool {
        // Use the base Visibility == Visibility implementation.
        <Visibility as PartialEq<Visibility>>::eq(self, *other)
    }
}

/// Whether or not an entity is visible in the hierarchy.
///
/// This is a computed component that users should not change manually.
/// To set the visibility of an entity, use [`Visibility`] instead.
/// For more information, see [module level documentation](self#what-is-the-difference-between-visibility-components).
///
/// This property is updated in [`VisibilityPropagate`] in the [`PostUpdate`] schedule.
/// Until then, it is not up to date with [`Visibility`] if it was changed
/// in the same frame.
///
/// If this is false, then [`ViewVisibility`] should also be false.
///
/// [`VisibilityPropagate`]: VisibilitySystems::VisibilityPropagate
#[derive(Component, Deref, Debug, Default, Clone, Copy, Reflect, PartialEq, Eq)]
#[reflect(Component, Default, Debug, PartialEq, Clone)]
pub struct InheritedVisibility(bool);

impl InheritedVisibility {
    /// An entity that is invisible in the hierarchy.
    pub const HIDDEN: Self = Self(false);
    /// An entity that is visible in the hierarchy.
    pub const VISIBLE: Self = Self(true);

    /// Returns `true` if the entity is visible in the hierarchy.
    /// Otherwise, returns `false`.
    #[inline]
    pub fn get(self) -> bool {
        self.0
    }
}

/// A bucket into which we group entities for the purposes of visibility.
///
/// Bevy's various rendering subsystems (3D, 2D, etc.) want to be able to
/// quickly winnow the set of entities to only those that the subsystem is
/// tasked with rendering, to avoid spending time examining irrelevant entities.
/// At the same time, Bevy wants the [`check_visibility_cpu_culling`] system to
/// determine all entities' visibilities at the same time, regardless of what
/// rendering subsystem is responsible for drawing them. Additionally, your
/// application may want to add more types of renderable objects that Bevy
/// determines visibility for just as it does for Bevy's built-in objects.
///
/// The solution to this problem is *visibility classes*. A visibility class is
/// a type, typically the type of a component, that represents the subsystem
/// that renders it: for example, `Mesh3d`, `Mesh2d`, and `Sprite`. The
/// [`VisibilityClass`] component stores the visibility class or classes that
/// the entity belongs to. (Generally, an object will belong to only one
/// visibility class, but in rare cases it may belong to multiple.)
///
/// When adding a new renderable component, you'll typically want to write an
/// add-component hook that adds the type ID of that component to the
/// [`VisibilityClass`] array. See `custom_phase_item` for an example.
///
/// `VisibilityClass` is automatically added by a hook on the `Mesh3d` and
/// `Mesh2d` components. To avoid duplicating the `VisibilityClass` and
/// causing issues when cloning, we use `#[component(clone_behavior=Ignore)]`
//
// Note: This can't be a `ComponentId` because the visibility classes are copied
// into the render world, and component IDs are per-world.
#[derive(Clone, Component, Default, Reflect, Deref, DerefMut)]
#[reflect(Component, Default, Clone)]
#[component(clone_behavior=Ignore)]
pub struct VisibilityClass(pub SmallVec<[TypeId; 1]>);

/// Algorithmically computed indication of whether an entity is visible and should be extracted for
/// rendering.
///
/// Not to be confused with [`Visibility`] and [`InheritedVisibility`].
/// For more information, see [module level documentation](self#what-is-the-difference-between-visibility-components).
///
/// If you wish to add a custom visibility system that sets this value, be sure to add it to the
/// [`CheckVisibility`] set.
///
/// [`VisibilityPropagate`]: VisibilitySystems::VisibilityPropagate
/// [`CheckVisibility`]: VisibilitySystems::CheckVisibility
#[derive(Component, Debug, Default, Clone, Copy, Reflect, PartialEq, Eq)]
#[reflect(Component, Default, Debug, PartialEq, Clone)]
pub struct ViewVisibility(
    /// Bit packed booleans to track current and previous view visibility state.
    ///
    /// Previous visibility is used as a scratch space to ensure that [`ViewVisibility`] is only
    /// mutated (triggering change detection) when necessary.
    ///
    /// This is needed because an entity might be seen by many views (cameras, lights that cast
    /// shadows, etc.), so it is easy to know if an entity is visible to something, but hard to know
    /// if it is *globally* non-visible to any view. To solve this, we track the visibility from the
    /// previous frame. Then, during the [`VisibilitySystems::CheckVisibility`] system set, systems
    /// call [`SetViewVisibility::set_visible`] to mark entities as visible.
    ///
    /// Finally, we can look for entities that were previously visible but are no longer visible
    /// and set their current state to hidden, ensuring that we have only triggered change detection
    /// when necessary.
    ///
    /// Most entities stay in the view of a camera for many frames. A third bit says that a camera
    /// sees the entity, and [`check_visibility_cpu_culling`] writes it only when that changes. The
    /// fourth bit is set in every value that system has seen. A value written by anyone else lacks
    /// it, so the next frame asks the system for the third bit again.
    u8,
);

impl ViewVisibility {
    /// An entity that cannot be seen from any views.
    pub const HIDDEN: Self = Self(0b00);

    /// An entity that is visible and was visible last frame.
    ///
    /// Entities that have opted out of CPU culling, if not hidden due to
    /// inherited visibility, will have their [`ViewVisibility`] set to this
    /// value.
    pub const VISIBLE: Self = Self(0b11);

    /// Returns `true` if the entity is visible in any view.
    /// Otherwise, returns `false`.
    #[inline]
    pub fn get(self) -> bool {
        self.0 & (Self::CURRENT | Self::IN_CAMERA) != 0
    }

    const CURRENT: u8 = 1;
    const PREVIOUS: u8 = 1 << 1;
    const IN_CAMERA: u8 = 1 << 2;
    const KNOWN: u8 = 1 << 3;

    /// Returns `true` if this entity was visible in the previous frame but is now hidden.
    #[inline]
    fn was_visible_now_hidden(self) -> bool {
        !self.get() && self.0 & Self::PREVIOUS != 0
    }

    #[inline]
    fn update(&mut self) {
        // Keep in the second bit (previous) whether it was visible, and clear
        // the first bit (current).
        let previous = if self.get() { Self::PREVIOUS } else { 0 };
        self.0 = (self.0 & (Self::IN_CAMERA | Self::KNOWN)) | previous;
    }
}

/// Records whether a camera sees the entity. Triggers change detection only for
/// an entity that was hidden.
fn set_in_camera(visibility: &mut Mut<ViewVisibility>, seen: bool) {
    let old = visibility.0;
    let new = (old & !ViewVisibility::IN_CAMERA)
        | ViewVisibility::KNOWN
        | if seen { ViewVisibility::IN_CAMERA } else { 0 };
    if seen && !visibility.get() && old & ViewVisibility::PREVIOUS == 0 {
        visibility.0 = new;
    } else {
        visibility.bypass_change_detection().0 = new;
    }
}

pub trait SetViewVisibility {
    /// Sets the visibility to `true` if not already visible, triggering change detection only when
    /// needed. This should not be considered reversible for a given frame, as this component tracks
    /// if the entity is visible in _any_ view.
    ///
    /// You should only manually set this if you are defining a custom visibility system,
    /// in which case the system should be placed in the [`CheckVisibility`] set.
    /// For normal user-defined entity visibility, see [`Visibility`].
    ///
    /// [`CheckVisibility`]: VisibilitySystems::CheckVisibility
    fn set_visible(&mut self);
}

impl<'a> SetViewVisibility for Mut<'a, ViewVisibility> {
    #[inline]
    fn set_visible(&mut self) {
        // Only update if it's not already visible.
        // This is important because `set_visible` may be called multiple times per frame.
        if self.0 & ViewVisibility::CURRENT == 0 {
            if self.0 & (ViewVisibility::PREVIOUS | ViewVisibility::IN_CAMERA) != 0 {
                // If it was already visible last frame, we don't want to trigger change detection
                // because it's still visible this frame.
                self.bypass_change_detection().0 |= 1;
            } else {
                // If it was NOT visible last frame, this is a transition from hidden to visible.
                // We want to trigger change detection here.
                self.0 |= 1;
            }
        }
    }
}

/// Use this component to opt-out of built-in frustum culling for entities, see
/// [`Frustum`].
///
/// It can be used for example:
/// - when a [`Mesh`] is updated but its [`Aabb`] is not, which might happen with animations,
/// - when using some light effects, like wanting a [`Mesh`] out of the [`Frustum`]
///   to appear in the reflection of a [`Mesh`] within.
#[derive(Debug, Component, Default, Reflect, Clone, PartialEq)]
#[reflect(Component, Default, Debug)]
pub struct NoFrustumCulling;

/// Use this component to enable dynamic skinned mesh bounds. The [`Aabb`]
/// component of the skinned mesh will be automatically updated each frame based
/// on the current joint transforms.
///
/// `DynamicSkinnedMeshBounds` depends on data from `Mesh::skinned_mesh_bounds`
/// and `SkinnedMesh`. The resulting `Aabb` will reliably enclose meshes where
/// vertex positions are only affected by skinning. But the `Aabb` may be larger
/// than is optimal, and doesn't account for morph targets, vertex shaders, and
/// anything else that modifies vertex positions.
#[derive(Debug, Component, Default, Reflect)]
#[reflect(Component, Default, Debug)]
pub struct DynamicSkinnedMeshBounds;

/// Collection of entities visible from the current view.
///
/// This component contains all entities which are visible from the currently
/// rendered view. The collection is updated automatically by the [`VisibilitySystems::CheckVisibility`]
/// system set. Renderers can use the equivalent `RenderVisibleEntities` to optimize rendering of
/// a particular view, to prevent drawing items not visible from that view.
///
/// This component is intended to be attached to the same entity as the [`Camera`] and
/// the [`Frustum`] defining the view.
#[derive(Clone, Component, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct VisibleEntities {
    #[reflect(ignore, clone)]
    pub entities: TypeIdHashMap<Vec<Entity>>,
}

impl Default for VisibleEntities {
    fn default() -> VisibleEntities {
        // Pre-populate with `Mesh3d`.
        // Otherwise, if all meshes happen to be tagged with `NoCpuCulling`,
        // then they won't appear at all, because the extraction systems won't
        // see any `Mesh3d` entities.
        // We could handle this case in the `DirtySpecializations` methods
        // instead, but that would complicate what are already some very
        // complicated method signatures. So it's simpler to just do this.
        let mut entities = TypeIdHashMap::default();
        entities.insert(TypeId::of::<Mesh3d>(), vec![]);
        VisibleEntities { entities }
    }
}

impl VisibleEntities {
    pub fn get(&self, type_id: TypeId) -> &[Entity] {
        match self.entities.get(&type_id) {
            Some(entities) => &entities[..],
            None => &[],
        }
    }

    pub fn get_mut(&mut self, type_id: TypeId) -> &mut Vec<Entity> {
        self.entities.entry(type_id).or_default()
    }

    pub fn iter(&self, type_id: TypeId) -> impl DoubleEndedIterator<Item = &Entity> {
        self.get(type_id).iter()
    }

    pub fn len(&self, type_id: TypeId) -> usize {
        self.get(type_id).len()
    }

    pub fn is_empty(&self, type_id: TypeId) -> bool {
        self.get(type_id).is_empty()
    }

    pub fn clear(&mut self, type_id: TypeId) {
        self.get_mut(type_id).clear();
    }

    pub fn clear_all(&mut self) {
        // Don't just nuke the hash table; we want to reuse allocations.
        for entities in self.entities.values_mut() {
            entities.clear();
        }
    }

    pub fn push(&mut self, entity: Entity, type_id: TypeId) {
        self.get_mut(type_id).push(entity);
    }
}

/// Collection of mesh entities visible for 3D lighting.
///
/// This component contains all mesh entities visible from the current light view.
/// The collection is updated automatically by `bevy_pbr::SimulationLightSystems`.
#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Debug, Default, Clone)]
pub struct VisibleMeshEntities {
    #[reflect(ignore, clone)]
    pub entities: Vec<Entity>,
}

impl VisibleMeshEntities {
    /// Resizes the entity vector so that its capacity isn't too much higher
    /// than its size.
    pub fn shrink(&mut self) {
        // Check that visible entities capacity() is no more than two times greater than len()
        let capacity = self.entities.capacity();
        let reserved = capacity
            .checked_div(self.entities.len())
            .map_or(0, |reserve| {
                if reserve > 2 {
                    capacity / (reserve / 2)
                } else {
                    capacity
                }
            });

        self.entities.shrink_to(reserved);
    }
}

#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Debug, Default, Clone)]
pub struct CubemapVisibleEntities {
    #[reflect(ignore, clone)]
    data: [VisibleMeshEntities; 6],
}

impl CubemapVisibleEntities {
    pub fn get(&self, i: usize) -> &VisibleMeshEntities {
        &self.data[i]
    }

    pub fn get_mut(&mut self, i: usize) -> &mut VisibleMeshEntities {
        &mut self.data[i]
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &VisibleMeshEntities> {
        self.data.iter()
    }

    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut VisibleMeshEntities> {
        self.data.iter_mut()
    }
}

#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Default, Clone)]
pub struct CascadesVisibleEntities {
    /// Map of view entity to the visible entities for each cascade frustum.
    #[reflect(ignore, clone)]
    pub entities: EntityHashMap<Vec<VisibleMeshEntities>>,
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub enum VisibilitySystems {
    /// Label for the [`calculate_bounds`], `calculate_bounds_2d` and `calculate_bounds_text2d` systems,
    /// calculating and inserting an [`Aabb`] to relevant entities.
    CalculateBounds,
    /// Label for [`update_frusta`] in [`CameraProjectionPlugin`](crate::CameraProjectionPlugin).
    UpdateFrusta,
    /// Label for the system propagating the [`InheritedVisibility`] in a
    /// [`ChildOf`] / [`Children`] hierarchy.
    VisibilityPropagate,
    /// Label for the [`check_visibility_cpu_culling`] and
    /// [`check_visibility_gpu_culling`] systems updating [`ViewVisibility`] of
    /// each entity and the [`VisibleEntities`] of each view.
    ///
    /// System order ambiguities between systems in this set are ignored: the
    /// order of systems within this set is irrelevant, as
    /// [`check_visibility_cpu_culling`] assumes that its operations are
    /// irreversible during the frame.
    CheckVisibility,
    /// Label for the `mark_newly_hidden_entities_invisible` system, which sets
    /// [`ViewVisibility`] to [`ViewVisibility::HIDDEN`] for entities that no
    /// view has marked as visible.
    MarkNewlyHiddenEntitiesInvisible,
}

pub struct VisibilityPlugin;

impl Plugin for VisibilityPlugin {
    fn build(&self, app: &mut bevy_app::App) {
        use VisibilitySystems::*;

        app.add_plugins(ValidateParentHasComponentPlugin::<InheritedVisibility>::default())
            .register_required_components::<Mesh3d, Visibility>()
            .register_required_components::<Mesh3d, VisibilityClass>()
            .register_required_components::<Mesh2d, Visibility>()
            .register_required_components::<Mesh2d, VisibilityClass>()
            .init_resource::<CameraCullingTable>()
            .init_resource::<WrittenViewVisibility>()
            .configure_sets(
                PostUpdate,
                (UpdateFrusta, VisibilityPropagate)
                    .before(CheckVisibility)
                    .after(TransformSystems::Propagate),
            )
            .configure_sets(
                PostUpdate,
                MarkNewlyHiddenEntitiesInvisible.after(CheckVisibility),
            )
            .configure_sets(
                PostUpdate,
                (CalculateBounds)
                    .before(CheckVisibility)
                    .after(TransformSystems::Propagate)
                    .after(AssetEventSystems)
                    .ambiguous_with(CalculateBounds)
                    .ambiguous_with(mark_3d_meshes_as_changed_if_their_assets_changed),
            )
            .add_systems(
                PostUpdate,
                (
                    (calculate_bounds, update_skinned_mesh_bounds)
                        .chain()
                        .in_set(CalculateBounds),
                    (visibility_propagate_system, reset_view_visibility)
                        .in_set(VisibilityPropagate),
                    update_camera_culling_table
                        .in_set(CheckVisibility)
                        .before(check_visibility_cpu_culling),
                    (check_visibility_cpu_culling, check_visibility_gpu_culling)
                        .in_set(CheckVisibility),
                    mark_newly_hidden_entities_invisible.in_set(MarkNewlyHiddenEntitiesInvisible),
                ),
            );
        app.world_mut()
            .register_component_hooks::<Mesh3d>()
            .on_add(add_visibility_class::<Mesh3d>);
        app.world_mut()
            .register_component_hooks::<Mesh2d>()
            .on_add(add_visibility_class::<Mesh2d>);
    }
}

/// Add this component to an entity to prevent its `AABB` from being automatically recomputed.
///
/// This is useful if entities are already spawned with a correct `Aabb` component, or you have
/// many entities and want to avoid the cost of table scans searching for entities that need to have
/// their AABB recomputed.
#[derive(Component, Clone, Debug, Default, Reflect)]
pub struct NoAutoAabb;

/// Computes and adds an [`Aabb`] component to entities with a
/// [`Mesh3d`] component and without a [`NoFrustumCulling`] component.
///
/// This system is used in system set [`VisibilitySystems::CalculateBounds`].
pub fn calculate_bounds(
    mut commands: Commands,
    meshes: Res<Assets<Mesh>>,
    new_aabb: Query<
        (Entity, &Mesh3d),
        (
            Without<Aabb>,
            Without<NoFrustumCulling>,
            Without<NoAutoAabb>,
        ),
    >,
    mut update_aabb: Query<
        (&Mesh3d, &mut Aabb),
        (
            Or<(AssetChanged<Mesh3d>, Changed<Mesh3d>)>,
            Without<NoFrustumCulling>,
            Without<NoAutoAabb>,
        ),
    >,
) {
    for (entity, mesh_handle) in &new_aabb {
        if let Some(mesh) = meshes.get(mesh_handle)
            && let Some(aabb) = mesh.get_aabb()
        {
            commands.entity(entity).try_insert(aabb);
        }
    }

    update_aabb
        .par_iter_mut()
        .for_each(|(mesh_handle, mut old_aabb)| {
            if let Some(aabb) = meshes.get(mesh_handle).and_then(MeshAabb::get_aabb) {
                *old_aabb = aabb;
            }
        });
}

// Update the `Aabb` component of all skinned mesh entities with a `DynamicSkinnedMeshBounds`
// component.
fn update_skinned_mesh_bounds(
    inverse_bindposes_assets: Res<Assets<SkinnedMeshInverseBindposes>>,
    mesh_assets: Res<Assets<Mesh>>,
    mut mesh_entities: Query<
        (&mut Aabb, &Mesh3d, &SkinnedMesh, Option<&GlobalTransform>),
        With<DynamicSkinnedMeshBounds>,
    >,
    joint_entities: Query<&GlobalTransform>,
) {
    mesh_entities
        .par_iter_mut()
        .for_each(|(mut aabb, mesh, skinned_mesh, world_from_entity)| {
            if let Some(inverse_bindposes_asset) =
                inverse_bindposes_assets.get(&skinned_mesh.inverse_bindposes)
                && let Some(mesh_asset) = mesh_assets.get(mesh)
                && let Ok(skinned_aabb) = entity_aabb_from_skinned_mesh_bounds(
                    &joint_entities,
                    mesh_asset,
                    skinned_mesh,
                    inverse_bindposes_asset,
                    world_from_entity,
                )
            {
                *aabb = skinned_aabb.into();
            }
        });
}

/// Updates [`Frustum`].
///
/// This system is used in [`CameraProjectionPlugin`](crate::CameraProjectionPlugin).
pub fn update_frusta(
    mut views: Query<
        (&GlobalTransform, &Projection, &mut Frustum),
        Or<(Changed<GlobalTransform>, Changed<Projection>)>,
    >,
) {
    for (transform, projection, mut frustum) in &mut views {
        *frustum = projection.compute_frustum(transform);
    }
}

fn visibility_propagate_system(
    changed: Query<
        (Entity, &Visibility, Option<&ChildOf>, Option<&Children>),
        (
            With<InheritedVisibility>,
            Or<(Changed<Visibility>, Changed<ChildOf>)>,
        ),
    >,
    mut visibility_query: Query<(&Visibility, &mut InheritedVisibility)>,
    children_query: Query<&Children, (With<Visibility>, With<InheritedVisibility>)>,
    mut removed_child_of: RemovedComponents<ChildOf>,
) {
    for (entity, visibility, child_of, children) in &changed {
        let is_visible = match visibility {
            Visibility::Visible => true,
            Visibility::Hidden => false,
            // fall back to true if no parent is found or parent lacks components
            Visibility::Inherited => child_of
                .and_then(|c| visibility_query.get(c.parent()).ok())
                .is_none_or(|(_, x)| x.get()),
        };
        let (_, mut inherited_visibility) = visibility_query
            .get_mut(entity)
            .expect("With<InheritedVisibility> ensures this query will return a value");

        // Only update the visibility if it has changed.
        // This will also prevent the visibility from propagating multiple times in the same frame
        // if this entity's visibility has been updated recursively by its parent.
        if inherited_visibility.get() != is_visible {
            inherited_visibility.0 = is_visible;

            // Recursively update the visibility of each child.
            for &child in children.into_iter().flatten() {
                let _ =
                    propagate_recursive(is_visible, child, &mut visibility_query, &children_query);
            }
        }
    }

    // Previous loop did not consider entities who just had their ChildOf component removed.
    for entity in removed_child_of.read() {
        let Ok((visibility, mut inherited_visibility)) = visibility_query.get_mut(entity) else {
            continue;
        };

        let is_visible = match visibility {
            // If an entity has no parent, fall back to true
            Visibility::Visible | Visibility::Inherited => true,
            Visibility::Hidden => false,
        };

        if inherited_visibility.get() != is_visible {
            inherited_visibility.0 = is_visible;

            for &child in children_query.get(entity).ok().into_iter().flatten() {
                let _ =
                    propagate_recursive(is_visible, child, &mut visibility_query, &children_query);
            }
        }
    }
}

fn propagate_recursive(
    parent_is_visible: bool,
    entity: Entity,
    visibility_query: &mut Query<(&Visibility, &mut InheritedVisibility)>,
    children_query: &Query<&Children, (With<Visibility>, With<InheritedVisibility>)>,
    // BLOCKED: https://github.com/rust-lang/rust/issues/31436
    // We use a result here to use the `?` operator. Ideally we'd use a try block instead
) -> Result<(), ()> {
    // Get the visibility components for the current entity.
    // If the entity does not have the required components, just return early.
    let (visibility, mut inherited_visibility) = visibility_query.get_mut(entity).map_err(drop)?;

    let is_visible = match visibility {
        Visibility::Visible => true,
        Visibility::Hidden => false,
        Visibility::Inherited => parent_is_visible,
    };

    // Only update the visibility if it has changed.
    if inherited_visibility.get() != is_visible {
        inherited_visibility.0 = is_visible;

        // Recursively update the visibility of each child.
        for &child in children_query.get(entity).ok().into_iter().flatten() {
            let _ = propagate_recursive(is_visible, child, visibility_query, children_query);
        }
    }

    Ok(())
}

/// Track entities that were visible last frame, used to granularly update
/// [`ViewVisibility`] this frame without spurious `Change` detecation.
#[doc(hidden)]
pub fn reset_view_visibility(
    mut reset_query: Query<(Entity, &mut ViewVisibility), Without<NoCpuCulling>>,
    mut written: ResMut<WrittenViewVisibility>,
    mut queues: Local<Parallel<Vec<Entity>>>,
) {
    let reset = |written: &mut Vec<Entity>,
                 (entity, mut view_visibility): (Entity, Mut<ViewVisibility>)| {
        if view_visibility.0 & ViewVisibility::KNOWN == 0 {
            written.push(entity);
        }
        view_visibility.bypass_change_detection().update();
    };
    written.0.clear();
    if reset_query.iter().len() < VISIBILITY_FLAGS_PER_TASK {
        reset_query
            .iter_mut()
            .for_each(|item| reset(&mut written.0, item));
    } else {
        reset_query.par_iter_mut().for_each_init(
            || queues.borrow_local_mut(),
            |queue, item| reset(queue, item),
        );
        queues.drain_into(&mut written.0);
    }
}

/// The entities whose [`ViewVisibility`] was written by others than
/// [`check_visibility_cpu_culling`], and so may not tell what a camera sees.
#[doc(hidden)]
#[derive(Resource, Default)]
pub struct WrittenViewVisibility(Vec<Entity>);

/// Fewer flags than this are written faster by one thread than handed out to
/// several.
const VISIBILITY_FLAGS_PER_TASK: usize = 16384;

/// The objects that [`check_visibility_cpu_culling`] tests, with their
/// [`VisibilityClass`].
#[doc(hidden)]
#[derive(Resource, Default)]
pub struct CameraCullingTable(CullingTable<SmallVec<[TypeId; 1]>>);

type CameraCullingInputs = (
    Entity,
    &'static InheritedVisibility,
    Option<&'static VisibilityClass>,
    Option<&'static RenderLayers>,
    Option<&'static Aabb>,
    Option<&'static Sphere>,
    &'static GlobalTransform,
    Has<NoFrustumCulling>,
    Has<VisibilityRange>,
);

/// Brings the [`CameraCullingTable`] up to date with the objects that changed.
#[doc(hidden)]
pub fn update_camera_culling_table(
    mut table: ResMut<CameraCullingTable>,
    objects: Query<CameraCullingInputs, (With<ViewVisibility>, Without<NoCpuCulling>)>,
    changed: Query<
        CameraCullingInputs,
        (
            With<ViewVisibility>,
            Without<NoCpuCulling>,
            Or<(
                Changed<InheritedVisibility>,
                Added<ViewVisibility>,
                Changed<VisibilityClass>,
                Changed<RenderLayers>,
                Changed<Aabb>,
                Changed<Sphere>,
                Changed<GlobalTransform>,
                Added<NoFrustumCulling>,
                With<VisibilityRange>,
            )>,
        ),
    >,
    left: Query<
        Entity,
        (
            With<InheritedVisibility>,
            Or<(
                Added<NoCpuCulling>,
                Added<bevy_ecs::entity_disabling::Disabled>,
            )>,
            Allow<bevy_ecs::entity_disabling::Disabled>,
        ),
    >,
    (
        mut removed_inherited,
        mut removed_view_visibility,
        mut removed_class,
        mut removed_layers,
        mut removed_aabb,
        mut removed_sphere,
        mut removed_transform,
        mut removed_no_frustum,
        mut removed_no_cpu,
        mut removed_range,
        mut removed_disabled,
    ): (
        RemovedComponents<InheritedVisibility>,
        RemovedComponents<ViewVisibility>,
        RemovedComponents<VisibilityClass>,
        RemovedComponents<RenderLayers>,
        RemovedComponents<Aabb>,
        RemovedComponents<Sphere>,
        RemovedComponents<GlobalTransform>,
        RemovedComponents<NoFrustumCulling>,
        RemovedComponents<NoCpuCulling>,
        RemovedComponents<VisibilityRange>,
        RemovedComponents<bevy_ecs::entity_disabling::Disabled>,
    ),
) {
    let set = |table: &mut CullingTable<SmallVec<[TypeId; 1]>>,
               (entity, inherited, class, layers, aabb, sphere, transform, no_frustum, range): (
        Entity,
        &InheritedVisibility,
        Option<&VisibilityClass>,
        Option<&RenderLayers>,
        Option<&Aabb>,
        Option<&Sphere>,
        &GlobalTransform,
        bool,
        bool,
    )| {
        // Only a box or a sphere in the world can leave a frustum.
        let sphere = sphere.filter(|_| aabb.is_none());
        let class = class.map_or(&[][..], |class| &class.0[..]);
        table.set(
            entity,
            |old| {
                old.has_same_flags(inherited, layers, range, no_frustum)
                    && old.sphere.as_ref() == sphere
                    && old.data[..] == *class
                    && match (&old.bounds, aabb) {
                        (Some(old), Some(aabb)) => old.is_of(aabb, transform),
                        (old, new) => old.is_none() && new.is_none(),
                    }
            },
            || {
                CullingObject::new(
                    entity,
                    inherited,
                    layers,
                    aabb.map(|aabb| CullingBounds::new(aabb, transform)),
                    sphere.copied(),
                    range,
                    no_frustum,
                    SmallVec::from_slice(class),
                )
            },
        );
    };
    let table = &mut table.0;
    table.begin();
    changed.iter().for_each(|inputs| set(table, inputs));
    // The removal of an optional component and a disabled entity leave no
    // change on the inputs that remain.
    for entity in removed_inherited
        .read()
        .chain(removed_view_visibility.read())
        .chain(removed_class.read())
        .chain(removed_layers.read())
        .chain(removed_aabb.read())
        .chain(removed_sphere.read())
        .chain(removed_transform.read())
        .chain(removed_no_frustum.read())
        .chain(removed_no_cpu.read())
        .chain(removed_range.read())
        .chain(removed_disabled.read())
        .chain(left.iter())
    {
        match objects.get(entity) {
            Ok(inputs) => set(table, inputs),
            Err(_) => table.remove(entity),
        }
    }
    table.finish();
}

/// System updating the visibility of entities, other than those that have opted
/// out of CPU culling, each frame.
///
/// The system is part of the [`VisibilitySystems::CheckVisibility`] set. Each
/// frame, it updates the [`ViewVisibility`] of all entities, and for each view
/// also compute the [`VisibleEntities`] for that view.
///
/// To ensure that an entity is checked for visibility, make sure that it has a
/// [`VisibilityClass`] component and that that component is nonempty.
pub fn check_visibility_cpu_culling(
    table: Res<CameraCullingTable>,
    written: Res<WrittenViewVisibility>,
    mut views: Local<EntityHashMap<CpuVisibilityView>>,
    (mut seen, mut last_seen): (Local<Vec<bool>>, Local<Vec<bool>>),
    mut view_query: Query<(
        Entity,
        &mut VisibleEntities,
        &Frustum,
        Option<&RenderLayers>,
        &Camera,
        Has<NoCpuCulling>,
    )>,
    mut visibility: Query<&mut ViewVisibility>,
    ranges: Option<Res<VisibleEntityRanges>>,
) {
    let table = &table.0;
    let ranges = ranges.as_deref();
    views.retain(|view, _| view_query.contains(*view));
    core::mem::swap(&mut *seen, &mut *last_seen);
    seen.clear();
    seen.resize(table.objects().len(), false);

    for (view, mut visible_entities, frustum, layers, camera, no_cpu_culling_camera) in
        &mut view_query
    {
        if !camera.is_active {
            views.remove(&view);
            continue;
        }
        let layers = layers.unwrap_or_default();
        let old = views.entry(view).or_default();
        let rests = old.frustum.0 == frustum.0
            && old.layers == *layers
            && old.no_cpu_culling == no_cpu_culling_camera;
        let planes = if no_cpu_culling_camera {
            Planes::new(core::iter::empty())
        } else {
            Planes::of_frustum(frustum, &CAMERA_PLANES)
        };
        let difference = old.faces.update(
            table,
            rests,
            CAMERA_TESTS_PER_TASK,
            |whereabouts| Near::of_faces(core::iter::once(planes.hold(whereabouts))),
            |object, near| camera_faces(object, near, view, layers, frustum, ranges),
        );
        old.frustum = *frustum;
        old.layers.clone_from(layers);
        old.no_cpu_culling = no_cpu_culling_camera;

        if difference != 0 || table.data_changed() || visible_entities.is_changed() {
            visible_entities.clear_all();
            // Neighbors mostly have the same class, so look it up once for them.
            let mut run: Vec<Entity> = Vec::new();
            let mut run_class = None;
            for object in old.faces.select(table, 1) {
                // Visible gizmos may have no visibility class.
                for class in &object.data {
                    if run_class != Some(*class) {
                        if let Some(run_class) = run_class {
                            visible_entities.get_mut(run_class).append(&mut run);
                        }
                        run_class = Some(*class);
                    }
                    run.push(object.entity);
                }
            }
            if let Some(run_class) = run_class {
                visible_entities.get_mut(run_class).append(&mut run);
            }
        }
        for (seen, faces) in seen.iter_mut().zip(old.faces.faces()) {
            *seen |= *faces != 0;
        }
    }

    // An entity keeps the mark of the cameras until the union of their views
    // changes for it.
    let mut set = |entity, seen| {
        if let Ok(mut visibility) = visibility.get_mut(entity) {
            set_in_camera(&mut visibility, seen);
        }
    };
    if table.moved_slots() || last_seen.len() != seen.len() {
        for (object, seen) in table.objects().iter().zip(&*seen) {
            set(object.entity, *seen);
        }
    } else {
        for ((object, seen), last_seen) in table.objects().iter().zip(&*seen).zip(&*last_seen) {
            if seen != last_seen {
                set(object.entity, *seen);
            }
        }
    }
    for &entity in written.0.iter().chain(table.left()) {
        set(entity, table.slot(entity).is_some_and(|slot| seen[slot]));
    }
}

/// How many tests of a camera are worth a task of their own.
const CAMERA_TESTS_PER_TASK: usize = 8192;

/// The planes of a frustum that hide objects from a camera: all but the far one.
const CAMERA_PLANES: [usize; 5] = [0, 1, 2, 3, ViewFrustum::NEAR_PLANE_IDX];

/// What a camera saw, and the inputs it depends on besides the objects.
#[doc(hidden)]
#[derive(Default)]
pub struct CpuVisibilityView {
    frustum: Frustum,
    layers: RenderLayers,
    no_cpu_culling: bool,
    faces: CullingFaces,
}

#[inline]
fn camera_faces<T>(
    object: &CullingObject<T>,
    near: Near,
    view: Entity,
    layers: &RenderLayers,
    frustum: &Frustum,
    ranges: Option<&VisibleEntityRanges>,
) -> u8 {
    if !object.inherited || !layers.intersects(&object.layers) {
        return 0;
    }
    if object.has_range
        && ranges.is_some_and(|ranges| !ranges.entity_is_in_range_of_view(object.entity, view))
    {
        return 0;
    }
    near.decide(0, || {
        if object.no_frustum {
            true
        } else if let Some(bounds) = &object.bounds {
            frustum.intersects_sphere(&bounds.sphere, false)
                && frustum.intersects_obb(&bounds.aabb, &bounds.world_from_local, true, false)
        } else if let Some(sphere) = &object.sphere {
            frustum.intersects_sphere(sphere, false)
        } else {
            true
        }
    })
}

/// Updates the visibility of entities marked with [`NoCpuCulling`].
///
/// In this case, the [`ViewVisibility`] of each such mesh simply becomes equal
/// to its [`InheritedVisibility`], as the CPU has been instructed to perform no
/// other checks. For performance, we avoid examining any entity that hasn't
/// changed its inherited visibility.
pub fn check_visibility_gpu_culling(
    mut query: Query<
        (&mut ViewVisibility, &InheritedVisibility),
        (
            With<NoCpuCulling>,
            Or<(Changed<InheritedVisibility>, Added<NoCpuCulling>)>,
        ),
    >,
) {
    query
        .par_iter_mut()
        .for_each(|(mut view_visibility, inherited_visibility)| {
            let new_view_visibility = if inherited_visibility.0 {
                ViewVisibility::VISIBLE
            } else {
                ViewVisibility::HIDDEN
            };
            view_visibility.set_if_neq(new_view_visibility);
        });
}

/// The last step in the visibility pipeline. Looks at entities that were visible last frame but not
/// marked as visible this frame and marks them as hidden by setting the [`ViewVisibility`]. This
/// process is needed to ensure we only trigger change detection on [`ViewVisibility`] when needed.
fn mark_newly_hidden_entities_invisible(
    mut view_visibilities: Query<&mut ViewVisibility, Without<NoCpuCulling>>,
) {
    let hide = |mut view_visibility: Mut<ViewVisibility>| {
        if view_visibility.as_ref().was_visible_now_hidden() {
            view_visibility.0 = ViewVisibility::KNOWN;
        }
    };
    if view_visibilities.iter().len() < VISIBILITY_FLAGS_PER_TASK {
        view_visibilities.iter_mut().for_each(hide);
    } else {
        view_visibilities.par_iter_mut().for_each(hide);
    }
}

/// A generic component add hook that automatically adds the appropriate
/// [`VisibilityClass`] to an entity.
///
/// This can be handy when creating custom renderable components. To use this
/// hook, add it to your renderable component like this:
///
/// ```ignore
/// #[derive(Component)]
/// #[component(on_add = add_visibility_class::<MyComponent>)]
/// struct MyComponent {
///     ...
/// }
/// ```
pub fn add_visibility_class<C>(
    mut world: DeferredWorld<'_>,
    HookContext { entity, .. }: HookContext,
) where
    C: 'static,
{
    if let Some(mut visibility_class) = world.get_mut::<VisibilityClass>(entity) {
        visibility_class.push(TypeId::of::<C>());
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use bevy_app::prelude::*;

    #[test]
    fn visibility_propagation() {
        let mut app = App::new();
        app.add_systems(Update, visibility_propagate_system);

        let root1 = app.world_mut().spawn(Visibility::Hidden).id();
        let root1_child1 = app.world_mut().spawn(Visibility::default()).id();
        let root1_child2 = app.world_mut().spawn(Visibility::Hidden).id();
        let root1_child1_grandchild1 = app.world_mut().spawn(Visibility::default()).id();
        let root1_child2_grandchild1 = app.world_mut().spawn(Visibility::default()).id();

        app.world_mut()
            .entity_mut(root1)
            .add_children(&[root1_child1, root1_child2]);
        app.world_mut()
            .entity_mut(root1_child1)
            .add_children(&[root1_child1_grandchild1]);
        app.world_mut()
            .entity_mut(root1_child2)
            .add_children(&[root1_child2_grandchild1]);

        let root2 = app.world_mut().spawn(Visibility::default()).id();
        let root2_child1 = app.world_mut().spawn(Visibility::default()).id();
        let root2_child2 = app.world_mut().spawn(Visibility::Hidden).id();
        let root2_child1_grandchild1 = app.world_mut().spawn(Visibility::default()).id();
        let root2_child2_grandchild1 = app.world_mut().spawn(Visibility::default()).id();

        app.world_mut()
            .entity_mut(root2)
            .add_children(&[root2_child1, root2_child2]);
        app.world_mut()
            .entity_mut(root2_child1)
            .add_children(&[root2_child1_grandchild1]);
        app.world_mut()
            .entity_mut(root2_child2)
            .add_children(&[root2_child2_grandchild1]);

        app.update();

        let is_visible = |e: Entity| {
            app.world()
                .entity(e)
                .get::<InheritedVisibility>()
                .unwrap()
                .get()
        };
        assert!(
            !is_visible(root1),
            "invisibility propagates down tree from root"
        );
        assert!(
            !is_visible(root1_child1),
            "invisibility propagates down tree from root"
        );
        assert!(
            !is_visible(root1_child2),
            "invisibility propagates down tree from root"
        );
        assert!(
            !is_visible(root1_child1_grandchild1),
            "invisibility propagates down tree from root"
        );
        assert!(
            !is_visible(root1_child2_grandchild1),
            "invisibility propagates down tree from root"
        );

        assert!(
            is_visible(root2),
            "visibility propagates down tree from root"
        );
        assert!(
            is_visible(root2_child1),
            "visibility propagates down tree from root"
        );
        assert!(
            !is_visible(root2_child2),
            "visibility propagates down tree from root, but local invisibility is preserved"
        );
        assert!(
            is_visible(root2_child1_grandchild1),
            "visibility propagates down tree from root"
        );
        assert!(
            !is_visible(root2_child2_grandchild1),
            "child's invisibility propagates down to grandchild"
        );
    }

    #[test]
    fn test_visibility_propagation_on_parent_change() {
        // Setup the world and schedule
        let mut app = App::new();

        app.add_systems(Update, visibility_propagate_system);

        // Create entities with visibility and hierarchy
        let parent1 = app.world_mut().spawn((Visibility::Hidden,)).id();
        let parent2 = app.world_mut().spawn((Visibility::Visible,)).id();
        let child1 = app.world_mut().spawn((Visibility::Inherited,)).id();
        let child2 = app.world_mut().spawn((Visibility::Inherited,)).id();

        // Build hierarchy
        app.world_mut()
            .entity_mut(parent1)
            .add_children(&[child1, child2]);

        // Run the system initially to set up visibility
        app.update();

        // Change parent visibility to Hidden
        app.world_mut()
            .entity_mut(parent2)
            .insert(Visibility::Visible);
        // Simulate a change in the parent component
        app.world_mut().entity_mut(child2).insert(ChildOf(parent2)); // example of changing parent

        // Run the system again to propagate changes
        app.update();

        let is_visible = |e: Entity| {
            app.world()
                .entity(e)
                .get::<InheritedVisibility>()
                .unwrap()
                .get()
        };

        // Retrieve and assert visibility

        assert!(
            !is_visible(child1),
            "Child1 should inherit visibility from parent"
        );

        assert!(
            is_visible(child2),
            "Child2 should inherit visibility from parent"
        );
    }

    #[test]
    fn test_visibility_propagation_on_parent_removed() {
        // Setup the world and schedule
        let mut app = App::new();

        app.add_systems(Update, visibility_propagate_system);

        // Create entities with visibility and hierarchy
        let parent = app.world_mut().spawn((Visibility::Hidden,)).id();
        let child = app.world_mut().spawn((Visibility::Inherited,)).id();

        // Build hierarchy
        app.world_mut().entity_mut(parent).add_children(&[child]);

        // Run the system initially to set up visibility
        app.update();

        let is_visible = |app: &App, e: Entity| {
            app.world()
                .entity(e)
                .get::<InheritedVisibility>()
                .unwrap()
                .get()
        };

        assert!(
            !is_visible(&app, child),
            "Child should inherit visibility from parent"
        );

        // Detach a child from the invisible parent
        app.world_mut().entity_mut(child).remove::<ChildOf>(); // example of changing parent

        // Run the system again to propagate changes
        app.update();

        // The child should now be visible as there is not parent to inherit
        // invisibility from.
        assert!(is_visible(&app, child), "Child should have become visible");
    }

    #[test]
    fn visibility_propagation_unconditional_visible() {
        use Visibility::{Hidden, Inherited, Visible};

        let mut app = App::new();
        app.add_systems(Update, visibility_propagate_system);

        let root1 = app.world_mut().spawn(Visible).id();
        let root1_child1 = app.world_mut().spawn(Inherited).id();
        let root1_child2 = app.world_mut().spawn(Hidden).id();
        let root1_child1_grandchild1 = app.world_mut().spawn(Visible).id();
        let root1_child2_grandchild1 = app.world_mut().spawn(Visible).id();

        let root2 = app.world_mut().spawn(Inherited).id();
        let root3 = app.world_mut().spawn(Hidden).id();

        app.world_mut()
            .entity_mut(root1)
            .add_children(&[root1_child1, root1_child2]);
        app.world_mut()
            .entity_mut(root1_child1)
            .add_children(&[root1_child1_grandchild1]);
        app.world_mut()
            .entity_mut(root1_child2)
            .add_children(&[root1_child2_grandchild1]);

        app.update();

        let is_visible = |e: Entity| {
            app.world()
                .entity(e)
                .get::<InheritedVisibility>()
                .unwrap()
                .get()
        };
        assert!(
            is_visible(root1),
            "an unconditionally visible root is visible"
        );
        assert!(
            is_visible(root1_child1),
            "an inheriting child of an unconditionally visible parent is visible"
        );
        assert!(
            !is_visible(root1_child2),
            "a hidden child on an unconditionally visible parent is hidden"
        );
        assert!(
            is_visible(root1_child1_grandchild1),
            "an unconditionally visible child of an inheriting parent is visible"
        );
        assert!(
            is_visible(root1_child2_grandchild1),
            "an unconditionally visible child of a hidden parent is visible"
        );
        assert!(is_visible(root2), "an inheriting root is visible");
        assert!(!is_visible(root3), "a hidden root is hidden");
    }

    #[test]
    fn visibility_propagation_change_detection() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(visibility_propagate_system);

        // Set up an entity hierarchy.

        let id1 = world.spawn(Visibility::default()).id();

        let id2 = world.spawn(Visibility::default()).id();
        world.entity_mut(id1).add_children(&[id2]);

        let id3 = world.spawn(Visibility::Hidden).id();
        world.entity_mut(id2).add_children(&[id3]);

        let id4 = world.spawn(Visibility::default()).id();
        world.entity_mut(id3).add_children(&[id4]);

        // Test the hierarchy.

        // Make sure the hierarchy is up-to-date.
        schedule.run(&mut world);
        world.clear_trackers();

        let mut q = world.query::<Ref<InheritedVisibility>>();

        assert!(!q.get(&world, id1).unwrap().is_changed());
        assert!(!q.get(&world, id2).unwrap().is_changed());
        assert!(!q.get(&world, id3).unwrap().is_changed());
        assert!(!q.get(&world, id4).unwrap().is_changed());

        world.clear_trackers();
        world.entity_mut(id1).insert(Visibility::Hidden);
        schedule.run(&mut world);

        assert!(q.get(&world, id1).unwrap().is_changed());
        assert!(q.get(&world, id2).unwrap().is_changed());
        assert!(!q.get(&world, id3).unwrap().is_changed());
        assert!(!q.get(&world, id4).unwrap().is_changed());

        world.clear_trackers();
        schedule.run(&mut world);

        assert!(!q.get(&world, id1).unwrap().is_changed());
        assert!(!q.get(&world, id2).unwrap().is_changed());
        assert!(!q.get(&world, id3).unwrap().is_changed());
        assert!(!q.get(&world, id4).unwrap().is_changed());

        world.clear_trackers();
        world.entity_mut(id3).insert(Visibility::Inherited);
        schedule.run(&mut world);

        assert!(!q.get(&world, id1).unwrap().is_changed());
        assert!(!q.get(&world, id2).unwrap().is_changed());
        assert!(!q.get(&world, id3).unwrap().is_changed());
        assert!(!q.get(&world, id4).unwrap().is_changed());

        world.clear_trackers();
        world.entity_mut(id2).insert(Visibility::Visible);
        schedule.run(&mut world);

        assert!(!q.get(&world, id1).unwrap().is_changed());
        assert!(q.get(&world, id2).unwrap().is_changed());
        assert!(q.get(&world, id3).unwrap().is_changed());
        assert!(q.get(&world, id4).unwrap().is_changed());

        world.clear_trackers();
        schedule.run(&mut world);

        assert!(!q.get(&world, id1).unwrap().is_changed());
        assert!(!q.get(&world, id2).unwrap().is_changed());
        assert!(!q.get(&world, id3).unwrap().is_changed());
        assert!(!q.get(&world, id4).unwrap().is_changed());
    }

    #[test]
    fn visibility_propagation_with_invalid_parent() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(visibility_propagate_system);

        let parent = world.spawn(()).id();
        let child = world.spawn(Visibility::default()).id();
        world.entity_mut(parent).add_children(&[child]);

        schedule.run(&mut world);
        world.clear_trackers();

        let child_visible = world.entity(child).get::<InheritedVisibility>().unwrap().0;
        // defaults to same behavior of parent not found: visible = true
        assert!(child_visible);
    }

    #[test]
    fn ensure_visibility_enum_size() {
        assert_eq!(1, size_of::<Visibility>());
        assert_eq!(1, size_of::<Option<Visibility>>());
    }

    #[derive(Component, Default, Clone, Reflect)]
    #[require(VisibilityClass)]
    #[reflect(Component, Default, Clone)]
    #[component(on_add = add_visibility_class::<Self>)]
    struct TestVisibilityClassHook;

    #[test]
    fn test_add_visibility_class_hook() {
        let mut world = World::new();
        let entity = world.spawn(TestVisibilityClassHook).id();
        let entity_clone = world.spawn_empty().id();
        world
            .entity_mut(entity)
            .clone_with_opt_out(entity_clone, |_| {});

        let entity_visibility_class = world.entity(entity).get::<VisibilityClass>().unwrap();
        assert_eq!(entity_visibility_class.len(), 1);

        let entity_clone_visibility_class =
            world.entity(entity_clone).get::<VisibilityClass>().unwrap();
        assert_eq!(entity_clone_visibility_class.len(), 1);
    }

    /// The mark of the cameras stays until their view of an entity changes, and
    /// only a real change of visibility counts as a change of the component.
    #[test]
    fn a_camera_marks_an_entity_until_it_leaves_the_view() {
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            bevy_asset::AssetPlugin::default(),
            bevy_mesh::MeshPlugin,
            bevy_transform::TransformPlugin,
            VisibilityPlugin,
        ));

        #[derive(Resource, Default)]
        struct Changes(Vec<Entity>);
        #[derive(Resource, Default)]
        struct MarkedByOthers(bool);
        app.init_resource::<Changes>()
            .init_resource::<MarkedByOthers>()
            .add_systems(
                PostUpdate,
                (
                    (|mut query: Query<&mut ViewVisibility>, mark: Res<MarkedByOthers>| {
                        if mark.0 {
                            query.iter_mut().for_each(|mut mark| mark.set_visible());
                        }
                    })
                    .in_set(VisibilitySystems::CheckVisibility),
                    (|query: Query<Entity, Changed<ViewVisibility>>,
                      mut changes: ResMut<Changes>| {
                        changes.0 = query.iter().collect();
                    })
                    .after(VisibilitySystems::MarkNewlyHiddenEntitiesInvisible),
                ),
            );
        app.world_mut().spawn((
            Camera::default(),
            Frustum::default(),
            VisibleEntities::default(),
        ));
        let entity = app
            .world_mut()
            .spawn((Visibility::Visible, GlobalTransform::IDENTITY))
            .id();
        let mut step = |edit: fn(&mut EntityWorldMut), others: bool| {
            app.world_mut().resource_mut::<MarkedByOthers>().0 = others;
            edit(&mut app.world_mut().entity_mut(entity));
            app.update();
            let visible = app.world().get::<ViewVisibility>(entity).unwrap().get();
            let changed = app.world().resource::<Changes>().0.contains(&entity);
            (visible, usize::from(changed))
        };
        fn nothing(_: &mut EntityWorldMut) {}
        fn hide(entity: &mut EntityWorldMut) {
            entity.insert(RenderLayers::layer(1));
        }
        fn show(entity: &mut EntityWorldMut) {
            entity.remove::<RenderLayers>();
        }
        fn overwrite(entity: &mut EntityWorldMut) {
            entity.insert(ViewVisibility::HIDDEN);
        }

        assert_eq!(step(nothing, false), (true, 1), "appears");
        assert_eq!(step(nothing, false), (true, 0), "stays");
        assert_eq!(step(hide, false), (false, 1), "leaves");
        assert_eq!(step(nothing, false), (false, 0), "stays away");
        assert_eq!(step(show, false), (true, 1), "returns");
        assert_eq!(step(hide, true), (true, 0), "leaves, but others see it");
        assert_eq!(step(nothing, true), (true, 0), "others still see it");
        assert_eq!(step(nothing, false), (false, 1), "nobody sees it");
        assert_eq!(step(show, false), (true, 1), "returns again");
        assert_eq!(
            step(overwrite, false),
            (true, 1),
            "someone overwrote the mark"
        );
        assert_eq!(step(nothing, false), (true, 0), "the mark is back");
    }

    #[test]
    fn view_visibility_lifecycle() {
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            bevy_asset::AssetPlugin::default(),
            bevy_mesh::MeshPlugin,
            bevy_transform::TransformPlugin,
            VisibilityPlugin,
        ));

        #[derive(Resource, Default)]
        struct ManualMark(bool);
        #[derive(Resource, Default)]
        struct ObservedChanged(bool);
        app.init_resource::<ManualMark>();
        app.init_resource::<ObservedChanged>();

        app.add_systems(
            PostUpdate,
            (
                (|mut q: Query<&mut ViewVisibility>, mark: Res<ManualMark>| {
                    if mark.0 {
                        for mut v in &mut q {
                            v.set_visible();
                        }
                    }
                })
                .in_set(VisibilitySystems::CheckVisibility),
                (|q: Query<(), Changed<ViewVisibility>>, mut observed: ResMut<ObservedChanged>| {
                    if !q.is_empty() {
                        observed.0 = true;
                    }
                })
                .after(VisibilitySystems::MarkNewlyHiddenEntitiesInvisible),
            ),
        );

        let entity = app.world_mut().spawn(ViewVisibility::HIDDEN).id();

        // Advance system ticks and clear spawn change
        app.update();
        app.world_mut().resource_mut::<ObservedChanged>().0 = false;

        // Frame 1: do nothing
        app.update();
        {
            assert!(
                !app.world()
                    .entity(entity)
                    .get::<ViewVisibility>()
                    .unwrap()
                    .get(),
                "Frame 1: should be hidden"
            );
            assert!(
                !app.world().resource::<ObservedChanged>().0,
                "Frame 1: should not be changed"
            );
        }

        // Frame 2: set entity as visible
        app.world_mut().resource_mut::<ManualMark>().0 = true;
        app.update();
        {
            assert!(
                app.world()
                    .entity(entity)
                    .get::<ViewVisibility>()
                    .unwrap()
                    .get(),
                "Frame 2: should be visible"
            );
            assert!(
                app.world().resource::<ObservedChanged>().0,
                "Frame 2: should be changed"
            );
        }

        // Frame 3: still visible
        app.world_mut().resource_mut::<ManualMark>().0 = true;
        app.world_mut().resource_mut::<ObservedChanged>().0 = false;
        app.update();
        {
            assert!(
                app.world()
                    .entity(entity)
                    .get::<ViewVisibility>()
                    .unwrap()
                    .get(),
                "Frame 3: should be visible"
            );
            assert!(
                !app.world().resource::<ObservedChanged>().0,
                "Frame 3: should NOT be changed"
            );
        }

        // Frame 4: do nothing (becomes hidden)
        app.world_mut().resource_mut::<ManualMark>().0 = false;
        app.world_mut().resource_mut::<ObservedChanged>().0 = false;
        app.update();
        {
            assert!(
                !app.world()
                    .entity(entity)
                    .get::<ViewVisibility>()
                    .unwrap()
                    .get(),
                "Frame 4: should be hidden"
            );
            assert!(
                app.world().resource::<ObservedChanged>().0,
                "Frame 4: should be changed"
            );
        }

        // Frame 5: do nothing
        app.world_mut().resource_mut::<ManualMark>().0 = false;
        app.world_mut().resource_mut::<ObservedChanged>().0 = false;
        app.update();
        {
            assert!(
                !app.world()
                    .entity(entity)
                    .get::<ViewVisibility>()
                    .unwrap()
                    .get(),
                "Frame 5: should be hidden"
            );
            assert!(
                !app.world().resource::<ObservedChanged>().0,
                "Frame 5: should NOT be changed"
            );
        }
    }
}
