//! Keeps a shadow map for as long as drawing it again would change nothing.
//!
//! The textures of the shadow maps live across frames, so a layer still holds
//! what was last drawn into it. Clearing and drawing a large layer is expensive
//! even when no mesh is in it. This module records what each layer holds, and
//! [`RetainedShadowMaps::admit`] tells the shadow pass whether the layer already
//! holds the map that the pass would draw.
//!
//! A map is a function of the light's matrices, the scissor rectangle, the
//! pipelines, and the casters: which ones there are, where they stand, and their
//! mesh data. All of these are compared by value. [`ShadowMapTolerance`] says how
//! far a light and a caster may be from where they were drawn.
//!
//! A map with a caster that can change without one of them changing is always
//! drawn. These are casters with a skin or morph targets, casters with a visibility
//! range, items that aren't meshes, and casters whose depth pass reads their
//! material. The last ones are described too if their material says how
//! ([`LodMorph`]).
//!
//! In the light of a spot light, most casters usually stand still while a few move.
//! The casters at rest are then kept in a copy of the map. The pass starts from that
//! copy and draws only the casters that move, which gives the same depths as drawing
//! all of them. A copy exists only as long as it is of use.

use core::{
    hash::{BuildHasher, Hash, Hasher},
    sync::atomic::{AtomicU32, Ordering},
};
use std::sync::Mutex;

use bevy_asset::{load_embedded_asset, AssetId, AssetServer};
use bevy_ecs::{
    entity::EntityHashMap,
    query::{Has, With},
    resource::Resource,
    system::{Query, Res, ResMut, SystemParam},
};
use bevy_material::{
    descriptor::{
        BindGroupLayoutDescriptor, CachedRenderPipelineId, FragmentState, RenderPipelineDescriptor,
        VertexState,
    },
    AlphaMode,
};
use bevy_math::{Affine3, Affine3A, Affine3Ext as _, DMat4, DVec4, Mat4, UVec4, Vec3};
use bevy_mesh::Mesh;
use bevy_platform::{collections::HashMap, hash::FixedHasher};
use bevy_render::{
    batching::gpu_preprocessing::BatchedInstanceBuffers,
    camera::ExtractedCamera,
    erased_render_asset::ErasedRenderAssets,
    mesh::RenderMesh,
    occlusion_culling::OcclusionCulling,
    render_asset::{ExtractedAssets, RenderAssets},
    render_phase::{BinnedRenderPhase, ViewBinnedRenderPhases},
    render_resource::{
        binding_types::texture_depth_2d, BindGroup, BindGroupEntries, BindGroupLayoutEntries,
        CompareFunction, DepthStencilState, Extent3d, PipelineCache, RenderPipelineId,
        ShaderStages, TextureDescriptor, TextureDimension, TextureUsages, TextureView,
        TextureViewDescriptor,
    },
    renderer::RenderDevice,
    sync_world::{MainEntity, MainEntityHashMap, MainEntityHashSet},
    view::{ExtractedView, RenderShadowLodOrigin, RenderVisibilityRanges, RetainedViewEntity},
};

use super::{
    light::{LightEntity, Shadow, ShadowBatchSetKey, ShadowBinKey, ShadowMapLayer, ShadowView},
    spot_shadow_tiles::SpotLightShadowMaps,
    MeshInputUniform, MeshUniform, MorphIndices, RenderMeshInstances, SkinUniforms,
    CORE_3D_SHADOW_MAP_FORMAT,
};
use crate::{
    get_mesh_instance_world_from_local, LodMorph, PreparedMaterial, RenderMaterialInstances,
};

/// The mesh instances whose place or mesh data differ from the previous frame,
/// when the GPU builds the instances.
///
/// [`RenderMeshInstancesCpu`](super::RenderMeshInstancesCpu) keeps its own list.
/// Extraction also visits instances that were only marked as changed. Those that
/// were written with the same values aren't listed here. An instance that differs
/// in nothing but its place comes with its motion.
#[derive(Resource, Default)]
pub struct MovedMeshInstances(pub(crate) MainEntityHashMap<Option<InstanceMotion>>);

/// The transforms of a mesh instance in the previous frame and in this one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InstanceMotion {
    pub(crate) from: Affine3,
    pub(crate) to: Affine3,
}

/// How far a light or a caster may be from where it was when a shadow map was
/// drawn before the map is drawn again.
///
/// Objects at rest in a physics simulation never stand quite still. The default is
/// zero, which draws a map again after any change.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowMapTolerance {
    /// The distance in world units by which a light, or a point of a caster, may be
    /// off. For a caster it holds within 10 units of the origin of its mesh, and
    /// grows in proportion beyond that.
    pub distance: f32,
    /// The distance in texels by which a map as a whole may be off because its light
    /// has turned.
    pub texels: f32,
}

impl ShadowMapTolerance {
    /// The distance from the origin of a mesh within which [`Self::distance`] holds.
    const REACH: f32 = 10.0;

    fn admits_caster(&self, drawn: &Affine3, now: &Affine3) -> bool {
        let turned = (0..3)
            .map(|axis| (now.matrix3.col(axis) - drawn.matrix3.col(axis)).length())
            .sum::<f32>();
        let moved = now.translation.distance(drawn.translation);
        // A comparison with a value that isn't a number is false.
        moved + Self::REACH * turned <= self.distance
    }

    fn admits_view(&self, drawn: &ShadowViewPlace, now: &ShadowViewPlace) -> bool {
        if drawn == now {
            return true;
        }
        let moved = now
            .world_from_view
            .translation
            .distance(drawn.world_from_view.translation);
        if self.texels <= 0.0 || drawn.texels != now.texels || !(moved <= self.distance) {
            return false;
        }
        // Where the far corners of the new map lie in the old one. They show how far
        // the light has turned. Without a far plane they are directions.
        let drawn_from_now = drawn.clip_from_world() * now.clip_from_world().inverse();
        let limit = 2.0 * f64::from(self.texels) / f64::from(now.texels.max(1));
        [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
            .into_iter()
            .all(|(x, y)| {
                let corner = drawn_from_now * DVec4::new(x, y, 0.0, 1.0);
                (corner.x / corner.w - x).abs() <= limit && (corner.y / corner.w - y).abs() <= limit
            })
    }
}

/// Where a shadow view is and what it covers.
#[derive(Clone, PartialEq, Debug)]
struct ShadowViewPlace {
    world_from_view: Affine3A,
    clip_from_view: Mat4,
    clip_from_world: Option<Mat4>,
    /// The length of the longer side of the map.
    texels: u32,
}

impl ShadowViewPlace {
    fn new(view: &ExtractedView) -> Self {
        Self {
            world_from_view: view.world_from_view.affine(),
            clip_from_view: view.clip_from_view,
            clip_from_world: view.clip_from_world,
            texels: view.viewport.z.max(view.viewport.w),
        }
    }

    fn clip_from_world(&self) -> DMat4 {
        match self.clip_from_world {
            Some(clip_from_world) => clip_from_world.as_dmat4(),
            None => {
                self.clip_from_view.as_dmat4()
                    * Mat4::from(self.world_from_view).as_dmat4().inverse()
            }
        }
    }
}

/// Whether two descriptions of an instance put the same triangles in the same
/// place in a pass that reads neither the material nor a skin.
pub(crate) fn same_geometry(a: &MeshInputUniform, b: &MeshInputUniform) -> bool {
    a.world_from_local == b.world_from_local
        && a.flags == b.flags
        && a.first_vertex_index == b.first_vertex_index
        && a.first_index_index == b.first_index_index
        && a.index_count == b.index_count
        && a.current_skin_index == b.current_skin_index
        && a.morph_descriptor_index == b.morph_descriptor_index
        && a.metadata_index == b.metadata_index
}

/// The motion between two descriptions of an instance, if they differ in nothing
/// else that [`same_geometry`] compares.
pub(crate) fn only_moved(
    previous: &MeshInputUniform,
    now: &MeshInputUniform,
) -> Option<InstanceMotion> {
    let in_place = MeshInputUniform {
        world_from_local: now.world_from_local,
        ..*previous
    };
    same_geometry(&in_place, now).then(|| InstanceMotion {
        from: Affine3::from_transpose(previous.world_from_local),
        to: Affine3::from_transpose(now.world_from_local),
    })
}

/// What decides where a vertex shader with a [`LodMorph`] puts the vertices of a
/// mesh. Equal values give equal positions. `nearest` and `farthest` enclose the
/// distances between the camera and the vertices.
fn lod_morph_state(morph: &LodMorph, origin: Vec3, nearest: f32, farthest: f32) -> u64 {
    let mut state = FixedHasher.build_hasher();
    morph.revision.hash(&mut state);
    if farthest <= morph.start {
        0u8.hash(&mut state);
    } else if nearest >= morph.end {
        1u8.hash(&mut state);
    } else {
        2u8.hash(&mut state);
        for value in [morph.start, morph.end, origin.x, origin.y, origin.z] {
            value.to_bits().hash(&mut state);
        }
    }
    state.finish()
}

/// Encloses the distances between `origin` and the points of a mesh, given the
/// middle and half of the size of the mesh in its own space.
fn distances(origin: Vec3, world_from_local: &Affine3, middle: Vec3, half: Vec3) -> (f32, f32) {
    let matrix = &world_from_local.matrix3;
    let offset = matrix.mul_vec3(middle) + world_from_local.translation - origin;
    let half =
        matrix.x_axis.abs() * half.x + matrix.y_axis.abs() * half.y + matrix.z_axis.abs() * half.z;
    let nearest = (offset.abs() - half).max(Vec3::ZERO).length();
    let farthest = (offset.abs() + half).length();
    // The shader computes the distance with its own rounding.
    let rounding = 1.0e-5 * farthest;
    (nearest - rounding, farthest + rounding)
}

/// The part of each shadow map that is drawn, by shadow view, in texels: the
/// offset and then the size.
///
/// A view that isn't listed is drawn whole. The renderer never changes this; an
/// application that can prove that nothing samples the rest of a map writes it
/// between [`prepare_lights`](super::prepare_lights) and the shadow passes.
#[derive(Resource, Default)]
pub struct ShadowMapScissors(pub EntityHashMap<UVec4>);

/// How a pass brings a shadow map up to date.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ShadowMapDrawing {
    /// The map is up to date.
    Keep,
    /// By drawing all casters.
    Whole,
    /// By drawing the moving casters on top of the copy that holds the others, after
    /// drawing that copy if necessary.
    OnCopy { draw_copy: bool },
}

/// The pipelines that prepare a part of a texture layer before casters are drawn.
pub(crate) struct ShadowTilePipelines {
    /// Clears it.
    pub(crate) clear: CachedRenderPipelineId,
    /// Fills it with a copy of the casters at rest, where [`COPIES_SUPPORTED`].
    pub(crate) copy: Option<CachedRenderPipelineId>,
    layout: BindGroupLayoutDescriptor,
}

/// WebGL 2 can't read a depth texture without a comparison.
const COPIES_SUPPORTED: bool = !cfg!(all(
    feature = "webgl",
    target_arch = "wasm32",
    not(feature = "webgpu")
));

/// A copy of the map of a spot light that holds only the casters at rest.
#[derive(Clone)]
pub(crate) struct RestingCasters {
    pub(crate) view: TextureView,
    pub(crate) bind_group: BindGroup,
    size: u32,
    holds: Option<ShadowMapContents>,
    /// The number of frames since the copy was last wanted.
    idle: u32,
}

/// The state of those casters of a spot light that are at rest.
struct CastersAtRest {
    /// Stands for the set of these casters.
    members: u64,
    morph_state: u64,
    revision: u64,
    place: ShadowViewPlace,
    /// Whether the map should be drawn on top of a copy of these casters.
    want_copy: bool,
}

/// The state of the casters of one shadow view.
struct ShadowCasters {
    /// The revision of the render phase, which covers the set of casters.
    phase_revision: u64,
    /// The state of the casters whose shape depends on their material and on the
    /// camera.
    morph_state: u64,
    /// Changes whenever the set of casters, or the geometry of one, changes.
    revision: u64,
    /// Whether the map can only change along with `revision` and the view.
    steady: bool,
    /// For a spot light that has both moving casters and others.
    at_rest: Option<CastersAtRest>,
}

/// What a layer of a shadow map texture holds.
#[derive(Clone, PartialEq, Debug)]
enum ShadowMapContents {
    /// Nothing but the clear value, which doesn't depend on the light.
    Empty,
    /// The casters of a view.
    Drawn {
        view: RetainedViewEntity,
        casters: u64,
        pipelines: Vec<RenderPipelineId>,
        place: ShadowViewPlace,
        scissor: Option<UVec4>,
    },
}

impl ShadowMapContents {
    /// Whether a layer that holds this needn't be drawn again to hold `now`.
    fn serves(&self, now: &Self, tolerance: &ShadowMapTolerance) -> bool {
        match (self, now) {
            (
                Self::Drawn {
                    view,
                    casters,
                    pipelines,
                    place,
                    scissor,
                },
                Self::Drawn {
                    view: now_view,
                    casters: now_casters,
                    pipelines: now_pipelines,
                    place: now_place,
                    scissor: now_scissor,
                },
            ) => {
                view == now_view
                    && casters == now_casters
                    && pipelines == now_pipelines
                    && scissor == now_scissor
                    && tolerance.admits_view(place, now_place)
            }
            _ => self == now,
        }
    }
}

/// What each layer of the shadow map textures holds, and the state of the
/// casters that decides whether it is still current.
#[derive(Resource, Default)]
pub struct RetainedShadowMaps {
    casters: HashMap<RetainedViewEntity, ShadowCasters>,
    previous_casters: HashMap<RetainedViewEntity, ShadowCasters>,
    next_revision: u64,
    /// The casters that move, with the number of frames since they last did.
    moving: MainEntityHashMap<u32>,
    /// The casters that began to move in the previous frame, or came to rest.
    reclassified: MainEntityHashSet,
    copies: Mutex<HashMap<RetainedViewEntity, RestingCasters>>,
    pipelines: Option<ShadowTilePipelines>,
    /// Where each caster was before it moved by less than the tolerance.
    resting: MainEntityHashMap<Affine3>,
    tolerance: ShadowMapTolerance,
    /// The passes read the world, so what they record needs a lock.
    layers: Mutex<HashMap<ShadowMapLayer, ShadowMapContents>>,
    drawn: AtomicU32,
    kept: AtomicU32,
    on_copy: AtomicU32,
}

/// The number of frames after which a caster that no longer moves counts as resting.
const FRAMES_TO_REST: u32 = 30;
/// The number of frames after which a copy that isn't of use is dropped.
const FRAMES_TO_DROP_COPY: u32 = 60;

impl RetainedShadowMaps {
    /// The number of shadow maps that were drawn and that were kept in the most
    /// recent frame.
    pub fn counts(&self) -> (u32, u32) {
        (
            self.drawn.load(Ordering::Relaxed),
            self.kept.load(Ordering::Relaxed),
        )
    }

    /// The number of drawn maps that began with a copy of the casters at rest.
    pub fn drawn_on_copy(&self) -> u32 {
        self.on_copy.load(Ordering::Relaxed)
    }

    pub(crate) fn is_moving(&self, caster: MainEntity) -> bool {
        self.moving.contains_key(&caster)
    }

    /// The casters for which [`Self::is_moving`] has changed since the phases were
    /// last filled.
    pub(crate) fn reclassified(&self) -> &MainEntityHashSet {
        &self.reclassified
    }

    pub(crate) fn pipelines(&self) -> &ShadowTilePipelines {
        self.pipelines
            .as_ref()
            .expect("`note_shadow_casters` runs before the shadow passes")
    }

    pub(crate) fn copy(&self, view: &RetainedViewEntity) -> Option<RestingCasters> {
        self.copies.lock().unwrap().get(view).cloned()
    }

    /// Notes which casters move, given those that moved since the previous frame.
    fn note_moving(&mut self, moved: &MainEntityHashSet) {
        self.reclassified.clear();
        for frames in self.moving.values_mut() {
            *frames += 1;
        }
        for entity in moved {
            if self.moving.insert(*entity, 0).is_none() {
                self.reclassified.insert(*entity);
            }
        }
        let reclassified = &mut self.reclassified;
        self.moving.retain(|entity, frames| {
            let moves = *frames < FRAMES_TO_REST;
            if !moves {
                reclassified.insert(*entity);
            }
            moves
        });
    }

    /// Whether a change of an instance changes the shadow maps that it is in.
    /// Several small motions add up.
    fn note_change(&mut self, entity: MainEntity, motion: Option<InstanceMotion>) -> bool {
        if let Some(motion) = motion {
            let rest = *self.resting.get(&entity).unwrap_or(&motion.from);
            if self.tolerance.admits_caster(&rest, &motion.to) {
                self.resting.insert(entity, rest);
                return false;
            }
        }
        self.resting.remove(&entity);
        true
    }

    fn note_casters(
        &mut self,
        view: RetainedViewEntity,
        phase_revision: u64,
        morph_state: u64,
        changed: bool,
        steady: bool,
        at_rest: Option<CastersAtRest>,
    ) {
        let revision = match self.previous_casters.get(&view) {
            // A view that wasn't there in the previous frame has missed changes.
            Some(previous)
                if !changed
                    && previous.phase_revision == phase_revision
                    && previous.morph_state == morph_state =>
            {
                previous.revision
            }
            _ => {
                self.next_revision += 1;
                self.next_revision
            }
        };
        self.casters.insert(
            view,
            ShadowCasters {
                phase_revision,
                morph_state,
                revision,
                steady,
                at_rest,
            },
        );
    }

    /// Compares the casters at rest with those of the previous frame.
    fn note_casters_at_rest(
        &mut self,
        view: RetainedViewEntity,
        members: u64,
        morph_state: u64,
        place: ShadowViewPlace,
        changed: bool,
    ) -> CastersAtRest {
        let previous = self
            .previous_casters
            .get(&view)
            .and_then(|previous| previous.at_rest.as_ref())
            .filter(|previous| {
                !changed && previous.members == members && previous.morph_state == morph_state
            });
        match previous {
            Some(previous) => CastersAtRest {
                members,
                morph_state,
                revision: previous.revision,
                // While the light moves, a copy would be out of date in every frame.
                want_copy: self.tolerance.admits_view(&previous.place, &place),
                place,
            },
            None => {
                self.next_revision += 1;
                CastersAtRest {
                    members,
                    morph_state,
                    revision: self.next_revision,
                    want_copy: false,
                    place,
                }
            }
        }
    }

    /// Says how a pass must bring a map up to date, and records that it is about to
    /// do so.
    pub(crate) fn admit(
        &self,
        layer: ShadowMapLayer,
        view: &ExtractedView,
        phase: &BinnedRenderPhase<Shadow>,
        scissor: Option<UVec4>,
        pipeline_cache: &PipelineCache,
    ) -> ShadowMapDrawing {
        let contents = self.contents(view, phase, scissor, pipeline_cache);
        if !self.record(layer, contents) {
            self.kept.fetch_add(1, Ordering::Relaxed);
            return ShadowMapDrawing::Keep;
        }
        self.drawn.fetch_add(1, Ordering::Relaxed);
        let drawing = self
            .admit_copy(view, phase, pipeline_cache)
            .map_or(ShadowMapDrawing::Whole, |draw_copy| {
                ShadowMapDrawing::OnCopy { draw_copy }
            });
        if drawing != ShadowMapDrawing::Whole {
            self.on_copy.fetch_add(1, Ordering::Relaxed);
        }
        drawing
    }

    /// Returns `None` if a map must be drawn without a copy of the casters at rest, and
    /// otherwise whether that copy must be drawn first.
    fn admit_copy(
        &self,
        view: &ExtractedView,
        phase: &BinnedRenderPhase<Shadow>,
        pipeline_cache: &PipelineCache,
    ) -> Option<bool> {
        let casters = self.casters.get(&view.retained_view_entity)?;
        let at_rest = casters.at_rest.as_ref().filter(|rest| rest.want_copy)?;
        pipeline_cache.get_render_pipeline(self.pipelines.as_ref()?.copy?)?;
        let contents = ShadowMapContents::Drawn {
            view: view.retained_view_entity,
            casters: at_rest.revision,
            pipelines: pipelines(phase, pipeline_cache, |key| !key.moving)?,
            place: ShadowViewPlace::new(view),
            scissor: None,
        };
        let mut copies = self.copies.lock().unwrap();
        let copy = copies.get_mut(&view.retained_view_entity)?;
        let current = copy
            .holds
            .as_ref()
            .is_some_and(|held| held.serves(&contents, &self.tolerance));
        if !current {
            copy.holds = Some(contents);
        }
        Some(!current)
    }

    /// Forgets what a layer holds, after a pass has failed. The copies may be affected
    /// as well.
    pub(crate) fn forget(&self, layer: ShadowMapLayer) {
        self.layers.lock().unwrap().remove(&layer);
        for copy in self.copies.lock().unwrap().values_mut() {
            copy.holds = None;
        }
    }

    fn record(&self, layer: ShadowMapLayer, contents: Option<ShadowMapContents>) -> bool {
        let mut layers = self.layers.lock().unwrap();
        match contents {
            Some(contents) => {
                if layers
                    .get(&layer)
                    .is_some_and(|held| held.serves(&contents, &self.tolerance))
                {
                    return false;
                }
                layers.retain(|other, _| !other.overlaps(&layer));
                layers.insert(layer, contents);
            }
            None => layers.retain(|other, _| !other.overlaps(&layer)),
        }
        true
    }

    /// Describes the map that a pass would draw now, or returns `None` if it can
    /// change without a change in the description.
    fn contents(
        &self,
        view: &ExtractedView,
        phase: &BinnedRenderPhase<Shadow>,
        scissor: Option<UVec4>,
        pipeline_cache: &PipelineCache,
    ) -> Option<ShadowMapContents> {
        if phase.is_empty() {
            return Some(ShadowMapContents::Empty);
        }
        let casters = self.casters.get(&view.retained_view_entity)?;
        if !casters.steady {
            return None;
        }
        Some(ShadowMapContents::Drawn {
            view: view.retained_view_entity,
            casters: casters.revision,
            pipelines: pipelines(phase, pipeline_cache, |_| true)?,
            place: ShadowViewPlace::new(view),
            scissor,
        })
    }
}

/// The pipelines of some batch sets, or `None` if one is still being compiled. Its
/// casters are missing from the map.
///
/// A shader that is loaded again gives the pipeline another ID.
fn pipelines(
    phase: &BinnedRenderPhase<Shadow>,
    pipeline_cache: &PipelineCache,
    condition: impl Fn(&ShadowBatchSetKey) -> bool,
) -> Option<Vec<RenderPipelineId>> {
    phase
        .batch_set_keys()
        .filter(|key| condition(key))
        .map(|key| Some(pipeline_cache.get_render_pipeline(key.pipeline)?.id()))
        .collect()
}

/// The casters whose vertex shader reads their material.
#[derive(SystemParam)]
pub struct MorphingCasters<'w, 's> {
    material_instances: Res<'w, RenderMaterialInstances>,
    materials: Res<'w, ErasedRenderAssets<PreparedMaterial>>,
    meshes: Res<'w, RenderAssets<RenderMesh>>,
    instance_buffers: Option<Res<'w, BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    shadow_lod_origin: Res<'w, RenderShadowLodOrigin>,
    cameras: Query<'w, 's, &'static ExtractedView, With<ExtractedCamera>>,
}

impl MorphingCasters<'_, '_> {
    /// Where the depth pass of a shadow view takes the camera to be.
    fn lod_origin(&self, view: &RetainedViewEntity) -> Vec3 {
        view.auxiliary_entity
            .and_then(|camera| {
                self.cameras
                    .iter()
                    .find(|view| view.retained_view_entity.main_entity == camera)
            })
            .map_or(self.shadow_lod_origin.0, |camera| {
                camera.world_from_view.translation()
            })
    }

    /// The state of all such casters in a phase, and of those that are at rest, or
    /// `None` if it isn't known for one of them.
    fn state(
        &self,
        view: &RetainedViewEntity,
        phase: &BinnedRenderPhase<Shadow>,
        mesh_instances: &RenderMeshInstances,
    ) -> Option<(u64, u64)> {
        if phase
            .batch_set_keys()
            .all(|key| key.material_bind_group_index.is_none())
        {
            return Some((0, 0));
        }
        let origin = self.lod_origin(view);
        phase
            .entities_in_batch_sets(|key| key.material_bind_group_index.is_some())
            .try_fold((0u64, 0u64), |(all, at_rest), entity| {
                let caster = self.caster_state(entity, origin, mesh_instances)?;
                let moving = phase.batch_set_key(entity).is_some_and(|key| key.moving);
                // The phase lists its casters in no fixed order.
                Some((
                    all.wrapping_add(caster),
                    at_rest.wrapping_add(if moving { 0 } else { caster }),
                ))
            })
    }

    fn caster_state(
        &self,
        entity: MainEntity,
        origin: Vec3,
        mesh_instances: &RenderMeshInstances,
    ) -> Option<u64> {
        let material = self.material_instances.instances.get(&entity)?;
        let material = self.materials.get(material.asset_id)?;
        // Another alpha mode gives the depth pass a fragment shader.
        if material.properties.alpha_mode != AlphaMode::Opaque {
            return None;
        }
        let morph = material.lod_morph.as_ref()?;
        let instance = mesh_instances.render_mesh_queue_data(entity)?;
        let mesh = self.meshes.get(instance.mesh_asset_id())?;
        let world_from_local = get_mesh_instance_world_from_local(
            entity,
            instance.current_uniform_index,
            mesh_instances,
            self.instance_buffers.as_deref(),
        );
        let (nearest, farthest) = distances(
            origin,
            &world_from_local,
            mesh.aabb_center,
            mesh.aabb_half_extents,
        );
        let mut state = FixedHasher.build_hasher();
        entity.hash(&mut state);
        lod_morph_state(morph, origin, nearest, farthest).hash(&mut state);
        Some(state.finish())
    }
}

/// Finds out which shadow views have casters that changed since the last frame.
pub fn note_shadow_casters(
    mut retained: ResMut<RetainedShadowMaps>,
    allocations: Res<super::ShadowTextureAllocations>,
    phases: Res<ViewBinnedRenderPhases<Shadow>>,
    views: Query<(&ExtractedView, Has<OcclusionCulling>, &LightEntity), With<ShadowView>>,
    mesh_instances: Res<RenderMeshInstances>,
    moved: Res<MovedMeshInstances>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    skins: Res<SkinUniforms>,
    morphs: Res<MorphIndices>,
    ranges: Res<RenderVisibilityRanges>,
    morphing: MorphingCasters,
    tolerance: Res<ShadowMapTolerance>,
    spot_maps: Res<SpotLightShadowMaps>,
    (render_device, pipeline_cache, asset_server): (
        Res<RenderDevice>,
        Res<PipelineCache>,
        Res<AssetServer>,
    ),
) {
    let retained = &mut *retained;
    if retained.pipelines.is_none() {
        retained.pipelines = Some(ShadowTilePipelines::new(&pipeline_cache, &asset_server));
    }
    retained.tolerance = *tolerance;
    core::mem::swap(&mut retained.casters, &mut retained.previous_casters);
    retained.casters.clear();
    *retained.drawn.get_mut() = 0;
    *retained.kept.get_mut() = 0;
    *retained.on_copy.get_mut() = 0;
    retained
        .layers
        .get_mut()
        .unwrap()
        .retain(|layer, _| allocations.contains(layer));

    let mut changed_casters = MainEntityHashSet::default();
    let mut moved_casters = MainEntityHashSet::default();
    let mut note_change = |entity: &MainEntity, motion: &Option<InstanceMotion>| {
        if retained.note_change(*entity, *motion) {
            changed_casters.insert(*entity);
            if motion.is_some() || retained.is_moving(*entity) {
                moved_casters.insert(*entity);
            }
        }
    };
    match *mesh_instances {
        RenderMeshInstances::CpuBuilding(ref instances) => instances
            .moved_entities()
            .iter()
            .for_each(|(entity, motion)| note_change(entity, motion)),
        RenderMeshInstances::GpuBuilding(_) => moved
            .0
            .iter()
            .for_each(|(entity, motion)| note_change(entity, motion)),
    }
    retained
        .resting
        .retain(|entity, _| mesh_instances.mesh_asset_id(*entity).is_some());

    // The phases of this frame are full, so the next frame sorts the casters anew.
    retained.note_moving(&moved_casters);

    for copy in retained.copies.get_mut().unwrap().values_mut() {
        copy.idle += 1;
    }
    let copies_allowed = spot_maps.copy_resting_casters && COPIES_SUPPORTED;

    for (view, occlusion_culling, light) in &views {
        let Some(phase) = phases.get(&view.retained_view_entity) else {
            continue;
        };
        let morph_state = morphing.state(&view.retained_view_entity, phase, &mesh_instances);
        let steady = !occlusion_culling
            && phase.non_mesh_items.is_empty()
            && morph_state.is_some()
            && !skins.entities().any(|entity| phase.contains(entity))
            && !morphs.entities().any(|entity| phase.contains(entity))
            && !ranges.entities().any(|entity| phase.contains(entity));
        let (morph_state, morph_state_at_rest) = morph_state.unwrap_or_default();
        let unknown_change = !steady
            // `added` holds every mesh whose data is uploaded in this frame.
            || extracted_meshes
                .added
                .iter()
                .any(|mesh| phase.contains_bin(&bin_key(*mesh)));
        let mut changed = unknown_change;
        let mut changed_at_rest = unknown_change;
        for entity in &changed_casters {
            if let Some(key) = phase.batch_set_key(*entity) {
                changed = true;
                changed_at_rest |= !key.moving;
            }
        }

        let at_rest = (copies_allowed
            && steady
            && matches!(light, LightEntity::Spot { .. })
            && phase.batch_set_keys().any(|key| key.moving)
            && phase.batch_set_keys().any(|key| !key.moving))
        .then(|| {
            let members = phase
                .entities_in_batch_sets(|key| !key.moving)
                .fold(0u64, |members, entity| {
                    members.wrapping_add(FixedHasher.hash_one(entity))
                });
            retained.note_casters_at_rest(
                view.retained_view_entity,
                members,
                morph_state_at_rest,
                ShadowViewPlace::new(view),
                changed_at_rest,
            )
        });
        if at_rest.as_ref().is_some_and(|rest| rest.want_copy) {
            let size = view.viewport.z;
            let copies = retained.copies.get_mut().unwrap();
            let copy = copies
                .entry(view.retained_view_entity)
                .and_modify(|copy| {
                    if copy.size != size {
                        copy.idle = u32::MAX;
                    }
                })
                .or_insert_with(|| {
                    let pipelines = retained.pipelines.as_ref().unwrap();
                    RestingCasters::new(&render_device, &pipeline_cache, pipelines, size)
                });
            if copy.idle == u32::MAX {
                let pipelines = retained.pipelines.as_ref().unwrap();
                *copy = RestingCasters::new(&render_device, &pipeline_cache, pipelines, size);
            }
            copy.idle = 0;
        }

        retained.note_casters(
            view.retained_view_entity,
            phase.contents_revision(),
            morph_state,
            changed,
            steady,
            at_rest,
        );
    }

    retained
        .copies
        .get_mut()
        .unwrap()
        .retain(|_, copy| copy.idle <= FRAMES_TO_DROP_COPY);
}

impl ShadowTilePipelines {
    fn new(pipeline_cache: &PipelineCache, asset_server: &AssetServer) -> Self {
        let shader = load_embedded_asset!(asset_server, "shadow_tile.wesl");
        let layout = BindGroupLayoutDescriptor::new(
            "shadow_resting_casters_layout",
            &BindGroupLayoutEntries::single(ShaderStages::FRAGMENT, texture_depth_2d()),
        );
        let clear = RenderPipelineDescriptor {
            label: Some("shadow_tile_clear".into()),
            vertex: VertexState {
                shader: shader.clone(),
                entry_point: Some("vertex".into()),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: CORE_3D_SHADOW_MAP_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            ..Default::default()
        };
        let copy = RenderPipelineDescriptor {
            label: Some("shadow_tile_copy".into()),
            layout: vec![layout.clone()],
            fragment: Some(FragmentState {
                shader,
                entry_point: Some("copy".into()),
                ..Default::default()
            }),
            ..clear.clone()
        };
        Self {
            clear: pipeline_cache.queue_render_pipeline(clear),
            copy: COPIES_SUPPORTED.then(|| pipeline_cache.queue_render_pipeline(copy)),
            layout,
        }
    }
}

impl RestingCasters {
    fn new(
        render_device: &RenderDevice,
        pipeline_cache: &PipelineCache,
        pipelines: &ShadowTilePipelines,
        size: u32,
    ) -> Self {
        let view = render_device
            .create_texture(&TextureDescriptor {
                label: Some("shadow_resting_casters"),
                size: Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: CORE_3D_SHADOW_MAP_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default());
        let bind_group = render_device.create_bind_group(
            "shadow_resting_casters",
            &pipeline_cache.get_bind_group_layout(&pipelines.layout),
            &BindGroupEntries::single(&view),
        );
        Self {
            view,
            bind_group,
            size,
            holds: None,
            idle: 0,
        }
    }
}

fn bin_key(mesh: AssetId<Mesh>) -> ShadowBinKey {
    ShadowBinKey {
        asset_id: mesh.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::entity::Entity;
    use bevy_render::{render_resource::TextureId, sync_world::MainEntity};

    fn view() -> RetainedViewEntity {
        RetainedViewEntity::new(MainEntity::from(Entity::from_raw_u32(1).unwrap()), None, 0)
    }

    /// A lamp with a cone of 60 degrees.
    fn place(world_from_view: Affine3A) -> ShadowViewPlace {
        ShadowViewPlace {
            world_from_view,
            clip_from_view: Mat4::perspective_infinite_reverse_rh(1.0472, 1.0, 0.1),
            clip_from_world: None,
            texels: 2048,
        }
    }

    const TOLERANCE: ShadowMapTolerance = ShadowMapTolerance {
        distance: 2.0e-5,
        texels: 1.0 / 64.0,
    };

    #[test]
    fn a_lamp_that_creeps_keeps_its_map_until_it_has_moved_too_far() {
        let maps = RetainedShadowMaps {
            tolerance: TOLERANCE,
            ..Default::default()
        };
        let layer = ShadowMapLayer::test(TextureId::new(), 0, None);
        assert!(maps.record(layer, drawn(1, 24.0)));
        for step in 1..=9 {
            assert!(!maps.record(layer, drawn(1, 24.0 + 2.0e-6 * step as f32)));
        }
        assert!(maps.record(layer, drawn(1, 24.0 + 3.0e-5)), "it adds up");
        assert!(maps.record(layer, drawn(2, 24.0 + 3.0e-5)), "a caster");
        // A texel is about half a milliradian wide.
        let turned = |angle| place(Affine3A::from_rotation_y(angle));
        assert!(TOLERANCE.admits_view(&turned(0.0), &turned(2.0e-6)));
        assert!(!TOLERANCE.admits_view(&turned(0.0), &turned(2.0e-5)));
        assert!(!TOLERANCE.admits_view(&turned(0.0), &turned(f32::NAN)));
        let exact = ShadowMapTolerance::default();
        assert!(exact.admits_view(&turned(0.5), &turned(0.5)));
        assert!(!exact.admits_view(&turned(0.0), &turned(2.0e-6)));
    }

    #[test]
    fn small_motions_of_a_caster_add_up() {
        let entity = MainEntity::from(Entity::from_raw_u32(7).unwrap());
        let at = |x| Affine3::from_translation(Vec3::X * x);
        let step = |from, to| {
            Some(InstanceMotion {
                from: at(from),
                to: at(to),
            })
        };
        let mut maps = RetainedShadowMaps::default();
        assert!(maps.note_change(entity, step(0.0, 1.0e-6)), "exact");
        maps.tolerance = TOLERANCE;
        assert!(!maps.note_change(entity, step(0.0, 1.5e-5)));
        assert!(maps.note_change(entity, step(1.5e-5, 3.0e-5)));
        assert!(!maps.note_change(entity, step(3.0e-5, 4.5e-5)));
        assert!(maps.note_change(entity, None), "another mesh");
        assert!(maps.resting.is_empty());
        let turned = InstanceMotion {
            from: Affine3::IDENTITY,
            to: Affine3::from(Affine3A::from_rotation_y(1.0e-4)),
        };
        assert!(maps.note_change(entity, Some(turned)));
    }

    #[test]
    fn a_morphing_caster_follows_the_camera_only_inside_its_band() {
        let morph = LodMorph {
            start: 10.0,
            end: 20.0,
            revision: 1,
        };
        let world = Affine3::from_translation(Vec3::X * 100.0);
        let state = |morph: &LodMorph, x: f32| {
            let origin = Vec3::X * x;
            let (nearest, farthest) = distances(origin, &world, Vec3::ZERO, Vec3::splat(1.0));
            lod_morph_state(morph, origin, nearest, farthest)
        };
        assert_eq!(state(&morph, 98.0), state(&morph, 99.0));
        assert_eq!(state(&morph, 50.0), state(&morph, 60.0));
        assert_ne!(state(&morph, 50.0), state(&morph, 98.0));
        assert_ne!(state(&morph, 85.0), state(&morph, 85.1));
        assert_eq!(state(&morph, 85.0), state(&morph, 85.0));
        // The nearest corner is at 19.5 m, so the camera still has influence.
        assert_ne!(state(&morph, 79.5), state(&morph, 50.0));
        let other = LodMorph {
            revision: 2,
            ..morph
        };
        assert_ne!(state(&morph, 50.0), state(&other, 50.0));
    }

    fn drawn(casters: u64, x: f32) -> Option<ShadowMapContents> {
        Some(ShadowMapContents::Drawn {
            view: view(),
            casters,
            pipelines: Vec::new(),
            place: place(Affine3A::from_translation(Vec3::X * x)),
            scissor: None,
        })
    }

    #[test]
    fn a_layer_is_drawn_again_only_when_it_would_hold_something_else() {
        let maps = RetainedShadowMaps::default();
        let texture = TextureId::new();
        let layer = ShadowMapLayer::test(texture, 0, None);
        assert!(maps.record(layer, drawn(1, 0.0)), "nothing is there yet");
        assert!(!maps.record(layer, drawn(1, 0.0)));
        assert!(maps.record(layer, drawn(2, 0.0)), "a caster changed");
        assert!(maps.record(layer, drawn(2, 1.0)), "the light moved");
        assert!(maps.record(layer, None), "contents that can't be described");
        assert!(maps.record(layer, None));
        assert!(maps.record(layer, drawn(2, 1.0)), "after unknown contents");
        assert!(maps.record(layer, Some(ShadowMapContents::Empty)));
        assert!(!maps.record(layer, Some(ShadowMapContents::Empty)));
        // Two cameras draw their cascades into the same layers.
        assert!(maps.record(layer, drawn(2, 1.0)));
        maps.forget(layer);
        assert!(maps.record(layer, drawn(2, 1.0)));
        assert!(maps.record(
            ShadowMapLayer::test(TextureId::new(), 0, None),
            drawn(2, 1.0)
        ));
    }

    #[test]
    fn a_view_that_was_absent_gets_a_new_revision() {
        let mut maps = RetainedShadowMaps::default();
        let mut frame = |present: bool, phase: u64, changed: bool| {
            let maps = &mut maps;
            core::mem::swap(&mut maps.casters, &mut maps.previous_casters);
            maps.casters.clear();
            if present {
                maps.note_casters(view(), phase, 0, changed, true, None);
            }
            maps.casters.get(&view()).map(|casters| casters.revision)
        };
        let first = frame(true, 7, false);
        assert_eq!(frame(true, 7, false), first);
        let moved = frame(true, 7, true);
        assert_ne!(moved, first);
        let phase = frame(true, 8, false);
        assert_ne!(phase, moved);
        frame(false, 0, false);
        let returned = frame(true, 8, false);
        assert!(returned != phase && returned != first && returned != moved);
    }

    #[test]
    fn only_values_that_move_triangles_count_as_a_change() {
        let instance = MeshInputUniform::default();
        let same = MeshInputUniform {
            timestamp: 9,
            previous_input_index: 4,
            material_and_lightmap_bind_group_slot: 3,
            ..instance
        };
        assert!(same_geometry(&instance, &same));
        let mut moved = instance;
        moved.world_from_local[1].w = 1.0e-6;
        assert!(!same_geometry(&instance, &moved));
        assert!(only_moved(&instance, &moved).is_some());
        moved.index_count = 3;
        assert!(only_moved(&instance, &moved).is_none());
        assert!(!same_geometry(
            &instance,
            &MeshInputUniform {
                first_vertex_index: 12,
                ..instance
            }
        ));
    }

    #[test]
    fn a_tile_that_was_drawn_over_is_drawn_again() {
        let maps = RetainedShadowMaps::default();
        let texture = TextureId::new();
        let tile =
            |x, y, size| ShadowMapLayer::test(texture, 4, Some(UVec4::new(x, y, size, size)));
        assert!(maps.record(tile(0, 0, 1024), drawn(1, 1.0)));
        assert!(maps.record(tile(1024, 0, 1024), drawn(2, 1.0)));
        assert!(maps.record(tile(512, 512, 512), drawn(3, 1.0)));
        assert!(
            !maps.record(tile(1024, 0, 1024), drawn(2, 1.0)),
            "beside it"
        );
        assert!(maps.record(tile(0, 0, 1024), drawn(1, 1.0)), "under it");
        assert!(maps.record(ShadowMapLayer::test(texture, 4, None), drawn(4, 1.0)));
        assert!(maps.record(tile(1024, 0, 1024), drawn(2, 1.0)));
    }

    #[test]
    fn a_caster_moves_until_it_has_stood_still_for_a_while() {
        let entity = MainEntity::from(Entity::from_raw_u32(7).unwrap());
        let moved = MainEntityHashSet::from_iter([entity]);
        let mut maps = RetainedShadowMaps::default();
        maps.note_moving(&moved);
        assert!(maps.is_moving(entity) && maps.reclassified().contains(&entity));
        maps.note_moving(&moved);
        assert!(maps.is_moving(entity) && maps.reclassified().is_empty());
        for _ in 1..FRAMES_TO_REST {
            maps.note_moving(&MainEntityHashSet::default());
            assert!(maps.is_moving(entity) && maps.reclassified().is_empty());
        }
        maps.note_moving(&MainEntityHashSet::default());
        assert!(!maps.is_moving(entity) && maps.reclassified().contains(&entity));
    }

    #[test]
    fn a_copy_is_wanted_once_the_casters_at_rest_and_the_light_stay() {
        let mut maps = RetainedShadowMaps::default();
        let mut frame = |maps: &mut RetainedShadowMaps, members, x: f32, changed| {
            let place = place(Affine3A::from_translation(Vec3::X * x));
            let rest = maps.note_casters_at_rest(view(), members, 0, place, changed);
            let wanted = rest.want_copy;
            maps.note_casters(view(), 1, 0, true, true, Some(rest));
            core::mem::swap(&mut maps.casters, &mut maps.previous_casters);
            maps.casters.clear();
            wanted
        };
        assert!(!frame(&mut maps, 5, 0.0, false), "new");
        assert!(frame(&mut maps, 5, 0.0, false));
        assert!(!frame(&mut maps, 6, 0.0, false), "another caster");
        assert!(frame(&mut maps, 6, 0.0, false));
        assert!(!frame(&mut maps, 6, 0.0, true), "one began to move");
        assert!(!frame(&mut maps, 6, 1.0, false), "the light moves");
        assert!(frame(&mut maps, 6, 1.0, false));
    }
}
