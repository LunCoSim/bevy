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
//! mesh data. All of these are compared by value. A map with a caster that can
//! change without one of them changing is always drawn. These are casters whose
//! depth pass reads their material, casters with a skin or morph targets, casters
//! with a visibility range, and items that aren't meshes.

use core::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use bevy_asset::AssetId;
use bevy_ecs::{
    entity::EntityHashMap,
    query::{Has, With},
    resource::Resource,
    system::{Query, Res, ResMut},
};
use bevy_math::{Affine3A, Mat4, UVec4};
use bevy_mesh::Mesh;
use bevy_platform::collections::HashMap;
use bevy_render::{
    mesh::RenderMesh,
    occlusion_culling::OcclusionCulling,
    render_asset::ExtractedAssets,
    render_phase::{BinnedRenderPhase, ViewBinnedRenderPhases},
    render_resource::{PipelineCache, RenderPipelineId},
    sync_world::MainEntityHashSet,
    view::{ExtractedView, RenderVisibilityRanges, RetainedViewEntity},
};

use super::{
    light::{Shadow, ShadowBinKey, ShadowMapLayer, ShadowView},
    MeshInputUniform, MorphIndices, RenderMeshInstances, SkinUniforms,
};

/// The mesh instances whose place or mesh data differ from the previous frame,
/// when the GPU builds the instances.
///
/// [`RenderMeshInstancesCpu`](super::RenderMeshInstancesCpu) keeps its own list.
/// Extraction also visits instances that were only marked as changed. Those that
/// were written with the same values aren't listed here.
#[derive(Resource, Default)]
pub struct MovedMeshInstances(pub(crate) MainEntityHashSet);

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

/// The part of each shadow map that is drawn, by shadow view, in texels: the
/// offset and then the size.
///
/// A view that isn't listed is drawn whole. The renderer never changes this; an
/// application that can prove that nothing samples the rest of a map writes it
/// between [`prepare_lights`](super::prepare_lights) and the shadow passes.
#[derive(Resource, Default)]
pub struct ShadowMapScissors(pub EntityHashMap<UVec4>);

/// The state of the casters of one shadow view.
struct ShadowCasters {
    /// The revision of the render phase, which covers the set of casters.
    phase_revision: u64,
    /// Changes whenever the set of casters, or the geometry of one, changes.
    revision: u64,
    /// Whether the map can only change along with `revision` and the view.
    steady: bool,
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
        world_from_view: Affine3A,
        clip_from_view: Mat4,
        clip_from_world: Option<Mat4>,
        scissor: Option<UVec4>,
    },
}

/// What each layer of the shadow map textures holds, and the state of the
/// casters that decides whether it is still current.
#[derive(Resource, Default)]
pub struct RetainedShadowMaps {
    casters: HashMap<RetainedViewEntity, ShadowCasters>,
    previous_casters: HashMap<RetainedViewEntity, ShadowCasters>,
    next_revision: u64,
    /// The passes read the world, so what they record needs a lock.
    layers: Mutex<HashMap<ShadowMapLayer, ShadowMapContents>>,
    drawn: AtomicU32,
    kept: AtomicU32,
}

impl RetainedShadowMaps {
    /// The number of shadow maps that were drawn and that were kept in the most
    /// recent frame.
    pub fn counts(&self) -> (u32, u32) {
        (
            self.drawn.load(Ordering::Relaxed),
            self.kept.load(Ordering::Relaxed),
        )
    }

    fn note_casters(
        &mut self,
        view: RetainedViewEntity,
        phase_revision: u64,
        changed: bool,
        steady: bool,
    ) {
        let revision = match self.previous_casters.get(&view) {
            // A view that wasn't there in the previous frame has missed changes.
            Some(previous) if !changed && previous.phase_revision == phase_revision => {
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
                revision,
                steady,
            },
        );
    }

    /// Records that a pass is about to draw a map into its layer, and returns
    /// true if the pass must do so. Returns false if the layer already holds it.
    pub(crate) fn admit(
        &self,
        layer: ShadowMapLayer,
        view: &ExtractedView,
        phase: &BinnedRenderPhase<Shadow>,
        scissor: Option<UVec4>,
        pipeline_cache: &PipelineCache,
    ) -> bool {
        let contents = self.contents(view, phase, scissor, pipeline_cache);
        let must_draw = self.record(layer, contents);
        let count = if must_draw { &self.drawn } else { &self.kept };
        count.fetch_add(1, Ordering::Relaxed);
        must_draw
    }

    /// Forgets what a layer holds.
    pub(crate) fn forget(&self, layer: ShadowMapLayer) {
        self.layers.lock().unwrap().remove(&layer);
    }

    fn record(&self, layer: ShadowMapLayer, contents: Option<ShadowMapContents>) -> bool {
        let mut layers = self.layers.lock().unwrap();
        match contents {
            Some(contents) => {
                if layers.get(&layer) == Some(&contents) {
                    return false;
                }
                layers.insert(layer, contents);
            }
            None => {
                layers.remove(&layer);
            }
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
        // A caster whose pipeline is still being compiled is missing from the map.
        // A shader that is loaded again gives the pipeline another ID.
        let pipelines = phase
            .batch_set_keys()
            .map(|key| Some(pipeline_cache.get_render_pipeline(key.pipeline)?.id()))
            .collect::<Option<Vec<_>>>()?;
        Some(ShadowMapContents::Drawn {
            view: view.retained_view_entity,
            casters: casters.revision,
            pipelines,
            world_from_view: view.world_from_view.affine(),
            clip_from_view: view.clip_from_view,
            clip_from_world: view.clip_from_world,
            scissor,
        })
    }
}

/// Finds out which shadow views have casters that changed since the last frame.
pub fn note_shadow_casters(
    mut retained: ResMut<RetainedShadowMaps>,
    allocations: Res<super::ShadowTextureAllocations>,
    phases: Res<ViewBinnedRenderPhases<Shadow>>,
    views: Query<(&ExtractedView, Has<OcclusionCulling>), With<ShadowView>>,
    mesh_instances: Res<RenderMeshInstances>,
    moved: Res<MovedMeshInstances>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    skins: Res<SkinUniforms>,
    morphs: Res<MorphIndices>,
    ranges: Res<RenderVisibilityRanges>,
) {
    let retained = &mut *retained;
    core::mem::swap(&mut retained.casters, &mut retained.previous_casters);
    retained.casters.clear();
    *retained.drawn.get_mut() = 0;
    *retained.kept.get_mut() = 0;
    retained
        .layers
        .get_mut()
        .unwrap()
        .retain(|layer, _| allocations.contains(layer));

    for (view, occlusion_culling) in &views {
        let Some(phase) = phases.get(&view.retained_view_entity) else {
            continue;
        };
        let steady = !occlusion_culling
            && phase.non_mesh_items.is_empty()
            && phase
                .batch_set_keys()
                .all(|key| key.material_bind_group_index.is_none())
            && !skins.entities().any(|entity| phase.contains(entity))
            && !morphs.entities().any(|entity| phase.contains(entity))
            && !ranges.entities().any(|entity| phase.contains(entity));
        let changed = !steady
            || match *mesh_instances {
                RenderMeshInstances::CpuBuilding(ref instances) => instances
                    .moved_entities()
                    .iter()
                    .any(|entity| phase.contains(*entity)),
                RenderMeshInstances::GpuBuilding(_) => {
                    moved.0.iter().any(|entity| phase.contains(*entity))
                }
            }
            // `added` holds every mesh whose data is uploaded in this frame.
            || extracted_meshes
                .added
                .iter()
                .any(|mesh| phase.contains_bin(&bin_key(*mesh)));
        retained.note_casters(
            view.retained_view_entity,
            phase.contents_revision(),
            changed,
            steady,
        );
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

    fn drawn(casters: u64, x: f32) -> Option<ShadowMapContents> {
        Some(ShadowMapContents::Drawn {
            view: view(),
            casters,
            pipelines: Vec::new(),
            world_from_view: Affine3A::from_translation(bevy_math::Vec3::X * x),
            clip_from_view: Mat4::IDENTITY,
            clip_from_world: None,
            scissor: None,
        })
    }

    #[test]
    fn a_layer_is_drawn_again_only_when_it_would_hold_something_else() {
        let maps = RetainedShadowMaps::default();
        let texture = TextureId::new();
        let layer = ShadowMapLayer::spot(texture, 0, 0);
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
        assert!(maps.record(ShadowMapLayer::spot(TextureId::new(), 0, 0), drawn(2, 1.0)));
    }

    #[test]
    fn a_view_that_was_absent_gets_a_new_revision() {
        let mut maps = RetainedShadowMaps::default();
        let mut frame = |present: bool, phase: u64, changed: bool| {
            let maps = &mut maps;
            core::mem::swap(&mut maps.casters, &mut maps.previous_casters);
            maps.casters.clear();
            if present {
                maps.note_casters(view(), phase, changed, true);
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
        assert!(!same_geometry(
            &instance,
            &MeshInputUniform {
                first_vertex_index: 12,
                ..instance
            }
        ));
    }
}
