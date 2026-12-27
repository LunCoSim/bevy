mod air;
mod allocator;
mod assets;
mod bind_group;
mod instances;
mod lights;
mod media;
mod tlas;
mod tlas_build;

use self::air::GpuAir;
use self::assets::{AssetState, MAX_TEXTURE_COUNT};
pub use self::bind_group::prepare_raytracing_scene_bind_group;
use self::bind_group::{BindGroupCacheState, GpuEnvironmentMapLight};
use self::instances::{
    ChangedInstanceFilter, InstanceInputs, InstanceQueryData, InstanceState, MAX_MESH_SLAB_COUNT,
};
pub use self::lights::GpuLocalLight;
use self::lights::LightState;
use self::media::{medium_parameters, GpuMedia, GpuMediumParameters};
pub use self::media::GpuMedium;
use self::tlas::TlasState;
pub use self::tlas::{build_raytracing_tlas, TlasInstanceSetupPipeline};
use super::{
    blas::BlasManager,
    extract::{ExtractedLocalLights, ExtractedMedia, StandardMaterialAssets},
    types::{RaytracingAir, RaytracingAirTables},
    RaytracingMesh3d, RaytracingOrder, UnresolvedInstance,
};
use bevy_ecs::{
    entity::Entity,
    lifecycle::RemovedComponents,
    resource::Resource,
    system::{Query, Res, ResMut},
    world::{FromWorld, World},
};
use bevy_math::Vec4;
use bevy_pbr::ExtractedDirectionalLight;
use bevy_render::{
    mesh::allocator::MeshAllocator,
    render_asset::{ExtractedAssets, RenderAssets},
    render_resource::{binding_types::*, *},
    renderer::{RenderDevice, RenderQueue},
    texture::GpuImage,
};
use bevy_utils::once;
use std::sync::Arc;
use tracing::{info_span, warn};

/// Insert this resource into the render world to make the raytracing scene retain the previous
/// frame's TLAS and the light id translation table that maps into it.
///
/// This is useful for temporal techniques that need last frame's data. Retaining it costs a second
/// TLAS allocation and rebuild, so the scene only does so while something asks for it.
#[derive(Resource, Default)]
pub struct RaytracingSceneNeedsPreviousFrameData;

#[derive(Resource)]
pub struct RaytracingSceneBindings {
    pub bind_group: Option<BindGroup>,
    pub bind_group_layout: BindGroupLayoutDescriptor,
    assets: AssetState,
    instances: InstanceState,
    lights: LightState,
    tlas: TlasState,
    bind_groups: BindGroupCacheState,
    environment_map_light_sampler: Sampler,
    environment_map_light_buffer: StorageBuffer<GpuEnvironmentMapLight>,
    media_buffer: StorageBuffer<GpuMedia>,
    medium_parameters_buffer: StorageBuffer<GpuMediumParameters>,
    air_buffer: StorageBuffer<GpuAir>,
    /// One vector until a scene has air.
    air_tables_buffer: StorageBuffer<Vec<Vec4>>,
    /// The tables in `air_tables_buffer`.
    air_tables: Option<Arc<RaytracingAirTables>>,
}

impl RaytracingSceneBindings {
    /// The render world entities of the instances that this frame's scene lacks, and why.
    ///
    /// Each is tried again in every frame. A picture traced while there are any lacks surfaces.
    pub fn unresolved_instances(&self) -> impl Iterator<Item = (Entity, UnresolvedInstance)> + '_ {
        self.instances.unresolved()
    }

    /// The render world entity of the surface that
    /// [`PathtracerOverruns::wrong_surface`](crate::pathtracer::PathtracerOverruns::wrong_surface)
    /// names.
    pub fn surface_entity(&self, slot: u32) -> Option<Entity> {
        self.instances.surface_entity(slot)
    }

    /// Records that a lighting pass read `previous_frame_light_id_translations`, so the next
    /// frame's table translates from this frame's light ids rather than older ones.
    pub fn note_light_translations_consumed(&self) {
        self.lights.note_translations_consumed();
    }
}

impl FromWorld for RaytracingSceneBindings {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();

        let bind_group_layout = BindGroupLayoutDescriptor::new(
            "raytracing_scene_bind_group_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    storage_buffer_read_only_sized(false, None).count(MAX_MESH_SLAB_COUNT),
                    storage_buffer_read_only_sized(false, None).count(MAX_MESH_SLAB_COUNT),
                    texture_2d(TextureSampleType::Float { filterable: true })
                        .count(MAX_TEXTURE_COUNT),
                    sampler(SamplerBindingType::Filtering).count(MAX_TEXTURE_COUNT),
                    storage_buffer_read_only_sized(false, None),
                    acceleration_structure(),
                    acceleration_structure(),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    texture_cube(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only::<GpuMedia>(false),
                    storage_buffer_read_only::<GpuMediumParameters>(false),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only::<GpuAir>(false),
                    storage_buffer_read_only_sized(false, None),
                ),
            ),
        );

        let environment_map_light_sampler = render_device.create_sampler(&SamplerDescriptor {
            label: Some("solari_environment_map_light_sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });

        let mut environment_map_light_buffer = StorageBuffer::<GpuEnvironmentMapLight>::default();
        environment_map_light_buffer.set_label(Some("solari_environment_map_light"));

        let mut media_buffer = StorageBuffer::<GpuMedia>::default();
        media_buffer.set_label(Some("solari_media"));

        let mut medium_parameters_buffer = StorageBuffer::<GpuMediumParameters>::default();
        medium_parameters_buffer.set_label(Some("solari_medium_parameters"));

        let mut air_buffer = StorageBuffer::<GpuAir>::default();
        air_buffer.set_label(Some("solari_air"));

        let mut air_tables_buffer = StorageBuffer::from(vec![Vec4::ZERO]);
        air_tables_buffer.set_label(Some("solari_air_tables"));

        Self {
            bind_group: None,
            bind_group_layout,
            assets: AssetState::new(),
            instances: InstanceState::new(),
            lights: LightState::new(),
            tlas: TlasState::new(render_device),
            bind_groups: BindGroupCacheState::new(render_device),
            environment_map_light_sampler,
            environment_map_light_buffer,
            media_buffer,
            medium_parameters_buffer,
            air_buffer,
            air_tables_buffer,
            air_tables: None,
        }
    }
}

/// Applies this frame's scene changes to the retained buffers, binding arrays and TLAS.
pub fn prepare_raytracing_scene_resources(
    instances: Query<InstanceQueryData>,
    changed_instances: Query<Entity, ChangedInstanceFilter>,
    mut removed_instances: RemovedComponents<RaytracingMesh3d>,
    directional_lights: Query<(Entity, &ExtractedDirectionalLight)>,
    (local_lights, light_order, media, air): (
        Res<ExtractedLocalLights>,
        Query<&RaytracingOrder>,
        Res<ExtractedMedia>,
        Option<Res<RaytracingAir>>,
    ),
    needs_previous_frame_data: Option<Res<RaytracingSceneNeedsPreviousFrameData>>,
    mesh_allocator: Res<MeshAllocator>,
    blas_manager: Res<BlasManager>,
    material_assets: Res<StandardMaterialAssets>,
    texture_assets: Res<RenderAssets<GpuImage>>,
    extracted_images: Res<ExtractedAssets<GpuImage>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    instance_setup_pipeline: Res<TlasInstanceSetupPipeline>,
    mut bindings: ResMut<RaytracingSceneBindings>,
) {
    let bindings = &mut *bindings;
    let needs_previous_frame_data = needs_previous_frame_data.is_some();

    // Roll light ids over before any removal or compaction writes this frame's translations
    bindings.lights.begin_frame(needs_previous_frame_data);

    // Update material and texture assets
    bindings
        .assets
        .update_materials(&mut bindings.instances, &material_assets, &texture_assets);
    bindings.assets.update_textures(
        &mut bindings.instances,
        &extracted_images,
        &texture_assets,
        &material_assets,
    );

    // Apply structural instance changes, now that asset slots are current
    bindings
        .instances
        .remove_instances(&mut bindings.lights, removed_instances.read());
    let inputs = InstanceInputs {
        assets: &bindings.assets,
        blas_manager: &blas_manager,
        mesh_allocator: &mesh_allocator,
    };
    bindings.instances.refresh_instances(
        &inputs,
        &mut bindings.lights,
        &instances,
        &changed_instances,
    );

    if needs_previous_frame_data && bindings.instances.has_surfaces() {
        once!(warn!(
            "Solari's realtime lighting does not support surfaces that are shader functions. They \
             are black in the raytraced scene."
        ));
    }

    // Update the light set, now that emissive instances are resolved
    let mut local_lights = local_lights.0.as_slice();
    let mut gpu_media = media.media.clone();
    if needs_previous_frame_data {
        // The realtime passes cannot pack a medium. Scattered rays still find its light
        for medium in &mut gpu_media {
            *medium = medium.without_light();
        }
    }
    if needs_previous_frame_data && !local_lights.is_empty() {
        // The realtime passes share the light array and cannot pack these kinds
        once!(warn!(
            "Solari's realtime lighting does not support point, spot or rectangle lights. They \
             are left out of the raytraced scene while a view uses it."
        ));
        local_lights = &[];
    }
    bindings
        .lights
        .update(&directional_lights, local_lights, &gpu_media, &light_order);

    bindings.media_buffer.set(GpuMedia::new(&gpu_media));
    bindings
        .media_buffer
        .write_buffer(&render_device, &render_queue);
    bindings
        .medium_parameters_buffer
        .set(medium_parameters(&media.parameters));
    bindings
        .medium_parameters_buffer
        .write_buffer(&render_device, &render_queue);

    let air = air.as_deref();
    bindings
        .air_buffer
        .set(air.map(GpuAir::new).unwrap_or_default());
    bindings
        .air_buffer
        .write_buffer(&render_device, &render_queue);
    // The tables are large and seldom change. They stay on the GPU for the next scene with air
    let new_tables = air.map(|air| &air.tables).filter(|tables| {
        !bindings
            .air_tables
            .as_ref()
            .is_some_and(|written| Arc::ptr_eq(written, tables))
    });
    if let Some(tables) = new_tables {
        bindings.air_tables_buffer.set(tables.rows.clone());
        bindings.air_tables = Some(tables.clone());
    }
    if new_tables.is_some() || bindings.air_tables_buffer.buffer().is_none() {
        bindings
            .air_tables_buffer
            .write_buffer(&render_device, &render_queue);
    }

    // Upload the above writes
    write_sparse_buffers(bindings, &render_device, &render_queue);

    // Prepare the next TLAS
    let build_ready = !bindings.tlas.uses_raw_build()
        || instance_setup_pipeline
            .id
            .and_then(|id| pipeline_cache.get_compute_pipeline(id))
            .is_some();
    bindings.tlas.advance(
        &bindings.instances,
        &mut bindings.bind_groups,
        &render_device,
        build_ready,
        needs_previous_frame_data,
    );
}

/// Grows every sparse buffer to hold at least one element, then snapshots its dirty set into
/// either a staged sparse update or a full reupload.
fn write_sparse_buffers(
    bindings: &mut RaytracingSceneBindings,
    device: &RenderDevice,
    queue: &RenderQueue,
) {
    let _span = info_span!("write_buffers").entered();

    let assets = &mut bindings.assets;
    assets.materials.grow(1);
    assets.materials.write_buffers(device, queue);

    let instances = &mut bindings.instances;
    instances.transforms.grow(1);
    instances.transforms.write_buffers(device, queue);
    instances.previous_frame_transforms.grow(1);
    instances
        .previous_frame_transforms
        .write_buffers(device, queue);
    instances.geometry_ids.grow(1);
    instances.geometry_ids.write_buffers(device, queue);
    instances.material_ids.grow(1);
    instances.material_ids.write_buffers(device, queue);
    instances.surfaces.grow(1);
    instances.surfaces.write_buffers(device, queue);
    if bindings.tlas.uses_raw_build() {
        instances.blas_refs.grow(1);
        instances.blas_refs.write_buffers(device, queue);
    }

    let lights = &mut bindings.lights;
    lights.sources.grow(1);
    lights.sources.write_buffers(device, queue);
    lights.directional_lights.grow(1);
    lights.directional_lights.write_buffers(device, queue);
    lights.local_lights.grow(1);
    lights.local_lights.write_buffers(device, queue);
    lights.previous_frame_id_translations.grow(1);
    lights
        .previous_frame_id_translations
        .write_buffers(device, queue);
}
