mod binder;
mod blas;
mod extract;
mod types;

use bevy_asset::embedded_asset;
use bevy_shader::load_shader_library;
pub use binder::prepare_raytracing_scene_resources;
pub use binder::{RaytracingSceneBindings, RaytracingSceneNeedsPreviousFrameData};
pub use extract::ExtractedMedia;
pub use types::{
    RaytracingAir, RaytracingAirTables, RaytracingLight, RaytracingMedium, RaytracingMediumContent, RaytracingMediumShape,
    RaytracingMesh3d, RaytracingOrder, RaytracingSurface, UnresolvedInstance, MAX_MEDIUM_ASYMMETRY,
    MAX_RAYTRACING_MEDIA, MEDIUM_PARAMETER_VECTORS, SURFACE_PARAMETER_VECTORS,
};

use crate::SolariPlugins;
use bevy_app::{App, Plugin};
use bevy_ecs::schedule::IntoScheduleConfigs;
use bevy_render::{
    mesh::{
        allocator::{allocate_and_free_meshes, MeshAllocatorSettings},
        RenderMesh,
    },
    render_asset::prepare_assets,
    render_resource::{update_sparse_buffers, BufferUsages},
    renderer::{RenderDevice, RenderGraph, RenderGraphSystems},
    ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};
use binder::{
    build_raytracing_tlas, prepare_raytracing_scene_bind_group, TlasInstanceSetupPipeline,
};
use blas::{compact_raytracing_blas, delete_raytracing_blas, prepare_raytracing_blas, BlasManager};
use extract::{
    extract_raytracing_environment_map_light, extract_raytracing_local_lights,
    extract_raytracing_material_assets, extract_raytracing_media, extract_raytracing_order,
    extract_raytracing_scene_meshes_and_materials, extract_raytracing_scene_structural,
    extract_raytracing_scene_transforms, ExtractedEnvironmentMapLight, ExtractedLocalLights,
    StandardMaterialAssets,
};
use tracing::warn;

/// The asset path of the shader with the functions of the media whose content is
/// [`RaytracingMediumContent::Field`].
///
/// As loaded it has no such functions. An application with some replaces the asset, once it is
/// loaded, with a [`Shader`](bevy_shader::Shader) made for this path. It declares the same two
/// functions, selects by `kind`, and reads the block of the medium in `medium_parameters`.
pub const MEDIUM_FIELDS_SHADER_PATH: &str = "embedded://bevy_solari/scene/media_fields.wesl";

/// The asset path of the shader with the functions of the [`RaytracingSurface`]s.
///
/// It is replaced as [`MEDIUM_FIELDS_SHADER_PATH`] is. Its one function selects by `kind`, and reads
/// the block of the surface in `surfaces`.
pub const SURFACE_FUNCTIONS_SHADER_PATH: &str =
    "embedded://bevy_solari/scene/surface_functions.wesl";

/// Creates acceleration structures and binding arrays of resources for raytracing.
pub struct RaytracingScenePlugin;

impl Plugin for RaytracingScenePlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "brdf.wesl");
        load_shader_library!(app, "bindings.wesl");
        load_shader_library!(app, "air.wesl");
        load_shader_library!(app, "media_fields.wesl");
        load_shader_library!(app, "media.wesl");
        load_shader_library!(app, "surface_functions.wesl");
        load_shader_library!(app, "surfaces.wesl");
        load_shader_library!(app, "sampling.wesl");
        embedded_asset!(app, "binder/setup_tlas_instances.wesl");
    }

    fn finish(&self, app: &mut App) {
        let render_app = app.sub_app_mut(RenderApp);

        let render_device = render_app.world().resource::<RenderDevice>();
        let features = render_device.features();
        if !features.contains(SolariPlugins::required_wgpu_features()) {
            warn!(
                "RaytracingScenePlugin not loaded. GPU lacks support for required features: {:?}.",
                SolariPlugins::required_wgpu_features().difference(features)
            );
            return;
        }

        render_app
            .world_mut()
            .resource_mut::<MeshAllocatorSettings>()
            .extra_buffer_usages |= BufferUsages::BLAS_INPUT | BufferUsages::STORAGE;

        render_app
            .init_resource::<ExtractedEnvironmentMapLight>()
            .init_resource::<ExtractedLocalLights>()
            .init_resource::<ExtractedMedia>()
            .init_gpu_resource::<BlasManager>()
            .init_gpu_resource::<StandardMaterialAssets>()
            .init_gpu_resource::<RaytracingSceneBindings>()
            .init_gpu_resource::<TlasInstanceSetupPipeline>()
            .add_systems(
                ExtractSchedule,
                (
                    extract_raytracing_scene_structural,
                    extract_raytracing_scene_transforms,
                    extract_raytracing_scene_meshes_and_materials,
                    extract_raytracing_material_assets,
                    extract_raytracing_environment_map_light,
                    extract_raytracing_local_lights,
                    extract_raytracing_order,
                    extract_raytracing_media,
                ),
            )
            .add_systems(
                Render,
                (
                    prepare_raytracing_blas
                        .in_set(RenderSystems::PrepareAssets)
                        .before(prepare_assets::<RenderMesh>)
                        .after(allocate_and_free_meshes),
                    compact_raytracing_blas
                        .in_set(RenderSystems::PrepareAssets)
                        .after(prepare_raytracing_blas),
                    prepare_raytracing_scene_resources.in_set(RenderSystems::PrepareResources),
                    prepare_raytracing_scene_bind_group.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                RenderGraph,
                (
                    build_raytracing_tlas
                        .after(update_sparse_buffers)
                        .in_set(RenderGraphSystems::Begin),
                    delete_raytracing_blas.in_set(RenderGraphSystems::Finish),
                ),
            );
    }
}
