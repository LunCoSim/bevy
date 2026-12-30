use crate::{
    blit::{BlitPipeline, BlitPipelineKey},
    FullscreenShader,
};
use bevy_app::prelude::*;
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle};
use bevy_camera::{CameraOutputMode, ClearColorConfig};
use bevy_ecs::prelude::*;
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        binding_types::{sampler, texture_2d},
        *,
    },
    renderer::RenderDevice,
    view::{ResolvedCompositingSpace, ViewTarget},
    GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::Shader;
use bevy_utils::default;

mod node;

pub use node::{enlarge_picture, upscaling};

pub struct UpscalingPlugin;

impl Plugin for UpscalingPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "enlarge.wesl");

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.init_gpu_resource::<SpecializedRenderPipelines<EnlargePipeline>>();
            render_app.add_systems(
                Render,
                // This system should probably technically be run *after* all of the other systems
                // that might modify `PipelineCache` via interior mutability, but for now,
                // we've chosen to simply ignore the ambiguities out of a desire for a better refactor
                // and aversion to extensive and intrusive system ordering.
                // See https://github.com/bevyengine/bevy/issues/14770 for more context.
                (
                    prepare_view_upscaling_pipelines,
                    prepare_view_enlarge_pipelines,
                )
                    .in_set(RenderSystems::Prepare)
                    .ambiguous_with_all(),
            );
            render_app.add_systems(
                RenderStartup,
                (clear_view_upscaling_pipelines, init_enlarge_pipeline),
            );
        }
    }
}

/// Enlarges a picture with a filter that keeps edges sharp.
#[derive(Resource)]
pub struct EnlargePipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    fullscreen_shader: FullscreenShader,
    fragment_shader: Handle<Shader>,
}

fn init_enlarge_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    commands.insert_resource(EnlargePipeline {
        layout: BindGroupLayoutDescriptor::new(
            "enlarge_bind_group_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                ),
            ),
        ),
        sampler: render_device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..default()
        }),
        fullscreen_shader: fullscreen_shader.clone(),
        fragment_shader: load_embedded_asset!(asset_server.as_ref(), "enlarge.wesl"),
    });
}

impl SpecializedRenderPipeline for EnlargePipeline {
    type Key = TextureFormat;

    fn specialize(&self, format: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some("enlarge pipeline".into()),
            layout: vec![self.layout.clone()],
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.fragment_shader.clone(),
                targets: vec![Some(format.into())],
                ..default()
            }),
            ..default()
        }
    }
}

/// The pipeline of a view whose picture has to be enlarged.
#[derive(Component)]
pub struct ViewEnlargePipeline(CachedRenderPipelineId);

fn prepare_view_enlarge_pipelines(
    mut commands: Commands,
    mut pipeline_cache: ResMut<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<EnlargePipeline>>,
    enlarge_pipeline: Res<EnlargePipeline>,
    view_targets: Query<(Entity, &ViewTarget, Has<ViewEnlargePipeline>)>,
) {
    for (entity, view_target, prepared) in &view_targets {
        if view_target.enlarged_texture_view().is_none() {
            if prepared {
                commands.entity(entity).remove::<ViewEnlargePipeline>();
            }
            continue;
        }
        let pipeline = pipelines.specialize(
            &pipeline_cache,
            &enlarge_pipeline,
            view_target.main_texture_format(),
        );
        // Without it the frame would show no picture at all.
        pipeline_cache.block_on_render_pipeline(pipeline);
        commands
            .entity(entity)
            .insert(ViewEnlargePipeline(pipeline));
    }
}

/// Whether a later camera draws over the finished picture of `view` and writes
/// both to the output.
fn is_written_by_later_camera<'a>(
    view: (&ViewTarget, &ExtractedCamera),
    mut others: impl Iterator<Item = (&'a ViewTarget, &'a ExtractedCamera)>,
) -> bool {
    others.any(|(target, camera)| {
        camera.target == view.1.target
            && camera.sorted_camera_index_for_target > view.1.sorted_camera_index_for_target
            && camera.enlarged.is_none()
            && camera.viewport.is_none()
            && matches!(camera.clear_color, ClearColorConfig::None)
            && matches!(
                camera.output_mode,
                CameraOutputMode::Write {
                    blend_state: None,
                    ..
                }
            )
            && target.shares_finished_texture(view.0)
    })
}

#[derive(Component)]
pub struct ViewUpscalingPipeline(CachedRenderPipelineId, BlitPipelineKey);

/// This is not required on first startup but is required during render recovery
fn clear_view_upscaling_pipelines(
    mut commands: Commands,
    views: Query<Entity, With<ViewUpscalingPipeline>>,
) {
    for entity in &views {
        commands.entity(entity).remove::<ViewUpscalingPipeline>();
    }
}

fn prepare_view_upscaling_pipelines(
    mut commands: Commands,
    mut pipeline_cache: ResMut<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<BlitPipeline>>,
    blit_pipeline: Res<BlitPipeline>,
    view_targets: Query<(
        Entity,
        &ViewTarget,
        Option<&ExtractedCamera>,
        Option<&ViewUpscalingPipeline>,
        Option<&ResolvedCompositingSpace>,
    )>,
) {
    let cameras = || {
        view_targets
            .iter()
            .filter_map(|(_, target, camera, ..)| Some((target, camera?)))
    };
    let is_covered = |target, camera| is_written_by_later_camera((target, camera), cameras());
    for (entity, view_target, camera, maybe_pipeline, resolved_space) in view_targets.iter() {
        if camera.is_some_and(|camera| is_covered(view_target, camera)) {
            if maybe_pipeline.is_some() {
                commands.entity(entity).remove::<ViewUpscalingPipeline>();
            }
            continue;
        }
        let blend_state = if let Some(extracted_camera) = camera {
            match extracted_camera.output_mode {
                CameraOutputMode::Skip => None,
                CameraOutputMode::Write { blend_state, .. } => {
                    match blend_state {
                        None => {
                            // Auto-detect: the first camera to write to this output
                            // uses replace mode; subsequent cameras default to alpha
                            // blending so they don't accidentally overwrite earlier
                            // cameras' output.
                            let writes_first = !cameras().any(|(target, camera)| {
                                camera.target == extracted_camera.target
                                    && camera.sorted_camera_index_for_target
                                        < extracted_camera.sorted_camera_index_for_target
                                    && !is_covered(target, camera)
                            });
                            if !writes_first {
                                Some(BlendState::ALPHA_BLENDING)
                            } else {
                                None
                            }
                        }
                        _ => blend_state,
                    }
                }
            }
        } else {
            None
        };

        let Some(target_format) = view_target.out_texture_view_format() else {
            continue;
        };

        let key = BlitPipelineKey {
            target_format,
            blend_state,
            samples: 1,
            source_space: ResolvedCompositingSpace::space(resolved_space),
        };

        if maybe_pipeline.is_none_or(|ViewUpscalingPipeline(_, cached_key)| *cached_key != key) {
            let pipeline = pipelines.specialize(&pipeline_cache, &blit_pipeline, key);

            // Ensure the pipeline is loaded before continuing the frame to prevent frames without
            // any GPU work submitted
            pipeline_cache.block_on_render_pipeline(pipeline);

            commands
                .entity(entity)
                .insert(ViewUpscalingPipeline(pipeline, key));
        }
    }
}
