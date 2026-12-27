use super::Pathtracer;
use crate::scene::MAX_RAYTRACING_MEDIA;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::{With, Without},
    system::{Commands, Query, Res, ResMut},
};
use bevy_image::ToExtents;
use bevy_render::{
    camera::ExtractedCamera,
    render_resource::{
        encase::StorageBuffer, Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor,
        MapMode, PollType, ShaderSize, ShaderType, TextureDescriptor, TextureDimension,
        TextureFormat, TextureUsages,
    },
    renderer::{RenderDevice, RenderQueue},
    texture::{CachedTexture, TextureCache},
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Component)]
pub struct PathtracerAccumulationTexture(pub CachedTexture);

pub fn prepare_pathtracer_accumulation_texture(
    query: Query<(Entity, &ExtractedCamera), With<Pathtracer>>,
    mut texture_cache: ResMut<TextureCache>,
    render_device: Res<RenderDevice>,
    mut commands: Commands,
) {
    for (entity, camera) in &query {
        let Some(viewport) = camera.physical_viewport_size else {
            continue;
        };

        let descriptor = TextureDescriptor {
            label: Some("pathtracer_accumulation_texture"),
            size: viewport.to_extents(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Float,
            usage: TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        };

        commands
            .entity(entity)
            .insert(PathtracerAccumulationTexture(
                texture_cache.get(&render_device, descriptor),
            ));
    }
}

/// Counts of the paths since the last reset that met a problem in one medium whose content is a
/// function. A path counts once for each problem, however often it met it.
///
/// `MediumStatus` in `pathtracer.wesl` has the same layout.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediumOverruns {
    /// Followed the medium for too many steps.
    pub tracking_steps: u32,
    /// Found an extinction above the majorant, so the medium is drawn too thin.
    pub above_majorant: u32,
    /// Got a majorant or a sample that is not a number or outside its range.
    pub invalid_samples: u32,
    /// Crossed a majorant times a length above 256, which is not traced.
    pub too_thick: u32,
}

/// Counts of the paths since the last reset that met a limit of the path tracer, and so lack light.
///
/// `Status` in `pathtracer.wesl` has the same layout.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathtracerOverruns {
    /// Camera rays that ended black behind too many backs of one-sided surfaces.
    pub passed_backs: u32,
    /// Paths that ended because they asked the functions of the media for too many samples.
    pub field_evaluations: u32,
    /// Paths with a ray that met more than 64 holes in surfaces that are functions.
    pub cut_outs: u32,
    /// Paths that got a value from the function of a surface that is not a number or is negative.
    pub wrong_surfaces: u32,
    /// One such surface, if there are any:
    /// [`surface_entity`](crate::scene::RaytracingSceneBindings::surface_entity) gives its entity.
    pub wrong_surface: u32,
    /// In the order of the traced media: [`ExtractedMedia`](crate::scene::ExtractedMedia).
    pub media: [MediumOverruns; MAX_RAYTRACING_MEDIA],
}

/// The state of a view's picture in the render world, with the GPU buffer that holds its
/// [`PathtracerOverruns`].
#[derive(Component, Clone)]
pub struct PathtracerStatus {
    buffer: Buffer,
    /// The next frame that is traced starts a new average.
    awaits_reset: Arc<AtomicBool>,
}

impl PathtracerStatus {
    pub(super) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Notes the wish of this frame for a new average. It holds until a frame is traced, because one
    /// that lacks a pipeline or the scene is not.
    pub(super) fn request_reset(&self, reset: bool) {
        self.awaits_reset.fetch_or(reset, Ordering::Relaxed);
    }

    /// Whether the frame that is now traced starts a new average.
    pub(super) fn take_reset(&self) -> bool {
        self.awaits_reset.swap(false, Ordering::Relaxed)
    }

    /// Reads the counts back, after all the work submitted so far.
    ///
    /// This waits for the GPU, so call it once per finished picture and not per frame.
    pub fn read(
        &self,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) -> Result<PathtracerOverruns, String> {
        let size = PathtracerOverruns::SHADER_SIZE.get();
        let staging = render_device.create_buffer(&BufferDescriptor {
            label: Some("pathtracer_status_readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("pathtracer_status_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, size);
        render_queue.submit([encoder.finish()]);

        // A failed mapping shows as an error of the mapped range
        staging.slice(..).map_async(MapMode::Read, |_| ());
        render_device
            .poll(PollType::wait_indefinitely())
            .map_err(|error| format!("{error:?}"))?;
        let bytes = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|error| format!("{error:?}"))?;
        StorageBuffer::new(bytes.to_vec())
            .create()
            .map_err(|error| error.to_string())
    }
}

pub fn prepare_pathtracer_status(
    query: Query<Entity, (With<Pathtracer>, Without<PathtracerStatus>)>,
    render_device: Res<RenderDevice>,
    mut commands: Commands,
) {
    for entity in &query {
        let buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("pathtracer_status"),
            size: PathtracerOverruns::SHADER_SIZE.get(),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        commands.entity(entity).insert(PathtracerStatus {
            buffer,
            awaits_reset: Arc::new(AtomicBool::new(true)),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overruns_are_read_in_the_layout_of_the_shader() {
        assert_eq!(PathtracerOverruns::SHADER_SIZE.get(), 20 + 16 * 32);
        let bytes: Vec<u8> = (0..133_u32).flat_map(u32::to_le_bytes).collect();
        let overruns: PathtracerOverruns = StorageBuffer::new(bytes).create().unwrap();
        assert_eq!(overruns.passed_backs, 0);
        assert_eq!(overruns.field_evaluations, 1);
        assert_eq!(overruns.cut_outs, 2);
        assert_eq!(overruns.wrong_surfaces, 3);
        assert_eq!(overruns.wrong_surface, 4);
        assert_eq!(
            overruns.media[31],
            MediumOverruns {
                tracking_steps: 129,
                above_majorant: 130,
                invalid_samples: 131,
                too_thick: 132,
            }
        );
    }
}
