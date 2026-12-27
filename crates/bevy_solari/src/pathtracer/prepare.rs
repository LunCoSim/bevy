use super::Pathtracer;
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
        Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType,
        ShaderSize, ShaderType, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    },
    renderer::{RenderDevice, RenderQueue},
    texture::{CachedTexture, TextureCache},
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

/// Counts of the paths since the last reset that met a limit of the path tracer, and so lack light.
///
/// `Status` in `pathtracer.wesl` has the same layout.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathtracerOverruns {
    /// Camera rays that ended black behind too many backs of one-sided surfaces.
    pub passed_backs: u32,
}

/// The GPU buffer that holds the [`PathtracerOverruns`] of a view, in the render world.
#[derive(Component, Clone)]
pub struct PathtracerStatus {
    buffer: Buffer,
}

impl PathtracerStatus {
    pub(super) fn buffer(&self) -> &Buffer {
        &self.buffer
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
        let word = <[u8; 4]>::try_from(&bytes[..]).map_err(|error| error.to_string())?;
        Ok(PathtracerOverruns {
            passed_backs: u32::from_le_bytes(word),
        })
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
        commands.entity(entity).insert(PathtracerStatus { buffer });
    }
}
