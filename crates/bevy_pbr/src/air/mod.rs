//! The air of a planet between the camera and what it sees.
//!
//! An application writes [`PlanetAir`] into the render world. The path tracer of `bevy_solari` sends
//! its rays through this air, and the rasterizer draws it before the surfaces of each camera with
//! [`AirHaze`]. Both use the functions of `path.wesl` and `light.wesl`.
//!
//! For the rasterizer a compute pass fills a small volume along the view of the camera with the light
//! in the air ([`ViewAirLight`]), and the fragment shaders of the main pass, opaque and see-through,
//! read it (`haze.wesl`). The shadow map of the Sun gives the shadows in this air. A view without air
//! has no volume, no pass and no code for it in its shaders.
//!
//! The light of a directional light with [`DimmedByAir`] passes through this air to each point that it
//! shines on, in both renderers.
//!
//! The [`Atmosphere`](bevy_light::Atmosphere) of this crate computes its own sky from a scattering
//! medium. This air has no sky of its own: the application brings one that it computed from the same
//! tables, for example as a [`Skybox`](bevy_light::Skybox).

use alloc::sync::Arc;
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, load_embedded_asset, Handle};
use bevy_color::LinearRgba;
use bevy_core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::{Has, With},
    reflect::ReflectComponent,
    resource::Resource,
    schedule::IntoScheduleConfigs,
    system::{Commands, Query, Res, ResMut},
    world::{FromWorld, World},
};
use bevy_math::{UVec2, Vec3, Vec4};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    render_resource::{binding_types::*, *},
    renderer::{RenderAdapter, RenderContext, RenderDevice, RenderQueue, ViewQuery},
    sync_component::{SyncComponent, SyncComponentPlugin},
    sync_world::RenderEntity,
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, ViewUniform, ViewUniformOffset, ViewUniforms},
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};
use bevy_shader::{load_shader_library, Shader};
use bevy_utils::default;
use tracing::warn;

use crate::{
    check_views_need_specialization, per_view_shadow_pass, shared_shadow_pass, GpuLights,
    LightMeta, ShadowSamplers, ViewLightsUniformOffset, ViewShadowBindings, LATE_SHADOW_PASS,
};

/// Columns, rows and layers of the volume of one camera: 1.2 MB.
const VOLUME_SIZE: Extent3d = Extent3d {
    width: 48,
    height: 48,
    depth_or_array_layers: 64,
};
/// Side of a workgroup of `light_volume.wesl`.
const WORKGROUP_SIZE: u32 = 8;

/// The air of the planet that the scene lies on, as a shell of gas, aerosol and ozone.
///
/// An application writes this resource into the render world in
/// [`ExtractSchedule`](bevy_render::ExtractSchedule), and removes it for a scene without air. It dims
/// the light between surfaces, media, local lights and the camera, and adds the light that the air
/// scatters. The application also gives the environment map and the background a sky of the same air,
/// which are taken as they are, and marks the directional light of the Sun with [`DimmedByAir`].
///
/// Lengths are in metres. Coefficients are per metre and channel at the datum. Gas and aerosol thin
/// out with height exponentially, and ozone has the shape of a triangle.
#[derive(Resource, Clone, Debug)]
pub struct PlanetAir {
    /// A point of the world near the camera. Heights have the precision of the distance from it.
    pub eye: Vec3,
    /// Of `eye`, above the datum.
    pub eye_height: f32,
    /// The vertical at `eye`.
    pub up: Vec3,
    /// Of the datum, a sphere.
    pub ground_radius: f32,
    /// The height where the air ends, greater than zero.
    pub top_height: f32,
    pub to_sun: Vec3,
    /// Lux outside the air.
    pub solar_illuminance: Vec3,
    /// Of the Sun's disc, in radians.
    pub sun_angular_radius: f32,
    pub gas_scattering: Vec3,
    pub gas_scale_height: f32,
    pub aerosol_extinction: Vec3,
    pub aerosol_scattering: Vec3,
    pub aerosol_scale_height: f32,
    /// The g of the Cornette-Shanks phase function, from -1 to 1 without the ends.
    pub aerosol_asymmetry: f32,
    pub ozone_absorption: Vec3,
    pub ozone_center: f32,
    pub ozone_half_width: f32,
    pub tables: Arc<PlanetAirTables>,
}

/// The light in a [`PlanetAir`] that does not depend on the camera.
///
/// With R for the radius of the datum and H for the height of the top, for a height h and the cosine c
/// of the zenith angle, both tables run evenly over their coordinates from 0 to 1.
#[derive(Debug, PartialEq)]
pub struct PlanetAirTables {
    transmittance_size: UVec2,
    multiple_size: UVec2,
    /// The rows of both tables, one table after the other.
    rows: Vec<Vec4>,
}

impl PlanetAirTables {
    /// Each table is its size, columns and rows, and the values row by row.
    ///
    /// `transmittance` is the part of the light that passes from outside the air. Its columns run over
    /// the distance to the top, from the shortest one at that height, `H - h`, to that along the
    /// horizon, and its rows over `sqrt(h (2 R + h)) / sqrt(H (2 R + H))`. `multiple_scattering` is the
    /// luminance of light that has been scattered before, per lux outside the air. Its columns run over
    /// `(sign(c) sqrt(|c|) + 1) / 2` and its rows over `sqrt(h / H)`.
    ///
    /// Returns `None` if a table has fewer than two rows or columns, or not as many values as its size
    /// says.
    pub fn new(
        (transmittance_size, transmittance): (UVec2, impl IntoIterator<Item = Vec3>),
        (multiple_size, multiple_scattering): (UVec2, impl IntoIterator<Item = Vec3>),
    ) -> Option<Self> {
        let count = |size: UVec2| {
            (size.min_element() >= 2)
                .then(|| (size.x as usize).checked_mul(size.y as usize))
                .flatten()
        };
        let first = count(transmittance_size)?;
        let all = first.checked_add(count(multiple_size)?)?;
        let mut rows: Vec<Vec4> = transmittance.into_iter().map(|v| v.extend(0.0)).collect();
        if rows.len() != first {
            return None;
        }
        rows.extend(multiple_scattering.into_iter().map(|v| v.extend(0.0)));
        (rows.len() == all).then_some(Self {
            transmittance_size,
            multiple_size,
            rows,
        })
    }

    pub fn transmittance_size(&self) -> UVec2 {
        self.transmittance_size
    }

    pub fn multiple_size(&self) -> UVec2 {
        self.multiple_size
    }
}

/// A camera that shows the [`PlanetAir`] before the surfaces that it sees.
///
/// Every surface that ends in `main_pass_post_lighting_processing` has it, if its material has
/// `fog_enabled`. A shader that returns its own colour calls `through_air` of
/// `bevy_pbr::air::haze`.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
#[reflect(Component, Default, Clone)]
pub struct AirHaze;

impl SyncComponent<RenderApp, PlanetAirPlugin> for AirHaze {
    type Target = (Self, ViewAir, ViewAirLight, ViewAirLightBindGroup);
}

/// A directional light whose light passes through the [`PlanetAir`] on its way to each point. It shines
/// from [`PlanetAir::to_sun`].
///
/// [`DirectionalLight::color`](bevy_light::DirectionalLight::color) is the colour that the air leaves
/// at the camera, for what has one colour for the whole scene. Change it together with this component.
#[derive(Component, Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Component, Clone, PartialEq)]
pub struct DimmedByAir {
    /// The colour outside the air, for the same illuminance.
    pub outside: LinearRgba,
}

/// A view that has its [`AirHaze`] in this frame: there is air, and the pipeline of the volume is
/// ready. Until then the view is drawn without.
#[derive(Component)]
pub struct ViewAir;

/// The light in the air before a camera.
#[derive(Component)]
pub struct ViewAirLight {
    pub texture: CachedTexture,
}

/// The bindings of the pass that fills [`ViewAirLight`].
#[derive(Component)]
pub struct ViewAirLightBindGroup(BindGroup);

/// The air of the scene for shaders. The fields are in the order of `Air` in `path.wesl`, and the
/// default is a scene without air.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuAir {
    eye: Vec3,
    eye_height: f32,
    up: Vec3,
    ground_radius: f32,
    to_sun: Vec3,
    top_height: f32,
    solar_illuminance: Vec3,
    sun_angular_radius: f32,
    gas_scattering: Vec3,
    gas_scale_height: f32,
    aerosol_extinction: Vec3,
    aerosol_scale_height: f32,
    aerosol_scattering: Vec3,
    aerosol_asymmetry: f32,
    ozone_absorption: Vec3,
    ozone_center: f32,
    ozone_half_width: f32,
    transmittance_size: UVec2,
    multiple_size: UVec2,
}

impl GpuAir {
    pub fn new(air: &PlanetAir) -> Self {
        Self {
            eye: air.eye,
            eye_height: air.eye_height,
            up: air.up,
            ground_radius: air.ground_radius,
            to_sun: air.to_sun,
            top_height: air.top_height,
            solar_illuminance: air.solar_illuminance,
            sun_angular_radius: air.sun_angular_radius,
            gas_scattering: air.gas_scattering,
            gas_scale_height: air.gas_scale_height,
            aerosol_extinction: air.aerosol_extinction,
            aerosol_scale_height: air.aerosol_scale_height,
            aerosol_scattering: air.aerosol_scattering,
            aerosol_asymmetry: air.aerosol_asymmetry,
            ozone_absorption: air.ozone_absorption,
            ozone_center: air.ozone_center,
            ozone_half_width: air.ozone_half_width,
            transmittance_size: air.tables.transmittance_size(),
            multiple_size: air.tables.multiple_size(),
        }
    }
}

/// The buffers of the [`PlanetAir`], which exist from the first frame on.
#[derive(Resource)]
pub struct AirBuffers {
    air: StorageBuffer<GpuAir>,
    /// One vector until a scene has air.
    tables: StorageBuffer<Vec<Vec4>>,
    /// The table of transmittance, for the fragment shaders.
    transmittance: Option<TextureView>,
    /// The tables in `tables` and `transmittance`.
    written: Option<Arc<PlanetAirTables>>,
}

impl AirBuffers {
    /// A [`GpuAir`], for a uniform or a storage binding: its layout is the same in both.
    pub fn air(&self) -> Option<&Buffer> {
        self.air.buffer()
    }

    /// `air_tables` in `light.wesl`, for a storage binding.
    pub fn tables(&self) -> Option<&Buffer> {
        self.tables.buffer()
    }

    /// The part of the light that passes from outside the air: `air_transmittance` of the bindings of
    /// a view. There is none until a scene has air.
    pub fn transmittance(&self) -> Option<&TextureView> {
        self.transmittance.as_ref()
    }
}

impl Default for AirBuffers {
    fn default() -> Self {
        let mut air = StorageBuffer::<GpuAir>::default();
        air.set_label(Some("planet_air"));
        air.add_usages(BufferUsages::UNIFORM);
        let mut tables = StorageBuffer::from(vec![Vec4::ZERO]);
        tables.set_label(Some("planet_air_tables"));
        Self {
            air,
            tables,
            transmittance: None,
            written: None,
        }
    }
}

/// The pass that fills the volumes. Its pipeline is made when the first camera needs it.
#[derive(Resource)]
pub struct AirLightPipeline {
    /// Of the volume, for the fragment shaders.
    pub sampler: Sampler,
    layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
    id: Option<CachedComputePipelineId>,
}

impl FromWorld for AirLightPipeline {
    fn from_world(world: &mut World) -> Self {
        let volume_sampler = world
            .resource::<RenderDevice>()
            .create_sampler(&SamplerDescriptor {
                label: Some("air_light_sampler"),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..default()
            });
        let layout = BindGroupLayoutDescriptor::new(
            "air_light_bind_group_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                (
                    (0, uniform_buffer::<ViewUniform>(true)),
                    (1, uniform_buffer::<GpuAir>(false)),
                    (
                        2,
                        texture_storage_3d(
                            TextureFormat::Rgba16Float,
                            StorageTextureAccess::WriteOnly,
                        ),
                    ),
                    (3, uniform_buffer::<GpuLights>(true)),
                    (4, texture_2d_array(TextureSampleType::Depth)),
                    (5, sampler(SamplerBindingType::Comparison)),
                    // Of `light.wesl`
                    (24, storage_buffer_read_only_sized(false, None)),
                ),
            ),
        );
        Self {
            sampler: volume_sampler,
            layout,
            shader: load_embedded_asset!(world, "light_volume.wesl"),
            id: None,
        }
    }
}

/// Adds [`PlanetAir`] and [`AirHaze`].
pub struct PlanetAirPlugin;

impl Plugin for PlanetAirPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "path.wesl");
        load_shader_library!(app, "light.wesl");
        load_shader_library!(app, "volume.wesl");
        load_shader_library!(app, "haze.wesl");
        embedded_asset!(app, "light_volume.wesl");
        app.add_plugins(SyncComponentPlugin::<AirHaze, Self>::default());

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.init_gpu_resource::<AirBuffers>().add_systems(
                Render,
                write_air_buffers.in_set(RenderSystems::PrepareResources),
            );
        }
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let adapter = render_app.world().resource::<RenderAdapter>();
        let device = render_app.world().resource::<RenderDevice>();
        if !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(DownlevelFlags::COMPUTE_SHADERS)
            || !adapter
                .get_texture_format_features(TextureFormat::Rgba16Float)
                .allowed_usages
                .contains(TextureUsages::STORAGE_BINDING)
            || device.limits().max_storage_textures_per_shader_stage == 0
        {
            warn!("Cameras do not show the air of a planet: the GPU lacks compute shaders that write Rgba16Float textures.");
            return;
        }

        render_app
            .init_gpu_resource::<AirLightPipeline>()
            .add_systems(ExtractSchedule, extract_air_haze)
            .add_systems(
                Render,
                (
                    choose_air_views
                        .in_set(RenderSystems::PrepareAssets)
                        .before(check_views_need_specialization),
                    prepare_air_light.in_set(RenderSystems::PrepareResources),
                    prepare_air_light_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core3d,
                light_air
                    .after(Core3dSystems::Prepass)
                    .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
                    .after(shared_shadow_pass::<LATE_SHADOW_PASS>)
                    .before(Core3dSystems::MainPass),
            );
    }
}

fn extract_air_haze(cameras: Extract<Query<RenderEntity, With<AirHaze>>>, mut commands: Commands) {
    for camera in &cameras {
        commands.entity(camera).insert(AirHaze);
    }
}

/// Runs before the keys of the views are made, because the key and the bindings follow [`ViewAir`].
fn choose_air_views(
    views: Query<(Entity, Has<ViewAir>), (With<ExtractedView>, With<AirHaze>)>,
    air: Option<Res<PlanetAir>>,
    pipeline_cache: Res<PipelineCache>,
    mut pipeline: ResMut<AirLightPipeline>,
    mut commands: Commands,
) {
    let mut ready = false;
    if air.is_some() && !views.is_empty() {
        let id = match pipeline.id {
            Some(id) => id,
            None => {
                let id = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                    label: Some("air_light_pipeline".into()),
                    layout: vec![pipeline.layout.clone()],
                    shader: pipeline.shader.clone(),
                    ..default()
                });
                pipeline.id = Some(id);
                id
            }
        };
        ready = pipeline_cache.get_compute_pipeline(id).is_some();
    }
    for (view, has_air) in &views {
        if ready && !has_air {
            commands.entity(view).insert(ViewAir);
        } else if !ready && has_air {
            commands
                .entity(view)
                .remove::<(ViewAir, ViewAirLight, ViewAirLightBindGroup)>();
        }
    }
}

fn write_air_buffers(
    air: Option<Res<PlanetAir>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut buffers: ResMut<AirBuffers>,
) {
    let buffers = &mut *buffers;
    let gpu_air = air.as_deref().map(GpuAir::new).unwrap_or_default();
    if buffers.air.buffer().is_none() || *buffers.air.get() != gpu_air {
        buffers.air.set(gpu_air);
        buffers.air.write_buffer(&device, &queue);
    }
    // The tables are large and seldom change. They stay on the GPU for the next scene with air
    let new_tables = air.as_deref().map(|air| &air.tables).filter(|tables| {
        !buffers
            .written
            .as_ref()
            .is_some_and(|written| Arc::ptr_eq(written, tables))
    });
    if let Some(tables) = new_tables {
        buffers.tables.set(tables.rows.clone());
        let size = tables.transmittance_size;
        let texels: Vec<half::f16> = tables.rows[..(size.x * size.y) as usize]
            .iter()
            .flat_map(|row| row.to_array())
            .map(half::f16::from_f32)
            .collect();
        let texture = device.create_texture_with_data(
            &queue,
            &TextureDescriptor {
                label: Some("air_transmittance"),
                size: Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::default(),
            bytemuck::must_cast_slice(&texels),
        );
        buffers.transmittance = Some(texture.create_view(&TextureViewDescriptor::default()));
        buffers.written = Some(tables.clone());
    }
    if new_tables.is_some() || buffers.tables.buffer().is_none() {
        buffers.tables.write_buffer(&device, &queue);
    }
}

fn prepare_air_light(
    views: Query<Entity, With<ViewAir>>,
    device: Res<RenderDevice>,
    mut textures: ResMut<TextureCache>,
    mut commands: Commands,
) {
    for view in &views {
        let texture = textures.get(
            &device,
            TextureDescriptor {
                label: Some("air_light"),
                size: VOLUME_SIZE,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        commands.entity(view).insert(ViewAirLight { texture });
    }
}

fn prepare_air_light_bind_groups(
    views: Query<(Entity, &ViewAirLight, &ViewShadowBindings), With<ViewAir>>,
    pipeline: Res<AirLightPipeline>,
    lights: Res<LightMeta>,
    shadow_samplers: Res<ShadowSamplers>,
    buffers: Res<AirBuffers>,
    view_uniforms: Res<ViewUniforms>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut commands: Commands,
) {
    let (Some(view_uniforms), Some(lights), Some(air), Some(tables)) = (
        view_uniforms.uniforms.binding(),
        lights.view_gpu_lights.binding(),
        buffers.air(),
        buffers.tables(),
    ) else {
        return;
    };
    for (view, light, shadows) in &views {
        let bind_group = device.create_bind_group(
            "air_light_bind_group",
            &pipeline_cache.get_bind_group_layout(&pipeline.layout),
            &BindGroupEntries::with_indices((
                (0, view_uniforms.clone()),
                (1, air.as_entire_binding()),
                (2, &light.texture.default_view),
                (3, lights.clone()),
                (4, &shadows.directional_light_depth_texture_view),
                (5, &shadow_samplers.directional_light_comparison_sampler),
                (24, tables.as_entire_binding()),
            )),
        );
        commands
            .entity(view)
            .insert(ViewAirLightBindGroup(bind_group));
    }
}

fn light_air(
    view: ViewQuery<
        (
            &ViewAirLightBindGroup,
            &ViewUniformOffset,
            &ViewLightsUniformOffset,
        ),
        With<ViewAir>,
    >,
    pipeline: Res<AirLightPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut context: RenderContext,
) {
    let (bind_group, view_offset, lights_offset) = view.into_inner();
    let Some(compute) = pipeline
        .id
        .and_then(|id| pipeline_cache.get_compute_pipeline(id))
    else {
        return;
    };
    let diagnostics = context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("air_light"),
            timestamp_writes: None,
        });
    let span = diagnostics.pass_span(&mut pass, "air_light");
    pass.set_pipeline(compute);
    pass.set_bind_group(
        0,
        &bind_group.0,
        &[view_offset.offset, lights_offset.offset],
    );
    pass.dispatch_workgroups(
        VOLUME_SIZE.width.div_ceil(WORKGROUP_SIZE),
        VOLUME_SIZE.height.div_ceil(WORKGROUP_SIZE),
        1,
    );
    span.end(&mut pass);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_air_has_the_layout_of_the_shader() {
        // Eight vectors with a number each, one number, and two pairs of integers from the next
        // multiple of eight, rounded up to a multiple of sixteen
        assert_eq!(GpuAir::SHADER_SIZE.get(), 160);
        GpuAir::assert_uniform_compat();
    }

    #[test]
    fn air_tables_have_the_values_that_their_sizes_say() {
        let new = |size: UVec2, values: usize| {
            PlanetAirTables::new(
                (size, vec![Vec3::ONE; values]),
                (UVec2::splat(2), [Vec3::X; 4]),
            )
        };
        let tables = new(UVec2::new(3, 2), 6).expect("the sizes fit");
        assert_eq!(tables.rows.len(), 10);
        assert_eq!(tables.rows[6], Vec4::new(1.0, 0.0, 0.0, 0.0));
        assert_eq!(new(UVec2::new(3, 2), 5), None);
        assert_eq!(new(UVec2::new(6, 1), 6), None);
    }
}
