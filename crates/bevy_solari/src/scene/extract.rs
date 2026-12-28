use super::{
    binder::{GpuLocalLight, GpuMedium},
    types::{MAX_RAYTRACING_MEDIA, MEDIUM_PARAMETER_VECTORS},
    RaytracingLight, RaytracingMedium, RaytracingMesh3d, RaytracingOrder, RaytracingSceneBindings,
    RaytracingSurface,
};
use bevy_asset::{AssetEvent, AssetId, Assets, Handle};
use bevy_camera::Camera;
use bevy_ecs::{
    entity::Entity,
    lifecycle::RemovedComponents,
    message::MessageReader,
    query::{Added, Changed, Or, With, Without},
    resource::Resource,
    system::{Commands, EntityCommands, Query, Res, ResMut},
};
use bevy_image::Image;
use bevy_light::{
    EnvironmentMapLight, GeneratedEnvironmentMapLight, PointLight, RectLight, Skybox, SpotLight,
};
use bevy_math::{Quat, UVec4};
use bevy_pbr::{MeshMaterial3d, PreviousGlobalTransform, StandardMaterial};
use bevy_platform::collections::HashMap;
use bevy_render::{sync_world::RenderEntity, Extract};
use bevy_transform::components::GlobalTransform;
use bevy_utils::once;
use tracing::{error, warn};

/// Creates or removes components in the render world related to raytracing instances.
pub fn extract_raytracing_scene_structural(
    new_instances: Extract<
        Query<
            (
                RenderEntity,
                &RaytracingMesh3d,
                Option<&MeshMaterial3d<StandardMaterial>>,
                Option<&RaytracingSurface>,
                &GlobalTransform,
                Option<&PreviousGlobalTransform>,
            ),
            Added<RaytracingMesh3d>,
        >,
    >,
    mut removed_raytracing_meshes: Extract<RemovedComponents<RaytracingMesh3d>>,
    render_entities: Extract<Query<RenderEntity>>,
    mut commands: Commands,
) {
    // Process removed components before additions, that way it properly handles same-frame removal->insertion
    for main_entity in removed_raytracing_meshes.read() {
        if let Ok(render_entity) = render_entities.get(main_entity) {
            commands.entity(render_entity).remove::<RaytracingMesh3d>();
        }
    }

    for (render_entity, mesh, material, surface, transform, previous_frame_transform) in
        &new_instances
    {
        let mut entity = commands.entity(render_entity);
        entity.insert((
            *transform,
            previous_frame_transform
                .cloned()
                .unwrap_or(PreviousGlobalTransform(transform.affine())),
        ));
        insert_instance(&mut entity, mesh, material, surface);
    }
}

/// Gives a render world instance its mesh and what it is made of. The mesh is written every time, so
/// that an instance which only lost a component also counts as changed.
fn insert_instance(
    entity: &mut EntityCommands,
    mesh: &RaytracingMesh3d,
    material: Option<&MeshMaterial3d<StandardMaterial>>,
    surface: Option<&RaytracingSurface>,
) {
    entity.insert(mesh.clone());
    match material {
        Some(material) => entity.insert(material.clone()),
        None => entity.remove::<MeshMaterial3d<StandardMaterial>>(),
    };
    match surface {
        Some(surface) => entity.insert(*surface),
        None => entity.remove::<RaytracingSurface>(),
    };
}

/// Copies the transforms of moved raytracing instances from the main world
/// straight into their GPU buffers.
pub fn extract_raytracing_scene_transforms(
    main_instances: Extract<
        Query<
            (
                RenderEntity,
                &GlobalTransform,
                Option<&PreviousGlobalTransform>,
            ),
            (
                Or<(Changed<GlobalTransform>, Changed<PreviousGlobalTransform>)>,
                With<RaytracingMesh3d>,
            ),
        >,
    >,
    bindings: Res<RaytracingSceneBindings>,
) {
    main_instances
        .par_iter()
        .for_each(|(render_entity, transform, previous_frame_transform)| {
            let previous_frame_transform = previous_frame_transform
                .cloned()
                .unwrap_or(PreviousGlobalTransform(transform.affine()));

            bindings.move_instance(render_entity, transform, &previous_frame_transform);
        });
}

/// Updates the mesh, material and surface of existing raytracing instances in the render world.
pub fn extract_raytracing_scene_meshes_and_materials(
    main_instances: Extract<
        Query<(
            RenderEntity,
            &RaytracingMesh3d,
            Option<&MeshMaterial3d<StandardMaterial>>,
            Option<&RaytracingSurface>,
        )>,
    >,
    changed: Extract<
        Query<
            Entity,
            (
                With<RaytracingMesh3d>,
                Or<(
                    Changed<RaytracingMesh3d>,
                    Changed<MeshMaterial3d<StandardMaterial>>,
                    Changed<RaytracingSurface>,
                )>,
            ),
        >,
    >,
    mut removed_materials: Extract<RemovedComponents<MeshMaterial3d<StandardMaterial>>>,
    mut removed_surfaces: Extract<RemovedComponents<RaytracingSurface>>,
    mut commands: Commands,
) {
    for main_entity in changed
        .iter()
        .chain(removed_materials.read())
        .chain(removed_surfaces.read())
    {
        if let Ok((render_entity, mesh, material, surface)) = main_instances.get(main_entity) {
            insert_instance(&mut commands.entity(render_entity), mesh, material, surface);
        }
    }
}

/// The set of [`StandardMaterial`] in the scene, mirrored into the render world.
#[derive(Resource, Default)]
pub struct StandardMaterialAssets {
    materials: HashMap<AssetId<StandardMaterial>, StandardMaterial>,
    /// Materials added or modified this frame.
    pub changed: Vec<AssetId<StandardMaterial>>,
    /// Materials removed this frame.
    pub removed: Vec<AssetId<StandardMaterial>>,
}

impl StandardMaterialAssets {
    pub fn get(&self, id: &AssetId<StandardMaterial>) -> Option<&StandardMaterial> {
        self.materials.get(id)
    }
}

/// Keeps [`StandardMaterialAssets`] up to date in the render world.
pub fn extract_raytracing_material_assets(
    main_materials: Extract<Res<Assets<StandardMaterial>>>,
    mut render_materials: ResMut<StandardMaterialAssets>,
    mut events: Extract<MessageReader<AssetEvent<StandardMaterial>>>,
) {
    let render_materials = &mut *render_materials;

    render_materials.changed.clear();
    render_materials.removed.clear();

    for event in events.read() {
        match event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } => {
                if let Some(material) = main_materials.get(*id) {
                    render_materials.materials.insert(*id, material.clone());
                    render_materials.changed.push(*id);
                }
            }
            AssetEvent::Removed { id } => {
                render_materials.materials.remove(id);
                render_materials.removed.push(*id);
            }
            AssetEvent::Unused { .. } | AssetEvent::LoadedWithDependencies { .. } => {}
        }
    }
}

/// The point, spot and rectangle lights of the raytraced scene, by render world entity.
#[derive(Resource, Default)]
pub struct ExtractedLocalLights(pub Vec<(Entity, GpuLocalLight)>);

/// Collects the lights marked with [`RaytracingLight`].
///
/// They are read from the main world, because the rasterizer extracts only the lights whose range
/// reaches the view. A ray can reach any light: a mirror shows what a lamp behind the camera
/// lights.
pub fn extract_raytracing_local_lights(
    main_lights: Extract<
        Query<
            (
                RenderEntity,
                &GlobalTransform,
                Option<&PointLight>,
                Option<&SpotLight>,
                Option<&RectLight>,
            ),
            With<RaytracingLight>,
        >,
    >,
    mut local_lights: ResMut<ExtractedLocalLights>,
) {
    local_lights.0.clear();
    for (entity, transform, point, spot, rect) in &main_lights {
        // A spot light wins over a point light on the same entity, as in the rasterizer
        let light = if let Some(spot) = spot {
            (spot.intensity > 0.0).then(|| GpuLocalLight::spot(spot, transform))
        } else if let Some(point) = point {
            (point.intensity > 0.0).then(|| GpuLocalLight::point(point, transform))
        } else if let Some(rect) = rect {
            (rect.intensity > 0.0).then(|| GpuLocalLight::rect(rect, transform))
        } else {
            None
        };
        if let Some(light) = light {
            local_lights.0.push((entity, light));
        }
    }
}

/// Gives the render world the keys that order lights.
pub fn extract_raytracing_order(
    main_entities: Extract<
        Query<
            (RenderEntity, &RaytracingOrder),
            Or<(Changed<RaytracingOrder>, Added<RenderEntity>)>,
        >,
    >,
    mut removed: Extract<RemovedComponents<RaytracingOrder>>,
    render_entities: Extract<Query<RenderEntity, Without<RaytracingOrder>>>,
    mut commands: Commands,
) {
    for main_entity in removed.read() {
        if let Ok(render_entity) = render_entities.get(main_entity) {
            commands.entity(render_entity).remove::<RaytracingOrder>();
        }
    }
    for (render_entity, order) in &main_entities {
        commands.entity(render_entity).insert(order.clone());
    }
}

/// The media of the raytraced scene, in the order of their [`RaytracingOrder`].
#[derive(Resource, Default)]
pub struct ExtractedMedia {
    entities: Vec<Entity>,
    pub(super) media: Vec<GpuMedium>,
    pub(super) parameters: Vec<[UVec4; MEDIUM_PARAMETER_VECTORS]>,
}

impl ExtractedMedia {
    /// The entities of the main world that the media are on, in the order of
    /// [`PathtracerOverruns::media`](crate::pathtracer::PathtracerOverruns::media).
    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }
}

/// Collects the media of the main world.
pub fn extract_raytracing_media(
    main_media: Extract<
        Query<(
            Entity,
            &RaytracingMedium,
            &GlobalTransform,
            Option<&RaytracingOrder>,
        )>,
    >,
    mut media: ResMut<ExtractedMedia>,
) {
    media.entities.clear();
    media.media.clear();
    media.parameters.clear();
    let mut sorted: Vec<_> = main_media.iter().collect();
    sorted.sort_by_key(|(_, _, _, order)| (order.is_none(), order.map(|order| &order.0)));

    for (entity, medium, transform, _) in sorted {
        if let Err(problem) = medium.check(transform) {
            once!(error!(
                "The raytracing medium of {entity} is not traced: it {problem}"
            ));
            continue;
        }
        if medium.is_empty() {
            continue;
        }
        if media.media.len() == MAX_RAYTRACING_MEDIA {
            once!(error!(
                "The raytraced scene has more than {MAX_RAYTRACING_MEDIA} media. The rest are not \
                 traced."
            ));
            break;
        }
        media.entities.push(entity);
        media.media.push(GpuMedium::new(medium, transform));
        media.parameters.push(medium.content.parameters());
    }
}

#[derive(Resource, Default, Clone, PartialEq)]
pub struct ExtractedEnvironmentMapLight {
    pub cubemap: Option<Handle<Image>>,
    pub intensity: f32,
    pub rotation: Quat,
}

/// Finds the environment map light to use for the raytraced scene, if any.
///
/// Rays that leave the scene see the picture of the camera's [`Skybox`], if it has one: the filtered
/// maps of the light may have fewer texels. The light says how bright it is.
pub fn extract_raytracing_environment_map_light(
    cameras: Extract<
        Query<(
            &Camera,
            Option<&GeneratedEnvironmentMapLight>,
            Option<&EnvironmentMapLight>,
            Option<&Skybox>,
        )>,
    >,
    mut environment_map_light: ResMut<ExtractedEnvironmentMapLight>,
) {
    let mut extracted_env_map_light = ExtractedEnvironmentMapLight::default();

    for (camera, generated, pregenerated, skybox) in &cameras {
        if !camera.is_active {
            continue;
        }

        let mut env_map_light = match (generated, pregenerated) {
            (Some(generated), _) => ExtractedEnvironmentMapLight {
                cubemap: Some(generated.environment_map.clone()),
                intensity: generated.intensity,
                rotation: generated.rotation,
            },
            (None, Some(pregenerated)) => ExtractedEnvironmentMapLight {
                cubemap: Some(pregenerated.specular_map.clone()),
                intensity: pregenerated.intensity,
                rotation: pregenerated.rotation,
            },
            (None, None) => continue,
        };
        if let Some(Skybox {
            image: Some(image),
            rotation,
            ..
        }) = skybox
        {
            env_map_light.cubemap = Some(image.clone());
            env_map_light.rotation = *rotation;
        }

        if extracted_env_map_light.cubemap.is_none() {
            extracted_env_map_light = env_map_light;
        } else if extracted_env_map_light != env_map_light {
            once!(warn!(
                "bevy_solari only supports a single environment light for the whole scene, but \
                 multiple cameras have differing environment lights. Using the first one found."
            ));
        }
    }

    *environment_map_light = extracted_env_map_light;
}
