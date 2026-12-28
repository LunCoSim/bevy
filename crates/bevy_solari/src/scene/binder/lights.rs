use super::{allocator::SlotAllocator, media::GpuMedium};
use crate::scene::{RaytracingOrder, MAX_RAYTRACING_MEDIA};
use bevy_color::{ColorToComponents, LinearRgba};
use bevy_ecs::{
    entity::{Entity, EntityHashSet},
    system::Query,
};
use bevy_light::{PointLight, RectLight, SpotLight};
use bevy_math::{ops::cos, Vec3};
use bevy_pbr::ExtractedDirectionalLight;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::render_resource::{AtomicSparseBufferVec, BufferUsages};
use bevy_render::{impl_atomic_pod, render_resource::AtomicPod};
use bevy_transform::components::GlobalTransform;
use bytemuck::{Pod, Zeroable};
use core::sync::atomic::{AtomicBool, Ordering};
use core::{
    f32::consts::{FRAC_PI_2, PI, TAU},
    hash::Hash,
};
use tracing::info_span;

const LIGHT_NOT_PRESENT_THIS_FRAME: u32 = u32::MAX;

// The kinds of `LightSource` in `bindings.wesl`. An even kind is an emissive mesh and holds its
// triangle count, so every other kind is odd.
const LIGHT_SOURCE_KIND_DIRECTIONAL: u32 = 1;
const LIGHT_SOURCE_KIND_LOCAL_SPHERE: u32 = 3;
const LIGHT_SOURCE_KIND_LOCAL_RECT: u32 = 5;
const LIGHT_SOURCE_KIND_NONE: u32 = 7;
const LIGHT_SOURCE_KIND_MEDIUM: u32 = 9;

#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GpuLightSource {
    kind: u32,
    id: u32,
}

/// Stable identity for one source in the light array.
///
/// An entity can contribute more than one kind at once, so the entity alone is not enough to
/// identify a source.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub enum LightSourceId {
    /// A render world entity.
    EmissiveMesh(Entity),
    /// A render world entity.
    Directional(Entity),
    /// A render world entity.
    Local(Entity),
    /// The place in the list of media, which is in the order of their keys.
    Medium(u32),
}

impl LightSourceId {
    fn entity(&self) -> Option<Entity> {
        match *self {
            Self::EmissiveMesh(entity) | Self::Directional(entity) | Self::Local(entity) => {
                Some(entity)
            }
            Self::Medium(_) => None,
        }
    }

    /// Orders the sources of one entity, and the media.
    fn rank(&self) -> u32 {
        match *self {
            Self::EmissiveMesh(_) => 0,
            Self::Directional(_) => 1,
            Self::Local(_) => 2,
            Self::Medium(index) => index,
        }
    }
}

#[derive(Default)]
pub struct LightIndex {
    indices: HashMap<LightSourceId, u32>,
    ids: Vec<LightSourceId>,
    changed: HashSet<LightSourceId>,
}

impl LightIndex {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    fn get(&self, id: &LightSourceId) -> Option<u32> {
        self.indices.get(id).copied()
    }

    fn insert(&mut self, id: LightSourceId) -> u32 {
        if let Some(&index) = self.indices.get(&id) {
            return index;
        }

        let index = self.ids.len() as u32;
        self.ids.push(id);
        self.indices.insert(id, index);
        self.changed.insert(id);
        index
    }

    /// Removes `id` and reports both its old index and the old final index.
    ///
    /// Only the ids tracked here are swapped down. When the two indices differ, the caller has to
    /// mirror that swap in `sources`, copying the element at the old final index into the hole.
    fn remove(&mut self, id: LightSourceId) -> Option<(u32, u32)> {
        let index = self.indices.remove(&id)?;
        self.changed.insert(id);

        let last = self.ids.len() as u32 - 1;
        self.ids.swap_remove(index as usize);

        if index != last {
            let moved = self.ids[index as usize];
            self.indices.insert(moved, index);
            self.changed.insert(moved);
        }

        Some((index, last))
    }
}

impl GpuLightSource {
    /// Stands in the array of a scene without lights: a storage buffer cannot be empty, and the
    /// shader gets no light from it.
    const NONE: GpuLightSource = GpuLightSource {
        kind: LIGHT_SOURCE_KIND_NONE,
        id: 0,
    };

    pub fn new_emissive_mesh_light(instance_id: u32, triangle_count: u32) -> GpuLightSource {
        if triangle_count > u16::MAX as u32 {
            panic!("Too many triangles ({triangle_count}) in an emissive mesh, maximum is 65535.");
        }

        Self {
            kind: triangle_count << 1,
            id: instance_id,
        }
    }

    fn new_directional_light(directional_light_id: u32) -> GpuLightSource {
        Self {
            kind: LIGHT_SOURCE_KIND_DIRECTIONAL,
            id: directional_light_id,
        }
    }

    fn new_local_light(local_light_id: u32, light: &GpuLocalLight) -> GpuLightSource {
        Self {
            kind: if light.is_rect() {
                LIGHT_SOURCE_KIND_LOCAL_RECT
            } else {
                LIGHT_SOURCE_KIND_LOCAL_SPHERE
            },
            id: local_light_id,
        }
    }

    fn new_medium(index: u32) -> GpuLightSource {
        Self {
            kind: LIGHT_SOURCE_KIND_MEDIUM,
            id: index,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GpuDirectionalLight {
    direction_to_light: Vec3,
    cos_theta_max: f32,
    luminance: Vec3,
    inverse_pdf: f32,
    luminance_outside_air: Vec3,
    dimmed_by_air: u32,
}

/// A point, spot or rectangle light. The fields are in the order of `LocalLight` in
/// `bindings.wesl`.
///
/// The photometric values are the ones the rasterizer computes from the same component, so a
/// surface receives the same illuminance from either renderer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GpuLocalLight {
    position: Vec3,
    /// Radius of a point or spot light, in metres. Zero for a rectangle.
    radius: f32,
    /// Point and spot: luminous intensity in candela, `color * lumens / 4 pi`.
    /// Rectangle: luminance in cd/m2, `color * lumens / (width * height * pi)`.
    intensity: Vec3,
    inverse_square_range: f32,
    /// The direction the light shines in. Zero for a point light, which has none.
    direction: Vec3,
    spot_scale: f32,
    /// Half of the width along the local X axis, in world space. Zero for a point or spot light.
    half_x: Vec3,
    spot_offset: f32,
    /// Half of the height along the local Y axis, in world space. Zero for a point or spot light.
    half_y: Vec3,
    /// Geometry nearer than this to the centre of the light casts no shadow, in metres.
    shadow_near: f32,
}

impl GpuLocalLight {
    pub fn point(light: &PointLight, transform: &GlobalTransform) -> Self {
        Self {
            position: transform.translation(),
            radius: light.radius,
            intensity: LinearRgba::from(light.color).to_vec3() * (light.intensity / (4.0 * PI)),
            inverse_square_range: 1.0 / (light.range * light.range),
            direction: Vec3::ZERO,
            // Every direction is inside the cone
            spot_scale: 0.0,
            spot_offset: 1.0,
            half_x: Vec3::ZERO,
            half_y: Vec3::ZERO,
            shadow_near: light.shadow_map_near_z,
        }
    }

    pub fn spot(light: &SpotLight, transform: &GlobalTransform) -> Self {
        // The rasterizer's limit on the angles
        let outer_angle = if light.outer_angle >= FRAC_PI_2 {
            FRAC_PI_2 - 1e-4
        } else {
            light.outer_angle
        };
        let inner_angle = light.inner_angle.min(outer_angle);
        let cos_outer = cos(outer_angle);
        let spot_scale = 1.0 / f32::max(cos(inner_angle) - cos_outer, 1e-4);

        Self {
            position: transform.translation(),
            radius: light.radius,
            // The rasterizer divides by 4 pi here too, not by the solid angle of the cone
            intensity: LinearRgba::from(light.color).to_vec3() * (light.intensity / (4.0 * PI)),
            inverse_square_range: 1.0 / (light.range * light.range),
            direction: transform.forward().into(),
            spot_scale,
            spot_offset: -cos_outer * spot_scale,
            half_x: Vec3::ZERO,
            half_y: Vec3::ZERO,
            shadow_near: light.shadow_map_near_z,
        }
    }

    pub fn rect(light: &RectLight, transform: &GlobalTransform) -> Self {
        let axes = transform.affine().matrix3;
        let x_axis = Vec3::from(axes.x_axis);
        let y_axis = Vec3::from(axes.y_axis);
        let area = (light.width * x_axis.length()) * (light.height * y_axis.length());

        Self {
            position: transform.translation(),
            radius: 0.0,
            intensity: LinearRgba::from(light.color).to_vec3() * (light.intensity / (area * PI)),
            inverse_square_range: 1.0 / f32::max(light.range * light.range, 1e-4),
            direction: transform.forward().into(),
            // The falloff of a rectangle is its cosine, not a cone
            spot_scale: 0.0,
            spot_offset: 1.0,
            half_x: x_axis * (light.width * 0.5),
            half_y: y_axis * (light.height * 0.5),
            shadow_near: 0.0,
        }
    }

    fn is_rect(&self) -> bool {
        self.half_x != Vec3::ZERO
    }
}

impl_atomic_pod!(GpuLightSource, GpuLightSourceBlob);
impl_atomic_pod!(GpuDirectionalLight, GpuDirectionalLightBlob);
impl_atomic_pod!(GpuLocalLight, GpuLocalLightBlob);

impl GpuDirectionalLight {
    fn new(directional_light: &ExtractedDirectionalLight) -> Self {
        let cos_theta_max = cos(directional_light.sun_disk_angular_size / 2.0);
        let solid_angle = TAU * (1.0 - cos_theta_max);
        let luminance =
            (directional_light.color.to_vec3() * directional_light.illuminance) / solid_angle;

        Self {
            direction_to_light: directional_light.transform.back().into(),
            cos_theta_max,
            luminance,
            inverse_pdf: solid_angle,
            luminance_outside_air: directional_light
                .color_outside_air
                .map_or(Vec3::ZERO, |color| {
                    color.to_vec3() * directional_light.illuminance / solid_angle
                }),
            dimmed_by_air: directional_light.color_outside_air.is_some().into(),
        }
    }
}

/// Light slots and the incremental previous-frame id translation state.
pub struct LightState {
    /// Kept gap-free because shaders derive the light count with `arrayLength`.
    pub sources: AtomicSparseBufferVec<GpuLightSource>,
    pub directional_lights: AtomicSparseBufferVec<GpuDirectionalLight>,
    pub local_lights: AtomicSparseBufferVec<GpuLocalLight>,
    pub previous_frame_id_translations: AtomicSparseBufferVec<u32>,
    pub index: LightIndex,
    /// Light ids as of the last frame whose translation table the lighting shader actually read.
    previous_index: HashMap<LightSourceId, u32>,
    nonidentity_translations: Vec<u32>,
    directional_slots: SlotAllocator<Entity>,
    local_slots: SlotAllocator<Entity>,
    /// Set by the lighting node once it has recorded work reading the translation table.
    translations_consumed: AtomicBool,
}

impl LightState {
    pub fn new() -> Self {
        Self {
            sources: AtomicSparseBufferVec::new(
                BufferUsages::STORAGE,
                "solari_light_sources".into(),
            ),
            directional_lights: AtomicSparseBufferVec::new(
                BufferUsages::STORAGE,
                "solari_directional_lights".into(),
            ),
            local_lights: AtomicSparseBufferVec::new(
                BufferUsages::STORAGE,
                "solari_local_lights".into(),
            ),
            previous_frame_id_translations: AtomicSparseBufferVec::new(
                BufferUsages::STORAGE,
                "solari_previous_frame_light_id_translations".into(),
            ),
            index: LightIndex::default(),
            previous_index: HashMap::default(),
            nonidentity_translations: Vec::new(),
            directional_slots: SlotAllocator::new(),
            local_slots: SlotAllocator::new(),
            translations_consumed: AtomicBool::new(false),
        }
    }

    pub fn update(
        &mut self,
        directional_lights: &Query<(Entity, &ExtractedDirectionalLight)>,
        local_lights: &[(Entity, GpuLocalLight)],
        media: &[GpuMedium],
        order: &Query<&RaytracingOrder>,
    ) {
        // There are few enough directional lights to just walk them every frame
        let _span = info_span!("update_lights").entered();

        let mut live_directional_lights = EntityHashSet::default();
        for (entity, directional_light) in directional_lights {
            live_directional_lights.insert(entity);

            let slot = self.directional_slots.get_or_allocate(entity);
            self.directional_lights
                .grow_and_set(slot, GpuDirectionalLight::new(directional_light));
            self.add_light(
                LightSourceId::Directional(entity),
                GpuLightSource::new_directional_light(slot),
            );
        }

        let stale: Vec<Entity> = self
            .directional_slots
            .keys()
            .copied()
            .filter(|entity| !live_directional_lights.contains(entity))
            .collect();
        for entity in stale {
            self.directional_slots.remove(&entity);
            self.remove_light(LightSourceId::Directional(entity));
        }

        self.update_local_lights(local_lights);
        self.update_media(media);
        self.sort(|entity| order.get(entity).ok().map(|order| order.0.as_str()));
        self.mark_empty_sources();

        self.write_light_id_translations();

        if self.index.len() > u16::MAX as usize {
            panic!("Too many light sources in the scene, maximum is 65535.");
        }
    }

    fn update_local_lights(&mut self, local_lights: &[(Entity, GpuLocalLight)]) {
        let mut live_local_lights = EntityHashSet::default();
        for &(entity, light) in local_lights {
            live_local_lights.insert(entity);

            let slot = self.local_slots.get_or_allocate(entity);
            self.local_lights.grow_and_set(slot, light);
            self.add_light(
                LightSourceId::Local(entity),
                GpuLightSource::new_local_light(slot, &light),
            );
        }

        let stale: Vec<Entity> = self
            .local_slots
            .keys()
            .copied()
            .filter(|entity| !live_local_lights.contains(entity))
            .collect();
        for entity in stale {
            self.local_slots.remove(&entity);
            self.remove_light(LightSourceId::Local(entity));
        }
    }

    fn update_media(&mut self, media: &[GpuMedium]) {
        for index in 0..MAX_RAYTRACING_MEDIA {
            let id = LightSourceId::Medium(index as u32);
            if media.get(index).is_some_and(GpuMedium::is_light) {
                self.add_light(id, GpuLightSource::new_medium(index as u32));
            } else {
                self.remove_light(id);
            }
        }
    }

    /// Puts the sources in the order of their keys, then those without one, then the media. The random number that
    /// picks a light picks an index, so the order decides the noise of a picture.
    fn sort<'a>(&mut self, key: impl Fn(Entity) -> Option<&'a str>) {
        let keys: Vec<_> = self
            .index
            .ids
            .iter()
            .map(|id| match id.entity() {
                Some(entity) => match key(entity) {
                    Some(key) => (0, key, id.rank()),
                    None => (1, "", 0),
                },
                None => (2, "", id.rank()),
            })
            .collect();
        if keys.is_sorted() {
            return;
        }

        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by_key(|&index| keys[index]);
        let sorted: Vec<_> = order
            .into_iter()
            .map(|index| (self.index.ids[index], self.sources.get(index as u32)))
            .collect();
        for (index, (id, source)) in sorted.into_iter().enumerate() {
            self.index.ids[index] = id;
            if self.index.indices.insert(id, index as u32) != Some(index as u32) {
                self.index.changed.insert(id);
            }
            self.sources.grow_and_set(index as u32, source);
        }
    }

    /// Without a light, the first element says so. The next light to arrive takes index 0 and
    /// overwrites it.
    fn mark_empty_sources(&mut self) {
        if self.index.is_empty() {
            self.sources.grow_and_set(0, GpuLightSource::NONE);
        }
    }

    pub fn add_light(&mut self, id: LightSourceId, source: GpuLightSource) {
        let index = self.index.insert(id);
        self.sources.grow_and_set(index, source);
    }

    /// Removes a light, moving the last one down into the hole so the array stays gap-free.
    pub fn remove_light(&mut self, id: LightSourceId) {
        let Some((index, last)) = self.index.remove(id) else {
            return;
        };

        if index != last {
            let source = self.sources.get(last);
            self.sources.grow_and_set(index, source);
        }
    }

    /// Rolls the translation table over for a new frame.
    ///
    /// `previous_index` and `changed` only advance once the shader has read the table. The
    /// lighting node bails out while its pipelines compile, and the reservoirs keep the older ids
    /// across such a gap, so the next table has to translate from those instead. `has_consumers`
    /// is false when no view runs Solari lighting, where deferring forever would grow both
    /// without bound.
    pub fn begin_frame(&mut self, has_consumers: bool) {
        for index in core::mem::take(&mut self.nonidentity_translations) {
            self.previous_frame_id_translations
                .grow_and_set(index, index);
        }

        if !has_consumers || self.translations_consumed.swap(false, Ordering::Relaxed) {
            for id in core::mem::take(&mut self.index.changed) {
                match self.index.get(&id) {
                    Some(index) => self.previous_index.insert(id, index),
                    None => self.previous_index.remove(&id),
                };
            }
        }
    }

    /// Records that the lighting shader read this frame's translation table.
    pub fn note_translations_consumed(&self) {
        self.translations_consumed.store(true, Ordering::Relaxed);
    }

    /// Records where each light that moved or disappeared this frame ended up, so that reservoirs
    /// still carrying last frame's light ids can be remapped.
    fn write_light_id_translations(&mut self) {
        for id in &self.index.changed {
            // Lights that first appeared since the last read table have no previous id
            let Some(&previous) = self.previous_index.get(id) else {
                continue;
            };
            let current = self.index.get(id).unwrap_or(LIGHT_NOT_PRESENT_THIS_FRAME);

            if current != previous {
                self.previous_frame_id_translations
                    .grow_and_set(previous, current);
                self.nonidentity_translations.push(previous);
            }
        }

        // Every index the shader might read has to be backed by a real element
        let light_count = self.index.len() as u32;
        let translations = &mut self.previous_frame_id_translations;
        if translations.len() < light_count {
            let start = translations.len();
            translations.grow(light_count);
            for index in start..light_count {
                translations.set(index, index);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{RaytracingMedium, RaytracingMediumContent, RaytracingMediumShape};
    use bevy_color::Color;
    use bevy_transform::components::Transform;
    use core::mem::offset_of;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * b.abs().max(1.0)
    }

    #[test]
    fn local_light_layout_matches_the_shader() {
        assert_eq!(size_of::<GpuLocalLight>(), 80);
        assert_eq!(offset_of!(GpuLocalLight, position), 0);
        assert_eq!(offset_of!(GpuLocalLight, radius), 12);
        assert_eq!(offset_of!(GpuLocalLight, intensity), 16);
        assert_eq!(offset_of!(GpuLocalLight, inverse_square_range), 28);
        assert_eq!(offset_of!(GpuLocalLight, direction), 32);
        assert_eq!(offset_of!(GpuLocalLight, spot_scale), 44);
        assert_eq!(offset_of!(GpuLocalLight, half_x), 48);
        assert_eq!(offset_of!(GpuLocalLight, spot_offset), 60);
        assert_eq!(offset_of!(GpuLocalLight, half_y), 64);
        assert_eq!(offset_of!(GpuLocalLight, shadow_near), 76);
    }

    #[test]
    fn local_lights_carry_the_photometry_of_the_rasterizer() {
        // 50265.48 lm / 4 pi = 4000 cd, which is 1000 lx at 2 m.
        let point = GpuLocalLight::point(
            &PointLight {
                color: Color::linear_rgb(1.0, 0.5, 0.25),
                intensity: 50_265.48,
                range: 10.0,
                radius: 0.2,
                shadow_map_near_z: 0.1,
                ..Default::default()
            },
            &GlobalTransform::from(Transform::from_xyz(1.0, 2.0, 3.0)),
        );
        assert_eq!(point.position, Vec3::new(1.0, 2.0, 3.0));
        assert!((point.intensity - Vec3::new(4000.0, 2000.0, 1000.0)).length() < 0.01);
        assert!(close(point.inverse_square_range, 0.01));
        assert_eq!((point.spot_scale, point.spot_offset), (0.0, 1.0));
        assert_eq!((point.radius, point.shadow_near), (0.2, 0.1));
        assert!(!point.is_rect());

        // The cone is full at the inner angle and gone at the outer one.
        let (inner, outer) = (0.3_f32, 0.5_f32);
        let spot = GpuLocalLight::spot(
            &SpotLight {
                intensity: 50_265.48,
                inner_angle: inner,
                outer_angle: outer,
                ..Default::default()
            },
            &GlobalTransform::IDENTITY,
        );
        assert!((spot.intensity - Vec3::splat(4000.0)).length() < 0.01);
        assert_eq!(spot.direction, Vec3::NEG_Z);
        assert!((cos(inner) * spot.spot_scale + spot.spot_offset - 1.0).abs() < 1e-4);
        assert!((cos(outer) * spot.spot_scale + spot.spot_offset).abs() < 1e-4);

        // Scaled to 1 m x 1 m: 3141.593 lm / (1 m2 * pi) = 1000 cd/m2.
        let rect = GpuLocalLight::rect(
            &RectLight {
                intensity: 3_141.592_7,
                width: 0.5,
                height: 0.25,
                ..Default::default()
            },
            &GlobalTransform::from(Transform::from_scale(Vec3::new(2.0, 4.0, 1.0))),
        );
        assert!((rect.intensity - Vec3::splat(1000.0)).length() < 0.01);
        assert_eq!(rect.half_x, Vec3::new(0.5, 0.0, 0.0));
        assert_eq!(rect.half_y, Vec3::new(0.0, 0.5, 0.0));
        assert_eq!(rect.direction, Vec3::NEG_Z);
        assert!(rect.is_rect());
    }

    #[test]
    fn an_empty_scene_has_one_source_that_is_no_light() {
        let entity = Entity::PLACEHOLDER;
        let light = GpuLocalLight::point(&PointLight::default(), &GlobalTransform::IDENTITY);
        let mut lights = LightState::new();

        lights.update_local_lights(&[]);
        lights.mark_empty_sources();
        assert!(lights.index.is_empty());
        assert_eq!(lights.sources.get(0).kind, LIGHT_SOURCE_KIND_NONE);

        lights.update_local_lights(&[(entity, light)]);
        lights.mark_empty_sources();
        assert_eq!(lights.index.len(), 1);
        assert_eq!(lights.sources.get(0).kind, LIGHT_SOURCE_KIND_LOCAL_SPHERE);
        assert!(lights.local_lights.get(0) == light);

        lights.update_local_lights(&[]);
        lights.mark_empty_sources();
        assert!(lights.index.is_empty());
        assert_eq!(lights.sources.get(0).kind, LIGHT_SOURCE_KIND_NONE);
    }

    #[test]
    fn media_that_are_lights_stand_after_the_others_in_their_own_order() {
        let entity = Entity::from_raw_u32(1).expect("a valid index");
        let lamp = GpuLocalLight::point(&PointLight::default(), &GlobalTransform::IDENTITY);
        let medium = |sampled_as_light| {
            GpuMedium::new(
                &RaytracingMedium {
                    shape: RaytracingMediumShape::Sphere { radius: 1.0 },
                    content: RaytracingMediumContent::Even {
                        extinction: 0.0,
                        albedo: Vec3::ONE,
                        asymmetry: 0.0,
                        emission: Vec3::ONE,
                    },
                    sampled_as_light,
                },
                &GlobalTransform::IDENTITY,
            )
        };
        let mut lights = LightState::new();
        let mut sources = |local: &[(Entity, GpuLocalLight)], media: &[GpuMedium]| {
            lights.update_local_lights(local);
            lights.update_media(media);
            lights.sort(|_| None);
            lights.mark_empty_sources();
            (0..lights.index.len().max(1) as u32)
                .map(|index| {
                    let source = lights.sources.get(index);
                    (source.kind, source.id)
                })
                .collect::<Vec<_>>()
        };

        let media = [medium(true), medium(false), medium(true)];
        assert_eq!(
            sources(&[], &media),
            [(LIGHT_SOURCE_KIND_MEDIUM, 0), (LIGHT_SOURCE_KIND_MEDIUM, 2)]
        );
        assert_eq!(
            sources(&[(entity, lamp)], &media),
            [
                (LIGHT_SOURCE_KIND_LOCAL_SPHERE, 0),
                (LIGHT_SOURCE_KIND_MEDIUM, 0),
                (LIGHT_SOURCE_KIND_MEDIUM, 2)
            ]
        );
        assert_eq!(sources(&[], &media[1..2]), [(LIGHT_SOURCE_KIND_NONE, 0)]);
    }

    #[test]
    fn sources_stand_in_the_order_of_their_keys() {
        let [a, b, c, unnamed] =
            [1, 2, 3, 4].map(|index| Entity::from_raw_u32(index).expect("a valid index"));
        let key = |entity: Entity| {
            [(a, "/World/a"), (b, "/World/b"), (c, "/World/c")]
                .into_iter()
                .find_map(|(known, key)| (known == entity).then_some(key))
        };
        let light = |intensity: f32| {
            GpuLocalLight::point(
                &PointLight {
                    intensity,
                    ..Default::default()
                },
                &GlobalTransform::IDENTITY,
            )
        };
        let expected = [a, b, c, unnamed].map(LightSourceId::Local);

        for arrival in [[c, unnamed, a, b], [unnamed, b, c, a]] {
            let mut lights = LightState::new();
            let local: Vec<_> = arrival
                .iter()
                .enumerate()
                .map(|(index, &entity)| (entity, light(index as f32 + 1.0)))
                .collect();
            lights.update_local_lights(&local);
            lights.sort(key);
            assert!(lights.index.ids == expected);

            // Every source still leads to the light of its entity
            for (index, id) in expected.iter().enumerate() {
                assert_eq!(lights.index.get(id), Some(index as u32));
                let slot = lights.sources.get(index as u32).id;
                let (_, light) = local
                    .iter()
                    .find(|(entity, _)| Some(*entity) == id.entity())
                    .unwrap();
                assert!(lights.local_lights.get(slot) == *light);
            }
        }
    }

    #[test]
    fn light_index_keeps_sources_on_the_same_entity_independent() {
        let entity = Entity::PLACEHOLDER;
        let emissive = LightSourceId::EmissiveMesh(entity);
        let directional = LightSourceId::Directional(entity);
        let mut lights = LightIndex::default();

        assert_eq!(lights.insert(emissive), 0);
        assert_eq!(lights.insert(directional), 1);
        assert_eq!(lights.insert(emissive), 0);
        assert_eq!(lights.len(), 2);

        assert_eq!(lights.remove(emissive), Some((0, 1)));
        assert_eq!(lights.get(&emissive), None);
        assert_eq!(lights.get(&directional), Some(0));
        assert_eq!(lights.len(), 1);

        assert_eq!(lights.remove(directional), Some((0, 0)));
        assert!(lights.is_empty());
    }
}
