//! Sizes the shadow maps of spot lights and places them in shared texture layers.
//!
//! Each map is a square tile whose side is a power of two. A tile is as large as the
//! views need: no texel of it covers more than a pixel on any lit point that a view
//! can see. Lights that are far from every view, or out of sight, get small tiles.
//!
//! The layers that hold the tiles follow the cascades of directional lights in the
//! same texture array. The place of a tile depends only on the sizes of all tiles and
//! on the order of the lights, never on what was there before.

use bevy_camera::primitives::{Frustum, Sphere};
use bevy_ecs::prelude::*;
use bevy_log::warn_once;
use bevy_math::{ops, Mat4, UVec2, Vec3, Vec3A};
use bevy_render::{
    sync_world::{MainEntity, MainEntityHashMap},
    view::ExtractedView,
};
use bevy_shape::ViewFrustum;

use super::light::ExtractedPointLight;

/// How the shadow maps of spot lights are sized.
///
/// A map is never larger than [`DirectionalLightShadowMap::size`], because the maps lie
/// in layers of that texture.
///
/// [`DirectionalLightShadowMap::size`]: bevy_light::DirectionalLightShadowMap::size
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct SpotLightShadowMaps {
    /// The side of the smallest map, in texels. A power of two.
    pub smallest: u32,
    /// A map shrinks only once this many times the texels that the views need would
    /// fit in the smaller size, so that it doesn't change back and forth. With 1, the
    /// sizes depend on nothing but the current frame.
    pub reluctance: f32,
    /// The most texture layers that the maps may fill. If they need more, the largest
    /// ones are halved.
    pub most_layers: u32,
    /// Whether a map in which something moves is drawn on top of a copy that holds
    /// only the casters at rest.
    pub copy_resting_casters: bool,
}

impl Default for SpotLightShadowMaps {
    fn default() -> Self {
        Self {
            smallest: 512,
            reluctance: 1.25,
            most_layers: 8,
            copy_resting_casters: true,
        }
    }
}

/// The texels on each side of a tile that lie outside the cone of the light.
///
/// The filters read up to three texels beside a point, and must not reach into the
/// tile of another light. The casters that reach over the edge of the cone are drawn
/// there too. Those beyond it are missing, which shows only where the light ends.
pub(crate) const TILE_BORDER: u32 = 4;

/// The side of a tile is at least the side of a layer divided by this.
const SMALLEST_PART: u32 = 32;

/// The place of a shadow map in the layers for spot lights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ShadowTile {
    /// The number of the layer among those for spot lights.
    pub(crate) page: u32,
    pub(crate) origin: UVec2,
    pub(crate) size: u32,
}

impl ShadowTile {
    /// The number of texels across the cone of the light.
    pub(crate) fn texels_across_cone(&self) -> f32 {
        (self.size - 2 * TILE_BORDER) as f32
    }

    /// Tells the shaders where the tile is. `spot_shadow_tile` in
    /// `shadow_sampling.wesl` reads this: the array layer in 8 bits, how often the side
    /// of a layer was halved in 3 bits, and the origin in 5 bits for each axis.
    pub(crate) fn bits(&self, page_size: u32, first_layer: u32) -> u32 {
        let origin = self.origin * SMALLEST_PART / page_size;
        (first_layer + self.page)
            | (page_size / self.size).ilog2() << 8
            | origin.x << 11
            | origin.y << 16
    }

    /// Widens a projection that fits the cone, so that the tile has its border.
    pub(crate) fn widen(&self, clip_from_view: Mat4) -> Mat4 {
        let scale = self.texels_across_cone() / self.size as f32;
        Mat4::from_scale(Vec3::new(scale, scale, 1.0)) * clip_from_view
    }
}

/// The cone of a spot light.
pub(crate) struct LightCone {
    pub(crate) apex: Vec3,
    /// A unit vector.
    pub(crate) forward: Vec3,
    /// The angle between `forward` and the edge.
    pub(crate) angle: f32,
    pub(crate) range: f32,
}

/// What decides how fine a view shows a shadow.
pub(crate) struct ShadowViewer {
    position: Vec3,
    frustum: Frustum,
    /// The size of a pixel is `pixel.x + pixel.y * distance`.
    pixel: (f32, f32),
}

impl ShadowViewer {
    pub(crate) fn new(view: &ExtractedView) -> Self {
        let clip_from_view = view.clip_from_view;
        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| clip_from_view * view.world_from_view.to_matrix().inverse());
        let half_height = 0.5 * view.viewport.w.max(1) as f32 * clip_from_view.y_axis.y.abs();
        let pixel = if clip_from_view.w_axis.w == 1.0 {
            (1.0 / half_height, 0.0)
        } else {
            // A pixel in the corner covers a smaller angle than one in the middle.
            let corner = Vec3::new(
                1.0 / clip_from_view.x_axis.x,
                1.0 / clip_from_view.y_axis.y,
                1.0,
            );
            (0.0, 1.0 / (half_height * corner.length()))
        };
        Self {
            position: view.world_from_view.translation(),
            frustum: Frustum(ViewFrustum::from_clip_from_world(&clip_from_world)),
            pixel,
        }
    }

    /// The number of texels that a shadow map needs across the cone, so that no texel
    /// is larger than a pixel of this view on any point in the cone. Zero if the view
    /// doesn't see the cone, and infinite if the view is in it.
    pub(crate) fn texels_needed(&self, cone: &LightCone) -> f32 {
        if !self.frustum.intersects_sphere(&bounds(cone), false) {
            return 0.0;
        }
        let across = 2.0 * ops::tan(cone.angle);
        let (pixel, pixel_per_distance) = self.pixel;
        if pixel > 0.0 {
            return across * cone.range / pixel;
        }
        across * nearness(cone, self.position) / pixel_per_distance
    }
}

/// The largest ratio, over all points of a cone, between the distance of the point to
/// the light and its distance to `eye`.
///
/// A texel is as wide as the depth of the point asks for, which is the distance times a
/// cosine. Leaving that out never gives too few texels.
fn nearness(cone: &LightCone, eye: Vec3) -> f32 {
    let to_eye = eye - cone.apex;
    let distance = to_eye.length();
    if distance <= f32::EPSILON * cone.range {
        return f32::INFINITY;
    }
    let off_axis = ops::acos((to_eye.dot(cone.forward) / distance).clamp(-1.0, 1.0));
    // The nearest direction in the cone lies in the plane of the axis and the eye.
    let cos_beside = ops::cos((off_axis - cone.angle).max(0.0));
    // For a point at the distance `t` from the apex in that direction, with `x` for
    // `distance / t`, the square of the wanted ratio is `1 / (x² - 2 x cos_beside + 1)`.
    // The range bounds `x` from below.
    let x = cos_beside.max(distance / cone.range);
    let square = x * x - 2.0 * x * cos_beside + 1.0;
    1.0 / ops::sqrt(square.max(0.0))
}

fn bounds(cone: &LightCone) -> Sphere {
    let (sin, cos) = ops::sin_cos(cone.angle);
    let (along, radius) = if cone.angle <= core::f32::consts::FRAC_PI_4 {
        (0.5 * cone.range / cos, 0.5 * cone.range / cos)
    } else {
        (cone.range * cos, cone.range * sin)
    };
    Sphere {
        center: Vec3A::from(cone.apex + cone.forward * along),
        radius,
    }
}

impl SpotLightShadowMaps {
    fn smallest(&self, page_size: u32) -> u32 {
        self.smallest
            .next_power_of_two()
            .max(page_size / SMALLEST_PART)
            .min(page_size)
    }

    /// The side of a map, given the texels that the views need across the cone, the
    /// largest allowed size and the size in the previous frame.
    pub(crate) fn size(&self, needed: f32, largest: u32, previous: Option<u32>) -> u32 {
        let fit = |needed: f32| {
            let smallest = self.smallest(largest);
            let texels = needed.ceil() + (2 * TILE_BORDER) as f32;
            // A comparison with a value that isn't a number gives the largest size.
            if texels <= largest as f32 {
                (texels as u32).next_power_of_two().clamp(smallest, largest)
            } else {
                largest
            }
        };
        let size = fit(needed);
        match previous {
            Some(previous) => size.max(previous.min(fit(needed * self.reluctance.max(1.0)))),
            None => size,
        }
    }
}

/// The sizes and places of all maps, and what the next frame needs to know of them.
#[derive(Default)]
pub struct SpotShadowLayout {
    sizes: MainEntityHashMap<u32>,
    pages: u32,
    /// The number of frames in a row in which fewer pages would have been enough.
    frames_with_spare_pages: u32,
}

impl SpotShadowLayout {
    /// The number of frames after which layers that aren't needed are given back.
    /// This allocates the whole texture array again.
    const SPARE_FRAMES: u32 = 120;

    /// Finds a tile for each light. Lights beyond the end of the result get none.
    pub(crate) fn update<'a>(
        &mut self,
        maps: &SpotLightShadowMaps,
        lights: impl Iterator<Item = (MainEntity, &'a ExtractedPointLight)>,
        viewers: &[ShadowViewer],
        page_size: u32,
        free_layers: u32,
    ) -> Vec<ShadowTile> {
        let (entities, mut sizes): (Vec<_>, Vec<_>) = lights
            .map(|(entity, light)| {
                let cone = LightCone {
                    apex: light.transform.translation(),
                    forward: light.transform.forward().into(),
                    angle: light.spot_light_angles.map_or(0.0, |(_, outer)| outer),
                    range: light.range,
                };
                let needed = viewers
                    .iter()
                    .map(|viewer| viewer.texels_needed(&cone))
                    .fold(0.0, f32::max);
                let previous = self.sizes.get(&entity).copied();
                (entity, maps.size(needed, page_size, previous))
            })
            .unzip();
        self.sizes = entities.into_iter().zip(sizes.iter().copied()).collect();

        let most = maps.most_layers.min(free_layers);
        if most == 0 {
            sizes.clear();
        }
        let smallest = maps.smallest(page_size);
        while !fit_in_pages(&mut sizes, page_size, most, smallest) {
            sizes.pop();
            warn_once!("There is no room for the shadow maps of all spot lights");
        }

        let tiles = place_tiles(&sizes, page_size);
        let pages = tiles.iter().map(|tile| tile.page + 1).max().unwrap_or(0);
        if pages < self.pages && self.pages <= most {
            self.frames_with_spare_pages += 1;
        } else {
            self.frames_with_spare_pages = 0;
        }
        if pages > self.pages
            || self.pages > most
            || self.frames_with_spare_pages > Self::SPARE_FRAMES
        {
            self.pages = pages;
            self.frames_with_spare_pages = 0;
        }
        tiles
    }

    /// The number of texture layers to allocate for the tiles.
    pub(crate) fn pages(&self) -> u32 {
        self.pages
    }
}

/// Halves the largest maps until all fit in `pages` layers of `page_size` texels.
/// Returns false if even the smallest maps don't.
pub(crate) fn fit_in_pages(sizes: &mut [u32], page_size: u32, pages: u32, smallest: u32) -> bool {
    let area = |size: u32| u64::from(size) * u64::from(size);
    let room = area(page_size) * u64::from(pages);
    let mut used: u64 = sizes.iter().map(|size| area(*size)).sum();
    while used > room {
        // Of equal maps, the last one is halved first.
        let Some(largest) = sizes.iter_mut().max_by_key(|size| **size) else {
            return true;
        };
        if *largest <= smallest.max(4 * TILE_BORDER) {
            return false;
        }
        used -= area(*largest);
        *largest /= 2;
        used += area(*largest);
    }
    true
}

/// Places square tiles, whose sides are powers of two up to `page_size`.
pub(crate) fn place_tiles(sizes: &[u32], page_size: u32) -> Vec<ShadowTile> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|index| core::cmp::Reverse(sizes[*index]));
    let mut tiles = vec![
        ShadowTile {
            page: 0,
            origin: UVec2::ZERO,
            size: 0,
        };
        sizes.len()
    ];
    // Along a Z-order curve, tiles of falling size fill the pages without a gap.
    let page_area = u64::from(page_size) * u64::from(page_size);
    let mut position = 0u64;
    for index in order {
        let size = sizes[index];
        let in_page = position % page_area;
        tiles[index] = ShadowTile {
            page: (position / page_area) as u32,
            origin: UVec2::new(even_bits(in_page), even_bits(in_page >> 1)),
            size,
        };
        position += u64::from(size) * u64::from(size);
    }
    tiles
}

/// Gathers every second bit.
fn even_bits(value: u64) -> u32 {
    (0..32).fold(0, |bits, bit| {
        bits | (((value >> (2 * bit)) & 1) as u32) << bit
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cone(range: f32) -> LightCone {
        LightCone {
            apex: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            angle: 0.5,
            range,
        }
    }

    /// The same ratio by trying many points.
    fn nearness_by_search(cone: &LightCone, eye: Vec3) -> f32 {
        let mut best = 0.0f32;
        for angle in 0..=100 {
            let angle = cone.angle * angle as f32 / 100.0;
            for around in 0..64 {
                let around = core::f32::consts::TAU * around as f32 / 64.0;
                let (sin, cos) = ops::sin_cos(angle);
                let direction = Vec3::new(sin * ops::cos(around), sin * ops::sin(around), -cos);
                for step in 1..=400 {
                    let t = cone.range * step as f32 / 400.0;
                    best = best.max(t / (direction * t).distance(eye));
                }
            }
        }
        best
    }

    #[test]
    fn the_nearest_lit_point_decides_how_fine_a_map_is() {
        let cone = cone(20.0);
        for eye in [
            Vec3::new(0.0, 0.0, 8.0),
            Vec3::new(12.0, 0.0, -3.0),
            Vec3::new(0.0, 30.0, -10.0),
            Vec3::new(4.0, 5.0, -60.0),
            Vec3::new(0.0, 0.0, -45.0),
        ] {
            let exact = nearness(&cone, eye);
            let found = nearness_by_search(&cone, eye);
            assert!(found <= exact * 1.0001, "{eye}: {found} of {exact}");
            assert!(found >= exact * 0.98, "{eye}: {found} of {exact}");
        }
        assert!(nearness(&cone, Vec3::new(1.0, 0.0, -10.0)) > 1.0e3);
        assert_eq!(nearness(&cone, Vec3::ZERO), f32::INFINITY);
    }

    #[test]
    fn a_map_grows_at_once_and_shrinks_with_reluctance() {
        let maps = SpotLightShadowMaps::default();
        assert_eq!(maps.size(0.0, 4096, None), 512);
        assert_eq!(maps.size(f32::INFINITY, 4096, Some(512)), 4096);
        assert_eq!(maps.size(1016.0, 4096, None), 1024);
        assert_eq!(maps.size(1017.0, 4096, None), 2048, "the border counts");
        assert_eq!(maps.size(900.0, 4096, Some(2048)), 2048);
        assert_eq!(maps.size(800.0, 4096, Some(2048)), 1024);
        assert_eq!(maps.size(900.0, 4096, Some(1024)), 1024);
        let exact = SpotLightShadowMaps {
            reluctance: 1.0,
            ..maps
        };
        assert_eq!(exact.size(900.0, 4096, Some(2048)), 1024);
        assert_eq!(maps.size(3000.0, 256, None), 256, "small pages");
    }

    #[test]
    fn tiles_lie_side_by_side_whatever_their_sizes() {
        let sizes = [512, 4096, 1024, 512, 2048, 512, 2048, 1024, 2048];
        let tiles = place_tiles(&sizes, 4096);
        assert_eq!(tiles, place_tiles(&sizes, 4096));
        for (index, tile) in tiles.iter().enumerate() {
            assert_eq!(tile.size, sizes[index]);
            assert!((tile.origin + tile.size).cmple(UVec2::splat(4096)).all());
            for other in &tiles[..index] {
                let apart = tile.page != other.page
                    || (tile.origin + tile.size).cmple(other.origin).any()
                    || (other.origin + other.size).cmple(tile.origin).any();
                assert!(apart, "{tile:?} {other:?}");
            }
        }
        assert_eq!(tiles.iter().map(|tile| tile.page).max(), Some(1));
    }

    #[test]
    fn the_largest_maps_give_way_when_there_is_no_room() {
        let mut sizes = [4096, 512, 4096, 4096];
        assert!(fit_in_pages(&mut sizes, 4096, 3, 512));
        assert_eq!(sizes, [4096, 512, 4096, 2048]);
        let mut sizes = [512; 5];
        assert!(!fit_in_pages(&mut sizes, 1024, 1, 512));
        assert!(!fit_in_pages(&mut [512], 1024, 0, 512));
        assert!(fit_in_pages(&mut [], 1024, 0, 512));
    }

    #[test]
    fn shaders_find_the_cone_inside_the_border() {
        let tile = ShadowTile {
            page: 1,
            origin: UVec2::new(1024, 512),
            size: 512,
        };
        let bits = tile.bits(4096, 4);
        assert_eq!(bits & 0xff, 5);
        assert_eq!(4096 >> ((bits >> 8) & 0x7), tile.size);
        let origin = UVec2::new((bits >> 11) & 0x1f, bits >> 16) * 4096 / 32;
        assert_eq!(origin, tile.origin);
        let clip = tile.widen(bevy_light::spot_light_clip_from_view(0.5, 0.1));
        // A point on the edge of the cone.
        let edge = clip.project_point3(Vec3::new(3.0 * ops::tan(0.5), 0.0, -3.0));
        let drawn = (0.5 * edge.x + 0.5) * 512.0;
        assert!((drawn - (512 - TILE_BORDER) as f32).abs() < 1.0e-2);
    }
}
