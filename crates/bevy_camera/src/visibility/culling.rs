//! A compact copy of the inputs of CPU culling, kept from frame to frame.
//!
//! Every view tests the same objects: a camera, each cascade of a sun and each
//! face of a lamp. A [`CullingTable`] holds what these tests read in one sorted
//! array, and a system updates only the objects that changed. A view keeps the
//! result of its tests in a [`CullingFaces`], so while the view rests it tests
//! only the objects that changed, and otherwise it reads the array in order.

use bevy_ecs::entity::{Entity, EntityHashMap};
use bevy_math::{Affine3A, DVec4, Mat4, Vec4};
use bevy_tasks::{ComputeTaskPool, ParallelSliceMut};
use bevy_transform::components::GlobalTransform;
use smallvec::SmallVec;

use super::{InheritedVisibility, RenderLayers};
use crate::primitives::{Aabb, Frustum, Sphere};

/// The bounds of an object in the world.
#[derive(Clone, Copy, PartialEq)]
pub struct CullingBounds {
    pub aabb: Aabb,
    pub world_from_local: Affine3A,
    /// The sphere of the frustum test of a camera.
    pub sphere: Sphere,
    /// The radius of a sphere around the center of [`Self::sphere`] that
    /// encloses the box also under shear. It includes a margin for rounding.
    pub enclosing_radius: f32,
}

impl CullingBounds {
    /// Whether these are the bounds of `aabb` at `transform`.
    #[inline]
    pub fn is_of(&self, aabb: &Aabb, transform: &GlobalTransform) -> bool {
        self.world_from_local == transform.affine() && self.aabb == *aabb
    }

    pub fn new(aabb: &Aabb, transform: &GlobalTransform) -> Self {
        let world_from_local = transform.affine();
        let axes = world_from_local.matrix3;
        let half = aabb.half_extents.abs();
        let extents =
            axes.x_axis.abs() * half.x + axes.y_axis.abs() * half.y + axes.z_axis.abs() * half.z;
        Self {
            aabb: *aabb,
            world_from_local,
            sphere: Sphere {
                center: world_from_local.transform_point3a(aabb.center),
                radius: transform.radius_vec3a(aabb.half_extents),
            },
            enclosing_radius: extents.length() * 1.0001,
        }
    }
}

/// Where an object may be: a center and the radius of an enclosing sphere. The
/// radius is infinite for an object without bounds, and negative infinite for a
/// hidden one. Most objects fail a test of this small value, so the views look
/// at the whole object only near it.
#[derive(Clone, Copy)]
pub struct Whereabouts(Vec4);

impl Whereabouts {
    fn of<T>(object: &CullingObject<T>) -> Self {
        if !object.inherited {
            return Self(Vec4::new(0.0, 0.0, 0.0, f32::NEG_INFINITY));
        }
        let sphere = match (&object.bounds, &object.sphere) {
            _ if object.no_frustum => None,
            (Some(bounds), _) => Some(bounds.sphere.center.extend(bounds.enclosing_radius)),
            (None, Some(sphere)) => Some(sphere.center.extend(sphere.radius.abs() * 1.0001)),
            (None, None) => None,
        };
        match sphere {
            Some(sphere) if sphere.is_finite() => {
                // Far from the origin the sums of a test are less exact.
                let rounding = sphere.truncate().abs().element_sum() * ROUNDING;
                Self(sphere.truncate().extend(sphere.w + rounding))
            }
            _ => Self(Vec4::new(0.0, 0.0, 0.0, f32::INFINITY)),
        }
    }

    /// Whether the object is in the ball `sphere`.
    #[inline]
    pub fn in_ball(self, sphere: &Sphere) -> Place {
        let reach = (sphere.radius + self.0.w) * 1.0001;
        let distance_squared = (self.0.truncate() - sphere.center.to_vec3()).length_squared();
        Place {
            maybe: reach >= 0.0 && distance_squared <= reach * reach,
            surely: self.0.w >= 0.0 && distance_squared <= sphere.radius * sphere.radius * 0.999,
        }
    }
}

/// What the quick test of an object against a space found.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Place {
    /// `false` only when the object is surely outside.
    pub maybe: bool,
    /// `true` only when the center of the object is surely inside.
    pub surely: bool,
}

impl Place {
    #[inline]
    pub fn and(self, other: Self) -> Self {
        Self {
            maybe: self.maybe && other.maybe,
            surely: self.surely && other.surely,
        }
    }
}

/// The quick test against the faces of a view, a bit per face.
#[derive(Clone, Copy, Default)]
pub struct Near {
    /// The faces that the object may reach.
    pub maybe: u8,
    /// The faces that the center of the object is in.
    pub surely: u8,
}

impl Near {
    #[inline]
    pub fn of_faces(places: impl Iterator<Item = Place>) -> Self {
        let mut near = Self::default();
        for (face, place) in places.enumerate().take(CullingFaces::MAX) {
            near.maybe |= u8::from(place.maybe) << face;
            near.surely |= u8::from(place.surely) << face;
        }
        near
    }

    /// Decides about `face`, with the full test where this one could not.
    #[inline]
    pub fn decide(self, face: usize, test: impl FnOnce() -> bool) -> u8 {
        let bit = 1 << face;
        let reached = self.surely & bit != 0 || (self.maybe & bit != 0 && test());
        u8::from(reached) << face
    }
}

/// How far the sums of a test may be off, for terms of size one.
const ROUNDING: f32 = 128.0 * f32::EPSILON;

/// A space between planes, tested four planes at a time.
#[derive(Clone)]
pub struct Planes {
    /// The transposed planes, whose normals have the length one.
    groups: SmallVec<[Mat4; 4]>,
    farthest: f32,
}

impl Planes {
    pub fn new(planes: impl Iterator<Item = Vec4>) -> Self {
        let mut groups = SmallVec::new();
        let mut group = [Vec4::ZERO; 4];
        let (mut count, mut farthest) = (0, 0.0_f32);
        // No object is behind a plane that is not a number, such as the far
        // plane of a frustum without an end.
        for plane in planes.filter(|plane| plane.is_finite()) {
            farthest = farthest.max(plane.w.abs());
            group[count % 4] = plane.with_w(plane.w + plane.w.abs() * ROUNDING);
            count += 1;
            if count % 4 == 0 {
                groups.push(Mat4::from_cols_array_2d(&group.map(Into::into)).transpose());
            }
        }
        if count % 4 != 0 {
            group[count % 4..].fill(Vec4::W * f32::MAX);
            groups.push(Mat4::from_cols_array_2d(&group.map(Into::into)).transpose());
        }
        Self { groups, farthest }
    }

    /// The planes of a frustum with the given indices.
    pub fn of_frustum(frustum: &Frustum, planes: &[usize]) -> Self {
        Self::new(
            planes
                .iter()
                .map(|plane| frustum.half_spaces[*plane].normal_d()),
        )
    }

    /// Whether `whereabouts` is inside of all planes.
    #[inline]
    pub fn hold(&self, whereabouts: Whereabouts) -> Place {
        let radius = whereabouts.0.w;
        if radius == f32::NEG_INFINITY {
            return Place {
                maybe: false,
                surely: false,
            };
        }
        let center = whereabouts.0.truncate().extend(1.0);
        let rounding = (center.abs().element_sum() + self.farthest) * (2.0 * ROUNDING);
        let mut surely = true;
        for group in &self.groups {
            let distances = *group * center;
            if (distances + radius).cmple(Vec4::ZERO).any() {
                return Place {
                    maybe: false,
                    surely: false,
                };
            }
            surely &= distances.cmpgt(Vec4::splat(rounding)).all();
        }
        Place {
            maybe: true,
            surely,
        }
    }
}

/// The two planes between which `row`, a row of a matrix from the world to
/// other coordinates, gives a value from `min` to `max`.
pub fn planes_between(row: DVec4, min: f64, max: f64) -> [Vec4; 2] {
    let plane =
        |row: DVec4, limit: f64| ((row - DVec4::W * limit) / row.truncate().length()).as_vec4();
    [plane(row, min), plane(-row, -max)]
}

/// What culling reads of one object. `T` is the part of one kind of view.
#[derive(Clone, PartialEq)]
pub struct CullingObject<T> {
    pub entity: Entity,
    pub inherited: bool,
    /// The object has a [`VisibilityRange`](super::VisibilityRange), whose
    /// result changes with the views. Such an object counts as changed in
    /// every frame.
    pub has_range: bool,
    pub no_frustum: bool,
    pub layers: RenderLayers,
    pub bounds: Option<CullingBounds>,
    /// The [`Sphere`] component of an object without a box.
    pub sphere: Option<Sphere>,
    pub data: T,
}

impl<T> CullingObject<T> {
    pub fn new(
        entity: Entity,
        inherited: &InheritedVisibility,
        layers: Option<&RenderLayers>,
        bounds: Option<CullingBounds>,
        sphere: Option<Sphere>,
        has_range: bool,
        no_frustum: bool,
        data: T,
    ) -> Self {
        Self {
            entity,
            inherited: inherited.get(),
            has_range,
            no_frustum,
            layers: layers.cloned().unwrap_or_default(),
            bounds,
            sphere,
            data,
        }
    }

    /// Whether everything but the bounds and the data is as given.
    #[inline]
    pub fn has_same_flags(
        &self,
        inherited: &InheritedVisibility,
        layers: Option<&RenderLayers>,
        has_range: bool,
        no_frustum: bool,
    ) -> bool {
        self.inherited == inherited.get()
            && self.has_range == has_range
            && self.no_frustum == no_frustum
            && self.layers == *layers.unwrap_or_default()
    }
}

/// The objects of CPU culling, sorted by entity. The position of an object in
/// [`Self::objects`] is its slot.
pub struct CullingTable<T> {
    objects: Vec<CullingObject<T>>,
    /// The whereabouts of each of the objects.
    whereabouts: Vec<Whereabouts>,
    slots: EntityHashMap<u32>,
    changed: Vec<u32>,
    added: Vec<CullingObject<T>>,
    removed: Vec<u32>,
    left: Vec<Entity>,
    revision: u64,
    moved_slots: bool,
    data_changed: bool,
}

impl<T> Default for CullingTable<T> {
    fn default() -> Self {
        Self {
            objects: Vec::new(),
            whereabouts: Vec::new(),
            slots: EntityHashMap::default(),
            changed: Vec::new(),
            added: Vec::new(),
            removed: Vec::new(),
            left: Vec::new(),
            revision: 0,
            moved_slots: false,
            data_changed: false,
        }
    }
}

impl<T: PartialEq> CullingTable<T> {
    /// Starts the update of a frame.
    pub fn begin(&mut self) {
        self.revision += 1;
        self.changed.clear();
        self.left.clear();
        self.moved_slots = false;
        self.data_changed = false;
    }

    /// Adds or updates an object. `is_current` tells whether the object that
    /// the table has is what `object` returns.
    pub fn set(
        &mut self,
        entity: Entity,
        is_current: impl FnOnce(&CullingObject<T>) -> bool,
        object: impl FnOnce() -> CullingObject<T>,
    ) {
        let Some(&slot) = self.slots.get(&entity) else {
            self.added.push(object());
            return;
        };
        let old = &mut self.objects[slot as usize];
        if !is_current(old) {
            let object = object();
            self.whereabouts[slot as usize] = Whereabouts::of(&object);
            self.data_changed |= old.data != object.data;
            *old = object;
        } else if !old.has_range {
            return;
        }
        self.changed.push(slot);
    }

    /// Removes an object, if the table has it.
    pub fn remove(&mut self, entity: Entity) {
        self.removed.extend(self.slots.get(&entity));
    }

    /// Ends the update of a frame. Objects that came or went move the slots of
    /// others, so every view then tests all objects once.
    pub fn finish(&mut self) {
        if self.added.is_empty() && self.removed.is_empty() {
            return;
        }
        if !self.removed.is_empty() {
            self.removed.sort_unstable();
            let mut slot = 0;
            let mut removed = self.removed.drain(..).peekable();
            let left = &mut self.left;
            self.objects.retain(|object| {
                let mut keep = true;
                while removed.next_if_eq(&slot).is_some() {
                    keep = false;
                }
                if !keep {
                    left.push(object.entity);
                }
                slot += 1;
                keep
            });
        }
        self.objects.append(&mut self.added);
        // The old objects are one sorted run, which this sort merges.
        self.objects.sort_by_key(|object| object.entity);
        self.objects.dedup_by_key(|object| object.entity);
        self.slots.clear();
        self.slots.extend(
            self.objects
                .iter()
                .enumerate()
                .map(|(slot, object)| (object.entity, slot as u32)),
        );
        self.whereabouts.clear();
        self.whereabouts
            .extend(self.objects.iter().map(Whereabouts::of));
        self.changed.clear();
        self.moved_slots = true;
    }
}

impl<T> CullingTable<T> {
    pub fn objects(&self) -> &[CullingObject<T>] {
        &self.objects
    }

    /// The slot of an object.
    pub fn slot(&self, entity: Entity) -> Option<usize> {
        self.slots.get(&entity).map(|slot| *slot as usize)
    }

    /// The objects that left the table in this frame.
    pub fn left(&self) -> &[Entity] {
        &self.left
    }

    /// Whether objects have other slots than in the last frame.
    pub fn moved_slots(&self) -> bool {
        self.moved_slots
    }

    /// Whether [`CullingObject::data`] of an object that stayed changed in
    /// this frame.
    pub fn data_changed(&self) -> bool {
        self.data_changed
    }
}

/// The faces of one view that each object of a [`CullingTable`] reaches, a bit
/// per face.
#[derive(Default)]
pub struct CullingFaces {
    faces: Vec<u8>,
    seen: u64,
}

impl CullingFaces {
    /// The most faces of one view.
    pub const MAX: usize = u8::BITS as usize;

    /// Brings the faces up to date and returns those whose objects may differ
    /// from before.
    ///
    /// `rests` tells that everything `test` reads besides the objects is as it
    /// was at the last call. `objects_per_task` is how many tests are worth a
    /// task of their own. `near` is a quick test, and `test` gets its result for
    /// the objects that may reach a face.
    pub fn update<T: Sync>(
        &mut self,
        table: &CullingTable<T>,
        rests: bool,
        objects_per_task: usize,
        near: impl Fn(Whereabouts) -> Near + Sync,
        test: impl Fn(&CullingObject<T>, Near) -> u8 + Sync,
    ) -> u8 {
        let objects = &table.objects[..];
        let same_slots =
            self.seen == table.revision || (self.seen + 1 == table.revision && !table.moved_slots);
        self.seen = table.revision;
        let same_slots = same_slots && self.faces.len() == objects.len();
        if same_slots && rests {
            return table.changed.iter().fold(0, |difference, &slot| {
                let near = near(table.whereabouts[slot as usize]);
                let faces = if near.maybe == 0 {
                    0
                } else {
                    test(&objects[slot as usize], near)
                };
                let old = core::mem::replace(&mut self.faces[slot as usize], faces);
                difference | (old ^ faces)
            });
        }
        if !same_slots {
            self.faces.clear();
            self.faces.resize(objects.len(), 0);
        }
        let fill = |first: usize, faces: &mut [u8]| {
            let mut difference = 0;
            let whereabouts = &table.whereabouts[first..][..faces.len()];
            for (index, (faces, place)) in faces.iter_mut().zip(whereabouts).enumerate() {
                let near = near(*place);
                let new = if near.maybe == 0 {
                    0
                } else {
                    test(&objects[first + index], near)
                };
                difference |= *faces ^ new;
                *faces = new;
            }
            difference
        };
        let tasks = objects.len() / objects_per_task.max(1);
        let difference = match ComputeTaskPool::try_get() {
            Some(pool) if tasks > 1 => {
                let size = objects.len().div_ceil(tasks.min(pool.thread_num()));
                self.faces
                    .par_chunk_map_mut(pool, size, |index, faces| fill(index * size, faces))
                    .into_iter()
                    .fold(0, |all, part| all | part)
            }
            _ => fill(0, &mut self.faces),
        };
        if same_slots {
            difference
        } else {
            u8::MAX
        }
    }

    /// The faces of each object, by slot.
    pub fn faces(&self) -> &[u8] {
        &self.faces
    }

    /// The objects that reach one of the faces of `mask`, in order.
    pub fn select<'a, T>(
        &'a self,
        table: &'a CullingTable<T>,
        mask: u8,
    ) -> impl Iterator<Item = &'a CullingObject<T>> + Clone {
        self.faces
            .iter()
            .zip(&table.objects)
            .filter_map(move |(faces, object)| (faces & mask != 0).then_some(object))
    }
}
