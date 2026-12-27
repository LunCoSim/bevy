use crate::scene::{
    RaytracingMedium, RaytracingMediumContent, RaytracingMediumShape, MAX_MEDIUM_ASYMMETRY,
    MAX_RAYTRACING_MEDIA, MEDIUM_PARAMETER_VECTORS,
};
use bevy_math::{DMat3, DVec3, UVec4, Vec3};
use bevy_render::render_resource::ShaderType;
use bevy_transform::components::GlobalTransform;
use core::f64::consts::PI;

// The shapes of `Medium` in `bindings.wesl`.
const MEDIUM_SHAPE_SPHERE: u32 = 0;
const MEDIUM_SHAPE_CYLINDER: u32 = 1;
const MEDIUM_SHAPE_CUBOID: u32 = 2;

/// The kind of `Medium` in `bindings.wesl` that has no functions.
const MEDIUM_KIND_EVEN: u32 = 0;

/// Asymmetries closer to zero than this are zero: the inverse of the phase function divides by them.
const MIN_MEDIUM_ASYMMETRY: f32 = 0.001;

/// One medium. The fields are in the order of `Medium` in `bindings.wesl`.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuMedium {
    /// The rows of the matrix from the world to the space of the unit shape.
    unit_from_world_x: Vec3,
    shape: u32,
    unit_from_world_y: Vec3,
    extinction: f32,
    unit_from_world_z: Vec3,
    asymmetry: f32,
    center: Vec3,
    kind: u32,
    albedo: Vec3,
    light_volume: f32,
    emission: Vec3,
    half_size: Vec3,
}

/// `medium_parameters` in `bindings.wesl`: one block for each of [`GpuMedia`].
pub type GpuMediumParameters = [[UVec4; MEDIUM_PARAMETER_VECTORS]; MAX_RAYTRACING_MEDIA];

/// Takes the first [`MAX_RAYTRACING_MEDIA`] of `blocks`.
pub fn medium_parameters(blocks: &[[UVec4; MEDIUM_PARAMETER_VECTORS]]) -> GpuMediumParameters {
    let mut gpu = GpuMediumParameters::default();
    for (item, block) in gpu.iter_mut().zip(blocks) {
        *item = *block;
    }
    gpu
}

/// The media of the scene. The fields are in the order of `Media` in `bindings.wesl`.
#[derive(ShaderType, Clone, Default)]
pub struct GpuMedia {
    count: u32,
    items: [GpuMedium; MAX_RAYTRACING_MEDIA],
}

impl GpuMedia {
    /// Takes the first [`MAX_RAYTRACING_MEDIA`] of `media`.
    pub fn new(media: &[GpuMedium]) -> Self {
        let mut gpu = Self::default();
        for (item, medium) in gpu.items.iter_mut().zip(media) {
            *item = *medium;
            gpu.count += 1;
        }
        gpu
    }
}

impl RaytracingMediumShape {
    /// The shape as the shader names it, and its half lengths along the local axes.
    fn unit_shape(&self) -> (u32, DVec3) {
        match *self {
            Self::Sphere { radius } => (MEDIUM_SHAPE_SPHERE, DVec3::splat(f64::from(radius))),
            Self::Cylinder {
                radius,
                half_height,
            } => (
                MEDIUM_SHAPE_CYLINDER,
                DVec3::new(
                    f64::from(radius),
                    f64::from(half_height),
                    f64::from(radius),
                ),
            ),
            Self::Cuboid { half_size } => (MEDIUM_SHAPE_CUBOID, half_size.as_dvec3()),
        }
    }
}

impl RaytracingMediumContent {
    /// The block of [`GpuMediumParameters`]. An even medium has none and leaves it zero.
    pub fn parameters(&self) -> [UVec4; MEDIUM_PARAMETER_VECTORS] {
        match *self {
            Self::Even { .. } => Default::default(),
            Self::Field { parameters, .. } => parameters,
        }
    }

    fn check(&self) -> Result<(), &'static str> {
        let (extinction, albedo, asymmetry, emission) = match *self {
            Self::Even {
                extinction,
                albedo,
                asymmetry,
                emission,
            } => (extinction, albedo, asymmetry, emission),
            Self::Field { kind, .. } => {
                return if kind == MEDIUM_KIND_EVEN {
                    Err("has no function: its kind is 0")
                } else {
                    Ok(())
                };
            }
        };
        if !(extinction.is_finite() && extinction >= 0.0) {
            return Err("has an extinction that is negative or not a finite number");
        }
        if !(albedo.is_finite()
            && albedo.cmpge(Vec3::ZERO).all()
            && albedo.cmple(Vec3::ONE).all())
        {
            return Err("has an albedo outside 0 to 1");
        }
        // The negated comparison also refuses what is not a number
        if !(asymmetry.abs() <= MAX_MEDIUM_ASYMMETRY) {
            return Err("has an asymmetry outside -0.95 to 0.95");
        }
        if !(emission.is_finite() && emission.cmpge(Vec3::ZERO).all()) {
            return Err("has an emission that is negative or not a finite number");
        }
        Ok(())
    }
}

impl RaytracingMedium {
    /// The matrix from the unit shape to the world, without the translation.
    fn world_from_unit(&self, transform: &GlobalTransform) -> DMat3 {
        let axes = transform.affine().matrix3;
        let (_, half) = self.shape.unit_shape();
        DMat3::from_cols(
            axes.x_axis.as_dvec3() * half.x,
            axes.y_axis.as_dvec3() * half.y,
            axes.z_axis.as_dvec3() * half.z,
        )
    }

    /// Whether a path tracer can draw this medium. An error completes the sentence that starts with
    /// the medium's name.
    pub fn check(&self, transform: &GlobalTransform) -> Result<(), &'static str> {
        self.content.check()?;
        if !transform.translation().is_finite() {
            return Err("has a position that is not a finite number");
        }
        let (_, half) = self.shape.unit_shape();
        if !(half.is_finite() && half.cmpgt(DVec3::ZERO).all()) {
            return Err("has a size that is not positive and finite");
        }
        let inverse = self.world_from_unit(transform).inverse_or_zero();
        let rows = inverse.transpose();
        let representable = [rows.x_axis, rows.y_axis, rows.z_axis]
            .iter()
            .all(|row| row.is_finite() && row.as_vec3().is_finite() && row.as_vec3() != Vec3::ZERO);
        if !representable {
            return Err("has a transform that flattens it or is not a finite number");
        }
        Ok(())
    }

    /// Whether light passes this medium as if it were not there. What a function gives is known only
    /// on the GPU, so a [`RaytracingMediumContent::Field`] is never empty.
    pub fn is_empty(&self) -> bool {
        match self.content {
            RaytracingMediumContent::Even {
                extinction,
                emission,
                ..
            } => extinction == 0.0 && emission == Vec3::ZERO,
            RaytracingMediumContent::Field { .. } => false,
        }
    }

    /// The volume of the bound in the world if the medium is a light source, else 0.
    fn light_volume(&self, transform: &GlobalTransform) -> f32 {
        let dark = matches!(
            self.content,
            RaytracingMediumContent::Even { emission, .. } if emission == Vec3::ZERO
        );
        if !self.sampled_as_light || dark {
            return 0.0;
        }
        let unit_volume = match self.shape {
            RaytracingMediumShape::Sphere { .. } => 4.0 / 3.0 * PI,
            RaytracingMediumShape::Cylinder { .. } => 2.0 * PI,
            RaytracingMediumShape::Cuboid { .. } => 8.0,
        };
        let volume = unit_volume * self.world_from_unit(transform).determinant().abs();
        // Without a density the light would be lost. Scattered rays find it without one
        let volume = volume as f32;
        if volume.is_normal() { volume } else { 0.0 }
    }
}

impl GpuMedium {
    /// Whether rays are sent toward this medium for its light.
    pub fn is_light(&self) -> bool {
        self.light_volume > 0.0
    }

    /// The same medium, whose light only scattered rays find.
    pub fn without_light(self) -> Self {
        Self {
            light_volume: 0.0,
            ..self
        }
    }

    /// The GPU form of a medium that passed [`RaytracingMedium::check`].
    pub fn new(medium: &RaytracingMedium, transform: &GlobalTransform) -> Self {
        let (shape, half) = medium.shape.unit_shape();
        // Inverted in double precision: a wide, flat bound has rows of very different length
        let rows = medium.world_from_unit(transform).inverse().transpose();
        let bound = Self {
            unit_from_world_x: rows.x_axis.as_vec3(),
            shape,
            unit_from_world_y: rows.y_axis.as_vec3(),
            unit_from_world_z: rows.z_axis.as_vec3(),
            center: transform.translation(),
            half_size: half.as_vec3(),
            light_volume: medium.light_volume(transform),
            ..Self::default()
        };
        match medium.content {
            RaytracingMediumContent::Even {
                extinction,
                albedo,
                asymmetry,
                emission,
            } => Self {
                kind: MEDIUM_KIND_EVEN,
                extinction,
                asymmetry: if asymmetry.abs() < MIN_MEDIUM_ASYMMETRY {
                    0.0
                } else {
                    asymmetry
                },
                albedo,
                emission,
                ..bound
            },
            RaytracingMediumContent::Field { kind, .. } => Self { kind, ..bound },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;
    use bevy_render::render_resource::{encase::StorageBuffer, ShaderSize};
    use bevy_transform::components::Transform;
    use core::f32::consts::FRAC_PI_2;

    fn even(extinction: f32, albedo: Vec3, asymmetry: f32, emission: Vec3) -> RaytracingMedium {
        RaytracingMedium {
            shape: BALL,
            content: RaytracingMediumContent::Even {
                extinction,
                albedo,
                asymmetry,
                emission,
            },
            sampled_as_light: false,
        }
    }

    fn fog(shape: RaytracingMediumShape) -> RaytracingMedium {
        RaytracingMedium {
            shape,
            ..even(0.25, ALBEDO, 0.5, GLOW)
        }
    }

    fn field(kind: u32) -> RaytracingMedium {
        RaytracingMedium {
            shape: BALL,
            content: RaytracingMediumContent::Field {
                kind,
                parameters: [UVec4::splat(7); MEDIUM_PARAMETER_VECTORS],
            },
            sampled_as_light: false,
        }
    }

    const ALBEDO: Vec3 = Vec3::new(0.9, 0.8, 0.7);
    const GLOW: Vec3 = Vec3::new(1.0, 2.0, 3.0);

    const BALL: RaytracingMediumShape = RaytracingMediumShape::Sphere { radius: 2.0 };

    #[test]
    fn medium_layout_matches_the_shader() {
        assert_eq!(GpuMedium::SHADER_SIZE.get(), 112);
        assert_eq!(GpuMedia::SHADER_SIZE.get(), 16 + 112 * 32);
        assert_eq!(GpuMediumParameters::SHADER_SIZE.get(), 512 * 32);

        let medium = GpuMedium {
            unit_from_world_x: Vec3::new(1.0, 2.0, 3.0),
            shape: 4,
            unit_from_world_y: Vec3::new(5.0, 6.0, 7.0),
            extinction: 8.0,
            unit_from_world_z: Vec3::new(9.0, 10.0, 11.0),
            asymmetry: 12.0,
            center: Vec3::new(13.0, 14.0, 15.0),
            kind: 16,
            albedo: Vec3::new(17.0, 18.0, 19.0),
            light_volume: 20.0,
            emission: Vec3::new(21.0, 22.0, 23.0),
            half_size: Vec3::new(25.0, 26.0, 27.0),
        };
        let mut buffer = StorageBuffer::new(Vec::<u8>::new());
        buffer.write(&GpuMedia::new(&[medium])).unwrap();
        let bytes = buffer.into_inner();
        let word = |index: usize| {
            let start = index * 4;
            u32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ])
        };
        assert_eq!(word(0), 1, "count");
        for index in 1..=28_usize {
            // The words after the last two vectors are padding
            if [24, 28].contains(&index) {
                continue;
            }
            let value = word(3 + index);
            let expected = match index {
                4 | 16 => index as u32,
                _ => (index as f32).to_bits(),
            };
            assert_eq!(value, expected, "word {index} of the medium");
        }
    }

    #[test]
    fn a_bound_becomes_the_unit_shape() {
        // A cylinder of radius 2 and height 6, scaled by 2 along its axis, laid down along -X
        let transform = GlobalTransform::from(Transform {
            translation: Vec3::new(10.0, 20.0, 30.0),
            rotation: Quat::from_rotation_z(FRAC_PI_2),
            scale: Vec3::new(1.0, 2.0, 1.0),
        });
        let medium = GpuMedium::new(
            &fog(RaytracingMediumShape::Cylinder {
                radius: 2.0,
                half_height: 3.0,
            }),
            &transform,
        );
        assert_eq!(medium.shape, MEDIUM_SHAPE_CYLINDER);
        let unit = |world: Vec3| {
            let offset = world - medium.center;
            Vec3::new(
                medium.unit_from_world_x.dot(offset),
                medium.unit_from_world_y.dot(offset),
                medium.unit_from_world_z.dot(offset),
            )
        };
        // The end of the axis is 3 * 2 = 6 m from the centre, the rim 2 m
        let end = unit(Vec3::new(4.0, 20.0, 30.0));
        assert!((end - Vec3::Y).length() < 1e-5, "{end}");
        let rim = unit(Vec3::new(10.0, 22.0, 30.0));
        assert!((rim - Vec3::X).length() < 1e-5, "{rim}");
        let side = unit(Vec3::new(10.0, 20.0, 32.0));
        assert!((side - Vec3::Z).length() < 1e-5, "{side}");
    }

    #[test]
    fn a_medium_is_traced_or_refused_with_the_reason() {
        let still = GlobalTransform::IDENTITY;
        let good = fog(BALL);
        assert_eq!(good.check(&still), Ok(()));
        assert!(!good.is_empty());

        for broken in [
            even(-1.0, ALBEDO, 0.5, GLOW),
            even(f32::NAN, ALBEDO, 0.5, GLOW),
            even(f32::INFINITY, ALBEDO, 0.5, GLOW),
            even(0.25, Vec3::new(0.5, 1.01, 0.5), 0.5, GLOW),
            even(0.25, Vec3::new(0.5, f32::NAN, 0.5), 0.5, GLOW),
            even(0.25, ALBEDO, 0.96, GLOW),
            even(0.25, ALBEDO, f32::NAN, GLOW),
            even(0.25, ALBEDO, 0.5, Vec3::new(0.0, -1.0, 0.0)),
            field(MEDIUM_KIND_EVEN),
            fog(RaytracingMediumShape::Sphere { radius: 0.0 }),
            fog(RaytracingMediumShape::Sphere { radius: f32::NAN }),
            fog(RaytracingMediumShape::Cuboid {
                half_size: Vec3::new(1.0, -1.0, 1.0),
            }),
        ] {
            assert!(broken.check(&still).is_err(), "{broken:?}");
        }
        for transform in [
            Transform::from_scale(Vec3::new(1.0, 0.0, 1.0)),
            Transform::from_scale(Vec3::new(1.0, f32::NAN, 1.0)),
            Transform::from_xyz(0.0, f32::INFINITY, 0.0),
        ] {
            assert!(good.check(&transform.into()).is_err(), "{transform:?}");
        }
        // A mirrored bound is the same volume
        let mirrored = Transform::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        assert_eq!(good.check(&mirrored.into()), Ok(()));
    }

    #[test]
    fn only_a_medium_that_does_nothing_is_empty() {
        assert!(!even(0.0, ALBEDO, 0.5, GLOW).is_empty());
        assert!(!even(0.25, ALBEDO, 0.5, Vec3::ZERO).is_empty());
        assert!(even(0.0, ALBEDO, 0.5, Vec3::ZERO).is_empty());
        assert!(!field(1).is_empty());
    }

    #[test]
    fn only_a_marked_medium_that_glows_is_a_light() {
        let marked = |medium: RaytracingMedium| RaytracingMedium {
            sampled_as_light: true,
            ..medium
        };
        // Mirrored and stretched to 1 x 3 x 2
        let transform = GlobalTransform::from(Transform {
            rotation: Quat::from_rotation_z(0.4),
            scale: Vec3::new(-1.0, 3.0, 2.0),
            ..Default::default()
        });
        let volume = |medium: RaytracingMedium| {
            let gpu = GpuMedium::new(&medium, &transform);
            assert_eq!(gpu.is_light(), gpu.light_volume > 0.0);
            assert!(!gpu.without_light().is_light());
            f64::from(gpu.light_volume)
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-5 * b;

        assert_eq!(volume(fog(BALL)), 0.0);
        assert_eq!(volume(marked(even(0.25, ALBEDO, 0.5, Vec3::ZERO))), 0.0);
        // What a function emits is known only on the GPU
        assert!(volume(marked(field(1))) > 0.0);

        assert!(close(volume(marked(fog(BALL))), 6.0 * 4.0 / 3.0 * PI * 8.0));
        let can = RaytracingMediumShape::Cylinder {
            radius: 2.0,
            half_height: 3.0,
        };
        assert!(close(volume(marked(fog(can))), 6.0 * PI * 4.0 * 6.0));
        let half_size = Vec3::new(1.0, 2.0, 3.0);
        let cuboid = RaytracingMediumShape::Cuboid { half_size };
        assert!(close(volume(marked(fog(cuboid))), 6.0 * 48.0));
    }

    #[test]
    fn a_field_keeps_its_kind_parameters_and_local_size() {
        let medium = field(3);
        assert_eq!(medium.check(&GlobalTransform::IDENTITY), Ok(()));
        let wide = GlobalTransform::from_scale(Vec3::splat(5.0));
        let gpu = GpuMedium::new(&medium, &wide);
        assert_eq!(gpu.kind, 3);
        assert_eq!(gpu.half_size, Vec3::splat(2.0));

        let blocks = medium_parameters(&[medium.content.parameters()]);
        assert_eq!(blocks[0], [UVec4::splat(7); MEDIUM_PARAMETER_VECTORS]);
        assert_eq!(blocks[1], [UVec4::ZERO; MEDIUM_PARAMETER_VECTORS]);
    }

    #[test]
    fn an_almost_even_phase_function_is_even() {
        let faint = even(0.25, ALBEDO, 0.0005, GLOW);
        assert_eq!(
            GpuMedium::new(&faint, &GlobalTransform::IDENTITY).asymmetry,
            0.0
        );
    }
}
