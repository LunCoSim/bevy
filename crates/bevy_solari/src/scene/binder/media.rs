use crate::scene::{
    RaytracingMedium, RaytracingMediumShape, MAX_MEDIUM_ASYMMETRY, MAX_RAYTRACING_MEDIA,
};
use bevy_math::{DMat3, DVec3, Vec3};
use bevy_render::render_resource::ShaderType;
use bevy_transform::components::GlobalTransform;

// The shapes of `Medium` in `bindings.wesl`.
const MEDIUM_SHAPE_SPHERE: u32 = 0;
const MEDIUM_SHAPE_CYLINDER: u32 = 1;
const MEDIUM_SHAPE_CUBOID: u32 = 2;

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
    albedo: Vec3,
    emission: Vec3,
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
        if !(self.extinction.is_finite() && self.extinction >= 0.0) {
            return Err("has an extinction that is negative or not a finite number");
        }
        if !(self.albedo.is_finite()
            && self.albedo.cmpge(Vec3::ZERO).all()
            && self.albedo.cmple(Vec3::ONE).all())
        {
            return Err("has an albedo outside 0 to 1");
        }
        // The negated comparison also refuses what is not a number
        if !(self.asymmetry.abs() <= MAX_MEDIUM_ASYMMETRY) {
            return Err("has an asymmetry outside -0.95 to 0.95");
        }
        if !(self.emission.is_finite() && self.emission.cmpge(Vec3::ZERO).all()) {
            return Err("has an emission that is negative or not a finite number");
        }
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

    /// Whether light passes this medium as if it were not there.
    pub fn is_empty(&self) -> bool {
        self.extinction == 0.0 && self.emission == Vec3::ZERO
    }
}

impl GpuMedium {
    /// The GPU form of a medium that passed [`RaytracingMedium::check`].
    pub fn new(medium: &RaytracingMedium, transform: &GlobalTransform) -> Self {
        let (shape, _) = medium.shape.unit_shape();
        // Inverted in double precision: a wide, flat bound has rows of very different length
        let rows = medium.world_from_unit(transform).inverse().transpose();
        Self {
            unit_from_world_x: rows.x_axis.as_vec3(),
            shape,
            unit_from_world_y: rows.y_axis.as_vec3(),
            extinction: medium.extinction,
            unit_from_world_z: rows.z_axis.as_vec3(),
            asymmetry: if medium.asymmetry.abs() < MIN_MEDIUM_ASYMMETRY {
                0.0
            } else {
                medium.asymmetry
            },
            center: transform.translation(),
            albedo: medium.albedo,
            emission: medium.emission,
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

    fn fog(shape: RaytracingMediumShape) -> RaytracingMedium {
        RaytracingMedium {
            shape,
            extinction: 0.25,
            albedo: Vec3::new(0.9, 0.8, 0.7),
            asymmetry: 0.5,
            emission: Vec3::new(1.0, 2.0, 3.0),
        }
    }

    const BALL: RaytracingMediumShape = RaytracingMediumShape::Sphere { radius: 2.0 };

    #[test]
    fn medium_layout_matches_the_shader() {
        assert_eq!(GpuMedium::SHADER_SIZE.get(), 96);
        assert_eq!(GpuMedia::SHADER_SIZE.get(), 16 + 96 * 16);

        let medium = GpuMedium {
            unit_from_world_x: Vec3::new(1.0, 2.0, 3.0),
            shape: 4,
            unit_from_world_y: Vec3::new(5.0, 6.0, 7.0),
            extinction: 8.0,
            unit_from_world_z: Vec3::new(9.0, 10.0, 11.0),
            asymmetry: 12.0,
            center: Vec3::new(13.0, 14.0, 15.0),
            albedo: Vec3::new(17.0, 18.0, 19.0),
            emission: Vec3::new(21.0, 22.0, 23.0),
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
        for index in 1..=24_usize {
            // The words after the last three vectors are padding
            if [16, 20, 24].contains(&index) {
                continue;
            }
            let value = word(3 + index);
            let expected = if index == 4 {
                4
            } else {
                (index as f32).to_bits()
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
            RaytracingMedium {
                extinction: -1.0,
                ..good
            },
            RaytracingMedium {
                extinction: f32::NAN,
                ..good
            },
            RaytracingMedium {
                extinction: f32::INFINITY,
                ..good
            },
            RaytracingMedium {
                albedo: Vec3::new(0.5, 1.01, 0.5),
                ..good
            },
            RaytracingMedium {
                albedo: Vec3::new(0.5, f32::NAN, 0.5),
                ..good
            },
            RaytracingMedium {
                asymmetry: 0.96,
                ..good
            },
            RaytracingMedium {
                asymmetry: f32::NAN,
                ..good
            },
            RaytracingMedium {
                emission: Vec3::new(0.0, -1.0, 0.0),
                ..good
            },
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
        let glow = RaytracingMedium {
            extinction: 0.0,
            ..fog(BALL)
        };
        assert!(!glow.is_empty());
        let nothing = RaytracingMedium {
            emission: Vec3::ZERO,
            ..glow
        };
        assert!(nothing.is_empty());
    }

    #[test]
    fn an_almost_even_phase_function_is_even() {
        let faint = RaytracingMedium {
            asymmetry: 0.0005,
            ..fog(BALL)
        };
        assert_eq!(
            GpuMedium::new(&faint, &GlobalTransform::IDENTITY).asymmetry,
            0.0
        );
    }
}
