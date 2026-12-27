use crate::scene::RaytracingAir;
use bevy_math::{UVec2, Vec3};
use bevy_render::render_resource::ShaderType;

/// The air of the scene. The fields are in the order of `Air` in `bindings.wesl`, and the default is a
/// scene without air.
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
    pub fn new(air: &RaytracingAir) -> Self {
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

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_render::render_resource::ShaderSize;

    #[test]
    fn the_air_has_the_layout_of_the_shader() {
        // Eight vectors with a number each, one number, and two pairs of integers from the next
        // multiple of eight, rounded up to a multiple of sixteen
        assert_eq!(GpuAir::SHADER_SIZE.get(), 160);
    }
}
