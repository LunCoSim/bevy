mod fog;
mod gpu_preprocess;
mod light;
pub(crate) mod mesh;
mod mesh_bindings;
mod mesh_view_bindings;
mod morph;
mod shadow_retention;
mod spot_shadow_tiles;
pub(crate) mod skin;

pub use fog::*;
pub use gpu_preprocess::*;
pub use light::*;
pub use mesh::*;
pub use mesh_bindings::MeshLayouts;
pub use mesh_view_bindings::*;
pub use morph::*;
pub use shadow_retention::{
    note_shadow_casters, MovedMeshInstances, RetainedShadowMaps, ShadowMapScissors,
    ShadowMapTolerance,
};
pub use spot_shadow_tiles::{SpotLightShadowMaps, SpotShadowLayout};
pub use skin::{extract_skins, prepare_skins, skins_use_uniform_buffers, SkinUniforms, MAX_JOINTS};

pub const CORE_3D_SHADOW_MAP_FORMAT: wgpu_types::TextureFormat =
    wgpu_types::TextureFormat::Depth32Float;
