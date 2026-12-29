use crate::renderer::wgpu_wrapper;

wgpu_wrapper! {
    /// A bottom level acceleration structure that a [`Resource`](bevy_ecs::resource::Resource)
    /// can keep on every platform.
    pub struct RetainedBlas(wgpu::Blas);

    /// A top level acceleration structure that a [`Resource`](bevy_ecs::resource::Resource)
    /// can keep on every platform.
    pub struct RetainedTlas(wgpu::Tlas);
}
