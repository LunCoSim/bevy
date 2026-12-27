import package::scene::bindings::{SurfacePoint, SurfaceSample};

// The functions behind the surfaces in `surfaces`. This source knows none. An application that has
// some replaces it with one that selects them by `kind`: `SURFACE_FUNCTIONS_SHADER_PATH` in
// `scene/mod.rs`.
//
// `index` is the place of the surface in `surfaces`, which holds its parameters. A negative number is
// no valid colour, so a kind without a function shows in the status of the path tracer.

fn surface_function(kind: u32, index: u32, point: SurfacePoint) -> SurfaceSample {
    return SurfaceSample(false, vec3(-1.0), 1.0, 0.0, 0.0, point.world_normal, vec3(0.0));
}
