import package::scene::bindings::MediumSample;

// The functions behind the media whose `kind` is not MEDIUM_KIND_EVEN. This source knows none. An
// application that has some replaces it with one that selects them by `kind`:
// `MEDIUM_FIELDS_SHADER_PATH` in `scene/mod.rs`.
//
// `index` is the place of the medium in `media.items` and of its parameters in `medium_parameters`.
// `position` is in metres of the local space of its bound, from the centre. A negative number is no
// valid extinction, so a kind without a function shows in the status of the path tracer.

/// What the medium holds at `position`.
fn medium_field(kind: u32, index: u32, position: vec3<f32>) -> MediumSample {
    return MediumSample(-1.0, 0.0, vec3(0.0), vec3(0.0));
}

/// The upper limit of the extinction in the whole bound, in 1/m.
fn medium_majorant(kind: u32, index: u32) -> f32 {
    return -1.0;
}
