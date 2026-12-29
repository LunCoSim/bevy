// Prepares a part of a shadow map texture before casters are drawn in it. The
// viewport selects the part.

struct Tile {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var resting_casters: texture_depth_2d;

/// A triangle over the whole viewport, as far away as possible.
@vertex
fn vertex(@builtin(vertex_index) index: u32) -> Tile {
    let uv = vec2(f32((index << 1u) & 2u), f32(index & 2u));
    return Tile(vec4(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0), uv);
}

/// Writes the depth of the casters at rest.
@fragment
fn copy(tile: Tile) -> @builtin(frag_depth) f32 {
    let size = vec2<f32>(textureDimensions(resting_casters));
    return textureLoad(resting_casters, vec2<i32>(tile.uv * size), 0);
}
