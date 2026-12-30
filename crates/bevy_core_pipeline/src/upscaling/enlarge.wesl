import package::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var picture_sampler: sampler;

// A Catmull-Rom filter: sharper than a linear one. Linear samples between two
// texels take their weights together, and the four corners of the kernel, with
// next to no weight, are left out.
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(picture));
    let position = in.uv * size;
    let center = floor(position - 0.5) + 0.5;
    let f = position - center;

    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;

    let p0 = (center - 1.0) / size;
    let p12 = (center + w2 / w12) / size;
    let p3 = (center + 2.0) / size;

    let middle = textureSampleLevel(picture, picture_sampler, p12, 0.0);
    let sum = middle * w12.x * w12.y
        + textureSampleLevel(picture, picture_sampler, vec2(p12.x, p0.y), 0.0) * w12.x * w0.y
        + textureSampleLevel(picture, picture_sampler, vec2(p0.x, p12.y), 0.0) * w0.x * w12.y
        + textureSampleLevel(picture, picture_sampler, vec2(p3.x, p12.y), 0.0) * w3.x * w12.y
        + textureSampleLevel(picture, picture_sampler, vec2(p12.x, p3.y), 0.0) * w12.x * w3.y;
    let weight = w12.x * w12.y + w12.x * (w0.y + w3.y) + w12.y * (w0.x + w3.x);
    // The negative weights must not turn a dark edge beside a bright one negative.
    return max(sum / weight, vec4(0.0));
}
