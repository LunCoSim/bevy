import package::air::path::Air;

// The places of the texels of a volume that lies along the view of a camera. Its columns and rows run
// over the picture. Its layers run over the distance, measured from where the air begins on the ray,
// evenly in the logarithm: near the camera they are thin, and the last one is past the longest way
// that a ray can have in the air.

struct AirLayers {
    /// Metres. Below this distance the layers are nearly even
    first: f32,
    /// The logarithm of the distance of the last layer, in units of `first` and from 1
    range: f32,
}

/// For a camera at a height above the datum.
fn air_layers(air: Air, camera_height: f32) -> AirLayers {
    let height = clamp(camera_height, 0.0, air.top_height);
    let to_horizon = sqrt(height * (2.0 * air.ground_radius + height));
    let to_horizon_of_top = sqrt(air.top_height * (2.0 * air.ground_radius + air.top_height));
    // The thick air is far below a high camera, so its layers near the camera are not worth much
    let first = 200.0 + height;
    return AirLayers(first, log(1.0 + (to_horizon + to_horizon_of_top) / first));
}

/// Metres in the air to a place from 0 to 1.
fn distance_of_layer(layers: AirLayers, place: f32) -> f32 {
    return layers.first * (exp(place * layers.range) - 1.0);
}

fn layer_of_distance(layers: AirLayers, distance: f32) -> f32 {
    return log(1.0 + max(distance, 0.0) / layers.first) / layers.range;
}
