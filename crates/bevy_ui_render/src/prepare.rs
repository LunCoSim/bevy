//! Writes the vertices of the UI nodes, and rewrites only those that changed.

use super::*;
use bevy_math::UVec2;

/// Changed parts of a buffer that lie this close together are uploaded as one.
const UPLOAD_GAP: usize = 256;

/// What one item of the UI phases has in the buffers of [`UiMeta`].
struct PreparedItem {
    /// The render entity of the item. A node gets new ones whenever it is extracted again.
    entity: Entity,
    /// The image of the node, or `None` for an item that [`UiMeta`] doesn't draw.
    image: Option<AssetId<Image>>,
    vertices: Range<usize>,
    indices: Range<usize>,
}

/// Neighbouring items that are drawn together.
struct PreparedBatch {
    /// The phase of the first item, and the place of that item in it.
    phase: usize,
    first_item: usize,
    items: u32,
    image: AssetId<Image>,
    image_size: UVec2,
    indices: Range<u32>,
}

/// The contents of the buffers of [`UiMeta`], kept from one frame to the next.
#[derive(Default)]
pub(crate) struct PreparedUiNodes {
    items: Vec<PreparedItem>,
    /// The number of items in each phase.
    phases: Vec<usize>,
    batches: Vec<PreparedBatch>,
    /// Whether a node was left out because its image isn't on the GPU yet.
    image_missing: bool,
}

/// The parts of the buffers that were rewritten, in ascending order.
#[derive(Default)]
struct Rewritten {
    vertices: Vec<Range<usize>>,
    indices: Vec<Range<usize>>,
}

fn add_range(ranges: &mut Vec<Range<usize>>, range: Range<usize>) {
    match ranges.last_mut() {
        Some(last) if range.start <= last.end + UPLOAD_GAP => last.end = range.end,
        _ => ranges.push(range),
    }
}

type UiPhases = ViewSortedRenderPhases<TransparentUi>;

fn extracted_node<'a>(
    nodes: &'a ExtractedUiNodes,
    item: &TransparentUi,
) -> Option<&'a ExtractedUiNode> {
    let (_, nodes) = nodes.uinodes.get(&item.main_entity())?;
    nodes.get(&item.entity())
}

impl UiMeta {
    /// Rewrites the nodes that changed since the last frame in place.
    ///
    /// Returns `None` when that isn't possible, because nodes were added or removed or
    /// need more or less room than before. The buffers then have to be rebuilt.
    fn rewrite_changed(
        &mut self,
        phases: &UiPhases,
        nodes: &ExtractedUiNodes,
        gpu_images: &RenderAssets<GpuImage>,
    ) -> Option<Rewritten> {
        let prepared = &mut self.prepared;
        let same_phases = phases
            .values()
            .map(|phase| phase.items.len())
            .eq(prepared.phases.iter().copied());
        let same_images = prepared.batches.iter().all(|batch| {
            gpu_images
                .get(batch.image)
                .is_some_and(|image| image.size_2d() == batch.image_size)
        });
        if !same_phases || !same_images || prepared.image_missing {
            return None;
        }

        let mut rewritten = Rewritten::default();
        let items = phases.values().flat_map(|phase| phase.items.values());
        for (item, old) in items.zip(&mut prepared.items) {
            if item.entity() == old.entity {
                continue;
            }
            let node = extracted_node(nodes, item);
            if node.map(|node| node.image) != old.image {
                return None;
            }
            old.entity = item.entity();
            let Some(node) = node else {
                continue;
            };

            self.new_vertices.clear();
            self.new_indices.clear();
            write_node(
                node,
                gpu_images.get(node.image)?,
                old.vertices.start as u32,
                &mut self.new_vertices,
                &mut self.new_indices,
            );
            if self.new_vertices.len() != old.vertices.len()
                || self.new_indices.len() != old.indices.len()
            {
                return None;
            }
            if self.new_vertices.is_empty() {
                continue;
            }
            self.vertices.values_mut()[old.vertices.clone()].copy_from_slice(&self.new_vertices);
            self.indices.values_mut()[old.indices.clone()].copy_from_slice(&self.new_indices);
            add_range(&mut rewritten.vertices, old.vertices.clone());
            add_range(&mut rewritten.indices, old.indices.clone());
        }
        Some(rewritten)
    }

    /// Writes all nodes anew.
    fn rebuild(
        &mut self,
        phases: &UiPhases,
        nodes: &ExtractedUiNodes,
        gpu_images: &RenderAssets<GpuImage>,
    ) {
        self.vertices.clear();
        self.indices.clear();
        let prepared = &mut self.prepared;
        prepared.items.clear();
        prepared.phases.clear();
        prepared.batches.clear();
        prepared.image_missing = false;

        for (phase_index, phase) in phases.values().enumerate() {
            prepared.phases.push(phase.items.len());
            // Whether the next node may join the last batch.
            let mut batch_open = false;

            for (item_index, item) in phase.items.values().enumerate() {
                let (first_vertex, first_index) = (self.vertices.len(), self.indices.len());
                let mut prepared_item = PreparedItem {
                    entity: item.entity(),
                    image: None,
                    vertices: first_vertex..first_vertex,
                    indices: first_index..first_index,
                };
                let Some(node) = extracted_node(nodes, item) else {
                    batch_open = false;
                    prepared.items.push(prepared_item);
                    continue;
                };
                prepared_item.image = Some(node.image);
                let Some(gpu_image) = gpu_images.get(node.image) else {
                    prepared.image_missing = true;
                    prepared.items.push(prepared_item);
                    continue;
                };

                // A node without an image fits into every batch, and a batch without an
                // image takes that of the first node that has one.
                let untextured = AssetId::default();
                match prepared.batches.last_mut() {
                    Some(batch)
                        if batch_open
                            && (batch.image == node.image || node.image == untextured) => {}
                    Some(batch) if batch_open && batch.image == untextured => {
                        batch.image = node.image;
                        batch.image_size = gpu_image.size_2d();
                    }
                    _ => {
                        batch_open = true;
                        prepared.batches.push(PreparedBatch {
                            phase: phase_index,
                            first_item: item_index,
                            items: 0,
                            image: node.image,
                            image_size: gpu_image.size_2d(),
                            indices: first_index as u32..first_index as u32,
                        });
                    }
                }

                write_node(
                    node,
                    gpu_image,
                    first_vertex as u32,
                    self.vertices.values_mut(),
                    self.indices.values_mut(),
                );
                prepared_item.vertices.end = self.vertices.len();
                prepared_item.indices.end = self.indices.len();
                if !prepared_item.vertices.is_empty()
                    && let Some(batch) = prepared.batches.last_mut()
                {
                    batch.items += 1;
                    batch.indices.end = self.indices.len() as u32;
                }
                prepared.items.push(prepared_item);
            }
        }
    }
}

/// Appends the quads of a node, clipped to its clipping regions.
///
/// `first_vertex` is the place that the first new vertex gets in the vertex buffer.
fn write_node(
    node: &ExtractedUiNode,
    gpu_image: &GpuImage,
    mut first_vertex: u32,
    vertices_out: &mut Vec<UiVertex>,
    indices_out: &mut Vec<u32>,
) {
    match &node.item {
        ExtractedUiItem::Node {
            atlas_scaling,
            flip_x,
            flip_y,
            border_radius,
            border,
            node_type,
            rect,
            color,
        } => {
            let mut flags = if node.image != AssetId::default() {
                shader_flags::TEXTURED
            } else {
                shader_flags::UNTEXTURED
            };

            let rect_size = rect.size();

            let transform = node.transform;

            // Specify the corners of the node
            let points = QUAD_VERTEX_POSITIONS.map(|pos| pos * rect_size);
            let positions = points.map(|pos| transform.transform_point2(pos));

            let uvs = if flags == shader_flags::UNTEXTURED {
                [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]
            } else {
                let mut uinode_rect = *rect;
                // Rescale atlases. This is done here because we need texture data that might not be available in Extract.
                let atlas_extent = atlas_scaling
                    .map(|scaling| gpu_image.size_2d().as_vec2() * scaling)
                    .unwrap_or(uinode_rect.max);
                if *flip_x {
                    mem::swap(&mut uinode_rect.max.x, &mut uinode_rect.min.x);
                }
                if *flip_y {
                    mem::swap(&mut uinode_rect.max.y, &mut uinode_rect.min.y);
                }
                [
                    Vec2::new(uinode_rect.min.x, uinode_rect.min.y),
                    Vec2::new(uinode_rect.max.x, uinode_rect.min.y),
                    Vec2::new(uinode_rect.max.x, uinode_rect.max.y),
                    Vec2::new(uinode_rect.min.x, uinode_rect.max.y),
                ]
                .map(|pos| pos / atlas_extent)
            };

            let color = color.to_f32_array();
            match *node_type {
                NodeType::Border(border_flags) => {
                    flags |= border_flags;
                }
                NodeType::Inverted => {
                    flags |= INVERT;
                }
                _ => {}
            }

            let vertices = clip_polygon(
                node.clip.as_ref(),
                &[
                    (positions[0], (uvs[0], points[0])),
                    (positions[1], (uvs[1], points[1])),
                    (positions[2], (uvs[2], points[2])),
                    (positions[3], (uvs[3], points[3])),
                ],
                |a, b, t| (a.0.lerp(b.0, t), a.1.lerp(b.1, t)),
            );
            if vertices.is_empty() {
                return;
            }

            for &(position, (uv, point)) in &vertices {
                vertices_out.push(UiVertex {
                    position: position.extend(0.).into(),
                    uv: uv.into(),
                    color,
                    flags,
                    radius: (*border_radius).into(),
                    border: [
                        border.min_inset.x,
                        border.min_inset.y,
                        border.max_inset.x,
                        border.max_inset.y,
                    ],
                    size: rect_size.into(),
                    point: point.into(),
                });
            }

            for i in 1..vertices.len() as u32 - 1 {
                indices_out.push(first_vertex);
                indices_out.push(first_vertex + i);
                indices_out.push(first_vertex + i + 1);
            }
        }
        ExtractedUiItem::Glyphs { glyphs } => {
            let atlas_extent = gpu_image.size_2d().as_vec2();

            for glyph in glyphs {
                let color = glyph.color.to_f32_array();
                let glyph_rect = glyph.rect;
                let rect_size = glyph_rect.size();

                // Specify the corners of the glyph
                let positions = QUAD_VERTEX_POSITIONS.map(|pos| {
                    node.transform
                        .transform_point2(glyph.translation + pos * glyph_rect.size())
                });

                let vertices = clip_polygon(
                    node.clip.as_ref(),
                    &[
                        (
                            positions[0],
                            Vec2::new(glyph.rect.min.x, glyph.rect.min.y) / atlas_extent,
                        ),
                        (
                            positions[1],
                            Vec2::new(glyph.rect.max.x, glyph.rect.min.y) / atlas_extent,
                        ),
                        (
                            positions[2],
                            Vec2::new(glyph.rect.max.x, glyph.rect.max.y) / atlas_extent,
                        ),
                        (
                            positions[3],
                            Vec2::new(glyph.rect.min.x, glyph.rect.max.y) / atlas_extent,
                        ),
                    ],
                    Vec2::lerp,
                );
                if vertices.is_empty() {
                    continue;
                }

                for vertex in &vertices {
                    vertices_out.push(UiVertex {
                        position: vertex.0.extend(0.).into(),
                        uv: vertex.1.into(),
                        color,
                        flags: shader_flags::TEXTURED | shader_flags::GLYPH,
                        radius: [[0.0; 4]; 2],
                        border: [0.0; 4],
                        size: rect_size.into(),
                        point: [0.0; 2],
                    });
                }

                for i in 1..vertices.len() as u32 - 1 {
                    indices_out.push(first_vertex);
                    indices_out.push(first_vertex + i);
                    indices_out.push(first_vertex + i + 1);
                }

                first_vertex += vertices.len() as u32;
            }
        }
    }
}

pub fn prepare_uinodes(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<UiMeta>,
    extracted_uinodes: Res<ExtractedUiNodes>,
    view_uniforms: Res<ViewUniforms>,
    ui_pipeline: Res<UiPipeline>,
    mut image_bind_groups: ResMut<ImageNodeBindGroups>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut phases: ResMut<UiPhases>,
    events: Res<SpriteAssetEvents>,
) {
    // If an image has changed, the GpuImage has (probably) changed
    for event in &events.images {
        match event {
            AssetEvent::Added { .. } |
            AssetEvent::Unused { .. } |
            // Images don't have dependencies
            AssetEvent::LoadedWithDependencies { .. } => {}
            AssetEvent::Modified { id } | AssetEvent::Removed { id } => {
                image_bind_groups.values.remove(id);
            }
        };
    }

    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        return;
    };
    let ui_meta = &mut *ui_meta;
    ui_meta.view_bind_group = Some(render_device.create_bind_group(
        "ui_view_bind_group",
        &pipeline_cache.get_bind_group_layout(&ui_pipeline.view_layout),
        &BindGroupEntries::single(view_binding),
    ));

    match ui_meta.rewrite_changed(&phases, &extracted_uinodes, &gpu_images) {
        Some(rewritten) => {
            let written = rewritten
                .vertices
                .into_iter()
                .try_for_each(|range| ui_meta.vertices.write_buffer_range(&render_queue, range))
                .and_then(|()| {
                    rewritten.indices.into_iter().try_for_each(|range| {
                        ui_meta.indices.write_buffer_range(&render_queue, range)
                    })
                });
            if let Err(error) = written {
                tracing::error!("could not upload the changed UI nodes: {error}");
            }
        }
        None => {
            ui_meta.rebuild(&phases, &extracted_uinodes, &gpu_images);
            ui_meta.vertices.write_buffer(&render_device, &render_queue);
            ui_meta.indices.write_buffer(&render_device, &render_queue);
        }
    }

    let mut phases: Vec<_> = phases.values_mut().collect();
    let mut batches = Vec::with_capacity(ui_meta.prepared.batches.len());
    for batch in &ui_meta.prepared.batches {
        let first_item = batch.first_item as u32;
        let item = &mut phases[batch.phase].items[batch.first_item];
        *item.batch_range_mut() = first_item..first_item + batch.items;
        batches.push((
            item.entity(),
            UiBatch {
                range: batch.indices.clone(),
                image: batch.image,
            },
        ));
        if let Some(gpu_image) = gpu_images.get(batch.image) {
            image_bind_groups
                .values
                .entry(batch.image)
                .or_insert_with(|| {
                    render_device.create_bind_group(
                        "ui_material_bind_group",
                        &pipeline_cache.get_bind_group_layout(&ui_pipeline.image_layout),
                        &BindGroupEntries::sequential((
                            &gpu_image.texture_view,
                            &gpu_image.sampler,
                        )),
                    )
                });
        }
    }
    commands.try_insert_batch(batches);
}
