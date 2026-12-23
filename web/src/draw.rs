//! Points on a canvas, from the result of a query. The GPU reads the rows where
//! the query left them: they do not pass through the CPU.
use cubecl::{
    prelude::Client,
    server::Handle,
    wgpu::{AutoCompiler, WgpuResource, WgpuServer, WgpuSetup, wgpu},
};
use cuberel::{DataType, datafusion::DeviceRows};
use wasm_bindgen::JsError;
use wgpu::{util::DeviceExt, web_sys::OffscreenCanvas};

use crate::failure;

/// Two of the 4-byte columns that a query left in GPU memory, or that the page
/// has uploaded.
pub struct Points {
    pub rows: u32,
    x: Values,
    y: Values,
}

struct Values {
    data: Buffer,
    /// A U32 for each row, 0 for NULL.
    validity: Option<Buffer>,
    float: bool,
}

impl Values {
    /// Without NULLs the shader does not read it, and any buffer will do.
    fn validity(&self) -> &Buffer {
        self.validity.as_ref().unwrap_or(&self.data)
    }
}

enum Buffer {
    /// CubeCL reuses the memory once the handle is gone.
    Shared(WgpuResource, #[allow(dead_code)] Handle),
    Own(wgpu::Buffer),
}

impl Buffer {
    fn binding(&self) -> wgpu::BindingResource<'_> {
        match self {
            Self::Shared(resource, _) => resource.as_wgpu_bind_resource(),
            Self::Own(buffer) => buffer.as_entire_binding(),
        }
    }
}

impl Points {
    /// The first two columns.
    pub fn of_rows(client: &Client, rows: &DeviceRows) -> Result<Self, JsError> {
        let shared = |handle: &Handle| -> Result<Buffer, JsError> {
            let resource = client.get_resource::<WgpuServer<AutoCompiler>>(handle.clone());
            let resource = resource.map_err(failure)?.resource().clone();
            Ok(Buffer::Shared(resource, handle.clone()))
        };
        let values = |index: usize| -> Result<Values, JsError> {
            let column = &rows.columns[index];
            Ok(Values {
                data: shared(&column.values)?,
                validity: column.validity.as_ref().map(shared).transpose()?,
                float: column.data_type == DataType::F32,
            })
        };
        Ok(Self {
            rows: rows.row_count,
            x: values(0)?,
            y: values(1)?,
        })
    }

    /// Both have the same length. NaN is no point.
    pub fn of_floats(device: &wgpu::Device, x: &[f32], y: &[f32]) -> Self {
        let values = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Values {
                data: Buffer::Own(
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: &bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                    }),
                ),
                validity: None,
                float: true,
            }
        };
        Self {
            rows: x.len() as u32,
            x: values(x),
            y: values(y),
        }
    }
}

/// A canvas, and what draws on it.
pub struct Plot {
    setup: WgpuSetup,
    canvas: OffscreenCanvas,
    surface: wgpu::Surface<'static>,
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
}

/// Of a point, in pixels.
const SIZE: f32 = 2.0;
const BACKGROUND: wgpu::Color = wgpu::Color::WHITE;

impl Plot {
    pub fn new(setup: &WgpuSetup, canvas: OffscreenCanvas) -> Result<Self, JsError> {
        let target = wgpu::SurfaceTarget::OffscreenCanvas(canvas.clone());
        let surface = setup.instance.create_surface(target).map_err(failure)?;
        let formats = surface.get_capabilities(&setup.adapter).formats;
        // Colors are written as the display takes them.
        let format = formats.iter().find(|f| !f.is_srgb());
        let format = *format.ok_or_else(|| JsError::new("the canvas has no format"))?;
        let shader = setup
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("points"),
                source: wgpu::ShaderSource::Wgsl(include_str!("points.wgsl").into()),
            });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = setup
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("points"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("corner"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("color"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState {
                            color: over,
                            alpha: wgpu::BlendComponent::OVER,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        Ok(Self {
            setup: setup.clone(),
            canvas,
            surface,
            format,
            pipeline,
        })
    }

    /// `x` and `y` are the smallest and the largest value of an axis.
    pub fn draw(&self, batches: &[Points], x: [f32; 2], y: [f32; 2]) -> Result<(), JsError> {
        let (device, queue) = (&self.setup.device, &self.setup.queue);
        let (width, height) = (self.canvas.width().max(1), self.canvas.height().max(1));
        self.surface.configure(
            device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.format,
                color_space: Default::default(),
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                view_formats: Vec::new(),
            },
        );
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            other => {
                return Err(JsError::new(&format!(
                    "the canvas has no texture: {other:?}"
                )));
            }
        };
        let view = frame.texture.create_view(&Default::default());
        // Many points over each other should still show where there are more.
        let rows: f32 = batches.iter().map(|b| b.rows as f32).sum();
        let layers = rows * SIZE * SIZE / (width as f32 * height as f32);
        let alpha = (1.5 / layers.max(1.0)).clamp(0.02, 0.8);
        let groups: Vec<_> = batches
            .iter()
            .map(|points| {
                let floats = [
                    x[0],
                    y[0],
                    1.0 / (x[1] - x[0]).max(f32::MIN_POSITIVE),
                    1.0 / (y[1] - y[0]).max(f32::MIN_POSITIVE),
                    SIZE / width as f32,
                    SIZE / height as f32,
                    alpha,
                ];
                let flag = |b: bool| u32::from(b);
                let mut words: Vec<u32> = floats.iter().map(|f| f.to_bits()).collect();
                words.extend([
                    flag(points.x.float),
                    flag(points.y.float),
                    flag(points.x.validity.is_some()),
                    flag(points.y.validity.is_some()),
                    0,
                ]);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let settings = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: &bytes,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let resources = [
                    settings.as_entire_binding(),
                    points.x.data.binding(),
                    points.y.data.binding(),
                    points.x.validity().binding(),
                    points.y.validity().binding(),
                ];
                let entries: Vec<_> = (0..)
                    .zip(resources)
                    .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipeline.get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .collect();
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("points"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(BACKGROUND),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            for (points, group) in batches.iter().zip(&groups) {
                pass.set_bind_group(0, group, &[]);
                pass.draw(0..4, 0..points.rows);
            }
        }
        queue.submit([encoder.finish()]);
        queue.present(frame);
        Ok(())
    }
}
