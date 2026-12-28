//! Tela de mentira para os testes: o quadro sai numa textura e volta para a CPU.

use std::sync::{Arc, Mutex};

use nivra::gpu::{ExternalPresenter, FrameStatus, GpuContext, WindowSurface, EXTERNAL_SURFACE_FORMAT};
use nivra::Renderer;

pub type Pixels = Arc<Mutex<Vec<u8>>>;

struct Capture {
    size: (u32, u32),
    out: Pixels,
}

impl ExternalPresenter for Capture {
    fn present(&mut self, gpu: &GpuContext, texture: &wgpu::Texture) -> FrameStatus {
        *self.out.lock().unwrap() = read(gpu, texture, self.size);
        FrameStatus::Presented
    }

    fn resize(&mut self, _gpu: &GpuContext, width: u32, height: u32) -> bool {
        self.size = (width, height);
        true
    }
}

fn read(gpu: &GpuContext, texture: &wgpu::Texture, (w, h): (u32, u32)) -> Vec<u8> {
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    let _ = gpu.device().poll(wgpu::Maintain::Wait);
    let data = buffer.slice(..).get_mapped_range();
    data.chunks(row as usize).flat_map(|l| l[..w as usize * 4].iter().copied()).collect()
}

/// Um renderizador sem janela, ou `None` numa máquina sem GPU nem adaptador por software.
pub fn screen(size: (u32, u32)) -> Option<(Renderer, WindowSurface, Pixels)> {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("sem GPU para o teste: {e}");
            return None;
        }
    };
    let out = Pixels::default();
    let surface = gpu.create_external_surface(Box::new(Capture { size, out: out.clone() }), size.0, size.1);
    Some((Renderer::new(gpu, EXTERNAL_SURFACE_FORMAT), surface, out))
}
