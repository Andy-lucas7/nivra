//! Compositor 2D: camadas ordenadas por Z, transformação afim, opacidade, preenchimento
//! sólido/gradiente, texturas, máscaras e bordas arredondadas por SDF (`shaders/compositor2d.wgsl`).
//!
//! Divisão de responsabilidades:
//! - `Compositor2D` (1 por `GpuContext`): pipelines (um por modo de blend), sampler, layouts e o
//!   registro de texturas (`TextureId` → bind group). Nada aqui depende de uma superfície.
//! - `Canvas` (1 por monitor/saída): lista de desenho ordenada, storage buffer de instâncias e o
//!   uniform de viewport. A lista só é refeita quando a cena muda (`built_*`); frames idênticos
//!   apenas regravam o passe com a mesma lista.
//!
//! Regras: zero alocação por frame (vetores pré-alocados + `.clear()`; o buffer de
//! instâncias só cresce quando a cena passa a ter mais elementos, nunca por frame); sem
//! `unwrap/expect`; nenhum código de SO.

use crate::damage::{quad_bounds, Area, Damage};
use std::mem;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};

use crate::glass::GlassLayer;

// ───────────────────────── Tipos públicos ─────────────────────────

/// Tipos de quad (`mode.x` no shader).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum QuadKind {
    /// Preenchimento sólido ou gradiente.
    Solid = 0,
    /// Textura pré-multiplicada × tint × opacidade (imagens).
    Texture = 1,
    /// Preenchimento (sólido/gradiente) recortado pelo alpha da textura (texto, ícones).
    Mask = 2,
    /// Sombra suave baseada em SDF.
    Shadow = 3,
    /// Textura opaca (frame de vídeo BGRA sem alpha garantido): amostra com a = 1.
    Opaque = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GradientKind {
    None = 0,
    Linear = 1,
    Radial = 2,
    Sweep = 3,
    /// Faixa de luz: ver [`QuadInstance::sheen`].
    Sheen = 4,
}

/// Modos de blend suportados em hardware (alpha pré-multiplicado). Os demais modos do schema
/// (Overlay, SoftLight, Hue...) exigem ler o backdrop e ainda não existem aqui.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BlendKind {
    Normal = 0,
    Plus = 1,
    Multiply = 2,
    Screen = 3,
    /// Substitui o destino pela textura, texel a pixel, sem forma, filtro nem mistura. Só para uma
    /// textura opaca do tamanho do alvo, num quad que o cobre inteiro (a cena pronta).
    Copy = 4,
}

impl BlendKind {
    const COUNT: usize = 5;
    const ALL: [Self; Self::COUNT] = [Self::Normal, Self::Plus, Self::Multiply, Self::Screen, Self::Copy];

    fn fragment(self) -> &'static str {
        match self {
            Self::Copy => "fs_copy",
            _ => "fs_main",
        }
    }

    fn state(self) -> wgpu::BlendState {
        use wgpu::BlendFactor as F;
        let alpha = wgpu::BlendComponent {
            src_factor: F::One,
            dst_factor: F::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let color = match self {
            Self::Normal | Self::Copy => alpha,
            Self::Plus => wgpu::BlendComponent {
                src_factor: F::One,
                dst_factor: F::One,
                operation: wgpu::BlendOperation::Add,
            },
            Self::Multiply => wgpu::BlendComponent {
                src_factor: F::Dst,
                dst_factor: F::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            Self::Screen => wgpu::BlendComponent {
                src_factor: F::One,
                dst_factor: F::OneMinusSrc,
                operation: wgpu::BlendOperation::Add,
            },
        };
        wgpu::BlendState { color, alpha }
    }
}

/// Handle de textura registrada no `Compositor2D`. `TextureId::WHITE` é 1×1 branco (usado pelos
/// quads sem textura).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(u32);

impl TextureId {
    pub const WHITE: Self = Self(0);

    /// Índice bruto (para chaves de cache de outros módulos).
    pub fn raw(self) -> u32 {
        self.0
    }
}

/// Instância de um quad (160 bytes). Layout idêntico ao `struct Inst` do WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct QuadInstance {
    pub center_half: [f32; 4],
    pub basis: [f32; 4],
    pub color: [f32; 4],
    pub color2: [f32; 4],
    pub border: [f32; 4],
    pub uv_rect: [f32; 4],
    pub clip: [f32; 4],
    pub shape: [f32; 4],
    pub extra: [f32; 4],
    pub mode: [u32; 4],
}

impl QuadInstance {
    /// Quad centrado em `center` (px de tela) com meio tamanho local `half`, transformado por
    /// `basis` = [m00, m10, m01, m11] (colunas X e Y). `scale` é o fator de escala uniforme da
    /// matriz (usado para manter ~1 px de antialiasing na tela).
    pub fn new(center: [f32; 2], half: [f32; 2], basis: [f32; 4], scale: f32) -> Self {
        let aa = 1.0 / scale.max(1e-3);
        Self {
            center_half: [center[0], center[1], half[0].max(0.0), half[1].max(0.0)],
            basis,
            color: [1.0, 1.0, 1.0, 1.0],
            color2: [1.0, 1.0, 1.0, 1.0],
            border: [0.0; 4],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            clip: [0.0, 0.0, -1.0, -1.0],
            // raio, borda, margem do quad (1 px de AA), raio do clip
            shape: [0.0, 0.0, aa, 0.0],
            // dir do gradiente (x, y), AA local, blur local
            extra: [1.0, 0.0, aa, 0.0],
            mode: [QuadKind::Solid as u32, GradientKind::None as u32, 0, 0],
        }
    }

    /// Perspectiva (plano girado em 3D). `kv`: profundidade relativa por px local do quad
    /// (w = 1 + kv·p); `off`: deslocamento local do centro deste quad até o pivô da projeção.
    /// Os dois vão como f16 (sobra precisão para px de tela).
    #[must_use]
    pub fn perspective(mut self, kv: [f32; 2], off: [f32; 2]) -> Self {
        self.mode[2] = pack_f16x2(kv);
        self.mode[3] = pack_f16x2(off);
        self
    }

    #[must_use]
    pub fn kind(mut self, kind: QuadKind) -> Self {
        self.mode[0] = kind as u32;
        self
    }

    /// Cor de preenchimento / tint, alpha reto (já com a opacidade aplicada).
    #[must_use]
    pub fn color(mut self, rgba: [f32; 4]) -> Self {
        self.color = rgba;
        self
    }

    /// Gradiente de `color` até `color2`. `dir` = direção local unitária (linear) ou ângulo
    /// de partida (sweep).
    #[must_use]
    pub fn gradient(mut self, kind: GradientKind, color2: [f32; 4], dir: [f32; 2]) -> Self {
        self.mode[1] = kind as u32;
        self.color2 = color2;
        self.extra[0] = dir[0];
        self.extra[1] = dir[1];
        self
    }

    /// Raio dos cantos em px locais (limitado ao menor meio tamanho no shader).
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        self.shape[0] = radius.max(0.0);
        self
    }

    /// Borda interna de `width` px locais.
    #[must_use]
    pub fn border(mut self, width: f32, rgba: [f32; 4]) -> Self {
        self.shape[1] = width.max(0.0);
        self.border = rgba;
        self
    }

    /// Região da textura (u0, v0, u1, v1).
    #[must_use]
    pub fn uv(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    /// Reflexo: uma faixa de luz que nasce em `from`, é `color` no meio do caminho e some em `to`
    /// (pontos locais, a partir do centro do quad). Fora da faixa o quad é transparente.
    #[must_use]
    pub fn sheen(mut self, from: [f32; 2], to: [f32; 2], color: [f32; 4]) -> Self {
        let clear = [color[0], color[1], color[2], 0.0];
        self = self.color(clear).gradient(GradientKind::Sheen, color, [to[0] - from[0], to[1] - from[1]]);
        self.uv_rect = [from[0], from[1], 1.0, 1.0];
        self
    }

    /// Máscara retangular arredondada em espaço de tela: centro, meio tamanho e raio (px).
    #[must_use]
    pub fn clip(mut self, center: [f32; 2], half: [f32; 2], radius: f32) -> Self {
        self.clip = [center[0], center[1], half[0].max(0.0), half[1].max(0.0)];
        self.shape[3] = radius.max(0.0);
        self
    }

    /// Sombra: meia-largura da transição em px locais; amplia o quad para caber o halo.
    #[must_use]
    pub fn shadow(mut self, blur_local: f32) -> Self {
        let blur = blur_local.max(0.0);
        self.mode[0] = QuadKind::Shadow as u32;
        self.extra[3] = blur;
        self.shape[2] = self.extra[2] + blur;
        self
    }
}

// ───────────────────────── Compositor2D ─────────────────────────

struct TextureEntry {
    bind_group: Option<wgpu::BindGroup>,
    /// Textura própria (imagens). `None` para views emprestadas (slots de texto).
    owned: Option<wgpu::Texture>,
    /// View da textura própria (o vidro óptico a usa como backdrop). `None` para views emprestadas:
    /// o dono (texto, vídeo) é quem entrega a view nesse caso.
    view: Option<wgpu::TextureView>,
    /// Muda a cada (re)associação do id a uma textura/view: chave de caches de bind group.
    version: u64,
    /// Id estável que aponta para outra textura (frame atual de um vídeo): trocar o alvo não
    /// muda a lista de desenho nem cria bind group. Resolvido em 1 nível.
    alias: Option<TextureId>,
}

pub struct Compositor2D {
    format: wgpu::TextureFormat,
    pipelines: [wgpu::RenderPipeline; BlendKind::COUNT],
    /// Escreve a cor de `set_blend_constant` por cima do que houver.
    erase: wgpu::RenderPipeline,
    canvas_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    textures: Vec<TextureEntry>,
    free: Vec<u32>,
    max_texture_dim: u32,
    next_version: u64,
    /// Gerador de mips (criado no 1º upload de imagem com mips).
    mipgen: Arc<OnceLock<crate::mipgen::MipGenerator>>,
    outbox: Arc<crate::turn::Outbox>,
    queue: wgpu::Queue,
}

fn image_texture(width: u32, height: u32, mips: u32) -> wgpu::TextureDescriptor<'static> {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    if mips > 1 {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    wgpu::TextureDescriptor {
        label: Some("nivra_c2d_image"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage,
        view_formats: &[],
    }
}

/// Imagem na GPU, com a cópia e os mips já enviados.
pub(crate) struct ReadyTexture(wgpu::Texture);

/// Prepara imagens em qualquer thread. Uma arte de tela cheia são 8 MB: criar a textura e copiar isso
/// custava um quadro inteiro a quem desenha.
#[derive(Clone)]
pub struct Uploader {
    device: wgpu::Device,
    /// Também a mantém viva: a wgpu não grava comandos depois que a fila acaba, e fechar o app no meio
    /// de um preparo derrubava a thread.
    queue: wgpu::Queue,
    mipgen: Arc<OnceLock<crate::mipgen::MipGenerator>>,
    outbox: Arc<crate::turn::Outbox>,
}

/// Pixels já na memória que a GPU lê. Ver [`Uploader::pixels`] e [`Compositor2D::put_pixels`].
pub struct Pixels {
    buffer: wgpu::Buffer,
    stride: u32,
    width: u32,
    height: u32,
}

impl Pixels {
    fn copy_to(&self, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.stride), rows_per_image: Some(self.height) },
            },
            texture.as_image_copy(),
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
    }
}

impl Uploader {
    /// Copia `rgba` (pré-multiplicado, `width`×`height`×4 bytes) para a memória que a GPU lê. `None` =
    /// tamanho errado ou GPU perdida.
    pub fn pixels(&self, width: u32, height: u32, rgba: &[u8]) -> Option<Pixels> {
        let row = Self::row(width, height, rgba)?;
        crate::gpu::survives(|| self.stage(width, height, row, |d| crate::turn::outside_frame(|| self.device.create_buffer(d)), rgba))
    }

    fn stage(&self, width: u32, height: u32, row: usize, create: impl FnOnce(&wgpu::BufferDescriptor<'_>) -> wgpu::Buffer, rgba: &[u8]) -> Pixels {
        // Cada linha da cópia começa num múltiplo de 256 bytes.
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
        let buffer = create(&wgpu::BufferDescriptor {
            label: Some("nivra_c2d_image"),
            size: (stride * height as usize) as u64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut out = buffer.slice(..).get_mapped_range_mut();
            for (to, from) in out.chunks_exact_mut(stride).zip(rgba.chunks_exact(row)) {
                to[..row].copy_from_slice(from);
            }
        }
        buffer.unmap();
        Pixels { buffer, stride: stride as u32, width, height }
    }

    /// Imagem com mips, para uma thread que não desenha. O envio também é feito aqui: ele espera o driver
    /// e solta memória, e isso custava um quadro a quem desenha.
    pub(crate) fn prepare(&self, width: u32, height: u32, rgba: &[u8]) -> Option<ReadyTexture> {
        // A cópia dos pixels é na memória já mapeada, sem trava nenhuma: pode cair em cima de um quadro.
        let pixels = self.pixels(width, height, rgba)?;
        let (texture, commands) = crate::turn::outside_frame(|| crate::trace::span("criar imagem", || self.record(&pixels)));
        self.send(commands, pixels);
        Some(ReadyTexture(texture))
    }

    /// Envia `commands` de uma thread que não desenha e solta `memory` quando a GPU acabar.
    pub(crate) fn send(&self, commands: wgpu::CommandBuffer, memory: impl Send + 'static) {
        crate::trace::span("enviar imagem", || self.outbox.send(&self.queue, commands));
        crate::images::release_after(&self.queue, memory);
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// O mesmo na thread de desenho, sem esperar a vez de ninguém.
    fn prepare_now(&self, width: u32, height: u32, rgba: &[u8]) -> Option<ReadyTexture> {
        let row = Self::row(width, height, rgba)?;
        let pixels = self.stage(width, height, row, |d| self.device.create_buffer(d), rgba);
        let (texture, commands) = self.record(&pixels);
        self.queue.submit([commands]);
        crate::images::release_after(&self.queue, pixels);
        Some(ReadyTexture(texture))
    }

    fn record(&self, pixels: &Pixels) -> (wgpu::Texture, wgpu::CommandBuffer) {
        let device = &self.device;
        let mips = 32 - pixels.width.max(pixels.height).leading_zeros();
        let texture = device.create_texture(&image_texture(pixels.width, pixels.height, mips));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nivra_c2d_image") });
        pixels.copy_to(&mut encoder, &texture);
        let mipgen = self.mipgen.get_or_init(|| crate::mipgen::MipGenerator::new(device));
        mipgen.generate(device, &mut encoder, &texture, wgpu::TextureFormat::Rgba8Unorm, mips);
        (texture, encoder.finish())
    }

    /// Bytes de uma linha. `None` = tamanho errado.
    fn row(width: u32, height: u32, rgba: &[u8]) -> Option<usize> {
        let row = width as usize * 4;
        (row > 0 && height > 0 && rgba.len() == row * height as usize).then_some(row)
    }
}

impl Compositor2D {
    /// `format` = formato da swapchain (a mesma para todos os `Canvas` deste compositor).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let canvas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nivra_c2d_canvas_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nivra_c2d_texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nivra_c2d_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            // Imagens têm mips (sem cintilar ao reduzir em parallax/escala); texto/vídeo têm 1.
            mipmap_filter: wgpu::FilterMode::Linear,
            // Só custa onde a imagem está inclinada (planos em perspectiva vistos de lado).
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nivra_compositor2d"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/compositor2d.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nivra_c2d_pipeline_layout"),
            bind_group_layouts: &[&canvas_layout, &texture_layout],
            push_constant_ranges: &[],
        });
        let make = |blend: BlendKind| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("nivra_c2d_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(blend.fragment()),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: (blend != BlendKind::Copy).then(|| blend.state()),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let pipelines = BlendKind::ALL.map(make);
        let constant = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Constant, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
        let erase = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nivra_c2d_erase"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nivra_c2d_erase"), bind_group_layouts: &[], push_constant_ranges: &[] })),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_erase"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_erase"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState { color: constant, alpha: constant }), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let mut this = Self {
            format,
            pipelines,
            erase,
            canvas_layout,
            texture_layout,
            sampler,
            textures: Vec::new(),
            free: Vec::new(),
            max_texture_dim: device.limits().max_texture_dimension_2d,
            mipgen: Arc::default(),
            outbox: Arc::default(),
            queue: queue.clone(),
            next_version: 1,
        };
        this.install_white(device, queue);
        this
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    fn install_white(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.textures.clear();
        self.free.clear();
        // Índice 0 reservado: `TextureId::WHITE`. Se a criação falhar, fica sem bind group e os
        // quads sólidos simplesmente não desenham (nunca chega a panicar).
        let id = self.create_texture_rgba(device, queue, 1, 1, &[255, 255, 255, 255]);
        if id.is_none() {
            self.textures.push(TextureEntry {
                bind_group: None,
                owned: None,
                view: None,
                version: 0,
                alias: None,
            });
        }
    }

    fn bump_version(&mut self) -> u64 {
        self.next_version = self.next_version.wrapping_add(1);
        self.next_version
    }

    /// View da textura **própria** de `id` (imagens). `None` para ids emprestados via `bind_view`
    /// (o dono da textura entrega a view) e para ids liberados.
    pub fn texture_view(&self, id: TextureId) -> Option<&wgpu::TextureView> {
        self.entry(id).and_then(|t| t.view.as_ref())
    }

    /// Versão atual da associação de `id` (muda quando o id passa a apontar para outra
    /// textura/view). `0` se desconhecido.
    pub fn texture_version(&self, id: TextureId) -> u64 {
        self.entry(id).map_or(0, |t| t.version)
    }

    /// Entrada de `id`, seguindo um alias (1 nível).
    fn entry(&self, id: TextureId) -> Option<&TextureEntry> {
        let entry = self.textures.get(id.0 as usize)?;
        match entry.alias {
            Some(target) => self.textures.get(target.0 as usize),
            None => Some(entry),
        }
    }

    /// Cria um id estável que desenha `target` (ver `set_alias`). Liberar com `release_texture`.
    pub fn create_alias(&mut self, target: TextureId) -> TextureId {
        let version = self.bump_version();
        self.insert_entry(TextureEntry {
            bind_group: None,
            owned: None,
            view: None,
            version,
            alias: Some(target),
        })
    }

    /// O conteúdo de `id` foi (ou será, antes do `present`) reescrito no lugar. Chame antes de
    /// `Renderer::finish`, em todo quadro em que ele mudar: sem isso, a tela guardada não o redesenha.
    pub fn touch(&mut self, id: TextureId) {
        let version = self.bump_version();
        if let Some(t) = self.textures.get_mut(id.0 as usize) {
            t.version = version;
        }
    }

    /// Redireciona o alias para outra textura. Sem alocação: a lista já gravada passa a desenhar
    /// o novo alvo no próximo passe (frame de vídeo sem rebuild 2D).
    pub fn set_alias(&mut self, alias: TextureId, target: TextureId) {
        if let Some(slot) = self.textures.get_mut(alias.0 as usize) {
            if slot.alias.is_some() {
                slot.alias = Some(target);
            }
        }
    }

    /// Maior lado de textura aceito pelo device.
    pub fn max_texture_dim(&self) -> u32 {
        self.max_texture_dim
    }

    fn bind_view_group(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nivra_c2d_texture"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    fn insert_entry(&mut self, entry: TextureEntry) -> TextureId {
        if let Some(index) = self.free.pop() {
            if let Some(slot) = self.textures.get_mut(index as usize) {
                *slot = entry;
                return TextureId(index);
            }
        }
        let index = u32::try_from(self.textures.len()).unwrap_or(u32::MAX);
        self.textures.push(entry);
        TextureId(index)
    }

    /// Cria uma textura RGBA8 (`Rgba8Unorm`, alpha **pré-multiplicado**) a partir de pixels da
    /// CPU. Só para assets estáticos (imagens); vídeo e texto nunca passam por aqui por frame.
    pub fn create_texture_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        premultiplied_rgba: &[u8],
    ) -> Option<TextureId> {
        self.create_texture_rgba_ext(device, queue, width, height, premultiplied_rgba, false)
    }

    /// Mostra `pixels` em `slot`: para uma imagem que muda várias vezes por segundo (tela capturada). Do
    /// mesmo tamanho, os pixels são trocados no lugar; senão a textura é refeita (sem mips). A cópia da
    /// memória já foi feita por [`Uploader::pixels`], em qualquer thread.
    pub fn put_pixels(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, slot: &mut Option<TextureId>, pixels: &Pixels) {
        let size = (pixels.width, pixels.height);
        let version = self.bump_version();
        let fits = slot.and_then(|id| self.textures.get_mut(id.0 as usize)).filter(|e| {
            e.owned.as_ref().is_some_and(|t| (t.width(), t.height(), t.mip_level_count()) == (size.0, size.1, 1))
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nivra_c2d_pixels") });
        if let Some((entry, texture)) = fits.and_then(|e| e.owned.clone().map(|t| (e, t))) {
            pixels.copy_to(&mut encoder, &texture);
            entry.version = version;
        } else {
            if let Some(old) = slot.take() {
                self.release_texture(old);
            }
            if size.0.max(size.1) > self.max_texture_dim {
                return;
            }
            let texture = device.create_texture(&image_texture(size.0, size.1, 1));
            pixels.copy_to(&mut encoder, &texture);
            *slot = Some(self.insert_owned(device, texture));
        }
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Como `create_texture_rgba`, com cadeia de mips gerada na GPU (imagens estáticas: evita
    /// cintilar quando reduzidas por escala/parallax).
    pub fn create_texture_rgba_mipped(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        premultiplied_rgba: &[u8],
    ) -> Option<TextureId> {
        self.create_texture_rgba_ext(device, queue, width, height, premultiplied_rgba, true)
    }

    fn create_texture_rgba_ext(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        premultiplied_rgba: &[u8],
        mipped: bool,
    ) -> Option<TextureId> {
        let expected = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if width == 0
            || height == 0
            || width > self.max_texture_dim
            || height > self.max_texture_dim
            || premultiplied_rgba.len() != expected
        {
            return None;
        }
        if mipped {
            let ready = self.uploader(device).prepare_now(width, height, premultiplied_rgba)?;
            return Some(self.adopt(device, ready));
        }
        let texture = device.create_texture(&image_texture(width, height, 1));
        queue.write_texture(
            texture.as_image_copy(),
            premultiplied_rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) },
            texture.size(),
        );
        Some(self.insert_owned(device, texture))
    }

    /// O que uma thread precisa para deixar uma imagem pronta para a GPU.
    pub fn uploader(&self, device: &wgpu::Device) -> Uploader {
        Uploader { device: device.clone(), queue: self.queue.clone(), mipgen: Arc::clone(&self.mipgen), outbox: Arc::clone(&self.outbox) }
    }

    /// Passa a usar uma imagem preparada por um [`Uploader`].
    pub(crate) fn adopt(&mut self, device: &wgpu::Device, ready: ReadyTexture) -> TextureId {
        self.insert_owned(device, ready.0)
    }

    fn insert_owned(&mut self, device: &wgpu::Device, texture: wgpu::Texture) -> TextureId {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.bind_view_group(device, &view);
        let version = self.bump_version();
        self.insert_entry(TextureEntry {
            bind_group: Some(bind_group),
            owned: Some(texture),
            view: Some(view),
            version,
            alias: None,
        })
    }

    /// Cria já o gerador de mips.
    pub(crate) fn warm_mips(&mut self, device: &wgpu::Device) {
        self.mipgen.get_or_init(|| crate::mipgen::MipGenerator::new(device));
    }

    /// Como `bind_view`, mas guarda a view: `texture_view(id)` passa a devolvê-la (o vidro óptico
    /// a usa como backdrop — saída 3D, frames de vídeo).
    pub fn bind_owned_view(
        &mut self,
        device: &wgpu::Device,
        existing: Option<TextureId>,
        view: wgpu::TextureView,
    ) -> TextureId {
        let id = self.bind_view(device, existing, &view);
        if let Some(slot) = self.textures.get_mut(id.0 as usize) {
            slot.view = Some(view);
        }
        id
    }

    /// Registra (ou atualiza, se `existing` for `Some`) uma view pertencente a outro módulo
    /// (ex.: textura de um slot de texto). O dono deve manter a textura viva enquanto o id for
    /// usado; ao realocar a textura, chame de novo para refazer o bind group.
    pub fn bind_view(
        &mut self,
        device: &wgpu::Device,
        existing: Option<TextureId>,
        view: &wgpu::TextureView,
    ) -> TextureId {
        let bind_group = self.bind_view_group(device, view);
        let version = self.bump_version();
        if let Some(id) = existing {
            if id != TextureId::WHITE {
                if let Some(slot) = self.textures.get_mut(id.0 as usize) {
                    slot.bind_group = Some(bind_group);
                    slot.owned = None;
                    slot.view = None;
                    slot.version = version;
                    slot.alias = None;
                    return id;
                }
            }
        }
        self.insert_entry(TextureEntry {
            bind_group: Some(bind_group),
            owned: None,
            view: None,
            version,
            alias: None,
        })
    }

    /// Libera a textura (o id pode ser reaproveitado). `WHITE` é ignorado.
    pub fn release_texture(&mut self, id: TextureId) {
        if id == TextureId::WHITE {
            return;
        }
        if let Some(slot) = self.textures.get_mut(id.0 as usize) {
            if slot.bind_group.is_some() || slot.owned.is_some() || slot.alias.is_some() {
                slot.bind_group = None;
                slot.owned = None;
                slot.view = None;
                slot.version = 0;
                slot.alias = None;
                self.free.push(id.0);
            }
        }
    }

    /// Cria o `Canvas` de uma saída. Chamar de novo após `Resized` não é necessário: o `Canvas`
    /// só precisa do novo tamanho em `Canvas::begin`.
    pub fn create_canvas(&self, device: &wgpu::Device) -> Canvas {
        Canvas::new(device, &self.canvas_layout)
    }

    /// Grava as instâncias de `canvas` (já enviadas por `Canvas::flush`) no passe.
    pub fn draw(&self, canvas: &Canvas, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with(canvas, pass, |_, _| {});
    }

    /// Como `draw`, mas chama `on_marker(pass, id)` no ponto exato (ordem Z) de cada marcador
    /// enfileirado com `Canvas::push_marker`. O callback pode trocar pipeline/bind groups à
    /// vontade (vidro óptico); o estado do compositor é restaurado depois.
    pub fn draw_with<F>(&self, canvas: &Canvas, pass: &mut wgpu::RenderPass<'_>, mut on_marker: F)
    where
        F: FnMut(&mut wgpu::RenderPass<'_>, u32),
    {
        self.draw_batches(canvas, 0..canvas.batches.len(), pass, &mut on_marker);
    }

    fn draw_batches<F>(&self, canvas: &Canvas, range: std::ops::Range<usize>, pass: &mut wgpu::RenderPass<'_>, on_marker: &mut F)
    where
        F: FnMut(&mut wgpu::RenderPass<'_>, u32),
    {
        let Some(batches) = canvas.batches.get(range).filter(|b| !b.is_empty()) else { return };
        pass.set_bind_group(0, &canvas.bind_group, &[]);
        let mut current: Option<BlendKind> = None;
        for batch in batches {
            if batch.marker != NO_MARKER {
                on_marker(pass, batch.marker);
                pass.set_bind_group(0, &canvas.bind_group, &[]);
                current = None;
                continue;
            }
            if current != Some(batch.blend) {
                pass.set_pipeline(&self.pipelines[batch.blend as usize]);
                current = Some(batch.blend);
            }
            let Some(group) = self.entry(batch.tex).and_then(|t| t.bind_group.as_ref()) else {
                continue;
            };
            pass.set_bind_group(1, group, &[]);
            pass.draw(0..4, batch.start..batch.end);
        }
    }

    /// Passe completo: limpa `view` com `clear` e desenha `canvas`.
    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        clear: [f32; 4],
        canvas: &Canvas,
    ) {
        self.render_with(encoder, view, clear, canvas, |_, _| {});
    }

    /// `render` com callback de marcadores (ver `draw_with`).
    pub fn render_with<F>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        clear: [f32; 4],
        canvas: &Canvas,
        on_marker: F,
    ) where
        F: FnMut(&mut wgpu::RenderPass<'_>, u32),
    {
        self.render_range_with(encoder, view, Some(clear), canvas, 0..canvas.batches.len(), on_marker);
    }

    /// Pontos de corte para vidro em camadas: `(índice do batch, nível)` onde o primeiro marcador
    /// de um nível maior que o atual aparece. O app renderiza cada trecho, copia o resultado e
    /// prepara os vidros daquele nível contra a cópia, para o blur pegar o que está logo atrás.
    pub fn level_cuts(&self, canvas: &Canvas, level_of: impl Fn(u32) -> u32) -> Vec<(usize, u32)> {
        let mut cuts = Vec::new();
        let mut cur = 0u32;
        for (i, b) in canvas.batches.iter().enumerate() {
            if b.marker != NO_MARKER {
                let l = level_of(b.marker);
                if l > cur {
                    cuts.push((i, l));
                    cur = l;
                }
            }
        }
        cuts
    }

    /// Número de batches (para fechar o último trecho de `render_range_with`).
    pub fn batch_count(&self, canvas: &Canvas) -> usize {
        canvas.batches.len()
    }

    /// Renderiza um intervalo de batches (`range`) em `view`, limpando com `clear` (ou mantendo
    /// o conteúdo anterior com `LoadOp::Load` quando `clear` é `None`). Usado tanto no passe final
    /// quanto na captura progressiva de múltiplos estágios de vidro intercalados com 3D/vídeo.
    pub fn render_range_with<F>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        clear: Option<[f32; 4]>,
        canvas: &Canvas,
        range: std::ops::Range<usize>,
        on_marker: F,
    ) where
        F: FnMut(&mut wgpu::RenderPass<'_>, u32),
    {
        self.render_area(encoder, view, clear, canvas, range, None, on_marker);
    }

    /// Como `render_range_with`, mexendo só nos pixels de `area`: o resto do alvo fica como estava.
    pub(crate) fn render_area<F>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        clear: Option<[f32; 4]>,
        canvas: &Canvas,
        range: std::ops::Range<usize>,
        area: Option<Area>,
        mut on_marker: F,
    ) where
        F: FnMut(&mut wgpu::RenderPass<'_>, u32),
    {
        let erase = clear.filter(|_| area.is_some());
        let clear = clear.filter(|_| area.is_none());
        let load = match clear {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color {
                r: f64::from(c[0]),
                g: f64::from(c[1]),
                b: f64::from(c[2]),
                a: f64::from(c[3]),
            }),
            None => wgpu::LoadOp::Load,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nivra_c2d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        if let Some([x0, y0, x1, y1]) = area {
            pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
        }
        // O `Clear` do passe ignora o recorte: aqui um triângulo escreve a mesma cor.
        if let Some([r, g, b, a]) = erase {
            pass.set_pipeline(&self.erase);
            pass.set_blend_constant(wgpu::Color { r: f64::from(r), g: f64::from(g), b: f64::from(b), a: f64::from(a) });
            pass.draw(0..3, 0..1);
        }
        let end = range.end.min(canvas.batches.len());
        self.draw_batches(canvas, range.start.min(end)..end, &mut pass, &mut on_marker);
    }

    /// Desenha em `view`, apagado em `area`, só os quads de `draws` (ver [`Canvas::between`]). O alvo pode
    /// ser menor que o canvas: a cena encolhe junto.
    pub(crate) fn render_picked(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, canvas: &Canvas, draws: &[Picked], area: Area) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nivra_c2d_between"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let [x0, y0, x1, y1] = area;
        pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
        pass.set_pipeline(&self.erase);
        pass.set_blend_constant(wgpu::Color::TRANSPARENT);
        pass.draw(0..3, 0..1);
        pass.set_bind_group(0, &canvas.bind_group, &[]);
        for d in draws {
            let Some(b) = canvas.batches.get(d.batch) else { continue };
            let Some(group) = self.entry(b.tex).and_then(|t| t.bind_group.as_ref()) else { continue };
            pass.set_pipeline(&self.pipelines[b.blend as usize]);
            pass.set_bind_group(1, group, &[]);
            pass.draw(0..4, d.start..d.end);
        }
    }

    /// Renderiza em `view` tudo que aparece **antes do primeiro marcador** (fundo, gradientes,
    /// imagem, vídeo, cena 3D e camadas abaixo do vidro) para servir de backdrop composto real
    /// do vidro óptico (sempre opaco e 1:1 com a viewport).
    pub fn render_before_first_marker(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        clear: [f32; 4],
        canvas: &Canvas,
    ) {
        let first = canvas.batches.iter().position(|b| b.marker != NO_MARKER).unwrap_or(canvas.batches.len());
        self.render_range_with(encoder, view, Some(clear), canvas, 0..first, |_, _| {});
    }
}

// ───────────────────────── Canvas ─────────────────────────

/// `marker` de um item/batch comum (não é um marcador).
const NO_MARKER: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct DrawItem {
    z: u32,
    seq: u32,
    blend: BlendKind,
    tex: TextureId,
    inst: QuadInstance,
    /// `NO_MARKER` ou id de um ponto de callback (não gera instância).
    marker: u32,
}

#[derive(Clone, Copy, PartialEq)]
struct Batch {
    blend: BlendKind,
    tex: TextureId,
    start: u32,
    end: u32,
    marker: u32,
}

/// Quads seguidos de um batch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Picked {
    batch: usize,
    start: u32,
    end: u32,
}

/// Cor única (reta) que o quad põe em toda a `area` da tela: `Some` com alpha 0 quando é só o miolo
/// vazio de um contorno.
fn flat_over(q: &QuadInstance, blend: BlendKind, area: [f32; 4]) -> Option<[f32; 4]> {
    let upright = q.basis[1] == 0.0 && q.basis[2] == 0.0 && q.basis[0] > 0.0 && q.basis[3] > 0.0;
    let plain = q.mode[0] == QuadKind::Solid as u32 && q.mode[1] == GradientKind::None as u32 && q.mode[2] == 0 && blend == BlendKind::Normal;
    if !upright || !plain {
        return None;
    }
    let inside = |c: [f32; 2], h: [f32; 2], radius: f32, inset: f32| {
        let r = radius.clamp(0.0, h[0].min(h[1]));
        [[0, 1], [2, 1], [0, 3], [2, 3]].iter().all(|&[x, y]| {
            let d = [(area[x] - c[0]).abs() - h[0] + r, (area[y] - c[1]).abs() - h[1] + r];
            d[0].max(0.0).hypot(d[1].max(0.0)) + d[0].max(d[1]).min(0.0) - r <= -inset
        })
    };
    let (kx, ky) = (q.basis[0], q.basis[3]);
    let [cx, cy, hx, hy] = q.center_half;
    let k = kx.max(ky);
    let clipped = q.clip[2] >= 0.0 && !inside([q.clip[0], q.clip[1]], [q.clip[2], q.clip[3]], q.shape[3], 1.0);
    (!clipped && inside([cx, cy], [hx * kx, hy * ky], q.shape[0] * k, q.shape[1] * k + 2.0)).then_some(q.color)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalsRaw {
    viewport: [f32; 2],
    _pad: [f32; 2],
}

const INITIAL_CAPACITY: usize = 256;

/// Contador global monotônico de versões de `BackdropTarget`: garante que nenhum `Canvas` novo
/// (ex.: após `rebuild_outputs`, segundo monitor ou `render_clean_snapshot`) reutilize o mesmo
/// `version` de um `BackdropTarget` anterior no cache de bind groups do `GlassRenderer`/`BlurPyramid`.
static NEXT_BACKDROP_VERSION: AtomicU64 = AtomicU64::new(1);

/// Estágio contíguo de marcadores de vidro em `Canvas::batches` (pré-calculado em `Canvas::flush`).
/// Cenas com vidro antes e depois de 3D/vídeo/texto (ex.: texto de vidro atrás do 3D + relógio de
/// vidro na frente do 3D) geram ≥2 estágios, permitindo captura progressiva do backdrop sem alocar.
#[derive(Clone, Debug)]
pub struct GlassStage {
    pub pre_batches: std::ops::Range<usize>,
    pub marker_batches: std::ops::Range<usize>,
    pub markers: std::ops::Range<usize>,
}

/// Textura offscreen que captura o fundo composto (gradiente + imagem + vídeo + cena 3D) logo
/// abaixo do vidro óptico desta saída. Só é alocada quando a cena contém vidro.
pub struct BackdropTarget {
    pub size: (u32, u32),
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub version: u64,
}

/// Um desenho da lista, na ordem: o que o identifica além da instância.
#[derive(Clone, Copy, PartialEq)]
struct Drawn {
    blend: BlendKind,
    tex: TextureId,
    version: u64,
    marker: bool,
    /// Índice da instância (marcadores não têm).
    inst: usize,
}

pub struct Canvas {
    viewport: (u32, u32),
    globals: wgpu::Buffer,
    instances: wgpu::Buffer,
    capacity: usize,
    bind_group: wgpu::BindGroup,
    items: Vec<DrawItem>,
    gpu_instances: Vec<QuadInstance>,
    batches: Vec<Batch>,
    seq: u32,
    /// Versão da cena com que a lista foi construída (controlada por quem monta a cena).
    pub built_version: u64,
    /// Tamanho (px) e escala de UI da última construção.
    pub built_size: (u32, u32),
    pub built_scale: f32,
    /// Vidros ópticos desta saída (cada um é um marcador na ordem Z; ver `core::glass`).
    pub glass: Option<GlassLayer>,
    /// Backdrop composto capturado abaixo do vidro desta saída (sob demanda).
    pub backdrop: Option<BackdropTarget>,
    /// Cópia de leitura do backdrop para cenas com múltiplos estágios de vidro intercalados.
    pub backdrop_snap: Option<BackdropTarget>,
    /// Estágios contíguos de vidro pré-calculados em `flush` (0 alocação por frame).
    pub glass_stages: Vec<GlassStage>,
    pub stage_markers: Vec<u32>,
    pub post_glass_batches: std::ops::Range<usize>,
    /// Contador do conteúdo do backdrop composto (cache do `BlurPyramid`).
    pub backdrop_token: u64,
    /// Último `live_token` já capturado em `backdrop`.
    pub last_live_token: u64,
    /// Marcadores (vidro) empurrados desde o `begin` (detecta subárvores "rígidas").
    markers: u32,
    /// `seq` de cada instância em `gpu_instances` (a ordem muda no sort do `flush`).
    gpu_seq: Vec<u32>,
    /// Cópia das instâncias do último `flush`: base sem deriva para os deltas e o que está na GPU.
    base_instances: Vec<QuadInstance>,
    /// `transform_range` mexeu nas instâncias: a GPU pode não ter mais a cópia de `base_instances`.
    moved: bool,
    /// Índices de `items` na ordem de desenho (os itens são grandes demais para o sort mover).
    order: Vec<(u32, u32, u32)>,
    /// Lotes e versões das texturas deles no `flush` anterior.
    last_batches: Vec<Batch>,
    versions: Vec<u64>,
    last_versions: Vec<u64>,
    last_viewport: (u32, u32),
    /// O que o último `flush` mudou, fora os vidros.
    damage: Damage,
}

impl Canvas {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nivra_c2d_globals"),
            size: mem::size_of::<GlobalsRaw>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (instances, bind_group) = Self::alloc_instances(device, layout, &globals, INITIAL_CAPACITY);
        Self {
            viewport: (1, 1),
            globals,
            instances,
            capacity: INITIAL_CAPACITY,
            bind_group,
            items: Vec::with_capacity(INITIAL_CAPACITY),
            gpu_instances: Vec::with_capacity(INITIAL_CAPACITY),
            batches: Vec::with_capacity(64),
            seq: 0,
            built_version: u64::MAX,
            built_size: (0, 0),
            built_scale: 0.0,
            glass: None,
            backdrop: None,
            backdrop_snap: None,
            glass_stages: Vec::new(),
            stage_markers: Vec::new(),
            post_glass_batches: 0..0,
            backdrop_token: 0,
            last_live_token: u64::MAX,
            markers: 0,
            gpu_seq: Vec::with_capacity(INITIAL_CAPACITY),
            base_instances: Vec::with_capacity(INITIAL_CAPACITY),
            moved: false,
            order: Vec::with_capacity(INITIAL_CAPACITY),
            last_batches: Vec::with_capacity(64),
            versions: Vec::with_capacity(64),
            last_versions: Vec::with_capacity(64),
            last_viewport: (0, 0),
            damage: Damage::All,
        }
    }

    /// Área dos quads que o último `flush` mudou (os vidros são de quem os guarda).
    /// O que aparece na `area` da tela desenhado depois do marcador `first` e antes de `to`, para o vidro
    /// `to` borrar. Acrescenta os quads a `draws` e devolve a identidade deles (0 = nenhum) e a cor chapada
    /// (pré-multiplicada) que cobre a área toda entre `under` e o primeiro deles: um véu sobre o painel,
    /// que não precisa ser borrado.
    pub(crate) fn between(&self, first: u32, under: u32, to: u32, area: [f32; 4], draws: &mut Vec<Picked>) -> (u64, [f32; 4]) {
        use crate::glass::{hash_bytes, hash_combine};
        let (mut flat, mut hash) = ([0.0f32; 4], 0u64);
        let (mut on, mut near) = (false, false);
        let from = draws.len();
        for (i, b) in self.batches.iter().enumerate() {
            if b.marker != NO_MARKER {
                on |= b.marker == first;
                near |= b.marker == under;
                if b.marker == to {
                    break;
                }
                continue;
            }
            if !on {
                continue;
            }
            for n in b.start..b.end {
                let Some(q) = self.gpu_instances.get(n as usize) else { break };
                let outside = |d: [f32; 4]| d[2] <= area[0] || d[3] <= area[1] || d[0] >= area[2] || d[1] >= area[3];
                match quad_bounds(q) {
                    Damage::None => continue,
                    Damage::Part(d) if outside(d) => continue,
                    _ => {}
                }
                match flat_over(q, b.blend, area) {
                    Some(c) if c[3] <= 0.0 => continue,
                    // O que fica sob um vidro do meio já entrou na cor dele.
                    Some(_) if !near => continue,
                    Some(c) if draws.len() == from => {
                        let keep = 1.0 - c[3];
                        flat = [c[0] * c[3] + flat[0] * keep, c[1] * c[3] + flat[1] * keep, c[2] * c[3] + flat[2] * keep, c[3] + flat[3] * keep];
                        continue;
                    }
                    _ => {}
                }
                hash = hash_combine(hash_combine(hash, hash_bytes(bytemuck::bytes_of(q))), self.versions.get(i).copied().unwrap_or(0));
                hash = hash_combine(hash, u64::from(b.tex.raw()) << 8 | b.blend as u64).max(1);
                match draws[from..].last_mut() {
                    Some(d) if d.batch == i && d.end == n => d.end = n + 1,
                    _ => draws.push(Picked { batch: i, start: n, end: n + 1 }),
                }
            }
        }
        (hash, flat)
    }

    pub(crate) fn damage(&self) -> Damage {
        self.damage
    }

    /// Compara as duas listas desenho a desenho. Iguais no começo e no fim, só o miolo mudou.
    fn diff(&self) -> Damage {
        fn list<'a>(batches: &'a [Batch], versions: &'a [u64]) -> impl Iterator<Item = Drawn> + 'a {
            batches.iter().zip(versions).flat_map(|(b, &version)| {
                let marker = b.marker != NO_MARKER;
                let range = if marker { b.start..b.start.saturating_add(1) } else { b.start..b.end };
                range.map(move |i| Drawn { blend: b.blend, tex: b.tex, version, marker, inst: i as usize })
            })
        }
        let old: Vec<Drawn> = list(&self.last_batches, &self.last_versions).collect();
        let new: Vec<Drawn> = list(&self.batches, &self.versions).collect();
        let (was, is) = (&self.base_instances, &self.gpu_instances);
        let same = |a: &Drawn, b: &Drawn| {
            Drawn { inst: 0, ..*a } == Drawn { inst: 0, ..*b }
                && (a.marker || was.get(a.inst).map(bytemuck::bytes_of) == is.get(b.inst).map(bytemuck::bytes_of))
        };
        let mut damage = Damage::None;
        let mut add = |d: &Drawn, from: &[QuadInstance]| {
            damage.add(match from.get(d.inst) {
                Some(q) if !d.marker => quad_bounds(q),
                // Um vidro entrou, saiu ou trocou de lugar na ordem.
                _ => Damage::All,
            });
        };
        if old.len() == new.len() {
            for (a, b) in old.iter().zip(&new).filter(|(a, b)| !same(a, b)) {
                add(a, was);
                add(b, is);
            }
        } else {
            let head = old.iter().zip(&new).take_while(|(a, b)| same(a, b)).count();
            let (old, new) = (&old[head..], &new[head..]);
            let tail = old.iter().rev().zip(new.iter().rev()).take_while(|(a, b)| same(a, b)).count();
            old[..old.len() - tail].iter().for_each(|d| add(d, was));
            new[..new.len() - tail].iter().for_each(|d| add(d, is));
        }
        damage
    }

    /// Aloca ou reutiliza a textura de backdrop composto no tamanho `(w, h)`. Devolve `true` se
    /// a textura foi recriada (forçando nova captura).
    pub fn ensure_backdrop(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> bool {
        let size = (size.0.max(1), size.1.max(1));
        if self.backdrop.as_ref().is_some_and(|b| b.size == size) {
            return false;
        }
        self.backdrop = None;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nivra_glass_composited_backdrop"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let version = NEXT_BACKDROP_VERSION.fetch_add(1, Ordering::Relaxed);
        self.backdrop = Some(BackdropTarget {
            size,
            texture,
            view,
            version,
        });
        true
    }

    /// Aloca sob demanda a cópia de leitura do backdrop para cenas com ≥2 estágios de vidro
    /// separados por 3D/vídeo/imagem/texto.
    pub fn ensure_backdrop_snap(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> bool {
        let size = (size.0.max(1), size.1.max(1));
        if self.backdrop_snap.as_ref().is_some_and(|b| b.size == size) {
            return false;
        }
        self.backdrop_snap = None;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nivra_glass_backdrop_snap"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let version = NEXT_BACKDROP_VERSION.fetch_add(1, Ordering::Relaxed);
        self.backdrop_snap = Some(BackdropTarget {
            size,
            texture,
            view,
            version,
        });
        true
    }

    pub fn release_backdrop(&mut self) {
        self.backdrop = None;
        self.backdrop_snap = None;
    }

    /// Próximo `seq` (início/fim do intervalo de uma subárvore).
    pub fn next_seq(&self) -> u32 {
        self.seq
    }

    /// Marcadores empurrados desde o `begin`.
    pub fn marker_count(&self) -> u32 {
        self.markers
    }

    /// Volta instâncias ao estado do último rebuild (base dos deltas).
    pub fn reset_to_base(&mut self) {
        if self.base_instances.len() == self.gpu_instances.len() {
            self.gpu_instances.copy_from_slice(&self.base_instances);
        }
    }

    /// Aplica `p' = lin·p + t` (espaço de tela) às instâncias com `seq` no intervalo e às regiões
    /// tocáveis. `false` se alguma instância tem recorte (clip) e `lin` não é identidade: o
    /// recorte é alinhado à tela e precisa do rebuild.
    pub fn transform_range(
        &mut self,
        seq: &std::ops::Range<u32>,
        lin: [f32; 4],
        t: [f32; 2],
    ) -> bool {
        let pure_translation = (lin[0] - 1.0).abs() < 1e-6
            && lin[1].abs() < 1e-6
            && lin[2].abs() < 1e-6
            && (lin[3] - 1.0).abs() < 1e-6;
        self.moved = true;
        for (inst, s) in self.gpu_instances.iter_mut().zip(self.gpu_seq.iter()) {
            if !seq.contains(s) {
                continue;
            }
            let c = [inst.center_half[0], inst.center_half[1]];
            inst.center_half[0] = lin[0] * c[0] + lin[2] * c[1] + t[0];
            inst.center_half[1] = lin[1] * c[0] + lin[3] * c[1] + t[1];
            let b = inst.basis;
            inst.basis = [
                lin[0] * b[0] + lin[2] * b[1],
                lin[1] * b[0] + lin[3] * b[1],
                lin[0] * b[2] + lin[2] * b[3],
                lin[1] * b[2] + lin[3] * b[3],
            ];
            if inst.clip[2] >= 0.0 {
                if !pure_translation {
                    return false;
                }
                inst.clip[0] += t[0];
                inst.clip[1] += t[1];
            }
        }
        true
    }

    /// Envia as instâncias atuais (após `transform_range`) sem refazer lotes.
    pub fn upload_instances(&self, queue: &wgpu::Queue) {
        if !self.gpu_instances.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.gpu_instances));
        }
    }

    fn alloc_instances(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        globals: &wgpu::Buffer,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nivra_c2d_instances"),
            size: (capacity * mem::size_of::<QuadInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nivra_c2d_canvas"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instances.as_entire_binding(),
                },
            ],
        });
        (instances, bind_group)
    }

    /// Inicia uma nova lista de desenho para um alvo de `width`×`height` px.
    pub fn begin(&mut self, width: u32, height: u32) {
        self.viewport = (width.max(1), height.max(1));
        self.items.clear();
        self.seq = 0;
        self.markers = 0;
    }

    /// Enfileira um quad. A ordem final é `(z, ordem de chamada)`: Z maior fica por cima.
    pub fn push(&mut self, z: u32, blend: BlendKind, tex: TextureId, inst: QuadInstance) {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        self.items.push(DrawItem {
            z,
            seq,
            blend,
            tex,
            inst,
            marker: NO_MARKER,
        });
    }

    /// Enfileira um ponto de callback na ordem Z (`Compositor2D::draw_with`). `id` deve ser
    /// diferente de `u32::MAX`. Usado pelo vidro óptico, que desenha com pipeline próprio.
    pub fn push_marker(&mut self, z: u32, id: u32) {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        self.markers = self.markers.wrapping_add(1);
        self.items.push(DrawItem {
            z,
            seq,
            blend: BlendKind::Normal,
            tex: TextureId::WHITE,
            inst: QuadInstance::zeroed(),
            marker: id,
        });
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Botão apertado: encolhe em torno do centro tudo o que está dentro de `rect` (x, y, w, h em
    /// px) nas camadas `z`, como o `graphicsLayer` do Compose, e clareia com um véu `veil`.
    pub fn press(&mut self, rect: [f32; 4], z: (u32, u32), margin: f32, scale: f32, veil: f32) {
        let (cx, cy) = (rect[0] + rect[2] * 0.5, rect[1] + rect[3] * 0.5);
        let (hw, hh) = (rect[2] * 0.5, rect[3] * 0.5);
        // Fundo do botão (o maior quad que cabe nele): dá o raio e a camada do véu.
        let mut back: Option<(f32, f32, u32)> = None;
        for i in &mut self.items {
            if i.marker != NO_MARKER || i.z < z.0 || i.z > z.1 {
                continue;
            }
            let [x, y, w, h] = i.inst.center_half;
            if (x - cx).abs() > hw || (y - cy).abs() > hh || w > hw + margin || h > hh + margin {
                continue;
            }
            if w <= hw + 1.0 && h <= hh + 1.0 {
                let area = w * h;
                let top = back.map_or(i.z, |b| b.2.max(i.z));
                if back.is_none_or(|b| area > b.0) {
                    back = Some((area, i.inst.shape[0], top));
                } else if let Some(b) = &mut back {
                    b.2 = top;
                }
            }
            i.inst.center_half = [cx + (x - cx) * scale, cy + (y - cy) * scale, w * scale, h * scale];
        }
        if let Some((area, radius, top)) = back.filter(|_| veil > 0.002) {
            if area >= hw * hh * 0.6 {
                let q = QuadInstance::new([cx, cy], [hw * scale, hh * scale], [1.0, 0.0, 0.0, 1.0], 1.0)
                    .radius(radius * scale)
                    .color([1.0, 1.0, 1.0, veil]);
                self.push(top, BlendKind::Normal, TextureId::WHITE, q);
            }
        }
    }

    /// Multiplica a opacidade dos quads enfileirados de `from` em diante (entrada de conteúdo).
    pub fn fade_from(&mut self, from: usize, a: f32) {
        for i in self.items.iter_mut().skip(from) {
            i.inst.color[3] *= a;
            i.inst.color2[3] *= a;
            i.inst.border[3] *= a;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Ordena por Z, agrupa em batches (mesmo blend + textura) e envia à GPU. O buffer só é
    /// recriado se a lista passou a ser maior que a capacidade (mudança de cena, não por frame).
    ///
    /// `false` se a lista saiu igual à do `flush` anterior: mesmos quads, na mesma ordem, com as
    /// mesmas texturas. Não vê o que há dentro dos marcadores nem texturas reescritas no lugar.
    pub fn flush(&mut self, compositor: &Compositor2D, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        // (z, seq) é único: o sort instável não aloca e ainda é determinístico.
        self.order.clear();
        self.order.extend(self.items.iter().zip(0u32..).map(|(item, i)| (item.z, item.seq, i)));
        self.order.sort_unstable();

        self.gpu_instances.clear();
        self.gpu_seq.clear();
        mem::swap(&mut self.batches, &mut self.last_batches);
        self.batches.clear();
        for &(_, _, i) in &self.order {
            let item = &self.items[i as usize];
            let index = u32::try_from(self.gpu_instances.len()).unwrap_or(u32::MAX);
            if item.marker != NO_MARKER {
                self.batches.push(Batch {
                    blend: item.blend,
                    tex: item.tex,
                    start: index,
                    end: index,
                    marker: item.marker,
                });
                continue;
            }
            self.gpu_instances.push(item.inst);
            self.gpu_seq.push(item.seq);
            match self.batches.last_mut() {
                Some(last)
                    if last.marker == NO_MARKER
                        && last.blend == item.blend
                        && last.tex == item.tex =>
                {
                    last.end = index.saturating_add(1);
                }
                _ => self.batches.push(Batch {
                    blend: item.blend,
                    tex: item.tex,
                    start: index,
                    end: index.saturating_add(1),
                    marker: NO_MARKER,
                }),
            }
        }

        mem::swap(&mut self.versions, &mut self.last_versions);
        self.versions.clear();
        self.versions.extend(self.batches.iter().map(|b| compositor.texture_version(b.tex)));

        self.glass_stages.clear();
        self.stage_markers.clear();
        let mut cursor = 0usize;
        let total = self.batches.len();
        while cursor < total {
            let pre_start = cursor;
            while cursor < total && self.batches[cursor].marker == NO_MARKER {
                cursor += 1;
            }
            let pre_end = cursor;
            if cursor >= total {
                self.post_glass_batches = pre_start..pre_end;
                break;
            }
            let mk_batch_start = cursor;
            let mk_idx_start = self.stage_markers.len();
            while cursor < total && self.batches[cursor].marker != NO_MARKER {
                self.stage_markers.push(self.batches[cursor].marker);
                cursor += 1;
            }
            let mk_batch_end = cursor;
            let mk_idx_end = self.stage_markers.len();
            self.glass_stages.push(GlassStage {
                pre_batches: pre_start..pre_end,
                marker_batches: mk_batch_start..mk_batch_end,
                markers: mk_idx_start..mk_idx_end,
            });
            self.post_glass_batches = cursor..total;
        }

        let same_quads = !self.moved && bytemuck::cast_slice::<_, u8>(&self.gpu_instances) == bytemuck::cast_slice::<_, u8>(&self.base_instances);
        let same_size = self.viewport == self.last_viewport;
        // O id do marcador muda com o que é desenhado em outros canvas: vale só a posição dele.
        let same_batches = self.batches.len() == self.last_batches.len()
            && self.batches.iter().zip(&self.last_batches).all(|(a, b)| {
                Batch { marker: NO_MARKER, ..*a } == Batch { marker: NO_MARKER, ..*b } && (a.marker == NO_MARKER) == (b.marker == NO_MARKER)
            });
        let changed = !(same_quads && same_size && same_batches && self.versions == self.last_versions);
        self.damage = if !changed {
            Damage::None
        } else if self.moved || !same_size {
            Damage::All
        } else {
            self.diff()
        };

        if self.gpu_instances.len() > self.capacity {
            let capacity = self.gpu_instances.len().next_power_of_two();
            let (buffer, bind_group) =
                Self::alloc_instances(device, &compositor.canvas_layout, &self.globals, capacity);
            self.instances = buffer;
            self.bind_group = bind_group;
            self.capacity = capacity;
        }
        if !same_quads {
            if !self.gpu_instances.is_empty() {
                queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.gpu_instances));
            }
            self.base_instances.clear();
            self.base_instances.extend_from_slice(&self.gpu_instances);
            self.moved = false;
        }
        if !same_size {
            let globals = GlobalsRaw {
                viewport: [self.viewport.0 as f32, self.viewport.1 as f32],
                _pad: [0.0; 2],
            };
            queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
            self.last_viewport = self.viewport;
        }
        changed
    }
}

/// Empacota dois f32 como f16 (igual a `unpack2x16float` do WGSL: x nos 16 bits baixos).
fn pack_f16x2(v: [f32; 2]) -> u32 {
    u32::from(f32_to_f16(v[0])) | (u32::from(f32_to_f16(v[1])) << 16)
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let half = sign | ((e as u16) << 10) | (man >> 13) as u16;
    // Arredonda para o mais próximo (o carry pode subir o expoente, o que é o certo).
    if man & 0x1000 != 0 { half + 1 } else { half }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fechar o app com imagens ainda sendo preparadas não pode derrubar a thread delas.
    #[test]
    fn preparo_sobrevive_ao_fim_do_renderer() {
        let Ok(gpu) = crate::gpu::GpuContext::new_headless() else { return };
        let compositor = Compositor2D::new(gpu.device(), gpu.queue(), wgpu::TextureFormat::Rgba8Unorm);
        let up = compositor.uploader(gpu.device());
        drop((compositor, gpu));
        std::thread::spawn(move || assert!(up.prepare(64, 64, &[255; 64 * 64 * 4]).is_some())).join().unwrap();
    }
}
