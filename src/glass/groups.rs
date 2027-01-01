//! API pública do vidro: parâmetros, backdrop e a lista de vidros por saída.

#[allow(unused_imports)]
use crate::damage::{Area, Damage};
use super::*;

// ───────────────────────── API pública: parâmetros e lista ─────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GlassMode {
    /// Placa retangular arredondada (SDF analítico).
    #[default]
    Plate,
    /// Texto: normais derivadas da máscara dos glifos.
    Glyph,
}

/// Backdrop do vidro: mídia de fundo cobrindo a viewport inteira.
#[derive(Clone, Copy, Debug)]
pub struct GlassBackdrop {
    /// Textura no `Compositor2D` (imagem própria ou frame de vídeo registrado com `bind_view`).
    pub texture: TextureId,
    /// Tamanho da textura em texels.
    pub size: (u32, u32),
    /// Região da textura que cobre a viewport (cover): `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Texels da fonte por px de tela (1 / fator de cover), para converter o blur.
    pub src_per_screen_px: f32,
    /// Identidade do conteúdo (hash do caminho/asset ou do vídeo).
    pub content_hash: u64,
    /// `true` para vídeo/cena viva: o blur é refeito a cada `frame_token` novo.
    pub live: bool,
    /// `true` para imagem/vídeo opacos (força alpha = 1); `false` para cena 3D transparente.
    pub opaque: bool,
}

/// Parâmetros ópticos já em **px físicos** (escala de UI aplicada). Equivalentes diretos de
/// Parâmetros ópticos do vidro.
#[derive(Clone, Copy, Debug)]
pub struct GlassParams {
    pub blur_px: f32,
    pub refraction_px: f32,
    pub bevel_px: f32,
    pub radius_px: f32,
    pub chroma_px: f32,
    pub frost: f32,
    pub tint: [f32; 3],
    pub noise: f32,
    pub specular: f32,
    pub border: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub opacity: f32,
    /// Direção da luz em graus no espaço top-down (225° ≈ luz no canto superior esquerdo).
    pub light_angle_deg: f32,
    /// Pigmento do texto (rgb + alpha), só no modo glifo.
    pub pigment: [f32; 4],
}

impl Default for GlassParams {
    fn default() -> Self {
        Self {
            blur_px: 0.0,
            refraction_px: 0.0,
            bevel_px: 12.0,
            radius_px: 0.0,
            chroma_px: 0.0,
            frost: 0.0,
            tint: [1.0; 3],
            noise: 0.0,
            specular: 0.0,
            border: 0.0,
            brightness: 1.0,
            contrast: 1.0,
            saturation: 1.0,
            opacity: 1.0,
            light_angle_deg: 229.0,
            pigment: [1.0, 1.0, 1.0, 0.0],
        }
    }
}

/// Máscara do texto para o modo glifo.
#[derive(Clone, Debug)]
pub struct GlyphSource {
    /// Chave do slot de texto (a mesma do `TextSystem`), compartilhada sem alocar por quadro.
    pub key: Arc<str>,
    /// Muda quando o texto/fonte/tamanho/textura muda (invalida o mapa de normais).
    pub token: u64,
    /// Região útil da máscara em px (tamanho do quad do texto).
    pub size: (u32, u32),
    pub bevel_px: f32,
}

#[derive(Clone, Debug)]
pub struct GlassDraw {
    pub mode: GlassMode,
    pub backdrop: GlassBackdrop,
    pub params: GlassParams,
    /// Centro em px de tela e meio tamanho local (px).
    pub center: [f32; 2],
    pub half: [f32; 2],
    /// Base afim `[m00, m10, m01, m11]` da camada (rotação/escala).
    pub basis: [f32; 4],
    pub glyph: Option<GlyphSource>,
}

impl GlassDraw {
    /// Força do desfoque em texels da fonte.
    pub(super) fn sigma(&self) -> f32 {
        if self.params.blur_px.is_finite() && self.params.blur_px > MIN_BLUR_PX {
            self.params.blur_px * self.backdrop.src_per_screen_px * SIGMA_PER_BLUR_PX
        } else {
            0.0
        }
    }

    /// Parte do fundo que este vidro lê, em texels, contando o desvio da lente.
    pub(super) fn source_area(&self, viewport: (u32, u32)) -> Area {
        let (b, p, bg) = (self.basis, &self.params, &self.backdrop);
        let bend = fin(p.refraction_px, 0.0).abs() * 2.2 + fin(p.chroma_px, 0.0).abs() * 4.0 + 3.0;
        let (vw, vh) = (viewport.0.max(1) as f32, viewport.1.max(1) as f32);
        let axis = |c: f32, e: f32, v: f32, uv: (f32, f32), size: u32| {
            let (lo, hi) = ((c - e).clamp(0.0, v), (c + e).clamp(0.0, v));
            if hi <= lo {
                return (0, 0);
            }
            let at = |x: f32| (uv.0 + x / v * (uv.1 - uv.0)).clamp(0.0, 1.0) * size as f32;
            let (a, b) = (at(lo), at(hi));
            (a.min(b).floor() as u32, (a.max(b).ceil() as u32).min(size))
        };
        let ex = b[0].abs() * self.half[0] + b[2].abs() * self.half[1] + bend;
        let ey = b[1].abs() * self.half[0] + b[3].abs() * self.half[1] + bend;
        let (x0, x1) = axis(self.center[0], ex, vw, (bg.uv_rect[0], bg.uv_rect[2]), bg.size.0);
        let (y0, y1) = axis(self.center[1], ey, vh, (bg.uv_rect[1], bg.uv_rect[3]), bg.size.1);
        [x0, y0, x1, y1]
    }
}

/// Instância GPU (192 B). Layout idêntico ao `struct Inst` de `glass.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct GlassInstance {
    pub(super) xf: [f32; 4],
    pub(super) geo: [f32; 4],
    pub(super) bg: [f32; 4],
    pub(super) p0: [f32; 4],
    pub(super) p1: [f32; 4],
    pub(super) p2: [f32; 4],
    pub(super) p3: [f32; 4],
    pub(super) tint: [f32; 4],
    pub(super) pigment: [f32; 4],
    /// Desfoque leve (ver `Plan::shader`); tudo zero no clássico.
    pub(super) lean: [f32; 4],
    /// x = 1 + índice do vidro logo atrás deste, no desfoque leve; y = leitura do que há entre os dois.
    pub(super) under: [f32; 4],
    /// Cor chapada entre os dois, pré-multiplicada.
    pub(super) flat: [f32; 4],
}

impl GlassInstance {
    pub(super) fn from_draw(d: &GlassDraw, lean: bool, under: &Under) -> Self {
        let p = &d.params;
        let light = fin(p.light_angle_deg, 229.0).to_radians();
        let glyph = d.mode == GlassMode::Glyph;
        Self {
            xf: d.basis.map(|v| fin(v, 0.0)),
            geo: [
                fin(d.center[0], 0.0),
                fin(d.center[1], 0.0),
                fin(d.half[0], 0.0).max(0.0),
                fin(d.half[1], 0.0).max(0.0),
            ],
            bg: d.backdrop.uv_rect,
            p0: [
                blur_mix(p.blur_px),
                fin(p.refraction_px, 0.0),
                fin(p.bevel_px, 12.0),
                fin(p.radius_px, 0.0).max(0.0),
            ],
            p1: [
                fin(p.chroma_px, 0.0).max(0.0),
                fin(p.frost, 0.0),
                fin(p.noise, 0.0),
                fin(p.specular, 0.0),
            ],
            p2: [
                fin(p.border, 0.0),
                fin(p.brightness, 1.0),
                fin(p.contrast, 1.0),
                fin(p.saturation, 1.0),
            ],
            p3: [
                fin(p.opacity, 1.0).clamp(0.0, 1.0),
                light.cos(),
                light.sin(),
                if glyph { 1.0 } else { 0.0 },
            ],
            tint: [
                fin(p.tint[0], 1.0).clamp(0.0, 1.0),
                fin(p.tint[1], 1.0).clamp(0.0, 1.0),
                fin(p.tint[2], 1.0).clamp(0.0, 1.0),
                if d.backdrop.opaque { 1.0 } else { 0.0 },
            ],
            pigment: [
                fin(p.pigment[0], 1.0).clamp(0.0, 1.0),
                fin(p.pigment[1], 1.0).clamp(0.0, 1.0),
                fin(p.pigment[2], 1.0).clamp(0.0, 1.0),
                fin(p.pigment[3], 0.0).clamp(0.0, 1.0),
            ],
            lean: if lean { Plan::new(d.sigma()).shader() } else { [0.0; 4] },
            under: [under.plate as f32, if under.content != 0 { Plan::new(under.sigma).shader()[3] } else { 0.0 }, 0.0, 0.0],
            flat: under.flat,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GlassGlobals {
    pub(super) viewport: [f32; 2],
    pub(super) _pad: [f32; 2],
}

/// Chave exata do bind group de um vidro (textura nítida + blur + mapa de glifo).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GroupKey {
    pub(super) tex_raw: u32,
    pub(super) tex_version: u64,
    /// Identidade da textura do blur; 0 = sem blur.
    pub(super) blur: u64,
    /// O que há entre ele e o vidro de trás; 0 = nada.
    pub(super) between: u64,
    /// uid do mapa de glifo; 0 = nenhum.
    pub(super) glyph: u64,
}

/// O que há atrás de um vidro apoiado em outro.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Under {
    /// 1 + índice do vidro logo atrás; 0 = nenhum.
    pub(super) plate: u32,
    /// Identidade do que foi desenhado entre os dois; 0 = nada.
    pub(super) content: u64,
    /// Força com que isso é borrado, em texels de metade da tela.
    pub(super) sigma: f32,
    pub(super) flat: [f32; 4],
    /// O borrão disso neste quadro.
    pub(super) blur: Option<((usize, usize), u64)>,
}

/// Lente do vidro apoiado em outro: desvio por px de desfoque e largura da curva na menor metade.
const REST_BEND: f32 = 0.6;
const REST_BEVEL: f32 = 0.6;

pub(super) const INITIAL_CAPACITY: usize = 16;

/// Lista de vidros de uma saída (monitor). Criada por `GlassRenderer::create_layer`.
pub struct GlassLayer {
    pub(super) viewport: (u32, u32),
    pub(super) globals: wgpu::Buffer,
    pub(super) instances: wgpu::Buffer,
    pub(super) capacity: usize,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) draws: Vec<GlassDraw>,
    pub(super) groups: Vec<Option<GroupKey>>,
    /// O que há logo atrás de cada vidro, no desfoque leve.
    pub(super) under: Vec<Under>,
    pub(super) lean: bool,
    pub(super) gpu: Vec<GlassInstance>,
    /// Cópia das instâncias do último `flush`: base sem deriva para deltas de parallax/molas.
    pub(super) base_gpu: Vec<GlassInstance>,
    /// `transform_range` mexeu nas instâncias: a GPU pode não ter mais a cópia de `base_gpu`.
    pub(super) moved: bool,
    pub(super) last_viewport: (u32, u32),
}

impl GlassLayer {
    /// Inicia uma nova lista para um alvo de `width`×`height` px.
    pub fn begin(&mut self, width: u32, height: u32) {
        self.viewport = (width.max(1), height.max(1));
        self.draws.clear();
        self.groups.clear();
        self.under.clear();
    }

    /// Volta as instâncias GPU ao estado do último `flush` (caminho rápido de bindings).
    pub fn reset_to_base(&mut self) {
        if self.base_gpu.len() == self.gpu.len() {
            self.gpu.copy_from_slice(&self.base_gpu);
        }
    }

    /// Aplica `p' = lin·p + t` às instâncias de vidro no intervalo de marcadores (sem rebuild).
    pub fn transform_range(&mut self, range: std::ops::Range<usize>, lin: [f32; 4], t: [f32; 2]) {
        self.moved = true;
        let end = range.end.min(self.gpu.len());
        let start = range.start.min(end);
        for inst in &mut self.gpu[start..end] {
            let c = [inst.geo[0], inst.geo[1]];
            inst.geo[0] = lin[0] * c[0] + lin[2] * c[1] + t[0];
            inst.geo[1] = lin[1] * c[0] + lin[3] * c[1] + t[1];
            let b = inst.xf;
            inst.xf = [
                lin[0] * b[0] + lin[2] * b[1],
                lin[1] * b[0] + lin[3] * b[1],
                lin[0] * b[2] + lin[2] * b[3],
                lin[1] * b[2] + lin[3] * b[3],
            ];
        }
    }

    /// Envia somente as instâncias atualizadas de vidro à GPU (O(1), zero alocação).
    pub fn upload_instances(&self, queue: &wgpu::Queue) {
        if !self.gpu.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.gpu));
        }
    }

    /// Adiciona um vidro e devolve o id do marcador (`Canvas::push_marker`).
    pub fn push(&mut self, draw: GlassDraw) -> u32 {
        let id = u32::try_from(self.draws.len()).unwrap_or(u32::MAX - 1);
        self.draws.push(draw);
        self.groups.push(None);
        self.under.push(Under::default());
        id
    }

    pub fn len(&self) -> usize {
        self.draws.len()
    }

    /// Botão apertado: os vidros dentro de `rect` (x, y, w, h em px) encolhem junto com os quads.
    pub fn press(&mut self, rect: [f32; 4], margin: f32, scale: f32) {
        let (cx, cy) = (rect[0] + rect[2] * 0.5, rect[1] + rect[3] * 0.5);
        let (hw, hh) = (rect[2] * 0.5, rect[3] * 0.5);
        for d in &mut self.draws {
            let ([x, y], [w, h]) = (d.center, d.half);
            if (x - cx).abs() > hw || (y - cy).abs() > hh || w > hw + margin || h > hh + margin {
                continue;
            }
            d.center = [cx + (x - cx) * scale, cy + (y - cy) * scale];
            d.half = [w * scale, h * scale];
            d.params.radius_px *= scale;
        }
    }

    /// Centro, meio tamanho e base do vidro `i` (para achar quais vidros estão dentro de outros).
    pub fn extent(&self, i: usize) -> Option<([f32; 2], [f32; 2], [f32; 4])> {
        self.draws.get(i).map(|d| (d.center, d.half, d.basis))
    }

    /// Px que o vidro `i` cobre num alvo de `size`, com folga.
    pub(crate) fn area(&self, i: usize, size: (u32, u32)) -> Option<Area> {
        let key = self.look(i, 0)?;
        Some(key.bounds().area(size).unwrap_or([0, 0, size.0, size.1]))
    }

    /// Textura de fundo do vidro `i`.
    pub fn backdrop_of(&self, i: usize) -> Option<TextureId> {
        self.draws.get(i).map(|d| d.backdrop.texture)
    }

    /// Troca o backdrop do vidro `i` (antes de `GlassRenderer::flush`).
    pub fn set_backdrop(&mut self, i: usize, b: GlassBackdrop) {
        if let Some(d) = self.draws.get_mut(i) {
            d.backdrop = b;
        }
    }

    /// Vidro sobre vidro no desfoque leve: `i` soma o desfoque dele ao do vidro `under` (borrar o borrado
    /// é somar as variâncias), já com a cor do de trás, e desvia a luz um pouco. Nada é copiado.
    /// Devolve o σ próprio dele em px de tela e a área que ele cobre, para achar o que há entre os dois.
    pub(crate) fn rest_on(&mut self, i: usize, under: usize) -> Option<(f32, [f32; 4])> {
        let (backdrop, blur) = self.draws.get(under).map(|d| (d.backdrop, d.params.blur_px))?;
        let (d, slot) = (self.draws.get_mut(i)?, self.under.get_mut(i)?);
        let own = fin(d.params.blur_px, 0.0).max(0.0);
        d.backdrop = backdrop;
        d.params.blur_px = own.hypot(fin(blur, 0.0));
        let short = d.half[0].min(d.half[1]);
        d.params.bevel_px = d.params.bevel_px.max(short * REST_BEVEL);
        d.params.refraction_px = d.params.refraction_px.max((own * REST_BEND).min(short));
        slot.plate = under as u32 + 1;
        slot.sigma = (own * SIGMA_PER_BLUR_PX * 0.5).max(PYRAMID_SIGMA);
        let reach = [d.half[0] + 1.0, d.half[1] + 1.0];
        Some((slot.sigma * 2.0, [d.center[0] - reach[0], d.center[1] - reach[1], d.center[0] + reach[0], d.center[1] + reach[1]]))
    }

    pub(crate) fn set_between(&mut self, i: usize, content: u64, flat: [f32; 4]) {
        if let Some(u) = self.under.get_mut(i) {
            (u.content, u.flat) = (content, flat);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    /// Tudo o que decide a cara do vidro `i`, para saber se ele mudou de um quadro para o outro.
    /// `version` = versão da textura de fundo.
    pub fn look(&self, i: usize, version: u64) -> Option<LookKey> {
        let d = self.draws.get(i)?;
        let b = &d.backdrop;
        Some(LookKey {
            inst: GlassInstance::from_draw(d, self.lean, self.under.get(i).unwrap_or(&Under::default())),
            blur: (d.params.blur_px * b.src_per_screen_px).to_bits(),
            backdrop: (b.texture, version, b.content_hash, b.size),
            between: self.under.get(i).map_or(0, |u| u.content),
            glyph: d.glyph.as_ref().map(|g| (Arc::clone(&g.key), g.token, g.bevel_px.to_bits())),
        })
    }
}

/// Ver [`GlassLayer::look`].
#[derive(Clone, Debug)]
pub struct LookKey {
    inst: GlassInstance,
    blur: u32,
    backdrop: (TextureId, u64, u64, (u32, u32)),
    /// Identidade do que há entre ele e o vidro de trás.
    between: u64,
    glyph: Option<(Arc<str>, u64, u32)>,
}

impl LookKey {
    /// Caixa do vidro na tela, com folga.
    pub(crate) fn bounds(&self) -> Damage {
        let ([cx, cy, hx, hy], b) = (self.inst.geo, self.inst.xf);
        let margin = 1.5 / b[0].hypot(b[1]).max(1e-3);
        let (hx, hy) = (hx + margin, hy + margin);
        let (ex, ey) = (b[0].abs() * hx + b[2].abs() * hy + 1.0, b[1].abs() * hx + b[3].abs() * hy + 1.0);
        Damage::Part([cx - ex, cy - ey, cx + ex, cy + ey])
    }
}

impl PartialEq for LookKey {
    fn eq(&self, o: &Self) -> bool {
        bytemuck::bytes_of(&self.inst) == bytemuck::bytes_of(&o.inst) && self.blur == o.blur && self.backdrop == o.backdrop && self.glyph == o.glyph && self.between == o.between
    }
}

/// Como o vidro borra o que está atrás dele.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlurMode {
    /// A tela inteira pela pirâmide, e o vidro dentro de vidro borra uma cópia do que já foi desenhado.
    #[default]
    Classic,
    /// A estratégia segue a força, só na área dos vidros, e o vidro dentro de vidro soma o
    /// desfoque dele ao do de baixo, com uma leve refração. O que passa entre os dois é borrado à parte, só ali.
    Lean,
}

/// Contadores de depuração/aceite (blur em cache = `blur_passes` parado em frames estáticos).
#[derive(Clone, Copy, Debug, Default)]
pub struct GlassStats {
    pub blur_hits: u64,
    pub blur_misses: u64,
    pub blur_passes: u64,
    /// Pixels desenhados por esses passes.
    pub blur_pixels: u64,
    /// Leituras de textura feitas por esses passes.
    pub blur_reads: u64,
    pub glyph_builds: u64,
}
