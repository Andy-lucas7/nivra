//! Vidro em camadas: uma placa de vidro dentro de outra borra o que está logo atrás dela (o painel
//! de baixo já desenhado), e não o fundo cru.
//!
//! [`GlassStages::assign`] dá um nível a cada vidro (0 = sobre o fundo; +1 para cada vidro maior que
//! o contém por baixo). [`GlassStages::render`] desenha o canvas em trechos: a cada nível novo,
//! copia o que já está pronto e prepara o blur daquele nível contra a cópia.

use crate::damage::{even, intersect, union, Area};
use crate::compositor::{Canvas, Compositor2D, Picked, TextureId};
use crate::glass::{GlassBackdrop, GlassLayer, GlassRenderer};

/// Nível máximo de aninhamento; daí em diante os vidros dividem a mesma cópia.
const MAX_LEVEL: u32 = 3;

/// Níveis dos vidros de um canvas. Guarde um por canvas e chame `assign` a cada quadro.
#[derive(Default)]
pub struct GlassStages {
    level: Vec<u32>,
    /// Vidro logo atrás de cada um.
    under: Vec<Option<u32>>,
    /// Vidros com algo entre eles e o de trás, e os quads disso em `picked`.
    between: Vec<(u32, std::ops::Range<usize>)>,
    /// Há vidro apoiado em outro (ver `rest`).
    rested: bool,
    picked: Vec<Picked>,
    by_level: [Vec<u32>; MAX_LEVEL as usize + 1],
}

/// Onde [`GlassStages::render`] desenha: a textura do canvas e a cópia usada como fundo dos vidros
/// aninhados, do mesmo tamanho e formato (`COPY_SRC` na primeira, `COPY_DST` na segunda).
#[derive(Clone, Copy)]
pub struct StageTarget<'a> {
    pub texture: &'a wgpu::Texture,
    pub view: &'a wgpu::TextureView,
    pub snapshot: &'a wgpu::Texture,
    pub size: (u32, u32),
    pub clear: [f32; 4],
    /// Só estes pixels (`[x0, y0, x1, y1)`), sobre o que o alvo já tem. Com vidro aninhado, só vale
    /// com um nível: com mais, a cópia guarda o conteúdo de outro.
    pub area: Option<[u32; 4]>,
    /// O pedaço da cópia que mudou, dentro de `area`.
    pub copied: Option<[u32; 4]>,
}

/// O que o blur precisa para rodar neste quadro.
#[derive(Clone, Copy)]
pub struct StageGpu<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub frame_token: u64,
}

impl GlassStages {
    pub fn new() -> Self {
        Self::default()
    }

    /// Calcula os níveis dos vidros de `canvas` (depois de `Canvas::flush`) e troca o fundo dos
    /// aninhados por `snapshot(nível)`. Chamar antes de `GlassRenderer::flush`.
    pub fn assign(&mut self, layer: &mut GlassLayer, canvas: &Canvas, snapshot: impl Fn(u32) -> GlassBackdrop) {
        self.measure(layer, canvas);
        self.set_backdrops(layer, snapshot);
    }

    /// Só os níveis: quem precisa saber se há vidro aninhado antes de ter onde copiar o fundo
    /// chama isto, consulta [`GlassStages::nested`] e termina com [`GlassStages::set_backdrops`].
    pub fn measure(&mut self, layer: &GlassLayer, canvas: &Canvas) {
        let order = &canvas.stage_markers;
        let upright = |b: [f32; 4]| (b[0] - 1.0).abs() < 1e-3 && (b[3] - 1.0).abs() < 1e-3 && b[1].abs() < 1e-3 && b[2].abs() < 1e-3;
        self.level.clear();
        self.level.resize(layer.len(), 0);
        self.under.clear();
        self.under.resize(layer.len(), None);
        for (j, &m) in order.iter().enumerate() {
            let Some((c, h, b)) = layer.extent(m as usize) else { continue };
            if !upright(b) {
                continue;
            }
            let mut lv = 0u32;
            let mut under = None;
            for &e in &order[..j] {
                let Some((ec, eh, eb)) = layer.extent(e as usize) else { continue };
                let inside = (c[0] - ec[0]).abs() + h[0] <= eh[0] + 1.5 && (c[1] - ec[1]).abs() + h[1] <= eh[1] + 1.5;
                let smaller = h[0] + 2.0 < eh[0] || h[1] + 2.0 < eh[1];
                if upright(eb) && inside && smaller {
                    lv = lv.max(self.level_of(e) + 1);
                    under = Some(e);
                }
            }
            if let Some(slot) = self.level.get_mut(m as usize) {
                *slot = lv.min(MAX_LEVEL);
            }
            if let Some(slot) = self.under.get_mut(m as usize) {
                *slot = under;
            }
        }
        for list in &mut self.by_level {
            list.clear();
        }
        for &m in order {
            self.by_level[self.level_of(m) as usize].push(m);
        }
    }

    /// Desfoque leve: cada vidro aninhado soma o desfoque dele ao do que está logo atrás, e o canvas volta a
    /// ser desenhado de uma vez, sem cópia. Só o que passa entre os dois é borrado à parte, em
    /// [`GlassStages::prepare_base`].
    pub(crate) fn rest(&mut self, layer: &mut GlassLayer, canvas: &Canvas) {
        let GlassStages { level, under, by_level, between, picked, rested } = self;
        *rested = by_level[1..].iter().any(|l| !l.is_empty());
        between.clear();
        picked.clear();
        let [base, nested @ ..] = by_level;
        // Do nível 1 para cima: o de trás já está resolvido quando o da frente o consulta.
        for m in nested.iter_mut().flat_map(|l| l.drain(..)) {
            level[m as usize] = 0;
            base.push(m);
            let Some(u) = under[m as usize] else { continue };
            let Some((sigma, [x0, y0, x1, y1])) = layer.rest_on(m as usize, u as usize) else { continue };
            let mut first = u;
            while let Some(u) = under[first as usize] {
                first = u;
            }
            // Mais longe que isto, menos de 7 % de uma borda chega ao vidro.
            let far = sigma * 1.5;
            let from = picked.len();
            let (content, flat) = canvas.between(first, u, m, [x0 - far, y0 - far, x1 + far, y1 + far], picked);
            layer.set_between(m as usize, content, flat);
            if content != 0 {
                between.push((m, from..picked.len()));
            }
        }
    }

    pub fn set_backdrops(&self, layer: &mut GlassLayer, snapshot: impl Fn(u32) -> GlassBackdrop) {
        for (level, list) in (0u32..).zip(&self.by_level).skip(1) {
            for &m in list {
                layer.set_backdrop(m as usize, snapshot(level));
            }
        }
    }

    fn level_of(&self, marker: u32) -> u32 {
        self.level.get(marker as usize).copied().unwrap_or(0)
    }

    /// Há vidro apoiado em outro, no desfoque leve?
    pub(crate) fn rested(&self) -> bool {
        self.rested
    }

    /// Há vidro dentro de vidro neste canvas?
    pub fn nested(&self) -> bool {
        self.by_level.iter().skip(1).any(|l| !l.is_empty())
    }

    /// Com a cena mudada em `scene` e a frente em `front`, o que muda no alvo da frente: `(copiado,
    /// total)`. O segundo soma os vidros que borram ou refratam uma dessas áreas. `None`: refazer tudo.
    pub(crate) fn spread(&self, glass: &GlassRenderer, layer: &GlassLayer, size: (u32, u32), scene: Area, front: Area) -> Option<(Area, Area)> {
        if self.by_level[2..].iter().any(|l| !l.is_empty()) {
            return None;
        }
        let through = |from: Area, level: usize, mut all: Area| {
            for &m in &self.by_level[level] {
                if let (Some(plate), Some(seen)) = (layer.area(m as usize, size), glass.seen_from(layer, m as usize, from)) {
                    all = union(all, intersect(plate, seen));
                }
            }
            all
        };
        let copied = even(through(scene, 0, union(scene, front)), size);
        Some((copied, even(through(copied, 1, copied), size)))
    }

    /// Prepara o blur dos vidros que ficam direto sobre o fundo. Entre
    /// `GlassRenderer::begin_prepare` e `finish_prepare`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_base<'v, B>(&self, compositor: &Compositor2D, canvas: &Canvas, glass: &mut GlassRenderer, layer: &mut GlassLayer, encoder: &mut wgpu::CommandEncoder, gpu: StageGpu<'_>, backdrop: &B)
    where
        B: Fn(TextureId) -> Option<(&'v wgpu::TextureView, u64)>,
    {
        for (m, draws) in &self.between {
            glass.prepare_between(gpu.device, gpu.queue, encoder, layer, *m as usize, compositor.format(), |encoder, view, area| {
                compositor.render_picked(encoder, view, canvas, &self.picked[draws.clone()], area);
            });
        }
        glass.prepare_markers(gpu.device, gpu.queue, encoder, layer, &self.by_level[0], gpu.frame_token, backdrop, |_| None);
    }

    /// Desenha `canvas` em `target`, nível por nível. Chamar depois de `prepare_base`.
    #[allow(clippy::too_many_arguments)]
    pub fn render<'v, B>(
        &self,
        compositor: &Compositor2D,
        glass: &mut GlassRenderer,
        layer: &mut GlassLayer,
        encoder: &mut wgpu::CommandEncoder,
        gpu: StageGpu<'_>,
        canvas: &Canvas,
        target: StageTarget<'_>,
        backdrop: &B,
    ) where
        B: Fn(TextureId) -> Option<(&'v wgpu::TextureView, u64)>,
    {
        let cuts = compositor.level_cuts(canvas, |m| self.level_of(m));
        let mut start = 0usize;
        let mut clear = Some(target.clear);
        let mut prepared = 0u32;
        for (cut, level) in cuts {
            {
                let (g, l) = (&*glass, &*layer);
                compositor.render_area(encoder, target.view, clear.take(), canvas, start..cut, target.area, |pass, m| g.draw(l, pass, m));
            }
            let [x0, y0, x1, y1] = target.copied.unwrap_or([0, 0, target.size.0, target.size.1]);
            let at = |texture| wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x: x0, y: y0, z: 0 }, ..wgpu::Texture::as_image_copy(texture) };
            if x1 > x0 && y1 > y0 {
                encoder.copy_texture_to_texture(
                    at(target.texture),
                    at(target.snapshot),
                    wgpu::Extent3d { width: x1 - x0, height: y1 - y0, depth_or_array_layers: 1 },
                );
            }
            for l in (prepared + 1)..=level {
                if let Some(list) = self.by_level.get(l as usize) {
                    glass.prepare_markers(gpu.device, gpu.queue, encoder, layer, list, gpu.frame_token, backdrop, |_| None);
                }
            }
            prepared = level;
            start = cut;
        }
        let total = compositor.batch_count(canvas);
        let (g, l) = (&*glass, &*layer);
        compositor.render_area(encoder, target.view, clear.take(), canvas, start..total, target.area, |pass, m| g.draw(l, pass, m));
    }
}
