//! Desfoque leve: a estratégia muda com a força e a passagem entre elas não aparece.
//!
//! Borrar duas vezes soma as variâncias (σ² = σ₁² + σ₂²). Reduzir e ampliar a imagem também borra, e
//! de um tanto conhecido: aqui isso entra na conta em vez de sobrar por cima. [`Plan::new`] acha o
//! menor tamanho onde a força pedida ainda cabe e só completa o que falta, então a força sai exata em
//! todos os valores, sem degrau na troca de tamanho.
//!
//! | σ na fonte | Onde | Como |
//! |---|---|---|
//! | até 1,05 | no próprio vidro | 4 ou 9 leituras, sem passe nem textura |
//! | até 1,44 | vidro + 1/2 | mistura das duas |
//! | até 3,5 | 1/2 | filtro [1 3 3 1] |
//! | acima | 1/4, 1/8, 1/16, 1/32 | vai direto a 1/4, sem a textura de 1/2 |
//!
//! Só a parte da fonte que algum vidro mostra é borrada.

use super::*;
use crate::damage::{intersect, union};

/// 10 bits por cor nos mesmos 4 bytes: degradês escuros sem faixas. Só para fundo opaco.
const OPAQUE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;
/// Fonte, 1/2, 1/4, 1/8, 1/16 e 1/32.
const LEVELS: usize = 6;
/// Maior σ de cada nível a partir de 1/2.
const LEVEL_SIGMA: f32 = 3.5;
/// Maior variância que as 9 leituras dentro do vidro dão sem cortar a cauda da curva.
const INLINE_MAX: f32 = 1.1;
/// A partir deste nível a ampliação é um passe à parte e o vidro faz uma leitura só.
const UP_FROM: usize = 3;
/// Resultados guardados entre quadros, por fonte.
const SLOTS: usize = 4;

/// Quadros sem uso até soltar a textura do que fica entre dois vidros.
const VEIL_IDLE_FRAMES: u32 = 240;
/// Menor σ, em texels, que sai inteiro da pirâmide.
pub(super) const PYRAMID_SIGMA: f32 = 1.45;

/// Textura do que fica entre dois vidros.
struct Veil {
    tex: Tex,
    size: (u32, u32),
    id: u64,
    idle: u32,
}

/// O que lê, em volta de uma área, o borrão de força `sigma` (px da fonte).
pub(super) fn margin(sigma: f32) -> u32 {
    14 << Plan::new(sigma).level
}

/// O que fazer para uma força de desfoque.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Plan {
    /// 0 = nenhum passe: o vidro lê a fonte.
    pub level: usize,
    /// Variância que falta completar no nível, em texels dele ao quadrado.
    pub rest: f32,
    /// Variância que o vidro dá ao ler a fonte.
    pub inline: f32,
    /// Quanto do resultado vem da pirâmide.
    pub mix: f32,
}

/// Variância (px da fonte²) das reduções até `level`.
fn down_var(level: usize) -> f32 {
    let first = match level {
        0 => return 0.0,
        1 => return 0.75,
        2 => return 2.75,
        _ => 1.75,
    };
    (3..=level).fold(first, |v, l| v + 0.75 * cells(l - 1))
}

/// Área de um texel do nível, em texels da fonte.
fn cells(level: usize) -> f32 {
    (1u32 << (2 * level)) as f32
}

/// Variância que a leitura do resultado acrescenta: B-spline (1/3) e, se ampliado antes, a bilinear
/// média (1/6) do nível de cima.
fn read_var(level: usize) -> f32 {
    match level {
        0 => 0.0,
        l if l >= UP_FROM => cells(l) / 3.0 + cells(l - 1) / 6.0,
        l => cells(l) / 3.0,
    }
}

impl Plan {
    pub(super) fn new(sigma: f32) -> Self {
        let sigma = if sigma.is_finite() { sigma.max(0.0) } else { 0.0 };
        let var = sigma * sigma;
        if var <= INLINE_MAX {
            return Self { level: 0, rest: 0.0, inline: var, mix: 0.0 };
        }
        // A menor força que a metade da resolução dá sozinha: até ela, uma mistura das duas.
        let base = down_var(1) + read_var(1);
        if var < base {
            return Self { level: 1, rest: 0.0, inline: INLINE_MAX, mix: (var - INLINE_MAX) / (base - INLINE_MAX) };
        }
        let mut level = 1;
        while level + 1 < LEVELS && sigma > LEVEL_SIGMA * (1u32 << (level - 1)) as f32 {
            level += 1;
        }
        let rest = (var - down_var(level) - read_var(level)) / cells(level);
        Self { level, rest: rest.clamp(0.0, 3.0), inline: 0.0, mix: 1.0 }
    }

    /// O que `glass.wgsl` precisa: distância e peso do meio da leitura direta (0 = 4 cantos), peso da
    /// pirâmide, e 1 = lê o resultado com uma leitura ou 2 = com B-spline.
    pub(super) fn shader(self) -> [f32; 4] {
        let (offset, center) = if self.inline > 0.5 { nine(self.inline) } else { (self.inline, 0.0) };
        [offset, center, self.mix, if (1..UP_FROM).contains(&self.level) { 2.0 } else { 1.0 }]
    }
}

/// Pesos de uma gaussiana de `2 * N + 1` texels com a variância exata.
fn weights<const N: usize>(var: f32) -> [f32; N] {
    let (mut lo, mut hi) = (0.05f32, 24.0f32);
    let mut g = [0.0; N];
    for _ in 0..24 {
        let m = 0.5 * (lo + hi);
        let (mut sum, mut spread) = (1.0, 0.0);
        for (i, w) in g.iter_mut().enumerate() {
            let d2 = ((i + 1) * (i + 1)) as f32;
            *w = (-d2 / (2.0 * m)).exp();
            sum += 2.0 * *w;
            spread += 2.0 * *w * d2;
        }
        if spread / sum < var {
            lo = m;
        } else {
            hi = m;
        }
        g.iter_mut().for_each(|w| *w /= sum);
    }
    g
}

/// Distância e peso do meio das 9 leituras que dão a variância `var`.
pub(super) fn nine(var: f32) -> (f32, f32) {
    let [a, b] = weights::<2>(var);
    (1.0 + b / (a + b), 1.0 - 2.0 * (a + b))
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Chain {
    content: u64,
    src: u64,
    token: u64,
    /// A redução a 1/4 é a larga (o resultado sai dela) ou a curta (ela ainda será reduzida).
    wide: bool,
}

struct Level {
    tex: Tex,
    read: wgpu::BindGroup,
}

struct Slot {
    level: Level,
    size: (u32, u32),
    key: Option<(u64, u64, u64, u32)>,
    /// Parte da fonte (px) para a qual o resultado vale.
    area: Area,
    stamp: u64,
    uid: u64,
}

struct Set {
    src: (u32, u32),
    opaque: bool,
    down: [Option<Level>; LEVELS],
    /// Rascunhos do passe horizontal e do que ainda vai ser ampliado.
    scratch: [[Option<Level>; 2]; LEVELS],
    sources: HashMap<u64, (wgpu::BindGroup, u64)>,
    slots: Vec<Slot>,
    /// O que as reduções têm dentro: conteúdo, parte da fonte, quando, e níveis prontos.
    chain: Option<Chain>,
    chain_area: Area,
    chain_since: u64,
    ready: [bool; LEVELS],
    /// Níveis que ainda têm o conteúdo de antes do dano deste quadro.
    stale: [bool; LEVELS],
    used: u64,
}

fn size_at(src: (u32, u32), level: usize) -> (u32, u32) {
    let k = (1u32 << level) as f32;
    (((src.0 as f32 / k).round() as u32).max(1), ((src.1 as f32 / k).round() as u32).max(1))
}

fn holds(outer: Area, inner: Area) -> bool {
    outer[0] <= inner[0] && outer[1] <= inner[1] && outer[2] >= inner[2] && outer[3] >= inner[3]
}

fn grow(a: Area, by: u32, max: (u32, u32)) -> Area {
    [a[0].saturating_sub(by), a[1].saturating_sub(by), (a[2] + by).min(max.0), (a[3] + by).min(max.1)]
}

struct Pipelines {
    four: wgpu::RenderPipeline,
    nine: wgpu::RenderPipeline,
    sixteen: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
}

pub(super) struct LeanBlur {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    opaque: Option<Pipelines>,
    clear: Option<Pipelines>,
    veil: Option<Veil>,
    sets: Vec<Set>,
    clock: u64,
    frame_floor: u64,
    next_uid: u64,
}

pub(super) struct LeanRequest<'a> {
    pub src: BlurSource<'a>,
    pub content_hash: u64,
    pub token: u64,
    pub sigma: f32,
    pub opaque: bool,
    /// Parte da fonte que os vidros mostram, em px dela.
    pub area: Area,
    pub damage: Option<SourceDamage>,
}

/// Grava os passes e conta o que eles custam.
struct Recorder<'a> {
    queue: &'a wgpu::Queue,
    encoder: &'a mut wgpu::CommandEncoder,
    ring: &'a mut ParamRing,
    stats: &'a mut GlassStats,
}

impl Recorder<'_> {
    #[allow(clippy::too_many_arguments)]
    fn pass(&mut self, pipe: &wgpu::RenderPipeline, reads: u64, from: &wgpu::BindGroup, to: &Level, a: [f32; 4], b: [f32; 4], area: Area) -> Option<()> {
        let off = self.ring.push(self.queue, &PassParams { a, b })?;
        record_area(self.encoder, "nivra_glass_lean", pipe, from, off, &to.tex.view, Some(area));
        let n = pixels(area);
        self.stats.blur_passes += 1;
        self.stats.blur_pixels += n;
        self.stats.blur_reads += n * reads;
        Some(())
    }
}

impl LeanBlur {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let layout = blur_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nivra_glass_lean"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nivra_glass_lean"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glass_lean.wgsl").into()),
        });
        let mut this = Self {
            layout,
            pipeline_layout,
            module,
            sampler: linear_clamp_sampler(device),
            opaque: None,
            clear: None,
            veil: None,
            sets: Vec::new(),
            clock: 1,
            frame_floor: 1,
            next_uid: 1,
        };
        // Já aqui: no meio de uma animação, compilar custaria um engasgo.
        this.opaque = Some(this.pipelines(device, OPAQUE_FORMAT));
        this.clear = Some(this.pipelines(device, PYRAMID_FORMAT));
        this
    }

    fn pipelines(&self, device: &wgpu::Device, format: wgpu::TextureFormat) -> Pipelines {
        let make = |fs| fullscreen_pipeline(device, "nivra_glass_lean", &self.pipeline_layout, &self.module, "vs_main", fs, format);
        Pipelines { four: make("fs_four"), nine: make("fs_nine"), sixteen: make("fs_sixteen"), line: make("fs_line"), up: make("fs_up") }
    }

    pub(super) fn begin_frame(&mut self) {
        let last = self.frame_floor;
        self.frame_floor = self.clock + 1;
        if let Some(v) = self.veil.as_mut() {
            v.idle += 1;
        }
        self.veil.take_if(|v| v.idle > VEIL_IDLE_FRAMES);
        if self.sets.len() > SIZE_SETS {
            self.sets.retain(|s| s.used >= last);
        }
        for s in &mut self.sets {
            s.sources.retain(|_, g| g.1 >= last);
            if s.slots.len() > SLOTS {
                s.slots.retain(|x| x.stamp >= last);
            }
        }
    }

    pub(super) fn release(&mut self) {
        self.sets.clear();
        self.veil = None;
    }

    pub(super) fn invalidate_content(&mut self, content: u64) {
        for s in &mut self.sets {
            for x in &mut s.slots {
                if x.key.is_some_and(|k| k.0 == content) {
                    x.key = None;
                    x.stamp = 0;
                }
            }
            if s.chain.is_some_and(|c| c.content == content) {
                s.chain = None;
            }
        }
    }

    /// Bytes das texturas em uso.
    pub(super) fn bytes(&self) -> u64 {
        let set = |s: &Set| {
            let of = |l: usize| { let z = size_at(s.src, l); u64::from(z.0) * u64::from(z.1) * 4 };
            let levels: u64 = (0..LEVELS).map(|l| of(l) * (u64::from(s.down[l].is_some()) + s.scratch[l].iter().flatten().count() as u64)).sum();
            levels + s.slots.iter().map(|x| u64::from(x.size.0) * u64::from(x.size.1) * 4).sum::<u64>()
        };
        self.sets.iter().map(set).sum::<u64>() + self.veil.as_ref().map_or(0, |v| u64::from(v.size.0) * u64::from(v.size.1) * 4)
    }

    pub(super) fn view(&self, (set, slot): (usize, usize)) -> Option<&wgpu::TextureView> {
        Some(&self.sets.get(set)?.slots.get(slot)?.level.tex.view)
    }

    fn group(&self, device: &wgpu::Device, ring: &ParamRing, view: &wgpu::TextureView) -> wgpu::BindGroup {
        blur_group(device, &self.layout, &self.sampler, ring, view)
    }

    fn level(&self, device: &wgpu::Device, ring: &ParamRing, size: (u32, u32), opaque: bool) -> Level {
        let tex = make_target(device, "nivra_glass_lean", size, if opaque { OPAQUE_FORMAT } else { PYRAMID_FORMAT });
        let read = self.group(device, ring, &tex.view);
        Level { tex, read }
    }

    fn set_for(&mut self, src: (u32, u32), opaque: bool) -> usize {
        if let Some(i) = self.sets.iter().position(|s| s.src == src && s.opaque == opaque) {
            return i;
        }
        let fresh = Set {
            src,
            opaque,
            down: Default::default(),
            scratch: Default::default(),
            sources: HashMap::new(),
            slots: Vec::with_capacity(SLOTS),
            chain: None,
            chain_area: [0; 4],
            chain_since: 0,
            ready: [false; LEVELS],
            stale: [false; LEVELS],
            used: 0,
        };
        let floor = self.frame_floor;
        let idle = self.sets.iter().enumerate().filter(|(_, s)| s.used < floor).min_by_key(|(_, s)| s.used).map(|(i, _)| i);
        match idle {
            Some(i) if self.sets.len() >= SIZE_SETS => {
                self.sets[i] = fresh;
                i
            }
            _ => {
                self.sets.push(fresh);
                self.sets.len() - 1
            }
        }
    }

    /// Onde desenhar o que está entre dois vidros, em metade da resolução, e a identidade da textura.
    pub(super) fn veil(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, screen: (u32, u32)) -> (wgpu::TextureView, u64, (u32, u32)) {
        let size = size_at(screen, 1);
        if self.veil.as_ref().is_none_or(|v| v.size != size) {
            let tex = make_target(device, "nivra_glass_between", size, format);
            self.veil = Some(Veil { tex, size, id: self.next_uid | LEAN_UID, idle: 0 });
            self.next_uid += 1;
        }
        let Some(v) = self.veil.as_mut() else { unreachable!() };
        v.idle = 0;
        (v.tex.view.clone(), v.id, size)
    }

    /// O borrão pedido, se ele já está pronto.
    pub(super) fn ready(&mut self, src: (u32, u32), content: u64, token: u64, sigma: f32, area: Area) -> Option<((usize, usize), u64)> {
        let plan = Plan::new(sigma);
        let code = plan.rest.to_bits() ^ plan.level as u32;
        self.clock += 1;
        let now = self.clock;
        let (i, s) = self.sets.iter_mut().enumerate().find(|(_, s)| s.src == src && !s.opaque)?;
        let same = |x: &Slot| x.key.is_some_and(|k| (k.0, k.2, k.3) == (content, token, code)) && holds(x.area, area);
        let (j, x) = s.slots.iter_mut().enumerate().find(|(_, x)| same(x))?;
        (s.used, x.stamp) = (now, now);
        Some(((i, j), x.uid))
    }

    /// Garante o borrão pedido e devolve onde ele está e a identidade da textura. `None`: o vidro lê a
    /// fonte direto ou os recursos do quadro acabaram.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn blur(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, ring: &mut ParamRing, stats: &mut GlassStats, req: LeanRequest<'_>) -> Option<((usize, usize), u64)> {
        let src = (req.src.width, req.src.height);
        let plan = Plan::new(req.sigma);
        let level = plan.level;
        if level == 0 || src.0 == 0 || src.1 == 0 || pixels(req.area) == 0 {
            return None;
        }
        // No máximo 4 reduções, 2 passes de linha e a ampliação.
        if ring.remaining() < 7 {
            return None;
        }
        let index = self.set_for(src, req.opaque);
        self.clock += 1;
        let (now, floor) = (self.clock, self.frame_floor);
        let whole = [0, 0, src.0, src.1];
        let key = (req.content_hash, req.src.id, req.token, plan.rest.to_bits() ^ level as u32);
        let s = &mut self.sets[index];
        s.used = now;
        if let Some((i, x)) = s.slots.iter_mut().enumerate().find(|(_, x)| x.key == Some(key) && holds(x.area, req.area)) {
            x.stamp = now;
            stats.blur_hits += 1;
            return Some(((index, i), x.uid));
        }

        // ── O que refazer ──
        let out_level = if level >= UP_FROM { level - 1 } else { level };
        let out_size = size_at(src, out_level);
        let damage = req.damage.filter(|d| (d.content_hash, d.to) == (req.content_hash, req.token));
        // O fundo mudou só em parte: o borrão de antes é corrigido no lugar.
        let before = damage.and_then(|d| {
            let old = (key.0, key.1, d.from, key.3);
            s.slots.iter().position(|x| x.key == Some(old) && x.size == out_size && holds(x.area, req.area))
        });
        let chain = Chain { content: req.content_hash, src: req.src.id, token: req.token, wide: level == 2 };
        // Alcance, na fonte, do que os passes depois das reduções leem em volta de um pixel.
        let reach = 9u32 << level;
        if s.chain != Some(chain) {
            let follows = damage.is_some_and(|d| s.chain == Some(Chain { token: d.from, ..chain }));
            s.stale = if follows { s.ready } else { [false; LEVELS] };
            s.ready = [false; LEVELS];
            if !follows {
                s.chain_area = [0; 4];
            }
            s.chain = Some(chain);
            s.chain_since = now;
        }
        // Mesmo conteúdo de um quadro anterior e outra parte dele: um vidro andando sobre uma cena
        // parada. Borrada inteira agora, ela não é mais refeita.
        let roams = s.chain_since < floor && !holds(s.chain_area, req.area)
            || s.slots.iter().any(|x| x.key == Some(key) && x.stamp < floor);
        let area = match before {
            Some(i) => s.slots[i].area,
            None if roams => whole,
            None => req.area,
        };
        let need = grow(area, reach, src);
        if !holds(s.chain_area, need) {
            s.chain_area = union(s.chain_area, need);
            (s.ready, s.stale) = ([false; LEVELS], [false; LEVELS]);
        }
        // Saída a refazer, em px da fonte.
        let redo = match (before, damage) {
            (Some(_), Some(d)) => intersect(grow(d.area, reach + (4 << level), src), area),
            _ => area,
        };

        // ── Texturas que faltam ──
        let (two_passes, up) = (plan.rest > INLINE_MAX, level >= UP_FROM);
        let soft = plan.rest > 1e-3;
        let idle = before.or_else(|| {
            s.slots.iter().enumerate().filter(|(_, x)| x.stamp < floor).min_by_key(|(_, x)| (x.size != out_size, x.stamp)).map(|(i, _)| i)
        });
        if idle.is_none() && s.slots.len() >= MAX_RESULT_SLOTS {
            return None;
        }
        if !self.sets[index].sources.contains_key(&req.src.id) {
            let g = self.group(device, ring, req.src.view);
            self.sets[index].sources.insert(req.src.id, (g, now));
        }
        let first = level.min(2);
        for l in first..=level {
            if self.sets[index].down[l].is_none() {
                let made = self.level(device, ring, size_at(src, l), req.opaque);
                self.sets[index].down[l] = Some(made);
                (self.sets[index].ready[l], self.sets[index].stale[l]) = (false, false);
            }
        }
        for (i, needed) in [two_passes, up && soft].into_iter().enumerate() {
            if needed && self.sets[index].scratch[level][i].is_none() {
                let made = self.level(device, ring, size_at(src, level), req.opaque);
                self.sets[index].scratch[level][i] = Some(made);
            }
        }
        let victim = match idle {
            Some(i) if self.sets[index].slots[i].size == out_size => i,
            _ => {
                let made = Slot { level: self.level(device, ring, out_size, req.opaque), size: out_size, key: None, area: [0; 4], stamp: 0, uid: self.next_uid | LEAN_UID };
                self.next_uid += 1;
                let slots = &mut self.sets[index].slots;
                match idle {
                    Some(i) if slots.len() >= SLOTS => {
                        slots[i] = made;
                        i
                    }
                    _ => {
                        slots.push(made);
                        slots.len() - 1
                    }
                }
            }
        };

        // ── Passes ──
        let pipes = if req.opaque { self.opaque.as_ref()? } else { self.clear.as_ref()? };
        let s = &mut self.sets[index];
        s.sources.get_mut(&req.src.id)?.1 = now;
        let mut rec = Recorder { queue, encoder, ring, stats };
        let texel = |l: usize| { let z = size_at(src, l); [1.0 / z.0 as f32, 1.0 / z.1 as f32] };
        let at = |t: [f32; 2], k: f32| [t[0] * k, t[1] * k, 0.0, 0.0];
        let force = if req.opaque { 1.0 } else { 0.0 };
        for l in first..=level {
            if s.ready[l] {
                continue;
            }
            let part = match damage {
                Some(d) if s.stale[l] => intersect(grow(d.area, 4 << l, src), s.chain_area),
                _ => s.chain_area,
            };
            // Reduzir lê até 4 texels de cima em volta: a folga de `scale_area` cobre.
            let part = scale_area(part, src, size_at(src, l), [0; 2]);
            let to = s.down[l].as_ref()?;
            if l == first {
                let from = &s.sources.get(&req.src.id)?.0;
                let t = texel(0);
                match (l, chain.wide) {
                    (1, _) => rec.pass(&pipes.four, 4, from, to, at(t, 0.75), [0.0, 0.0, 0.0, force], part)?,
                    (_, true) => rec.pass(&pipes.sixteen, 16, from, to, at(t, 1.0), [0.0, 0.0, 0.0, force], part)?,
                    _ => rec.pass(&pipes.nine, 9, from, to, at(t, 1.75), [0.5, 0.0, 0.0, force], part)?,
                }
            } else {
                rec.pass(&pipes.four, 4, &s.down[l - 1].as_ref()?.read, to, at(texel(l - 1), 0.75), [0.0; 4], part)?;
            }
            s.ready[l] = true;
            s.stale[l] = false;
        }

        let size = size_at(src, level);
        let t = texel(level);
        let out = &s.slots[victim].level;
        let soft_to = if up { s.scratch[level][1].as_ref() } else { Some(out) };
        // O que é ampliado depois precisa de 2 texels em volta; a linha vertical, de mais 4.
        let part = scale_area(redo, src, size, [2; 2]);
        let down = &s.down[level].as_ref()?.read;
        if two_passes {
            let g = weights::<4>(plan.rest);
            let (w1, w2) = (g[0] + g[1], g[2] + g[3]);
            let (o1, o2) = (1.0 + g[1] / w1, 3.0 + g[3] / w2);
            let b = [1.0 - 2.0 * (w1 + w2), w1, w2, 0.0];
            let mid = s.scratch[level][0].as_ref()?;
            rec.pass(&pipes.line, 5, down, mid, [t[0], 0.0, o1, o2], b, scale_area(redo, src, size, [2, 7]))?;
            rec.pass(&pipes.line, 5, &mid.read, soft_to?, [0.0, t[1], o1, o2], b, part)?;
        } else if plan.rest > 0.5 {
            let (o, c) = nine(plan.rest);
            rec.pass(&pipes.nine, 9, down, soft_to?, at(t, o), [c, 0.0, 0.0, 0.0], part)?;
        } else if soft || !up {
            rec.pass(&pipes.four, 4, down, soft_to?, at(t, plan.rest), [0.0; 4], part)?;
        }
        if up {
            let from = if soft { &s.scratch[level][1].as_ref()?.read } else { down };
            rec.pass(&pipes.up, 4, from, out, [size.0 as f32, size.1 as f32, 0.0, 0.0], [0.0; 4], scale_area(redo, src, out_size, [1; 2]))?;
        }
        rec.stats.blur_misses += 1;
        let x = &mut s.slots[victim];
        (x.key, x.area, x.stamp) = (Some(key), area, now);
        Some(((index, victim), x.uid))
    }
}

/// Separa a identidade das texturas daqui das da pirâmide antiga.
const LEAN_UID: u64 = 1 << 63;

#[cfg(test)]
mod tests {
    use super::*;

    /// σ que um plano dá de verdade.
    fn sigma_of(p: Plan) -> f32 {
        let pyramid = down_var(p.level) + read_var(p.level) + p.rest * cells(p.level);
        (p.inline * (1.0 - p.mix) + pyramid * p.mix).sqrt()
    }

    #[test]
    fn a_forca_sai_exata_e_sem_degrau() {
        let mut s = 0.0f32;
        while s < 56.0 {
            let got = sigma_of(Plan::new(s));
            assert!((got - s).abs() < 0.01 + s * 0.005, "pedido {s}, saiu {got}: {:?}", Plan::new(s));
            s += 0.01;
        }
    }

    #[test]
    fn os_pesos_tem_a_variancia_pedida() {
        for v in [0.5f32, 1.0, 1.1] {
            let (o, c) = nine(v);
            let (w, f) = ((1.0 - c) * 0.5, o - 1.0);
            assert!((2.0 * w * ((1.0 - f) + 4.0 * f) - v).abs() < 1e-2);
        }
    }
}
