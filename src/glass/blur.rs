//! Pirâmide de blur do backdrop do vidro: downsample 2× anti-aliased (base = saída × qualidade, 4
//! níveis) e Gaussiana separável densa de 15 taps (passo de 1 texel), com cache LRU dos resultados.

#[allow(unused_imports)]
use super::*;

// ───────────────────────── Pirâmide de blur ─────────────────────────

const MIN_MIP0_DIM: u32 = 64;
const MIN_MIP_DIM: u32 = 16;

/// Fonte do blur: view do backdrop + identidade estável do par (textura, versão) para cache de
/// bind group.
#[derive(Clone, Copy)]
pub struct BlurSource<'a> {
    pub view: &'a wgpu::TextureView,
    pub id: u64,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct BlurRequest {
    /// Identidade do conteúdo do backdrop (muda ao trocar de asset).
    pub content_hash: u64,
    /// 0 para conteúdo estático; contador por frame novo para vídeo/cena viva.
    pub frame_token: u64,
    /// Blur em **px da fonte** (texels do backdrop). Converter de px de tela antes.
    pub blur_px: f32,
    /// `true` para imagem/vídeo opacos; `false` para preservar alpha pré-multiplicado (3D).
    pub opaque: bool,
}

/// Resultado de um blur. Vale até o próximo pedido de blur (os alvos podem mudar de lugar).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlurHandle {
    pub(super) set: usize,
    pub(super) slot: usize,
    /// Identidade da textura do resultado, para os caches de bind group (nunca 0).
    pub(super) uid: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct CacheKey {
    pub(super) content_hash: u64,
    /// Textura de origem: o mesmo caminho recarregado é outro conteúdo.
    pub(super) src_id: u64,
    pub(super) frame_token: u64,
    pub(super) blur_q: u16,
}

pub(super) struct ResultSlot {
    pub(super) tex: Tex,
    pub(super) size: (u32, u32),
    pub(super) key: Option<CacheKey>,
    pub(super) stamp: u64,
    pub(super) uid: u64,
}

/// Um alvo da pirâmide e o bind group que o lê.
pub(super) struct Level {
    tex: Tex,
    read: wgpu::BindGroup,
}

/// Pirâmide de **um** tamanho de fonte. Cada nível só ganha textura quando um blur passa por ele:
/// os níveis de cima (os maiores) quase nunca são usados.
pub(super) struct Targets {
    pub(super) src_size: (u32, u32),
    pub(super) sizes: [(u32, u32); MAX_LEVELS],
    /// Mips de downsample.
    down: [Option<Level>; MAX_LEVELS],
    /// Alvos temporários do passe horizontal da Gaussiana (1 por nível).
    horiz: [Option<Level>; MAX_LEVELS],
    /// Bind groups da fonte externa, por `BlurSource::id`, com o relógio do último uso.
    src_groups: HashMap<u64, (wgpu::BindGroup, u64)>,
    pub(super) slots: Vec<ResultSlot>,
    /// `(content_hash, src_id, frame_token)` da cadeia de descida e quantos níveis já estão
    /// calculados.
    down_key: Option<(u64, u64, u64)>,
    down_depth: usize,
    /// Até que nível a descida ainda guarda o conteúdo de antes do dano deste quadro.
    down_stale: usize,
    /// Relógio do último uso.
    used: u64,
}

impl Targets {
    fn new(src: (u32, u32), res_scale: f32) -> Self {
        Self {
            src_size: src,
            sizes: mip_sizes(src, res_scale),
            down: Default::default(),
            horiz: Default::default(),
            src_groups: HashMap::new(),
            slots: Vec::with_capacity(RESULT_SLOTS),
            down_key: None,
            down_depth: 0,
            down_stale: 0,
            used: 0,
        }
    }
}

/// Tamanhos da pirâmide. `res_scale` = qualidade (1,0 = mip 0 na resolução da saída).
pub(super) fn mip_sizes(src: (u32, u32), res_scale: f32) -> [(u32, u32); MAX_LEVELS] {
    let sw = src.0.max(1);
    let sh = src.1.max(1);
    let scale = if res_scale.is_finite() { res_scale.clamp(0.1, 1.0) } else { 1.0 };
    let mut w = ((sw as f32 * scale).round() as u32).max(MIN_MIP0_DIM.min(sw));
    let mut h = ((sh as f32 * scale).round() as u32).max(MIN_MIP0_DIM.min(sh));
    let mut sizes = [(1, 1); MAX_LEVELS];
    for size in &mut sizes {
        *size = (w.max(1), h.max(1));
        w = ((w as f32 * 0.5).round() as u32).max(MIN_MIP_DIM.min(sw));
        h = ((h as f32 * 0.5).round() as u32).max(MIN_MIP_DIM.min(sh));
    }
    sizes
}

pub(super) fn quantize_blur(src_px: f32) -> u16 {
    let q = (src_px.clamp(0.5, MAX_BLUR_SRC_PX) * 2.0).round();
    if q.is_finite() {
        q as u16
    } else {
        1
    }
}

/// Converte o blur quantizado (em texels da fonte) em `(nível, sigma_no_mip)`.
/// Escolhe o menor nível onde `sigma <= 3.2` (kernel de 15 taps cobre >98,5% da Gaussiana com
/// passo exato de 1,0 texel — zero ghosting!).
pub(super) fn plan_blur(blur_q: u16, src_w: u32, mip0_w: u32) -> (usize, f32) {
    let blur_src_px = f32::from(blur_q) * 0.5;
    let mip0_scale = mip0_w.max(1) as f32 / src_w.max(1) as f32;
    let mut sigma = (blur_src_px * SIGMA_PER_BLUR_PX * mip0_scale).max(0.4);
    let mut level = 0usize;
    while level + 1 < MAX_LEVELS && sigma > 3.2 {
        level += 1;
        sigma *= 0.5;
    }
    (level, sigma.clamp(0.45, 4.2))
}

pub(super) fn blur_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nivra_glass_blur_layout"),
        entries: &[
            dynamic_uniform_entry(0),
            texture_entry(1, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

pub(super) fn blur_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, ring: &ParamRing, view: &wgpu::TextureView) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nivra_glass_blur_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ring.binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Alcance do borrão de um nível, em texels dele: a descida mais os 7 da Gaussiana.
fn vertical_reach(level: usize) -> u32 {
    2 * (level as u32 + 1) + 7
}

pub(super) struct BlurPyramid {
    pub(super) down: wgpu::RenderPipeline,
    pub(super) gauss: wgpu::RenderPipeline,
    pub(super) layout: wgpu::BindGroupLayout,
    pub(super) sampler: wgpu::Sampler,
    /// Uma pirâmide por tamanho de fonte: a cena e as artes de fundo convivem no mesmo quadro.
    pub(super) targets: Vec<Targets>,
    pub(super) next_uid: u64,
    pub(super) clock: u64,
    /// O que tem `stamp >= frame_floor` já foi usado neste frame e não pode ser reciclado.
    pub(super) frame_floor: u64,
    /// Qualidade: fração da resolução da saída no mip 0 (`RenderQuality`).
    pub(super) res_scale: f32,
    pub(super) damage: Option<SourceDamage>,
}

impl BlurPyramid {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let layout = blur_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nivra_glass_blur_pipeline_layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nivra_glass_blur"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glass_blur.wgsl").into()),
        });
        let make = |label: &str, fs: &str| {
            fullscreen_pipeline(
                device,
                label,
                &pipeline_layout,
                &module,
                "vs_main",
                fs,
                PYRAMID_FORMAT,
            )
        };
        Self {
            down: make("nivra_glass_down", "fs_down"),
            gauss: make("nivra_glass_gauss", "fs_gauss"),
            layout,
            sampler: linear_clamp_sampler(device),
            targets: Vec::new(),
            next_uid: 1,
            clock: 1,
            frame_floor: 1,
            res_scale: 1.0,
            damage: None,
        }
    }

    /// Começa um frame e solta o que o anterior deixou de usar além da cota.
    pub(super) fn begin_frame(&mut self) {
        let last = self.frame_floor;
        self.frame_floor = self.clock + 1;
        if self.targets.len() > SIZE_SETS {
            self.targets.retain(|t| t.used >= last);
        }
        for t in &mut self.targets {
            // Um bind group parado seguraria a textura de uma imagem que já saiu da memória.
            t.src_groups.retain(|_, g| g.1 >= last);
            if t.slots.len() > RESULT_SLOTS {
                t.slots.retain(|s| s.stamp >= last);
            }
        }
    }

    pub(super) fn group(
        &self,
        device: &wgpu::Device,
        ring: &ParamRing,
        view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        blur_group(device, &self.layout, &self.sampler, ring, view)
    }

    /// Índice da pirâmide de fontes de tamanho `src`. Uma nova toma o lugar da que está há mais
    /// tempo sem uso, se já houver `SIZE_SETS`.
    fn set_for(&mut self, src: (u32, u32)) -> usize {
        if let Some(i) = self.targets.iter().position(|t| t.src_size == src) {
            return i;
        }
        let fresh = Targets::new(src, self.res_scale);
        let floor = self.frame_floor;
        let idle = self.targets.iter().enumerate().filter(|(_, t)| t.used < floor).min_by_key(|(_, t)| t.used).map(|(i, _)| i);
        match idle {
            Some(i) if self.targets.len() >= SIZE_SETS => {
                self.targets[i] = fresh;
                i
            }
            _ => {
                self.targets.push(fresh);
                self.targets.len() - 1
            }
        }
    }

    fn level(&self, device: &wgpu::Device, ring: &ParamRing, label: &str, size: (u32, u32)) -> Level {
        let tex = make_target(device, label, size, PYRAMID_FORMAT);
        let read = self.group(device, ring, &tex.view);
        Level { tex, read }
    }

    pub(super) fn release(&mut self) {
        self.targets.clear();
    }

    /// Bytes das texturas em uso.
    pub(super) fn bytes(&self) -> u64 {
        let of = |z: (u32, u32)| u64::from(z.0) * u64::from(z.1) * 4;
        let set = |t: &Targets| {
            let levels: u64 = (0..MAX_LEVELS).map(|l| of(t.sizes[l]) * (u64::from(t.down[l].is_some()) + u64::from(t.horiz[l].is_some()))).sum();
            levels + t.slots.iter().map(|s| of(s.size)).sum::<u64>()
        };
        self.targets.iter().map(set).sum()
    }

    pub(super) fn invalidate_content(&mut self, content_hash: u64) {
        for t in &mut self.targets {
            for slot in &mut t.slots {
                if slot.key.is_some_and(|k| k.content_hash == content_hash) {
                    slot.key = None;
                    slot.stamp = 0;
                }
            }
            if t.down_key.is_some_and(|k| k.0 == content_hash) {
                t.down_key = None;
                t.down_depth = 0;
                t.down_stale = 0;
            }
        }
    }

    /// Px da fonte em que um borrão de `blur_px` muda quando ela muda em `area`.
    pub(super) fn reach(&self, blur_px: f32, src: (u32, u32), area: Area) -> Area {
        let sizes = mip_sizes(src, self.res_scale);
        let (level, _) = plan_blur(quantize_blur(blur_px), src.0, sizes[0].0);
        let near = vertical_reach(level);
        // De volta à fonte, mais o texel vizinho que a ampliação bilinear mistura.
        scale_area(scale_area(area, src, sizes[level], [near; 2]), sizes[level], src, [1 << (level + 2); 2])
    }

    pub(super) fn view(&self, handle: BlurHandle) -> Option<&wgpu::TextureView> {
        self.targets.get(handle.set).and_then(|t| t.slots.get(handle.slot)).map(|s| &s.tex.view)
    }

    /// Garante o blur de `req` para `src` e devolve o slot. Grava os passes em `encoder`.
    /// `None`: sem blur necessário, fonte inválida ou recursos do frame esgotados.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn blur(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ring: &mut ParamRing,
        stats: &mut GlassStats,
        src: BlurSource<'_>,
        req: BlurRequest,
    ) -> Option<BlurHandle> {
        if src.width == 0
            || src.height == 0
            || !req.blur_px.is_finite()
            || req.blur_px <= MIN_BLUR_PX
        {
            return None;
        }
        let set = self.set_for((src.width, src.height));

        let blur_q = quantize_blur(req.blur_px);
        let key = CacheKey { content_hash: req.content_hash, src_id: src.id, frame_token: req.frame_token, blur_q };

        self.clock += 1;
        let now = self.clock;
        let floor = self.frame_floor;
        let t = &mut self.targets[set];
        t.used = now;

        // Acerto de cache.
        if let Some((slot, s)) = t.slots.iter_mut().enumerate().find(|(_, s)| s.key == Some(key)) {
            s.stamp = now;
            stats.blur_hits += 1;
            return Some(BlurHandle { set, slot, uid: s.uid });
        }

        let (level, sigma) = plan_blur(blur_q, src.width, t.sizes[0].0);
        let mip_size = t.sizes[level];
        let needs_mip0_down = src.width as f32 > t.sizes[0].0 as f32 * 1.15
            || src.height as f32 > t.sizes[0].1 as f32 * 1.15;

        // O fundo mudou só em parte: o borrão de antes é corrigido no lugar.
        let damage = self.damage.filter(|d| (d.content_hash, d.to) == (req.content_hash, req.frame_token));
        let before = damage.and_then(|d| {
            let key = CacheKey { frame_token: d.from, ..key };
            t.slots.iter().position(|s| s.key == Some(key) && s.size == mip_size)
        });

        // Lugar do resultado: o menos usado que este frame ainda não tocou, ou um novo.
        let idle = t
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.stamp < floor)
            .min_by_key(|(_, s)| (u8::from(s.size != mip_size), s.stamp))
            .map(|(i, _)| i);
        let idle = before.or(idle);
        if idle.is_none() && t.slots.len() >= MAX_RESULT_SLOTS {
            return None;
        }

        // Cadeia de descida reaproveitada entre blurs do mesmo conteúdo/frame.
        let chain = (req.content_hash, src.id, req.frame_token);
        if t.down_key != Some(chain) {
            let follows = damage.is_some_and(|d| t.down_key == Some((req.content_hash, src.id, d.from)));
            t.down_stale = if follows { t.down_depth } else { 0 };
            t.down_key = Some(chain);
            t.down_depth = 0;
        }
        let start_lvl = if needs_mip0_down { 0 } else { 1 };
        let need_down = needs_mip0_down || level > 0;
        let first_down = t.down_depth.max(start_lvl);
        let down_passes = if need_down && level >= first_down {
            level - first_down + 1
        } else {
            0
        };
        if ring.remaining() < down_passes + 2 {
            return None;
        }

        // Só agora se cria o que falta: nada acima disto pode desistir com o trabalho pela metade.
        let reads_src = !need_down || first_down == start_lvl;
        if reads_src && !self.targets[set].src_groups.contains_key(&src.id) {
            let group = self.group(device, ring, src.view);
            self.targets[set].src_groups.insert(src.id, (group, now));
        }
        for lvl in 0..=level {
            if need_down && lvl >= start_lvl && self.targets[set].down[lvl].is_none() {
                let made = self.level(device, ring, "nivra_glass_down", self.targets[set].sizes[lvl]);
                self.targets[set].down_stale = self.targets[set].down_stale.min(lvl);
                self.targets[set].down[lvl] = Some(made);
            }
        }
        if self.targets[set].horiz[level].is_none() {
            let made = self.level(device, ring, "nivra_glass_horiz", mip_size);
            self.targets[set].horiz[level] = Some(made);
        }
        let victim = match idle {
            Some(i) if self.targets[set].slots[i].size == mip_size => i,
            _ => {
                let slot = ResultSlot {
                    tex: make_target(device, "nivra_glass_result", mip_size, PYRAMID_FORMAT),
                    size: mip_size,
                    key: None,
                    stamp: 0,
                    uid: self.next_uid,
                };
                self.next_uid += 1;
                let slots = &mut self.targets[set].slots;
                match idle {
                    Some(i) if slots.len() >= RESULT_SLOTS => {
                        slots[i] = slot;
                        i
                    }
                    _ => {
                        slots.push(slot);
                        slots.len() - 1
                    }
                }
            }
        };
        let t = &mut self.targets[set];
        if let Some(g) = t.src_groups.get_mut(&src.id) {
            g.1 = now;
        }

        let src_size = (src.width, src.height);
        let part = |to: (u32, u32), reach: [u32; 2]| damage.map(|d| scale_area(d.area, src_size, to, reach));

        // Passo 1: Downsample 2× progressivo (anti-aliased, 4 taps bilineares).
        let force_opaque = if req.opaque { 1.0 } else { 0.0 };
        if need_down && level >= first_down {
            for lvl in first_down..=level {
                let (group, src_sz) = if lvl == start_lvl {
                    (&t.src_groups.get(&src.id)?.0, (src.width, src.height))
                } else {
                    (&t.down[lvl - 1].as_ref()?.read, t.sizes[lvl - 1])
                };
                let params = PassParams {
                    a: [
                        0.5 / src_sz.0.max(1) as f32,
                        0.5 / src_sz.1.max(1) as f32,
                        0.0,
                        if lvl == start_lvl { force_opaque } else { 0.0 },
                    ],
                    b: [0.0; 4],
                };
                let dyn_off = ring.push(queue, &params)?;
                // Cada descida alcança 1 texel da anterior, que já traz a folga dela: 2 por nível sobram.
                let area = part(t.sizes[lvl], [2 * (lvl as u32 + 1); 2]).filter(|_| lvl < t.down_stale);
                record_area(
                    encoder,
                    "nivra_glass_down_pass",
                    &self.down,
                    group,
                    dyn_off,
                    &t.down[lvl].as_ref()?.tex.view,
                    area,
                );
                let n = pixels(area.unwrap_or([0, 0, t.sizes[lvl].0, t.sizes[lvl].1]));
                stats.blur_pixels += n;
                stats.blur_reads += n * 4;
                stats.blur_passes += 1;
            }
            t.down_depth = t.down_depth.max(level + 1);
        }

        // Passo 2: Gaussiana separável densa de 15 taps (H → horiz[level], V → slots[victim]).
        let gauss_in = if need_down {
            &t.down[level].as_ref()?.read
        } else {
            &t.src_groups.get(&src.id)?.0
        };
        let params_h = PassParams {
            a: [
                1.0 / mip_size.0.max(1) as f32,
                0.0,
                sigma,
                if need_down { 0.0 } else { force_opaque },
            ],
            b: [0.0; 4],
        };
        let off_h = ring.push(queue, &params_h)?;
        // O passe vertical lê 7 linhas para cada lado do horizontal, que por isso refaz mais delas.
        let near = vertical_reach(level);
        let edge = 3 + mip_size.1.div_ceil(1000);
        let (area_h, area_v) = match before {
            Some(_) => (part(mip_size, [near, near + 8 + edge]), part(mip_size, [near, near])),
            None => (None, None),
        };
        let whole = [0, 0, mip_size.0, mip_size.1];
        let n = pixels(area_h.unwrap_or(whole)) + pixels(area_v.unwrap_or(whole));
        stats.blur_pixels += n;
        stats.blur_reads += n * 15;
        record_area(
            encoder,
            "nivra_glass_gauss_h",
            &self.gauss,
            gauss_in,
            off_h,
            &t.horiz[level].as_ref()?.tex.view,
            area_h,
        );
        stats.blur_passes += 1;

        let params_v = PassParams {
            a: [0.0, 1.0 / mip_size.1.max(1) as f32, sigma, 0.0],
            b: [0.0; 4],
        };
        let off_v = ring.push(queue, &params_v)?;
        record_area(
            encoder,
            "nivra_glass_gauss_v",
            &self.gauss,
            &t.horiz[level].as_ref()?.read,
            off_v,
            &t.slots[victim].tex.view,
            area_v,
        );
        stats.blur_passes += 1;

        let slot = &mut t.slots[victim];
        slot.key = Some(key);
        slot.stamp = now;
        stats.blur_misses += 1;
        Some(BlurHandle { set, slot: victim, uid: slot.uid })
    }
}
