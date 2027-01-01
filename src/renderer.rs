//! O quadro inteiro pronto: [`Renderer`] junta GPU, compositor, texto, imagens e vidro e cuida da
//! ordem das etapas. Quem precisa de outra ordem usa os módulos direto.
//!
//! São dois palcos. O de trás é a **cena** (fundo, biblioteca, papel de parede) e vai para uma
//! textura; o da **frente** (barras, painéis, janelas) é desenhado por cima, e o vidro dele borra a
//! cena de verdade. Vidro dentro de vidro borra o painel que está logo atrás.
//!
//! ```no_run
//! # fn quadro(r: &mut nivra::Renderer, janela: &mut nivra::gpu::WindowSurface) {
//! use nivra::{Font, GlassLook, Rect};
//!
//! r.begin(janela.size());
//! let mut p = r.back(1.0);
//! p.gradient(0, Rect::new(0.0, 0.0, 1280.0, 720.0), 0.0, [0.2, 0.1, 0.5, 1.0], [0.0, 0.4, 0.6, 1.0], [1.0, 1.0]);
//!
//! let mut p = r.front(1.0);
//! let cartao = Rect::new(80.0, 80.0, 420.0, 200.0);
//! p.glass_plate(10, cartao, 28.0, GlassLook { blur: 28.0, ..Default::default() });
//! p.text(11, "titulo", "Olá, Nivra", Font::new("Segoe UI", 40.0, 700), [112.0, 112.0], [1.0; 4]);
//!
//! r.finish();
//! r.present(janela, [0.0, 0.0, 0.0, 1.0]);
//! # }
//! ```

use crate::trace::span;
use crate::compositor::{BlendKind, Canvas, Compositor2D, QuadInstance, QuadKind, TextureId};
use crate::damage::{pixels, Damage};
use crate::geom::IDENTITY;
use crate::glass::{BlurMode, hash_combine, hash_str, GlassBackdrop, GlassLayer, GlassRenderer, GlassStats, LookKey, SourceDamage};
use crate::gpu::{FrameStatus, GpuContext, WindowSurface};
use crate::images::ImageCache;
use crate::painter::{Painter, TextTextures, Tools};
use crate::stages::{GlassStages, StageGpu, StageTarget};
use crate::text::TextSystem;

pub struct Renderer {
    // Ordem de queda: recursos da GPU antes do contexto.
    pub compositor: Compositor2D,
    pub text: TextSystem,
    text_tex: TextTextures,
    pub images: ImageCache,
    glass: GlassRenderer,
    layer: GlassLayer,
    back: Canvas,
    front: Canvas,
    blit: Canvas,
    targets: Option<Targets>,
    nested: Option<Nested>,
    /// A frente pronta, para redesenhar só o que muda nela. Só no desfoque leve, com vidro sobre vidro.
    held: Option<Held>,
    /// Este quadro passa por `held` em vez de ir direto para a tela.
    hold: bool,
    back_glass: GlassStages,
    front_glass: GlassStages,
    frame_token: u64,
    scene: SceneCache,
    /// O mesmo para a frente: é o que diz se o blur do vidro dentro de vidro ainda vale.
    front_cache: SceneCache,
    /// As texturas de [`Nested`] têm o quadro anterior inteiro; o valor é o `frame_token` do blur dele.
    front_drawn: Option<u64>,
    /// Redesenha a cena em todo quadro, mesmo parada. Serve para não deixar uma GPU integrada baixar
    /// o clock entre uma animação e outra.
    pub keep_busy: bool,
    pub gpu: GpuContext,
}

/// Texturas do tamanho da janela.
struct Targets {
    size: (u32, u32),
    /// A cena.
    scene: Target,
}

/// A frente pronta, guardada entre quadros enquanto pouca coisa muda nela.
struct Held {
    size: (u32, u32),
    front: Target,
    /// Quadros desde o último uso.
    idle: u32,
}

/// Texturas que só existem enquanto há vidro dentro de vidro.
struct Nested {
    size: (u32, u32),
    /// Cópia do que já foi desenhado: fundo do vidro de dentro.
    snap: Target,
    /// Palco da frente (depois vai para a tela).
    front: Target,
    /// Quadros desde o último uso.
    idle: u32,
}

/// Identidade da cena como fundo de vidro.
const SCENE: &str = "nivra.scene";
/// Idem para a cópia da frente, por nível.
const SNAP_FRONT: &str = "nivra.snap.front";

fn snapshot_hash(tag: &str, level: u32) -> u64 {
    hash_combine(hash_str(tag), u64::from(level))
}

/// Quadros sem vidro aninhado até soltar as texturas dele.
const NESTED_IDLE_FRAMES: u32 = 240;
/// De quantos em quantos quadros os textos fora de uso são soltos.
const TEXT_SWEEP_FRAMES: u64 = 600;

/// O que a textura da cena tem dentro agora. Se nada disso mudou, ela serve de novo.
#[derive(Default)]
struct SceneCache {
    valid: bool,
    /// O que mudou desde a última vez que ela foi desenhada.
    damage: Damage,
    /// Muda a cada vez que a cena é redesenhada: é o que diz ao blur se o dele ainda vale.
    token: u64,
    clear: [f32; 4],
    /// Quantos pixels dela já foram desenhados, desde o começo.
    pixels: u64,
    glass: Vec<LookKey>,
    next_glass: Vec<LookKey>,
}

impl SceneCache {
    /// Guarda os vidros do canvas neste quadro e soma ao dano o que mudou: quads, textos e vidros.
    fn update(&mut self, canvas: &Canvas, layer: &GlassLayer, compositor: &Compositor2D) -> Damage {
        std::mem::swap(&mut self.glass, &mut self.next_glass);
        self.glass.clear();
        for &m in &canvas.stage_markers {
            let version = layer.backdrop_of(m as usize).map_or(0, |id| compositor.texture_version(id));
            self.glass.extend(layer.look(m as usize, version));
        }
        let mut changed = canvas.damage();
        if self.glass.len() != self.next_glass.len() {
            changed = Damage::All;
        }
        for (a, b) in self.glass.iter().zip(&self.next_glass).filter(|(a, b)| a != b) {
            changed.add(a.bounds());
            changed.add(b.bounds());
        }
        self.damage.add(changed);
        changed
    }
}

struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    id: TextureId,
}

impl Renderer {
    /// `format` = formato da superfície onde o quadro sai (`WindowSurface::format`). No Windows as
    /// fontes instaladas já são encontradas pelo nome.
    pub fn new(gpu: GpuContext, format: wgpu::TextureFormat) -> Self {
        let (device, queue) = (gpu.device(), gpu.queue());
        let compositor = Compositor2D::new(device, queue, format);
        let glass = GlassRenderer::new(device, format);
        let text = TextSystem::new(device, queue);
        Self {
            text,
            text_tex: TextTextures::default(),
            images: ImageCache::new(),
            layer: glass.create_layer(device),
            glass,
            back: compositor.create_canvas(device),
            front: compositor.create_canvas(device),
            blit: compositor.create_canvas(device),
            targets: None,
            nested: None,
            held: None,
            hold: false,
            back_glass: GlassStages::new(),
            front_glass: GlassStages::new(),
            frame_token: 0,
            scene: SceneCache::default(),
            front_cache: SceneCache::default(),
            front_drawn: None,
            keep_busy: false,
            compositor,
            gpu,
        }
    }

    /// Prepara o atlas de letras e compila os shaders que só seriam usados na primeira imagem, no primeiro borrão e em cada
    /// receita registrada. Chame antes de mostrar a janela: no meio dos primeiros quadros, cada um
    /// custaria um engasgo.
    pub fn warm(&mut self) {
        self.images.warm(&mut self.compositor, self.gpu.device());
        self.text.warm(self.gpu.device(), self.gpu.queue());
    }

    // ───────────────────────── Desenhar ─────────────────────────

    /// Começa um quadro de `size` px. Tudo o que foi desenhado no anterior sai.
    pub fn begin(&mut self, size: (u32, u32)) {
        crate::turn::frame_begins();
        let size = (size.0.max(1), size.1.max(1));
        self.ensure_targets(size);
        self.back.begin(size.0, size.1);
        self.front.begin(size.0, size.1);
        self.glass.begin_build();
        self.layer.begin(size.0, size.1);
        self.images.begin_frame();
        if self.text.begin_pass().is_multiple_of(TEXT_SWEEP_FRAMES) {
            for slot in self.text.sweep_idle(TEXT_SWEEP_FRAMES) {
                self.text_tex.release(&slot, &mut self.compositor);
            }
        }
    }

    /// Solta tudo o que dá para refazer: imagens, textos, blur e as texturas da janela. Para quando
    /// ela some da tela; o próximo quadro carrega de novo só o que mostrar.
    pub fn release_memory(&mut self) {
        self.images.release_all(&mut self.compositor);
        self.text.clear();
        self.text_tex.clear(&mut self.compositor);
        self.glass.release();
        self.drop_held();
        let (targets, nested) = (self.targets.take(), self.nested.take());
        for id in targets.map(|t| t.scene.id).into_iter().chain(nested.into_iter().flat_map(|n| [n.snap.id, n.front.id])) {
            self.compositor.release_texture(id);
        }
        self.scene.valid = false;
        self.gpu.device().poll(wgpu::Maintain::Poll);
    }

    /// Contadores do blur (para medir: num quadro parado, `blur_passes` não anda).
    pub fn glass_stats(&self) -> GlassStats {
        self.glass.stats()
    }

    /// Escolhe como o vidro borra. Ver [`BlurMode`].
    pub fn set_blur_mode(&mut self, mode: BlurMode) {
        if self.glass.set_blur_mode(self.gpu.device(), mode) {
            self.drop_held();
            self.front_drawn = None;
            if let Some(n) = self.nested.take() {
                self.compositor.release_texture(n.snap.id);
                self.compositor.release_texture(n.front.id);
            }
            self.scene.valid = false;
        }
    }

    /// Bytes das texturas que o vidro usa: os borrões e, com vidro dentro de vidro, as cópias da tela.
    pub fn glass_bytes(&self) -> u64 {
        self.glass.blur_bytes() + self.nested.as_ref().map_or(0, |n| u64::from(n.size.0) * u64::from(n.size.1) * 8)
            + self.held.as_ref().map_or(0, |h| u64::from(h.size.0) * u64::from(h.size.1) * 4)
    }

    /// Pincel da cena, com `k` px por unidade. O vidro daqui precisa que você diga o que ele borra
    /// (`p.backdrop = p.image_backdrop(..)`): a cena ainda não existe para borrar a si mesma.
    pub fn back(&mut self, k: f32) -> Painter<'_> {
        let size = self.size();
        let (back, _, tools) = self.split();
        Painter::new(back, tools, size, k)
    }

    /// Pincel da frente: o vidro borra a cena.
    pub fn front(&mut self, k: f32) -> Painter<'_> {
        let (size, scene) = (self.size(), self.scene_backdrop());
        let (_, front, tools) = self.split();
        let mut p = Painter::new(front, tools, size, k);
        p.backdrop = scene;
        p
    }

    /// Um pincel para os dois palcos: `z >= front_z` vai para a frente.
    pub fn both(&mut self, k: f32, front_z: u32) -> Painter<'_> {
        let (size, scene) = (self.size(), self.scene_backdrop());
        let (back, front, tools) = self.split();
        Painter::new(back, tools, size, k).with_front(front, front_z, scene)
    }

    /// Pincel de um canvas à parte (outra janela). Termine com [`Renderer::present_canvas`].
    pub fn on<'a>(&'a mut self, canvas: &'a mut Canvas, size: (u32, u32), k: f32) -> Painter<'a> {
        Painter::new(canvas, self.split().2, size, k)
    }

    /// Canvas da frente, para quem empurra quads prontos.
    pub fn front_canvas(&mut self) -> &mut Canvas {
        &mut self.front
    }

    /// Canvas novo para uma segunda janela.
    pub fn create_canvas(&self) -> Canvas {
        self.compositor.create_canvas(self.gpu.device())
    }

    /// Encolhe e escurece o que está dentro de `rect`, nas camadas `z` (botão apertado).
    pub fn press(&mut self, rect: [f32; 4], z: (u32, u32), margin: f32, scale: f32, veil: f32) {
        self.back.press(rect, z, margin, scale, veil);
        self.front.press(rect, z, margin, scale, veil);
        self.layer.press(rect, margin, scale);
    }

    /// Textura da cena, para usar como imagem na frente.
    pub fn scene_texture(&self) -> Option<TextureId> {
        self.targets.as_ref().map(|t| t.scene.id)
    }

    fn size(&self) -> (u32, u32) {
        self.targets.as_ref().map_or((1, 1), |t| t.size)
    }

    fn split(&mut self) -> (&mut Canvas, &mut Canvas, Tools<'_>) {
        let tools = Tools {
            gpu: &self.gpu,
            compositor: &mut self.compositor,
            text: &mut self.text,
            text_tex: &mut self.text_tex,
            images: &mut self.images,
            glass: &mut self.layer,
        };
        (&mut self.back, &mut self.front, tools)
    }

    fn scene_backdrop(&self) -> Option<GlassBackdrop> {
        self.targets.as_ref().map(|t| screen_backdrop(t.scene.id, t.size, hash_str(SCENE)))
    }

    // ───────────────────────── Enviar ─────────────────────────

    /// Fecha o desenho: manda à GPU só o que mudou.
    pub fn finish(&mut self) {
        let Some(t) = &self.targets else { return };
        let (scene, size) = (t.scene.id, t.size);
        let full = |id: TextureId, canvas: &mut Canvas| {
            let half = [size.0 as f32 * 0.5, size.1 as f32 * 0.5];
            canvas.push(0, BlendKind::Copy, id, QuadInstance::new(half, half, IDENTITY, 1.0).kind(QuadKind::Opaque));
        };
        // A cena entra na frente como um quad de tela cheia, por baixo de tudo.
        full(scene, &mut self.front);
        span("letras", || self.flush_text());
        span("quads", || {
            self.back.flush(&self.compositor, self.gpu.device(), self.gpu.queue());
            self.front.flush(&self.compositor, self.gpu.device(), self.gpu.queue());
        });

        self.back_glass.measure(&self.layer, &self.back);
        self.front_glass.measure(&self.layer, &self.front);
        if self.glass.blur_mode() == BlurMode::Lean {
            self.back_glass.rest(&mut self.layer, &self.back);
            self.front_glass.rest(&mut self.layer, &self.front);
        }
        self.ensure_nested(size, self.back_glass.nested() || self.front_glass.nested());
        if let Some(n) = &self.nested {
            let snap = |tag: &str, level: u32| screen_backdrop(n.snap.id, size, snapshot_hash(tag, level));
            self.back_glass.set_backdrops(&mut self.layer, |l| snap("nivra.snap.back", l));
            self.front_glass.set_backdrops(&mut self.layer, |l| snap(SNAP_FRONT, l));
            if self.front_glass.nested() {
                self.blit.begin(size.0, size.1);
                full(n.front.id, &mut self.blit);
                self.blit.flush(&self.compositor, self.gpu.device(), self.gpu.queue());
            }
        }
        span("vidro", || self.glass.flush(&mut self.layer, self.gpu.device(), self.gpu.queue()));

        // A cena guardada ainda serve? E o que está sob o vidro de dentro, na frente?
        self.scene.update(&self.back, &self.layer, &self.compositor);
        // O vidro aninhado copia o que já foi desenhado: a cena dele é refeita inteira.
        if self.scene.damage != Damage::None && self.back_glass.nested() || self.keep_busy {
            self.scene.valid = false;
        }
        if self.front_cache.update(&self.front, &self.layer, &self.compositor) != Damage::None {
            self.front_cache.token = self.front_cache.token.wrapping_add(1);
        }
        // Mudou pouco: vale guardar a frente. Mudando quase tudo, ela sai direto na tela.
        let small = |d: Damage| d.area(size).is_some();
        self.hold = self.front_glass.rested() && self.scene.valid && small(self.scene.damage) && small(self.front_cache.damage);
        self.ensure_held(size);
        if let Some(h) = self.held.as_ref().filter(|_| self.hold) {
            self.blit.begin(size.0, size.1);
            full(h.front.id, &mut self.blit);
            self.blit.flush(&self.compositor, self.gpu.device(), self.gpu.queue());
        }
    }

    fn ensure_held(&mut self, size: (u32, u32)) {
        let fits = self.held.as_ref().is_some_and(|h| h.size == size);
        if self.hold && !fits {
            self.drop_held();
            let front = make_target(&mut self.compositor, self.gpu.device(), "nivra_front", DRAWN, size, None);
            self.held = Some(Held { size, front, idle: 0 });
            self.front_drawn = None;
        }
        let Some(h) = self.held.as_mut() else { return };
        h.idle = if self.hold { 0 } else { h.idle + 1 };
        if h.idle > NESTED_IDLE_FRAMES || h.size != size {
            self.drop_held();
        }
    }

    fn drop_held(&mut self) {
        if let Some(h) = self.held.take() {
            self.compositor.release_texture(h.front.id);
            self.front_drawn = None;
        }
    }

    /// Desenha os textos que mudaram e avisa quem usa as texturas deles, que são as mesmas.
    fn flush_text(&mut self) {
        self.text.flush(self.gpu.device(), self.gpu.queue());
        self.text_tex.touch(&self.text.take_rewritten(), &mut self.compositor);
    }

    /// Pixels da cena redesenhados até agora (para medir).
    pub fn scene_pixels(&self) -> u64 {
        self.scene.pixels
    }

    /// O mesmo para a frente, quando há vidro dentro de vidro. No desfoque leve, só o que foi para a
    /// frente guardada.
    pub fn nested_pixels(&self) -> u64 {
        self.front_cache.pixels
    }

    /// Espera a vez do próximo quadro de `surface`. Ver [`WindowSurface::wait_frame`].
    pub fn wait_frame(&self, surface: &mut WindowSurface) {
        surface.wait_frame(&self.gpu);
    }

    /// Desenha o quadro fechado em `surface` e apresenta.
    pub fn present(&mut self, surface: &mut WindowSurface, clear: [f32; 4]) -> FrameStatus {
        let status = self.show(surface, clear);
        crate::turn::frame_ends();
        status
    }

    fn show(&mut self, surface: &mut WindowSurface, clear: [f32; 4]) -> FrameStatus {
        self.frame_token = self.frame_token.wrapping_add(1);
        let Some(t) = &self.targets else { return FrameStatus::Retry };
        let gpu = StageGpu { device: self.gpu.device(), queue: self.gpu.queue(), frame_token: self.frame_token };
        let (compositor, glass, layer, cache) = (&self.compositor, &mut self.glass, &mut self.layer, &mut self.scene);
        let (front_cache, front_drawn) = (&mut self.front_cache, &mut self.front_drawn);
        let nested = self.nested.as_ref();
        let scene_version = compositor.texture_version(t.scene.id);
        let snap = nested.map(|n| (n.snap.id, &n.snap.view, compositor.texture_version(n.snap.id)));
        let backdrop = |id: TextureId| {
            if id == t.scene.id {
                return Some((&t.scene.view, scene_version));
            }
            match snap {
                Some((snap, view, version)) if id == snap => Some((view, version)),
                _ => compositor.texture_view(id).map(|v| (v, compositor.texture_version(id))),
            }
        };
        // Sem vidro aninhado a cópia nunca é feita: a própria cena ocupa o lugar no descritor.
        let snapshot = nested.map_or(&t.scene.texture, |n| &n.snap.texture);
        let to = StageTarget { texture: &t.scene.texture, view: &t.scene.view, snapshot, size: t.size, clear, area: None, copied: None };
        surface.render_with(&self.gpu, |encoder, view| {
            glass.begin_prepare();
            // 1) Cena numa textura, se ela mudou.
            let whole = !cache.valid || cache.clear != clear;
            let area = if whole { None } else { cache.damage.area(t.size) };
            let same_clear = cache.clear == clear;
            glass.set_damage(None);
            if area.is_none_or(|a| pixels(a) > 0) {
                self.back_glass.prepare_base(compositor, &self.back, glass, layer, encoder, gpu, &backdrop);
                self.back_glass.render(compositor, glass, layer, encoder, gpu, &self.back, StageTarget { area, ..to }, &backdrop);
                let from = cache.token;
                (cache.valid, cache.clear, cache.token) = (true, clear, from.wrapping_add(1));
                cache.pixels += area.map_or(u64::from(t.size.0) * u64::from(t.size.1), pixels);
                // O desfoque da cena, na frente, também só refaz essa parte.
                glass.set_damage(area.map(|area| SourceDamage { content_hash: hash_str(SCENE), from, to: cache.token, area }));
            }
            cache.damage = Damage::None;
            // 2) Frente: a cena composta e o vidro que borra o que já está pronto neste quadro.
            self.front_glass.prepare_base(compositor, &self.front, glass, layer, encoder, StageGpu { frame_token: cache.token, ..gpu }, &backdrop);
            if let Some(h) = self.held.as_ref().filter(|_| self.hold) {
                glass.finish_prepare();
                let all = match (*front_drawn, area, front_cache.damage.area(t.size)) {
                    (Some(_), Some(scene), Some(front)) if same_clear => self.front_glass.spread(glass, layer, t.size, scene, front).map(|(_, all)| all),
                    _ => None,
                };
                front_cache.pixels += all.map_or(u64::from(t.size.0) * u64::from(t.size.1), pixels);
                if all.is_none_or(|a| pixels(a) > 0) {
                    let (g, l) = (&*glass, &*layer);
                    compositor.render_area(encoder, &h.front.view, Some(clear), &self.front, 0..compositor.batch_count(&self.front), all, |pass, m| g.draw(l, pass, m));
                }
                (*front_drawn, front_cache.damage) = (Some(0), Damage::None);
                compositor.render(encoder, view, clear, &self.blit);
                return;
            }
            match nested {
                Some(n) if self.front_glass.nested() => {
                    // Só refaz o blur de dentro se a cena ou a frente mudaram, e só onde.
                    let token = hash_combine(cache.token, front_cache.token);
                    let parts = match (*front_drawn, area, front_cache.damage.area(t.size)) {
                        (Some(_), Some(scene), Some(front)) if same_clear => self.front_glass.spread(glass, layer, t.size, scene, front),
                        _ => None,
                    };
                    let from = *front_drawn;
                    glass.set_damage(parts.zip(from).map(|((area, _), from)| SourceDamage { content_hash: snapshot_hash(SNAP_FRONT, 1), from, to: token, area }));
                    let to = StageTarget {
                        texture: &n.front.texture,
                        view: &n.front.view,
                        // Sem nada a refazer, o passe ainda roda num canto: mantém vivos os borrões em uso.
                        area: parts.map(|(_, all)| if pixels(all) == 0 { [0, 0, t.size.0.min(2), t.size.1.min(2)] } else { all }),
                        copied: parts.map(|(copied, _)| copied),
                        ..to
                    };
                    front_cache.pixels += to.area.map_or(u64::from(t.size.0) * u64::from(t.size.1), pixels);
                    self.front_glass.render(compositor, glass, layer, encoder, StageGpu { frame_token: token, ..gpu }, &self.front, to, &backdrop);
                    (*front_drawn, front_cache.damage) = (Some(token), Damage::None);
                    glass.finish_prepare();
                    compositor.render(encoder, view, clear, &self.blit);
                }
                _ => {
                    (*front_drawn, front_cache.damage) = (None, Damage::None);
                    glass.finish_prepare();
                    let (g, l) = (&*glass, &*layer);
                    compositor.render_with(encoder, view, clear, &self.front, |pass, marker| g.draw(l, pass, marker));
                }
            }
        })
    }

    /// Fecha e apresenta um canvas à parte (sem vidro).
    pub fn present_canvas(&mut self, canvas: &mut Canvas, surface: &mut WindowSurface, clear: [f32; 4]) -> FrameStatus {
        crate::turn::frame_begins();
        self.flush_text();
        let (device, queue) = (self.gpu.device(), self.gpu.queue());
        canvas.flush(&self.compositor, device, queue);
        let status = surface.render_with(&self.gpu, |encoder, view| self.compositor.render(encoder, view, clear, canvas));
        crate::turn::frame_ends();
        status
    }

    /// Texturas no tamanho da janela (recriadas só quando ele muda).
    fn ensure_targets(&mut self, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let old = self.targets.as_ref().map(|t| t.scene.id);
        let scene = make_target(&mut self.compositor, self.gpu.device(), "nivra_scene", DRAWN, size, old);
        self.targets = Some(Targets { size, scene });
        self.scene.valid = false;
    }

    /// Texturas do vidro aninhado: nascem no primeiro quadro que precisa delas e saem depois de um
    /// tempo sem uso.
    fn ensure_nested(&mut self, size: (u32, u32), needed: bool) {
        if !needed {
            let expired = self.nested.as_mut().is_some_and(|n| {
                n.idle += 1;
                n.idle > NESTED_IDLE_FRAMES || n.size != size
            });
            if let Some(n) = self.nested.take_if(|_| expired) {
                self.compositor.release_texture(n.snap.id);
                self.compositor.release_texture(n.front.id);
            }
            return;
        }
        if let Some(n) = self.nested.as_mut().filter(|n| n.size == size) {
            n.idle = 0;
            return;
        }
        let old = self.nested.as_ref().map(|n| (n.snap.id, n.front.id));
        let snap = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let snap = make_target(&mut self.compositor, self.gpu.device(), "nivra_snapshot", snap, size, old.map(|o| o.0));
        let front = make_target(&mut self.compositor, self.gpu.device(), "nivra_front", DRAWN, size, old.map(|o| o.1));
        self.nested = Some(Nested { size, snap, front, idle: 0 });
        self.front_drawn = None;
    }
}

/// Usos de uma textura que é alvo, vira imagem e é copiada.
const DRAWN: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TEXTURE_BINDING).union(wgpu::TextureUsages::COPY_SRC);

/// Textura de `size` no formato da saída; `old` = id a reaproveitar.
fn make_target(compositor: &mut Compositor2D, device: &wgpu::Device, label: &str, usage: wgpu::TextureUsages, size: (u32, u32), old: Option<TextureId>) -> Target {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: compositor.format(),
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let id = compositor.bind_view(device, old, &view);
    Target { texture, view, id }
}

/// Fundo de vidro que é uma textura do tamanho da tela, refeita durante os quadros.
fn screen_backdrop(texture: TextureId, size: (u32, u32), content_hash: u64) -> GlassBackdrop {
    GlassBackdrop { texture, size, uv_rect: [0.0, 0.0, 1.0, 1.0], src_per_screen_px: 1.0, content_hash, live: true, opaque: true }
}
