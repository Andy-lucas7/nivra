//! Imagens: decodificação em thread com limites, redução à saída e upload com mips.
//! Quem desenha pede a textura com `ImageCache::get` a cada quadro e recebe `None` enquanto a
//! decodificação não terminou. Caminhos de `bake::baked_path` são desenhados na GPU.
//!
//! Uma imagem de tela cheia mostrada numa miniatura não ocupa a memória da tela cheia: quem pede
//! diz o tamanho em que ela aparece ([`Need`]) e o cache guarda só a redução (metade, um quarto…)
//! que a GPU usaria dos mips dela. Se depois ela aparecer maior, a redução maior é carregada e a
//! menor segue na tela até lá.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use crate::bake::{BackdropBlur, Baked, Baker, Recipe, SourceImage, BAKED};
use crate::compositor::{Compositor2D, ReadyTexture, TextureId, Uploader};

#[derive(Clone, Copy)]
pub struct ImageEntry {
    pub id: TextureId,
    /// Tamanho da imagem (para proporção e recorte), mesmo que a textura seja uma redução dela.
    pub w: u32,
    pub h: u32,
    /// Tamanho da textura.
    pub tex: (u32, u32),
}

/// Em que tamanho a imagem vai aparecer, em px da tela.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Need {
    /// Inteira, como veio (até o tamanho que cobre a saída).
    Full,
    /// Cobrindo uma caixa.
    Cover(f32, f32),
    /// Inteira dentro de uma caixa.
    Contain(f32, f32),
}

/// Reduções guardadas: inteira, 1/2, 1/4, 1/8 e 1/16.
const LEVELS: usize = 5;
/// Folga sobre o tamanho pedido: a imagem em perspectiva ou crescendo num toque passa um pouco dele.
const NEED_MARGIN: f32 = 1.15;

impl Need {
    /// Menor redução de uma imagem `w`×`h` que ainda tem pelo menos um texel por px da tela.
    fn level(self, (w, h): (u32, u32)) -> usize {
        let (w, h) = (w.max(1) as f32, h.max(1) as f32);
        let scale = match self {
            Need::Full => return 0,
            Need::Cover(bw, bh) => (bw / w).max(bh / h),
            Need::Contain(bw, bh) => (bw / w).min(bh / h),
        } * NEED_MARGIN;
        let mut level = 0;
        while level + 1 < LEVELS && scale * ((2 << level) as f32) <= 1.0 {
            level += 1;
        }
        level
    }
}

/// Tamanho da redução `level` (como o mip de mesmo número).
fn level_size((w, h): (u32, u32), level: usize) -> (u32, u32) {
    ((w >> level).max(1), (h >> level).max(1))
}

/// Teto de memória da decodificação de uma imagem (bytes).
const IMAGE_MAX_ALLOC_BYTES: u64 = 512 * 1024 * 1024;
/// Lado máximo aceito na decodificação (px); maiores são recusados.
const IMAGE_MAX_SIDE: u32 = 16384;

/// Fator (≤ 1) para a imagem ainda cobrir a saída inteira (`viewport`) sem ultrapassar `max`.
/// Maior que isso só gastaria VRAM: na tela ela nunca aparece maior que a saída.
fn image_target_scale(size: (u32, u32), viewport: (u32, u32), max: u32) -> f32 {
    let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
    let cover = (viewport.0.max(1) as f32 / w).max(viewport.1.max(1) as f32 / h);
    let device = max.max(1) as f32 / w.max(h);
    cover.min(device).min(1.0)
}

/// Acorda o loop do app quando uma imagem termina de decodificar.
pub type ImageWaker = Arc<dyn Fn() + Send + Sync>;

static IMAGE_WAKER: OnceLock<ImageWaker> = OnceLock::new();

/// Acorda o loop (o mesmo aviso de quando uma imagem fica pronta).
pub fn wake() {
    if let Some(w) = IMAGE_WAKER.get() {
        w();
    }
}

/// Registra o acordador (uma vez, na criação do app).
pub fn set_image_waker(waker: ImageWaker) {
    if IMAGE_WAKER.set(waker).is_err() {
        eprintln!("[nivra] image waker já registrado");
    }
}

/// Pixels RGBA8 pré-multiplicados prontos para upload.
struct DecodedImage {
    /// Tamanho da imagem inteira e a redução que veio.
    full: (u32, u32),
    level: usize,
    size: (u32, u32),
    rgba: Vec<u8>,
}

/// Imagem decodificada e já preparada para a GPU.
struct ReadyImage {
    full: (u32, u32),
    level: usize,
    size: (u32, u32),
    texture: ReadyTexture,
}

/// Uma redução na GPU.
struct Loaded {
    id: TextureId,
    size: (u32, u32),
    /// Último pedido (`ImageCache::tick`).
    used: u64,
    seen: Instant,
}

impl Loaded {
    /// Bytes na GPU (RGBA + mips ≈ 4/3).
    fn bytes(&self) -> u64 {
        u64::from(self.size.0) * u64::from(self.size.1) * 16 / 3
    }
}

#[derive(Default)]
struct Image {
    full: (u32, u32),
    levels: [Option<Loaded>; LEVELS],
}

impl Image {
    /// A redução `want`; sem ela, a melhor que houver: uma maior, senão a menos reduzida.
    fn best(&self, want: usize) -> Option<usize> {
        let has = |l: &usize| self.levels[*l].is_some();
        (0..=want).rev().find(has).or_else(|| (want + 1..LEVELS).find(has))
    }
}

/// Imagens: decodificadas em threads (nunca no loop de render) e enviadas à GPU no primeiro
/// `get` depois de prontas. Enquanto decodifica, `get` devolve `None`.
#[derive(Default)]
pub struct ImageCache {
    loaded: HashMap<String, Image>,
    failed: HashSet<String>,
    pending: HashMap<String, Pending>,
    /// Alguma decodificação terminou desde o último `take_completed`.
    completed: Arc<AtomicBool>,
    /// Contador de pedidos (para soltar as imagens mais antigas).
    tick: u64,
    /// Bytes de textura vivos e o teto deles (`None` = `auto_budget` da saída).
    bytes: u64,
    budget: Option<u64>,
    viewport: (u32, u32),
    /// Envios à GPU feitos no quadro atual (o limite evita um quadro longo ao abrir a biblioteca).
    uploads: u32,
    upload_ms: f32,
    /// Sobrou imagem pronta esperando a vez de subir: pede outro quadro.
    backlog: bool,
    baker: Option<Arc<Baker>>,
    recipes: HashMap<&'static str, SharedRecipe>,
    /// Imagens assadas sendo desenhadas pelas threads.
    baking: HashMap<String, Baking>,
}

type SharedRecipe = Arc<Mutex<Box<dyn Recipe>>>;

struct Baking {
    rx: mpsc::Receiver<Option<Baked>>,
    asked: u64,
    _owner: Arc<()>,
}

/// Envios à GPU por quadro e tempo máximo gasto neles: o resto fica para o quadro seguinte.
const UPLOADS_PER_FRAME: u32 = 3;
const UPLOAD_MS_PER_FRAME: f32 = 2.0;

/// Imagem na fila, decodificando ou pronta esperando a vez de subir para a GPU.
struct Pending {
    rx: mpsc::Receiver<Option<ReadyImage>>,
    /// Último pedido dela (`ImageCache::tick`).
    asked: u64,
    /// Enquanto existir, ainda há quem queira a imagem: a fila pula os trabalhos sem dono.
    needs: Arc<Needs>,
    _owner: Arc<()>,
}

/// Tamanhos pedidos para uma imagem ainda na fila: a mesma arte costuma aparecer em mais de um
/// lugar do mesmo quadro, e assim o arquivo é decodificado uma vez só, para o maior deles.
struct Needs(Mutex<Vec<Need>>);

impl Needs {
    fn add(&self, need: Need) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !all.contains(&need) {
            // Uma animação pede um tamanho novo por quadro: basta o último.
            if all.len() >= 8 {
                all.pop();
            }
            all.push(need);
        }
    }

    fn level(&self, size: (u32, u32)) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|n| n.level(size)).min().unwrap_or(0)
    }
}

struct Job {
    /// Prepara a imagem e a entrega; `false` = ninguém mais a espera.
    run: Box<dyn FnOnce() -> bool + Send>,
    /// Avisa quem espera; sem ninguém esperando, o trabalho é só soltar memória.
    waiter: Option<(Arc<AtomicBool>, Weak<()>)>,
}

/// Fila de decodificação com poucas threads fixas. Antes cada imagem abria uma thread: uma
/// biblioteca grande lançava dezenas de decodificações juntas, disputava a CPU com o loop de
/// render e esgotava a RAM. O último pedido sai primeiro (é o que está na tela agora).
struct Pool {
    queue: Mutex<Vec<Job>>,
    ready: std::sync::Condvar,
}

fn pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = Arc::new(Pool { queue: Mutex::new(Vec::new()), ready: std::sync::Condvar::new() });
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 4).clamp(2, 4));
        for i in 0..workers {
            let p = Arc::clone(&pool);
            let _ = std::thread::Builder::new().name(format!("nivra-image-decode-{i}")).spawn(move || loop {
                let job = {
                    let mut q = p.queue.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(j) = q.pop() {
                            break j;
                        }
                        q = p.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                };
                if job.waiter.as_ref().is_some_and(|(_, owner)| owner.strong_count() == 0) {
                    continue;
                }
                let delivered = (job.run)();
                let Some((done, _)) = job.waiter else { continue };
                done.store(true, Ordering::Release);
                if delivered {
                    if let Some(wake) = IMAGE_WAKER.get() {
                        wake();
                    }
                }
            });
        }
        pool
    })
}

/// Manda `work` para as threads. O dono devolvido é quem espera: solto, o trabalho ainda na fila é pulado.
fn enqueue<T: Send + 'static>(done: &Arc<AtomicBool>, work: impl FnOnce() -> T + Send + 'static) -> (mpsc::Receiver<T>, Arc<()>) {
    let (tx, rx) = mpsc::channel();
    let owner = Arc::new(());
    pool().push(Job { run: Box::new(move || tx.send(work()).is_ok()), waiter: Some((Arc::clone(done), Arc::downgrade(&owner))) });
    (rx, owner)
}

/// Solta `memory` numa das threads, quando a GPU acabar o que já foi enviado. Sem isto, quem devolve
/// os megabytes de uma imagem é o quadro que vê a GPU terminar.
pub(crate) fn release_after(queue: &wgpu::Queue, memory: impl Send + 'static) {
    queue.on_submitted_work_done(move || {
        pool().push(Job {
            run: Box::new(move || {
                crate::turn::outside_frame(|| drop(memory));
                false
            }),
            waiter: None,
        });
    });
}

impl Pool {
    fn push(&self, job: Job) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).push(job);
        self.ready.notify_one();
    }
}

/// Teto padrão de memória das imagens: 10 telas cheias da saída (79 MB em 1080p), entre 64 e 256 MB.
/// Acima dele as menos usadas recentemente saem.
fn auto_budget((w, h): (u32, u32)) -> u64 {
    (u64::from(w) * u64::from(h) * 4 * 10).clamp(64 << 20, 256 << 20)
}
/// Nada pedido nos últimos pedidos (≈ vários quadros) é solto: ainda pode estar na tela.
const KEEP_RECENT: u64 = 6000;
/// Texturas soltas por chamada de [`ImageCache::release_unused`]: soltar muitas juntas atrasa o quadro.
const UNUSED_PER_CALL: usize = 3;
/// Imagens esperando que ficam guardadas mesmo sem ninguém pedir (rolagem que vai e volta).
const PENDING_IDLE: usize = 12;

impl ImageCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Teto de memória de GPU das imagens. As que estão na tela ficam, mesmo que passem dele.
    pub fn set_budget(&mut self, bytes: u64) {
        self.budget = Some(bytes);
    }

    /// Bytes de GPU ocupados pelas imagens.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// A imagem inteira.
    pub fn get(
        &mut self,
        path: &Path,
        viewport: (u32, u32),
        compositor: &mut Compositor2D,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<ImageEntry> {
        self.get_for(path, Need::Full, viewport, compositor, device, queue)
    }

    /// A imagem para aparecer no tamanho `need`.
    pub fn get_for(
        &mut self,
        path: &Path,
        need: Need,
        viewport: (u32, u32),
        compositor: &mut Compositor2D,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<ImageEntry> {
        let key = path.to_string_lossy();
        self.viewport = viewport;
        self.tick += 1;
        let tick = self.tick;
        // O que já dá para mostrar, e se serve de vez ou só enquanto a redução maior não chega.
        let mut shown = None;
        if let Some(img) = self.loaded.get_mut(&*key) {
            let want = need.level(img.full);
            if let Some((level, l)) = img.best(want).and_then(|l| Some((l, img.levels[l].as_mut()?))) {
                l.used = tick;
                l.seen = Instant::now();
                let entry = ImageEntry { id: l.id, w: img.full.0, h: img.full.1, tex: l.size };
                if level <= want {
                    return Some(entry);
                }
                shown = Some(entry);
            }
        }
        if self.failed.contains(&*key) {
            return shown;
        }
        let key = key.into_owned();
        if let Some(spec) = key.strip_prefix(BAKED) {
            let spec = spec.to_string();
            return self.bake(key, &spec, viewport, compositor, device, queue);
        }
        let Some(wait) = self.pending.get_mut(&key) else {
            self.spawn_decode(path, key, compositor.max_texture_dim(), viewport, need, compositor.uploader(device));
            return shown;
        };
        wait.asked = tick;
        wait.needs.add(need);
        if self.uploads >= UPLOADS_PER_FRAME || self.upload_ms >= UPLOAD_MS_PER_FRAME {
            // Já subiu o bastante neste quadro: a imagem pronta espera o próximo.
            self.backlog = true;
            return shown;
        }
        let ready = match wait.rx.try_recv() {
            Ok(ready) => ready,
            Err(mpsc::TryRecvError::Empty) => return shown,
            // Thread caiu (pânico no decoder): trata como falha.
            Err(mpsc::TryRecvError::Disconnected) => None,
        };
        self.pending.remove(&key);
        let t0 = std::time::Instant::now();
        let loaded = ready.map(|img| {
            let id = crate::trace::span("subir imagem", || compositor.adopt(device, img.texture));
            (img.full, img.level, Loaded { id, size: img.size, used: tick, seen: Instant::now() })
        });
        self.uploads += 1;
        self.upload_ms += t0.elapsed().as_secs_f32() * 1000.0;
        match loaded {
            Some((full, level, l)) => Some(self.keep(key, full, level, l, compositor)),
            None => {
                eprintln!("[nivra] imagem não carregou: {}", path.display());
                self.failed.insert(key);
                shown
            }
        }
    }

    fn keep(&mut self, key: String, full: (u32, u32), level: usize, l: Loaded, compositor: &mut Compositor2D) -> ImageEntry {
        let entry = ImageEntry { id: l.id, w: full.0, h: full.1, tex: l.size };
        self.bytes += l.bytes();
        let img = self.loaded.entry(key).or_default();
        img.full = full;
        if let Some(old) = img.levels[level].replace(l) {
            self.bytes = self.bytes.saturating_sub(old.bytes());
            compositor.release_texture(old.id);
        }
        self.trim(self.budget.unwrap_or(auto_budget(self.viewport)), compositor);
        entry
    }

    /// Compila já os shaders das imagens e das receitas registradas. Ver [`crate::Renderer::warm`].
    pub(crate) fn warm(&mut self, compositor: &mut Compositor2D, device: &wgpu::Device) {
        std::thread::scope(|s| {
            s.spawn(|| compositor.warm_mips(device));
            self.baker.get_or_insert_with(|| Arc::new(Baker::new(device))).warm(self.recipes.values(), device);
        });
    }

    /// Ensina a desenhar os caminhos `baked_path(kind, ..)`.
    pub fn register_recipe(&mut self, kind: &'static str, recipe: Box<dyn Recipe>) {
        self.recipes.insert(kind, Arc::new(Mutex::new(recipe)));
    }

    /// Uma imagem assada: a fonte dela decodifica como qualquer outra e uma thread grava o desenho.
    #[allow(clippy::too_many_arguments)]
    fn bake(&mut self, key: String, spec: &str, viewport: (u32, u32), compositor: &mut Compositor2D, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<ImageEntry> {
        if let Some(wait) = self.baking.get_mut(&key) {
            wait.asked = self.tick;
            return self.baked(key, compositor, device);
        }
        let (kind, args) = spec.split_once('|')?;
        let Some(recipe) = self.recipes.get(kind).cloned() else {
            eprintln!("[nivra] receita de imagem desconhecida: {kind}");
            self.failed.insert(key);
            return None;
        };
        let Ok(want) = recipe.try_lock().map(|r| r.source(args)) else {
            // Uma thread está desenhando outra desta família: pede de novo no próximo quadro.
            self.backlog = true;
            return None;
        };
        let mut source = None;
        if let Some(want) = want {
            match self.get_for(&want.path, want.need, viewport, compositor, device, queue) {
                Some(e) => source = compositor.texture_view(e.id).map(|v| SourceImage { view: v.clone(), width: e.w, height: e.h }),
                None => {
                    if !self.failed.contains(&*want.path.to_string_lossy()) {
                        return None; // ainda decodificando
                    }
                    if want.required {
                        self.failed.insert(key);
                        return None;
                    }
                }
            }
        }
        let baker = Arc::clone(self.baker.get_or_insert_with(|| Arc::new(Baker::new(device))));
        let (args, device, queue) = (args.to_string(), device.clone(), queue.clone());
        let (rx, owner) = enqueue(&self.completed, move || {
            let mut recipe = recipe.lock().unwrap_or_else(|e| e.into_inner());
            crate::turn::outside_frame(|| {
                crate::trace::span("desenhar assada", || crate::gpu::survives(|| baker.bake(recipe.as_mut(), &args, source.as_ref(), &device, &queue)).flatten())
            })
        });
        self.baking.insert(key, Baking { rx, asked: self.tick, _owner: owner });
        None
    }

    /// Passa a usar uma imagem assada, se a thread já a terminou.
    fn baked(&mut self, key: String, compositor: &mut Compositor2D, device: &wgpu::Device) -> Option<ImageEntry> {
        if self.uploads >= UPLOADS_PER_FRAME || self.upload_ms >= UPLOAD_MS_PER_FRAME {
            self.backlog = true;
            return None;
        }
        let baked = match self.baking.get(&key)?.rx.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return None,
            done => done.ok().flatten(),
        };
        self.baking.remove(&key);
        let Some(baked) = baked else {
            self.failed.insert(key);
            return None;
        };
        let t0 = std::time::Instant::now();
        let (id, w, h) = crate::trace::span("subir assada", || baked.adopt(compositor, device));
        self.uploads += 1;
        self.upload_ms += t0.elapsed().as_secs_f32() * 1000.0;
        Some(self.keep(key, (w, h), 0, Loaded { id, size: (w, h), used: self.tick, seen: Instant::now() }, compositor))
    }

    /// Captura de tela (RGBA opaco) desfocada na GPU, para servir de fundo. A textura devolvida é
    /// de quem chama: solte com `Compositor2D::release_texture`.
    #[allow(clippy::too_many_arguments)]
    pub fn blurred_backdrop(&mut self, w: u32, h: u32, rgba: &[u8], look: BackdropBlur, compositor: &mut Compositor2D, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<TextureId> {
        let full = compositor.create_texture_rgba_mipped(device, queue, w, h, rgba)?;
        let out = self.baker.get_or_insert_with(|| Arc::new(Baker::new(device))).backdrop(full, w, h, look, compositor, device, queue);
        compositor.release_texture(full);
        out.map(|o| o.0)
    }

    /// Solta as imagens mais antigas enquanto passar de `budget` bytes (as da tela agora ficam).
    pub fn trim(&mut self, budget: u64, compositor: &mut Compositor2D) {
        if self.bytes <= budget {
            return;
        }
        let tick = self.tick;
        let mut old: Vec<(u64, String, usize)> = Vec::new();
        for (key, img) in &self.loaded {
            for (level, l) in img.levels.iter().enumerate() {
                if let Some(l) = l.as_ref().filter(|l| tick.saturating_sub(l.used) > KEEP_RECENT) {
                    old.push((l.used, key.clone(), level));
                }
            }
        }
        old.sort_unstable();
        for (_, key, level) in old {
            if self.bytes <= budget {
                break;
            }
            self.drop_level(&key, level, compositor);
        }
    }

    /// Solta aos poucos as imagens que ninguém pede desde `before`, das mais antigas para as mais novas,
    /// até restarem `keep` bytes. Chame de tempos em tempos, com um instante anterior ao começo do
    /// último quadro de cada janela: o que está na tela foi pedido depois dele e fica. `true` = ainda
    /// há o que soltar.
    pub fn release_unused(&mut self, before: Instant, keep: u64, compositor: &mut Compositor2D) -> bool {
        for _ in 0..UNUSED_PER_CALL {
            if self.bytes <= keep {
                return false;
            }
            let old = self
                .loaded
                .iter()
                .flat_map(|(key, img)| img.levels.iter().enumerate().filter_map(move |(level, l)| Some((l.as_ref()?.seen, key, level))))
                .min_by_key(|o| o.0)
                .filter(|o| o.0 < before);
            let Some((key, level)) = old.map(|(_, key, level)| (key.clone(), level)) else { return false };
            self.drop_level(&key, level, compositor);
        }
        self.bytes > keep
    }

    fn drop_level(&mut self, key: &str, level: usize, compositor: &mut Compositor2D) {
        let Some(img) = self.loaded.get_mut(key) else { return };
        if let Some(l) = img.levels[level].take() {
            self.bytes = self.bytes.saturating_sub(l.bytes());
            compositor.release_texture(l.id);
        }
        if img.levels.iter().all(Option::is_none) {
            self.loaded.remove(key);
        }
    }

    fn spawn_decode(&mut self, path: &Path, key: String, max_dim: u32, viewport: (u32, u32), need: Need, uploader: Uploader) {
        let needs = Arc::new(Needs(Mutex::new(vec![need])));
        let (path, sizes) = (path.to_path_buf(), Arc::clone(&needs));
        let (rx, owner) = enqueue(&self.completed, move || {
            let img = Self::decode(&path, max_dim, viewport, &sizes)?;
            // Com a GPU perdida a wgpu entra em pânico: a thread continua viva para a próxima GPU.
            let texture = crate::gpu::survives(|| uploader.prepare(img.size.0, img.size.1, &img.rgba)).flatten()?;
            Some(ReadyImage { full: img.full, level: img.level, size: img.size, texture })
        });
        self.pending.insert(key, Pending { rx, asked: self.tick, needs, _owner: owner });
    }

    /// Desiste do que saiu da tela antes de subir: cada imagem pronta guarda megabytes de pixels.
    fn drop_stale(&mut self) {
        let tick = self.tick;
        if self.baking.len() > PENDING_IDLE {
            self.baking.retain(|_, b| tick.saturating_sub(b.asked) <= KEEP_RECENT);
        }
        if self.pending.len() <= PENDING_IDLE {
            return;
        }
        self.pending.retain(|_, p| tick.saturating_sub(p.asked) <= KEEP_RECENT);
    }

    /// Zera o orçamento de envios à GPU; chamar uma vez por quadro, antes de desenhar.
    pub fn begin_frame(&mut self) {
        self.drop_stale();
        self.uploads = 0;
        self.upload_ms = 0.0;
    }

    /// Decodifica com limites (sem "bomba" de descompressão), reduz ao necessário para cobrir a
    /// saída (`viewport`, px), ao máximo do device e a `needs`, e pré-multiplica. Fora do loop de
    /// render.
    fn decode(path: &Path, max: u32, viewport: (u32, u32), needs: &Needs) -> Option<DecodedImage> {
        let decoded = (|| -> image::ImageResult<image::DynamicImage> {
            let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
            let mut limits = image::Limits::default();
            limits.max_alloc = Some(IMAGE_MAX_ALLOC_BYTES);
            limits.max_image_width = Some(IMAGE_MAX_SIDE);
            limits.max_image_height = Some(IMAGE_MAX_SIDE);
            reader.limits(limits);
            reader.decode()
        })();
        let mut img = match decoded {
            Ok(img) => img.into_rgba8(),
            Err(err) => {
                eprintln!("[nivra] imagem {}: {err}", path.display());
                return None;
            }
        };
        let (w, h) = img.dimensions();
        let k = image_target_scale((w, h), viewport, max);
        let mut full = (w, h);
        if k < 1.0 {
            full = (((w as f32 * k).ceil() as u32).max(1), ((h as f32 * k).ceil() as u32).max(1));
        }
        let level = needs.level(full);
        let size = level_size(full, level);
        if full == (w, h) {
            // Mesma conta dos mips que a GPU faria: o que aparece na tela não muda.
            for l in 1..=level {
                img = halve(&img, level_size(full, l));
            }
        } else {
            img = image::imageops::resize(&img, size.0, size.1, image::imageops::FilterType::CatmullRom);
        }
        for px in img.as_chunks_mut::<4>().0 {
            let a = u32::from(px[3]);
            if a != 255 {
                for c in &mut px[..3] {
                    *c = ((u32::from(*c) * a + 127) / 255) as u8;
                }
            }
        }
        Some(DecodedImage { full, level, size, rgba: img.into_raw() })
    }

    /// `true` uma vez por lote de decodificações concluídas (o rebuild as envia à GPU).
    pub fn take_completed(&mut self) -> bool {
        let backlog = std::mem::take(&mut self.backlog);
        backlog || (!(self.pending.is_empty() && self.baking.is_empty()) && self.completed.swap(false, Ordering::AcqRel))
    }

    pub fn release_all(&mut self, compositor: &mut Compositor2D) {
        for l in self.loaded.drain().flat_map(|(_, img)| img.levels).flatten() {
            compositor.release_texture(l.id);
        }
        self.bytes = 0;
        self.failed.clear();
        // Threads em curso terminam sozinhas (o envio falha com o receptor descartado).
        self.pending.clear();
        self.baking.clear();
    }
}

/// Metade da imagem, com o mesmo filtro bilinear do `mipgen`, pesando a cor pelo alpha.
fn halve(img: &image::RgbaImage, (w, h): (u32, u32)) -> image::RgbaImage {
    let (sw, sh) = img.dimensions();
    let src = img.as_raw();
    // Vizinhos e peso (em 1/256) de cada coluna e linha de saída.
    let taps = |dst: u32, len: u32| -> Vec<(usize, usize, u32)> {
        (0..dst)
            .map(|i| {
                let c = ((i as f32 + 0.5) * len as f32 / dst as f32 - 0.5).max(0.0);
                let a = (c as u32).min(len - 1);
                (a as usize, (a + 1).min(len - 1) as usize, ((c - a as f32) * 256.0).round() as u32)
            })
            .collect()
    };
    let (xs, ys) = (taps(w, sw), taps(h, sh));
    let row = sw as usize * 4;
    let mut out = Vec::with_capacity(w as usize * h as usize * 4);
    for &(y0, y1, fy) in &ys {
        let (top, bottom) = (&src[y0 * row..][..row], &src[y1 * row..][..row]);
        for &(x0, x1, fx) in &xs {
            let px = [&top[x0 * 4..][..4], &top[x1 * 4..][..4], &bottom[x0 * 4..][..4], &bottom[x1 * 4..][..4]];
            let weight = [(256 - fx) * (256 - fy), fx * (256 - fy), (256 - fx) * fy, fx * fy];
            let alpha: u64 = (0..4).map(|i| u64::from(weight[i]) * u64::from(px[i][3])).sum();
            for c in 0..3 {
                let sum: u64 = (0..4).map(|i| u64::from(weight[i]) * u64::from(px[i][3]) * u64::from(px[i][c])).sum();
                out.push((sum + alpha / 2).checked_div(alpha).unwrap_or(0) as u8);
            }
            out.push(((alpha + 32_768) >> 16) as u8);
        }
    }
    image::RgbaImage::from_raw(w, h, out).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reducao_nunca_fica_menor_que_o_pedido() {
        let hero = (3345, 1080);
        assert_eq!(Need::Full.level(hero), 0);
        assert_eq!(Need::Cover(1920.0, 1080.0).level(hero), 0);
        // Lombada da Estante: 756 px de altura por 86 de largura, deitada.
        let l = Need::Cover(756.0, 86.0).level(hero);
        assert_eq!(l, 1);
        assert_eq!(Need::Cover(360.0, 86.0).level(hero), 3);
        for need in [Need::Cover(300.0, 40.0), Need::Contain(500.0, 200.0), Need::Cover(1.0, 1.0)] {
            let (w, h) = level_size(hero, need.level(hero));
            let (Need::Cover(bw, bh) | Need::Contain(bw, bh)) = need else { unreachable!() };
            assert!(w as f32 >= bw.min(hero.0 as f32) * 0.99 || h as f32 >= bh, "{need:?} {w}x{h}");
        }
    }

    #[test]
    fn metade_e_a_media_de_quatro() {
        let img = image::RgbaImage::from_fn(4, 2, |x, y| image::Rgba([(x * 40 + y * 10) as u8, 0, 255, 255]));
        let half = halve(&img, (2, 1));
        assert_eq!(half.dimensions(), (2, 1));
        assert_eq!(half.get_pixel(0, 0).0, [25, 0, 255, 255]);
        assert_eq!(half.get_pixel(1, 0).0, [105, 0, 255, 255]);
        // O transparente não escurece a borda.
        let img = image::RgbaImage::from_fn(2, 2, |x, _| if x == 0 { image::Rgba([200, 200, 200, 255]) } else { image::Rgba([0, 0, 0, 0]) });
        assert_eq!(halve(&img, (1, 1)).get_pixel(0, 0).0, [200, 200, 200, 128]);
    }
}
