//! Texto: glyphon + cosmic-text rasterizando na GPU.
//!
//! Modelo: cada camada de texto tem um *slot* com `Buffer` (layout/shaping do cosmic-text) e uma
//! textura `Rgba8Unorm` própria onde os glifos são desenhados **em branco, alpha pré-multiplicado**.
//! O compositor 2D desenha essa textura como máscara (`QuadKind::Mask`) com cor/gradiente,
//! opacidade, rotação e escala da camada, então o texto herda todo o pipeline 2D sem que o
//! glyphon precise saber de transformações.
//!
//! Dirty-flag: `update` compara o `TextSpec` com a última chave rasterizada; se nada mudou
//! (relógio no mesmo minuto, mesma fonte/tamanho), retorna o layout em cache sem shaping nem
//! raster. Só texto alterado é re-rasterizado, e a textura do slot é reaproveitada enquanto o novo
//! texto couber nela (cresce em passos; encolhe só se sobrar 4× de área).
//!
//! Fontes: `register_font_dir/file/data` carregam as fontes do projeto (arquivo, pasta ou memória). O banco começa **vazio** (RAM mínima); fontes do sistema são carregadas
//! **sob demanda e apenas para a família pedida** via `FontResolver` injetado pela plataforma
//! (ex.: lookup pontual no Registro do Windows), sem nunca varrer `C:\Windows\Fonts`.
//!
//! Limitações atuais (cosmic-text 0.12): sem eixos de fonte variável (`axes`); `(weight,
//! stretch, style)` são ajustados para a face real mais próxima da família para que fontes
//! condensadas (ex.: `Impact`) ou pesos intermediários (ex.: `500`) nunca sejam rejeitados pelo
//! matcher estrito do cosmic-text 0.12. `letter_spacing_em` é aplicado por glifo (paridade 1:1
//! com CSS `letter-spacing`). Glifos coloridos (emoji) saem como máscara.
//!
//! Regras: sem `unwrap/expect`; nenhum código de SO (resolução de caminhos vem do chamador).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cosmic_text::{
    fontdb, Align, Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Weight,
    Wrap,
};
use glyphon::{
    Cache, ColorMode, ContentType, CustomGlyph, RasterizeCustomGlyphRequest, RasterizedCustomGlyph, Resolution, TextArea, TextAtlas, TextBounds, TextRenderer, Viewport,
};

use crate::trace::span;

/// Callback de plataforma que resolve apenas os arquivos de fonte (`.ttf/.otf/.ttc/.otc`) de uma
/// família específica, sem carregar todas as fontes do sistema operacional.
pub type FontResolver = Box<dyn Fn(&str) -> Vec<PathBuf> + Send>;

/// Formato das texturas dos slots. Sem sRGB: o pipeline inteiro trabalha na codificação da tela.
pub const TEXT_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const TEXT_ATLAS_LOCALE: &str = "en-US";
/// Famílias genéricas tentadas (em ordem) quando as fontes do sistema são carregadas.
const SANS_FALLBACKS: [&str; 5] = ["Segoe UI", "Arial", "Helvetica", "Noto Sans", "DejaVu Sans"];
const MIN_FONT_PX: f32 = 1.0;
const MAX_FONT_PX: f32 = 4096.0;

// ───────────────────────── Tipos públicos ─────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextAlignment {
    Start,
    #[default]
    Center,
    End,
}

/// Descrição do texto a rasterizar. Tamanhos em **pixels físicos** (já com a escala de DPI).
#[derive(Clone, Copy, Debug)]
pub struct TextSpec<'a> {
    pub text: &'a str,
    pub font_id: &'a str,
    pub size_px: f32,
    pub weight: u16,
    /// Espaço extra entre linhas, como fração do tamanho (0 = entrelinha padrão 1.06×).
    pub line_spacing: f32,
    /// Espaçamento entre letras em `em` (paridade 1:1 com CSS `letter-spacing`).
    pub letter_spacing_em: f32,
    pub align: TextAlignment,
    /// Largura máxima em px físicos (0 = largura automática sem quebra de linha).
    pub max_width_px: f32,
    /// Alongamento vertical (1 = normal). >1 troca a rasterização pelo [`GlyphStretcher`]
    /// instalado; sem um, o texto sai normal.
    pub stretch: f32,
    /// Compensação de espessura do alongamento (0..1).
    pub stem_compensation: f32,
}

/// Resultado do layout de um slot.
#[derive(Clone, Copy, Debug)]
pub struct TextLayout {
    /// Caixa do texto (px físicos), usada para ancorar/centralizar a camada.
    pub width: f32,
    pub height: f32,
    /// Região útil da textura (a caixa + margem), em px: tamanho do quad a desenhar.
    pub quad_width: f32,
    pub quad_height: f32,
    /// Fração da textura ocupada (`quad / capacidade`), para o `uv_rect` = `[0, 0, u, v]`.
    pub uv_max: [f32; 2],
    /// Muda quando a textura foi (re)alocada: o compositor deve refazer o bind group.
    pub tex_gen: u64,
    /// Sem nada a desenhar (texto vazio): não há textura.
    pub empty: bool,
    /// A textura já vem alongada (altura × stretch): o compositor NÃO deve esticar de novo.
    pub stretched: bool,
}

impl TextLayout {
    const EMPTY: Self = Self {
        width: 0.0,
        height: 0.0,
        quad_width: 0.0,
        quad_height: 0.0,
        uv_max: [0.0, 0.0],
        tex_gen: 0,
        empty: true,
        stretched: false,
    };
}

/// Origem de glifos para o [`GlyphStretcher`]: um `Buffer` do cosmic-text deslocado em `(ox, oy)` px
/// dentro da caixa de texto.
pub struct GlyphRun<'a> {
    pub buffer: &'a Buffer,
    pub ox: f32,
    pub oy: f32,
}

/// Pedido de rasterização de texto alongado.
pub struct StretchJob<'a> {
    pub runs: &'a [GlyphRun<'a>],
    /// Alongamento (> 1).
    pub stretch: f32,
    pub stem_compensation: f32,
    pub weight: u16,
    /// Tamanho útil da textura (px), já com `pad` e com a altura alongada.
    pub width: u32,
    pub height: u32,
    pub pad: f32,
}

/// Textura pronta: RGBA8 pré-multiplicado, glifos em branco.
pub struct StretchedRaster {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Rasterizador de texto alongado por haste, injetado pelo app com `TextSystem::set_stretcher`.
/// Fica fora da lib porque precisa de operações de contorno (booleanas, preenchimento em CPU) que
/// quem só escreve texto normal não deve carregar.
pub trait GlyphStretcher {
    /// `None` = não há contorno a desenhar (fonte bitmap, emoji): o texto sai pelo caminho comum.
    fn rasterize(&mut self, fonts: &mut FontSystem, job: &StretchJob<'_>) -> Option<StretchedRaster>;
    /// Solta caches (hibernação ou troca de cena).
    fn clear(&mut self) {}
}

// ───────────────────────── Slot ─────────────────────────

/// Última especificação rasterizada. Strings reaproveitadas (`clear` + `push_str`).
#[derive(Default)]
struct TextKey {
    text: String,
    font_id: String,
    size_bits: u32,
    weight: u16,
    spacing_bits: u32,
    letter_spacing_bits: u32,
    align: TextAlignment,
    max_width_bits: u32,
    stretch_bits: u32,
    comp_bits: u32,
}

impl TextKey {
    fn matches(&self, spec: &TextSpec<'_>) -> bool {
        self.size_bits == spec.size_px.to_bits()
            && self.weight == spec.weight
            && self.spacing_bits == spec.line_spacing.to_bits()
            && self.letter_spacing_bits == spec.letter_spacing_em.to_bits()
            && self.align == spec.align
            && self.max_width_bits == spec.max_width_px.to_bits()
            && self.stretch_bits == spec.stretch.to_bits()
            && self.comp_bits == spec.stem_compensation.to_bits()
            && self.text == spec.text
            && self.font_id == spec.font_id
    }

    fn store(&mut self, spec: &TextSpec<'_>) {
        self.text.clear();
        self.text.push_str(spec.text);
        self.font_id.clear();
        self.font_id.push_str(spec.font_id);
        self.size_bits = spec.size_px.to_bits();
        self.weight = spec.weight;
        self.spacing_bits = spec.line_spacing.to_bits();
        self.letter_spacing_bits = spec.letter_spacing_em.to_bits();
        self.align = spec.align;
        self.max_width_bits = spec.max_width_px.to_bits();
        self.stretch_bits = spec.stretch.to_bits();
        self.comp_bits = spec.stem_compensation.to_bits();
    }
}

struct SlotTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    cap: (u32, u32),
}

struct TextSlot {
    buffer: Buffer,
    /// Preenchido apenas quando `|letter_spacing_em| >= 0.001`: `(buffer_glifo, x, y)`.
    spaced_glyphs: Vec<(Buffer, f32, f32)>,
    key: TextKey,
    font_gen: u64,
    valid: bool,
    layout: TextLayout,
    pad: u32,
    texture: Option<SlotTexture>,
    tex_gen: u64,
    needs_raster: bool,
    /// A textura atual já teve um texto desenhado.
    painted: bool,
    used_serial: u64,
    /// Alongamento aplicado (>1 = textura vinda do `GlyphStretcher`).
    stretch: f32,
    stem_comp: f32,
    weight: u16,
}

// ───────────────────────── TextSystem ─────────────────────────

/// As fontes e o que já se sabe delas. Não depende da GPU: o app monta uma em outra thread com
/// [`FontBook::warm`], enquanto o device é criado, e a entrega com [`TextSystem::set_fonts`]. A
/// primeira vez de cada fonte custa milissegundos (ler o arquivo e percorrer os glifos dele).
pub struct FontBook {
    system: FontSystem,
    /// `font_id` → nome real da família no banco (`None` = usar a sans-serif genérica).
    families: HashMap<String, Option<String>>,
    /// `font_id` → família do arquivo de fonte do projeto (`TextContent::font_path`). Sobrevive a
    /// `fonts_changed` (é a origem, não um cache).
    aliases: HashMap<String, String>,
    /// Incrementa quando o banco de fontes muda: todo slot refaz o shaping.
    generation: u64,
    /// Resolução pontual de fontes do SO (injetada pela plataforma).
    resolver: Option<FontResolver>,
    /// Famílias normalizadas já consultadas no `resolver`.
    resolved_queries: HashSet<String>,
    /// Caminhos já carregados no banco (evita duplicar faces).
    loaded_files: HashSet<String>,
    /// Fallback sans-serif leve (`Segoe UI` / `Arial`) já inicializado.
    fallback_loaded: bool,
}

pub struct TextSystem {
    fonts: FontBook,
    swash: SwashCache,
    atlas: TextAtlas,
    viewport: Viewport,
    renderer: TextRenderer,
    slots: HashMap<String, TextSlot>,
    stretcher: Option<Box<dyn GlyphStretcher>>,
    /// Última geração de textura entregue: nenhum slot repete a de outro, nem a de um já solto.
    last_tex_gen: u64,
    rasters: u64,
    rewritten: Vec<u64>,
    serial: u64,
    /// Folha em que os textos novos são desenhados juntos, e a última passada que a usou.
    sheet: Option<wgpu::Texture>,
    sheet_serial: u64,
    budget: Option<Duration>,
    max_texture_dim: u32,
}

impl Default for FontBook {
    fn default() -> Self {
        Self::new()
    }
}

impl FontBook {
    /// Sem fonte nenhuma. No Windows, as famílias pedidas e não registradas saem das fontes instaladas.
    pub fn new() -> Self {
        Self {
            system: FontSystem::new_with_locale_and_db(TEXT_ATLAS_LOCALE.to_string(), fontdb::Database::new()),
            families: HashMap::new(),
            aliases: HashMap::new(),
            generation: 0,
            #[cfg(windows)]
            resolver: Some(Box::new(crate::system_fonts::resolve_font_files)),
            #[cfg(not(windows))]
            resolver: None,
            resolved_queries: HashSet::new(),
            loaded_files: HashSet::new(),
            fallback_loaded: false,
        }
    }

    /// Escreve `sample` uma vez em cada `(font_id, peso)` e joga fora: depois disso nenhum texto com
    /// essas fontes e esses caracteres paga a leitura delas. Os que faltam na fonte (setas, por
    /// exemplo) deixam pronta também a que os empresta. Chame depois de registrar tudo.
    pub fn warm(&mut self, faces: &[(&str, u16)], sample: &str) {
        for &(font_id, weight) in faces {
            let family = self.resolve_family(font_id);
            let spec = TextSpec {
                text: sample,
                font_id: family.as_deref().unwrap_or(font_id),
                size_px: 16.0,
                weight,
                line_spacing: 0.0,
                letter_spacing_em: 0.0,
                align: TextAlignment::Start,
                max_width_px: 0.0,
                stretch: 1.0,
                stem_compensation: 1.0,
            };
            let _ = shape_unscaled(&mut self.system, &spec);
        }
    }

    /// Instala o resolvedor pontual da plataforma (ex.: consulta ao Registro do Windows).
    pub fn set_font_resolver(&mut self, resolver: FontResolver) {
        self.resolver = Some(resolver);
        self.resolved_queries.clear();
        self.fallback_loaded = false;
        self.fonts_changed();
    }

    /// Carrega todas as fontes (`.ttf/.otf/.ttc`) de `dir`, recursivamente.
    pub fn register_font_dir(&mut self, dir: &Path) {
        self.system.db_mut().load_fonts_dir(dir);
        for face in self.system.db().faces() {
            if let fontdb::Source::File(p) | fontdb::Source::SharedFile(p, _) = &face.source {
                self.loaded_files.insert(p.to_string_lossy().to_ascii_lowercase());
            }
        }
        self.fonts_changed();
    }

    fn load_font_file_dedup(&mut self, path: &Path) -> bool {
        let key = path.to_string_lossy().to_ascii_lowercase();
        if self.loaded_files.contains(&key) {
            return false;
        }
        if self.system.db_mut().load_font_file(path).is_ok() {
            self.loaded_files.insert(key);
            true
        } else {
            false
        }
    }

    /// Carrega uma fonte de arquivo. `false` se não foi possível ler.
    pub fn register_font_file(&mut self, path: &Path) -> bool {
        let key = path.to_string_lossy().to_ascii_lowercase();
        if self.loaded_files.contains(&key) {
            return true;
        }
        let ok = self.load_font_file_dedup(path);
        if ok {
            self.fonts_changed();
        }
        ok
    }

    /// Carrega uma fonte de memória (ex.: extraída de um `.prism`).
    pub fn register_font_data(&mut self, data: Vec<u8>) {
        self.system.db_mut().load_font_data(data);
        self.fonts_changed();
    }

    /// Usa uma fonte embutida no executável (`include_bytes!`) sem copiá-la para a RAM.
    pub fn register_font_static(&mut self, data: &'static [u8]) {
        self.system.db_mut().load_font_source(fontdb::Source::Binary(std::sync::Arc::new(data)));
        self.fonts_changed();
    }

    /// Registra o arquivo `path` (se ainda não estiver no banco) e faz `font_id` resolver para a
    /// família contida nele — o nome que o app dá à fonte importada não precisa coincidir
    /// com o nome interno do arquivo. `false` se o arquivo não pôde ser lido.
    pub fn register_font_alias(&mut self, font_id: &str, path: &Path) -> bool {
        let mut family = self.family_of_file(path);
        if family.is_none() && self.load_font_file_dedup(path) {
            family = self.family_of_file(path);
        }
        let Some(family) = family else {
            return false;
        };
        if self.aliases.get(font_id) != Some(&family) {
            self.aliases.insert(font_id.to_owned(), family);
            self.fonts_changed();
        }
        true
    }

    fn family_of_file(&self, path: &Path) -> Option<String> {
        let wanted = path.to_string_lossy();
        self.system.db().faces().find_map(|face| {
            let src = match &face.source {
                fontdb::Source::File(p) => p.as_path(),
                fontdb::Source::SharedFile(p, _) => p.as_path(),
                _ => return None,
            };
            if src == path || src.to_string_lossy().eq_ignore_ascii_case(&wanted) {
                face.families.first().map(|(name, _)| name.clone())
            } else {
                None
            }
        })
    }

    fn fonts_changed(&mut self) {
        self.families.clear();
        self.generation += 1;
    }

    /// Garante 1 família sans-serif leve (ex.: `Segoe UI` sem Emoji/Symbol) como fallback para
    /// famílias ausentes e separadores (`·`, `•`), sem nunca chamar `db.load_system_fonts()`.
    fn ensure_fallback_font(&mut self) {
        if self.fallback_loaded {
            return;
        }
        self.fallback_loaded = true;
        if let Some(existing) = SANS_FALLBACKS
            .iter()
            .find_map(|name| find_family(self.system.db(), name))
        {
            self.system.db_mut().set_sans_serif_family(existing.as_str());
            return;
        }
        let mut paths = Vec::new();
        if let Some(resolver) = self.resolver.as_ref() {
            for name in SANS_FALLBACKS {
                let found = resolver(name);
                if !found.is_empty() {
                    paths = found;
                    break;
                }
            }
        }
        let mut loaded_any = false;
        for path in paths {
            if self.load_font_file_dedup(&path) {
                loaded_any = true;
            }
        }
        if let Some(sans) = SANS_FALLBACKS
            .iter()
            .find_map(|name| find_family(self.system.db(), name))
        {
            self.system.db_mut().set_sans_serif_family(sans.as_str());
        }
        if loaded_any {
            self.fonts_changed();
        }
    }

    /// Nome de família no banco para `font_id`, ou `None` (sans-serif genérica).
    /// Busca por alias, no banco local e, se faltar, consulta o `resolver` pontual da plataforma.
    fn resolve_family(&mut self, font_id: &str) -> Option<String> {
        self.ensure_fallback_font();
        if let Some(hit) = self.families.get(font_id) {
            return hit.clone();
        }
        if let Some(alias) = self.aliases.get(font_id) {
            if let Some(found) = find_family(self.system.db(), alias) {
                self.families.insert(font_id.to_owned(), Some(found.clone()));
                return Some(found);
            }
        }
        let primary = primary_font_name(font_id);
        if let Some(alias) = self.aliases.get(primary) {
            if let Some(found) = find_family(self.system.db(), alias) {
                self.families.insert(font_id.to_owned(), Some(found.clone()));
                return Some(found);
            }
        }
        let mut found = find_family(self.system.db(), primary);
        if found.is_none() {
            let needle = normalize(primary);
            if !needle.is_empty() && self.resolved_queries.insert(needle) {
                let paths = self
                    .resolver
                    .as_ref()
                    .map(|r| r(primary))
                    .unwrap_or_default();
                let mut loaded_any = false;
                for path in &paths {
                    if self.load_font_file_dedup(path) {
                        loaded_any = true;
                    }
                }
                if loaded_any {
                    self.fonts_changed();
                }
                found = find_family(self.system.db(), primary)
                    .or_else(|| paths.iter().find_map(|p| self.family_of_file(p)));
                // Persiste o alias (sobrevive a `fonts_changed()` quando outra camada carregar outra fonte).
                if let Some(ref resolved_name) = found {
                    if normalize(resolved_name) != normalize(primary) {
                        self.aliases.insert(primary.to_owned(), resolved_name.clone());
                        self.aliases.insert(font_id.to_owned(), resolved_name.clone());
                    }
                }
            }
        }
        self.families.insert(font_id.to_owned(), found.clone());
        found
    }
}

impl TextSystem {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let cache = Cache::new(device);
        let viewport = Viewport::new(device, &cache);
        // `Web`: valores já na codificação da tela, em textura linear (sem conversão de gama).
        let mut atlas =
            TextAtlas::with_color_mode(device, queue, &cache, TEXT_TEXTURE_FORMAT, ColorMode::Web);
        let renderer = TextRenderer::new(&mut atlas, device, wgpu::MultisampleState::default(), None);
        Self {
            fonts: FontBook::new(),
            swash: SwashCache::new(),
            atlas,
            viewport,
            renderer,
            slots: HashMap::new(),
            stretcher: None,
            last_tex_gen: 0,
            rasters: 0,
            rewritten: Vec::new(),
            serial: 0,
            sheet: None,
            sheet_serial: 0,
            budget: None,
            max_texture_dim: device.limits().max_texture_dimension_2d,
        }
    }

    /// Dá logo ao atlas de letras o tamanho de uso e cria a folha delas. Ao crescer, o glyphon rasteriza de novo tudo o que já
    /// está nele; crescendo aos poucos, isso caía no meio dos primeiros quadros de cada tela.
    pub(crate) fn warm(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let side = ATLAS_SIDE.min(self.max_texture_dim);
        let empty = Buffer::new_empty(Metrics::new(16.0, 16.0));
        // Um desenho em branco que só cabe num atlas desse lado. É o mais antigo dele: o primeiro a sair.
        let sheet = [CustomGlyph { id: 0, left: 0.0, top: 0.0, width: side as f32, height: side as f32, color: None, snap_to_physical_pixel: true, metadata: 0 }];
        let mut pen = Pen {
            device,
            queue,
            fonts: &mut self.fonts.system,
            swash: &mut self.swash,
            atlas: &mut self.atlas,
            viewport: &mut self.viewport,
            renderer: &mut self.renderer,
        };
        let edge = i32::try_from(side).unwrap_or(i32::MAX);
        let ready = pen.prepare((side, side), || {
            vec![TextArea {
                buffer: &empty,
                left: 0.0,
                top: 0.0,
                scale: 1.0,
                bounds: TextBounds { left: 0, top: 0, right: edge, bottom: edge },
                default_color: Color::rgb(255, 255, 255),
                custom_glyphs: &sheet,
            }]
        });
        // O primeiro uso do pipeline também sai daqui, e a folha fica pronta.
        let sheet = new_sheet(device, (SHEET_WARM.0.min(self.max_texture_dim), SHEET_WARM.1));
        let mut encoder = pen.encoder();
        let _ = pen.pass(&mut encoder, &sheet.create_view(&wgpu::TextureViewDescriptor::default()), ready);
        queue.submit(std::iter::once(encoder.finish()));
        pen.atlas.trim();
        self.sheet = Some(sheet);
    }

    /// Tempo de CPU por quadro para desenhar letras. `None` (o normal) desenha tudo de uma vez. Com um
    /// valor, peça outro quadro enquanto [`TextSystem::has_pending`]: um texto novo que não coube aparece
    /// num dos próximos, e a tela não perde quadro.
    pub fn set_budget(&mut self, budget: Option<Duration>) {
        self.budget = budget;
    }

    /// Instala o rasterizador usado quando `TextSpec::stretch` passa de 1.
    pub fn set_stretcher(&mut self, stretcher: Box<dyn GlyphStretcher>) {
        self.stretcher = Some(stretcher);
        self.fonts.fonts_changed();
    }

    // ── Fontes ──

    /// Troca todas as fontes pelas de `fonts`. Os textos já montados são refeitos.
    pub fn set_fonts(&mut self, mut fonts: FontBook) {
        fonts.generation = self.fonts.generation + 1;
        self.fonts = fonts;
    }

    /// Ver [`FontBook::set_font_resolver`].
    pub fn set_font_resolver(&mut self, resolver: FontResolver) {
        self.fonts.set_font_resolver(resolver);
    }

    /// Ver [`FontBook::register_font_dir`].
    pub fn register_font_dir(&mut self, dir: &Path) {
        self.fonts.register_font_dir(dir);
    }

    /// Ver [`FontBook::register_font_file`].
    pub fn register_font_file(&mut self, path: &Path) -> bool {
        self.fonts.register_font_file(path)
    }

    /// Ver [`FontBook::register_font_data`].
    pub fn register_font_data(&mut self, data: Vec<u8>) {
        self.fonts.register_font_data(data);
    }

    /// Ver [`FontBook::register_font_static`].
    pub fn register_font_static(&mut self, data: &'static [u8]) {
        self.fonts.register_font_static(data);
    }

    /// Ver [`FontBook::register_font_alias`].
    pub fn register_font_alias(&mut self, font_id: &str, path: &Path) -> bool {
        self.fonts.register_font_alias(font_id, path)
    }

    // ── Layout / raster ──

    /// Marca o início de uma reconstrução de cena e devolve o número da passada: slots tocados
    /// por `update` recebem esse número.
    pub fn begin_pass(&mut self) -> u64 {
        self.serial += 1;
        self.serial
    }

    /// Libera os slots (e texturas) que `belongs` reconhece como desta saída e que não foram
    /// usados na passada `serial`. Slots de outras saídas (outros monitores) ficam intactos.
    pub fn sweep(&mut self, serial: u64, belongs: impl Fn(&str) -> bool) {
        self.slots
            .retain(|key, slot| !belongs(key) || slot.used_serial == serial);
    }

    /// Solta os slots sem uso nas últimas `passes` passadas e devolve as chaves deles.
    pub fn sweep_idle(&mut self, passes: u64) -> Vec<String> {
        let oldest = self.serial.saturating_sub(passes);
        if self.sheet_serial < oldest && self.sheet.as_ref().is_some_and(|t| t.width() > SHEET_WARM.0 || t.height() > SHEET_WARM.1) {
            self.sheet = None;
        }
        let mut dead = Vec::new();
        self.slots.retain(|key, slot| {
            let keep = slot.used_serial >= oldest;
            if !keep {
                dead.push(key.clone());
            }
            keep
        });
        dead
    }

    /// `tex_gen` das texturas reescritas desde a última chamada.
    pub(crate) fn take_rewritten(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.rewritten)
    }

    /// Quantos textos já foram rasterizados. Se não andou entre dois quadros, nenhuma textura de
    /// texto foi reescrita no lugar.
    pub fn rasters(&self) -> u64 {
        self.rasters
    }

    pub fn has_slot(&self, id: &str) -> bool {
        self.slots.contains_key(id)
    }

    /// Descarta todos os slots (hibernação de VRAM / troca de cena).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.sheet = None;
        if let Some(st) = self.stretcher.as_mut() {
            st.clear();
        }
        self.atlas.trim();
        self.swash = SwashCache::new();
    }

    /// Faz o layout do slot `id` para `spec`. Sem mudança desde a última chamada devolve o layout
    /// em cache (sem shaping, sem alocar). Mudou: refaz shaping, ajusta a textura e marca o slot
    /// para `flush`.
    pub fn update(&mut self, device: &wgpu::Device, id: &str, spec: &TextSpec<'_>) -> TextLayout {
        let serial = self.serial;

        if !self.slots.contains_key(id) {
            let buffer = Buffer::new(&mut self.fonts.system, Metrics::new(16.0, 20.0));
            self.slots.insert(
                id.to_owned(),
                TextSlot {
                    buffer,
                    spaced_glyphs: Vec::new(),
                    key: TextKey::default(),
                    font_gen: u64::MAX,
                    valid: false,
                    layout: TextLayout::EMPTY,
                    pad: 0,
                    texture: None,
                    tex_gen: 0,
                    needs_raster: false,
                    painted: false,
                    used_serial: serial,
                    stretch: 1.0,
                    stem_comp: 1.0,
                    weight: 400,
                },
            );
        }

        if let Some(slot) = self.slots.get_mut(id) {
            slot.used_serial = serial;
            if slot.valid && slot.font_gen == self.fonts.generation && slot.key.matches(spec) {
                return slot.layout;
            }
        }

        // Pode carregar fontes do sistema (e mudar `font_generation`) antes do shaping.
        let family = self.fonts.resolve_family(spec.font_id);
        let font_gen = self.fonts.generation;
        let max_dim = self.max_texture_dim;

        let Some(slot) = self.slots.get_mut(id) else {
            return TextLayout::EMPTY;
        };
        let fs = &mut self.fonts.system;

        let size = if spec.size_px.is_finite() {
            spec.size_px.clamp(MIN_FONT_PX, MAX_FONT_PX)
        } else {
            MIN_FONT_PX
        };
        let spacing = if spec.line_spacing.is_finite() {
            spec.line_spacing.clamp(-0.5, 4.0)
        } else {
            0.0
        };
        // Altura de linha padrão: 1.06.
        let line_height = (size * (1.06 + spacing)).max(1.0);
        let letter_spacing_em = if spec.letter_spacing_em.is_finite() {
            spec.letter_spacing_em.clamp(-0.5, 2.0)
        } else {
            0.0
        };
        let letter_spacing_px = letter_spacing_em * size;

        let (matched_family, matched_weight, matched_stretch, matched_style) =
            match_face_attrs(fs.db(), family.as_deref(), spec.weight);
        let family_ref = match matched_family.as_deref().or(family.as_deref()) {
            Some(name) => Family::Name(name),
            None => Family::SansSerif,
        };
        let attrs = Attrs::new()
            .family(family_ref)
            .weight(matched_weight)
            .stretch(matched_stretch)
            .style(matched_style)
            .color(Color::rgb(255, 255, 255));

        let wrap_width = if spec.max_width_px.is_finite() && spec.max_width_px >= 1.0 {
            Some(spec.max_width_px.min(max_dim as f32))
        } else {
            None
        };

        let (width, height) = shape_layout(
            fs,
            &mut slot.buffer,
            &mut slot.spaced_glyphs,
            &ShapeParams { spec, size, line_height, letter_spacing_px, attrs, wrap_width },
        );

        slot.key.store(spec);
        slot.font_gen = font_gen;
        slot.valid = true;

        if width < 0.5 {
            // Texto vazio: sem textura (e libera a que existia).
            slot.texture = None;
            slot.needs_raster = false;
            slot.layout = TextLayout {
                width: 0.0,
                height,
                ..TextLayout::EMPTY
            };
            return slot.layout;
        }

        let stretch = if self.stretcher.is_some() && spec.stretch.is_finite() { spec.stretch.clamp(1.0, 2.8) } else { 1.0 };
        let stretched = stretch > 1.004;
        slot.stretch = if stretched { stretch } else { 1.0 };
        slot.stem_comp = if spec.stem_compensation.is_finite() { spec.stem_compensation } else { 1.0 };
        slot.weight = spec.weight;
        // Altura da caixa já alongada: o bloco todo cresce `stretch`× a partir do topo.
        let height = if stretched { height * stretch } else { height };

        let pad = ((size * 0.08).ceil() as u32).max(2);
        slot.pad = pad;
        let need_w = (width.ceil() as u32).saturating_add(pad * 2).clamp(1, max_dim);
        let need_h = (height.ceil() as u32).saturating_add(pad * 2).clamp(1, max_dim);

        let realloc = match slot.texture.as_ref() {
            None => true,
            Some(t) => {
                t.cap.0 < need_w
                    || t.cap.1 < need_h
                    || u64::from(t.cap.0) * u64::from(t.cap.1)
                        > u64::from(need_w) * u64::from(need_h) * 4
            }
        };
        if realloc {
            let cap_w = round_up(need_w, 64).min(max_dim);
            let cap_h = round_up(need_h, 16).min(max_dim);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("nivra_text_slot"),
                size: wgpu::Extent3d {
                    width: cap_w,
                    height: cap_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TEXT_TEXTURE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    // Os testes leem a textura de volta.
                    | if cfg!(test) { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            slot.texture = Some(SlotTexture {
                texture,
                view,
                cap: (cap_w, cap_h),
            });
            self.last_tex_gen += 1;
            slot.tex_gen = self.last_tex_gen;
            slot.painted = false;
        }

        let cap = slot.texture.as_ref().map_or((need_w, need_h), |t| t.cap);
        slot.layout = TextLayout {
            width,
            height,
            quad_width: need_w as f32,
            quad_height: need_h as f32,
            uv_max: [need_w as f32 / cap.0 as f32, need_h as f32 / cap.1 as f32],
            tex_gen: slot.tex_gen,
            empty: false,
            stretched,
        };
        slot.needs_raster = true;
        slot.layout
    }

    /// View da textura do slot (para `Compositor2D::bind_view`).
    pub fn texture_view(&self, id: &str) -> Option<&wgpu::TextureView> {
        self.slots
            .get(id)
            .and_then(|s| s.texture.as_ref())
            .map(|t| &t.view)
    }

    /// Há slots esperando raster?
    #[allow(dead_code)] // API reservada (ainda sem chamador)
    pub fn has_pending(&self) -> bool {
        self.slots.values().any(|s| s.needs_raster)
    }

    /// Rasteriza os slots alterados. Vários de uma vez são desenhados juntos numa folha e copiados
    /// para as texturas deles: um `prepare`, um passe e um submit por folha, em vez de um por texto.
    ///
    /// Com um orçamento (ver [`TextSystem::set_budget`]), o que passa dele fica para os próximos quadros:
    /// primeiro os textos que mudaram e já estavam na tela, depois os novos, na ordem em que foram pedidos.
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut pending: Vec<&mut TextSlot> = self.slots.values_mut().filter(|s| s.needs_raster && s.texture.is_some()).collect();
        if pending.is_empty() {
            return;
        }
        pending.sort_unstable_by_key(|s| (!s.painted, s.tex_gen));
        let began = Instant::now();
        let mut pen = Pen {
            device,
            queue,
            fonts: &mut self.fonts.system,
            swash: &mut self.swash,
            atlas: &mut self.atlas,
            viewport: &mut self.viewport,
            renderer: &mut self.renderer,
        };
        let mut rest = &mut pending[..];
        while !rest.is_empty() {
            let batch_began = Instant::now();
            let count = match self.budget {
                None => rest.len(),
                Some(_) => batch(rest.iter().map(|s| (s.painted, s.key.text.len()))),
            };
            let (now, later) = std::mem::take(&mut rest).split_at_mut(count);
            rest = later;
            let mut common = Vec::with_capacity(now.len());
            for slot in now {
                slot.needs_raster = false;
                slot.painted = true;
                self.rasters += 1;
                self.rewritten.push(slot.tex_gen);
                // Alongado: contornos vetoriais → textura (CPU), sem passar pelo glyphon. Sem contornos
                // (fonte bitmap/emoji), cai no raster comum.
                if slot.stretch <= 1.004 || !span("letras: alongar", || pen.stretched(slot, self.stretcher.as_deref_mut())) {
                    common.push(&**slot);
                }
            }
            if !common.is_empty() {
                self.sheet_serial = self.serial;
                pen.batch(&common, &mut self.sheet, SHEET_SIDE.min(self.max_texture_dim));
                // As letras do lote já estão nas texturas: o atlas pode trocá-las em vez de crescer.
                pen.atlas.trim();
            }
            // Outro lote custa mais ou menos o que este custou: só entra se couber.
            if self.budget.is_some_and(|b| began.elapsed() + batch_began.elapsed() > b) {
                break;
            }
        }
        // Glifos já rasterizados nas texturas GPU dos slots: solta bitmaps CPU do swash.
        if !self.slots.values().any(|s| s.needs_raster) {
            self.swash = SwashCache::new();
        }
    }
}

// ───────────────────────── Raster ─────────────────────────

/// Lado do atlas de letras depois de [`TextSystem::warm`] (1 MB): cabem as de várias telas.
const ATLAS_SIDE: u32 = 1024;

/// O desenho em branco de [`TextSystem::warm`], quando o glyphon o pede.
fn blank(r: RasterizeCustomGlyphRequest) -> Option<RasterizedCustomGlyph> {
    Some(RasterizedCustomGlyph { data: vec![0; usize::from(r.width) * usize::from(r.height)], content_type: ContentType::Mask })
}

/// Letras rasterizadas de uma vez quando há orçamento: o relógio só é olhado entre um lote e outro.
const BATCH_LETTERS: usize = 30;

/// Quantos textos de uma fila `(já estava na tela, letras)` entram no próximo lote. Os que já estavam na
/// tela saem todos juntos: a caixa deles já é a do texto novo.
fn batch(queue: impl Iterator<Item = (bool, usize)>) -> usize {
    let (mut count, mut letters) = (0, 0);
    for (painted, len) in queue {
        letters += len;
        if count > 0 && !painted && letters > BATCH_LETTERS {
            break;
        }
        count += 1;
    }
    count
}

/// Folha criada por [`TextSystem::warm`] (4 MB): cabe um lote de letras grandes. Uma maior sai depois de um
/// tempo sem uso; esta fica, porque criar a folha no meio de um quadro custa mais que desenhar nela.
const SHEET_WARM: (u32, u32) = (2048, 512);

fn new_sheet(device: &wgpu::Device, (width, height): (u32, u32)) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nivra_text_sheet"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TEXT_TEXTURE_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Lado máximo da folha em que os textos novos são desenhados juntos.
const SHEET_SIDE: u32 = 2048;

/// Uma folha: tamanho usado e, por texto, o índice e o canto da célula.
struct Page {
    size: (u32, u32),
    cells: Vec<(usize, (u32, u32))>,
}

/// Distribui células em prateleiras, das mais altas para as mais baixas. O que não cabe em `side`
/// ganha uma folha só para si.
fn pack(caps: &[(u32, u32)], side: u32) -> Vec<Page> {
    let mut order: Vec<usize> = (0..caps.len()).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(caps[i].1), i));
    let mut pages = Vec::new();
    let mut cur = Page { size: (0, 0), cells: Vec::new() };
    let (mut x, mut y, mut shelf) = (0, 0, 0);
    for i in order {
        let (w, h) = caps[i];
        if w > side || h > side {
            pages.push(Page { size: (w, h), cells: vec![(i, (0, 0))] });
            continue;
        }
        if x + w > side {
            (x, y, shelf) = (0, y + shelf, 0);
        }
        if y + h > side {
            pages.push(std::mem::replace(&mut cur, Page { size: (0, 0), cells: Vec::new() }));
            (x, y, shelf) = (0, 0, 0);
        }
        cur.cells.push((i, (x, y)));
        cur.size = (cur.size.0.max(x + w), cur.size.1.max(y + h));
        x += w;
        shelf = shelf.max(h);
    }
    if !cur.cells.is_empty() {
        pages.push(cur);
    }
    pages
}

/// O que o glyphon pede para desenhar. `prepare` regrava o vertex buffer e o uniform de viewport
/// compartilhados: cada desenho precisa do seu submit antes do próximo.
struct Pen<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    fonts: &'a mut FontSystem,
    swash: &'a mut SwashCache,
    atlas: &'a mut TextAtlas,
    viewport: &'a mut Viewport,
    renderer: &'a mut TextRenderer,
}

impl Pen<'_> {
    /// Alongado: contornos vetoriais direto na textura. `false` = a fonte não tem contornos.
    fn stretched(&mut self, slot: &TextSlot, stretcher: Option<&mut (dyn GlyphStretcher + 'static)>) -> bool {
        let Some(tex) = slot.texture.as_ref() else { return true };
        let Some(raster) = stretch_slot(stretcher, self.fonts, slot, tex.cap) else { return false };
        self.queue.write_texture(
            tex.texture.as_image_copy(),
            &raster.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(raster.width * 4),
                rows_per_image: Some(raster.height),
            },
            wgpu::Extent3d { width: raster.width, height: raster.height, depth_or_array_layers: 1 },
        );
        true
    }

    /// Os textos de um lote, em folhas.
    fn batch(&mut self, slots: &[&TextSlot], sheet: &mut Option<wgpu::Texture>, side: u32) {
        let caps: Vec<(u32, u32)> = slots.iter().map(|s| s.texture.as_ref().map_or((0, 0), |t| t.cap)).collect();
        for page in pack(&caps, side) {
            // Sozinho na folha (um relógio que virou, um texto enorme): direto na textura dele.
            if let [(i, _)] = page.cells[..] {
                self.alone(slots[i]);
                continue;
            }
            if sheet.as_ref().is_none_or(|t| t.width() < page.size.0 || t.height() < page.size.1) {
                let old = sheet.as_ref().map_or((0, 0), |t| (t.width(), t.height()));
                *sheet = Some(new_sheet(self.device, (page.size.0.max(old.0).max(SHEET_WARM.0.min(side)), page.size.1.max(old.1).max(SHEET_WARM.1.min(side)))));
            }
            let Some(sheet) = sheet.as_ref() else { continue };
            if !self.together(sheet, &page, slots) {
                // Os glifos da folha não couberam juntos no atlas: um texto por vez cabe.
                for &(i, _) in &page.cells {
                    self.alone(slots[i]);
                }
            }
        }
    }

    fn prepare<'t>(&mut self, size: (u32, u32), areas: impl Fn() -> Vec<TextArea<'t>>) -> bool {
        self.viewport.update(self.queue, Resolution { width: size.0, height: size.1 });
        for attempt in 0..2 {
            let ready = span("letras: glifos", || {
                self.renderer
                    .prepare_with_custom(self.device, self.queue, self.fonts, self.atlas, self.viewport, areas(), self.swash, blank)
                    .is_ok()
            });
            if ready {
                return true;
            }
            if attempt == 0 {
                self.atlas.trim(); // atlas cheio: libera glifos não usados e tenta de novo
            }
        }
        false
    }

    fn pass(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, draw: bool) -> bool {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nivra_text_raster_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        draw && self.renderer.render(self.atlas, self.viewport, &mut pass).is_ok()
    }

    /// Um texto, direto na textura dele.
    fn alone(&mut self, slot: &TextSlot) {
        let Some(tex) = slot.texture.as_ref() else { return };
        let ready = self.prepare(tex.cap, || {
            let mut areas = Vec::new();
            slot.areas((0, 0), tex.cap, &mut areas);
            areas
        });
        let mut encoder = self.encoder();
        // Sem glifos (atlas cheio ou glifo removido dele): a textura fica transparente até a próxima
        // mudança de texto.
        let _ = self.pass(&mut encoder, &tex.view, ready);
        span("letras: enviar", || self.queue.submit(std::iter::once(encoder.finish())));
    }

    /// Os textos de uma folha, desenhados juntos e copiados cada um para a sua textura. `false` =
    /// nada foi enviado.
    fn together(&mut self, sheet: &wgpu::Texture, page: &Page, slots: &[&TextSlot]) -> bool {
        let ready = self.prepare((sheet.width(), sheet.height()), || {
            let mut areas = Vec::new();
            for &(i, at) in &page.cells {
                if let Some(tex) = slots[i].texture.as_ref() {
                    slots[i].areas(at, tex.cap, &mut areas);
                }
            }
            areas
        });
        if !ready {
            return false;
        }
        let mut encoder = self.encoder();
        if !self.pass(&mut encoder, &sheet.create_view(&wgpu::TextureViewDescriptor::default()), true) {
            return false;
        }
        for &(i, (x, y)) in &page.cells {
            let Some(tex) = slots[i].texture.as_ref() else { continue };
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: sheet,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                tex.texture.as_image_copy(),
                wgpu::Extent3d { width: tex.cap.0, height: tex.cap.1, depth_or_array_layers: 1 },
            );
        }
        span("letras: enviar", || self.queue.submit(std::iter::once(encoder.finish())));
        true
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nivra_text_raster") })
    }
}

impl TextSlot {
    /// Glifos do texto numa célula `cap` com canto em `at`; nada passa das bordas dela.
    fn areas<'a>(&'a self, at: (u32, u32), cap: (u32, u32), out: &mut Vec<TextArea<'a>>) {
        let px = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
        let bounds = TextBounds { left: px(at.0), top: px(at.1), right: px(at.0 + cap.0), bottom: px(at.1 + cap.1) };
        let (left, top) = ((at.0 + self.pad) as f32, (at.1 + self.pad) as f32);
        let area = |buffer: &'a Buffer, x: f32, y: f32| TextArea {
            buffer,
            left: left + x,
            top: top + y,
            scale: 1.0,
            bounds,
            default_color: Color::rgb(255, 255, 255),
            custom_glyphs: &[],
        };
        if self.spaced_glyphs.is_empty() {
            out.push(area(&self.buffer, 0.0, 0.0));
        } else {
            out.extend(self.spaced_glyphs.iter().map(|(b, x, y)| area(b, *x, *y)));
        }
    }
}

// ───────────────────────── Helpers ─────────────────────────

/// Pede ao `GlyphStretcher` a textura de um slot alongado.
fn stretch_slot(stretcher: Option<&mut (dyn GlyphStretcher + 'static)>, fonts: &mut FontSystem, slot: &TextSlot, cap: (u32, u32)) -> Option<StretchedRaster> {
    let runs: Vec<GlyphRun<'_>> = if slot.spaced_glyphs.is_empty() {
        vec![GlyphRun { buffer: &slot.buffer, ox: 0.0, oy: 0.0 }]
    } else {
        slot.spaced_glyphs.iter().map(|(b, x, y)| GlyphRun { buffer: b, ox: *x, oy: *y }).collect()
    };
    stretcher?.rasterize(
        fonts,
        &StretchJob {
            runs: &runs,
            stretch: slot.stretch,
            stem_compensation: slot.stem_comp,
            weight: slot.weight,
            width: (slot.layout.quad_width as u32).min(cap.0),
            height: (slot.layout.quad_height as u32).min(cap.1),
            pad: slot.pad as f32,
        },
    )
}

/// Caixa de um texto sem GPU: `(largura, altura, linhas)` em px, com as fontes já presentes em
/// `fonts`. Mesmo caminho de `TextSystem::update`. Para testes de layout e ferramentas.
pub fn measure_unscaled(fonts: &mut FontSystem, spec: &TextSpec<'_>) -> (f32, f32, usize) {
    let (_, size) = shape_unscaled(fonts, spec);
    size
}

/// Fontes (faces) que os glifos do texto usam de verdade, sem repetição e na ordem em que aparecem.
/// Para conferir se uma família foi encontrada ou se caiu na reserva.
pub fn faces_used(fonts: &mut FontSystem, spec: &TextSpec<'_>) -> Vec<fontdb::ID> {
    let (buffer, _) = shape_unscaled(fonts, &TextSpec { letter_spacing_em: 0.0, ..*spec });
    let mut ids = Vec::new();
    for g in buffer.layout_runs().flat_map(|r| r.glyphs.iter()) {
        if !ids.contains(&g.font_id) {
            ids.push(g.font_id);
        }
    }
    ids
}

fn shape_unscaled(fonts: &mut FontSystem, spec: &TextSpec<'_>) -> (Buffer, (f32, f32, usize)) {
    let family = find_family(fonts.db(), spec.font_id);
    let (matched, weight, stretch, style) = match_face_attrs(fonts.db(), family.as_deref(), spec.weight);
    let name = matched.or(family);
    let attrs = Attrs::new()
        .family(name.as_deref().map_or(Family::SansSerif, Family::Name))
        .weight(weight)
        .stretch(stretch)
        .style(style)
        .color(Color::rgb(255, 255, 255));
    let line_height = (spec.size_px * (1.06 + spec.line_spacing)).max(1.0);
    let mut buffer = Buffer::new(fonts, Metrics::new(16.0, 20.0));
    let (w, h) = shape_layout(
        fonts,
        &mut buffer,
        &mut Vec::new(),
        &ShapeParams {
            spec,
            size: spec.size_px,
            line_height,
            letter_spacing_px: spec.letter_spacing_em * spec.size_px,
            attrs,
            wrap_width: (spec.max_width_px >= 1.0).then_some(spec.max_width_px),
        },
    );
    (buffer, (w, h, (h / line_height).round().max(1.0) as usize))
}

fn round_up(value: u32, step: u32) -> u32 {
    value.div_ceil(step).saturating_mul(step)
}

/// Parâmetros já saneados do layout de um texto (tudo em px físicos).
struct ShapeParams<'a> {
    spec: &'a TextSpec<'a>,
    size: f32,
    line_height: f32,
    letter_spacing_px: f32,
    attrs: Attrs<'a>,
    wrap_width: Option<f32>,
}

/// Layout puro (sem GPU): quebra de linha, espaçamento e alinhamento. Devolve a caixa
/// `(largura, altura)` em px físicos. Separado de `TextSystem::update` para ser testável
/// sem `wgpu::Device` (ver `measure_unscaled`).
fn shape_layout(
    fs: &mut FontSystem,
    buffer: &mut Buffer,
    spaced_glyphs: &mut Vec<(Buffer, f32, f32)>,
    p: &ShapeParams<'_>,
) -> (f32, f32) {
    let ShapeParams { spec, size, line_height, letter_spacing_px, attrs, wrap_width } = *p;
    let use_letter_spacing = letter_spacing_px.abs() >= 0.25;
    spaced_glyphs.clear();
    if use_letter_spacing {
        let metrics = Metrics::new(size, line_height);
        let mut per_line: Vec<(f32, Vec<(Buffer, f32)>)> = Vec::new();
        let mut max_w = wrap_width.unwrap_or(0.0);
        let mut char_buf = [0u8; 4];

        let measure_str = |fs: &mut FontSystem, text: &str| -> f32 {
            let mut cursor = 0.0f32;
            let mut w = 0.0f32;
            let mut cb = [0u8; 4];
            for ch in text.chars() {
                let s = ch.encode_utf8(&mut cb);
                let mut b = Buffer::new(fs, metrics);
                b.set_wrap(fs, Wrap::None);
                b.set_size(fs, None, None);
                b.set_text(fs, s, attrs, Shaping::Advanced);
                b.shape_until_scroll(fs, false);
                let (mut cw, _, _) = measure(&b);
                if cw <= 0.0 && ch.is_whitespace() {
                    cw = size * 0.28;
                }
                let x = cursor.max(0.0);
                w = w.max(x + cw);
                cursor = x + cw + letter_spacing_px;
            }
            w
        };

        let mut wrapped_lines: Vec<String> = Vec::new();
        if let Some(limit) = wrap_width {
            // Quebra só entre palavras (espaços), com a mesma tolerância do caminho sem
            // espaçamento. Palavra que não cabe sozinha fica inteira na linha e estende a
            // caixa (`max_w`), nunca é partida no meio.
            let fit_limit = limit + wrap_tolerance(limit, size);
            for para in spec.text.split('\n') {
                if para.is_empty() {
                    wrapped_lines.push(String::new());
                    continue;
                }
                let mut current = String::new();
                for word in para.split_inclusive(|c: char| c.is_whitespace()) {
                    if current.is_empty() {
                        current.push_str(word);
                        continue;
                    }
                    let mut cand = current.clone();
                    cand.push_str(word.trim_end());
                    if measure_str(fs, &cand) <= fit_limit {
                        current.push_str(word);
                    } else {
                        wrapped_lines.push(current.trim_end().to_string());
                        current.clear();
                        current.push_str(word);
                    }
                }
                if !current.is_empty() {
                    wrapped_lines.push(current.trim_end().to_string());
                }
            }
        } else {
            for line in spec.text.split('\n') {
                wrapped_lines.push(line.to_string());
            }
        }

        for line in &wrapped_lines {
            let mut cursor = 0.0f32;
            let mut line_w = 0.0f32;
            let mut items = Vec::new();
            for ch in line.chars() {
                let s = ch.encode_utf8(&mut char_buf);
                let mut b = Buffer::new(fs, metrics);
                b.set_wrap(fs, Wrap::None);
                b.set_size(fs, None, None);
                b.set_text(fs, s, attrs, Shaping::Advanced);
                b.shape_until_scroll(fs, false);
                let (mut cw, _, _) = measure(&b);
                if cw <= 0.0 && ch.is_whitespace() {
                    cw = size * 0.28;
                }
                let x = cursor.max(0.0);
                line_w = line_w.max(x + cw);
                if !ch.is_whitespace() {
                    items.push((b, x));
                }
                cursor = x + cw + letter_spacing_px;
            }
            // O CSS soma o `letter-spacing` também depois do último caractere da linha:
            // mesma largura de caixa e mesmo centro de alinhamento que o navegador.
            if !line.is_empty() {
                line_w = (line_w + letter_spacing_px).max(0.0);
            }
            max_w = max_w.max(line_w);
            per_line.push((line_w, items));
        }
        let total_h = (per_line.len().max(1) as f32) * line_height;
        for (li, (line_w, items)) in per_line.into_iter().enumerate() {
            let align_dx = match spec.align {
                TextAlignment::Start => 0.0,
                TextAlignment::Center => (max_w - line_w) * 0.5,
                TextAlignment::End => max_w - line_w,
            };
            let y = li as f32 * line_height;
            for (b, x) in items {
                spaced_glyphs.push((b, x + align_dx, y));
            }
        }
        (max_w, total_h)
    } else {
        buffer.set_metrics(fs, Metrics::new(size, line_height));
        let align = match spec.align {
            TextAlignment::Start => Align::Left,
            TextAlignment::Center => Align::Center,
            TextAlignment::End => Align::Right,
        };
        if let Some(limit) = wrap_width {
            // `Wrap::Word` (nunca no meio da palavra, ex. "00:06") com tolerância: as métricas
            // do motor saem um pouco maiores que as do navegador (sem `tnum`, arredondamentos).
            // Palavra que não cabe sozinha transborda a linha e estende a caixa.
            let layout_w = limit + wrap_tolerance(limit, size);
            buffer.set_wrap(fs, Wrap::Word);
            buffer.set_size(fs, Some(layout_w), None);
            buffer.set_text(fs, spec.text, attrs, Shaping::Advanced);
            for line in buffer.lines.iter_mut() {
                line.set_align(Some(align));
            }
            buffer.shape_until_scroll(fs, false);
            let (w, mut h, lines) = measure(buffer);
            if lines == 0 {
                h = line_height;
            }
            let box_w = limit.max(w);
            if (box_w - layout_w).abs() > 0.5 {
                // Alinhar (centro/fim) dentro da caixa final; as quebras não mudam porque
                // nenhuma linha passa de `w <= box_w`.
                buffer.set_size(fs, Some(box_w.ceil()), None);
                buffer.shape_until_scroll(fs, false);
            }
            (box_w, h)
        } else {
            buffer.set_wrap(fs, Wrap::None);
            buffer.set_size(fs, None, None);
            buffer.set_text(fs, spec.text, attrs, Shaping::Advanced);
            buffer.shape_until_scroll(fs, false);

            let (w, mut h, lines) = measure(buffer);
            if lines == 0 {
                h = line_height;
            }
            if lines > 1 && spec.align != TextAlignment::Start {
                // Alinhar dentro da largura da própria caixa (centro/fim entre linhas).
                buffer.set_size(fs, Some(w.ceil()), None);
                for line in buffer.lines.iter_mut() {
                    line.set_align(Some(align));
                }
                buffer.shape_until_scroll(fs, false);
            }
            (w, h)
        }
    }
}

/// Folga relativa à caixa (`maxWidth`) e em `em` do corpo ao decidir se uma palavra cabe na linha.
/// O navegador usa números tabulares (`tnum`) e arredondamentos próprios; o
/// cosmic-text 0.12 não expõe features OpenType, então as medidas do motor saem levemente maiores.
const WRAP_TOLERANCE_REL: f32 = 0.03;
const WRAP_TOLERANCE_EM: f32 = 0.08;

/// Largura extra aceita além de `limit` antes de mandar a palavra para a linha de baixo.
fn wrap_tolerance(limit: f32, size: f32) -> f32 {
    (limit * WRAP_TOLERANCE_REL).max(size * WRAP_TOLERANCE_EM)
}

/// (largura máxima, altura total, nº de linhas de layout).
fn measure(buffer: &Buffer) -> (f32, f32, usize) {
    let mut width = 0.0f32;
    let mut height = 0.0f32;
    let mut lines = 0usize;
    for run in buffer.layout_runs() {
        width = width.max(run.line_w);
        height = height.max(run.line_top + run.line_height);
        lines += 1;
    }
    (width, height, lines)
}

fn primary_font_name(font_id: &str) -> &str {
    font_id
        .split(',')
        .next()
        .unwrap_or(font_id)
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim()
}

fn normalize(name: &str) -> String {
    name.trim()
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_'))
        .flat_map(char::to_lowercase)
        .collect()
}

fn stretch_rank(stretch: fontdb::Stretch) -> u8 {
    match stretch {
        fontdb::Stretch::UltraCondensed => 0,
        fontdb::Stretch::ExtraCondensed => 1,
        fontdb::Stretch::Condensed => 2,
        fontdb::Stretch::SemiCondensed => 3,
        fontdb::Stretch::Normal => 4,
        fontdb::Stretch::SemiExpanded => 5,
        fontdb::Stretch::Expanded => 6,
        fontdb::Stretch::ExtraExpanded => 7,
        fontdb::Stretch::UltraExpanded => 8,
    }
}

/// Verifica se uma face pertence à família `target_norm`: nome exato, nome com sufixo de
/// peso/estilo (ex.: `"Outfit Thin"`, `"Segoe UI Semibold"`, `"Arial Black"`), ou stem do arquivo.
fn face_matches_family(face: &fontdb::FaceInfo, target_norm: &str) -> bool {
    for (name, _) in &face.families {
        let norm = normalize(name);
        if norm == target_norm || stem_matches_family(&norm, target_norm) {
            return true;
        }
    }
    if let fontdb::Source::File(path) | fontdb::Source::SharedFile(path, _) = &face.source {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(normalize)
            .unwrap_or_default();
        if stem_matches_family(&stem, target_norm) {
            return true;
        }
    }
    false
}

/// Família, peso, largura e estilo com que o `cosmic-text` acha a face escolhida.
type FaceMatch = (Option<String>, Weight, fontdb::Stretch, fontdb::Style);

/// Ajusta `(family, weight, stretch, style)` para a face real mais próxima presente na família alvo.
///
/// O `cosmic-text 0.12` rejeita famílias quando `face.stretch != attrs.stretch` (ex.: `Impact` tem
/// `Stretch::Condensed`) ou quando nenhuma face da família tem exatamente `font_weight_diff == 0`
/// (ex.: `weight = 500` em `Segoe UI`), saltando para fontes aleatórias de fallback no banco.
/// Também resolve subfamílias estáticas cujo `Name ID 1` inclui o peso (ex.: `Outfit Thin` = 300,
/// `Outfit Bold` = 700, `Segoe UI Semibold` = 600).
fn match_face_attrs(
    db: &fontdb::Database,
    family: Option<&str>,
    requested_weight: u16,
) -> FaceMatch {
    let clamped = requested_weight.clamp(1, 1000);
    let sans = Family::SansSerif;
    let target = match family {
        Some(name) => name,
        None => db.family_name(&sans),
    };
    let target_norm = normalize(target);
    let mut best: Option<(_, FaceMatch)> = None;
    for face in db.faces() {
        let exact = face.families.iter().any(|(n, _)| n == target || normalize(n) == target_norm);
        if !exact && !face_matches_family(face, &target_norm) {
            continue;
        }
        let style_pen: u8 = match face.style {
            fontdb::Style::Normal => 0,
            fontdb::Style::Oblique => 1,
            fontdb::Style::Italic => 2,
        };
        let stretch_pen = (stretch_rank(face.stretch) as i32 - 4).unsigned_abs() as u8;
        let weight_diff = face.weight.0.abs_diff(clamped);
        let name_pen: u8 = u8::from(!exact);
        let weight_tie = if clamped >= 500 {
            u16::MAX - face.weight.0
        } else {
            face.weight.0
        };
        let score = (style_pen, stretch_pen, weight_diff, name_pen, weight_tie);
        if best.as_ref().is_none_or(|(b, _)| score < *b) {
            let face_family = face
                .families
                .iter()
                .find(|(n, _)| n == target)
                .or_else(|| face.families.first())
                .map(|(n, _)| n.clone());
            best = Some((score, (face_family, face.weight, face.stretch, face.style)));
        }
    }
    match best {
        Some((_, found)) => found,
        None => (
            family.map(str::to_owned),
            Weight(clamped),
            fontdb::Stretch::Normal,
            fontdb::Style::Normal,
        ),
    }
}

fn stem_matches_family(stem: &str, needle: &str) -> bool {
    if stem == needle {
        return true;
    }
    let Some(rest) = stem.strip_prefix(needle) else {
        return false;
    };
    let trimmed = rest
        .strip_suffix("italic")
        .or_else(|| rest.strip_suffix("oblique"))
        .or_else(|| rest.strip_suffix("roman"))
        .unwrap_or(rest);
    if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(weight) = trimmed.parse::<u16>() {
            if (100..=1000).contains(&weight) {
                return true;
            }
        }
    }
    matches!(
        rest,
        "regular"
            | "bold"
            | "semibold"
            | "extrabold"
            | "ultrabold"
            | "demibold"
            | "medium"
            | "light"
            | "extralight"
            | "ultralight"
            | "semilight"
            | "thin"
            | "black"
            | "heavy"
            | "book"
            | "normal"
            | "roman"
            | "variable"
            | "vf"
            | "wght"
            | "italic"
            | "bolditalic"
            | "oblique"
    )
}

/// Família real no banco que corresponde a `font_id`: nome exato (ignorando caixa/espaços/`-`/`_`)
/// e, em seguida, subfamília com sufixo de peso (ex.: `Outfit Thin`/`Outfit Bold`) ou stem do arquivo.
fn find_family(db: &fontdb::Database, font_id: &str) -> Option<String> {
    let primary = primary_font_name(font_id);
    let needle = normalize(primary);
    if needle.is_empty() {
        return None;
    }
    for face in db.faces() {
        for (name, _) in &face.families {
            if normalize(name) == needle {
                return Some(name.clone());
            }
        }
    }
    if db.faces().any(|face| face_matches_family(face, &needle)) {
        return Some(primary.to_owned());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    fn fonts_with(families: &[&str]) -> Option<FontSystem> {
        let mut fs = FontSystem::new_with_locale_and_db(TEXT_ATLAS_LOCALE.to_string(), fontdb::Database::new());
        for family in families {
            let paths = crate::system_fonts::resolve_font_files(family);
            if paths.is_empty() {
                return None;
            }
            for p in &paths {
                let _ = fs.db_mut().load_font_file(p);
            }
        }
        Some(fs)
    }

    fn spec<'a>(text: &'a str, font_id: &'a str, size_px: f32, max_width_px: f32) -> TextSpec<'a> {
        TextSpec {
            text,
            font_id,
            size_px,
            weight: 400,
            line_spacing: 0.0,
            letter_spacing_em: 0.0,
            align: TextAlignment::Start,
            max_width_px,
            stretch: 1.0,
            stem_compensation: 1.0,
        }
    }

    #[test]
    #[cfg(windows)]
    fn impact_weight_200_shapes_with_real_impact_face() {
        let Some(mut fs) = fonts_with(&["Segoe UI", "Impact"]) else { return };
        let fam = find_family(fs.db(), "Impact").expect("Impact family loaded");
        let (matched_fam, w, st, sy) = match_face_attrs(fs.db(), Some(&fam), 200);
        let attrs = Attrs::new()
            .family(Family::Name(matched_fam.as_deref().unwrap_or(&fam)))
            .weight(w)
            .stretch(st)
            .style(sy);
        let mut buf = Buffer::new(&mut fs, Metrics::new(340.0, 340.0 * 1.06));
        buf.set_wrap(&mut fs, Wrap::None);
        buf.set_text(&mut fs, "16:30", attrs, Shaping::Advanced);
        buf.shape_until_scroll(&mut fs, false);
        let run = buf.layout_runs().next().expect("shaped run");
        assert!(!run.glyphs.is_empty());
        let used = fs.db().face(run.glyphs[0].font_id).expect("used face");
        assert!(used.families.iter().any(|(n, _)| n.eq_ignore_ascii_case("Impact")), "{:?}", used.families);
    }

    #[test]
    fn wrap_tolerance_scales_with_box_and_font() {
        // Caixa grande: domina a parte relativa.
        assert!((wrap_tolerance(1000.0, 10.0) - 30.0).abs() < 1e-3);
        // Caixa pequena com fonte grande: domina a parte em em.
        assert!((wrap_tolerance(100.0, 200.0) - 16.0).abs() < 1e-3);
        assert!(wrap_tolerance(0.0, 0.0) >= 0.0);
    }

    /// Montada em outra thread, a fonte pedida fica pronta e o primeiro texto não lê mais nada.
    #[test]
    fn warm_book_crosses_threads_ready() {
        let book = std::thread::spawn(|| {
            let mut book = FontBook::new();
            for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:\\Windows\\Fonts\\arial.ttf"] {
                book.register_font_file(Path::new(p));
            }
            let name = book.system.db().faces().next().map(|f| f.families[0].0.clone())?;
            book.warm(&[(&name, 400)], "Aç←");
            Some((book, name))
        });
        let Some((mut book, name)) = book.join().unwrap() else { return };
        let before = book.system.db().faces().count();
        assert_eq!(book.resolve_family(&name), Some(name.clone()));
        let (w, _, lines) = measure_unscaled(&mut book.system, &spec("Aç←", &name, 16.0, 0.0));
        assert!(w > 0.0 && lines == 1);
        assert_eq!(book.system.db().faces().count(), before);
    }

    #[test]
    #[cfg(windows)]
    fn word_wrap_never_breaks_inside_a_word() {
        let Some(mut fs) = fonts_with(&["Segoe UI"]) else { return };
        let (natural, _, _) = measure_unscaled(&mut fs, &spec("00:06", "Segoe UI", 120.0, 0.0));
        assert!(natural > 40.0, "relógio sem largura: {natural}");
        // Caixa bem menor que o texto: "00:06" fica inteiro e a caixa cresce até ele.
        let (w, _, lines) = measure_unscaled(&mut fs, &spec("00:06", "Segoe UI", 120.0, natural * 0.5));
        assert_eq!(lines, 1);
        assert!(w >= natural * 0.99, "largura {w} < natural {natural}");
        // Entre palavras, quebra.
        let (_, _, lines) = measure_unscaled(&mut fs, &spec("00:06 00:06", "Segoe UI", 120.0, natural * 1.2));
        assert_eq!(lines, 2);
    }

    #[test]
    fn pack_keeps_cells_apart_and_inside() {
        let caps: Vec<(u32, u32)> = (0..200u32).map(|i| (64 + i * 37 % 900, 16 + i * 53 % 300)).chain([(3000, 40)]).collect();
        let pages = pack(&caps, 2048);
        let mut seen = vec![0; caps.len()];
        for page in &pages {
            for (n, &(i, (x, y))) in page.cells.iter().enumerate() {
                seen[i] += 1;
                let (w, h) = caps[i];
                assert!(x + w <= page.size.0 && y + h <= page.size.1);
                for &(j, (ox, oy)) in &page.cells[n + 1..] {
                    let (ow, oh) = caps[j];
                    assert!(x + w <= ox || ox + ow <= x || y + h <= oy || oy + oh <= y, "{i} sobre {j}");
                }
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
        assert!(pages.iter().any(|p| p.size == (3000, 40) && p.cells.len() == 1));
    }

    /// Textos desenhados juntos na folha saem iguais, byte a byte, aos desenhados um por vez.
    #[test]
    fn sheet_matches_one_by_one() {
        let Ok(gpu) = crate::gpu::GpuContext::new_headless() else { return };
        let fonts = [("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVu Sans"), (r"C:\Windows\Fonts\arialbd.ttf", "Arial")];
        let Some((file, family)) = fonts.into_iter().find(|(f, _)| Path::new(f).is_file()) else { return };
        let (device, queue) = (gpu.device(), gpu.queue());
        let render = |together: bool| -> Vec<Vec<u8>> {
            let mut ts = TextSystem::new(device, queue);
            ts.register_font_file(Path::new(file));
            // A segunda volta troca os textos nas mesmas texturas: não pode sobrar nada do anterior.
            for lap in 0..2 {
                ts.begin_pass();
                for i in 0..90usize {
                    let text = format!("Ágil {} {}", i * 31, &"jogo novo da lista"[..if lap == 0 { 18 } else { i % 18 }]);
                    let spec = TextSpec {
                        text: &text,
                        font_id: family,
                        size_px: 11.0 + (i % 13) as f32 * 3.5,
                        weight: 700,
                        line_spacing: 0.0,
                        letter_spacing_em: if i % 5 == 0 { 0.08 } else { 0.0 },
                        align: TextAlignment::Start,
                        max_width_px: if i % 7 == 0 { 120.0 } else { 0.0 },
                        stretch: 1.0,
                        stem_compensation: 0.0,
                    };
                    ts.update(device, &i.to_string(), &spec);
                    if !together {
                        ts.flush(device, queue);
                    }
                }
                ts.flush(device, queue);
            }
            (0..90).map(|i| pixels(device, queue, &ts.slots[&i.to_string()].texture.as_ref().unwrap().texture)).collect()
        };
        let (one, all) = (render(false), render(true));
        assert!(one.iter().all(|t| t.iter().any(|&b| b != 0)), "algum texto saiu vazio");
        for (i, (a, b)) in one.iter().zip(&all).enumerate() {
            assert!(a == b, "texto {i} difere");
        }
    }

    fn pixels(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (tex.width(), tex.height());
        let row = round_up(w * 4, 256);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            tex.size(),
        );
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::Maintain::Wait);
        let data = buf.slice(..).get_mapped_range();
        data.chunks(row as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect()
    }
}
