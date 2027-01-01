//! Compara os dois desfoques na mesma cena, lado a lado.
//!
//! `compara_blur <saida> <fontes> <arte...>` grava em `saida` os quadros crus (BGRA) de cada situação e
//! imprime o custo de cada um.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nivra::glass::BlurMode;
use nivra::gpu::{ExternalPresenter, FrameStatus, GpuContext, WindowSurface, EXTERNAL_SURFACE_FORMAT};
use nivra::{Font, GlassLook, Rect, Renderer};

const SIZE: (u32, u32) = (1920, 1080);
const W: f32 = 1920.0;
const H: f32 = 1080.0;
const TITLE: Font = Font::new("Outfit", 44.0, 700);
const BODY: Font = Font::new("Inter", 22.0, 600);

struct Capture {
    out: Arc<Mutex<Vec<u8>>>,
    on: Arc<Mutex<bool>>,
}

impl ExternalPresenter for Capture {
    fn present(&mut self, gpu: &GpuContext, texture: &wgpu::Texture) -> FrameStatus {
        if *self.on.lock().unwrap() {
            *self.out.lock().unwrap() = read(gpu, texture);
        }
        FrameStatus::Presented
    }

    fn resize(&mut self, _: &GpuContext, _: u32, _: u32) -> bool {
        true
    }
}

fn read(gpu: &GpuContext, texture: &wgpu::Texture) -> Vec<u8> {
    let row = SIZE.0 * 4;
    let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * SIZE.1),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
        wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
    );
    gpu.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    let _ = gpu.device().poll(wgpu::Maintain::Wait);
    let data = buffer.slice(..).get_mapped_range().to_vec();
    data
}

#[derive(Clone, Copy, PartialEq)]
enum Shot {
    /// Painel aberto e parado, com botões de vidro dentro.
    Still,
    /// Painel entrando com o desfoque subindo (0 a 1).
    Panel(f32),
    /// A tela inteira desfocando atrás de um aviso (0 a 1).
    Page(f32),
    /// Lista passando por trás de um botão de vidro que fica no painel (px).
    Scroll(f32),
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn scene(r: &mut Renderer, art: &[PathBuf], drift: f32) {
    let mut p = r.back(1.0);
    p.rect(0, Rect::new(0.0, 0.0, W, H), 0.0, [0.02, 0.025, 0.04, 1.0]);
    p.image_cover(1, &art[0], Rect::new(0.0, 0.0, W, 620.0), 0.0, [1.0; 4]);
    p.gradient(2, Rect::new(0.0, 320.0, W, 300.0), 0.0, [0.02, 0.025, 0.04, 0.0], [0.02, 0.025, 0.04, 1.0], [0.0, 1.0]);
    p.text(3, "jogo", "Continue de onde parou", TITLE, [90.0, 430.0], [1.0; 4]);
    p.text(3, "sub", "Jogado ontem · 42 horas", BODY, [92.0, 496.0], [1.0, 1.0, 1.0, 0.7]);
    for i in 0..8 {
        let x = 90.0 + i as f32 * 262.0 - drift;
        p.image_cover(4, &art[1 + i % (art.len() - 1)], Rect::new(x, 590.0, 236.0, 354.0), 18.0, [1.0; 4]);
        p.stroke(5, Rect::new(x, 590.0, 236.0, 354.0), 18.0, 1.5, [1.0, 1.0, 1.0, 0.2]);
        p.text(5, &format!("n{i}"), ["Instalado", "Na nuvem", "Novo"][i % 3], BODY, [x + 6.0, 962.0], [1.0, 1.0, 1.0, 0.85]);
    }
}

fn plate(blur: f32, veil: f32, tint: [f32; 3], opacity: f32) -> GlassLook {
    GlassLook { blur, veil, tint, saturation: 1.5, opacity, ..Default::default() }
}

fn draw(r: &mut Renderer, art: &[PathBuf], shot: Shot) {
    r.begin(SIZE);
    scene(r, art, 0.0);
    let mut p = r.front(1.0);
    let dark = [0.11, 0.11, 0.135];
    match shot {
        Shot::Still | Shot::Panel(_) => {
            let t = if let Shot::Panel(t) = shot { smooth(t) } else { 1.0 };
            if t > 0.0 {
                p.set_opacity(t);
                let x = 1180.0 + (1.0 - t) * 120.0;
                let panel = Rect::new(x, 70.0, 660.0, 900.0);
                p.glass_plate(10, panel, 34.0, plate(28.0 * t, 0.42, dark, t));
                p.stroke(11, panel, 34.0, 1.5, [1.0, 1.0, 1.0, 0.14]);
                p.text(12, "pt", "Painel rápido", TITLE, [x + 40.0, 104.0], [1.0; 4]);
                let names = ["Wi-Fi", "Bluetooth", "Som", "Tela", "Energia", "Foco"];
                for (i, name) in names.iter().enumerate() {
                    let b = Rect::new(x + 40.0 + (i % 2) as f32 * 300.0, 190.0 + (i / 2) as f32 * 150.0, 280.0, 130.0);
                    p.glass_plate(13, b, 26.0, plate(22.0 * t, 0.16, [1.0; 3], t));
                    p.stroke(14, b, 26.0, 1.5, [1.0, 1.0, 1.0, 0.16]);
                    p.text(15, &format!("b{i}"), name, BODY, [b.x + 26.0, b.y + 72.0], [1.0; 4]);
                    p.rect(15, Rect::new(b.x + 26.0, b.y + 26.0, 30.0, 30.0), 15.0, [0.45, 0.75, 1.0, 1.0]);
                }
                let bar = Rect::new(x + 40.0, 660.0, 580.0, 110.0);
                p.glass_plate(13, bar, 26.0, plate(22.0 * t, 0.16, [1.0; 3], t));
                p.text(15, "vol", "Volume", BODY, [bar.x + 26.0, bar.y + 18.0], [1.0; 4]);
                p.rect(15, Rect::new(bar.x + 26.0, bar.y + 68.0, 528.0, 10.0), 5.0, [1.0, 1.0, 1.0, 0.25]);
                p.rect(16, Rect::new(bar.x + 26.0, bar.y + 68.0, 330.0, 10.0), 5.0, [1.0; 4]);
            }
        }
        Shot::Page(t) => {
            let t = smooth(t);
            if t > 0.0 {
                p.glass_plate(10, Rect::new(0.0, 0.0, W, H), 0.0, GlassLook { blur: 30.0 * t, veil: 0.38 * t, tint: [0.03, 0.03, 0.05], ..Default::default() });
                p.set_opacity(t);
                let s = Rect::new(W * 0.5 - 330.0, H * 0.5 - 130.0 + (1.0 - t) * 40.0, 660.0, 260.0);
                p.rect(12, s, 34.0, [0.12, 0.12, 0.16, 0.85]);
                p.text(13, "av", "Fechar o jogo?", TITLE, [s.x + 48.0, s.y + 50.0], [1.0; 4]);
                p.text(13, "av2", "O progresso não salvo será perdido.", BODY, [s.x + 50.0, s.y + 130.0], [1.0, 1.0, 1.0, 0.75]);
            }
        }
        Shot::Scroll(off) => {
            let panel = Rect::new(1180.0, 70.0, 660.0, 900.0);
            p.glass_plate(10, panel, 34.0, plate(28.0, 0.42, dark, 1.0));
            p.stroke(11, panel, 34.0, 1.5, [1.0, 1.0, 1.0, 0.14]);
            for i in 0..14 {
                let y = 130.0 + i as f32 * 84.0 - off;
                if (90.0..900.0).contains(&y) {
                    p.text(12, &format!("l{i}"), ["Cyberpunk 2077", "Elden Ring", "The Witcher 3", "Red Dead Redemption 2", "Hollow Knight"][i % 5], Font::new("Outfit", 36.0, 600), [1240.0, y], [1.0; 4]);
                }
            }
            let b = Rect::new(1220.0, 440.0, 580.0, 150.0);
            p.glass_plate(13, b, 30.0, plate(22.0, 0.16, [1.0; 3], 1.0));
            p.stroke(14, b, 30.0, 1.5, [1.0, 1.0, 1.0, 0.2]);
            p.text(15, "ok", "Botão de vidro", TITLE, [b.x + 150.0, b.y + 48.0], [1.0; 4]);
        }
    }
    r.finish();
}

struct Screen {
    r: Renderer,
    s: WindowSurface,
    out: Arc<Mutex<Vec<u8>>>,
    on: Arc<Mutex<bool>>,
}

impl Screen {
    fn new(mode: BlurMode, fonts: &Path, art: &[PathBuf]) -> Self {
        let gpu = GpuContext::new_headless().expect("sem GPU");
        let (out, on) = (Arc::<Mutex<Vec<u8>>>::default(), Arc::new(Mutex::new(false)));
        let s = gpu.create_external_surface(Box::new(Capture { out: out.clone(), on: on.clone() }), SIZE.0, SIZE.1);
        let mut r = Renderer::new(gpu, EXTERNAL_SURFACE_FORMAT);
        r.set_blur_mode(mode);
        for f in std::fs::read_dir(fonts).unwrap().flatten() {
            r.text.register_font_file(&f.path());
        }
        let mut this = Self { r, s, out, on };
        for _ in 0..60 {
            this.show(art, Shot::Page(0.0), false);
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        this
    }

    /// Desenha e espera a GPU acabar; devolve o tempo.
    fn show(&mut self, art: &[PathBuf], shot: Shot, keep: bool) -> f64 {
        *self.on.lock().unwrap() = keep;
        draw(&mut self.r, art, shot);
        let t = Instant::now();
        self.r.present(&mut self.s, [0.0, 0.0, 0.0, 1.0]);
        let _ = self.r.gpu.device().poll(wgpu::Maintain::Wait);
        t.elapsed().as_secs_f64() * 1000.0
    }
}

fn clip(name: &str) -> Vec<Shot> {
    let n = 72;
    let there_and_back = |i: usize| {
        let t = i as f32 / n as f32;
        (t * 2.4).min((1.0 - t) * 2.4).clamp(0.0, 1.0)
    };
    match name {
        "painel" => (0..n).map(|i| Shot::Panel(there_and_back(i))).collect(),
        "tela" => (0..n).map(|i| Shot::Page(there_and_back(i))).collect(),
        "lista" => (0..n).map(|i| Shot::Scroll(330.0 * smooth(i as f32 / n as f32))).collect(),
        _ => vec![Shot::Still; 4],
    }
}

fn main() {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (out, fonts, art) = (&args[0], &args[1], &args[2..]);
    for (tag, mode) in [("atual", BlurMode::Classic), ("novo", BlurMode::Lean)] {
        for name in ["parado", "painel", "tela", "lista"] {
            let mut s = Screen::new(mode, fonts, art);
            let mut file = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{name}.{tag}.bgra"))).unwrap());
            let mut bytes = 0;
            let start = s.r.glass_stats();
            let (mut peak, mut last) = (0, start.blur_reads);
            let shots = clip(name);
            for &shot in &shots {
                s.show(art, shot, true);
                file.write_all(&s.out.lock().unwrap()).unwrap();
                bytes = bytes.max(s.r.glass_bytes());
                let now = s.r.glass_stats().blur_reads;
                peak = peak.max(now - last);
                last = now;
            }
            let n = shots.len() as u64;
            let st = s.r.glass_stats();
            // Tempo sem a cópia para a CPU, na segunda volta.
            let times: Vec<f64> = shots.iter().map(|&x| s.show(art, x, false)).collect();
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            println!(
                "{name:7} {tag:6} leituras/quadro {:6.2} M (pior {:6.2} M)  passes/quadro {:4.1}  memória {:5.1} MB  quadro {mean:5.1} ms (pior {:5.1})",
                (st.blur_reads - start.blur_reads) as f64 / n as f64 / 1e6,
                peak as f64 / 1e6,
                (st.blur_passes - start.blur_passes) as f64 / n as f64,
                bytes as f64 / 1048576.0,
                times.iter().copied().fold(0.0, f64::max),
            );
        }
    }
}
