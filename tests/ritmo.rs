//! Quanto a thread de desenho gasta nos quadros em que chega conteúdo novo. São medições, não
//! comparações: `cargo test --release --test ritmo -- --ignored --nocapture --test-threads=1`.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use nivra::gpu::{ExternalPresenter, FrameStatus, GpuContext, WindowSurface, EXTERNAL_SURFACE_FORMAT};
use nivra::images::Need;
use nivra::{Font, Rect, Renderer};

const SIZE: (u32, u32) = (1920, 1080);

/// Entrega que não custa nada: sobra só o trabalho do motor.
struct Discard;

impl ExternalPresenter for Discard {
    fn present(&mut self, _: &GpuContext, _: &wgpu::Texture) -> FrameStatus {
        FrameStatus::Presented
    }
    fn resize(&mut self, _: &GpuContext, _: u32, _: u32) -> bool {
        true
    }
}

fn screen() -> Option<(Renderer, WindowSurface)> {
    let gpu = GpuContext::new_headless().map_err(|e| eprintln!("sem GPU para o teste: {e}")).ok()?;
    let surface = gpu.create_external_surface(Box::new(Discard), SIZE.0, SIZE.1);
    let mut r = Renderer::new(gpu, EXTERNAL_SURFACE_FORMAT);
    r.text.register_font_file(std::path::Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"));
    Some((r, surface))
}

/// Monta e envia um quadro; devolve o tempo da thread de desenho até fechá-lo. O `present` fica fora:
/// no adaptador por software é ele que desenha.
fn frame(r: &mut Renderer, s: &mut WindowSurface, draw: impl FnOnce(&mut Renderer)) -> Duration {
    let _ = r.gpu.device().poll(wgpu::Maintain::Wait);
    let t = Instant::now();
    r.begin(SIZE);
    draw(r);
    r.finish();
    let spent = t.elapsed();
    r.present(s, [0.0; 4]);
    spent
}

fn ms(d: Duration) -> f32 {
    d.as_secs_f32() * 1000.0
}

#[test]
#[ignore = "medição"]
fn pagina_de_textos_novos() {
    let Some((mut r, mut s)) = screen() else { return };
    let font = Font::new("DejaVu Sans", 22.0, 700);
    let page = |r: &mut Renderer, n: usize| {
        let mut p = r.front(1.0);
        for i in 0..60 {
            let (slot, text) = (format!("linha{i}"), format!("Ajuste {} da página {n}", i * 7));
            p.text(10, &slot, &text, font, [40.0 + (i % 3) as f32 * 600.0, 20.0 + (i / 3) as f32 * 50.0], [1.0; 4]);
        }
    };
    for n in 0..3 {
        frame(&mut r, &mut s, |r| page(r, n));
    }
    let mut new: Vec<f32> = (10..40).map(|n| ms(frame(&mut r, &mut s, |r| page(r, n)))).collect();
    let still = ms(frame(&mut r, &mut s, |r| page(r, 39)));
    new.sort_by(f32::total_cmp);
    eprintln!("60 textos novos: mediana {:.2} ms, pior {:.2} ms | parado {still:.2} ms", new[15], new[29]);
}

#[test]
#[ignore = "medição"]
fn fileira_de_capas_chegando() {
    let Some((mut r, mut s)) = screen() else { return };
    let dir = std::env::temp_dir().join("nivra-teste-ritmo");
    std::fs::create_dir_all(&dir).unwrap();
    let covers: Vec<PathBuf> = (0..24u32)
        .map(|i| {
            let path = dir.join(format!("capa{i}.jpg"));
            let img = image::RgbImage::from_fn(1920, 1080, |x, y| image::Rgb([(x * (i + 1) / 9) as u8, (y / 4) as u8, (x + y) as u8]));
            img.save(&path).unwrap();
            path
        })
        .collect();
    let mut worst = Vec::new();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(8) {
        let mut ready = 0;
        let d = frame(&mut r, &mut s, |r| {
            let mut p = r.back(1.0);
            for (i, c) in covers.iter().enumerate() {
                // Inteira na memória, pequena na tela: a GPU por software não pesa na conta.
                let Some(img) = p.image_for(c, Need::Full) else { continue };
                p.texture(i as u32, img.id, Rect::new(i as f32 * 40.0, 0.0, 32.0, 18.0), [0.0, 0.0, 1.0, 1.0], 0.0, [1.0; 4]);
                ready += 1;
            }
        });
        worst.push(ms(d));
        if ready == covers.len() {
            break;
        }
        std::thread::sleep(Duration::from_millis(4));
    }
    worst.sort_by(f32::total_cmp);
    let n = worst.len();
    eprintln!("24 capas de 1920x1080 em {:.0} ms: {n} quadros, p50 {:.2} ms, p95 {:.2} ms, pior {:.2} ms", ms(t0.elapsed()), worst[n / 2], worst[n * 95 / 100], worst[n - 1]);
}

/// A abertura do app: o primeiro quadro que pede imagens, num motor recém-criado.
#[test]
#[ignore = "medição"]
fn primeiro_quadro_com_capas() {
    let path = std::env::temp_dir().join("nivra-teste-ritmo-abertura.png");
    image::RgbImage::from_fn(640, 360, |x, y| image::Rgb([x as u8, y as u8, 90])).save(&path).unwrap();
    let mut first: Vec<f32> = Vec::new();
    for _ in 0..9 {
        let Some((mut r, mut s)) = screen() else { return };
        frame(&mut r, &mut s, |_| {});
        first.push(ms(frame(&mut r, &mut s, |r| {
            let _ = r.back(1.0).image_for(&path, Need::Full);
        })));
    }
    first.sort_by(f32::total_cmp);
    eprintln!("primeiro quadro com capas: mediana {:.2} ms, pior {:.2} ms", first[4], first[8]);
}
