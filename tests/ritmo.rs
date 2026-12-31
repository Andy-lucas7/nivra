//! Quanto a thread de desenho gasta nos quadros em que chega conteúdo novo. São medições, não
//! comparações: `cargo test --release --test ritmo -- --ignored --nocapture --test-threads=1`.

use std::time::{Duration, Instant};

use nivra::gpu::{ExternalPresenter, FrameStatus, GpuContext, WindowSurface, EXTERNAL_SURFACE_FORMAT};
use nivra::images::Need;
use nivra::Renderer;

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

/// A abertura do app: a primeira imagem que chega num motor recém-criado, com e sem `warm`.
#[test]
#[ignore = "medição"]
fn primeira_imagem() {
    let path = std::env::temp_dir().join("nivra-teste-ritmo-abertura.png");
    image::RgbImage::from_fn(640, 360, |x, y| image::Rgb([x as u8, y as u8, 90])).save(&path).unwrap();
    for warm in [false, true] {
        let (mut worst, mut ready) = (Vec::new(), Vec::new());
        for _ in 0..9 {
            let Some((mut r, mut s)) = screen() else { return };
            frame(&mut r, &mut s, |_| {});
            let t = Instant::now();
            if warm {
                r.warm();
            }
            ready.push(ms(t.elapsed()));
            let mut max = 0.0_f32;
            let mut shown = false;
            while !shown {
                max = max.max(ms(frame(&mut r, &mut s, |r| shown = r.back(1.0).image_for(&path, Need::Full).is_some())));
                std::thread::sleep(Duration::from_millis(2));
            }
            worst.push(max);
        }
        worst.sort_by(f32::total_cmp);
        ready.sort_by(f32::total_cmp);
        eprintln!("warm {warm}: pior quadro {:.2} ms (mediana), preparo {:.2} ms", worst[4], ready[4]);
    }
}

/// Uma tela nova: 70 textos que nunca apareceram, no mesmo quadro.
#[test]
#[ignore = "medição"]
fn textos_novos() {
    let Some((mut r, mut s)) = screen() else { return };
    let mut times: Vec<f32> = (0..9)
        .map(|lap| {
            ms(frame(&mut r, &mut s, |r| {
                let mut p = r.back(1.0);
                for i in 0..70 {
                    let font = nivra::Font::new("DejaVu Sans", 14.0 + (i % 8) as f32 * 3.0, 700);
                    p.text(1, &format!("{lap}.{i}"), &format!("Jogo {}", lap * 100 + i), font, [(i % 7) as f32 * 260.0, (i / 7) as f32 * 90.0], [1.0; 4]);
                }
            }))
        })
        .collect();
    let first = times[0];
    times.sort_by(f32::total_cmp);
    eprintln!("70 textos novos: primeiro quadro {first:.2} ms, mediana {:.2} ms", times[4]);
}
