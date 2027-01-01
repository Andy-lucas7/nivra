//! Refazer só a área que mudou tem de dar, byte a byte, a mesma imagem que refazer tudo.

mod comum;

use nivra::glass::BlurMode;
use nivra::compositor::{BlendKind, QuadInstance, TextureId};
use nivra::{Font, GlassLook, Rect, Renderer};

/// Sequência fixa de números entre 0 e 1.
struct Dice(u32);

impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.0
    }
}

#[derive(Clone)]
struct Scene {
    cards: Vec<[f32; 4]>,
    count: u32,
    glass: Vec<(f32, bool)>,
    plate: f32,
}

impl Scene {
    fn change(&mut self, d: &mut Dice) {
        let n = self.cards.len();
        let card = &mut self.cards[(d.roll() * n as f32) as usize % n];
        match (d.roll() * 7.0) as u32 {
            0 => card[0] = d.roll() * 1.3 - 0.15,
            1 => card[1] = d.roll() * 1.3 - 0.15,
            2 => card[2] = d.roll(),
            3 => self.count += 1,
            4 => card[3] = f32::from(u8::from(card[3] < 0.5)),
            5 => {
                let g = (d.roll() * self.glass.len() as f32) as usize % self.glass.len();
                self.glass[g].1 = !self.glass[g].1;
            }
            _ => self.plate = d.roll(),
        }
    }

    fn draw(&self, r: &mut Renderer, size: (u32, u32)) {
        let (w, h) = (size.0 as f32, size.1 as f32);
        let full = Rect::new(0.0, 0.0, w, h);
        r.begin(size);
        let mut p = r.back(1.0);
        p.gradient(0, full, 0.0, [0.1, 0.2, 0.6, 1.0], [0.7, 0.3, 0.2, 1.0], [0.6, 0.8]);
        // Metade da tela sem fundo opaco: a cor de limpar precisa voltar também no recorte.
        for i in 0..14 {
            p.rect(1, Rect::new(w * i as f32 / 14.0, 0.0, w / 28.0, h), 0.0, [1.0, 1.0, 1.0, 0.25]);
        }
        for (i, &[x, y, turn, on]) in self.cards.iter().enumerate() {
            if on < 0.5 {
                continue;
            }
            let (s, c) = (turn * 1.4).sin_cos();
            let at = [x * w, y * h];
            let size = [w * 0.05, h * 0.09];
            p.shadow_xf(2, [at[0], at[1] + 6.0], size, [c, s, -s, c], 8.0, 14.0, [0.0, 0.0, 0.0, 0.7]);
            let q = QuadInstance::new(at, size, [c, s, -s, c], 1.0)
                .radius(8.0)
                .color([x.abs().min(1.0), 0.9, turn, 0.9])
                .border(2.0, [1.0, 1.0, 1.0, 0.8])
                .perspective([turn * 0.004, 0.001], [4.0, 0.0]);
            p.canvas_at(3).push(3, if i % 3 == 0 { BlendKind::Screen } else { BlendKind::Normal }, TextureId::WHITE, q);
        }
        p.text(4, "conta", &format!("{}", self.count), Font::new("DejaVu Sans", 26.0, 700), [w * 0.5, h * 0.4], [1.0; 4]);
        p.rect(5, Rect::new(self.plate * w * 0.8, h * 0.9, 50.0, 8.0), 4.0, [0.3, 1.0, 0.4, 1.0]);
        let mut p = r.front(1.0);
        for (i, &(blur, on)) in self.glass.iter().enumerate() {
            if on {
                let r = Rect::new(w * (0.02 + 0.16 * i as f32), h * 0.05, w * 0.15, h * 0.9);
                p.glass_plate(10, r, 12.0, GlassLook { blur, saturation: 1.4, ..Default::default() });
            }
        }
        r.finish();
    }
}

fn compare(size: (u32, u32), frames: u32, mode: BlurMode) {
    let (Some(mut a), Some(mut b)) = (comum::screen(size), comum::screen(size)) else { return };
    // O de comparação refaz a cena inteira em todo quadro.
    b.0.keep_busy = true;
    a.0.set_blur_mode(mode);
    b.0.set_blur_mode(mode);
    for r in [&mut a.0, &mut b.0] {
        for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:\\Windows\\Fonts\\segoeuib.ttf"] {
            r.text.register_font_file(std::path::Path::new(f));
        }
    }
    let mut dice = Dice(0x1234_5678);
    let mut scene = Scene {
        cards: (0..9).map(|i| [dice.roll(), dice.roll(), dice.roll(), f32::from(u8::from(i % 4 != 3))]).collect(),
        count: 0,
        glass: [1.0, 4.0, 9.0, 24.0, 60.0, 150.0].map(|b| (b, true)).to_vec(),
        plate: 0.1,
    };
    for frame in 0..frames {
        scene.change(&mut dice);
        for (r, s, _) in [&mut a, &mut b] {
            scene.draw(r, size);
            r.present(s, [0.3, 0.0, 0.0, 1.0]);
        }
        let (x, y) = (a.2.lock().unwrap(), b.2.lock().unwrap());
        let off = x.iter().zip(y.iter()).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect::<Vec<_>>();
        assert!(off.is_empty(), "quadro {frame}: {} bytes diferentes, o primeiro em {:?}", off.len(), (off[0] / 4 % size.0 as usize, off[0] / 4 / size.0 as usize));
    }
    let share = |part: u64, whole: u64| part as f64 * 100.0 / whole as f64;
    let (cena, blur) = (share(a.0.scene_pixels(), b.0.scene_pixels()), share(a.0.glass_stats().blur_pixels, b.0.glass_stats().blur_pixels));
    eprintln!("{size:?}: cena {cena:.0}% dos pixels, blur {blur:.0}%");
    assert!(cena < 60.0 && blur < 80.0, "quase nada foi reaproveitado: cena {cena:.0}%, blur {blur:.0}%");
}

#[test]
fn so_a_area_que_mudou_da_a_mesma_imagem() {
    compare((641, 361), 300, BlurMode::Classic);
}

#[test]
fn igual_tambem_em_tela_grande() {
    compare((1921, 1081), 30, BlurMode::Classic);
}

#[test]
fn desfoque_leve_tambem() {
    compare((641, 361), 300, BlurMode::Lean);
}
