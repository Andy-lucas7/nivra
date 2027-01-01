//! Desfoque leve: a mesma cara da gaussiana exata em toda força, sem salto entre uma força e a seguinte,
//! e o quadro reaproveitado igual ao feito do zero.

mod comum;

use nivra::glass::BlurMode;
use nivra::{GlassLook, Rect, Renderer};

const SIZE: (u32, u32) = (512, 320);

/// Faixas finas, blocos e uma borda forte; `dx` desloca um cartão.
fn scene(r: &mut Renderer, dx: f32) {
    let mut p = r.back(1.0);
    p.rect(0, Rect::new(0.0, 0.0, 512.0, 320.0), 0.0, [0.05, 0.08, 0.12, 1.0]);
    for i in 0..14 {
        p.rect(1, Rect::new(20.0 + i as f32 * 9.0, 30.0, 3.0, 200.0), 0.0, [1.0, 0.9, 0.6, 1.0]);
    }
    p.rect(2, Rect::new(200.0 + dx, 60.0, 90.0, 130.0), 12.0, [0.9, 0.2, 0.3, 1.0]);
    p.rect(2, Rect::new(330.0, 0.0, 182.0, 320.0), 0.0, [0.2, 0.7, 1.0, 1.0]);
}

fn frame(r: &mut Renderer, blur: f32, dx: f32, plates: &[Rect]) {
    r.begin(SIZE);
    scene(r, dx);
    let mut p = r.front(1.0);
    for &plate in plates {
        p.glass_plate(10, plate, 0.0, GlassLook { blur, ..Default::default() });
    }
    r.finish();
}

const WHOLE: Rect = Rect::new(-20.0, -20.0, 552.0, 360.0);

fn exact(img: &[u8], sigma: f32) -> Vec<f32> {
    let (w, h) = (SIZE.0 as i32, SIZE.1 as i32);
    let n = (sigma * 4.0).ceil() as i32 + 1;
    let k: Vec<f32> = (-n..=n).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = k.iter().sum();
    let pass = |src: &[f32], dx: i32, dy: i32| {
        let mut out = vec![0.0f32; src.len()];
        for y in 0..h {
            for x in 0..w {
                for (i, g) in (-n..=n).zip(&k) {
                    let at = ((y + i * dy).clamp(0, h - 1) * w + (x + i * dx).clamp(0, w - 1)) as usize * 3;
                    for c in 0..3 {
                        out[((y * w + x) * 3) as usize + c] += src[at + c] * g / sum;
                    }
                }
            }
        }
        out
    };
    let src: Vec<f32> = img.chunks(4).flat_map(|p| [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]).collect();
    pass(&pass(&src, 1, 0), 0, 1)
}

/// Erro médio quadrático e máximo, em níveis de 255, longe da beirada: nela a gaussiana depende de como
/// se repete o que não existe.
fn error(got: &[u8], want: &[f32]) -> (f32, f32) {
    let inner = |i: &usize| (40..472).contains(&(i / 3 % 512)) && (40..280).contains(&(i / 3 / 512));
    let pairs = got.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).zip(want).enumerate();
    let d: Vec<f32> = pairs.filter(|(i, _)| inner(i)).map(|(_, (a, b))| (f32::from(a) - b).abs()).collect();
    ((d.iter().map(|e| e * e).sum::<f32>() / d.len() as f32).sqrt(), d.iter().copied().fold(0.0, f32::max))
}

#[test]
fn segue_a_gaussiana_exata() {
    let Some((mut r, mut s, out)) = comum::screen(SIZE) else { return };
    let mut shot = |r: &mut Renderer, mode, blur, plates: &[Rect]| {
        r.set_blur_mode(mode);
        frame(r, blur, 0.0, plates);
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        out.lock().unwrap().clone()
    };
    let sharp = shot(&mut r, BlurMode::Lean, 0.0, &[]);
    for blur in [1.0f32, 1.6, 2.4, 4.0, 6.0, 9.0, 13.0, 20.0, 28.0, 40.0] {
        let want = exact(&sharp, blur * 0.52);
        let old = error(&shot(&mut r, BlurMode::Classic, blur, &[WHOLE]), &want);
        let new = error(&shot(&mut r, BlurMode::Lean, blur, &[WHOLE]), &want);
        println!("blur {blur:4}: atual {:.2} / {:.1}   novo {:.2} / {:.1}", old.0, old.1, new.0, new.1);
        assert!(new.0 < 1.0 && new.1 < 7.0, "blur {blur}: {new:?}");
    }
}

/// Subindo a força aos poucos, a imagem muda aos poucos: nem salto na troca de estratégia nem volta atrás.
#[test]
fn a_transicao_nao_da_saltos() {
    let Some((mut r, mut s, out)) = comum::screen(SIZE) else { return };
    for mode in [BlurMode::Classic, BlurMode::Lean] {
        r.set_blur_mode(mode);
        let mut steps = Vec::new();
        let mut last: Option<Vec<u8>> = None;
        for i in 0..240 {
            // Passos iguais na raiz: a olho, cada um muda parecido com o anterior.
            let blur = 30.0 * (i as f32 / 239.0).powi(2);
            frame(&mut r, blur, 0.0, &[WHOLE]);
            r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
            let now = out.lock().unwrap().clone();
            if let Some(l) = &last {
                let d: f32 = now.iter().zip(l).map(|(a, b)| (f32::from(*a) - f32::from(*b)).powi(2)).sum();
                steps.push((d / now.len() as f32).sqrt());
            }
            last = Some(now);
        }
        // Quanto um passo foge da média dos vizinhos.
        let jump = |k: &[f32]| (k[2] - (k[0] + k[1] + k[3] + k[4]) * 0.25).abs();
        let worst = steps.windows(5).skip(8).map(jump).fold(0.0, f32::max);
        println!("{mode:?}: maior salto {worst:.2}, maior passo {:.2}", steps.iter().skip(8).copied().fold(0.0, f32::max));
        if mode == BlurMode::Lean {
            assert!(worst < 0.6, "salto de {worst}");
        }
    }
}

#[test]
fn reaproveitado_sai_igual_ao_do_zero() {
    let Some((mut r, mut s, out)) = comum::screen(SIZE) else { return };
    r.set_blur_mode(BlurMode::Lean);
    let a = Rect::new(60.0, 40.0, 180.0, 120.0);
    let b = Rect::new(260.0, 90.0, 120.0, 90.0);
    for (i, blur) in [1.0f32, 2.4, 5.0, 12.0, 28.0, 50.0].into_iter().enumerate() {
        let frames: [(f32, &[Rect]); 6] = [(0.0, &[a]), (3.0, &[a]), (3.0, &[a, b]), (8.5, &[a, b]), (8.5, &[b]), (0.0, &[a, b])];
        for (j, (dx, plates)) in frames.into_iter().enumerate() {
            frame(&mut r, blur, dx, plates);
            r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
            let got = out.lock().unwrap().clone();
            let (mut r2, mut s2, out2) = comum::screen(SIZE).unwrap();
            r2.set_blur_mode(BlurMode::Lean);
            frame(&mut r2, blur, dx, plates);
            r2.present(&mut s2, [0.0, 0.0, 0.0, 1.0]);
            let want = out2.lock().unwrap();
            let diff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "força {i}, quadro {j}");
        }
    }
}

/// Vidro dentro de vidro: a mesma cara do clássico, com véu no painel e coisas passando atrás do botão.
#[test]
fn botao_de_vidro_borra_o_que_passa_atras() {
    let Some((mut r, mut s, out)) = comum::screen(SIZE) else { return };
    let plate = |blur| GlassLook { blur, saturation: 1.3, ..Default::default() };
    let mut shot = |mode, inner: f32, y: f32| {
        r.set_blur_mode(mode);
        r.begin(SIZE);
        scene(&mut r, 0.0);
        let mut p = r.front(1.0);
        let (panel, button) = (Rect::new(40.0, 20.0, 430.0, 280.0), Rect::new(130.0, 100.0, 240.0, 100.0));
        p.glass_plate(10, panel, 20.0, plate(20.0));
        p.rect(11, panel, 20.0, [0.05, 0.05, 0.1, 0.45]);
        p.stroke(12, panel, 20.0, 2.0, [1.0, 1.0, 1.0, 0.5]);
        p.rect(13, Rect::new(200.0, y, 90.0, 24.0), 6.0, [1.0; 4]);
        if inner > 0.0 {
            p.glass_plate(14, button, 14.0, plate(inner));
        }
        r.finish();
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        let img = out.lock().unwrap().clone();
        // Só o miolo do botão: na borda o novo desvia a luz de propósito.
        (135..165).flat_map(|y| (180..320).flat_map(move |x| (0..3).map(move |c| (y * 512 + x) * 4 + c))).map(|i| f32::from(img[i])).collect::<Vec<_>>()
    };
    let off = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / a.len() as f32).sqrt();
    for inner in [8.0, 16.0, 30.0] {
        for y in [30.0, 78.0, 120.0, 150.0] {
            let (old, new, none) = (shot(BlurMode::Classic, inner, y), shot(BlurMode::Lean, inner, y), shot(BlurMode::Lean, 0.0, y));
            println!("botão {inner}, faixa em {y}: diferença {:.1}, sem botão {:.1}", off(&old, &new), off(&old, &none));
            assert!(off(&old, &new) < 9.0);
        }
    }
}
