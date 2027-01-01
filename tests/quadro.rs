//! O quadro reaproveitado (cena guardada, blur em cache) tem de sair igual ao mesmo quadro feito
//! do zero por um renderizador novo.

mod comum;

use std::path::PathBuf;

use nivra::{Font, GlassLook, Rect, Renderer};

const SIZE: (u32, u32) = (640, 360);
const FONT: Font = Font::new("DejaVu Sans", 22.0, 700);

/// Uma situação da tela: tudo o que muda entre os quadros do teste.
#[derive(Clone, Copy, Debug)]
struct Frame {
    /// Arte do fundo (cada uma de um tamanho, nenhuma do tamanho da tela).
    art: usize,
    /// Arte anterior ainda sumindo.
    fading: Option<usize>,
    card_x: f32,
    label: &'static str,
    /// Cor de um botão da frente.
    button: f32,
    /// Painéis de vidro na frente, um dentro do outro, e vidro solto depois deles.
    nested: bool,
}

const BASE: Frame = Frame { art: 0, fading: None, card_x: 40.0, label: "Um", button: 0.2, nested: false };

fn arts() -> Vec<PathBuf> {
    let dir = std::env::temp_dir().join("nivra-teste-quadro");
    std::fs::create_dir_all(&dir).unwrap();
    [(700u32, 230u32), (420, 420), (333, 500)]
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| {
            let path = dir.join(format!("arte{i}.png"));
            let i = i as u32;
            let img = image::RgbImage::from_fn(w, h, |x, y| {
                let on = ((x / 40 + y / 40 + i) % 2) as u8;
                image::Rgb([on * 200 + 20, (x * 255 / w) as u8, (y * 255 / h) as u8])
            });
            // Os testes rodam juntos: grava ao lado e troca de uma vez.
            let part = dir.join(format!("arte{i}.{:?}.png", std::thread::current().id()));
            img.save(&part).unwrap();
            std::fs::rename(&part, &path).unwrap();
            path
        })
        .collect()
}

fn draw(r: &mut Renderer, arts: &[PathBuf], f: Frame) {
    let (w, h) = (SIZE.0 as f32, SIZE.1 as f32);
    let full = Rect::new(-20.0, -20.0, w + 40.0, h + 40.0);
    r.begin(SIZE);
    let mut p = r.back(1.0);
    if let Some(a) = f.fading {
        p.backdrop = p.image_backdrop(&arts[a]);
        p.glass_plate(1, full, 0.0, GlassLook { blur: 26.0, opacity: 0.6, ..Default::default() });
    }
    p.backdrop = p.image_backdrop(&arts[f.art]);
    p.glass_plate(2, full, 0.0, GlassLook { blur: 26.0, opacity: 0.8, ..Default::default() });
    p.image_cover(5, &arts[1], Rect::new(f.card_x, 60.0, 150.0, 200.0), 16.0, [1.0; 4]);
    p.text(6, "cena", f.label, FONT, [f.card_x, 270.0], [1.0; 4]);

    let mut p = r.front(1.0);
    p.glass_plate(10, Rect::new(30.0, 16.0, 260.0, 40.0), 20.0, GlassLook { blur: 12.0, ..Default::default() });
    p.rect(11, Rect::new(300.0, 16.0, 60.0, 40.0), 20.0, [f.button, 0.4, 0.9, 1.0]);
    p.text(12, "frente", "Biblioteca", FONT, [44.0, 22.0], [1.0; 4]);
    if f.nested {
        let panel = Rect::new(330.0, 70.0, 290.0, 270.0);
        p.glass_plate(20, panel, 24.0, GlassLook { blur: 30.0, veil: 0.2, ..Default::default() });
        p.rect(21, Rect::new(350.0, 90.0, 120.0, 90.0), 10.0, [1.0, 0.5, 0.1, 1.0]);
        for (i, blur) in [3.0, 6.0, 14.0, 22.0].into_iter().enumerate() {
            let r = Rect::new(345.0 + i as f32 * 66.0, 110.0, 60.0, 80.0);
            p.glass_plate(22, r, 12.0, GlassLook { blur, ..Default::default() });
        }
        p.glass_plate(24, Rect::new(350.0, 125.0, 40.0, 40.0), 8.0, GlassLook { blur: 5.0, ..Default::default() });
        // Por cima de tudo, mas sobre a cena: o blur dela não pode ter sido trocado no caminho.
        for (i, blur) in [8.0, 18.0, 40.0].into_iter().enumerate() {
            let r = Rect::new(30.0 + i as f32 * 90.0, 290.0, 80.0, 50.0);
            p.glass_plate(30, r, 14.0, GlassLook { blur, ..Default::default() });
        }
    }
    r.finish();
}

/// Um renderizador novo com a fonte do teste, quando ela existe na máquina.
fn screen() -> Option<(Renderer, nivra::gpu::WindowSurface, comum::Pixels)> {
    let mut t = comum::screen(SIZE)?;
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:\\Windows\\Fonts\\segoeuib.ttf"] {
        t.0.text.register_font_file(std::path::Path::new(f));
    }
    Some(t)
}

/// Desenha `f` até as imagens terminarem de carregar.
fn show(r: &mut Renderer, s: &mut nivra::gpu::WindowSurface, arts: &[PathBuf], f: Frame) {
    // Todas inteiras antes do primeiro quadro: senão a redução usada depende de qual pedido a thread de
    // decodificação pegou primeiro, e uma redução e o mip da imagem inteira diferem em alguns níveis.
    loop {
        r.begin(SIZE);
        let mut p = r.back(1.0);
        let whole = arts.iter().filter(|a| p.image(a).is_some_and(|e| e.tex == (e.w, e.h))).count();
        r.finish();
        r.present(s, [0.0, 0.0, 0.0, 1.0]);
        if whole == arts.len() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    loop {
        draw(r, arts, f);
        r.present(s, [0.0, 0.0, 0.0, 1.0]);
        let mut p = r.back(1.0);
        if arts.iter().all(|a| p.image(a).is_some()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    draw(r, arts, f);
    r.present(s, [0.0, 0.0, 0.0, 1.0]);
}

fn sequence() -> Vec<(&'static str, Frame)> {
    let nested = Frame { nested: true, ..BASE };
    vec![
        ("inicio", BASE),
        ("igual", BASE),
        ("so_a_frente", Frame { button: 0.9, ..BASE }),
        ("cena_anda", Frame { card_x: 60.5, ..BASE }),
        ("texto_da_cena", Frame { label: "Dois", ..BASE }),
        ("texto_mesmo_tamanho", Frame { label: "Doiz", ..BASE }),
        ("trocando_arte", Frame { art: 2, fading: Some(0), ..BASE }),
        ("arte_nova", Frame { art: 2, ..BASE }),
        ("aninhado", nested),
        ("aninhado_igual", nested),
        ("aninhado_frente", Frame { button: 0.7, ..nested }),
        ("volta", BASE),
    ]
}

#[test]
fn quadro_reaproveitado_igual_ao_feito_do_zero() {
    let arts = arts();
    let Some((mut r, mut s, out)) = screen() else { return };
    let dump = std::env::var_os("NIVRA_DUMP").map(PathBuf::from);
    for (name, f) in sequence() {
        show(&mut r, &mut s, &arts, f);
        let reused = out.lock().unwrap().clone();
        let (mut r2, mut s2, out2) = screen().unwrap();
        show(&mut r2, &mut s2, &arts, f);
        let fresh = out2.lock().unwrap().clone();
        if let Some(d) = &dump {
            let _ = std::fs::write(d.join(format!("{name}.reuso.bgra")), &reused);
            let _ = std::fs::write(d.join(format!("{name}.novo.bgra")), &fresh);
        }
        let worst = reused.iter().zip(&fresh).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        eprintln!("{name}: maior diferença {worst}");
        if dump.is_none() {
            assert!(worst <= 1, "{name}: o quadro reaproveitado saiu diferente ({worst})");
        }
    }
}

#[test]
fn quadro_parado_nao_refaz_blur() {
    let arts = arts();
    let Some((mut r, mut s, _)) = screen() else { return };
    let nested = Frame { nested: true, ..BASE };
    for f in [BASE, nested] {
        show(&mut r, &mut s, &arts, f);
        let before = r.glass_stats().blur_passes;
        draw(&mut r, &arts, f);
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        let passes = r.glass_stats().blur_passes - before;
        assert_eq!(passes, 0, "quadro igual ao anterior");
    }
    // Mudou a frente, debaixo do vidro de dentro ou não: o blur dele é refeito.
    let before = r.glass_stats().blur_passes;
    draw(&mut r, &arts, Frame { button: 0.9, ..nested });
    r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
    assert!(r.glass_stats().blur_passes > before, "a frente mudou e o blur de dentro ficou velho");
}

#[test]
fn volta_igual_depois_de_soltar_a_memoria() {
    let arts = arts();
    let Some((mut r, mut s, out)) = screen() else { return };
    let f = Frame { nested: true, ..BASE };
    show(&mut r, &mut s, &arts, f);
    let before = out.lock().unwrap().clone();
    r.release_memory();
    show(&mut r, &mut s, &arts, f);
    assert!(before == *out.lock().unwrap(), "o quadro mudou depois de soltar a memória");
}

#[test]
fn texturas_do_vidro_aninhado_saem_e_voltam() {
    let arts = arts();
    let Some((mut r, mut s, out)) = screen() else { return };
    let f = Frame { nested: true, ..BASE };
    show(&mut r, &mut s, &arts, f);
    let before = out.lock().unwrap().clone();
    for _ in 0..620 {
        draw(&mut r, &arts, BASE);
    }
    show(&mut r, &mut s, &arts, f);
    assert!(before == *out.lock().unwrap());
}

/// Guardar só a redução que cabe no tamanho em que a imagem aparece não pode mudar o que se vê.
#[test]
fn imagem_reduzida_igual_a_inteira() {
    let path = std::env::temp_dir().join(format!("nivra-teste-reducao-{}.png", std::process::id()));
    image::RgbaImage::from_fn(2400, 800, |x, y| {
        let (u, v) = (x as f32 / 2400.0, y as f32 / 800.0);
        let wave = |f: f32| ((u * f).sin() * (v * f * 0.7).cos() * 0.5 + 0.5) * 235.0;
        let ring = (((u - 0.5).hypot((v - 0.5) * 0.33) * 90.0) as u32).is_multiple_of(2);
        image::Rgba([wave(40.0) as u8, wave(95.0) as u8, if ring { 230 } else { 40 }, 255])
    })
    .save(&path)
    .unwrap();
    let draw = |r: &mut Renderer, whole: bool| {
        r.begin(SIZE);
        let mut p = r.back(1.0);
        let ready = !whole || p.image(&path).is_some();
        p.backdrop = p.image_backdrop(&path);
        p.glass_plate(1, Rect::new(0.0, 0.0, 640.0, 360.0), 0.0, GlassLook { blur: 26.0, ..Default::default() });
        let mut all = ready & p.backdrop.is_some();
        all &= p.image_cover(5, &path, Rect::new(20.0, 20.0, 80.0, 120.0), 8.0, [1.0; 4]);
        all &= p.image_contain(5, &path, Rect::new(120.0, 20.0, 300.0, 200.0), [0.5, 0.5], [1.0; 4]).is_some();
        // De lado, como a lombada e a frente das caixas.
        all &= p.image_cover_xf(5, &path, [500.0, 180.0], [24.0, 60.0], [0.35, 0.05, 0.0, 1.0], 4.0, [1.0; 4]);
        all &= p.image_cover_xf(5, &path, [250.0, 280.0], [75.0, 15.0], [0.0, 1.0, -1.0, 0.0], 4.0, [1.0; 4]);
        r.finish();
        all
    };
    let mut frames = Vec::new();
    for whole in [true, false] {
        let Some((mut r, mut s, out)) = screen() else { return };
        while !draw(&mut r, whole) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        draw(&mut r, whole);
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        frames.push((out.lock().unwrap().clone(), r.images.bytes()));
        if let Some(d) = std::env::var_os("NIVRA_DUMP") {
            let _ = std::fs::write(PathBuf::from(d).join(format!("reducao_{whole}.bgra")), &frames.last().unwrap().0);
        }
    }
    let _ = std::fs::remove_file(&path);
    let [(whole, a), (small, b)] = &frames[..] else { unreachable!() };
    let off: Vec<u8> = whole.iter().zip(small).map(|(x, y)| x.abs_diff(*y)).collect();
    let mean = off.iter().map(|d| f64::from(*d)).sum::<f64>() / off.len() as f64;
    let worst = off.iter().max().unwrap();
    assert!(whole.chunks(4).any(|p| p[0] > 200), "nada foi desenhado");
    eprintln!("reduzida: maior diferença {worst}, média {mean:.3}, {a} → {b} bytes");
    assert!(b * 3 < *a, "a redução não poupou memória");
    assert!(*worst <= 10 && mean < 0.3, "a redução mudou a imagem");
}

/// O reflexo clareia só a faixa por onde passa, some fora do card e anda da esquerda para a direita.
#[test]
fn reflexo_atravessa_o_card() {
    let Some((mut r, mut s, out)) = screen() else { return };
    let mut row = |t: f32| -> Vec<u8> {
        r.begin(SIZE);
        r.back(1.0).sheen(5, Rect::new(100.0, 100.0, 400.0, 100.0), 12.0, t, [1.0, 1.0, 1.0, 0.5]);
        r.finish();
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        let px = out.lock().unwrap();
        (0..SIZE.0 as usize).map(|x| px[(150 * SIZE.0 as usize + x) * 4]).collect()
    };
    let peak = |row: &[u8]| (0..row.len()).max_by_key(|&x| row[x]).unwrap();
    let (a, b) = (row(0.35), row(0.65));
    assert!(peak(&a) + 100 < peak(&b), "{} → {}", peak(&a), peak(&b));
    let top = a[peak(&a)];
    assert!((120..=135).contains(&top), "meio da faixa: {top}");
    assert!(a[..99].iter().chain(&a[501..]).all(|&v| v == 0), "vazou do card");
    assert!(row(0.0).iter().chain(&row(1.0)).all(|&v| v < 8), "começa e termina fora do card");
}

/// O vidro sobre uma arte larga (fundo da biblioteca) sai igual com a arte reduzida. As medidas são
/// as de 1080p divididas por três: desfoque de 28 px e arte de 1920×620.
#[test]
fn fundo_reduzido_igual_ao_inteiro() {
    let path = std::env::temp_dir().join(format!("nivra-teste-fundo-{}.png", std::process::id()));
    image::RgbImage::from_fn(640, 207, |x, y| {
        let (u, v) = (x as f32 / 640.0, y as f32 / 207.0);
        let edge = if (u * 7.0 + v * 2.0) as u32 % 2 == 0 { 210.0 } else { 30.0 };
        let detail = if (x / 2 + y / 2) % 2 == 0 { 25.0 } else { 0.0 };
        image::Rgb([(edge + detail) as u8, (v * 220.0 + detail) as u8, (u * 220.0) as u8])
    })
    .save(&path)
    .unwrap();
    let mut frames = Vec::new();
    for whole in [true, false] {
        let Some((mut r, mut s, out)) = screen() else { return };
        loop {
            r.begin(SIZE);
            let mut p = r.back(1.0);
            let ready = !whole || p.image(&path).is_some();
            p.backdrop = p.image_backdrop(&path);
            let done = ready && p.backdrop.is_some();
            p.glass_plate(1, Rect::new(0.0, 0.0, 640.0, 360.0), 0.0, GlassLook { blur: 28.0 / 3.0, ..Default::default() });
            r.finish();
            r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
            if done {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        frames.push((out.lock().unwrap().clone(), r.images.bytes()));
    }
    let _ = std::fs::remove_file(&path);
    let [(a, big), (b, small)] = &frames[..] else { unreachable!() };
    let off: Vec<u8> = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).collect();
    let mean = off.iter().map(|d| f64::from(*d)).sum::<f64>() / off.len() as f64;
    let worst = off.iter().max().unwrap();
    eprintln!("fundo reduzido: maior diferença {worst}, média {mean:.3}, {big} → {small} bytes");
    assert!(a.chunks(4).any(|p| p[2] > 120), "nada foi desenhado");
    assert!(small * 3 < *big, "a redução não poupou memória");
    assert!(*worst <= 10 && mean < 0.3, "a redução mudou o fundo");
}

/// Pixels trocados no lugar aparecem no quadro seguinte, mesmo com a cena guardada.
#[test]
fn textura_trocada_no_lugar_aparece() {
    let Some((mut r, mut s, out)) = screen() else { return };
    let pixels = |v: u8| [v, v, v, 255].repeat(16);
    let (device, queue) = (r.gpu.device().clone(), r.gpu.queue().clone());
    let up = r.compositor.uploader(&device);
    // As cópias são feitas em outra thread, como no uso real.
    let staged = |v: u8| std::thread::scope(|s| s.spawn(|| up.pixels(4, 4, &pixels(v)).unwrap()).join().unwrap());
    let mut slot = None;
    r.compositor.put_pixels(&device, &queue, &mut slot, &staged(40));
    let id = slot.unwrap();
    let mut middle = |r: &mut Renderer| {
        r.begin(SIZE);
        r.back(1.0).texture(1, id, nivra::Rect::new(0.0, 0.0, SIZE.0 as f32, SIZE.1 as f32), [0.0, 0.0, 1.0, 1.0], 0.0, [1.0; 4]);
        r.finish();
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        let px = out.lock().unwrap();
        px[px.len() / 2 + SIZE.0 as usize * 2]
    };
    assert_eq!((middle(&mut r), middle(&mut r)), (40, 40));
    r.compositor.put_pixels(&device, &queue, &mut slot, &staged(200));
    assert_eq!(slot, Some(id));
    assert_eq!(middle(&mut r), 200);
    // De outro tamanho, a textura é refeita.
    r.compositor.put_pixels(&device, &queue, &mut slot, &up.pixels(2, 8, &pixels(9)).unwrap());
    assert!(slot.is_some());
    assert!(up.pixels(3, 4, &pixels(9)).is_none());
}

/// Com orçamento, uma tela cheia de textos novos sai em vários quadros e termina igual.
#[test]
fn letras_divididas_terminam_iguais() {
    let Some((mut whole, mut sa, pa)) = screen() else { return };
    let Some((mut parts, mut sb, pb)) = screen() else { return };
    parts.warm();
    parts.text.set_budget(Some(std::time::Duration::ZERO));
    let page = |r: &mut Renderer, s: &mut nivra::gpu::WindowSurface| {
        r.begin(SIZE);
        let mut p = r.front(1.0);
        for i in 0..14 {
            let (x, y) = ((i % 2) as f32 * 310.0 + 10.0, (i / 2) as f32 * 48.0 + 8.0);
            p.text(3, &format!("linha{i}"), &format!("Linha número {i} da lista"), FONT, [x, y], [1.0; 4]);
        }
        r.finish();
        r.present(s, [0.0, 0.0, 0.0, 1.0]);
    };
    page(&mut whole, &mut sa);
    assert!(!whole.text.has_pending());
    let mut frames = 1;
    page(&mut parts, &mut sb);
    assert!(parts.text.has_pending(), "não dividiu");
    while parts.text.has_pending() {
        page(&mut parts, &mut sb);
        frames += 1;
        assert!(frames < 20, "não termina");
    }
    assert!(*pa.lock().unwrap() == *pb.lock().unwrap(), "quadro dividido saiu diferente");
}

/// A imagem assada por uma thread aparece com o desenho da receita sobre a fonte dela.
#[test]
fn imagem_assada_aparece() {
    use nivra::bake::{baked_path, BakeRun, Recipe, RecipeSource, SourceImage};
    struct Dim;
    impl Recipe for Dim {
        fn source(&self, args: &str) -> Option<RecipeSource> {
            Some(RecipeSource { path: args.into(), need: nivra::Need::Full, required: true })
        }
        fn draw(&mut self, run: &mut BakeRun<'_>, _: &str, source: Option<&SourceImage>) -> Option<(wgpu::TextureView, (u32, u32))> {
            Some((run.copy(&source?.view, [0.0, 0.0, 1.0, 1.0], 0.5, (8, 8)), (8, 8)))
        }
    }
    let Some((mut r, mut s, out)) = screen() else { return };
    let art = std::env::temp_dir().join(format!("nivra-assada-{}.png", std::process::id()));
    image::RgbaImage::from_pixel(16, 16, image::Rgba([200, 100, 40, 255])).save(&art).unwrap();
    r.images.register_recipe("meia", Box::new(Dim));
    let path = baked_path("meia", &art.display().to_string());
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        r.begin(SIZE);
        let img = r.back(1.0).image_for(&path, nivra::Need::Full);
        if let Some(img) = img {
            r.back(1.0).texture(1, img.id, nivra::Rect::new(0.0, 0.0, SIZE.0 as f32, SIZE.1 as f32), [0.0, 0.0, 1.0, 1.0], 0.0, [1.0; 4]);
        }
        r.finish();
        r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);
        if img.is_some() {
            break;
        }
        assert!(std::time::Instant::now() < until, "a imagem assada não chegou");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let _ = std::fs::remove_file(&art);
    let px = out.lock().unwrap();
    let at = px.len() / 2 + SIZE.0 as usize * 2;
    for (got, want) in px[at..at + 3].iter().zip([20u8, 50, 100]) {
        assert!(got.abs_diff(want) <= 1, "{:?}", &px[at..at + 4]);
    }
}

#[test]
fn imagem_fora_da_tela_sai_e_a_da_tela_fica() {
    let Some((mut r, mut surface, _)) = comum::screen((64, 64)) else { return };
    let dir = std::env::temp_dir().join(format!("nivra-solta-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<_> = (0..5u8)
        .map(|i| {
            let f = dir.join(format!("{i}.png"));
            image::RgbaImage::from_pixel(64, 64, image::Rgba([i * 40, 0, 0, 255])).save(&f).unwrap();
            f
        })
        .collect();
    let mut frame = |r: &mut nivra::Renderer, show: &[std::path::PathBuf]| {
        r.begin((64, 64));
        let ready = show.iter().filter(|f| r.back(1.0).image(f).is_some()).count();
        r.finish();
        r.present(&mut surface, [0.0; 4]);
        ready
    };
    let t = std::time::Instant::now();
    while frame(&mut r, &files) < files.len() {
        assert!(t.elapsed().as_secs() < 20, "imagens não carregaram");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let all = r.images.bytes();
    let began = std::time::Instant::now();
    assert_eq!(frame(&mut r, &files[..1]), 1);
    while r.images.release_unused(began, 0, &mut r.compositor) {}
    assert_eq!(r.images.bytes(), all / 5, "só a da tela fica");
    assert_eq!(frame(&mut r, &files[..1]), 1, "a da tela não precisa carregar de novo");
    std::fs::remove_dir_all(&dir).unwrap();
}
