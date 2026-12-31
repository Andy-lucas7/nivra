//! A borda que cai no meio de um pixel: clara sobre escuro recebe a correção de luz; escura sobre
//! claro fica com a área pura.

mod comum;

use nivra::Rect;

#[test]
fn borda_em_meio_pixel() {
    let size = (64u32, 64u32);
    let Some((mut r, mut s, out)) = comum::screen(size) else { return };
    r.begin(size);
    let mut p = r.back(1.0);
    p.rect(1, Rect::new(0.0, 0.0, 64.0, 32.0), 0.0, [0.0, 0.0, 0.0, 1.0]);
    p.rect(1, Rect::new(0.0, 32.0, 64.0, 32.0), 0.0, [1.0; 4]);
    p.rect(2, Rect::new(10.5, 8.0, 30.0, 16.0), 0.0, [1.0; 4]);
    p.rect(2, Rect::new(10.5, 40.0, 30.0, 16.0), 0.0, [0.0, 0.0, 0.0, 1.0]);
    r.finish();
    r.present(&mut s, [0.0, 0.0, 0.0, 1.0]);

    let out = out.lock().unwrap();
    let at = |x: usize, y: usize| i32::from(out[(y * 64 + x) * 4]);
    // 0,5^(1/1,8) = 0,68.
    assert!((at(10, 16) - 174).abs() <= 3, "claro sobre escuro: {}", at(10, 16));
    assert!((at(10, 48) - 128).abs() <= 3, "escuro sobre claro: {}", at(10, 48));
    assert_eq!((at(9, 16), at(11, 16)), (0, 255));
}
