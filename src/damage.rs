//! O que mudou de um quadro para o outro, em px do alvo. Refazer só essa área dá a mesma imagem que
//! refazer tudo: fora dela, os mesmos desenhos caem nos mesmos pixels, na mesma ordem.

use crate::compositor::QuadInstance;

/// Retângulo em px inteiros: `[x0, y0, x1, y1)`.
pub(crate) type Area = [u32; 4];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum Damage {
    #[default]
    None,
    /// Limites em px, sem arredondar: `[x0, y0, x1, y1]`.
    Part([f32; 4]),
    All,
}

impl Damage {
    pub(crate) fn add(&mut self, other: Self) {
        *self = match (*self, other) {
            (Self::All, _) | (_, Self::All) => Self::All,
            (Self::None, d) | (d, Self::None) => d,
            (Self::Part(a), Self::Part(b)) => Self::Part([a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]),
        };
    }

    /// A área a refazer num alvo de `size`, ou `None` se é melhor refazer tudo. Cantos pares: as
    /// derivadas do shader saem de blocos de 2×2 px. Vazia se a mudança caiu fora do alvo.
    pub(crate) fn area(self, size: (u32, u32)) -> Option<Area> {
        let b = match self {
            Self::None => return Some([0; 4]),
            Self::All => return None,
            Self::Part(b) => b,
        };
        let down = |v: f32, max: u32| ((v.clamp(0.0, max as f32).floor() as u32).saturating_sub(1)) & !1;
        let up = |v: f32, max: u32| ((v.clamp(0.0, max as f32).ceil() as u32) + 1).next_multiple_of(2).min(max);
        let outside = b[2] <= 0.0 || b[3] <= 0.0 || b[0] >= size.0 as f32 || b[1] >= size.1 as f32;
        if outside {
            return Some([0; 4]);
        }
        let a = [down(b[0], size.0), down(b[1], size.1), up(b[2], size.0), up(b[3], size.1)];
        // Quase tudo mudou: o recorte não paga a conta.
        (pixels(a) * 10 < u64::from(size.0) * u64::from(size.1) * 8).then_some(a)
    }
}

pub(crate) fn pixels(a: Area) -> u64 {
    u64::from(a[2].saturating_sub(a[0])) * u64::from(a[3].saturating_sub(a[1]))
}

/// O menor retângulo com os dois. Um vazio não conta.
pub(crate) fn union(a: Area, b: Area) -> Area {
    match (pixels(a), pixels(b)) {
        (0, _) => b,
        (_, 0) => a,
        _ => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
    }
}

pub(crate) fn intersect(a: Area, b: Area) -> Area {
    let i = [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])];
    if i[0] < i[2] && i[1] < i[3] { i } else { [0; 4] }
}

/// Cresce até blocos de 2×2 px (ver [`Damage::area`]).
pub(crate) fn even(a: Area, size: (u32, u32)) -> Area {
    [a[0] & !1, a[1] & !1, a[2].next_multiple_of(2).min(size.0), a[3].next_multiple_of(2).min(size.1)]
}

/// A mesma área numa textura de tamanho `to`, com `reach` texels de folga além do arredondamento e
/// da borda que os shaders do blur não leem (`uv` preso entre 0,001 e 0,999).
pub(crate) fn scale_area(a: Area, from: (u32, u32), to: (u32, u32), reach: [u32; 2]) -> Area {
    let axis = |lo: u32, hi: u32, from: u32, to: u32, reach: u32| {
        let k = f64::from(to) / f64::from(from.max(1));
        let slack = reach + 3 + (f64::from(to) * 0.001).ceil() as u32;
        let lo = ((f64::from(lo) * k).floor() as u32).saturating_sub(slack);
        let hi = ((f64::from(hi) * k).ceil() as u32).saturating_add(slack).min(to);
        (lo.min(hi), hi)
    };
    let (x0, x1) = axis(a[0], a[2], from.0, to.0, reach[0]);
    let (y0, y1) = axis(a[1], a[3], from.1, to.1, reach[1]);
    [x0, y0, x1, y1]
}

/// Caixa na tela de um quad, com folga. Segue `vs_main` de `compositor2d.wgsl`.
pub(crate) fn quad_bounds(q: &QuadInstance) -> Damage {
    let [cx, cy, hx, hy] = q.center_half;
    let b = q.basis;
    let squeeze = |x: f32, y: f32| x.hypot(y).clamp(0.2, 1.0);
    let half = [hx + q.shape[2] / squeeze(b[0], b[1]), hy + q.shape[2] / squeeze(b[2], b[3])];
    let f16s = |v: u32| [f16_to_f32(v as u16), f16_to_f32((v >> 16) as u16)];
    let (kv, off) = (f16s(q.mode[2]), f16s(q.mode[3]));
    let pivot = [cx - (b[0] * off[0] + b[2] * off[1]), cy - (b[1] * off[0] + b[3] * off[1])];
    let mut out = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let p = [off[0] + half[0] * sx, off[1] + half[1] * sy];
        let w = 1.0 + kv[0] * p[0] + kv[1] * p[1];
        let at = [pivot[0] + (b[0] * p[0] + b[2] * p[1]) / w, pivot[1] + (b[1] * p[0] + b[3] * p[1]) / w];
        // Perto do olho (`w` preso em 0,05 no shader) ou número inválido: a caixa não vale.
        if !(w > 0.06 && at[0].is_finite() && at[1].is_finite()) {
            return Damage::All;
        }
        out = [out[0].min(at[0]), out[1].min(at[1]), out[2].max(at[0]), out[3].max(at[1])];
    }
    let c = q.clip;
    if c[2] >= 0.0 {
        out = [out[0].max(c[0] - c[2]), out[1].max(c[1] - c[3]), out[2].min(c[0] + c[2]), out[3].min(c[1] + c[3])];
        if out[0] > out[2] + 2.0 || out[1] > out[3] + 2.0 {
            return Damage::None;
        }
    }
    Damage::Part([out[0] - 1.0, out[1] - 1.0, out[2] + 1.0, out[3] + 1.0])
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exp, man) = (i32::from((h >> 10) & 0x1f), f32::from(h & 0x3ff));
    sign * match exp {
        0 => man * 2f32.powi(-24),
        0x1f => f32::INFINITY,
        _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_cobre_a_mudanca_em_blocos_pares() {
        let size = (1921, 1081);
        let a = Damage::Part([101.5, 33.2, 140.1, 60.0]).area(size).unwrap();
        assert!(a[0] <= 100 && a[1] <= 32 && a[2] >= 142 && a[3] >= 61);
        assert!(a[..3].iter().all(|v| v % 2 == 0));
        assert_eq!(Damage::Part([-50.0, 0.0, -10.0, 40.0]).area(size), Some([0; 4]));
        assert_eq!(Damage::Part([1900.0, 1000.0, 5000.0, 5000.0]).area(size).unwrap()[2..], [1921, 1081]);
        assert_eq!(Damage::Part([0.0, 0.0, 1900.0, 1060.0]).area(size), None);
        assert_eq!(Damage::All.area(size), None);
    }

    #[test]
    fn caixa_segue_a_rotacao_a_perspectiva_e_o_recorte() {
        let quad = QuadInstance::new([100.0, 100.0], [40.0, 10.0], [0.0, 1.0, -1.0, 0.0], 1.0);
        let Damage::Part(b) = quad_bounds(&quad) else { panic!() };
        assert!(b[0] <= 90.0 && b[2] >= 110.0 && b[0] > 80.0 && b[1] <= 60.0 && b[3] >= 140.0);
        let clipped = QuadInstance::new([100.0, 100.0], [40.0, 40.0], [1.0, 0.0, 0.0, 1.0], 1.0).clip([100.0, 100.0], [5.0, 5.0], 0.0);
        let Damage::Part(b) = quad_bounds(&clipped) else { panic!() };
        assert!(b[0] >= 90.0 && b[2] <= 110.0);
        // O lado que se aproxima do olho cresce.
        let tilted = QuadInstance::new([100.0, 100.0], [40.0, 40.0], [1.0, 0.0, 0.0, 1.0], 1.0).perspective([0.01, 0.0], [0.0, 0.0]);
        let Damage::Part(b) = quad_bounds(&tilted) else { panic!() };
        assert!(b[0] < 40.0 && b[2] < 135.0, "{b:?}");
        assert_eq!(quad_bounds(&tilted.perspective([0.03, 0.0], [0.0, 0.0])), Damage::All);
    }
}
