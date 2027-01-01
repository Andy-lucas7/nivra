// Desfoque leve (glass/lean.rs). Cada leitura bilinear traz a média ponderada de 2×2 texels: com as
// distâncias certas, 4 leituras valem um filtro de 4×4 texels, 9 um de 6×6 e 16 um de 8×8.

struct Params {
    a: vec4<f32>,
    b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_smp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, 1.0 - y);
    return out;
}

fn tap(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(src_tex, src_smp, uv, 0.0);
}

// Em todos: b.w = 1 força o alpha (fundo opaco).
fn done(c: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(c.rgb, max(c.a, p.b.w));
}

// Quatro cantos em ±a.xy. A 0,75 texel reduz à metade com o filtro [1 3 3 1]; a t ≤ 0,5 alisa no lugar.
@fragment
fn fs_four(in: VOut) -> @location(0) vec4<f32> {
    let h = p.a.xy;
    let c = tap(in.uv - h) + tap(in.uv + h) + tap(in.uv + vec2<f32>(h.x, -h.y)) + tap(in.uv + vec2<f32>(-h.x, h.y));
    return done(c * 0.25);
}

// 3×3 leituras em 0 e ±a.xy; b.x = peso do meio de cada eixo.
@fragment
fn fs_nine(in: VOut) -> @location(0) vec4<f32> {
    let h = p.a.xy;
    let c = p.b.x;
    let w = (1.0 - c) * 0.5;
    let cross = tap(in.uv - vec2<f32>(h.x, 0.0)) + tap(in.uv + vec2<f32>(h.x, 0.0))
        + tap(in.uv - vec2<f32>(0.0, h.y)) + tap(in.uv + vec2<f32>(0.0, h.y));
    let corner = tap(in.uv - h) + tap(in.uv + h) + tap(in.uv + vec2<f32>(h.x, -h.y)) + tap(in.uv + vec2<f32>(-h.x, h.y));
    return done(tap(in.uv) * (c * c) + cross * (c * w) + corner * (w * w));
}

// Reduz a um quarto com [1 3 5 7 7 5 3 1] em cada eixo. a.xy = 1 texel da fonte.
@fragment
fn fs_sixteen(in: VOut) -> @location(0) vec4<f32> {
    var c = vec4<f32>(0.0);
    for (var i = 0u; i < 16u; i++) {
        let s = vec2<f32>(f32(i & 1u), f32((i >> 1u) & 1u)) * 2.0 - 1.0;
        let far = vec2<f32>(f32((i >> 2u) & 1u), f32(i >> 3u));
        let w = mix(vec2<f32>(0.375), vec2<f32>(0.125), far);
        c += tap(in.uv + s * mix(vec2<f32>(0.9166667), vec2<f32>(2.75), far) * p.a.xy) * (w.x * w.y);
    }
    return done(c);
}

// Gaussiana de 9 texels num eixo: a = passo.xy e distâncias dos dois pares; b.xyz = pesos.
@fragment
fn fs_line(in: VOut) -> @location(0) vec4<f32> {
    let near = p.a.xy * p.a.z;
    let far = p.a.xy * p.a.w;
    return done(tap(in.uv) * p.b.x + (tap(in.uv - near) + tap(in.uv + near)) * p.b.y + (tap(in.uv - far) + tap(in.uv + far)) * p.b.z);
}

// Ampliação por B-spline cúbica: contínua até a segunda derivada, sem quadriculado. a.xy = tamanho da fonte.
@fragment
fn fs_up(in: VOut) -> @location(0) vec4<f32> {
    let q = in.uv * p.a.xy - 0.5;
    let f = fract(q);
    let i = q - f + 0.5;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = 1.0 - g0;
    let lo = (i - 1.0 + w1 / g0) / p.a.xy;
    let hi = (i + 1.0 + w3 / g1) / p.a.xy;
    return done((tap(lo) * g0.x + tap(vec2<f32>(hi.x, lo.y)) * g1.x) * g0.y + (tap(vec2<f32>(lo.x, hi.y)) * g0.x + tap(hi) * g1.x) * g1.y);
}
