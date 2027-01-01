// Compositor 2D da Nivra.
//
// Um quad instanciado por elemento (triangle strip, 4 vértices, sem vertex buffer). Os dados de
// cada instância vêm de um storage buffer (`insts`), lido no vértice e no fragmento.
//
// - Forma: caixa com cantos arredondados por SDF (retângulo/círculo/pílula/linha) + borda interna.
// - Transformação: afim 2D (rotação + escala uniforme) aplicada no vértice; o SDF é avaliado no
//   espaço local (antes da transformação), então AA e bordas ficam nítidas em qualquer escala.
// - Preenchimento: sólido ou gradiente (linear/radial/sweep).
// - Textura: `TEXTURE` (imagem × tint) e `MASK` (preenchimento × alpha da textura: texto/ícones).
// - Máscara: clip retangular arredondado em espaço de tela (`clip`).
// - Sombra suave: SDF com transição larga (`SHADOW`).
//
// Saída: alpha PRÉ-MULTIPLICADO (blend states do compositor assumem isso). Tudo na codificação
// da tela (superfície não-sRGB): não há conversão de gama aqui.

struct Globals {
    viewport: vec2<f32>,
    _pad: vec2<f32>,
};

struct Inst {
    // xy = centro em px de tela, zw = meio tamanho local (px).
    center_half: vec4<f32>,
    // Colunas da matriz 2x2: (eixo X: xy) (eixo Y: zw).
    basis: vec4<f32>,
    // Cor de preenchimento / tint (alpha reto, já multiplicada pela opacidade).
    color: vec4<f32>,
    // Segunda cor do gradiente.
    color2: vec4<f32>,
    // Cor da borda (alpha reto).
    border: vec4<f32>,
    // u0 v0 u1 v1 (região da textura mapeada no quad).
    uv_rect: vec4<f32>,
    // Máscara: centro xy, meio tamanho zw (px de tela). zw < 0 = sem máscara.
    clip: vec4<f32>,
    // x = raio dos cantos, y = largura da borda, z = margem extra do quad (AA/sombra), w = raio do clip.
    shape: vec4<f32>,
    // xy = direção do gradiente (local), z = largura de AA (px locais), w = blur da sombra (px locais).
    extra: vec4<f32>,
    // x = tipo, y = gradiente (0 none, 1 linear, 2 radial, 3 sweep, 4 faixa de luz).
    mode: vec4<u32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

const KIND_SOLID: u32 = 0u;
const KIND_TEXTURE: u32 = 1u;
const KIND_MASK: u32 = 2u;
const KIND_SHADOW: u32 = 3u;
const KIND_OPAQUE: u32 = 4u;
const TAU: f32 = 6.28318530718;
const MIP_SHARPEN: f32 = 0.75;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) world: vec2<f32>,
    @location(2) @interpolate(flat) idx: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let inst = insts[ii];
    let corner = vec2<f32>(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
    let hs = inst.center_half.zw;
    let basis = mat2x2<f32>(inst.basis.xy, inst.basis.zw);
    // Num eixo comprimido 1 px de tela vale mais unidades locais: a margem cresce junto, senão a
    // metade de fora do antialias é cortada e a borda serrilha.
    let squeeze = clamp(vec2<f32>(length(basis[0]), length(basis[1])), vec2<f32>(0.2), vec2<f32>(1.0));
    let local = corner * (hs + vec2<f32>(inst.shape.z) / squeeze);
    // Perspectiva: `mode.z` = kv (2×f16), `mode.w` = off (2×f16). O ponto local p = off + local
    // (off = deslocamento deste quad até o pivô do card, na base do quad) fica a uma
    // profundidade relativa w = 1 + kv·p e é projetado em torno do pivô. Saindo com w no clip,
    // a GPU interpola `local` (SDF, UV) com correção de perspectiva: plano 3D de verdade.
    // Com mode.z = mode.w = 0 tudo isso vira a transformação afim de sempre.
    let kv = unpack2x16float(inst.mode.z);
    let off = unpack2x16float(inst.mode.w);
    let pl = off + local;
    let w = max(1.0 + dot(kv, pl), 0.05);
    let pivot = inst.center_half.xy - basis * off;
    let world = pivot + (basis * pl) / w;

    var out: VOut;
    out.pos = vec4<f32>(
        (world.x / g.viewport.x * 2.0 - 1.0) * w,
        (1.0 - world.y / g.viewport.y * 2.0) * w,
        0.0,
        w,
    );
    out.local = local;
    out.world = world;
    out.idx = ii;
    return out;
}

// Distância assinada até uma caixa de meio tamanho `b` com cantos de raio `r` (negativa dentro).
fn sd_round_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn gradient_t(inst: Inst, local: vec2<f32>) -> f32 {
    let hs = max(inst.center_half.zw, vec2<f32>(1e-4));
    let dir = inst.extra.xy;
    let kind = inst.mode.y;
    if (kind == 1u) {
        let ext = max(abs(dir.x) * hs.x + abs(dir.y) * hs.y, 1e-4);
        return dot(local, dir) / (2.0 * ext) + 0.5;
    }
    if (kind == 2u) {
        return length(local / hs);
    }
    if (kind == 4u) {
        // `uv_rect.xy` = começo da faixa, `dir` = vetor até o fim dela: 0 → 1 (meio) → 0.
        let along = dot(local - inst.uv_rect.xy, dir) / max(dot(dir, dir), 1e-4);
        return 1.0 - abs(2.0 * along - 1.0);
    }
    let a = atan2(local.y, local.x) - atan2(dir.y, dir.x);
    return fract(a / TAU + 1.0);
}

// Cobertura da borda para a cor `rgb`. A área do pixel é linear (caixa de 1 px), mas a mistura é
// feita na codificação da tela: um branco com 50 % de área sairia com ~22 % da luz e a curva clara
// sobre escuro apareceria em degraus. O expoente devolve essa luz só às cores claras.
fn edge_coverage(area: f32, rgb: vec3<f32>) -> f32 {
    // Quase todo pixel está inteiro dentro ou inteiro fora: aí a curva não muda nada e o `pow`
    // custaria caro numa GPU integrada.
    if (area >= 1.0) {
        return 1.0;
    }
    if (area <= 0.0) {
        return 0.0;
    }
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let gamma = 1.0 + 0.8 * smoothstep(0.45, 1.0, luma);
    return pow(max(area, 1e-6), 1.0 / gamma) * step(1e-6, area);
}

// Fração do pixel do lado de dentro do contorno a `d` px locais (`aa` = 1 px de tela).
fn inside_area(d: f32, aa: f32) -> f32 {
    return clamp(0.5 - d / aa, 0.0, 1.0);
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let local_dx = dpdx(in.local);
    let local_dy = dpdy(in.local);
    let inst = insts[in.idx];
    let hs = inst.center_half.zw;
    let radius = clamp(inst.shape.x, 0.0, min(hs.x, hs.y));
    let d = sd_round_box(in.local, hs, radius);
    // AA de 1 px de tela: num plano inclinado 1 px vale várias unidades locais, e a borda serrilha.
    let aa = max(max(inst.extra.z, 1e-5), length(vec2<f32>(dpdx(d), dpdy(d))));
    let kind = inst.mode.x;

    var out = vec4<f32>(0.0);

    if (kind == KIND_SHADOW) {
        let blur = max(inst.extra.w, aa);
        let cov = 1.0 - smoothstep(-blur, blur, d);
        out = vec4<f32>(inst.color.rgb * inst.color.a, inst.color.a) * cov;
    } else {
        var fill = inst.color;
        if (inst.mode.y != 0u) {
            fill = mix(inst.color, inst.color2, clamp(gradient_t(inst, in.local), 0.0, 1.0));
        }

        // Só quem mostra textura a lê: véus, gradientes e painéis cobrem a tela inteira e não
        // precisam gastar banda de memória. O tipo é por instância (fluxo não uniforme), então as
        // derivadas saem de `local` no começo e vão explícitas. Elas já trazem a perspectiva, e a
        // filtragem anisotrópica mantém nítida a imagem vista de lado; o fator < 1 compensa o
        // borrão do trilinear.
        var t = vec4<f32>(1.0);
        if (kind == KIND_TEXTURE || kind == KIND_OPAQUE || kind == KIND_MASK) {
            let uvn = in.local / (2.0 * max(hs, vec2<f32>(1e-4))) + vec2<f32>(0.5);
            let uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, uvn);
            let to_uv = (inst.uv_rect.zw - inst.uv_rect.xy) / (2.0 * max(hs, vec2<f32>(1e-4))) * MIP_SHARPEN;
            t = textureSampleGrad(tex, samp, uv, local_dx * to_uv, local_dy * to_uv);
        }

        var rgba: vec4<f32>;
        if (kind == KIND_TEXTURE) {
            // Textura pré-multiplicada × tint (rgb) × opacidade (a).
            rgba = t * vec4<f32>(inst.color.rgb, 1.0) * inst.color.a;
        } else if (kind == KIND_OPAQUE) {
            // Vídeo: alpha da textura não é garantido → força a = 1 (rgb já na codificação da tela).
            rgba = vec4<f32>(t.rgb * inst.color.rgb, 1.0) * inst.color.a;
        } else if (kind == KIND_MASK) {
            // Preenchimento (sólido/gradiente) recortado pelo alpha da textura.
            rgba = vec4<f32>(fill.rgb * fill.a, fill.a) * t.a;
        } else {
            rgba = vec4<f32>(fill.rgb * fill.a, fill.a);
        }

        // Borda interna: faixa de largura `bw` junto ao contorno, por cima do preenchimento.
        let bw = inst.shape.y;
        // Cor que aparece no contorno (decide a correção da cobertura). Imagens e texto ficam
        // com a área pura: a cor deles não é a do quad.
        var edge = select(vec3<f32>(0.0), fill.rgb, kind == KIND_SOLID);
        if (bw > 0.0) {
            edge = inst.border.rgb;
            let bmask = edge_coverage(1.0 - inside_area(d + bw, aa), inst.border.rgb);
            let bc = inst.border;
            let bp = vec4<f32>(bc.rgb * bc.a, bc.a);
            rgba = rgba * (1.0 - bmask * bc.a) + bp * bmask;
        }

        out = rgba * edge_coverage(inside_area(d, aa), edge);
    }

    // Máscara retangular arredondada em espaço de tela (AA de 1 px).
    if (inst.clip.z >= 0.0) {
        let cd = sd_round_box(in.world - inst.clip.xy, inst.clip.zw, inst.shape.w);
        out = out * inside_area(cd, 1.0);
    }

    return out;
}

// Cópia da cena pronta para a tela, 1:1 e opaca: um texel por pixel, sem forma, filtro nem mistura.
@fragment
fn fs_copy(in: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(tex, vec2<i32>(in.pos.xy), 0).rgb, 1.0);
}

// Apaga a área recortada: a cor é a constante da mistura.
@vertex
fn vs_erase(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((vi << 1u) & 2u) * 2.0 - 1.0, f32(vi & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_erase() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
