# Nivra

**Uma lib em Rust para desenhar interfaces bonitas e leves no Windows.** Formas, texto, imagens e vidro com desfoque de verdade, tudo feito pela placa de vídeo.

![Um cartão de vidro sobre um fundo colorido, feito com a Nivra](docs/ola.png)

É ela que desenha o [PrismHub](https://github.com/Andy-lucas7/PrismHub).

## O que dá para fazer

- **Formas**: retângulos com cantos lisos, contornos, gradientes e sombras suaves.
- **Texto**: qualquer fonte instalada no Windows, ou uma que você leve junto com o app.
- **Imagens**: PNG, JPEG e WebP, carregadas sem travar a tela.
- **Vidro**: o painel borra o que está atrás dele, até quando o que está atrás é outro vidro.
- **Giro e perspectiva**: cartões que giram em 3D, com a imagem e o texto juntos.

A Nivra só desenha. Janela, mouse, teclado e botões ficam por conta do seu app ou de outra lib, como o [winit](https://crates.io/crates/winit).

## Comece aqui

Você precisa do Windows 10 ou 11, de uma placa de vídeo com DirectX 12 e do [Rust](https://rustup.rs).

Para ver a imagem acima funcionando:

```
git clone https://github.com/Andy-lucas7/nivra
cd nivra
cargo run --example ola
```

Para usar no seu projeto, coloque no `Cargo.toml`:

```toml
[dependencies]
nivra = { git = "https://github.com/Andy-lucas7/nivra", tag = "v0.1.0" }
```

O arquivo [`examples/ola.rs`](examples/ola.rs) é um app completo. Copie e vá mudando.

## Como um quadro é feito

Pense em um teatro com dois palcos. O **de trás** é a cena: o fundo, as imagens. O **da frente** é o que fica por cima: painéis, menus, texto. O vidro da frente borra a cena.

```rust
r.begin(janela.size());

let mut p = r.back(1.0);      // desenha atrás
// ...
let mut p = r.front(1.0);     // desenha na frente
// ...

r.finish();
r.present(&mut janela, [0.0, 0.0, 0.0, 1.0]);
```

O `p` é o pincel. Quase tudo o que você desenha com ele segue a mesma ordem: a camada, o lugar e o estilo.

- **Camada**: um número. O maior fica por cima.
- **Lugar**: `Rect::new(x, y, largura, altura)`, a partir do canto de cima à esquerda.
- **Cor**: `[vermelho, verde, azul, opacidade]`, de `0.0` a `1.0`.

O `1.0` em `r.front(1.0)` é a escala. Com `2.0`, tudo sai com o dobro do tamanho, sem mudar mais nada no código.

## Receitas

**Um botão**

```rust
let botao = Rect::new(40.0, 40.0, 160.0, 48.0);
p.rect(1, botao, 24.0, [1.0, 1.0, 1.0, 1.0]);
p.text_centered(2, "botao", "Jogar", Font::new("Segoe UI", 18.0, 600), botao.center(), [0.0, 0.0, 0.0, 1.0]);
```

O `"botao"` é o nome desse texto. Dê um nome diferente para cada texto da tela: é assim que a Nivra guarda o que já desenhou e não refaz à toa.

**Um painel de vidro**

```rust
let painel = Rect::new(40.0, 120.0, 400.0, 220.0);
p.glass_plate(1, painel, 28.0, GlassLook { blur: 28.0, veil: 0.4, tint: [0.1, 0.1, 0.13], ..Default::default() });
```

`blur` é o quanto borra. `veil` é o quanto a cor de `tint` cobre: `0.0` é transparente, `1.0` é sólido.

**Uma imagem**

```rust
let pronta = p.image_cover(1, Path::new("capa.png"), Rect::new(40.0, 40.0, 300.0, 450.0), 16.0, [1.0; 4]);
```

Ela preenche o espaço sem esticar. Enquanto carrega, a resposta é `false`, e você pode desenhar outra coisa no lugar. Para mostrar a imagem inteira, sem cortar, use `image_contain`.

**Uma fonte sua**

```rust
r.text.register_font_data(include_bytes!("MinhaFonte.ttf").to_vec());
```

**Uma animação**

Mude a posição, o tamanho ou a cor a cada quadro e peça outro quadro. Quando nada estiver se mexendo, não peça: o app parado não gasta placa de vídeo.

## Dúvidas comuns

**O vidro não aparece.** No palco de trás, a cena ainda está sendo feita, então é preciso dizer o que o vidro vai borrar:

```rust
p.backdrop = p.image_backdrop(Path::new("fundo.png"));
```

No palco da frente isso já vem pronto.

**Um texto aparece no lugar do outro.** Os dois estão com o mesmo nome. Cada texto precisa do seu.

**Funciona no Linux ou no Mac?** Ainda não.

## Licença

[GPL-3.0-or-later](LICENSE). Você pode usar, estudar e mudar. Se distribuir um app feito com a Nivra, ele precisa ter o código aberto sob a mesma licença.
