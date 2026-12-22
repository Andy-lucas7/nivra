//! Uma janela com fundo colorido, um cartão de vidro e texto. Rode com `cargo run --example ola`.

use nivra::gpu::{GpuContext, NativeHandles, WindowSurface};
use nivra::{Font, GlassLook, Rect, Renderer};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

const TITULO: Font = Font::new("Segoe UI", 46.0, 700);
const TEXTO: Font = Font::new("Segoe UI", 19.0, 400);

fn desenhar(r: &mut Renderer, janela: &mut WindowSurface, tempo: f32) {
    let (largura, altura) = (janela.size().0 as f32, janela.size().1 as f32);
    r.begin(janela.size());

    // 1) A cena, que fica atrás.
    let mut p = r.back(1.0);
    let tela = Rect::new(0.0, 0.0, largura, altura);
    p.gradient(0, tela, 0.0, [0.16, 0.09, 0.42, 1.0], [0.02, 0.36, 0.52, 1.0], [0.8, 0.6]);
    for (i, cor) in [[1.0, 0.35, 0.55, 1.0], [1.0, 0.72, 0.25, 1.0], [0.25, 0.85, 1.0, 1.0]].into_iter().enumerate() {
        let a = tempo * 0.5 + i as f32 * 2.1;
        let centro = [largura * 0.5 + a.cos() * largura * 0.24, altura * 0.5 + a.sin() * altura * 0.27];
        p.rect(1, Rect::new(centro[0] - 95.0, centro[1] - 95.0, 190.0, 190.0), 95.0, cor);
    }

    // 2) A frente. O vidro daqui borra a cena.
    let mut p = r.front(1.0);
    let cartao = Rect::new(largura * 0.5 - 300.0, altura * 0.5 - 130.0, 600.0, 260.0);
    p.shadow(9, cartao, 34.0, 40.0, 16.0, [0.0, 0.0, 0.0, 0.35]);
    p.glass_plate(10, cartao, 34.0, GlassLook { blur: 28.0, veil: 0.25, tint: [0.05, 0.05, 0.09], ..Default::default() });
    p.stroke(11, cartao, 34.0, 1.0, [1.0, 1.0, 1.0, 0.16]);
    p.text(12, "titulo", "Olá, Nivra", TITULO, [cartao.x + 44.0, cartao.y + 40.0], [1.0; 4]);
    p.text_wrapped(12, "texto", "Formas, texto, imagens e vidro de verdade, desenhados pela placa de vídeo.", TEXTO, 500.0, [cartao.x + 44.0, cartao.y + 112.0], [1.0, 1.0, 1.0, 0.8]);
    let botao = Rect::new(cartao.x + 44.0, cartao.bottom() - 74.0, 150.0, 44.0);
    p.rect(12, botao, 22.0, [1.0; 4]);
    p.text_centered(13, "botao", "Começar", Font::new("Segoe UI", 17.0, 600), botao.center(), [0.0, 0.0, 0.0, 1.0]);

    // 3) Envia para a tela.
    r.finish();
    r.present(janela, [0.0, 0.0, 0.0, 1.0]);
}

#[derive(Default)]
struct App {
    // A superfície sai antes da janela.
    nivra: Option<(WindowSurface, Renderer, std::time::Instant)>,
    janela: Option<Window>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, laco: &ActiveEventLoop) {
        let opcoes = Window::default_attributes().with_title("Nivra").with_inner_size(winit::dpi::PhysicalSize::new(1280, 720));
        let janela = laco.create_window(opcoes).expect("janela");
        let tamanho = janela.inner_size();
        let handles = NativeHandles::of(&janela).expect("janela sem handle");
        let (gpu, superficie) = GpuContext::new(handles, tamanho.width, tamanho.height).expect("placa de vídeo com DirectX 12");
        let r = Renderer::new(gpu, superficie.format());
        self.nivra = Some((superficie, r, std::time::Instant::now()));
        self.janela = Some(janela);
    }

    fn window_event(&mut self, laco: &ActiveEventLoop, _: WindowId, evento: WindowEvent) {
        let (Some((superficie, r, inicio)), Some(janela)) = (&mut self.nivra, &self.janela) else { return };
        match evento {
            WindowEvent::CloseRequested => laco.exit(),
            WindowEvent::Resized(t) if t.width > 0 && t.height > 0 => superficie.resize(t.width, t.height),
            WindowEvent::RedrawRequested => {
                desenhar(r, superficie, inicio.elapsed().as_secs_f32());
                janela.request_redraw(); // Tem animação: pede o próximo quadro.
            }
            _ => {}
        }
    }
}

fn main() {
    EventLoop::new().expect("laço de eventos").run_app(&mut App::default()).expect("laço de eventos");
}
