//! A vez de falar com a GPU fora da thread de desenho. Criar memória e enviar comandos seguram travas da
//! wgpu e do driver: um envio de imagem no meio de um quadro parava a thread de desenho até acabar.

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Espera máxima pelo fim de um quadro. Um que passa disto já se atrasou, e a imagem não pode ficar presa.
const PATIENCE: Duration = Duration::from_millis(12);

struct Turn {
    /// Desde quando há um quadro sendo montado.
    frame: Mutex<Option<Instant>>,
    over: Condvar,
    /// Um trabalho de cada vez: dois juntos só esperariam um pelo outro dentro do driver.
    work: Mutex<()>,
}

static TURN: Turn = Turn::new();

fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Turn {
    const fn new() -> Self {
        Self { frame: Mutex::new(None), over: Condvar::new(), work: Mutex::new(()) }
    }

    fn begin(&self) {
        *hold(&self.frame) = Some(Instant::now());
    }

    fn end(&self) {
        *hold(&self.frame) = None;
        self.over.notify_all();
    }

    fn outside<R>(&self, f: impl FnOnce() -> R) -> R {
        let _one = hold(&self.work);
        self.quiet();
        f()
    }

    fn quiet(&self) {
        let until = Instant::now() + PATIENCE;
        let mut frame = hold(&self.frame);
        while let Some(left) = frame.map(|since| until.min(since + PATIENCE).saturating_duration_since(Instant::now())).filter(|l| !l.is_zero()) {
            frame = self.over.wait_timeout(frame, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// Comandos prontos à espera de envio. Enquanto a thread de desenho espera a tela, a wgpu segura a trava
/// dos envios até o vsync: um por vez, sairia uma imagem por quadro. Os que se juntam na espera vão num só.
#[derive(Default)]
pub(crate) struct Outbox {
    ready: Mutex<Vec<wgpu::CommandBuffer>>,
    sending: Mutex<()>,
}

impl Outbox {
    /// Volta com `commands` já enviado, por esta thread ou por outra. Nunca na thread de desenho.
    pub(crate) fn send(&self, queue: &wgpu::Queue, commands: wgpu::CommandBuffer) {
        hold(&self.ready).push(commands);
        let _one = hold(&self.sending);
        if hold(&self.ready).is_empty() {
            return;
        }
        TURN.quiet();
        let all = std::mem::take(&mut *hold(&self.ready));
        queue.submit(all);
    }
}

/// Começou a montagem de um quadro.
pub(crate) fn frame_begins() {
    TURN.begin();
}

/// O quadro foi entregue: até o próximo, a thread de desenho só espera a tela.
pub(crate) fn frame_ends() {
    TURN.end();
}

/// Roda `f` entre dois quadros, ou já, se nenhum está sendo montado. Nunca na thread de desenho.
pub(crate) fn outside_frame<R>(f: impl FnOnce() -> R) -> R {
    TURN.outside(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn espera_o_quadro_acabar_mas_nao_para_sempre() {
        let turn = Turn::new();
        // Sem quadro, na hora.
        let t = Instant::now();
        turn.outside(|| ());
        assert!(t.elapsed() < PATIENCE);
        // Com quadro, só depois dele.
        turn.begin();
        std::thread::scope(|s| {
            let worker = s.spawn(|| turn.outside(Instant::now));
            std::thread::sleep(Duration::from_millis(3));
            let over = Instant::now();
            turn.end();
            let ran = worker.join().unwrap();
            assert!(ran >= over || t.elapsed() >= PATIENCE);
        });
        // Um quadro que nunca termina não prende a imagem.
        turn.begin();
        let t = Instant::now();
        turn.outside(|| ());
        assert!(t.elapsed() >= Duration::from_millis(10) && t.elapsed() < Duration::from_secs(2));
    }
}
