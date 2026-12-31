//! Tempo das partes de um quadro, para quem quiser medi-las. Sem ouvinte, só roda o trecho.

use std::sync::OnceLock;
use std::time::Instant;

static LISTENER: OnceLock<fn(&'static str, f32)> = OnceLock::new();

/// Passa a contar cada trecho a `f`: nome e milissegundos, na thread que o rodou. Só o primeiro vale.
pub fn listen(f: fn(&'static str, f32)) {
    let _ = LISTENER.set(f);
}

pub(crate) fn span<R>(what: &'static str, f: impl FnOnce() -> R) -> R {
    let Some(tell) = LISTENER.get() else { return f() };
    let t = Instant::now();
    let r = f();
    tell(what, t.elapsed().as_secs_f32() * 1000.0);
    r
}
