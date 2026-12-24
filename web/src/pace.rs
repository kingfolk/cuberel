//! Lets the browser handle its events, such as a cancellation, while a query
//! computes: JavaScript runs nothing else until a task gives its thread back.
use cubecl::benchmark::Instant;
use futures::FutureExt;
use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// How long a query may keep the thread, if it has places to stop at.
const TURN: Duration = Duration::from_millis(30);

#[wasm_bindgen]
extern "C" {
    type MessageChannel;
    #[wasm_bindgen(constructor)]
    fn new() -> MessageChannel;
    #[wasm_bindgen(method, getter)]
    fn port1(this: &MessageChannel) -> MessagePort;
    #[wasm_bindgen(method, getter)]
    fn port2(this: &MessageChannel) -> MessagePort;
    type MessagePort;
    #[wasm_bindgen(method, setter)]
    fn set_onmessage(this: &MessagePort, handler: &js_sys::Function);
    #[wasm_bindgen(method, js_name = postMessage)]
    fn post_message(this: &MessagePort, message: &JsValue);
    #[wasm_bindgen(method)]
    fn close(this: &MessagePort);
}

/// Done after the events that are waiting now. A timer would take 4 ms more.
async fn pause() {
    let channel = MessageChannel::new();
    let arrived = js_sys::Promise::new(&mut |resolve, _| channel.port1().set_onmessage(&resolve));
    channel.port2().post_message(&JsValue::NULL);
    let _ = JsFuture::from(arrived).await;
    channel.port1().close();
}

/// `work`, which pauses whenever it returns the thread after [`TURN`].
pub fn paced<F: Future>(work: F) -> impl Future<Output = F::Output> {
    Paced {
        work: Box::pin(work),
        turn: Instant::now(),
        pause: None,
    }
}

struct Paced<F> {
    work: Pin<Box<F>>,
    /// Since when the thread is ours.
    turn: Instant,
    pause: Option<Pin<Box<dyn Future<Output = ()>>>>,
}

impl<F: Future> Future for Paced<F> {
    type Output = F::Output;
    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<F::Output> {
        if let Some(pause) = &mut self.pause {
            std::task::ready!(pause.poll_unpin(context));
            self.pause = None;
            self.turn = Instant::now();
        }
        let polled = self.work.poll_unpin(context);
        if polled.is_pending() && self.turn.elapsed() > TURN {
            let mut pause: Pin<Box<dyn Future<Output = ()>>> = Box::pin(pause());
            // It has to be polled once to wake this task.
            if pause.poll_unpin(context).is_pending() {
                self.pause = Some(pause);
            }
        }
        polled
    }
}
