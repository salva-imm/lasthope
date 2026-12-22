//! Where she hears and speaks: this machine's own mic and speaker (native),
//! or a browser that has the chamber open (browser).
//!
//! In browser mode the page captures the mic and runs its own VAD (Silero in
//! onnxruntime-web), sends each stretch of speech here, and plays her replies.
//! The ears still gather those stretches into turns (the same end-of-turn and
//! mid-sentence rules), and the mic gate still holds: the page stops listening
//! while she thinks or speaks.
//!
//! One browser at a time is her mic and speaker: the last one that connected.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc::UnboundedSender;

use crate::audio_in::Chunk;

/// The setting that keeps the choice across restarts.
pub const SETTING: &str = "audio";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// This machine's mic and speaker, with the VAD here.
    Native,
    /// A browser's mic (and its VAD) and its speaker.
    Browser,
}

impl Source {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "native" => Some(Source::Native),
            "browser" => Some(Source::Browser),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Source::Native => "native",
            Source::Browser => "browser",
        }
    }
}

/// What goes out to the connected browser.
#[derive(Debug)]
pub enum ToBrowser {
    /// One sentence of her speech, mono f32 at `rate` Hz; the page answers
    /// `played` with this id once it has finished playing it.
    Audio { id: u32, rate: u32, samples: Vec<f32> },
    /// Stop playing at once (she was cut off).
    Stop,
    /// Listen (open the mic and the VAD) or not.
    Listen(bool),
    /// Another browser took over; this one is no longer her mic.
    Replaced,
}

struct Client {
    id: u64,
    out: UnboundedSender<ToBrowser>,
}

struct Inner {
    browser: AtomicBool,
    /// The transcriber's input (set once the ears are loaded).
    ears: Mutex<Option<std_mpsc::Sender<Chunk>>>,
    client: Mutex<Option<Client>>,
    next_client: AtomicU64,
    next_audio: AtomicU32,
    /// The newest audio id the browser has finished playing.
    played: (Mutex<u32>, Condvar),
}

#[derive(Clone)]
pub struct Route(Arc<Inner>);

impl Route {
    pub fn new(source: Source) -> Self {
        Self(Arc::new(Inner {
            browser: AtomicBool::new(source == Source::Browser),
            ears: Mutex::new(None),
            client: Mutex::new(None),
            next_client: AtomicU64::new(1),
            next_audio: AtomicU32::new(1),
            played: (Mutex::new(0), Condvar::new()),
        }))
    }

    pub fn source(&self) -> Source {
        if self.is_browser() { Source::Browser } else { Source::Native }
    }

    pub fn is_browser(&self) -> bool {
        self.0.browser.load(Ordering::Relaxed)
    }

    /// Switch. Whatever was half heard is dropped; a browser that is
    /// connected is told whether to listen (the gate decides when).
    pub fn set(&self, source: Source) {
        let was = self.0.browser.swap(source == Source::Browser, Ordering::Relaxed);
        if was != (source == Source::Browser) {
            self.hear(Chunk::Closed);
            if source == Source::Native {
                self.send(ToBrowser::Stop);
                self.send(ToBrowser::Listen(false));
            }
        }
    }

    pub(crate) fn set_ears(&self, tx: std_mpsc::Sender<Chunk>) {
        *self.0.ears.lock().unwrap() = Some(tx);
    }

    /// Hand audio (or a reset) from the browser to the transcriber.
    pub(crate) fn hear(&self, chunk: Chunk) {
        if let Some(tx) = self.0.ears.lock().unwrap().as_ref() {
            let _ = tx.send(chunk);
        }
    }

    /// A browser offers itself as mic and speaker; it replaces any other.
    /// Returns its id (for `detach`).
    pub fn attach(&self, out: UnboundedSender<ToBrowser>) -> u64 {
        let id = self.0.next_client.fetch_add(1, Ordering::Relaxed);
        // a fresh browser owes nothing sent before it came
        *self.0.played.0.lock().unwrap() = self.0.next_audio.load(Ordering::Relaxed) - 1;
        let old = self.0.client.lock().unwrap().replace(Client { id, out });
        if let Some(old) = old {
            let _ = old.out.send(ToBrowser::Replaced);
        }
        self.hear(Chunk::Closed);
        id
    }

    pub fn detach(&self, id: u64) {
        let mut client = self.0.client.lock().unwrap();
        if client.as_ref().is_some_and(|c| c.id == id) {
            *client = None;
            drop(client);
            self.hear(Chunk::Closed);
            // release a reply waiting on this browser
            let (lock, cvar) = &self.0.played;
            *lock.lock().unwrap() = u32::MAX;
            cvar.notify_all();
        }
    }

    /// Is `id` the browser that is her mic and speaker now?
    pub fn is_current(&self, id: u64) -> bool {
        self.0.client.lock().unwrap().as_ref().is_some_and(|c| c.id == id)
    }

    pub fn has_client(&self) -> bool {
        self.0.client.lock().unwrap().is_some()
    }

    /// Send to the connected browser; false when there is none.
    pub fn send(&self, msg: ToBrowser) -> bool {
        self.0.client.lock().unwrap().as_ref().is_some_and(|c| c.out.send(msg).is_ok())
    }

    /// Queue one sentence on the browser; returns its id, or None without a browser.
    pub fn play(&self, samples: Vec<f32>, rate: u32) -> Option<u32> {
        let id = self.0.next_audio.fetch_add(1, Ordering::Relaxed);
        self.send(ToBrowser::Audio { id, rate, samples }).then_some(id)
    }

    /// The browser finished playing `id`.
    pub fn played(&self, id: u32) {
        let (lock, cvar) = &self.0.played;
        let mut played = lock.lock().unwrap();
        if id > *played {
            *played = id;
            cvar.notify_all();
        }
    }

    /// Wait until the browser has played `id`, she is cut off, the browser
    /// leaves, or `limit` passes. Returns false if cut off.
    pub fn wait_played(&self, id: u32, cancel: &AtomicBool, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        let (lock, cvar) = &self.0.played;
        let mut played = lock.lock().unwrap();
        while *played < id {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let wait = (deadline - now).min(Duration::from_millis(30));
            played = cvar.wait_timeout(played, wait).unwrap().0;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_browser_replaces_the_old_one() {
        let route = Route::new(Source::Browser);
        let (a_tx, mut a_rx) = tokio::sync::mpsc::unbounded_channel();
        let (b_tx, mut b_rx) = tokio::sync::mpsc::unbounded_channel();
        let a = route.attach(a_tx);
        let b = route.attach(b_tx);
        assert!(matches!(a_rx.try_recv(), Ok(ToBrowser::Replaced)));
        assert!(!route.is_current(a) && route.is_current(b));
        route.detach(a); // the old one leaving changes nothing
        assert!(route.is_current(b));
        let id = route.play(vec![0.0; 10], 24_000).unwrap();
        assert!(matches!(b_rx.try_recv(), Ok(ToBrowser::Audio { .. })));
        route.played(id);
        assert!(route.wait_played(id, &AtomicBool::new(false), Duration::from_secs(1)));
        route.detach(b);
        assert!(!route.has_client());
        assert_eq!(route.play(vec![0.0; 10], 24_000), None);
    }

    #[test]
    fn waiting_stops_when_cut_off_or_the_browser_leaves() {
        let route = Route::new(Source::Browser);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let c = route.attach(tx);
        let id = route.play(vec![0.0; 10], 24_000).unwrap();
        assert!(!route.wait_played(id, &AtomicBool::new(true), Duration::from_secs(5)));
        let r = route.clone();
        let t = std::thread::spawn(move || r.wait_played(id, &AtomicBool::new(false), Duration::from_secs(5)));
        std::thread::sleep(Duration::from_millis(50));
        route.detach(c);
        assert!(t.join().unwrap());
    }
}
