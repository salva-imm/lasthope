// This browser as her mic and speaker, when the Chamber's "Hearing" says so.
//
// Every page connects by itself in browser mode; Deafen (in the Chamber)
// closes the mic as it does for this machine's. The page listens with its
// own VAD (Silero, run by onnxruntime-web; lasthope fetches those files the
// first time), sends each stretch of speech to lasthope, and plays her
// replies. It listens only while lasthope says she listens, so the mic is
// closed while she thinks or speaks.
//
// Browsers play sound only after the page has been clicked or typed into
// once; until then the corner says so, and she holds her words.
// With several tabs open, the one you look at is her mic.
'use strict';

(() => {
  const { el } = LH;
  const RATE = 16000;
  const box = el('div', { class: 'voice-link', hidden: true, role: 'status', 'aria-live': 'polite' });
  const dot = el('span', { class: 'vl-dot', 'aria-hidden': 'true' });
  const text = el('span', { class: 'vl-text' });
  box.append(dot, text);
  document.body.append(box);

  let source = 'native';
  let link = null; // { ws, vad, ctx, listening, speaking, t0, sources, nextAt, tick }
  let starting = false;
  let replaced = false; // another tab took over; this one waits to be looked at
  let problem = '';

  function draw() {
    box.hidden = source !== 'browser';
    if (box.hidden) return;
    let state = 'idle';
    let words;
    if (!window.isSecureContext || !navigator.mediaDevices) {
      words = 'This browser opens its mic only on a secure page: use https, or localhost on her machine.';
    } else if (problem) {
      words = problem;
    } else if (replaced) {
      words = 'Another tab is her mic and voice; come back here and this one is again.';
    } else if (!link) {
      words = starting ? 'Waking her ears in this browser…' : 'Her ears are not open in this browser.';
    } else if (link.ctx.state !== 'running') {
      words = 'Click anywhere on the page to wake her voice.';
    } else if (link.sources.length) {
      state = 'speaking';
      words = 'She speaks.';
    } else if (link.listening) {
      state = link.speaking ? 'hearing' : 'listening';
      words = link.speaking ? 'Hearing you…' : 'She listens.';
    } else {
      words = 'Her ears are closed.';
    }
    box.dataset.state = state;
    text.textContent = words;
  }

  async function refresh() {
    try {
      const s = await LH.api('/api/chamber');
      source = s.audio.source;
      if (source === 'browser' && !link && !starting && !replaced) start();
      if (source !== 'browser' && link) stop();
      draw();
    } catch { /* the page shows the connection itself */ }
  }

  function script(src) {
    return new Promise((ok, fail) => {
      if (document.querySelector(`script[src="${src}"]`)) return ok();
      const s = el('script', { src });
      s.onload = ok;
      s.onerror = () => fail(new Error(`could not load ${src}`));
      document.head.append(s);
    });
  }

  async function start() {
    if (!window.isSecureContext || !navigator.mediaDevices) return draw();
    starting = true;
    problem = '';
    draw();
    const ctx = new AudioContext();
    ctx.resume().catch(() => {}); // allowed only after a click; see wake()
    try {
      await script('/vad/ort.wasm.min.js');
      await script('/vad/bundle.min.js');
    } catch (e) {
      starting = false;
      problem = `${e.message}; see lasthope’s terminal.`;
      ctx.close();
      return draw();
    }
    const l = { ws: null, vad: null, ctx, listening: false, speaking: false, t0: 0, sources: [], nextAt: 0, tick: null };
    const pos = () => Math.round((performance.now() - l.t0) * RATE / 1000);
    try {
      l.vad = await vad.MicVAD.new({
        model: 'v5',
        baseAssetPath: '/vad/',
        onnxWASMBasePath: '/vad/',
        startOnLoad: false,
        positiveSpeechThreshold: 0.5,
        negativeSpeechThreshold: 0.35,
        redemptionMs: 500, // silence that closes a stretch of speech (her turns wait longer)
        preSpeechPadMs: 400,
        minSpeechMs: 250,
        ortConfig: (ort) => { ort.env.logLevel = 'error'; ort.env.wasm.numThreads = 1; },
        onSpeechStart: () => { l.speaking = true; draw(); },
        onVADMisfire: () => { l.speaking = false; draw(); },
        onSpeechEnd: (audio) => {
          l.speaking = false;
          draw();
          if (!l.listening || !l.ws || l.ws.readyState !== WebSocket.OPEN) return;
          const end = pos();
          const buf = new ArrayBuffer(8 + audio.length * 4);
          new DataView(buf).setFloat64(0, Math.max(0, end - audio.length), true);
          new Float32Array(buf, 8).set(audio);
          l.ws.send(buf);
        },
      });
    } catch (e) {
      starting = false;
      problem = `The microphone did not open: ${e.message || e}`;
      ctx.close();
      return draw();
    }
    starting = false;
    link = l;
    // join lasthope once the page may make sound: until then she holds her words
    if (ctx.state === 'running') open(l, pos);
    else wake(l, pos);
    draw();
  }

  function wake(l, pos) {
    const go = async () => {
      if (link !== l) return;
      await l.ctx.resume().catch(() => {});
      if (l.ctx.state !== 'running') return;
      removeEventListener('pointerdown', go, true);
      removeEventListener('keydown', go, true);
      open(l, pos);
      draw();
    };
    addEventListener('pointerdown', go, true);
    addEventListener('keydown', go, true);
  }

  // The audio line to lasthope; reopened after a drop.
  function open(l, pos) {
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/audio`);
    ws.binaryType = 'arraybuffer';
    l.ws = ws;
    ws.onmessage = async (m) => {
      if (m.data instanceof ArrayBuffer) return play(l, m.data);
      let msg;
      try { msg = JSON.parse(m.data); } catch { return; }
      if (msg.t === 'listen') await listen(l, msg.on, pos);
      else if (msg.t === 'stop') hush(l);
      else if (msg.t === 'replaced') { replaced = true; stop(); }
    };
    ws.onclose = () => {
      if (link !== l) return;
      listen(l, false, pos);
      setTimeout(() => { if (link === l) open(l, pos); }, 2000);
      draw();
    };
    l.tick = l.tick || setInterval(() => {
      if (l.listening && l.ws.readyState === WebSocket.OPEN) {
        l.ws.send(JSON.stringify({ t: 'tick', now: pos(), speaking: l.speaking }));
      }
    }, 100);
  }

  async function listen(l, on, pos) {
    if (on === l.listening) return;
    l.listening = on;
    l.speaking = false;
    if (on) {
      l.t0 = performance.now();
      l.ws.send(JSON.stringify({ t: 'start' }));
      await l.vad.start();
    } else {
      await l.vad.pause();
    }
    draw();
  }

  // One sentence of hers: u32 id, u32 rate, f32 samples. Played in order;
  // lasthope hears back when each has finished.
  function play(l, data) {
    const view = new DataView(data);
    const id = view.getUint32(0, true);
    const rate = view.getUint32(4, true);
    const samples = new Float32Array(data.slice(8));
    if (!samples.length) return;
    const buffer = l.ctx.createBuffer(1, samples.length, rate);
    buffer.copyToChannel(samples, 0);
    const src = l.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(l.ctx.destination);
    const at = Math.max(l.ctx.currentTime + 0.05, l.nextAt);
    src.start(at);
    l.nextAt = at + buffer.duration;
    l.sources.push(src);
    draw();
    src.onended = () => {
      l.sources = l.sources.filter((s) => s !== src);
      draw();
      if (l.ws.readyState === WebSocket.OPEN) l.ws.send(JSON.stringify({ t: 'played', id }));
    };
  }

  function hush(l) {
    for (const s of l.sources) { s.onended = null; try { s.stop(); } catch { /* already done */ } }
    l.sources = [];
    l.nextAt = 0;
    draw();
  }

  function stop() {
    const l = link;
    link = null;
    if (l) {
      clearInterval(l.tick);
      hush(l);
      if (l.ws) { l.ws.onclose = null; l.ws.close(); }
      l.vad && l.vad.destroy();
      l.ctx.close();
    }
    draw();
  }

  // the tab you come back to takes her mic and voice back
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && replaced) {
      replaced = false;
      refresh();
    }
  });

  LH.live({
    onOpen: refresh,
    onEvent: (e) => { if (e.event === 'memory_changed' || e.event === 'lagged') refresh(); },
  });
})();
