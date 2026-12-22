// This browser as her mic and speaker, when the Chamber's "Hearing" says so.
//
// Press Connect once per page (browsers only allow sound and the mic after a
// click). The page then listens with its own VAD (Silero, run by
// onnxruntime-web; lasthope fetches those files the first time), sends each
// stretch of speech to lasthope, and plays her replies. It listens only while
// lasthope says she listens, so the mic is closed while she thinks or speaks.
'use strict';

(() => {
  const { el } = LH;
  const RATE = 16000;
  const box = el('div', { class: 'voice-link', hidden: true, role: 'status', 'aria-live': 'polite' });
  const dot = el('span', { class: 'vl-dot', 'aria-hidden': 'true' });
  const text = el('span', { class: 'vl-text' });
  const button = el('button', { type: 'button', class: 'btn small-text' }, 'Connect');
  box.append(dot, text, button);
  document.body.append(box);

  let source = 'native';
  let otherConnected = false;
  let link = null; // { ws, vad, ctx, listening, speaking, t0, sources, nextAt, tick }
  let status = '';
  let wanted = false; // the user pressed Connect on this page

  function draw() {
    box.hidden = source !== 'browser' && !link;
    if (box.hidden) return;
    box.dataset.state = link ? (link.listening ? (link.speaking ? 'hearing' : 'listening') : 'idle') : 'off';
    if (!window.isSecureContext || !navigator.mediaDevices) {
      text.textContent = 'This browser opens its mic only on a secure page: use https, or localhost on her machine.';
      button.hidden = true;
      return;
    }
    button.hidden = false;
    if (link) {
      text.textContent = status || (link.listening
        ? (link.speaking ? 'Hearing you…' : 'This browser is her mic and speaker: she listens.')
        : 'This browser is her mic and speaker.');
      button.textContent = 'Disconnect';
    } else {
      text.textContent = status || (otherConnected
        ? 'Another browser is her mic and speaker. Connect to take over.'
        : 'She hears and speaks through a browser.');
      button.textContent = 'Connect';
    }
  }

  async function refresh() {
    try {
      const s = await LH.api('/api/chamber');
      source = s.audio.source;
      otherConnected = s.audio.browser_connected && !link;
      if (source !== 'browser' && link) disconnect('She listens through her own machine again.');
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

  async function connect() {
    wanted = true;
    status = 'Starting… (the first time, lasthope fetches the browser’s VAD: ~40 MB)';
    draw();
    const ctx = new AudioContext();
    await ctx.resume();
    try {
      await script('/vad/ort.wasm.min.js');
      await script('/vad/bundle.min.js');
    } catch (e) {
      status = `${e.message}; see lasthope’s terminal.`;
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
      status = `The microphone did not open: ${e.message || e}`;
      ctx.close();
      return draw();
    }
    link = l;
    status = '';
    open(l, pos);
    draw();
  }

  // The audio line to lasthope; reopened after a drop while still wanted.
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
      else if (msg.t === 'replaced') disconnect('Another browser took over as her mic and speaker.');
    };
    ws.onclose = () => {
      if (link !== l) return;
      listen(l, false, pos);
      status = 'Lost the line to lasthope; reconnecting…';
      draw();
      setTimeout(() => { if (link === l && wanted) { status = ''; open(l, pos); draw(); } }, 2000);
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
    src.onended = () => {
      l.sources = l.sources.filter((s) => s !== src);
      if (l.ws.readyState === WebSocket.OPEN) l.ws.send(JSON.stringify({ t: 'played', id }));
    };
  }

  function hush(l) {
    for (const s of l.sources) { s.onended = null; try { s.stop(); } catch { /* already done */ } }
    l.sources = [];
    l.nextAt = 0;
  }

  function disconnect(why) {
    const l = link;
    link = null;
    wanted = false;
    status = why || '';
    if (l) {
      clearInterval(l.tick);
      hush(l);
      l.ws && l.ws.close();
      l.vad && l.vad.destroy();
      l.ctx.close();
    }
    draw();
    refresh();
  }

  button.onclick = () => (link ? disconnect() : connect());
  LH.live({
    onOpen: refresh,
    onEvent: (e) => { if (e.event === 'memory_changed' || e.event === 'lagged') refresh(); },
  });
})();
