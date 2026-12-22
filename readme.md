# lasthope

A personal voice companion written in Rust. You speak, she listens, thinks and answers aloud.
Hearing and speaking run locally; only the language model call goes to the cloud.

> All five phases are built: the foundation, her character and conversation, memory and
> sessions, the vigil, and the web UI; plus the grimoire, reading your PDFs with her. Still to come: an LLM fallback chain, all-day
> listening, and answering only your voice.

## How it works

| Part | What | Where |
|---|---|---|
| Ears | Silero VAD waits for you to finish a sentence, Whisper small.en or Moonshine Tiny transcribes it, `corrections.txt` fixes words it keeps mishearing | local, [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) |
| Mind | Any OpenAI-compatible chat API (Groq, Cerebras, OpenAI, ollama, …) | cloud (or local server) |
| Voice | [loqui-g2p](https://crates.io/crates/loqui-g2p) turns text into phonemes; Kokoro (sherpa-onnx) or a [sanoTTS](https://github.com/ampixa/sanoTTS) voice (pure Rust) speaks them | local |
| Audio I/O | Microphone and speaker | [rodio](https://crates.io/crates/rodio) |

sherpa-onnx ships prebuilt static libraries (onnxruntime included), so there is no cmake,
no C++ toolchain setup and no dylib to manage: `cargo build` is enough.

**Two sets of engines.** Whisper and Kokoro are the defaults. For a light install, set
`ASR_ENGINE=moonshine` and `TTS_ENGINE=sano` in `.env`:

| | Default | Light |
|---|---|---|
| Ears (`ASR_ENGINE`) | `whisper`: Whisper small.en, int8, ~350 MB | `moonshine`: Moonshine Tiny (English, v2 quantized), ~42 MB |
| Voice (`TTS_ENGINE`) | `kokoro`: Kokoro 82M, 28 English voices, ~380 MB | `sano`: sanoTTS, two voices, ~3 MB |

The sanoTTS voices are *Heart nano* (104k parameters, distilled from Kokoro's Heart; 24 kHz)
and *Amy* (1.46M parameters, from the Piper Amy voice; 22 kHz). Both run in pure Rust
(`src/sano_heart.rs`, `src/sano_amy.rs`, ported from sanoTTS's reference runtime) and read
the same loqui-g2p phonemes Kokoro does: Heart nano takes them as they are, Amy through
sanoTTS's mapping to Piper's phoneme ids. The Chamber lists the voices of the engine in use,
and each engine remembers its own choice.

Those two files are GPL-3.0 (they port sanoTTS's GPL code), so they are not in a default
build. Build with `--features sano` to use `TTS_ENGINE=sano`; a default build refuses it and
says so. See [License](#license).

**Corrections:** `corrections.txt` holds words the ears keep getting wrong, one
`misheard => meant` per line (whole words, any case; several words allowed, the longest rule
wins). Every transcript is corrected before spoken commands and the model see it, so
`close the right => close the rite` makes the command work too. The file is read again
whenever it changes. Typed input is not corrected.

The microphone is only open while she is listening. It is closed while she thinks or
speaks, so she never hears herself.

Your turn ends after 1.2 s of silence (`END_OF_TURN_MS`); shorter thinking pauses stay
in the same turn, and the whole turn is transcribed at once.

**Stopping mid-sentence:** if the words end where a sentence cannot (on "and", "because",
"the", "my", "um", a comma or "…"), she keeps listening three seconds longer; go on and
the whole sentence is heard as one. If you stay silent she asks for the rest ("Go on.",
"Finish the thought.": fixed lines, no model call, not saved), and what you say next is
joined to what you said before (a spoken command still stands alone). This reads the
transcript, so it can miss a cut-off that Whisper rounds into a finished sentence.

**Bluetooth headphones:** while a Bluetooth headset's own mic is open, macOS switches it
to phone-call quality (16 kHz, both directions), which makes her sound like a phone call,
causes dropouts each time the mic opens or closes, and hurts recognition. So by default
she listens through another mic (e.g. the MacBook's) when the default mic belongs to your
headphones.

**Choosing the mic:** pick it live in the Chamber (*Her nature → Microphone*) or with
`/mic` (list, then `/mic N`, `/mic auto`, `/mic default`, or part of a name). The change
applies at once, even while she listens, and is kept across restarts. `MIC_DEVICE` is only
the starting choice when none was saved. A chosen mic that is unplugged stays chosen:
she listens through the automatic choice until it returns. `lasthope --mics` lists the
mics with `MIC_DEVICE` only (it does not read the saved choice).

**Hearing through a browser:** she can use a browser's mic and speaker instead of this
machine's (*Her nature → Hearing* in the Chamber; kept across restarts). Every page of the
chamber then connects by itself; the corner shows whether she listens, hears you or
speaks, and *Deafen* closes the browser's mic as it does this machine's. Browsers play
sound only after a page has been clicked or typed into once, so until then the corner
asks for a click and she holds her words. With several tabs open, the one you look at is
her mic. The page runs its own VAD (Silero, in onnxruntime-web; lasthope fetches those files, ~40 MB,
from npm the first time and checks them like the models), sends each stretch of speech to
lasthope, and plays her replies. Turns still end, wait and trail off as they do with the
native mic, and the browser's mic is closed while she thinks or speaks. The last browser
to connect is the one she uses. When this machine has no mic at all, she starts in
browser mode by herself and prints the link to open.

Browsers open the mic only on a secure page. `http://localhost` counts; for other devices
lasthope serves HTTPS itself (see *Your phone* below), so a laptop or phone on your network
can be her mic too.

### Code layout

```
src/
  main.rs        startup, --text flag, wiring
  config.rs      settings from env / .env
  core_loop.rs   the state machine: Inputs and Commands in, Events out
  audio_in.rs    mic -> VAD -> Whisper or Moonshine (and the mic gate)
  corrections.rs corrections.txt: misheard => meant, applied to every transcript
  route.rs       where she hears and speaks: this machine, or a connected browser
  tls.rs         HTTPS for other devices: the self-signed certificate, http -> https
  models.rs      which model files each engine needs; downloads and checks missing ones
  speech_out.rs  text -> phonemes -> Kokoro or sanoTTS -> speaker, sentence chunking
  sano_heart.rs  sanoTTS Heart nano in Rust: phonemes -> durations -> mel -> harmonic-plus-noise synth
  sano_amy.rs    sanoTTS Amy (piperlite) in Rust: Piper ids -> durations -> latent -> waveform decoder
  llm.rs         OpenAI-compatible client
  persona.rs     loads persona.md, builds each request and its memory context, cleans replies
  rite.rs        the shape of a session: greeting, oath verdict, oath, close (pure state machine)
  streak.rs      days and the chain of seals (pure logic)
  memory.rs      SQLite: sessions, messages (+ full-text search), facts, mission, streak
  timer.rs       the vigil (focus timer) and the spoken words for it
  grimoire.rs    the books: PDF indexing, choosing a page, the lesson and judging prompts
  text_io.rs     stdin/stdout mode, slash-commands, event printer
  web.rs         the web UI server: files, JSON API, WebSocket, who may come in
ui/
  index.html     the Chamber   grimoire.html  the Grimoire   archive.html  the Archive
  app.css        the look (colours, fonts, the seal's motion)
  common.js      connection and helpers; chamber.js, grimoire.js, archive.js: the pages
  pdfjs/         pdf.js 6.5.438 (Mozilla, Apache-2.0), served from this machine
  fonts/         Cinzel, IM Fell English, JetBrains Mono (SIL OFL, see OFL.txt)
  assets/        seal.png, your artwork (gitignored; a dark circle stands in without it)
```

The core owns all state. Anything that drives it (voice, `--text`, later the web UI)
sends `Command`s and watches `Event`s:

- Commands: `mute`, `stop_speaking`, `sleep`, `end_session`, `open_rite`, `oath_verdict`,
  `set_mission`, `forget_fact`, `timer_start` (optional `minutes`), `timer_pause`, `timer_reset`,
  `log_vigil` (`minutes`, optional `yesterday`), `set_voice` (`voice`, `pace`), `set_speaks_first`,
  `read_aloud` (`session`), `burn_session` (`session`), `read` (`from`: `next`, `oath`,
  `random`), `read_page` (`book`, `page`), `leave_page`, `set_book` (`book`), `reindex`,
  `skip_question` (optional `all`), `drop_question` / `restore_question` (`id`), `set_mic`
  (optional `mic`), `set_audio` (`source`: `native` or `browser`)
- A browser that is her mic and speaker uses its own socket, `/audio` (see `web.rs`), and
  loads the browser VAD from `/vad/`.
- Events: `session_started`, `state_changed`, `user_spoke`, `she_spoke`, `timer_tick`,
  `memory_changed`, `notice`, `error`, `session_ended`, `reading_changed`, `shelf_changed`,
  `goodbye`

## Setup

1. **The program**: either download a build from the
   [releases](https://github.com/salva-imm/lasthope/releases) (Linux x64, Raspberry Pi,
   macOS Apple silicon and Intel, Windows x64) and unpack it, or build from source with
   **Rust** 1.88 or newer (`cargo build --release`). Run it from its own folder: it finds
   `ui/`, `persona.md` and its models there.
2. **Speech models** are downloaded on first run: whatever the configured engines need and
   is missing, from the authors' release pages, checked against pinned SHA-256 sums. Whisper
   and Kokoro (the defaults) are ~940 MB to download; Moonshine is ~30 MB. To fetch ahead
   of time:
   ```bash
   lasthope --fetch-models          # the engines .env names (Whisper + Kokoro when unset)
   lasthope --fetch-models light    # Moonshine Tiny (+ sanoTTS in a build with it)
   lasthope --fetch-models all      # every engine
   ```
   (From source: `cargo run --release -- --fetch-models`.) Kokoro goes in
   `./kokoro-multi-lang-v1_0`; Whisper, Moonshine, the VAD and the sanoTTS voices (`sano/`)
   in `./models` (all gitignored). An interrupted download leaves nothing half-made behind;
   it is simply fetched again next time.
3. **LLM settings**: copy `.env.example` to `.env` and fill in the three values.
   ```bash
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_API_KEY=...
   LLM_MODEL=...        # check your provider's current model list
   ```
   Real environment variables override `.env`. To switch providers, change these three.
   Optional: `LLM_TEMPERATURE` (default 0.8), `PERSONA_PATH` (default `./persona.md`),
   `MIC_DEVICE`, `END_OF_TURN_MS`, `BOOKS_DIR`, `ASR_ENGINE`, `TTS_ENGINE`,
   `CORRECTIONS_PATH` (see `.env.example`).

## Run

```bash
cargo run --release            # voice: speak into the mic; the web UI at http://localhost:7700
cargo run --release -- --text  # type instead: stdin replaces the mic, stdout the speaker
cargo run --release -- --no-ui # no web UI: the program ends when the rite closes
cargo run --release -- --mics  # list microphones and show which one she will use
cargo run --release -- --hear debug-audio/heard-*.wav   # transcribe recordings, timed (ASR_ENGINE)
cargo run --release -- --say "Good evening." --voice 1 --out amy.wav   # her voice to a WAV, timed (TTS_ENGINE)
cargo run --release --features sano    # any of the above with the sanoTTS voices built in
```

`--hear` and `--say` need no LLM settings; they show what an engine makes of real audio
and how fast. `--voice` takes the numbers the Chamber lists (sanoTTS: 0 Heart nano, 1 Amy).

`--text` loads no speech models, so it starts instantly and works without audio hardware.
Typed lines wait until she has finished replying, so you can also pipe a script:

```bash
printf 'What is the great work?\nAnd what is a vigil?\n' | cargo run --release -- --text
```

### Talking to her

Just talk. Everything you say goes to her, with the recent conversation
(the last 16 lines, up to about 4000 characters) so she follows the thread.
These spoken phrases are commands instead:

- **"close the rite"** or **"end the session"** (on its own): ends the session.
- **"begin the vigil"** / **"pause the vigil"** / **"reset the vigil"** (on their own; "start",
  "resume", "hold", "timer" work too, and so does "I start a ten minute vigil"): see
  [The vigil](#the-vigil). A start may open a longer sentence ("Let's start a ten minute
  vigil. I'm reading chapter four."): the vigil starts and she answers the rest.
- **"read the next page"** / **"read a random page"** / **"read a page for my oath"** /
  **"leave the page"**: see [The grimoire](#the-grimoire).
- **"please say …"** (or "please generate …", "please store …"): the rest is
  spoken into `output.wav` instead of being answered (voice mode only).

### Her character

She lives in [`persona.md`](persona.md): a calm, dark, commanding mentor who
speaks in the language of ritual (the great work, oaths, vigils, seals) and
pushes you toward your work, the gym and other people rather than toward
talking to her. You can still talk to her of anything; she follows you to other
subjects and turns you back to the work only when talk is standing in for it. She also speaks
of money: learning as the investment that compounds into better pay, freedom and an easier
life. She gives no investment advice. The file is re-read on every reply, so edits apply
immediately. HTML comments in it are notes and are not sent.

Whatever the model returns, the code keeps her spoken: reasoning blocks,
markdown and list markup are stripped, and a reply is cut to four sentences.

### Memory and the rite

Everything she knows lives in `lasthope.db`, a local SQLite file (gitignored, `DB_PATH` to move it).
The Rust code owns it and writes what is relevant into every request; the model is never trusted
to remember on its own.

- **sessions**: start, end, summary, the oath sworn, its verdict, focused minutes
- **messages**: every line, saved the moment it is said (a crash loses nothing), with FTS5
  full-text search; lines from past sessions that match what you just said are recalled into the prompt
- **vigils**: focused work by day, timed or reported by you
- **facts**: what she has learned about you, each deletable
- **state**: the great work (your mission) and the chain of seals (the streak)

A session follows the rite:

1. **She speaks first**: greets you using memory, asks what you did since last time and, if an oath
   is due, whether you kept it or broke it.
2. **Your verdict** ("kept" / "broken", or `/kept` `/broken`) is recorded, and the chain of seals is
   updated from that answer and real dates only: consecutive kept days grow it, a broken oath or a
   missed day resets it. Days run 4 am to 4 am, so a late-night session belongs to the evening before.
3. You talk.
4. **"Close the rite"**: she asks for tomorrow's oath, you swear it, she seals it. Saying it again
   closes without an oath. Ctrl-C closes at once.
5. **On close**, one LLM call writes a short summary and extracts new durable facts.

A session left open by a crash is sealed (and summarized) on the next start; a summary that
failed (e.g. rate limit) is retried then too. On first run the great work is: *Master Rust, EVM
internals and networking, with at least twenty-five minutes of focused work every day.*

When the LLM provider pushes back (429 rate limit, 5xx, timeout or dropped connection) the
request is retried up to four times, and she says so once per reply: *"Retrying, the API hit
the limit."* or *"Retrying, the API is not answering."* If every try fails she says that too
(*"…Give it a minute, then speak again."*). These status lines are never saved to memory.

### The vigil

A focus timer, twenty-five minutes unless you say otherwise ("begin a fifty minute vigil",
`/timer start 50`). It keeps running while you talk to her, sleep her or go quiet; a paused
vigil resumes where it stopped.

- When it ends she announces it aloud (right after her current sentence, if she is speaking),
  and its minutes are recorded on the session and the day.
- Only completed vigils count. A vigil paused, reset or left running when the rite closes is
  not counted.
- **Kept one while she was not running?** Just tell her: "I completed a vigil", "I did two
  vigils yesterday", "I did a forty minute vigil this morning", "I did an hour of focused
  work". The Rust code reads it from your words (plain past-tense statements only; questions,
  plans and "I didn't…" are not reports), records it for today or yesterday, and she
  acknowledges it. Without a length, a vigil counts as twenty-five minutes. Saying "I
  completed it" just after the timer ended does not count that vigil twice. `/vigil 40` and
  `/vigil yesterday 40` do the same by command.
- She knows today's total and the running vigil, so she can hold you to the mission.

### The grimoire

Point `BOOKS_DIR` at a folder of PDFs (default `./books`, gitignored). She reads them with
you, one page at a time.

- **Indexing**: at startup, and whenever you press *Read the shelf again* in the Grimoire (or
  type `/reindex`), every PDF in the folder (and its subfolders) is hashed. Only new or
  changed files are read; each page's text goes into SQLite (`books`, `pages`, with FTS5
  over the text). A book with no text to extract (a scan) is flagged, not an error; a file
  that will not open is marked unreadable; a file that left the folder is marked gone, and
  its pages are kept so old questions on it can still be judged. Your place in each book
  (the last page read) is kept.
- **Choosing a page**: always the Rust code, never the model. By default the next unread
  page of the book you read (pages with too little text, like titles and figures, are
  skipped); on request the page that best matches your oath (full-text search over every
  book; the newest oath for today or tomorrow, or the great work if none is sworn; a page
  taught in the last 14 days is passed over if another matches); a random page; or the page
  you are looking at in the Grimoire. The next unread page and a page you chose move your
  place; the oath and random pages do not.
- **The lesson**: the Grimoire shows the real page (pdf.js, served locally). The model gets
  only that page's text, explains its core idea in three spoken sentences, then asks two
  questions, one at a time. Your spoken (or typed) answer is judged against the page text.
  Every question, your answer and whether it was right are stored (`questions`).
- **Wrong answers come back**: at the start of a later session, once you have spoken and
  she has answered, she asks again up to two old questions you got wrong (never ones asked
  in the last twelve hours) and shows their pages. A question counts as learned once you
  answer it right.
- **Skipping**: while a question waits, say **"skip"** (or "skip this question", "drop it",
  "next question") and she moves on. An old question you got wrong is then dropped for good;
  a new page's question is only passed over. **"Skip all the old questions"** (or "drop them
  all") drops every old wrong question at once. Typed: `/skip`, `/skip all`. On the Grimoire
  page, the question card has a Skip button, and each wrong question in "Questions asked" has
  "Never ask again" (and "Ask it again" to bring a dropped one back). Dropped questions are
  kept, marked in `dropped_questions`; nothing is deleted.
- While a question waits, the judging call first decides whether what you said answers it.
  Anything else (another subject, a question of your own) gets an ordinary reply, is not
  graded, and the question stays open for later. Spoken commands still work, and "leave the
  page" closes the book. Only PDFs for now (no EPUB).

### The web UI

Open **http://localhost:7700** while she runs. Plain HTML, CSS and JavaScript served from
`ui/` (no framework, no build step: edit a file and reload).

- **Chamber**: her seal (it breathes while she listens, quickens when she speaks, dims while
  she sleeps), her last words and the live transcript, Deafen / Silence / Slumber /
  Close (or Open) the rite, the vigil with its length, a field to speak to her in writing,
  the great work (renamable), the seven seals of the chain, the due oath with Kept / Broken,
  what she knows of you (strike out a fact with two presses), and her nature: voice
  (the voices of the engine in use: Kokoro's English voices, or sanoTTS's two), pace of speech, the microphone (automatic, the system
  default, or one by name, with the one she listens through), whether she speaks first.
- **Grimoire**: the shelf (each book with its pages and your place, scans and unreadable
  files marked; *Read this book*; *Read the shelf again* after adding or changing PDFs), the
  page viewer (back, onward, go to a page), *Read with her*: this page, the next unread, for
  my oath, a random page; her question with a field to answer in writing, and every
  question asked with your answer and her verdict. The Chamber shows a card while a book
  is open.
- **Archive**: every night (NOX I, II, …) with its account, what was sworn, what she learned
  and every word; full-text search over all of it; *Hear it spoken* (she reads the account
  aloud), *Copy it out*, and *Burn this night* (two presses: deletes its words and the facts
  learned in it; the minutes of focused work and the chain of seals are kept).
- While the UI is up, closing the rite does not end the program: the Chamber offers
  **Open the rite** for the next session (or type `/open`). Ctrl-C quits.
- "She answers only my voice" is shown but not built yet.

**Your phone:** set `UI_BIND=0.0.0.0`. At startup she prints a second link,
`https://<your-mac's-ip>:7700/?key=…`; open it once on the phone (the key is then kept in a
cookie; bookmark the page). Without the key other devices are refused. The key is made once
and kept in the database. Whatever the setting, other websites open in your browser cannot
reach her: requests with a foreign origin, or a foreign host name, are refused.

**HTTPS:** reachable from other devices, the UI is served over HTTPS with a self-signed
certificate (a browser opens the mic only on a secure page). It is made on first run for
this machine's name and addresses, kept in the database, and made again if the address
changes. Each browser warns about it once: check that the SHA-256 fingerprint it shows
matches the one printed at startup, then continue. A plain `http://` link to the same port
is redirected to `https://`. On an iPhone, if the mic still will not connect, install the
certificate from `https://<address>:7700/lasthope.crt` and trust it (Settings → General →
About → Certificate Trust Settings). `UI_TLS=on` / `off` overrides the default (HTTPS
exactly when `UI_BIND` is not 127.0.0.1); behind a tunnel that already does HTTPS
(Cloudflare Tunnel), plain HTTP on 127.0.0.1 is enough.

### Commands

Type these in the terminal, in either mode:

```
/mute  /unmute               deafen her (closes the mic) / let her hear again
/stop                        silence her: cut off the current reply
/sleep /wake                 pause / resume listening
/timer start [min]|pause|reset   the vigil (25 min unless told)
/vigil [yesterday] [min]     record a vigil you kept while she was not running (25 min)
/kept  /broken               your verdict on the last oath
/status                      the great work, the chain of seals, the oaths, today's focus
/facts   /forget N           what she knows of you; strike fact N out
/mission [text]              show or rename the great work
/search words                search everything ever said
/end                         close the rite (asks tomorrow's oath; /end again skips it)
/open                        open the next rite (while the web UI keeps her running)
/read [next|oath|random]     read a page with her (the next unread page by default)
/page BOOK PAGE              read the page you choose;  /leave  closes the book
/books   /book N             the shelf; make book N the one you read
/reindex                     look through BOOKS_DIR again for new and changed PDFs
/mic [N|auto|default|name]   list the microphones; choose one (at once, kept across restarts)
```

Ctrl-C closes the session (summary included); a second Ctrl-C quits at once.

## Raspberry Pi

lasthope runs on a Raspberry Pi 3, 4 or 5 with the 64-bit Raspberry Pi OS (Bookworm or
newer; the 32-bit OS is not supported). Use the light engines: Moonshine for the ears and
sanoTTS for the voice. Whisper and Kokoro need more memory and speed than a Pi 3's 1 GB.

Download `lasthope-<version>-aarch64-unknown-linux-gnu-sano.tar.gz` from the
[releases](https://github.com/salva-imm/lasthope/releases) (sanoTTS built in), or build the
same yourself on your Mac (or any machine with Docker) with `scripts/build-pi.sh`
(-> `dist/lasthope-pi-sano.tar.gz`).

On the Pi:

```bash
tar xzf lasthope-*-aarch64-unknown-linux-gnu-sano.tar.gz && cd lasthope-*-sano
cp .env.example .env    # the LLM settings, plus ASR_ENGINE=moonshine, TTS_ENGINE=sano, UI_BIND=0.0.0.0
./lasthope              # first run downloads ~35 MB of models
```

Without a mic on the Pi she starts in browser mode and prints the link: open it on your
laptop or phone, allow the microphone, and that browser becomes her mic and speaker (the browser
warns once about the self-signed certificate: see *HTTPS*). With a USB mic and a
speaker on the Pi, she uses those instead. Measured in an arm64 container: Moonshine
peaks at ~160 MB and Heart nano at ~110 MB, so a Pi 3 has room to spare.

The plain `aarch64-unknown-linux-gnu` release also runs on a Pi, with Kokoro as its voice
(better suited to a Pi 5).

## Builds

GitHub Actions builds and tests every push on Linux (x64 and arm64), macOS and Windows
(`.github/workflows/ci.yml`). Pushing a tag such as `v0.2.0` builds the release archives
for all five targets (both Macs on one runner) and publishes them with their SHA-256 sums
(`.github/workflows/release.yml`). Each platform gets two archives: the standard one, and
`-sano` with the sanoTTS voices built in (GPL-3.0 as a whole, see License). The
macOS builds are not signed: after unpacking, run
`xattr -d com.apple.quarantine lasthope` once, or macOS refuses to open it.

## Tests

```bash
cargo test --release                    # unit tests
cargo test --release -- --ignored       # + Kokoro -> Whisper round trip (needs the models)
cargo test --release --features sano -- --ignored   # + the sanoTTS checks
```

The ignored tests also run the mid-sentence hold and the spoken commands through both
Whisper and Moonshine. The sanoTTS ports were checked against sanoTTS's own Python runtime
on the same phoneme ids (correlation above 0.99999 for both voices); to repeat that, write
its output as `heart/heart-<i>.{ids,f32}` and `amy/ref-<i>.f32` under a folder and run the
ignored tests with `SANO_CHECK_DIR` pointing at it (without it, the comparison is skipped).

## License

lasthope's own code is under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): free to
use, change and share for personal and other non-commercial purposes. Commercial use needs
a separate license from the author; ask through
[GitHub](https://github.com/salva-imm/lasthope).

`src/sano_heart.rs` and `src/sano_amy.rs` are ports of [sanoTTS](https://github.com/ampixa/sanoTTS)
code and stay under the [GPL-3.0](LICENSES/GPL-3.0.txt). They are only compiled with
`--features sano`, and such a build is distributed under the GPL-3.0 as a whole: the
`-sano` release archives carry the GPL (COPYING) instead of the PolyForm license. A
default build contains none of that code.

No models are in this repository. lasthope downloads them from their
authors, and each comes under its own license (Whisper and Moonshine: MIT; Kokoro:
Apache-2.0; Silero VAD: MIT; sanoTTS voices: see sanoTTS). Check those before using a model
commercially.
