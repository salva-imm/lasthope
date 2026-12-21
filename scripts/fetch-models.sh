#!/usr/bin/env bash
# Download the local speech models. Safe to re-run: anything present is skipped.
#
#   scripts/fetch-models.sh          what .env asks for (ASR_ENGINE, TTS_ENGINE;
#                                    Whisper and Kokoro when unset)
#   scripts/fetch-models.sh all      every engine
#   scripts/fetch-models.sh light    Moonshine Tiny + sanoTTS only (~33 MB download)
#
# Sizes on disk: Whisper small.en ~350 MB (int8), Kokoro ~380 MB,
# Moonshine Tiny ~42 MB, sanoTTS (Heart nano + Amy) ~3 MB, Silero VAD 0.6 MB.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=https://github.com/k2-fsa/sherpa-onnx/releases/download
SANO=https://github.com/Ampixa/sanoTTS/releases/download
MOONSHINE=sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27

setting() { # $1 = key: the environment, then .env, lowercased
  local v="${!1:-}"
  if [ -z "$v" ] && [ -f .env ]; then
    v=$(grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" .env | tail -1 | cut -d= -f2- | tr -d "\"' " || true)
  fi
  echo "$v" | tr '[:upper:]' '[:lower:]'
}

case "${1:-}" in
  all)   ASR="whisper moonshine"; TTS="kokoro sano" ;;
  light) ASR=moonshine; TTS=sano ;;
  "")    ASR=$(setting ASR_ENGINE); TTS=$(setting TTS_ENGINE)
         ASR=${ASR:-whisper}; TTS=${TTS:-kokoro} ;;
  *)     echo "usage: $0 [all|light]" >&2; exit 2 ;;
esac

mkdir -p models

for engine in $TTS; do case "$engine" in
  kokoro)
    if [ ! -f kokoro-multi-lang-v1_0/model.onnx ]; then
      echo "voice: Kokoro multi-lang v1.0"
      curl -fL "$BASE/tts-models/kokoro-multi-lang-v1_0.tar.bz2" | tar xj
    fi ;;
  sano|sanotts)
    if [ ! -f models/sano/heart-nano/front_q8.bin ]; then
      echo "voice: sanoTTS Heart nano"
      mkdir -p models/sano/heart-nano
      curl -fL "$SANO/voices-v2/heartnano-f16-s48k65.tar.gz" | tar xz -C models/sano/heart-nano
    fi
    if [ ! -f models/sano/amy/manifest.json ]; then
      echo "voice: sanoTTS Amy"
      mkdir -p models/sano/amy
      curl -fL "$SANO/voices-v1/amy-en-1p46m.tar.gz" | tar xz -C models/sano/amy
    fi ;;
  *) echo "unknown TTS_ENGINE $engine" >&2; exit 2 ;;
esac; done

for engine in $ASR; do case "$engine" in
  whisper)
    if [ ! -f models/sherpa-onnx-whisper-small.en/small.en-encoder.int8.onnx ]; then
      echo "ears: Whisper small.en (int8)"
      curl -fL "$BASE/asr-models/sherpa-onnx-whisper-small.en.tar.bz2" | tar xj -C models
      # only the int8 models are used; drop the full-precision copies (~900 MB)
      rm -f models/sherpa-onnx-whisper-small.en/small.en-{encoder,decoder}.onnx
    fi ;;
  moonshine)
    if [ ! -f "models/$MOONSHINE/encoder_model.ort" ]; then
      echo "ears: Moonshine Tiny (English)"
      curl -fL "$BASE/asr-models/$MOONSHINE.tar.bz2" | tar xj -C models
    fi ;;
  *) echo "unknown ASR_ENGINE $engine" >&2; exit 2 ;;
esac; done

if [ ! -f models/silero_vad.onnx ]; then
  echo "ears: Silero VAD"
  curl -fL -o models/silero_vad.onnx "$BASE/asr-models/silero_vad.onnx"
fi

echo "models ready"
