#!/usr/bin/env bash
# Build lasthope for a Raspberry Pi (3, 4 or 5 with the 64-bit Raspberry Pi
# OS) with the sanoTTS voices, from your working copy (the releases carry the
# same as lasthope-<version>-aarch64-unknown-linux-gnu-sano), with Docker. Apple silicon (or any arm64 machine) builds natively; on x86 Docker
# emulates arm64, which works but is slow.
#
#   scripts/build-pi.sh      ->  dist/lasthope-pi-sano.tar.gz
#
# Copy that to the Pi, unpack it, and run ./lasthope from its folder.
set -euo pipefail
cd "$(dirname "$0")/.."
name=lasthope-pi-sano
mkdir -p "dist/$name"

docker run --rm --platform linux/arm64 \
  -v "$PWD":/src:ro -v "$PWD/dist/$name":/out \
  -v lasthope-pi-target:/build -v lasthope-pi-cargo:/usr/local/cargo/registry \
  -e CARGO_TARGET_DIR=/build -w /src rust:1-bookworm bash -c '
    set -e
    apt-get update -qq && apt-get install -y -qq libasound2-dev libssl-dev pkg-config >/dev/null
    cargo build --release --locked --features sano
    cp /build/release/lasthope /out/'

cp -R ui persona.md corrections.txt .env.example readme.md LICENSE.md LICENSES "dist/$name/"
tar czf "dist/$name.tar.gz" -C dist "$name"
echo "built dist/$name.tar.gz (sanoTTS included: GPL-3.0 as a whole)"
