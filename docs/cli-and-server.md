# CLI and Server

The OmniVoice Rust port ships two primary user-facing binaries:

- `omnivoice-cli`
- `omnivoice-server`

## CLI Overview

The CLI supports:

- full end-to-end inference
- prompt preparation and inspection
- stage0 token generation
- stage1 decoding
- batch inference

Main commands:

- `infer`
- `infer-batch`
- `prepare-prompt`
- `stage1-prepare`
- `stage1-decode`
- `stage0-generate`
- `stage0-debug`
- `artifacts validate`

## Common Inference Modes

### 1. Auto Voice

No reference audio and no voice-design instruction. The model chooses a voice automatically.

```powershell
cargo run -p omnivoice-cli -- infer `
  --model model `
  --text "Hello, this is an auto voice example." `
  --language en `
  --output out\auto.wav
```

### 2. Voice Clone

Reference audio plus reference text, or reference audio with ASR fallback when `--ref-text` is omitted.
Whisper detects the reference's language; pass `--asr-language <code>` (for example `hi`) to name it when
detection picks the wrong one.

```powershell
cargo run -p omnivoice-cli -- infer `
  --model model `
  --text "This sample should preserve the reference speaking style." `
  --language en `
  --ref-audio ref.wav `
  --ref-text (Get-Content ref_text.txt -Raw) `
  --output out\clone.wav
```

### 3. Voice Design

No reference audio. The speaker is described with `--instruct`.

```powershell
cargo run -p omnivoice-cli -- infer `
  --model model `
  --text "This sample uses a designed voice." `
  --language en `
  --instruct "female, low pitch, british accent" `
  --output out\design.wav
```

## Device and DType Selection

Accepted device values:

- `auto`
- `cpu`
- `cuda`
- `cuda:N`
- `mps`
- `metal`

Accepted dtype values:

- `auto` (default)
- `f32`
- `f16`
- `bf16`

`--dtype` is an optional debug override. You do not need it for normal inference. It does not pick which GGUF file to load and does not unpack quantized weights.

`auto` (default) chooses stage0 activations as:

- safetensors on CPU → `f32`
- GGUF on CPU → `f32` (Candle's quantized `f16` CPU kernel is scalar and much slower)
- safetensors on GPU → `bf16` if the weights are BF16, otherwise `f16`
- GGUF on GPU → `f16` (Candle `QMatMul` kernels accept `f32`/`f16` activations only, not `bf16`)

Weights stay in their file type. codec/stage1 stay `f32` until quantized conv is wired.

Current implementation notes:

- `auto` device prefers `CUDA -> Metal -> CPU`
- CPU-only inference is supported
- GPU acceleration is optional but preferred when available

## Important CPU Note About `--seed`

CPU inference works, but `--seed` is currently not a reliable CPU option in this workspace.

Observed local behavior:

- CPU inference without `--seed`: works
- CPU inference with `--seed`: can fail with `Candle(cannot seed the CPU rng with set_seed)`

Until that is fixed in the port or upstream backend behavior changes, omit `--seed` for CPU runs.

## Batch Inference

`infer-batch` reads a JSONL test list and writes generated WAV files into a result directory.

Useful controls:

- `--batch-size`
- `--batch-duration`
- `--nj-per-gpu`
- `--warmup`

Use this when you want to process multiple samples under one runtime configuration.

## OpenAI-Compatible Server

`omnivoice-server` exposes:

- `GET /`
- `GET /health`
- `GET /v1/models`
- `POST /v1/audio/speech`

Operational behavior:

- `GET /health` returns `200` only after the runtime is ready to serve synthesis requests
- during startup failures or model loading, `GET /health` returns `503`
- all routes can be mounted behind `--base-path`
- browser preflight requests are supported via CORS and `OPTIONS`

Authentication:

- required via `Authorization: Bearer <token>`
- token source: `--api-key` or `OMNIVOICE_API_KEY`

Start the server:

```powershell
$env:OMNIVOICE_API_KEY = "local-dev-token"
cargo run -p omnivoice-server -- `
  --model model `
  --host 127.0.0.1 `
  --port 8000 `
  --base-path /edge `
  --request-timeout-secs 300
```

## `POST /v1/audio/speech`

Base request fields:

- `model`
- `input`
- `voice`
- `response_format`

Transport:

- `application/json`
- `multipart/form-data`

For multipart requests, `ref_audio` can be uploaded as a real file instead of a base64 data URI.

Supported `response_format` values:

- `wav`
- `pcm`
- `mp3`

Optional request extensions accepted by this server:

- `language`
- `duration`
- `speed`
- `ref_text`
- `ref_audio` as a base64 data URI
- `instruct`
- `asr_model`
- `asr_language`
- `seed`
- `num_step`
- `guidance_scale`
- `t_shift`
- `layer_penalty_factor`
- `position_temperature`
- `class_temperature`
- `preprocess_prompt`
- `postprocess_output`
- `denoise`
- `audio_chunk_duration`
- `audio_chunk_threshold`
- `stream_format`

Multipart notes:

- `ref_audio` is accepted as an uploaded audio file and decoded through the existing OmniVoice audio loader
- JSON requests remain backward-compatible and still accept `ref_audio` as a base64 data URI

### Selecting a voice

Start the server with `--voices-config` to let requests name a [voice preset](#voice-preset-toml) as their `voice`:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H "Authorization: Bearer local-dev-token" \
  -H "Content-Type: application/json" \
  -d '{"model": "default", "input": "hello", "voice": "alice"}' \
  -o hello.wav
```

- `voice` is the preset's name, or an object with the name as its `id`, as OpenAI clients send for custom voices. Multipart names such as `123` and `null` are literal strings.
- Fields the request sets itself (`speed`, `language`, `instruct`, `seed`, `num_step`, `response_format` ...) replace those of the preset. Changing `ref_text` or `preprocess_prompt` rebuilds the clone prompt for that request only.
- When the reference has no transcript, changing `asr_model` or providing `asr_language` also rebuilds the prompt. `asr_language` tells Whisper which language the reference speaker used; `language` controls the generated speech.
- A name that is not configured is refused with HTTP 422. The error names the configured voices, and its `param` is `voice`.
- A request without a `voice` uses the first preset that advertises its `language`, else `default_voice`. If the advertised tag (e.g. `de-DE`) isn't a model language, the preset's generation language (e.g. `de`) is retained.
- A request that describes its own speaker uses no preset: one with `ref_audio`, whatever its `voice` says, or one with nonblank `instruct` (or `instructions`) but no `voice`.

For the same speaker in every request, give the preset a `reference`. `instruct` alone describes a kind of voice, and each request may get another speaker that fits it.

Without `--voices-config`, `voice` is accepted for compatibility with OpenAI clients and ignored: the model picks a voice, another one for each request.

Example request:

```json
{
  "model": "default",
  "input": "hello",
  "voice": "alloy",
  "response_format": "wav",
  "language": "en",
  "speed": 1.0,
  "instruct": "female, low pitch, british accent",
  "num_step": 16
}
```

Example multipart request:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H "Authorization: Bearer local-dev-token" \
  -F model=default \
  -F input="hello" \
  -F voice=alloy \
  -F language=en \
  -F ref_text="reference text" \
  -F ref_audio=@ref.wav \
  -F response_format=wav
```

Server behavior is tested against the OpenAI-compatible surface in [crates/omnivoice-server/tests/openai_server.rs](../crates/omnivoice-server/tests/openai_server.rs).

## Wyoming Server and Home Assistant

`omnivoice-server` can expose a native [Wyoming protocol](https://github.com/OHF-Voice/wyoming) TTS service on a second TCP port while keeping the OpenAI endpoint unchanged. Both protocols share the same loaded model, request limit, timeout, and inference lock.

Enable Wyoming with `--wyoming-port`. It is disabled when the option is omitted, so existing deployments do not acquire another listening port.

```bash
omnivoice-server \
  --model model \
  --host 0.0.0.0 \
  --port 8000 \
  --wyoming-port 10200 \
  --voices-config /etc/omnivoice/voices.toml \
  --api-key local-dev-token
```

On NixOS, `services.omnivoice.wyoming` and `services.omnivoice.voices` configure the same thing declaratively; see [NixOS Module](./nixos.md).

`--wyoming-host` may be used when Wyoming should bind a different interface. It defaults to the value of `--host`. Wyoming does not define authentication, so expose its port only to trusted networks.

If `--voices-config` is omitted, Wyoming advertises a single `default` auto voice. With a config, all configured presets are advertised to Home Assistant. The option works without Wyoming too: the same presets are the voices of the OpenAI endpoint ([Selecting a voice](#selecting-a-voice)).

### Voice Preset TOML

The requested array-of-tables form is supported. TOML paths must be quoted:

```toml
default_voice = "alice"
languages = ["en"]

[[voice.alice]]
description = "Alice"
reference = "./references/alice.wav"
reference_text = "This is what was said by the reference voice."
language = "en"
speed = 1.0
num_step = 32
guidance_scale = 2.0

[[voice.alice-fast]]
description = "Alice (fast)"
reference = "./references/alice.wav"
reference_text = "This is what was said by the reference voice."
language = "en"
speed = 1.2
num_step = 16
```

Relative reference paths are resolved relative to the TOML file. Reference audio is decoded when the config is loaded, and clone prompts are prepared once during model startup instead of being rebuilt for every request.

Exactly one `[[voice.<name>]]` table is allowed for each exposed name. Use separate names such as `alice-fast` and `alice-slow` for variants that should be selectable in Home Assistant.

Per-voice fields:

- `description`
- `languages`: language tags advertised to Home Assistant
- `language`: OmniVoice generation language
- `reference`: reference audio file path
- `reference_text`, with `ref_text` accepted as an alias
- `ref_audio`: base64 data URI alternative to `reference`
- `duration`
- `speed`
- `instruct`
- `asr_model`
- `seed`
- `num_step`
- `guidance_scale`
- `t_shift`
- `layer_penalty_factor`
- `position_temperature`
- `class_temperature`
- `preprocess_prompt`
- `postprocess_output`
- `denoise`
- `audio_chunk_duration`
- `audio_chunk_threshold`
- `response_format`
- `stream_format`

`response_format` and `stream_format` apply to requests of the OpenAI endpoint that do not set them. Wyoming itself always transports mono PCM16 through `audio-start`, `audio-chunk`, and `audio-stop` events, so those two HTTP transport settings do not change Wyoming output.

Home Assistant's Wyoming integration transports voice, language, and optional speaker selections, but not arbitrary OmniVoice generation parameters. Define multiple named presets when settings such as speed or guidance should be selectable. After changing the TOML, restart `omnivoice-server` and reload the Wyoming integration so Home Assistant refreshes its advertised voices.

The server advertises `supports_synthesize_streaming = false` because OmniVoice currently returns complete generated audio. Audio is still emitted in bounded Wyoming PCM chunks after synthesis. Wire-level behavior is covered by [crates/omnivoice-server/tests/wyoming_server.rs](../crates/omnivoice-server/tests/wyoming_server.rs).
