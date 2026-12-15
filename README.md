# VibeSpec

VibeSpec is an AI-powered voice and text assistant that helps you create API definitions using TypeSpec from natural language descriptions. It supports **GCP (Vertex AI)**, **Gemini Developer API**, and **Azure OpenAI + Azure Speech**, with free offline neural text-to-speech powered by **Kokoro ONNX**.

```
 _    ___ __        _____
| |  / (_) /_  ___ / ___/____  ___  _____
| | / / / __ \/ _ \\__ \/ __ \/ _ \/ ___/
| |/ / / /_/ /  __/__/ / /_/ /  __/ /__
|___/_/_.___/\___/____/ .___/\___/\___/
                     /_/
```

## Features

- **Multi-Cloud Support**: Switch between `--provider gcp` (Vertex AI), `--provider gemini` (AI Studio API key), and `--provider azure` (Azure OpenAI + Azure Speech).
- **Voice & Text Input**: Speak naturally into your microphone (adaptive noise calibration with Enter-to-stop on GCP/Gemini, or Azure Speech SDK on Azure) or pass `--text`.
- **Offline Neural Text-to-Speech**: Uses `kokoro-onnx` locally (auto-cached in `~/.cache/vibespec/kokoro/` on first run), with automatic fallback to OS speech (`say` on macOS, `pyttsx3` elsewhere).
- **Live Streaming & Pipelined Speech**: Streams responses live to the terminal and pipelines Kokoro TTS sentence-by-sentence while the model is still generating—stripping markdown and skipping code fences automatically.
- **Direct `.tsp` File Output**: Saves generated TypeSpec specs into `output/<service>.tsp` (updating the same file in place on revisions) and confirms aloud whether the spec will do or needs changes.
- **Pre-Demo Preflight (`--check`)**: Verifies auth, model reachability, microphone signal, and TTS before a live demo.
- **Exit Command**: Type `exitnow` or say `"exit now"` to end the session.

## Prerequisites

- **Python 3.11+**
- One of:
  - **GCP (Vertex AI)**: A GCP project with Vertex AI enabled (`aiplatform.googleapis.com`) and ADC (`gcloud auth application-default login`)
  - **Gemini API (quick local testing)**: A `GEMINI_API_KEY`
  - **Azure**: Azure OpenAI access and Azure Cognitive Services Speech SDK credentials

## Setup

1. Create a virtual environment and install dependencies for your provider(s):

   ```bash
   # GCP / Gemini + offline Kokoro TTS
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python -e ".[gcp,tts]"

   # Azure + offline Kokoro TTS
   uv pip install --python .venv/bin/python -e ".[azure,tts]"

   # Everything (Azure + GCP + TTS + tests)
   uv pip install --python .venv/bin/python -e ".[all,dev]"
   ```

2. Copy `.env.example` to `.env` and fill in the variables for your provider:

   ```bash
   cp .env.example .env
   ```

   **GCP / Vertex AI (`--provider gcp`):**
   ```env
   GOOGLE_CLOUD_PROJECT=your_gcp_project_id
   GOOGLE_CLOUD_LOCATION=us-central1
   GCP_MODEL=gemini-2.5-flash
   ```
   Authenticate locally once:
   ```bash
   gcloud auth application-default login
   ```

   **Gemini Developer API (`--provider gemini`):**
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   ```

   **Azure (`--provider azure`):**
   ```env
   AZURE_OPENAI_API_ENDPOINT=https://your-resource.openai.azure.com/
   AZURE_OPENAI_API_KEY=your_azure_openai_key
   AZURE_OPENAI_API_VERSION=2024-06-01
   AZURE_OPENAI_DEPLOYMENT=gpt-4o
   SPEECH_KEY=your_azure_speech_key
   SPEECH_REGION=eastus
   ```

## Usage

Run a quick pre-demo preflight check:

```bash
.venv/bin/python vibespec.py --provider gcp --check
```

Start VibeSpec:

```bash
# GCP (Vertex AI) with voice input and offline Kokoro TTS
.venv/bin/python vibespec.py --provider gcp

# Quick local testing with a Gemini API key (voice or text)
.venv/bin/python vibespec.py --provider gemini
.venv/bin/python vibespec.py --provider gemini --text

# Azure OpenAI + Azure Speech (default if VIBESPEC_PROVIDER is unset)
.venv/bin/python vibespec.py --provider azure

# Override model, output directory, or TTS engine
.venv/bin/python vibespec.py --provider gcp --model gemini-2.5-pro
.venv/bin/python vibespec.py --provider gemini --output-dir specs
.venv/bin/python vibespec.py --provider gcp --tts os     # macOS say / pyttsx3
.venv/bin/python vibespec.py --provider gcp --tts none   # silent mode
```

### Live Demo Tips (GCP / Gemini Voice)

- VibeSpec calibrates to ambient room noise for ~0.2 s at the start of each turn, downsamples high-rate USB mics (e.g., 48 kHz) to 16 kHz for faster uploads, and stops automatically after ~1.2 s of trailing silence (tunable via `VIBESPEC_SILENCE_SEC`).
- In a noisy room, press **Enter** at any time while speaking to stop recording immediately and submit your prompt.
- Keep `output/<service>.tsp` open in your editor during a demo—revisions overwrite the same file in place while VibeSpec confirms aloud whether the spec will do or needs changes.
- On the first run with `--tts kokoro`, VibeSpec downloads `kokoro-v1.0.onnx` and `voices-v1.0.bin` (~336 MB total) to `~/.cache/vibespec/kokoro/`. Run `--check` once before your demo so the cache is warm.
- `gemini-2.5-flash` defaults to `thinking_budget=0` for snappy conversational latency (override via `GCP_THINKING_BUDGET`).

## Running Tests

```bash
.venv/bin/pytest -v
```

## Troubleshooting

- **macOS microphone returns silence**: Grant Microphone permission to your Terminal or IDE in **System Settings > Privacy & Security > Microphone**, then verify with `--check`.
- **GCP auth errors**: Run `gcloud auth application-default login` (or set `GOOGLE_APPLICATION_CREDENTIALS`) and ensure the Vertex AI API (`aiplatform.googleapis.com`) is enabled.
- **Kokoro TTS unavailable**: VibeSpec automatically falls back to native OS speech (`say` on macOS, `pyttsx3` elsewhere) if Kokoro cannot initialize.

## License

[MIT License](LICENSE)
