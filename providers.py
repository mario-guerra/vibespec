"""Cloud LLM, Speech-to-Text, and Text-to-Speech providers for VibeSpec."""

from __future__ import annotations

import collections
import io
import os
import queue
import select
import ssl
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Iterator, Protocol

KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"

TRANSCRIPTION_PROMPT = (
    "Transcribe the user's spoken audio accurately into plain text. "
    "Preserve API design and TypeSpec terminology such as TypeSpec, OpenAPI, "
    "Swagger, CRUD, REST, JSON, HTTP, int32, int64, utcDateTime, @service, "
    "@server, @route, @body, @path, @query, @header, @error, and exit now. "
    "Output only the spoken words with no commentary or markdown. "
    "If there is no intelligible speech, output an empty string."
)


class ProviderConfigError(RuntimeError):
    """Raised when required configuration or optional packages are missing."""


class ProviderCallError(RuntimeError):
    """Raised when an upstream provider call fails."""


class LLMProvider(Protocol):
    name: str
    model: str

    def stream_chat(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> Iterator[str]: ...

    def check_connection(self) -> str: ...


class SpeechProvider(Protocol):
    name: str

    def listen(self) -> str | None: ...

    def check_microphone(self) -> str: ...


class TTSProvider(Protocol):
    name: str

    def speak(self, text: str) -> None: ...


# ---------------------------------------------------------------------------
# LLM Providers
# ---------------------------------------------------------------------------


class AzureOpenAIProvider:
    """Azure OpenAI chat completions provider."""

    name = "azure"

    def __init__(self, model: str | None = None, max_retries: int = 3):
        try:
            from openai import (
                APIConnectionError,
                APITimeoutError,
                AzureOpenAI,
                InternalServerError,
                RateLimitError,
            )
        except ImportError as exc:
            raise ProviderConfigError(
                "Azure OpenAI SDK is not installed. Run: pip install -e '.[azure]'"
            ) from exc

        endpoint = os.getenv("AZURE_OPENAI_API_ENDPOINT")
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        missing = [
            name
            for name, value in [
                ("AZURE_OPENAI_API_ENDPOINT", endpoint),
                ("AZURE_OPENAI_API_KEY", api_key),
                ("AZURE_OPENAI_API_VERSION", api_version),
            ]
            if not value
        ]
        if missing:
            raise ProviderConfigError(
                f"Missing required Azure OpenAI environment variable(s): {', '.join(missing)}"
            )

        self.model = model or os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4o"
        self.max_retries = max_retries
        self._retryable = (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            InternalServerError,
        )
        self._client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )

    def stream_chat(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> Iterator[str]:
        messages = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_message},
        ]
        stream = None
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                stream = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    stream=True,
                )
                break
            except self._retryable as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    print(
                        f"Connection error: {exc}. Retrying ({attempt + 1}/{self.max_retries})..."
                    )
                    time.sleep(attempt + 1)
        if stream is None:
            raise ProviderCallError(
                f"Azure OpenAI failed after {self.max_retries} attempts: {last_err}"
            )

        try:
            for chunk in stream:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
        except Exception as exc:
            raise ProviderCallError(f"Azure OpenAI stream interrupted: {exc}") from exc

    def check_connection(self) -> str:
        reply = "".join(self.stream_chat("Be brief.", [], "Reply with OK.")).strip()
        return f"Azure OpenAI ({self.model}) reachable: {reply[:40]}"


class GoogleGenAIProvider:
    """Google GenAI provider supporting Vertex AI (GCP) and Gemini Developer API."""

    def __init__(
        self,
        mode: str = "gcp",
        model: str | None = None,
        max_retries: int = 3,
    ):
        if mode not in {"gcp", "gemini"}:
            raise ProviderConfigError(f"Unsupported Google provider mode: {mode}")

        try:
            from google import genai
            from google.genai import errors, types
        except ImportError as exc:
            raise ProviderConfigError(
                "google-genai SDK is not installed. Run: pip install -e '.[gcp]'"
            ) from exc

        self.name = mode
        self.max_retries = max_retries
        self._types = types
        self._api_error = errors.APIError
        self._thinking_budget = self._resolve_thinking_budget()

        if mode == "gcp":
            project = os.getenv("GOOGLE_CLOUD_PROJECT")
            location = os.getenv("GOOGLE_CLOUD_LOCATION") or "us-central1"
            if not project:
                raise ProviderConfigError(
                    "Missing GOOGLE_CLOUD_PROJECT for Vertex AI (--provider gcp). "
                    "Set GOOGLE_CLOUD_PROJECT in .env and run: gcloud auth application-default login"
                )
            self.model = model or os.getenv("GCP_MODEL") or "gemini-2.5-flash"
            try:
                self._client = genai.Client(
                    vertexai=True,
                    project=project,
                    location=location,
                )
            except Exception as exc:
                raise ProviderConfigError(
                    f"Failed to initialize Vertex AI client: {exc}. "
                    "Run `gcloud auth application-default login` or set GOOGLE_APPLICATION_CREDENTIALS."
                ) from exc
        else:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ProviderConfigError(
                    "Missing GEMINI_API_KEY for Gemini Developer API (--provider gemini). "
                    "Set GEMINI_API_KEY in .env."
                )
            self.model = model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
            self._client = genai.Client(api_key=api_key)

    @property
    def client(self):
        return self._client

    def _resolve_thinking_budget(self) -> int | None:
        raw = os.getenv("GCP_THINKING_BUDGET")
        if raw is not None and raw.strip() != "":
            return int(raw)
        return None

    def _chat_thinking_config(self):
        # Disable thinking by default on Flash models for snappy voice latency;
        # Pro models reject thinking_budget=0 unless explicitly configured.
        if self._thinking_budget is not None:
            return self._types.ThinkingConfig(thinking_budget=self._thinking_budget)
        if "flash" in self.model.lower():
            return self._types.ThinkingConfig(thinking_budget=0)
        return None

    def _to_contents(
        self, history: list[dict[str, str]], user_message: str
    ) -> list:
        contents = []
        for turn in history:
            role = "model" if turn["role"] == "assistant" else "user"
            contents.append(
                self._types.Content(
                    role=role,
                    parts=[self._types.Part.from_text(text=turn["content"])],
                )
            )
        contents.append(
            self._types.Content(
                role="user",
                parts=[self._types.Part.from_text(text=user_message)],
            )
        )
        return contents

    def _is_retryable(self, exc: Exception) -> bool:
        if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            return True
        if isinstance(exc, self._api_error):
            code = getattr(exc, "code", None)
            return code in {429, 500, 502, 503, 504}
        return False

    def stream_chat(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> Iterator[str]:
        contents = self._to_contents(history, user_message)
        config_kwargs = {"system_instruction": system_prompt}
        thinking_cfg = self._chat_thinking_config()
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg
        config = self._types.GenerateContentConfig(**config_kwargs)

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            emitted = False
            try:
                stream = self._client.models.generate_content_stream(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if text:
                        emitted = True
                        yield text
                return
            except Exception as exc:
                last_err = exc
                if emitted or not self._is_retryable(exc) or attempt + 1 >= self.max_retries:
                    raise ProviderCallError(
                        f"Google GenAI ({self.name}) error: {exc}"
                    ) from exc
                print(
                    f"Connection error: {exc}. Retrying ({attempt + 1}/{self.max_retries})..."
                )
                time.sleep(attempt + 1)

        raise ProviderCallError(
            f"Google GenAI ({self.name}) failed after {self.max_retries} attempts: {last_err}"
        )

    def check_connection(self) -> str:
        reply = "".join(self.stream_chat("Be brief.", [], "Reply with OK.")).strip()
        return f"Google GenAI [{self.name}] ({self.model}) reachable: {reply[:40]}"


# ---------------------------------------------------------------------------
# Speech-to-Text Providers
# ---------------------------------------------------------------------------


class AzureSpeechProvider:
    """Azure Cognitive Services microphone speech-to-text provider."""

    name = "azure"

    def __init__(self):
        try:
            import azure.cognitiveservices.speech as speechsdk
        except ImportError as exc:
            raise ProviderConfigError(
                "Azure Speech SDK is not installed. Run: pip install -e '.[azure]'"
            ) from exc

        speech_key = os.getenv("SPEECH_KEY")
        speech_region = os.getenv("SPEECH_REGION")
        missing = [
            name
            for name, value in [("SPEECH_KEY", speech_key), ("SPEECH_REGION", speech_region)]
            if not value
        ]
        if missing:
            raise ProviderConfigError(
                f"Missing required Azure Speech environment variable(s): {', '.join(missing)}"
            )

        self._speechsdk = speechsdk
        self._speech_key = speech_key
        self._speech_region = speech_region

    def listen(self) -> str | None:
        speechsdk = self._speechsdk
        speech_config = speechsdk.SpeechConfig(
            subscription=self._speech_key, region=self._speech_region
        )
        speech_config.speech_recognition_language = "en-US"
        speech_config.set_property(
            speechsdk.PropertyId.SpeechServiceConnection_EndSilenceTimeoutMs, "6000"
        )

        audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config, audio_config=audio_config
        )

        print("Speak into your microphone.")
        result = recognizer.recognize_once_async().get()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return result.text
        if result.reason == speechsdk.ResultReason.NoMatch:
            print(f"No speech could be recognized: {result.no_match_details}")
            return None
        if result.reason == speechsdk.ResultReason.Canceled:
            details = result.cancellation_details
            print(f"Speech Recognition canceled: {details.reason}")
            if details.reason == speechsdk.CancellationReason.Error:
                print(f"Error details: {details.error_details}")
                print("Did you set the speech resource key and region values?")
        return None

    def check_microphone(self) -> str:
        return f"Azure Speech configured (region={self._speech_region})"


def downsample_pcm16(
    pcm_bytes: bytes, src_rate: int, dst_rate: int = 16000
) -> tuple[bytes, int]:
    """Downsample mono 16-bit PCM to 16 kHz to shrink upload payloads ~3x."""
    if src_rate <= dst_rate or not pcm_bytes:
        return pcm_bytes, src_rate
    import numpy as np

    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size == 0:
        return pcm_bytes, src_rate
    if src_rate % dst_rate == 0:
        step = src_rate // dst_rate
        resampled = samples[::step]
    else:
        ratio = dst_rate / src_rate
        new_len = max(1, int(round(samples.size * ratio)))
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        resampled = np.interp(x_new, x_old, samples.astype(np.float32)).astype(np.int16)
    return resampled.tobytes(), dst_rate


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
    """Wrap raw 16-bit signed PCM bytes into an in-memory WAV buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)  # 16-bit PCM
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buf.getvalue()


def _enter_pressed_nonblocking() -> bool:
    """Return True if the user pressed Enter on an interactive stdin."""
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return False
        if sys.platform == "win32":
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                return ch in ("\r", "\n")
            return False
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if ready:
            sys.stdin.readline()
            return True
    except Exception:
        return False
    return False


class GeminiAudioSpeechProvider:
    """Microphone capture (sounddevice) + fast Gemini Flash audio transcription."""

    name = "gemini-audio"

    def __init__(
        self,
        genai_provider: GoogleGenAIProvider,
        stt_model: str | None = None,
        start_timeout_sec: float = 10.0,
        silence_timeout_sec: float | None = None,
        max_record_sec: float = 60.0,
    ):
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise ProviderConfigError(
                "Audio capture dependencies missing. Run: pip install sounddevice numpy"
            ) from exc

        from google.genai import types

        self._np = np
        self._sd = sd
        self._types = types
        self._client = genai_provider.client
        self.stt_model = stt_model or os.getenv("GEMINI_STT_MODEL") or "gemini-2.5-flash"
        self.start_timeout_sec = start_timeout_sec
        self.silence_timeout_sec = (
            silence_timeout_sec
            if silence_timeout_sec is not None
            else float(os.getenv("VIBESPEC_SILENCE_SEC") or "1.2")
        )
        self.max_record_sec = max_record_sec

    def _probe_input_device(self) -> tuple[int, str]:
        try:
            info = self._sd.query_devices(kind="input")
            rate = int(info.get("default_samplerate", 16000))
            name = str(info.get("name", "default"))
            if rate >= 8000:
                return rate, name
        except Exception:
            pass
        return 16000, "default"

    def _probe_sample_rate(self) -> int:
        rate, _ = self._probe_input_device()
        return rate

    def _block_rms(self, raw_bytes: bytes) -> float:
        samples = self._np.frombuffer(raw_bytes, dtype=self._np.int16).astype(
            self._np.float32
        )
        if samples.size == 0:
            return 0.0
        return float(self._np.sqrt(self._np.mean(samples * samples)))

    def _record_utterance(self) -> tuple[bytes, int] | None:
        sample_rate = self._probe_sample_rate()
        block_duration = 0.1  # 100 ms chunks
        block_frames = int(sample_rate * block_duration)
        audio_queue: queue.Queue[bytes] = queue.Queue()

        def callback(indata, frames, time_info, status):
            audio_queue.put(bytes(indata))

        calibration_blocks = 2  # 0.2 s ambient noise sampling
        pre_roll: collections.deque[bytes] = collections.deque(maxlen=4)
        all_chunks: list[bytes] = []
        speech_chunks: list[bytes] = []

        noise_samples: list[float] = []
        speech_threshold = 400.0
        calibrated = False
        speech_started = False
        peak_rms = 0.0
        silent_blocks = 0
        silence_blocks_needed = max(1, int(self.silence_timeout_sec / block_duration))
        max_blocks = max(1, int(self.max_record_sec / block_duration))

        print("Listening... (speak naturally, or press Enter when done)")
        start_time = time.monotonic()

        with self._sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=block_frames,
            channels=1,
            dtype="int16",
            callback=callback,
        ):
            while True:
                if _enter_pressed_nonblocking():
                    break

                try:
                    chunk = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    if not speech_started and (time.monotonic() - start_time) > self.start_timeout_sec:
                        break
                    continue

                rms = self._block_rms(chunk)
                if rms > peak_rms:
                    peak_rms = rms

                if not calibrated:
                    noise_samples.append(rms)
                    pre_roll.append(chunk)
                    if len(noise_samples) >= calibration_blocks:
                        noise_floor = sum(noise_samples) / len(noise_samples)
                        # Adaptive threshold bounded so quiet and moderately noisy rooms both work
                        speech_threshold = min(max(noise_floor * 2.8, 300.0), 3500.0)
                        calibrated = True
                    continue

                all_chunks.append(chunk)

                if not speech_started:
                    pre_roll.append(chunk)
                    if rms >= speech_threshold:
                        speech_started = True
                        speech_chunks.extend(pre_roll)
                        silent_blocks = 0
                        print(
                            f"Recording... (pause ~{self.silence_timeout_sec:.1f}s or press Enter to stop)"
                        )
                    elif (time.monotonic() - start_time) > self.start_timeout_sec:
                        break
                else:
                    speech_chunks.append(chunk)
                    if rms < speech_threshold * 0.75:
                        silent_blocks += 1
                    else:
                        silent_blocks = 0

                    if silent_blocks >= silence_blocks_needed or len(speech_chunks) >= max_blocks:
                        break

        if peak_rms == 0.0:
            print(
                "Warning: Microphone captured pure silence (all zeros). "
                "On macOS, grant Microphone permission to your Terminal/IDE in "
                "System Settings > Privacy & Security > Microphone."
            )
            return None

        chosen = speech_chunks if speech_started else all_chunks
        if not chosen or (not speech_started and len(chosen) < 5):
            return None

        return b"".join(chosen), sample_rate

    def transcribe_wav(self, wav_bytes: bytes) -> str | None:
        config = self._types.GenerateContentConfig(
            temperature=0.0,
            thinking_config=self._types.ThinkingConfig(thinking_budget=0),
        )
        response = self._client.models.generate_content(
            model=self.stt_model,
            contents=[
                TRANSCRIPTION_PROMPT,
                self._types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ],
            config=config,
        )
        text = (getattr(response, "text", None) or "").strip()
        return text or None

    def listen(self) -> str | None:
        try:
            recorded = self._record_utterance()
        except Exception as exc:
            print(f"Microphone capture error: {exc}")
            return None
        if not recorded:
            return None
        pcm_bytes, sample_rate = recorded
        pcm_bytes, sample_rate = downsample_pcm16(pcm_bytes, sample_rate, dst_rate=16000)
        wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
        try:
            return self.transcribe_wav(wav_bytes)
        except Exception as exc:
            print(f"Speech transcription error: {exc}")
            return None

    def check_microphone(self) -> str:
        sample_rate, device_name = self._probe_input_device()
        frames = int(sample_rate * 0.5)
        recording = self._sd.rec(
            frames, samplerate=sample_rate, channels=1, dtype="int16", blocking=True
        )
        rms = float(self._np.sqrt(self._np.mean(recording.astype(self._np.float32) ** 2)))
        if rms == 0.0:
            raise ProviderCallError(
                f"Microphone '{device_name}' returned pure zeros. "
                "Grant Microphone access to your Terminal/IDE in "
                "System Settings > Privacy & Security > Microphone, or check your default input device."
            )
        return f"Microphone '{device_name}' OK (sample_rate={sample_rate}Hz, ambient_rms={rms:.1f})"


# ---------------------------------------------------------------------------
# Text-to-Speech Providers
# ---------------------------------------------------------------------------


class NullTTSProvider:
    """Silent TTS provider for --tts none."""

    name = "none"

    def speak(self, text: str) -> None:
        return


class OSTTSProvider:
    """Zero-download OS speech synthesis (macOS `say`, pyttsx3 elsewhere)."""

    name = "os"

    def __init__(self, voice: str | None = None, rate: int = 200):
        self.voice = voice
        self.rate = rate
        self._engine = None
        if sys.platform != "darwin":
            self._init_pyttsx3()

    def _init_pyttsx3(self) -> None:
        try:
            import pyttsx3
        except ImportError as exc:
            raise ProviderConfigError(
                "pyttsx3 is not installed for OS TTS fallback. Run: pip install pyttsx3"
            ) from exc

        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        chosen_id = None
        if self.voice:
            for v in voices:
                if self.voice.lower() in (v.name or "").lower() or self.voice == v.id:
                    chosen_id = v.id
                    break
        if not chosen_id:
            for v in voices:
                langs = " ".join(str(x) for x in (getattr(v, "languages", []) or []))
                if "en" in langs.lower() or "english" in (v.name or "").lower():
                    chosen_id = v.id
                    break
        if chosen_id:
            try:
                engine.setProperty("voice", chosen_id)
            except Exception:
                pass
        try:
            engine.setProperty("rate", self.rate)
        except Exception:
            pass
        self._engine = engine

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        if sys.platform == "darwin":
            cmd = ["say", "-r", str(self.rate)]
            if self.voice:
                cmd.extend(["-v", self.voice])
            cmd.append(text)
            subprocess.run(cmd, check=False)
        elif self._engine is not None:
            self._engine.say(text)
            self._engine.runAndWait()


def _build_ssl_context() -> ssl.SSLContext:
    """Create an SSL context using certifi CA bundle when available (fixes python.org macOS SSL)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download_file_atomic(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} to {dest.parent} ...")
    try:
        ssl_ctx = _build_ssl_context()
        with urllib.request.urlopen(url, timeout=60, context=ssl_ctx) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    print(f"\r  {dest.name}: {pct}% ({downloaded // (1024 * 1024)} MB)", end="", flush=True)
        if total:
            print()
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class KokoroTTSProvider:
    """Offline neural TTS powered by kokoro-onnx and sounddevice."""

    name = "kokoro"

    def __init__(
        self,
        voice: str | None = None,
        speed: float | None = None,
        cache_dir: Path | None = None,
    ):
        try:
            import sounddevice as sd
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise ProviderConfigError(
                "kokoro-onnx or sounddevice is not installed. Run: pip install -e '.[tts]'"
            ) from exc

        self._sd = sd
        self.voice = voice or os.getenv("KOKORO_VOICE") or "af_heart"
        self.speed = (
            speed if speed is not None else float(os.getenv("KOKORO_SPEED", "1.12"))
        )

        base_dir = Path(
            cache_dir
            or os.getenv("KOKORO_CACHE_DIR")
            or (Path.home() / ".cache" / "vibespec" / "kokoro")
        )
        model_path = Path(
            os.getenv("KOKORO_MODEL_PATH") or (base_dir / KOKORO_MODEL_FILENAME)
        )
        voices_path = Path(
            os.getenv("KOKORO_VOICES_PATH") or (base_dir / KOKORO_VOICES_FILENAME)
        )

        if not model_path.exists():
            _download_file_atomic(
                f"{KOKORO_RELEASE_BASE}/{KOKORO_MODEL_FILENAME}", model_path
            )
        if not voices_path.exists():
            _download_file_atomic(
                f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILENAME}", voices_path
            )

        self._kokoro = Kokoro(str(model_path), str(voices_path))

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        samples, sample_rate = self._kokoro.create(
            text, voice=self.voice, speed=self.speed, lang="en-us"
        )
        self._sd.play(samples, sample_rate)
        self._sd.wait()


class FallbackTTSProvider:
    """Uses primary TTS and seamlessly falls back to OS TTS if primary fails."""

    def __init__(self, primary: TTSProvider, fallback: TTSProvider):
        self._primary: TTSProvider | None = primary
        self._fallback = fallback
        self.name = primary.name

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        if self._primary is not None:
            try:
                self._primary.speak(text)
                return
            except Exception as exc:
                print(
                    f"Warning: {self._primary.name} TTS failed ({exc}); "
                    f"falling back to {self._fallback.name} TTS."
                )
                self._primary = None
                self.name = self._fallback.name
        self._fallback.speak(text)


# ---------------------------------------------------------------------------
# Factory Functions
# ---------------------------------------------------------------------------


def create_llm_provider(
    provider: str, model: str | None = None
) -> LLMProvider:
    normalized = provider.lower().strip()
    if normalized == "azure":
        return AzureOpenAIProvider(model=model)
    if normalized in {"gcp", "gemini"}:
        return GoogleGenAIProvider(mode=normalized, model=model)
    raise ProviderConfigError(
        f"Unknown provider '{provider}'. Choose one of: azure, gcp, gemini."
    )


def create_speech_provider(
    provider: str, llm_provider: LLMProvider | None = None
) -> SpeechProvider:
    normalized = provider.lower().strip()
    if normalized == "azure":
        return AzureSpeechProvider()
    if normalized in {"gcp", "gemini"}:
        if not isinstance(llm_provider, GoogleGenAIProvider):
            llm_provider = GoogleGenAIProvider(mode=normalized)
        return GeminiAudioSpeechProvider(llm_provider)
    raise ProviderConfigError(
        f"Unknown speech provider '{provider}'. Choose one of: azure, gcp, gemini."
    )


def create_tts_provider(
    tts_mode: str = "kokoro", voice: str | None = None
) -> TTSProvider:
    normalized = tts_mode.lower().strip()
    if normalized == "none":
        return NullTTSProvider()
    if normalized == "os":
        return OSTTSProvider(voice=voice)
    if normalized == "kokoro":
        fallback = OSTTSProvider()
        try:
            primary = KokoroTTSProvider(voice=voice)
            return FallbackTTSProvider(primary=primary, fallback=fallback)
        except Exception as exc:
            print(
                f"Warning: Kokoro TTS unavailable ({exc}); falling back to OS TTS."
            )
            return fallback
    raise ProviderConfigError(
        f"Unknown TTS mode '{tts_mode}'. Choose one of: kokoro, os, none."
    )
