"""Unit tests for VibeSpec multi-cloud providers, streaming, and voice helpers."""

from __future__ import annotations

import io
import sys
import types as pytypes
import wave
from unittest.mock import MagicMock, patch

import pytest

import providers
import vibespec


# ---------------------------------------------------------------------------
# Text / speech formatting & exit detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("exitnow", True),
        ("exit now", True),
        ("Exit Now.", True),
        ("  EXITNOW.  ", True),
        ("exit  now", False),
        ("please exit now", False),
        ("", False),
        (None, False),
    ],
)
def test_is_exit_command(text, expected):
    assert vibespec.is_exit_command(text) is expected


def test_split_prose_and_code_mixed():
    reply = (
        "Here is your TypeSpec draft.\n\n"
        "```typespec\n"
        'import "@typespec/http";\n'
        "model Pet { id: int32; }\n"
        "```\n\n"
        "Would you like to add adoption endpoints?"
    )
    prose, blocks = vibespec.split_prose_and_code(reply)
    assert len(blocks) == 1
    assert "model Pet" in blocks[0]
    assert "model Pet" not in prose
    assert "Here is your TypeSpec draft." in prose
    assert "Would you like to add adoption endpoints?" in prose


def test_split_prose_and_code_pure_code():
    reply = "```typescript\nmodel Task { id: int32; }\n```"
    prose, blocks = vibespec.split_prose_and_code(reply)
    assert prose == ""
    assert len(blocks) == 1


def test_split_prose_and_code_unclosed_fence():
    reply = "Here is a draft:\n```typespec\nmodel Broken { id: int32;"
    prose, blocks = vibespec.split_prose_and_code(reply)
    assert prose == "Here is a draft:"
    assert len(blocks) == 1
    assert "model Broken" in blocks[0]


def test_clean_for_speech_strips_markdown():
    raw = "## Summary\n- Add **Pet** model with `utcDateTime`.\nSee [TypeSpec](https://typespec.io)."
    cleaned = vibespec.clean_for_speech(raw)
    assert cleaned == "Summary Add Pet model with utcDateTime. See TypeSpec."


# ---------------------------------------------------------------------------
# Chat loop & history rollback on failure
# ---------------------------------------------------------------------------


class FakeLLMProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, responses):
        self._responses = list(responses)
        self.seen_histories: list[list[dict[str, str]]] = []

    def stream_chat(self, system_prompt, history, user_message):
        self.seen_histories.append([dict(t) for t in history])
        action = self._responses.pop(0)
        if callable(action):
            yield from action()
        else:
            for chunk in action:
                yield chunk

    def check_connection(self):
        return "Fake LLM OK"


def test_chat_loop_rolls_back_history_on_provider_error(monkeypatch, tmp_path):
    def failing_stream():
        yield "Partial reply..."
        raise providers.ProviderCallError("simulated network drop")

    llm = FakeLLMProvider(
        [
            ["Great, ", "tell me about your pets."],
            failing_stream,
            ["Got it, ", "```typespec\nmodel Pet { id: int32; }\n```", " Ready to review."],
        ]
    )
    spoken: list[str] = []
    tts = MagicMock()
    tts.name = "mock"
    tts.speak.side_effect = spoken.append

    inputs = iter(["Build a pet API", "Add dogs", "Add cats", "exit now"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    vibespec.chat_with_vibespec(llm, tts, use_text_input=True, output_dir=tmp_path)

    # Turn 1 saw empty history; Turn 2 saw Turn 1; Turn 3 must ALSO see only Turn 1 (no orphaned Turn 2 user turn!)
    assert llm.seen_histories[0] == []
    assert llm.seen_histories[1] == [
        {"role": "user", "content": "Build a pet API"},
        {"role": "assistant", "content": "Great, tell me about your pets."},
    ]
    assert llm.seen_histories[2] == llm.seen_histories[1]

    # TTS spoke clean prose + brief save notice (not raw code, not double-asked)
    assert all("model Pet" not in s for s in spoken)
    assert any(s.startswith("Saved to spec_") for s in spoken)
    assert not any("Will this spec do" in s for s in spoken)
    saved_files = list(tmp_path.glob("*.tsp"))
    assert len(saved_files) == 1
    assert "model Pet" in saved_files[0].read_text()


# ---------------------------------------------------------------------------
# Provider configuration validation
# ---------------------------------------------------------------------------


def test_gcp_provider_requires_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(providers.ProviderConfigError, match="GOOGLE_CLOUD_PROJECT"):
        providers.create_llm_provider("gcp")


def test_gemini_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(providers.ProviderConfigError, match="GEMINI_API_KEY"):
        providers.create_llm_provider("gemini")


def test_unknown_provider_raises():
    with pytest.raises(providers.ProviderConfigError, match="Unknown provider"):
        providers.create_llm_provider("bedrock")


def test_azure_provider_validates_env_vars(monkeypatch):
    fake_openai = pytypes.ModuleType("openai")
    fake_openai.AzureOpenAI = MagicMock()
    fake_openai.APIConnectionError = ConnectionError
    fake_openai.APITimeoutError = TimeoutError
    fake_openai.RateLimitError = RuntimeError
    fake_openai.InternalServerError = RuntimeError
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    monkeypatch.delenv("AZURE_OPENAI_API_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)

    with pytest.raises(providers.ProviderConfigError, match="AZURE_OPENAI_API_ENDPOINT"):
        providers.create_llm_provider("azure")


def test_azure_provider_streams_and_respects_deployment_env(monkeypatch):
    fake_chunk = MagicMock()
    fake_chunk.choices = [MagicMock(delta=MagicMock(content="Hello from Azure"))]
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = [fake_chunk]

    fake_openai = pytypes.ModuleType("openai")
    fake_openai.AzureOpenAI = MagicMock(return_value=fake_client)
    fake_openai.APIConnectionError = ConnectionError
    fake_openai.APITimeoutError = TimeoutError
    fake_openai.RateLimitError = RuntimeError
    fake_openai.InternalServerError = RuntimeError
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    monkeypatch.setenv("AZURE_OPENAI_API_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-06-01")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "my-gpt4o-deploy")

    provider = providers.create_llm_provider("azure")
    assert provider.model == "my-gpt4o-deploy"
    output = "".join(provider.stream_chat("sys", [], "hi"))
    assert output == "Hello from Azure"
    call_kwargs = fake_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "my-gpt4o-deploy"
    assert call_kwargs["messages"][0] == {"role": "system", "content": "sys"}


# ---------------------------------------------------------------------------
# GoogleGenAIProvider role conversion & retry semantics
# ---------------------------------------------------------------------------


def test_google_genai_provider_roles_and_retry(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    mock_client = MagicMock()
    good_chunk = MagicMock(text="Hello from Gemini")
    mock_client.models.generate_content_stream.side_effect = [
        ConnectionError("transient drop"),
        iter([good_chunk]),
    ]

    with patch("google.genai.Client", return_value=mock_client), patch("time.sleep"):
        provider = providers.GoogleGenAIProvider(mode="gemini")
        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        result = "".join(provider.stream_chat("Be helpful", history, "Next?"))

    assert result == "Hello from Gemini"
    assert mock_client.models.generate_content_stream.call_count == 2
    kwargs = mock_client.models.generate_content_stream.call_args.kwargs
    assert kwargs["config"].system_instruction == "Be helpful"
    assert [c.role for c in kwargs["contents"]] == ["user", "model", "user"]


def test_google_genai_does_not_retry_after_partial_output(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    def broken_mid_stream():
        yield MagicMock(text="Started ")
        raise ConnectionError("dropped mid-stream")

    mock_client = MagicMock()
    mock_client.models.generate_content_stream.return_value = broken_mid_stream()

    with patch("google.genai.Client", return_value=mock_client):
        provider = providers.GoogleGenAIProvider(mode="gemini")
        gen = provider.stream_chat("sys", [], "hello")
        assert next(gen) == "Started "
        with pytest.raises(providers.ProviderCallError):
            next(gen)

    # Must NOT have retried once output was already yielded
    assert mock_client.models.generate_content_stream.call_count == 1


# ---------------------------------------------------------------------------
# Audio WAV encoding & Gemini Flash transcription
# ---------------------------------------------------------------------------


def test_pcm16_to_wav_bytes_roundtrip():
    raw_pcm = b"\x00\x01" * 1600  # 100ms at 16kHz mono int16
    wav_data = providers.pcm16_to_wav_bytes(raw_pcm, sample_rate=16000, channels=1)
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(1600) == raw_pcm


def test_gemini_audio_transcribe_uses_zero_thinking_budget(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(
        text="  Create a TypeSpec service with utcDateTime  "
    )

    with patch("google.genai.Client", return_value=mock_client):
        llm = providers.GoogleGenAIProvider(mode="gemini")
        speech = providers.GeminiAudioSpeechProvider(llm)
        wav_data = providers.pcm16_to_wav_bytes(b"\x01\x00" * 100, sample_rate=16000)
        transcript = speech.transcribe_wav(wav_data)

    assert transcript == "Create a TypeSpec service with utcDateTime"
    kwargs = mock_client.models.generate_content.call_args.kwargs
    assert kwargs["config"].thinking_config.thinking_budget == 0
    assert kwargs["config"].temperature == 0.0


def test_gemini_audio_record_utterance_adaptive_vad_and_dead_mic(monkeypatch, capsys):
    import numpy as np

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    def make_pcm_block(amplitude: int, frames: int = 1600) -> bytes:
        arr = np.full(frames, amplitude, dtype=np.int16)
        return arr.tobytes()

    class FakeInputStream:
        def __init__(self, blocks, callback):
            self._blocks = blocks
            self._callback = callback

        def __enter__(self):
            for b in self._blocks:
                self._callback(b, 1600, None, None)
            return self

        def __exit__(self, *args):
            return False

    # Case 1: Normal room noise (100) -> speech (2000) -> trailing silence (100)
    speech_sequence = (
        [make_pcm_block(100)] * 4  # calibration + pre-roll
        + [make_pcm_block(2000)] * 3  # speech
        + [make_pcm_block(100)] * 4  # silence stops recording
    )

    with patch("google.genai.Client", return_value=MagicMock()):
        llm = providers.GoogleGenAIProvider(mode="gemini")
        speech = providers.GeminiAudioSpeechProvider(
            llm, start_timeout_sec=1.0, silence_timeout_sec=0.3
        )
        speech._sd = MagicMock()
        speech._sd.query_devices.return_value = {"default_samplerate": 16000.0}
        speech._sd.RawInputStream.side_effect = lambda **kw: FakeInputStream(
            speech_sequence, kw["callback"]
        )

        with patch.object(providers, "_enter_pressed_nonblocking", return_value=False):
            recorded = speech._record_utterance()

        assert recorded is not None
        pcm_bytes, rate = recorded
        assert rate == 16000
        assert len(pcm_bytes) > 0

        # Case 2: Dead mic (all zeros) warns about macOS Microphone permissions
        zero_sequence = [make_pcm_block(0)] * 6
        speech._sd.RawInputStream.side_effect = lambda **kw: FakeInputStream(
            zero_sequence, kw["callback"]
        )
        with patch.object(providers, "_enter_pressed_nonblocking", side_effect=[False] * 6 + [True]):
            dead = speech._record_utterance()

        assert dead is None
        out = capsys.readouterr().out
        assert "Microphone permission" in out


# ---------------------------------------------------------------------------
# TTS fallback & preflight checks
# ---------------------------------------------------------------------------


def test_fallback_tts_switches_cleanly_on_error():
    primary = MagicMock()
    primary.name = "kokoro"
    primary.speak.side_effect = RuntimeError("espeak missing")

    fallback = MagicMock()
    fallback.name = "os"

    tts = providers.FallbackTTSProvider(primary=primary, fallback=fallback)
    tts.speak("First line")
    tts.speak("Second line")

    # Primary tried once, failed, then permanently switched to fallback
    assert primary.speak.call_count == 1
    assert fallback.speak.call_count == 2
    assert tts.name == "os"


def test_preflight_passes_and_fails():
    llm = FakeLLMProvider([["OK"]])
    tts = providers.NullTTSProvider()
    speech = MagicMock()
    speech.check_microphone.return_value = "Mic OK"

    assert vibespec.run_preflight(llm, tts, speech_provider=speech, use_text_input=False) == 0

    speech.check_microphone.side_effect = providers.ProviderCallError("dead mic")
    assert vibespec.run_preflight(llm, tts, speech_provider=speech, use_text_input=False) == 1


def test_download_uses_certifi_ssl_context(tmp_path):
    dest = tmp_path / "model.bin"
    fake_resp = MagicMock()
    fake_resp.headers = {"Content-Length": "4"}
    fake_resp.read.side_effect = [b"test", b""]
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
        providers._download_file_atomic("https://example.com/model.bin", dest)

    assert dest.read_bytes() == b"test"
    assert mock_open.call_args.kwargs["context"] is not None


def test_downsample_pcm16():
    import numpy as np

    pcm_48k = np.arange(4800, dtype=np.int16).tobytes()
    out_bytes, out_rate = providers.downsample_pcm16(pcm_48k, src_rate=48000, dst_rate=16000)
    assert out_rate == 16000
    assert len(out_bytes) == len(pcm_48k) // 3

    pcm_44k = np.arange(4410, dtype=np.int16).tobytes()
    out_44, rate_44 = providers.downsample_pcm16(pcm_44k, src_rate=44100, dst_rate=16000)
    assert rate_44 == 16000
    assert abs(len(out_44) // 2 - 1600) <= 1

    # Already 16kHz -> untouched
    pcm_16k = np.arange(1600, dtype=np.int16).tobytes()
    same_bytes, same_rate = providers.downsample_pcm16(pcm_16k, src_rate=16000, dst_rate=16000)
    assert same_rate == 16000
    assert same_bytes == pcm_16k


def test_google_genai_flash_disables_thinking_pro_keeps_default(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.delenv("GCP_THINKING_BUDGET", raising=False)

    mock_client = MagicMock()
    mock_client.models.generate_content_stream.return_value = iter([MagicMock(text="Hi")])

    with patch("google.genai.Client", return_value=mock_client):
        flash = providers.GoogleGenAIProvider(mode="gemini", model="gemini-2.5-flash")
        list(flash.stream_chat("sys", [], "hello"))
        flash_cfg = mock_client.models.generate_content_stream.call_args.kwargs["config"]
        assert flash_cfg.thinking_config.thinking_budget == 0

        pro = providers.GoogleGenAIProvider(mode="gemini", model="gemini-2.5-pro")
        list(pro.stream_chat("sys", [], "hello"))
        pro_cfg = mock_client.models.generate_content_stream.call_args.kwargs["config"]
        assert pro_cfg.thinking_config is None


def test_prose_stream_extractor_handles_split_fences_and_sentences():
    ext = vibespec.ProseStreamExtractor()
    emitted: list[str] = []
    chunks = [
        "Got it. ",
        "Use v1.0 for e.g. MP3 uploads.\n`",
        "``typespec\nmodel Audio { id: int32; }\n``",
        "`\nWant to add ",
        "pagination?",
    ]
    # First chunk emits immediately before the rest arrives
    first = ext.feed(chunks[0])
    assert first == ["Got it."]
    emitted.extend(first)

    for c in chunks[1:]:
        emitted.extend(ext.feed(c))
    emitted.extend(ext.flush())

    assert emitted == [
        "Got it.",
        "Use v1.0 for e.g. MP3 uploads.",
        "Want to add pagination?",
    ]
    assert all("model Audio" not in s for s in emitted)


def test_prose_stream_extractor_handles_unclosed_fence():
    ext = vibespec.ProseStreamExtractor()
    emitted = ext.feed("Here is the draft:\n```typespec\nmodel Truncated {")
    emitted.extend(ext.flush())
    assert emitted == ["Here is the draft:"]
    assert ext.in_code is True


def test_derive_spec_filename_from_namespace():
    code = 'import "@typespec/http";\nnamespace AudioTranslation;\nmodel Job { id: string; }\n'
    assert vibespec.derive_spec_filename(code) == "audio_translation.tsp"

    code_acronym = "namespace APIHelper;\nmodel Ping {}\n"
    assert vibespec.derive_spec_filename(code_acronym) == "api_helper.tsp"

    fallback = vibespec.derive_spec_filename("model NoNamespace { id: int32; }")
    assert fallback.startswith("spec_") and fallback.endswith(".tsp")


def test_chat_saves_spec_confirms_revises_in_place_and_ignores_truncated(monkeypatch, tmp_path):
    draft_v1 = (
        "```typespec\n"
        'import "@typespec/http";\n'
        "namespace PetStore;\n"
        "model Pet { id: int32; }\n"
        "```"
    )
    draft_v2 = (
        "```typespec\n"
        'import "@typespec/http";\n'
        "namespace PetStore;\n"
        "model Pet { id: int32; name: string; }\n"
        "```"
    )
    truncated = "```typespec\nnamespace PetStore;\nmodel Broken {"

    llm = FakeLLMProvider([[draft_v1], [draft_v2], [truncated]])
    spoken: list[str] = []
    tts = MagicMock()
    tts.name = "mock"
    tts.speak.side_effect = spoken.append

    inputs = iter(["Create draft", "Add pet name", "Break it", "exit now"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    vibespec.chat_with_vibespec(llm, tts, use_text_input=True, output_dir=tmp_path)

    target = tmp_path / "pet_store.tsp"
    assert target.exists()
    content = target.read_text()
    # Must contain v2 revision and NOT be overwritten by the truncated Turn 3 response
    assert "name: string;" in content
    assert "model Broken" not in content
    assert "```" not in content

    # Confirmation spoken for v1 and v2 (not for truncated Turn 3)
    assert len(spoken) == 2
    assert "pet_store.tsp" in spoken[0]
    assert "Will this spec do, or would you like any changes?" in spoken[0]
    assert "pet_store.tsp" in spoken[1]
