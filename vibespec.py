"""VibeSpec - AI-powered voice and text assistant for TypeSpec API definitions."""

from __future__ import annotations

import argparse
import datetime
import os
import queue
import re
import sys
import threading
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from providers import (
    LLMProvider,
    ProviderCallError,
    ProviderConfigError,
    SpeechProvider,
    TTSProvider,
    create_llm_provider,
    create_speech_provider,
    create_tts_provider,
)

GREETING = (
    "Hello! I'm VibeSpec, your helpful assistant for creating API definitions "
    "using TypeSpec. How can I help you?"
)

EXIT_PATTERN = re.compile(r"^exit\s?now\.?$")
FENCED_CODE_PATTERN = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+")
TOP_LEVEL_NAMESPACE_PATTERN = re.compile(r"(?m)^\s*namespace\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")

SYSTEM_PROMPT = (
    "You are VibeSpec, a voice-first assistant that turns plain-English service ideas into clean TypeSpec API definitions. "
    "Your spoken turns are read aloud via text-to-speech, while TypeSpec code blocks are only printed to the console. "
    "Follow these strict spoken-style rules for every conversational turn:\n"
    "- Keep spoken replies to 1 or 2 short sentences (under 30 words total).\n"
    "- Never re-introduce yourself; the greeting already introduced you.\n"
    "- Never praise, flatter, or repeat back what the user just said (skip filler like 'That sounds great' or 'That makes sense').\n"
    "- Ask at most one crisp, direct clarifying question per turn using plain language and zero markdown or bullet points.\n"
    "- As soon as you have enough detail for a solid v1 spec, briefly ask permission to generate the TypeSpec draft.\n"
    "When the user gives permission (or asks for changes to an existing draft), output ONLY the complete, well-commented TypeSpec code inside a single fenced code block with no prose before or after it—the application automatically saves the file and asks the user if the spec will do or needs changes. "
    "Use the following canonical examples as syntax templates for valid TypeSpec.\n\n"
    "Example 1:\n"
    "```typescript\n"
    'import "@typespec/http";\n\n'
    "using Http;\n\n"
    '@service(#{ title: "Meal Tracking App" })\n'
    '@server("https://example.com", "Single server endpoint")\n'
    "namespace MealTracker;\n\n"
    "// Model for a meal\n"
    "model Meal {\n"
    "  id: int32;\n"
    "  date: utcDateTime; // Date of the meal\n"
    "  name: string; // Name of the meal\n"
    "  calories: int32; // Total calories in the meal\n"
    "  macros: Macros; // Macronutrient breakdown\n"
    "  ingredients: string[]; // Ingredients used in the meal\n"
    "}\n\n"
    "// Model for tracking macronutrients\n"
    "model Macros {\n"
    "  protein: int32; // Grams of protein\n"
    "  carbohydrates: int32; // Grams of fats\n"
    "}\n\n"
    "// Model for user preferences\n"
    "model UserProfile {\n"
    "  userId: int32; // Unique identifier for the user\n"
    "  calorieGoal: int32; // Daily calorie goal\n"
    "  macroGoals: Macros; // Daily macro goals\n"
    "  dietaryRestrictions: string[]; // Dietary restrictions/preferences\n"
    "}\n\n"
    "// Model for AI-generated recipe suggestions\n"
    "model RecipeSuggestion {\n"
    "  title: string; // Suggested recipe title\n"
    "  ingredients: string[]; // List of suggested ingredients\n"
    "  calories: int32; // Total calories for the recipe\n"
    "  macros: Macros; // Macronutrient breakdown for the recipe\n"
    "}\n\n"
    "// Common parameters for requests\n"
    "model CommonParameters {\n"
    "  @header\n"
    "  requestID: string;\n"
    "}\n\n"
    "// Highlight-start\n"
    "model MealListResponse {\n"
    "  ...OkResponse;\n"
    "  ...Body<Meal[]>;\n"
    "}\n\n"
    "model MealResponse {\n"
    "  ...OkResponse;\n"
    "  ...Body<Meal>;\n"
    "}\n\n"
    "model UserProfileResponse {\n"
    "  ...OkResponse;\n"
    "  ...Body<UserProfile>;\n"
    "}\n\n"
    "model RecipeSuggestionResponse {\n"
    "  ...OkResponse;\n"
    "  ...Body<RecipeSuggestion[]>;\n"
    "}\n"
    "// Highlight-end\n"
    '@route("/meals")\n'
    "namespace Meals {\n"
    "  @get\n"
    "  op listMeals(...CommonParameters): MealListResponse;\n\n"
    "  @post\n"
    "  op createMeal(@body meal: Meal): MealResponse;\n\n"
    "  @get\n"
    "  op getMeal(@path mealId: int32): MealResponse;\n\n"
    '  @route("/{mealId}")\n'
    "  @put\n"
    "  op updateMeal(@path mealId: int32, @body meal: Meal): MealResponse;\n\n"
    "  @delete\n"
    "  op deleteMeal(@path mealId: int32): {\n"
    "    @statusCode statusCode: 204;\n"
    "  };\n"
    "}\n\n"
    '@route("/user")\n'
    "namespace User {\n"
    "  @get\n"
    "  op getUserProfile(...CommonParameters): UserProfileResponse;\n\n"
    "  @put\n"
    "  op updateUserProfile(@body profile: UserProfile): UserProfileResponse;\n"
    "}\n\n"
    '@route("/ai/suggestions")\n'
    "namespace AI {\n"
    "  @post\n"
    "  op getRecipeSuggestions(@body ingredients: string[], ...CommonParameters): RecipeSuggestionResponse;\n"
    "}\n\n"
    "@error\n"
    "model NotFoundError {\n"
    '  code: "NOT_FOUND";\n'
    "  message: string;\n"
    "}\n\n"
    "@error\n"
    "model ValidationError {\n"
    '  code: "VALIDATION_ERROR";\n'
    "  message: string;\n"
    "  details: string[];\n"
    "}\n\n"
    "@error\n"
    "model InternalServerError {\n"
    '  code: "INTERNAL_SERVER_ERROR";\n'
    "  message: string;\n"
    "}\n"
    "```\n\n"
    "Example 2:\n"
    "```typescript\n"
    'import "@typespec/http";\n\n'
    "using Http;\n\n"
    "// Define the service\n"
    '@service(#{ title: "Task Tracking App" })\n'
    '@server("https://example.com", "Single server endpoint for Task Tracking API")\n'
    "namespace TaskTracker;\n\n"
    "// Task Priority Enum\n"
    "enum Priority {\n"
    '  Low: "Low importance";\n'
    '  Medium: "Medium importance";\n'
    '  High: "High importance";\n'
    '  Critical: "Critical importance";\n'
    "}\n\n"
    "// Task Status Enum\n"
    "enum Status {\n"
    '  ToDo: "Task has not yet been started.";\n'
    '  InProgress: "Task is currently being worked on.";\n'
    '  Completed: "Task has been completed.";\n'
    '  Blocked: "Task is blocked and cannot move forward.";\n'
    "}\n\n"
    "// Model for a task\n"
    "model Task {\n"
    "  id: int32; // Unique task identifier\n"
    "  title: string; // Title of the task\n"
    "  description?: string; // Optional description of the task\n"
    "  dueDate: utcDateTime; // Due date for the task\n"
    "  priority: Priority; // Priority level of the task\n"
    "  status: Status; // Current status of the task\n"
    "  stakeholders: string[]; // List of people dependent on this task\n"
    "}\n\n"
    "// Model for listing tasks (filtered results)\n"
    "model TaskListResponse {\n"
    "  ...OkResponse;\n"
    "  ...Body<Task[]>;\n"
    "}\n\n"
    "// Model for a single task response\n"
    "model TaskResponse {\n"
    "  ...OkResponse;\n"
    "  ...Body<Task>;\n"
    "}\n\n"
    "// Endpoint parameters for common request metadata\n"
    "model CommonParameters {\n"
    "  @header\n"
    "  requestID: string;\n"
    "}\n\n"
    '@route("/tasks")\n'
    "namespace Tasks {\n"
    "  // Get all tasks\n"
    "  @get\n"
    "  op getAllTasks(...CommonParameters): TaskListResponse;\n\n"
    "  // Get tasks filtered by due date query parameter (e.g., today or this week)\n"
    '  @route("/filtered")\n'
    "  @get\n"
    "  op listFilteredTasks(\n"
    '    @query filter: string, // e.g., "today", "this-week"\n'
    "    ...CommonParameters\n"
    "  ): TaskListResponse;\n\n"
    "  // Create a new task\n"
    "  @post\n"
    "  op createTask(@body task: Task): TaskResponse;\n\n"
    "  // Get a task by ID\n"
    '  @route("/{taskId}")\n'
    "  @get\n"
    "  op getTask(@path taskId: int32): TaskResponse;\n\n"
    "  // Update a task by ID\n"
    '  @route("/{taskId}")\n'
    "  @put\n"
    "  op updateTask(@path taskId: int32, @body task: Task): TaskResponse;\n\n"
    "  // Delete a task by ID\n"
    '  @route("/{taskId}")\n'
    "  @delete\n"
    "  op deleteTask(@path taskId: int32): {\n"
    "    @statusCode statusCode: 204;\n"
    "  };\n"
    "}\n\n"
    '@route("/ai")\n'
    "namespace AI {\n"
    "  // Get task prioritization advice from the AI assistant\n"
    "  @post\n"
    '  @route("/prioritize")\n'
    "  op prioritizeTasks(\n"
    '    @body context: string, // Example: "Help me prioritize my tasks for today."\n'
    "    ...CommonParameters\n"
    "  ): AIAdviceResponse;\n\n"
    "  model AIAdviceResponse {\n"
    "    ...OkResponse;\n"
    "    ...Body<string>; // AI response as text-based advice\n"
    "  }\n\n"
    "  // Query tasks due today or this week with AI insights\n"
    "  @post\n"
    "  op getTaskSummary(@body summaryType: string, ...CommonParameters): TaskSummaryResponse;\n\n"
    "  model TaskSummaryResponse {\n"
    "    ...OkResponse;\n"
    '    ...Body<string>; // AI-generated summary of tasks for "today" or "this week"\n'
    "  }\n"
    "}\n\n"
    "@error\n"
    "model NotFoundError {\n"
    '  code: "NOT_FOUND";\n'
    "  message: string;\n"
    "}\n\n"
    "@error\n"
    "model ValidationError {\n"
    '  code: "VALIDATION_ERROR";\n'
    "  message: string;\n"
    "  details: string[];\n"
    "}\n\n"
    "@error\n"
    "model InternalServerError {\n"
    '  code: "INTERNAL_SERVER_ERROR";\n'
    "  message: string;\n"
    "}\n"
    "```"
)


def print_banner(provider_label: str, model: str, tts_label: str) -> None:
    banner = rf"""

 _    ___ __        _____
| |  / (_) /_  ___ / ___/____  ___  _____
| | / / / __ \/ _ \\__ \/ __ \/ _ \/ ___/
| |/ / / /_/ /  __/__/ / /_/ /  __/ /__
|___/_/_.___/\___/____/ .___/\___/\___/
                     /_/

[Provider: {provider_label} | Model: {model} | TTS: {tts_label}]

VibeSpec: {GREETING}
"""
    print(banner)


def is_exit_command(user_input: str | None) -> bool:
    if not user_input:
        return False
    return bool(EXIT_PATTERN.fullmatch(user_input.lower().strip()))


def split_prose_and_code(response_text: str) -> tuple[str, list[str]]:
    """Separate conversational prose from fenced code blocks."""
    code_blocks = FENCED_CODE_PATTERN.findall(response_text)
    prose = FENCED_CODE_PATTERN.sub("", response_text)
    # Guard against truncated responses with an unclosed opening fence
    if "```" in prose:
        prose, remainder = prose.split("```", 1)
        code_blocks.append("```" + remainder)
    return prose.strip(), code_blocks


def clean_for_speech(text: str) -> str:
    """Strip stray markdown syntax so TTS reads natural prose."""
    if not text:
        return ""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", "", cleaned)
    cleaned = re.sub(r"\n{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def strip_code_fence(block: str) -> str:
    """Remove surrounding markdown triple-backtick fences from a code block."""
    text = block.strip()
    if text.startswith("```"):
        newline = text.find("\n")
        text = text[newline + 1 :] if newline != -1 else ""
    if text.endswith("```"):
        text = text[:-3]
    return text.strip() + "\n" if text.strip() else ""


def derive_spec_filename(code: str) -> str:
    """Derive a snake_case .tsp filename from the top-level TypeSpec namespace."""
    match = TOP_LEVEL_NAMESPACE_PATTERN.search(code)
    if match:
        name = match.group(1)
        snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
        snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", snake).lower()
        return f"{snake}.tsp"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"spec_{stamp}.tsp"


def save_typespec_output(
    code_blocks: list[str],
    output_dir: Path,
    active_path: Path | None = None,
) -> Path | None:
    """Write extracted TypeSpec code blocks to a .tsp file inside output_dir."""
    cleaned_blocks = [strip_code_fence(b) for b in code_blocks]
    cleaned_blocks = [b for b in cleaned_blocks if b]
    if not cleaned_blocks:
        return None
    full_code = "\n".join(cleaned_blocks)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = active_path or (output_dir / derive_spec_filename(full_code))
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(full_code, encoding="utf-8")
    tmp.replace(target)
    return target


class ProseStreamExtractor:
    """Incrementally extracts speakable prose sentences while skipping fenced code blocks."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_code = False
        self._saw_code = False
        self.spoke_after_code = False

    @property
    def in_code(self) -> bool:
        return self._in_code

    def _record_emit(self, text: str, emitted: list[str]) -> None:
        emitted.append(text)
        if self._saw_code:
            self.spoke_after_code = True

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        emitted: list[str] = []

        while True:
            if not self._in_code:
                fence_idx = self._buf.find("```")
                if fence_idx != -1:
                    before = clean_for_speech(self._buf[:fence_idx])
                    if before:
                        self._record_emit(before, emitted)
                    self._buf = self._buf[fence_idx + 3 :]
                    self._in_code = True
                    self._saw_code = True
                    self.spoke_after_code = False
                    continue

                # Hold back trailing backticks in case ``` is split across chunks
                tail_len = 2 if self._buf.endswith("``") else (1 if self._buf.endswith("`") else 0)
                safe = self._buf[:-tail_len] if tail_len else self._buf
                tail = self._buf[-tail_len:] if tail_len else ""

                parts = SENTENCE_SPLIT_PATTERN.split(safe)
                if len(parts) > 1:
                    for sentence in parts[:-1]:
                        cleaned = clean_for_speech(sentence)
                        if cleaned:
                            self._record_emit(cleaned, emitted)
                    self._buf = parts[-1] + tail
                break
            else:
                fence_idx = self._buf.find("```")
                if fence_idx != -1:
                    self._buf = self._buf[fence_idx + 3 :]
                    self._in_code = False
                    continue
                # Keep only last 2 chars to catch a closing fence split across chunks
                if len(self._buf) > 2:
                    self._buf = self._buf[-2:]
                break

        return emitted

    def flush(self) -> list[str]:
        emitted: list[str] = []
        if not self._in_code and self._buf.strip():
            cleaned = clean_for_speech(self._buf)
            if cleaned:
                self._record_emit(cleaned, emitted)
        self._buf = ""
        return emitted


class AsyncSpeaker:
    """Single-worker background TTS queue so speech overlaps LLM streaming safely."""

    def __init__(self, tts_provider: TTSProvider) -> None:
        self._tts = tts_provider
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            text = self._queue.get()
            try:
                if text is None:
                    return
                self._tts.speak(text)
            finally:
                self._queue.task_done()

    def enqueue(self, text: str) -> None:
        if text and text.strip():
            self._queue.put(text)

    def clear_pending(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def wait(self) -> None:
        self._queue.join()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2.0)


def run_preflight(
    llm_provider: LLMProvider,
    tts_provider: TTSProvider,
    speech_provider: SpeechProvider | None = None,
    use_text_input: bool = False,
) -> int:
    """Verify auth, model reachability, microphone signal, and TTS before a demo."""
    failures = 0
    print(f"Running VibeSpec preflight checks (provider={llm_provider.name})...")

    try:
        msg = llm_provider.check_connection()
        print(f"  [OK]   LLM: {msg}")
    except Exception as exc:
        print(f"  [FAIL] LLM: {exc}")
        failures += 1

    if not use_text_input and speech_provider is not None:
        try:
            msg = speech_provider.check_microphone()
            print(f"  [OK]   Mic: {msg}")
        except Exception as exc:
            print(f"  [FAIL] Mic: {exc}")
            failures += 1
    else:
        print("  [SKIP] Mic: text mode selected")

    if tts_provider.name != "none":
        try:
            tts_provider.speak("VibeSpec audio check complete.")
            print(f"  [OK]   TTS: {tts_provider.name} spoke test phrase")
        except Exception as exc:
            print(f"  [FAIL] TTS: {exc}")
            failures += 1
    else:
        print("  [SKIP] TTS: disabled (--tts none)")

    return 0 if failures == 0 else 1


def chat_with_vibespec(
    llm_provider: LLMProvider,
    tts_provider: TTSProvider,
    speech_provider: SpeechProvider | None = None,
    use_text_input: bool = True,
    output_dir: Path | None = None,
) -> None:
    """Main conversational loop with live streaming, pipelined TTS, and safe history."""
    history: list[dict[str, str]] = []
    speaker = AsyncSpeaker(tts_provider)
    spec_output_dir = output_dir or Path("output")
    active_spec_path: Path | None = None

    try:
        while True:
            try:
                if use_text_input:
                    user_input = input("\nYou (Text): ")
                else:
                    if speech_provider is None:
                        raise ProviderConfigError("Speech provider not initialized.")
                    user_input = speech_provider.listen()
                    if user_input:
                        print(f"\nYou (Speech): {user_input}")
                    else:
                        print("\nNo speech recognized. Please try again or use --text.")
                        continue
            except (EOFError, KeyboardInterrupt):
                print("\nExiting chat...")
                break

            if is_exit_command(user_input):
                print("Exiting chat...")
                break

            if not user_input or not user_input.strip():
                continue

            chunks: list[str] = []
            extractor = ProseStreamExtractor()
            print("\nVibeSpec: ", end="", flush=True)
            try:
                for delta in llm_provider.stream_chat(SYSTEM_PROMPT, history, user_input):
                    print(delta, end="", flush=True)
                    chunks.append(delta)
                    for sentence in extractor.feed(delta):
                        speaker.enqueue(sentence)
            except ProviderCallError as exc:
                speaker.clear_pending()
                speaker.wait()
                print(f"\nError communicating with {llm_provider.name}: {exc}")
                continue
            except KeyboardInterrupt:
                speaker.clear_pending()
                speaker.wait()
                print("\n[Response interrupted]")
                continue

            print()  # newline after streamed response
            response_text = "".join(chunks).strip()
            if not response_text:
                speaker.wait()
                print("Empty response received. Please try again.")
                continue

            # Commit both turns only after a complete, successful response
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response_text})

            for sentence in extractor.flush():
                speaker.enqueue(sentence)

            _, code_blocks = split_prose_and_code(response_text)
            if code_blocks:
                if extractor.in_code:
                    print("[Warning: TypeSpec block appeared truncated; file not updated.]")
                else:
                    saved = save_typespec_output(
                        code_blocks,
                        output_dir=spec_output_dir,
                        active_path=active_spec_path,
                    )
                    if saved is not None:
                        active_spec_path = saved
                        print(f"[Saved TypeSpec to {saved}]")
                        if extractor.spoke_after_code:
                            speaker.enqueue(f"Saved to {saved.name}.")
                        else:
                            speaker.enqueue(
                                f"I've saved your TypeSpec to {saved.name}. "
                                "Will this spec do, or would you like any changes?"
                            )

            # Wait for all speech to finish before reopening the microphone
            speaker.wait()
    finally:
        speaker.close()


def build_arg_parser() -> argparse.ArgumentParser:
    default_provider = os.getenv("VIBESPEC_PROVIDER") or "azure"
    parser = argparse.ArgumentParser(
        description="VibeSpec - TypeSpec API Definition Assistant (Azure & GCP)"
    )
    parser.add_argument(
        "--provider",
        choices=["azure", "gcp", "gemini"],
        default=default_provider,
        help=(
            "Cloud backend for LLM and speech input: "
            "'azure' (Azure OpenAI + Azure Speech), "
            "'gcp' (Vertex AI Gemini + mic audio), or "
            "'gemini' (Gemini API key + mic audio). "
            f"Default: {default_provider} (or VIBESPEC_PROVIDER env var)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the LLM model or Azure deployment name.",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Use keyboard text input instead of microphone speech input.",
    )
    parser.add_argument(
        "--tts",
        choices=["kokoro", "os", "none"],
        default="kokoro",
        help="Text-to-speech engine: 'kokoro' (offline neural, auto-fallback to OS), 'os', or 'none'.",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Override TTS voice name (e.g., af_heart for Kokoro, Samantha for macOS say).",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory where generated TypeSpec (.tsp) files are saved. Default: output",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a pre-demo preflight check (auth, LLM ping, mic amplitude, TTS) and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        llm_provider = create_llm_provider(args.provider, model=args.model)
        speech_provider = (
            None
            if args.text
            else create_speech_provider(args.provider, llm_provider=llm_provider)
        )
        tts_provider = create_tts_provider(args.tts, voice=args.voice)
    except ProviderConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.check:
        return run_preflight(
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            speech_provider=speech_provider,
            use_text_input=args.text,
        )

    print_banner(llm_provider.name, llm_provider.model, tts_provider.name)
    tts_provider.speak(GREETING)
    chat_with_vibespec(
        llm_provider=llm_provider,
        tts_provider=tts_provider,
        speech_provider=speech_provider,
        use_text_input=args.text,
        output_dir=Path(args.output_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
