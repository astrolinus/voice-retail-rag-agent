from __future__ import annotations

import math
import queue
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import sounddevice as sd
import whisper
from scipy.signal import resample_poly
from whisper.audio import SAMPLE_RATE as WHISPER_SAMPLE_RATE

MIN_AUDIO_SECONDS = 0.2
MIN_PEAK_AMPLITUDE = 1e-4

CommandAction = Literal["query", "quit", "clear", "help"]

_COMMAND_ACTIONS: dict[str, CommandAction] = {
    "q": "quit",
    "quit": "quit",
    "exit": "quit",
    "exit app": "quit",
    "quit app": "quit",
    "close app": "quit",
    "stop app": "quit",
    "goodbye": "quit",
    "bye": "quit",
    "clear": "clear",
    "clear history": "clear",
    "clear chat": "clear",
    "reset": "clear",
    "reset chat": "clear",
    "reset history": "clear",
    "new conversation": "clear",
    "new chat": "clear",
    "help": "help",
    "commands": "help",
    "voice commands": "help",
    "show commands": "help",
}


class VoiceInputError(RuntimeError):
    """Raised when microphone recording or Whisper transcription fails."""


@dataclass(frozen=True)
class VoiceCommand:
    """Parsed user intent from spoken or typed input."""

    action: CommandAction
    text: str = ""


def _normalize_command(text: str) -> str:
    cleaned = text.strip().lower()
    return re.sub(r"^[\s.,!?;:\"'`]+|[\s.,!?;:\"'`]+$", "", cleaned)


def parse_voice_command(text: str) -> VoiceCommand:
    """Classify input text into a control command or a RAG query."""
    trimmed = text.strip()
    action = _COMMAND_ACTIONS.get(_normalize_command(trimmed))
    if action is not None:
        return VoiceCommand(action=action)
    return VoiceCommand(action="query", text=trimmed)


def _resolve_input_samplerate(target_rate: int = WHISPER_SAMPLE_RATE) -> int:
    """Return target_rate if supported by the default mic, else its default rate."""
    try:
        sd.check_input_settings(samplerate=target_rate, channels=1, dtype="float32")
        return target_rate
    except sd.PortAudioError:
        try:
            device_info = sd.query_devices(kind="input")
            fallback_rate = int(round(float(device_info["default_samplerate"])))
            sd.check_input_settings(
                samplerate=fallback_rate, channels=1, dtype="float32"
            )
            return fallback_rate
        except (sd.PortAudioError, KeyError, TypeError, ValueError) as exc:
            raise VoiceInputError(f"No usable microphone input found: {exc}") from exc


def _resample_audio(
    audio: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    """Resample a 1D float32 waveform from source_rate to target_rate."""
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    divisor = math.gcd(source_rate, target_rate)
    up = target_rate // divisor
    down = source_rate // divisor
    resampled = resample_poly(audio, up, down)
    return resampled.astype(np.float32, copy=False)


def record_audio(
    sample_rate: int = WHISPER_SAMPLE_RATE,
    prompt: str = "Listening... Press Enter to stop recording.",
) -> np.ndarray:
    """Record mono microphone audio until the user presses Enter."""
    capture_rate = _resolve_input_samplerate(sample_rate)
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        del frames, time_info, status
        audio_queue.put_nowait(indata[:, 0].copy())

    try:
        with sd.InputStream(
            samplerate=capture_rate,
            channels=1,
            dtype="float32",
            callback=audio_callback,
        ):
            print(prompt, flush=True)
            input()
    except sd.PortAudioError as exc:
        raise VoiceInputError(f"Microphone recording failed: {exc}") from exc

    chunks: list[np.ndarray] = []
    while not audio_queue.empty():
        chunks.append(audio_queue.get_nowait())

    if not chunks:
        return np.empty(0, dtype=np.float32)

    audio = np.concatenate(chunks).astype(np.float32, copy=False)
    return _resample_audio(audio, capture_rate, sample_rate)


class WhisperTranscriber:
    """Lazy-loading OpenAI Whisper speech-to-text transcriber."""

    def __init__(
        self,
        model_name: str = "base",
        language: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.language = language or None
        self.device = device
        self._model = None

    def load_model(self):
        """Load and cache the configured Whisper model."""
        if self._model is None:
            print(f"Loading Whisper model '{self.model_name}'...", flush=True)
            try:
                self._model = whisper.load_model(self.model_name, device=self.device)
            except Exception as exc:
                raise VoiceInputError(
                    f"Failed to load Whisper model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 waveform into text."""
        waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
        min_samples = int(MIN_AUDIO_SECONDS * WHISPER_SAMPLE_RATE)
        if waveform.size < min_samples:
            return ""
        if float(np.max(np.abs(waveform))) < MIN_PEAK_AMPLITUDE:
            return ""

        model = self.load_model()
        options: dict[str, object] = {
            "fp16": model.device.type != "cpu",
            "task": "transcribe",
        }
        if self.language:
            options["language"] = self.language

        try:
            result = model.transcribe(waveform, **options)
        except Exception as exc:
            raise VoiceInputError(f"Whisper transcription failed: {exc}") from exc

        return str(result.get("text", "")).strip()

    def listen_and_transcribe(self) -> str:
        """Ensure the Whisper model is loaded, record audio until Enter, and transcribe."""
        self.load_model()
        audio = record_audio()
        if audio.size < int(MIN_AUDIO_SECONDS * WHISPER_SAMPLE_RATE):
            return ""
        print("Transcribing...", flush=True)
        return self.transcribe(audio)
