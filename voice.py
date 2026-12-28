from __future__ import annotations

import io
import math
import re

import numpy as np
import whisper
from scipy.io import wavfile
from scipy.signal import resample_poly
from whisper.audio import SAMPLE_RATE as WHISPER_SAMPLE_RATE

WHISPER_MODEL = "base"
MIN_AUDIO_SECONDS = 0.2
MIN_PEAK_AMPLITUDE = 1e-4

CLEAR_COMMANDS = {"clear", "clear history", "clear chat", "reset"}
QUIT_COMMANDS = {"q", "quit", "exit"}


class VoiceInputError(RuntimeError):
    """Raised when WAV decoding or Whisper transcription fails."""


def normalize_command(text: str) -> str:
    """Lowercase text and strip surrounding whitespace and punctuation."""
    return re.sub(r"^[\s.,!?;:\"'`]+|[\s.,!?;:\"'`]+$", "", text.strip().lower())


def decode_wav_bytes(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes (e.g. from st.audio_input) into 16 kHz mono float32."""
    if not wav_bytes:
        return np.empty(0, dtype=np.float32)

    try:
        sample_rate, samples = wavfile.read(io.BytesIO(wav_bytes))
    except Exception as exc:
        raise VoiceInputError(f"Failed to decode audio recording: {exc}") from exc

    if samples.size == 0:
        return np.empty(0, dtype=np.float32)

    if np.issubdtype(samples.dtype, np.floating):
        audio = samples.astype(np.float32, copy=False)
    elif samples.dtype == np.uint8:
        audio = (samples.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(samples.dtype, np.signedinteger):
        audio = samples.astype(np.float32) / float(-np.iinfo(samples.dtype).min)
    else:
        raise VoiceInputError(f"Unsupported WAV format: {samples.dtype}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.reshape(-1).astype(np.float32, copy=False)
    if audio.size > 0:
        audio = audio - float(np.mean(audio))
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)

    if sample_rate != WHISPER_SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), WHISPER_SAMPLE_RATE)
        audio = resample_poly(
            audio, WHISPER_SAMPLE_RATE // divisor, int(sample_rate) // divisor
        ).astype(np.float32, copy=False)

    return audio


class WhisperTranscriber:
    """OpenAI Whisper base speech-to-text transcriber operating on 16 kHz waveforms."""

    def __init__(self) -> None:
        self.model_name = WHISPER_MODEL
        self._model = None

    def load_model(self):
        """Load and cache the Whisper base model."""
        if self._model is None:
            try:
                self._model = whisper.load_model(self.model_name)
            except Exception as exc:
                raise VoiceInputError(
                    f"Failed to load Whisper '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 waveform into text (no ffmpeg required)."""
        waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
        if waveform.size < int(MIN_AUDIO_SECONDS * WHISPER_SAMPLE_RATE):
            return ""
        if float(np.max(np.abs(waveform))) < MIN_PEAK_AMPLITUDE:
            return ""

        model = self.load_model()
        try:
            result = model.transcribe(
                waveform,
                fp16=model.device.type == "cuda",
                task="transcribe",
            )
        except Exception as exc:
            raise VoiceInputError(f"Whisper transcription failed: {exc}") from exc

        return str(result.get("text", "")).strip()

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        """Decode WAV bytes from st.audio_input and transcribe."""
        return self.transcribe(decode_wav_bytes(wav_bytes))


def load_whisper_model():
    """Load the OpenAI Whisper base model."""
    return WhisperTranscriber().load_model()


def transcribe_wav_bytes(model, wav_bytes: bytes) -> str:
    """Decode WAV bytes and transcribe speech using a loaded Whisper model."""
    transcriber = WhisperTranscriber()
    transcriber._model = model
    return transcriber.transcribe_wav_bytes(wav_bytes)
