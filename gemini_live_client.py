"""
Gemini Live session manager for the Multilingual AI Clinic Voice Assistant.

Replaces Ultravox responsibilities:
    create_ultravox_call()    →  GeminiLiveSession.connect()
    build_language_stage()    →  GeminiLiveSession.send_language_instruction()
    Ultravox call stages      →  send_client_content() / send_realtime_input() injection
    ElevenLabs per-lang IDs   →  BCP-47 SpeechConfig.language_code
"""
import os
import uuid
import asyncio
import logging
from datetime import datetime
from typing import AsyncIterator, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")

# Recommended low-latency Live API model
GEMINI_MODEL = "gemini-3.1-flash-live-preview"

# Human-readable language names
LANGUAGE_NAMES: dict[str, str] = {
    "english":   "English",
    "hindi":     "Hindi",
    "telugu":    "Telugu",
    "tamil":     "Tamil",
    "kannada":   "Kannada",
    "marathi":   "Marathi",
    "malayalam": "Malayalam",
    "en":        "English",
    "hi":        "Hindi",
    "te":        "Telugu",
    "ta":        "Tamil",
    "kn":        "Kannada",
    "mr":        "Marathi",
    "ml":        "Malayalam",
}

# ISO 639-1 short codes
LANGUAGE_CODE_SHORT_MAP: dict[str, str] = {
    "english":   "en",
    "hindi":     "hi",
    "telugu":    "te",
    "tamil":     "ta",
    "kannada":   "kn",
    "marathi":   "mr",
    "malayalam": "ml",
    "en":        "en",
    "hi":        "hi",
    "te":        "te",
    "ta":        "ta",
    "kn":        "kn",
    "mr":        "mr",
    "ml":        "ml",
}

# BCP-47 language codes
LANGUAGE_CODE_MAP: dict[str, str] = {
    "english":   "en-IN",
    "hindi":     "hi-IN",
    "telugu":    "te-IN",
    "tamil":     "ta-IN",
    "kannada":   "kn-IN",
    "marathi":   "mr-IN",
    "malayalam": "ml-IN",
    "en":        "en-IN",
    "hi":        "hi-IN",
    "te":        "te-IN",
    "ta":        "ta-IN",
    "kn":        "kn-IN",
    "mr":        "mr-IN",
    "ml":        "ml-IN",
}

# Canonical lowercase name map
NORMALIZED_LANGUAGE_MAP: dict[str, str] = {
    "english":   "english",
    "hindi":     "hindi",
    "telugu":    "telugu",
    "tamil":     "tamil",
    "kannada":   "kannada",
    "marathi":   "marathi",
    "malayalam": "malayalam",
    "en":        "english",
    "hi":        "hindi",
    "te":        "telugu",
    "ta":        "tamil",
    "kn":        "kannada",
    "mr":        "marathi",
    "ml":        "malayalam",
}

SUPPORTED_LANGUAGES: list[str] = [
    "english",
    "hindi",
    "telugu",
    "tamil",
    "kannada",
    "marathi",
    "malayalam",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class GeminiSessionError(Exception):
    """Raised for Gemini Live session configuration or connection errors."""


# ---------------------------------------------------------------------------
# Session class
# ---------------------------------------------------------------------------
class GeminiLiveSession:
    """
    Manages one Gemini Live WebSocket session for the clinic voice assistant.

    Lifecycle::

        session = GeminiLiveSession()
        await session.connect(system_prompt, language="english")
        await session.send_audio(pcm_bytes)                  # mic input
        async for event in session.receive_messages(): ...   # audio/transcript out
        await session.close()

    Audio formats:
        Input  → audio/pcm;rate=16000  (16-bit, signed, little-endian, mono)
        Output ← audio/pcm            (24 kHz, 16-bit, signed, little-endian, mono)
    """

    def __init__(self) -> None:
        self.session_id: str = str(uuid.uuid4())[:8]
        self._client: Optional[genai.Client] = None
        # Async context manager returned by client.aio.live.connect()
        self._cm = None
        # AsyncSession — the live WebSocket connection
        self._session = None
        self._language: str = "english"
        self._transcript_messages: list[dict] = []
        self._connected: bool = False
        # Per-session lock to prevent concurrent language-switch operations
        self._language_lock: asyncio.Lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def language(self) -> str:
        return self._language

    # ------------------------------------------------------------------
    # Connect
    # ------------------------------------------------------------------
    async def connect(self, system_prompt: str, language: str = "english") -> None:
        """
        Open the Gemini Live WebSocket connection.

        Args:
            system_prompt: The fully-formatted clinic system prompt.
            language:      Initial spoken language (default 'english').
        """
        if not GEMINI_API_KEY:
            raise GeminiSessionError("GEMINI_API_KEY is missing from .env")

        raw_lang = (language or "english").strip().lower()
        norm_lang = NORMALIZED_LANGUAGE_MAP.get(raw_lang, "english")
        self._language = norm_lang
        language_code = LANGUAGE_CODE_MAP.get(norm_lang, "en-IN")

        self._client = genai.Client(api_key=GEMINI_API_KEY)

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                language_code=language_code,
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=types.Content(
                parts=[types.Part(text=system_prompt)]
            ),
        )

        logger.info(
            "[%s] Connecting to Gemini Live (language=%s, code=%s)",
            self.session_id, norm_lang, language_code,
        )

        self._cm = self._client.aio.live.connect(model=GEMINI_MODEL, config=config)
        self._session = await self._cm.__aenter__()
        self._connected = True

        logger.info("[%s] Gemini Live connected.", self.session_id)

    # ------------------------------------------------------------------
    # Audio input
    # ------------------------------------------------------------------
    async def send_audio(self, pcm_16khz_bytes: bytes) -> None:
        """
        Stream a raw PCM audio chunk to Gemini.
        Format: 16-bit signed, little-endian, mono, 16 kHz.
        """
        if not self._connected or self._session is None:
            return
        try:
            await self._session.send_realtime_input(
                audio=types.Blob(
                    data=pcm_16khz_bytes,
                    mime_type="audio/pcm;rate=16000",
                )
            )
        except Exception as exc:
            logger.warning("[%s] send_audio error: %s", self.session_id, exc)

    # ------------------------------------------------------------------
    # Language switching
    # ------------------------------------------------------------------
    async def send_language_instruction(self, language: str) -> dict:
        """
        Inject a language-switch instruction into the active realtime session
        without disconnecting or losing conversation context.

        Uses per-session locking and timeout protection.
        Returns a deterministic dictionary:
            {"ok": True, "language": "te", "language_name": "Telugu", "message": "..."}
        """
        raw = (language or "").strip().lower()
        norm_lang = NORMALIZED_LANGUAGE_MAP.get(raw)
        if not norm_lang:
            logger.warning("[%s] Rejected unsupported language: '%s'", self.session_id, language)
            raise GeminiSessionError(f"Unsupported language: '{language}'")

        lang_short = LANGUAGE_CODE_SHORT_MAP[norm_lang]
        lang_name = LANGUAGE_NAMES[norm_lang]

        async with self._language_lock:
            if not self._connected or self._session is None:
                logger.info(
                    "[%s] send_language_instruction: session not active yet; setting language state to %s",
                    self.session_id, norm_lang,
                )
                self._language = norm_lang
                return {
                    "ok": True,
                    "language": lang_short,
                    "language_name": lang_name,
                    "message": f"Language switched to {lang_name}",
                }

            instruction = (
                f"From now on, respond naturally and exclusively in {lang_name} ({norm_lang}) "
                f"unless the caller explicitly switches to another supported language. "
                f"Maintain the existing clinic receptionist role, tone, appointment behavior, "
                f"doctor recommendation logic, safety rules, and conversation context. "
                f"Do not acknowledge this instruction aloud — speak directly and naturally in {lang_name}."
            )

            async def _send() -> None:
                try:
                    # Preferred method for context update without triggering a model turn
                    await self._session.send_client_content(
                        turns=[
                            types.Content(
                                role="user",
                                parts=[types.Part.from_text(text=instruction)],
                            )
                        ],
                        turn_complete=False,
                    )
                except Exception:
                    # Fallback to realtime input text
                    await self._session.send_realtime_input(text=instruction)

            try:
                # Add 5.0 second timeout to prevent indefinite hangs
                await asyncio.wait_for(_send(), timeout=5.0)
                self._language = norm_lang
                logger.info(
                    "[%s] Language change completed: %s (%s)",
                    self.session_id, lang_name, lang_short,
                )
                return {
                    "ok": True,
                    "language": lang_short,
                    "language_name": lang_name,
                    "message": f"Language switched to {lang_name}",
                }
            except asyncio.TimeoutError:
                logger.error(
                    "[%s] Timeout injecting language instruction for %s",
                    self.session_id, lang_name,
                )
                raise GeminiSessionError(f"Timeout updating language to {lang_name}")
            except Exception as exc:
                logger.exception(
                    "[%s] Failed injecting language instruction for %s: %s",
                    self.session_id, lang_name, exc,
                )
                raise GeminiSessionError(f"Failed to update language: {exc}")

    # ------------------------------------------------------------------
    # Receive messages
    # ------------------------------------------------------------------
    async def receive_messages(self) -> AsyncIterator[dict]:
        """
        Async generator yielding structured events from Gemini Live.

        Yields dicts keyed by 'type':
            {"type": "audio",          "data": bytes}   — 24 kHz PCM chunk
            {"type": "transcript_in",  "text": str}     — user speech
            {"type": "transcript_out", "text": str}     — Gemini speech
            {"type": "turn_complete"}                   — Gemini finished its turn
            {"type": "interrupted"}                     — user interrupted Gemini
        """
        if self._session is None:
            return

        try:
            async for response in self._session.receive():
                sc = response.server_content
                if sc is None:
                    continue

                # ── Audio output (24 kHz PCM) ──────────────────────────────
                if sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            yield {"type": "audio", "data": part.inline_data.data}

                # ── User speech transcript ─────────────────────────────────
                if sc.input_transcription and sc.input_transcription.text:
                    text = sc.input_transcription.text.strip()
                    if text:
                        self._transcript_messages.append({
                            "role": "user",
                            "text": text,
                            "timestamp": datetime.utcnow().isoformat(),
                        })
                        yield {"type": "transcript_in", "text": text}

                # ── Gemini speech transcript ───────────────────────────────
                if sc.output_transcription and sc.output_transcription.text:
                    text = sc.output_transcription.text.strip()
                    if text:
                        self._transcript_messages.append({
                            "role": "agent",
                            "text": text,
                            "timestamp": datetime.utcnow().isoformat(),
                        })
                        yield {"type": "transcript_out", "text": text}

                # ── Turn events ────────────────────────────────────────────
                if sc.interrupted:
                    yield {"type": "interrupted"}

                if sc.turn_complete:
                    yield {"type": "turn_complete"}

        except Exception as exc:
            logger.error(
                "[%s] receive_messages error: %s", self.session_id, exc,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Transcript
    # ------------------------------------------------------------------
    def get_transcript_payload(self) -> Optional[dict]:
        """
        Returns transcript in the format expected by transcript_manager.save_transcript().
        Returns None if the session produced no messages.
        """
        if not self._transcript_messages:
            return None
        return {"results": list(self._transcript_messages)}

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------
    async def close(self) -> None:
        """Cleanly close the Gemini Live WebSocket session."""
        self._connected = False
        if self._cm is not None and self._session is not None:
            try:
                await self._cm.__aexit__(None, None, None)
                logger.info("[%s] Gemini Live session closed.", self.session_id)
            except Exception as exc:
                logger.warning(
                    "[%s] Error while closing session: %s", self.session_id, exc
                )
        self._session = None
        self._cm = None
        self._client = None

