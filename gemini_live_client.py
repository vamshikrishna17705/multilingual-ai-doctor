"""
Gemini Live session manager for the Multilingual AI Clinic Voice Assistant.

Replaces Ultravox responsibilities:
    create_ultravox_call()    →  GeminiLiveSession.connect()
    build_language_stage()    →  GeminiLiveSession.send_language_instruction()
    Ultravox call stages      →  send_realtime_input() text/audio injection
    ElevenLabs per-lang IDs   →  BCP-47 SpeechConfig.language_code
"""
import os
import uuid
import asyncio
import logging
import base64
from datetime import datetime, timezone
from typing import AsyncIterator, Optional, Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

import clinic_service

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")

# Recommended low-latency Live API model (configurable via GEMINI_MODEL)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-live-preview")

# Human-readable language names
LANGUAGE_NAMES: dict[str, str] = {
    "english":   "English",
    "hindi":     "Hindi",
    "telugu":    "Telugu",
    "tamil":     "Tamil",
    "kannada":   "Kannada",
    "marathi":   "Marathi",
    "malayalam": "Malayalam",
    "bengali":   "Bengali",
    "en":        "English",
    "hi":        "Hindi",
    "te":        "Telugu",
    "ta":        "Tamil",
    "kn":        "Kannada",
    "mr":        "Marathi",
    "ml":        "Malayalam",
    "bn":        "Bengali",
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
    "bengali":   "bn",
    "en":        "en",
    "hi":        "hi",
    "te":        "te",
    "ta":        "ta",
    "kn":        "kn",
    "mr":        "mr",
    "ml":        "ml",
    "bn":        "bn",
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
    "bengali":   "bn-IN",
    "en":        "en-IN",
    "hi":        "hi-IN",
    "te":        "te-IN",
    "ta":        "ta-IN",
    "kn":        "kn-IN",
    "mr":        "mr-IN",
    "ml":        "ml-IN",
    "bn":        "bn-IN",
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
    "bengali":   "bengali",
    "en":        "english",
    "hi":        "hindi",
    "te":        "telugu",
    "ta":        "tamil",
    "kn":        "kannada",
    "mr":        "marathi",
    "ml":        "malayalam",
    "bn":        "bengali",
}

SUPPORTED_LANGUAGES: list[str] = [
    "english",
    "hindi",
    "telugu",
    "tamil",
    "kannada",
    "marathi",
    "malayalam",
    "bengali",
]


# ---------------------------------------------------------------------------
# Clinic Function Declarations for Gemini Live
# ---------------------------------------------------------------------------
CLINIC_FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="search_doctors",
        description="Search for clinic doctors by specialty (e.g. dermatologist, dentist, general physician, cardiologist, gynecologist, orthopedic, pediatrician, ENT) or doctor name.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "specialty": types.Schema(type="STRING", description="Medical specialty to search for (e.g. dermatologist, dentist, general physician)"),
                "query": types.Schema(type="STRING", description="Doctor name or search query"),
            },
        ),
    ),
    types.FunctionDeclaration(
        name="get_doctor",
        description="Retrieve detailed profile of a specific clinic doctor by doctor ID (e.g. 'doc_derm_03') or doctor name.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "doctor_id": types.Schema(type="STRING", description="Doctor ID (e.g. 'doc_derm_03') or doctor name"),
            },
            required=["doctor_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="check_availability",
        description="Check available appointment time slots for a specific doctor on a given date (e.g. 'tomorrow', 'today', '2026-08-19').",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "doctor_id": types.Schema(type="STRING", description="Doctor ID (e.g. 'doc_derm_03') or doctor name"),
                "appointment_date": types.Schema(type="STRING", description="Date to check (e.g. 'tomorrow', 'today', '2026-08-19')"),
            },
            required=["doctor_id", "appointment_date"],
        ),
    ),
    types.FunctionDeclaration(
        name="book_appointment",
        description="Book a confirmed clinic appointment for a patient with a doctor after confirming details with the user. Returns appointment ID.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "patient_name": types.Schema(type="STRING", description="Full name of the patient"),
                "phone": types.Schema(type="STRING", description="Phone number of the patient"),
                "doctor_id": types.Schema(type="STRING", description="The doctor ID (e.g. 'doc_derm_03') or doctor name"),
                "appointment_date": types.Schema(type="STRING", description="Date of appointment (e.g. '2026-08-19', 'tomorrow')"),
                "appointment_time": types.Schema(type="STRING", description="Time slot for appointment (e.g. '10:30 AM')"),
                "reason": types.Schema(type="STRING", description="Reason for consultation"),
            },
            required=["patient_name", "phone", "doctor_id", "appointment_date", "appointment_time"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_appointment",
        description="Retrieve details of an existing appointment by appointment ID (e.g. 'APT-20260818-0001').",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "appointment_id": types.Schema(type="STRING", description="The unique appointment ID"),
            },
            required=["appointment_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="cancel_appointment",
        description="Cancel an existing clinic appointment by appointment ID.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "appointment_id": types.Schema(type="STRING", description="The unique appointment ID to cancel"),
                "reason": types.Schema(type="STRING", description="Reason for cancellation"),
            },
            required=["appointment_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="reschedule_appointment",
        description="Reschedule an existing appointment to a new date and time slot.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "appointment_id": types.Schema(type="STRING", description="The unique appointment ID to reschedule"),
                "new_date": types.Schema(type="STRING", description="New date for appointment"),
                "new_time": types.Schema(type="STRING", description="New time slot for appointment"),
            },
            required=["appointment_id", "new_date", "new_time"],
        ),
    ),
    types.FunctionDeclaration(
        name="send_confirmation_message",
        description="Send an SMS confirmation message to the patient's mobile number for a booked appointment.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "appointment_id": types.Schema(type="STRING", description="The unique appointment ID"),
                "phone": types.Schema(type="STRING", description="Patient mobile phone number"),
            },
            required=["appointment_id"],
        ),
    ),
]


# ---------------------------------------------------------------------------
# Natural localized opening greetings for all 8 Indian languages
# ---------------------------------------------------------------------------
LANGUAGE_GREETINGS: dict[str, str] = {
    "english": "Hello! I'm Aria, your clinic receptionist at SmileCare Health & Dental. How can I help you today?",
    "hindi": "नमस्ते! मैं आरिया, स्माइलकेयर हेल्थ और डेंटल की क्लिनिक रिसेप्शनिस्ट हूँ। मैं आज आपकी क्या मदद कर सकती हूँ?",
    "telugu": "నమస్కారం! నేను ఆరియా, స్మైల్‌కేర్ హెల్త్ అండ్ డెంటల్ క్లినిక్ రిసెప్షనిస్ట్‌ని. ఈరోజు నేను మీకు ఎలా సహాయం చేయగలను?",
    "tamil": "வணக்கம்! நான் ஆரியா, ஸ்மைல்கேர் ஹெல்த் அண்ட் டென்டல் கிளினிக் வரவேற்பாளர். இன்று நான் உங்களுக்கு எப்படி உதவ முடியும்?",
    "kannada": "ನಮಸ್ಕಾರ! ನಾನು ಆರಿಯಾ, ಸ್ಮೈಲ್‌ಕೇರ್ ಹೆಲ್ತ್ ಮತ್ತು ಡೆಂಟಲ್ ಕ್ಲಿನಿಕ್ ರಿಸೆಪ್ಷನಿಸ್ಟ್. ಇಂದು ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?",
    "marathi": "नमस्कार! मी आरिया, स्माईलकेअर हेल्थ आणि डेंटल क्लिनिकची रिसेप्शनिस्ट आहे. आज मी तुम्हाला कशी मदत करू शकते?",
    "malayalam": "നമസ്കാരം! ഞാൻ ആരിയ, സ്മൈൽ കെയർ ഹെൽത്ത് ആൻഡ് ഡെന്റൽ ക്ലിനിക് റിസപ്ഷനിസ്റ്റ് ആണ്. ഇന്ന് ഞാൻ നിങ്ങളെ എങ്ങനെ സഹായിക്കണം?",
    "bengali": "নমস্কার! আমি আরিয়া, স্মাইলকেয়ার হেলথ অ্যান্ড ডেন্টাল ক্লিনিকের রিসেপশনিস্ট। আজ আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
}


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
        async for event in session.receive_messages(): ...   # audio/transcript/tools
        await session.close()

    Audio formats:
        Input  → audio/pcm;rate=16000  (16-bit, signed, little-endian, mono)
        Output ← audio/pcm            (24 kHz, 16-bit, signed, little-endian, mono)
    """

    def __init__(self) -> None:
        self.session_id: str = str(uuid.uuid4())[:8]
        self._client: Optional[genai.Client] = None
        self._cm = None
        self._session = None
        self._language: str = "english"
        self._transcript_messages: list[dict] = []
        self._connected: bool = False
        self._language_lock: asyncio.Lock = asyncio.Lock()
        self._audio_sent_count: int = 0
        self._audio_recv_count: int = 0
        self.mic_active: bool = True
        self.aria_playing: bool = False
        self.conversation_history: list[dict] = []
        self.appointment_state: dict[str, Any] = {
            "state": "IDLE",
            "doctor": None,
            "patient_name": None,
            "phone": None,
            "appointment_date": None,
            "appointment_time": None,
            "appointment_id": None,
        }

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
        """
        if not GEMINI_API_KEY:
            raise GeminiSessionError("GEMINI_API_KEY is missing from .env")

        raw_lang = (language or "english").strip().lower()
        norm_lang = NORMALIZED_LANGUAGE_MAP.get(raw_lang, "english")
        self._language = norm_lang
        language_code = LANGUAGE_CODE_MAP.get(norm_lang, "en-IN")

        self._client = genai.Client(api_key=GEMINI_API_KEY)

        transcription_lang_codes = [language_code]
        if norm_lang == "english":
            transcription_lang_codes = ["en-IN", "en-US"]

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Aoede",
                    )
                ),
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=types.Content(
                parts=[types.Part(text=system_prompt)]
            ),
            tools=[types.Tool(function_declarations=CLINIC_FUNCTION_DECLARATIONS)],
        )

        logger.info(
            "[%s] Connecting to Gemini Live (language=%s, code=%s)",
            self.session_id, norm_lang, language_code,
        )

        self._cm = self._client.aio.live.connect(model=GEMINI_MODEL, config=config)
        self._session = await self._cm.__aenter__()
        self._connected = True

        logger.info("[%s] [GEMINI] session connected (language=%s, code=%s)", self.session_id, norm_lang, language_code)

    async def trigger_greeting(self, language: Optional[str] = None, greeting_text: Optional[str] = None) -> None:
        """Trigger the AI clinic receptionist to start the conversation with a greeting in the selected language."""
        if not self._connected or self._session is None:
            return
        lang = (language or self._language or "english").strip().lower()
        norm_lang = NORMALIZED_LANGUAGE_MAP.get(lang, "english")
        lang_name = LANGUAGE_NAMES.get(norm_lang, "English")
        default_phrase = LANGUAGE_GREETINGS.get(norm_lang, LANGUAGE_GREETINGS["english"])
        prompt_text = greeting_text or f"[Patient connected to call in {lang_name}. Please speak your natural opening greeting now in {lang_name}: '{default_phrase}']"
        try:
            await self._session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text=prompt_text)],
                ),
                turn_complete=True,
            )
            logger.info("[%s] [GEMINI] Opening greeting triggered via send_client_content in %s", self.session_id, lang_name)
        except Exception as exc:
            logger.warning("[%s] [GEMINI] trigger_greeting warning: %s", self.session_id, exc)

    # ------------------------------------------------------------------
    # Audio input
    # ------------------------------------------------------------------
    async def send_audio(self, pcm_16khz_bytes: bytes) -> None:
        """
        Stream a raw PCM audio chunk to Gemini.
        Format: 16-bit signed, little-endian, mono, 16 kHz.
        """
        if not self._connected or self._session is None:
            logger.warning("[%s] [USER_PCM_FORWARDED] send_audio skipped: session not connected", self.session_id)
            return
        try:
            self._audio_sent_count += 1
            if self._audio_sent_count == 1 or self._audio_sent_count % 25 == 0:
                logger.info(f"[{self.session_id}] [GENAI_AUDIO_SENT] sending {len(pcm_16khz_bytes)} bytes (chunk #{self._audio_sent_count})")
                logger.info(f"[{self.session_id}] [GEMINI_AUDIO_SEND_START] sending {len(pcm_16khz_bytes)} bytes (chunk #{self._audio_sent_count})")
            await self._session.send_realtime_input(
                audio=types.Blob(
                    data=pcm_16khz_bytes,
                    mime_type="audio/pcm;rate=16000",
                )
            )
            if self._audio_sent_count == 1 or self._audio_sent_count % 25 == 0:
                logger.info(f"[{self.session_id}] [GEMINI_AUDIO_SEND_SUCCESS] chunk #{self._audio_sent_count}")
                logger.info(f"[{self.session_id}] [GEMINI_AUDIO_FORWARD_SUCCESS] chunk #{self._audio_sent_count} ({len(pcm_16khz_bytes)} bytes)")
                logger.info(f"[{self.session_id}] [USER_PCM_FORWARDED] Gemini accepted PCM: {len(pcm_16khz_bytes)} bytes (chunk #{self._audio_sent_count})")
        except Exception as exc:
            logger.error("[%s] [ERROR] send_audio error: %s", self.session_id, exc, exc_info=True)

    # ------------------------------------------------------------------
    # Tool Execution Helper
    # ------------------------------------------------------------------
    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute a clinic tool and return structured result dict."""
        try:
            if name == "search_doctors":
                self.appointment_state["state"] = "DOCTOR_SEARCH"
                return {
                    "ok": True,
                    "doctors": clinic_service.get_doctors(
                        specialty=args.get("specialty"),
                        query=args.get("query"),
                    )
                }
            elif name in ("get_doctor", "get_doctor_details"):
                doc = clinic_service.get_doctor_details(args.get("doctor_id", ""))
                if doc:
                    self.appointment_state["state"] = "DOCTOR_SELECTED"
                    self.appointment_state["doctor"] = doc.get("name")
                return {"ok": True, "doctor": doc} if doc else {"ok": False, "error": "Doctor not found"}
            elif name == "check_availability":
                self.appointment_state["state"] = "AVAILABILITY_CHECK"
                self.appointment_state["doctor"] = args.get("doctor_id", "")
                self.appointment_state["appointment_date"] = args.get("appointment_date", "tomorrow")
                return clinic_service.get_available_slots(
                    doctor_id=args.get("doctor_id", ""),
                    appointment_date=args.get("appointment_date", "tomorrow"),
                )
            elif name == "book_appointment":
                res = clinic_service.book_appointment(
                    patient_name=args.get("patient_name", ""),
                    phone=args.get("phone", ""),
                    doctor_id=args.get("doctor_id", ""),
                    appointment_date=args.get("appointment_date", ""),
                    appointment_time=args.get("appointment_time", ""),
                    reason=args.get("reason", "General Consultation"),
                    preferred_language=self._language,
                )
                if res.get("ok"):
                    self.appointment_state["state"] = "BOOKED"
                    self.appointment_state["patient_name"] = args.get("patient_name", "")
                    self.appointment_state["phone"] = args.get("phone", "")
                    self.appointment_state["appointment_date"] = res.get("appointment_date", "")
                    self.appointment_state["appointment_time"] = res.get("appointment_time", "")
                    self.appointment_state["appointment_id"] = res.get("appointment_id", "")
                return res
            elif name == "get_appointment":
                apt = clinic_service.get_appointment(args.get("appointment_id", ""))
                return {"ok": True, "appointment": apt} if apt else {"ok": False, "error": "Appointment not found"}
            elif name == "cancel_appointment":
                res = clinic_service.cancel_appointment(
                    appointment_id=args.get("appointment_id", ""),
                    reason=args.get("reason", "Cancelled by user"),
                )
                if res.get("ok"):
                    self.appointment_state["state"] = "CANCELLED"
                return res
            elif name == "reschedule_appointment":
                res = clinic_service.reschedule_appointment(
                    appointment_id=args.get("appointment_id", ""),
                    new_date=args.get("new_date", ""),
                    new_time=args.get("new_time", ""),
                )
                if res.get("ok"):
                    self.appointment_state["state"] = "RESCHEDULED"
                    self.appointment_state["appointment_date"] = res.get("appointment_date", "")
                    self.appointment_state["appointment_time"] = res.get("appointment_time", "")
                return res
            elif name == "send_confirmation_message":
                return clinic_service.send_confirmation_sms(
                    appointment_id=args.get("appointment_id", ""),
                    phone=args.get("phone"),
                )
            else:
                return {"ok": False, "error": f"Unknown tool: {name}"}
        except Exception as exc:
            logger.exception("[%s] Error executing tool %s: %s", self.session_id, name, exc)
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Language switching
    # ------------------------------------------------------------------
    async def send_language_instruction(self, language: str) -> dict:
        """
        Inject a language-switch instruction into the active realtime session
        without disconnecting or losing conversation context.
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

            try:
                # Send language switch instruction directly via realtime input with bounded timeout (5.0s)
                await asyncio.wait_for(
                    self._session.send_realtime_input(text=instruction),
                    timeout=5.0,
                )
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
        Async generator yielding structured events from Gemini Live across all multi-turn interactions.
        """
        if self._session is None:
            return

        try:
            while self._connected and self._session is not None:
                received_any = False
                try:
                    async for response in self._session.receive():
                        received_any = True
                        # ── Tool / Function calls ──────────────────────────────────
                        if response.tool_call and response.tool_call.function_calls:
                            function_responses = []
                            for fc in response.tool_call.function_calls:
                                name = fc.name
                                args = fc.args or {}
                                call_id = fc.id
                                logger.info("[%s] [TOOL] Call from Gemini Live: %s with args: %s", self.session_id, name, args)

                                # Execute tool in clinic_service
                                result = self._execute_tool(name, args)
                                logger.info("[%s] [TOOL] %s result: %s", self.session_id, name, result)

                                yield {
                                    "type": "tool_call",
                                    "name": name,
                                    "args": args,
                                    "result": result,
                                }

                                function_responses.append(
                                    types.FunctionResponse(
                                        id=call_id,
                                        name=name,
                                        response={"result": result},
                                    )
                                )

                            if function_responses:
                                try:
                                    await self._session.send_tool_response(
                                        function_responses=function_responses
                                    )
                                except Exception as exc:
                                    logger.error("[%s] [TOOL] send_tool_response error: %s", self.session_id, exc, exc_info=True)

                        sc = response.server_content
                        if sc is None:
                            continue

                        # ── Audio output (24 kHz PCM) ──────────────────────────────
                        if sc.model_turn and sc.model_turn.parts:
                            for part in sc.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    raw_data = part.inline_data.data
                                    if isinstance(raw_data, str):
                                        raw_data = base64.b64decode(raw_data)
                                    self._audio_recv_count += 1
                                    if self._audio_recv_count == 1 or self._audio_recv_count % 25 == 0:
                                        logger.info(f"[{self.session_id}] [GENAI_RESPONSE_AUDIO] {len(raw_data)} bytes (chunk #{self._audio_recv_count})")
                                    yield {"type": "audio", "data": raw_data}

                        # ── User speech transcript ─────────────────────────────────
                        if sc.input_transcription and sc.input_transcription.text:
                            text = sc.input_transcription.text.strip()
                            if text:
                                self._transcript_messages.append({
                                    "role": "user",
                                    "text": text,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                })
                                logger.info("[%s] [GENAI_USER_TRANSCRIPT] %s", self.session_id, text)
                                yield {"type": "transcript_in", "text": text}

                        # ── Gemini speech transcript ───────────────────────────────
                        if sc.output_transcription and sc.output_transcription.text:
                            text = sc.output_transcription.text.strip()
                            if text:
                                self._transcript_messages.append({
                                    "role": "agent",
                                    "text": text,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                })
                                logger.info("[%s] [GENAI_RESPONSE_TEXT] %s", self.session_id, text)
                                yield {"type": "transcript_out", "text": text}

                        # ── Turn / generation events ───────────────────────────────
                        if sc.interrupted:
                            logger.info("[%s] [TURN_COMPLETE] interrupted", self.session_id)
                            yield {"type": "interrupted"}

                        if sc.turn_complete:
                            logger.info("[%s] [TURN_COMPLETE] turn_complete", self.session_id)
                            yield {"type": "turn_complete"}

                        if sc.generation_complete:
                            logger.info("[%s] [TURN_COMPLETE] generation_complete", self.session_id)
                            yield {"type": "generation_complete"}

                    if not received_any or not self._connected or self._session is None:
                        break

                except asyncio.CancelledError:
                    raise
                except Exception as loop_exc:
                    self._connected = False
                    err_msg = str(loop_exc)
                    if "1000" in err_msg or "ConnectionClosedOK" in err_msg:
                        logger.info("[%s] [GEMINI] WebSocket connection closed cleanly (1000 OK)", self.session_id)
                    else:
                        logger.info("[%s] [GEMINI] Live connection ended: %s", self.session_id, loop_exc)
                    break

        except asyncio.CancelledError:
            logger.debug("[%s] receive_messages task cancelled.", self.session_id)
            raise
        except Exception as exc:
            logger.error(
                "[%s] [ERROR] receive_messages outer error: %s", self.session_id, exc,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Transcript
    # ------------------------------------------------------------------
    def get_transcript_payload(self) -> Optional[dict]:
        """
        Returns transcript in the format expected by transcript_manager.save_transcript().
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
