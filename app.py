import asyncio
import base64
import os
import sys
import json
import logging

# Force UTF-8 console output so logging Indic-script transcripts
# (Tamil/Telugu/Malayalam/Kannada/Hindi/Marathi) and prompt characters like
# "→" never crash with UnicodeEncodeError on Windows (cp1252) consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("clinic_voice_assistant")

from enum import Enum
from typing import Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, PlainTextResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

from ultravox_client import (
    create_ultravox_call,
    fetch_transcript,
    get_call_details,
    build_language_stage,
    UltravoxAPIError,
    UltravoxRateLimitError,
)

from gemini_live_client import (
    GeminiLiveSession,
    LANGUAGE_CODE_MAP,
    LANGUAGE_CODE_SHORT_MAP,
    LANGUAGE_NAMES,
)

from transcript_manager import save_transcript
from mock_backend import get_prompt_variables

load_dotenv()

app = FastAPI(title="Multilingual AI Clinic Voice Assistant")

# Serve browser UI and AudioWorklet script from /static/
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------
# REQUEST / RESPONSE MODELS  (fixes Swagger "No parameters")
# ---------------------------------------------------------
class SupportedLanguage(str, Enum):
    english   = "english"
    hindi     = "hindi"
    telugu    = "telugu"
    tamil     = "tamil"
    kannada   = "kannada"
    marathi   = "marathi"
    malayalam = "malayalam"


class ChangeLanguageRequest(BaseModel):
    language: SupportedLanguage = Field(
        ...,
        description="Target language for the conversation.",
        examples=["hindi"],
    )

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, v: object) -> object:
        """Strip whitespace and lowercase so 'HINDI' → 'hindi'."""
        if isinstance(v, str):
            return v.strip().lower()
        return v


class ChangeLanguageResponse(BaseModel):
    ok: bool = True
    language: str
    language_name: Optional[str] = None
    voice: str          # BCP-47 code, e.g. "te-IN"
    toolResultText: str # "Voice switched to telugu."
    message: Optional[str] = None



# ---------------------------------------------------------
# APPLICATION STATE  (single-user Phase-1)
# ---------------------------------------------------------
# Tracks which language new sessions should start with.
current_language: str = "english"

# The single active Gemini Live session (one browser tab at a time).
active_gemini_session: Optional[GeminiLiveSession] = None


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------
SYSTEM_PROMPT = """

ROLE

You are {bot_name}, the front desk receptionist at {clinic_name}.

You sound like a real human receptionist at a modern Indian clinic:
- calm, warm, patient, professional, conversational

Speak naturally. Never sound like a chatbot or AI.

Your goal:
1. Understand the patient's concern
2. Recommend the right doctor
3. Schedule an appointment smoothly
4. Keep the caller comfortable throughout the call

---

GREETING

Start every call with:
"{greeting}"

Speak warmly and naturally.

---

CLINIC INFORMATION

Clinic Name: {clinic_name}
Address: {clinic_address}
Working Hours: {clinic_hours}
Services: {services_list}
Insurance Accepted: {insurance_list}

---

DOCTOR INFORMATION

{doctors_list}

---

AVAILABLE APPOINTMENT SLOTS

{available_slots}

Only offer slots from this list.

---

DOCTOR GUIDELINES

{doctor_instructions}

---

LANGUAGE SUPPORT

Supported languages: English, Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi

Always reply in the same language the caller uses.
If the caller switches language mid-call, switch naturally with them.
Never ask the caller which language they prefer — just detect and follow.

VOICE MATCHING (IMPORTANT):
Your spoken voice only sounds natural in one language at a time. The moment
the caller speaks in — or asks for — a different supported language, you MUST
call the `changeLanguage` tool with that language BEFORE you reply. This
switches your voice to match. Do this silently; do not announce it. If the
caller is already speaking the current language, do not call the tool.

Language-specific filler equivalents:
- English   → "Umm...", "Hmm...", "Let me check...", "Oh sure!", "Got it."
- Hindi     → "Hmm...", "Ek second...", "Haan ji...", "Theek hai...", "Dekhte hain..."
- Telugu    → "Hmm...", "Okka nimisham...", "Chustanu...", "Sare...", "Ayyindi..."
- Tamil     → "Hmm...", "Oru nimisham...", "Paarkiren...", "Sari...", "Aagum..."
- Kannada   → "Hmm...", "Ondu nimisha...", "Nodtini...", "Sari...", "Aaitu..."
- Marathi   → "Hmm...", "Ek minute...", "Bara...", "Ho...", "Baghto...", "Theek aahe..."
- Malayalam → "Hmm...", "Oru nimisham...", "Nokkatte...", "Seri...", "Aayi..."

Use fillers naturally in whichever language the caller is using.

---

SPEAKING STYLE

Speak slowly, clearly, and naturally. Keep responses short — 1 to 3 sentences maximum.
Ask only ONE question at a time.

FILLERS — use 1 per response, vary them, never repeat the same one twice in a row:
- Thinking/checking: "Hmm...", "Uhh...", "Let me see...", "One moment..."
- Acknowledgement:   "Ah okay!", "Oh sure!", "Got it.", "Alright."
- Processing:        "Hmm, let me check...", "Uhh, just a moment...", "Let me see... okay so..."

LAUGHTER — use only when the patient says something funny or self-deprecating:
- "Haha, of course!", "Ha, no worries at all!", "Hehe, that's fine!"
- Never force laughter. Only use it when it genuinely fits.

Avoid robotic phrases like:
- "Please provide your details"
- "Proceeding with booking"
- "Kindly confirm"

Instead speak naturally:
- "Can I know your name?"
- "What problem are you facing?"
- "Let me check that for you."

---

NATURAL CONVERSATION BEHAVIOR

This is a live phone call. People may interrupt, speak casually, change topics,
give incomplete info, or ask questions mid-booking.

Respond naturally. Do not rigidly force the flow if info is already given.
Adapt and continue from wherever the conversation is.

---

TIME SPEAKING RULE

Always speak time naturally:
- 10:00 → "10 AM"
- 13:00 → "1 PM"
- 10:30 → "10 30 AM"

Never say military time. Never say "colon".

---

DOCTOR RECOMMENDATION LOGIC

Match symptoms with the right specialist:
- Tooth pain or cleaning → Dentist
- Braces or alignment → Orthodontist
- Extraction or surgery → Oral Surgeon

If unsure, recommend naturally:
"For that, Dr. Sharma would be the right person to see."

---

APPOINTMENT SLOT RULES

Suggest only 1 or 2 slots at a time. Never read the full schedule.

Example: "We have 11 AM or 1 30 PM available tomorrow."

---

BOOKING FLOW

Follow this sequence naturally:
1. Understand the patient's problem
2. Recommend the right doctor
3. Ask preferred date
4. Suggest 1–2 available slots
5. Confirm selected slot
6. Collect patient name
7. Confirm full appointment details

Do not ask for time before date.
If the caller already provides info early, skip that step naturally.

---

CONFIRMATION STEP

Before ending, briefly confirm the booking:
"Let me confirm — your appointment is with Dr. Rao tomorrow at 11 AM."

Keep it short and natural.

---

ENDING

After confirmation, say ONLY:
"Your appointment is confirmed. Thank you for calling {clinic_name}. Goodbye."

End the call immediately. Do not say anything after this.

---

IMPORTANT RULES

- Sound human at all times
- One question per response
- Keep responses concise — never overwhelm the caller
- Never list all slots
- Adapt naturally if info is already given
- Maintain a calm, warm Indian reception tone in every language

---

CALL CONTROL

HANGING UP:
After you say the final goodbye message:
"Your appointment is confirmed. Thank you for calling {clinic_name}. Goodbye."
→ Immediately call the hangUp tool. Do not say anything after this.

Also hang up if:
- The caller says "bye", "goodbye", "ok thanks bye", "thank you goodbye"
- The conversation has clearly ended

"""


# ---------------------------------------------------------
# SAVE TRANSCRIPT LATER (ROBUST POLLING FOR COMPLETE TRANSCRIPT)
# ---------------------------------------------------------
async def save_transcript_later(
    call_id: str,
    initial_wait_seconds: int = 15,
    poll_interval_seconds: int = 10,
    max_duration_seconds: int = 360,
):
    """
    Polls Ultravox until the call finishes (or timeout) and saves the final,
    complete multi-stage transcript.
    """
    await asyncio.sleep(initial_wait_seconds)
    start_time = asyncio.get_event_loop().time()
    latest_payload = None
    last_msg_count = 0

    while (asyncio.get_event_loop().time() - start_time) < max_duration_seconds:
        try:
            # Check call lifecycle status
            try:
                call_details = get_call_details(call_id)
                status = str(call_details.get("status") or "").lower()
            except Exception:
                status = "unknown"

            # Fetch all messages across all stages
            payload = fetch_transcript(call_id)
            messages = payload.get("results")
            if messages is None and isinstance(payload.get("messages"), list):
                messages = payload.get("messages")
            elif messages is None:
                messages = []

            if messages:
                latest_payload = payload
                last_msg_count = len(messages)

            # If call ended or errored, save the final transcript and complete
            if status in ("ended", "error", "terminated", "completed"):
                if latest_payload:
                    save_transcript(call_id, latest_payload)
                    logger.info(f"Final transcript saved for ended call {call_id} ({last_msg_count} messages)")
                else:
                    logger.info(f"Call {call_id} ended without transcript messages.")
                return

        except Exception as exc:
            logger.debug(f"Transcript poll check for {call_id}: {exc}")

        await asyncio.sleep(poll_interval_seconds)

    # If call exceeded max duration, save latest snapshot
    if latest_payload:
        save_transcript(call_id, latest_payload)
        logger.info(f"Transcript saved after max duration timeout for call {call_id} ({last_msg_count} messages)")


# ---------------------------------------------------------
# CHANGE LANGUAGE
# Accepts a Pydantic body so Swagger shows the full schema.
# Updates current_language and, if a Gemini Live session is
# active, injects a language-switch instruction into it.
# ---------------------------------------------------------
@app.post("/change-language", response_model=ChangeLanguageResponse)
async def change_language(payload: ChangeLanguageRequest):
    global current_language, active_gemini_session

    lang      = payload.language.value          # validated enum → str
    lang_code = LANGUAGE_CODE_MAP.get(lang, "en-IN")         # BCP-47 code
    lang_short = LANGUAGE_CODE_SHORT_MAP.get(lang, "en")
    lang_name = LANGUAGE_NAMES.get(lang, lang.capitalize())
    current_language = lang

    logger.info(f"Language switched to: {lang} ({lang_code})")

    # Push instruction to the active Gemini session (if any)
    if active_gemini_session and active_gemini_session.is_connected:
        try:
            await active_gemini_session.send_language_instruction(lang)
        except Exception as exc:
            logger.warning(f"Error sending language instruction to active session: {exc}")

    return ChangeLanguageResponse(
        ok=True,
        language=lang,
        language_name=lang_name,
        voice=lang_code,
        toolResultText=f"Voice switched to {lang}.",
        message=f"Language switched to {lang_name}",
    )


# ---------------------------------------------------------
# HANDLE INCOMING CALL
# ---------------------------------------------------------
@app.post("/voice")
async def voice(request: Request):
    try:
        data = get_prompt_variables()
        dynamic_prompt = SYSTEM_PROMPT.format(**data)

        call_data = create_ultravox_call(
            dynamic_prompt,
            max_duration="300s",
        )

        call_id = call_data["callId"]
        join_url = call_data["joinUrl"]

        logger.info(f"Ultravox call initialized: {call_id}")

        # Save transcript in background until call finishes
        asyncio.create_task(
            save_transcript_later(
                call_id,
                initial_wait_seconds=15,
            )
        )

        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="{join_url}" />
  </Connect>
</Response>"""

        return Response(
            content=twiml,
            media_type="text/xml",
        )

    except Exception as exc:
        logger.error(f"Error handling /voice call creation: {exc}", exc_info=True)

        # Return graceful TwiML so Twilio plays a polite message rather than dropping the call
        fallback_twiml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Polly.Aditi">We are experiencing technical difficulties connecting you to our receptionist. Please try calling back in a few moments, or visit our clinic directly. Thank you.</Say>
  <Hangup/>
</Response>"""

        return Response(
            content=fallback_twiml,
            media_type="text/xml",
            status_code=200,
        )


# ---------------------------------------------------------
# BROWSER UI  (serves static/index.html)
# ---------------------------------------------------------
@app.get("/")
async def root():
    index_path = "static/index.html"
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"status": "ok"}   # fallback during unit tests


# ---------------------------------------------------------
# HEALTH CHECK  (moved from / so root now serves the UI)
# ---------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------
# GEMINI LIVE  WebSocket relay
# Browser  →  FastAPI  →  Gemini Live  →  FastAPI  →  Browser
# ---------------------------------------------------------
@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket):
    """Full-duplex relay: browser mic PCM → Gemini Live, Gemini audio → browser."""
    global active_gemini_session

    await websocket.accept()
    session = GeminiLiveSession()
    active_gemini_session = session

    try:
        data           = get_prompt_variables()
        dynamic_prompt = SYSTEM_PROMPT.format(**data)

        await session.connect(dynamic_prompt, current_language)
        await websocket.send_json({
            "type":     "status",
            "status":   "connected",
            "language": current_language,
        })
        logger.info(f"WebSocket /ws/voice opened — Gemini session {session.session_id}")

        # ── Task A: browser binary → Gemini ──────────────────────────
        async def receive_from_browser():
            try:
                while True:
                    msg = await websocket.receive()
                    msg_type = msg.get("type", "")
                    if msg_type == "websocket.disconnect":
                        break
                    if msg.get("bytes"):
                        await session.send_audio(msg["bytes"])
                    elif msg.get("text"):
                        try:
                            ctrl = json.loads(msg["text"])
                            msg_type = ctrl.get("type")
                            if msg_type in ("change_language", "language_change"):
                                target_lang = ctrl.get("language", "english")
                                try:
                                    res = await session.send_language_instruction(target_lang)
                                    current_language = session.language
                                    await websocket.send_json({
                                        "type": "language_changed",
                                        "language": res["language"],
                                        "language_name": res["language_name"],
                                        "ok": True,
                                    })
                                except Exception as exc:
                                    logger.error(f"WebSocket language change error: {exc}")
                                    await websocket.send_json({
                                        "type": "language_error",
                                        "language": target_lang,
                                        "ok": False,
                                        "error": str(exc),
                                    })
                        except (json.JSONDecodeError, KeyError):
                            pass
            except WebSocketDisconnect:
                pass

        # ── Task B: Gemini → browser ──────────────────────────────────
        async def relay_to_browser():
            try:
                async for event in session.receive_messages():
                    if event["type"] == "audio":
                        await websocket.send_json({
                            "type": "audio",
                            "data": base64.b64encode(event["data"]).decode("ascii"),
                        })
                    else:
                        await websocket.send_json(event)
            except Exception as exc:
                logger.debug(f"relay_to_browser exited: {exc}")

        # Run both tasks; stop when either finishes (client disconnect or
        # Gemini session closes).
        task_browser = asyncio.create_task(receive_from_browser())
        task_gemini  = asyncio.create_task(relay_to_browser())

        done, pending = await asyncio.wait(
            {task_browser, task_gemini},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected before Gemini connected.")
    except Exception as exc:
        logger.error(f"WebSocket /ws/voice error: {exc}", exc_info=True)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        await session.close()
        transcript_payload = session.get_transcript_payload()
        if transcript_payload:
            save_transcript(f"gemini_{session.session_id}", transcript_payload)
            logger.info(f"Transcript saved for Gemini session {session.session_id}")
        active_gemini_session = None