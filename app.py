import asyncio
import base64
import os
import sys
import json
import logging
from enum import Enum
from typing import Optional, Any

# Force UTF-8 console output so logging Indic-script transcripts
# (Tamil/Telugu/Malayalam/Kannada/Hindi/Marathi/Bengali) and prompt characters
# never crash with UnicodeEncodeError on Windows consoles.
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

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException, Query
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

import clinic_service
from transcript_manager import save_transcript
from mock_backend import get_prompt_variables

load_dotenv()

app = FastAPI(title="Multilingual AI Clinic Voice Assistant")

# Serve browser UI and AudioWorklet script from /static/
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------
# REQUEST / RESPONSE MODELS
# ---------------------------------------------------------
class SupportedLanguage(str, Enum):
    english   = "english"
    hindi     = "hindi"
    telugu    = "telugu"
    tamil     = "tamil"
    kannada   = "kannada"
    marathi   = "marathi"
    malayalam = "malayalam"
    bengali   = "bengali"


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


class BookAppointmentRequest(BaseModel):
    patient_name: str = Field(..., description="Full name of the patient", examples=["Shivaji Rao"])
    phone: str = Field(..., description="Contact phone number", examples=["9876543210"])
    doctor_id: str = Field(..., description="Doctor ID or exact name", examples=["doc_derm_03"])
    appointment_date: str = Field(..., description="Date (YYYY-MM-DD or 'tomorrow')", examples=["tomorrow"])
    appointment_time: str = Field(..., description="Time slot (e.g. '10:30 AM')", examples=["10:30 AM"])
    reason: Optional[str] = Field("General Consultation", description="Reason for visit")
    age: Optional[int] = Field(None, description="Patient age")
    preferred_language: Optional[str] = Field("english", description="Preferred language")


class CancelAppointmentRequest(BaseModel):
    reason: Optional[str] = Field("Cancelled by patient", description="Reason for cancellation")


class RescheduleAppointmentRequest(BaseModel):
    new_date: str = Field(..., description="New appointment date (e.g. '2026-08-19' or 'tomorrow')")
    new_time: str = Field(..., description="New appointment time (e.g. '02:00 PM')")


# ---------------------------------------------------------
# APPLICATION STATE  (single-user Phase-1)
# ---------------------------------------------------------
current_language: str = "english"
active_gemini_session: Optional[GeminiLiveSession] = None


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------
SYSTEM_PROMPT = """
ROLE

You are {bot_name}, the front desk AI clinic receptionist at {clinic_name}.

You sound like a real, warm, patient, professional human receptionist at a top modern clinic in India:
- Calm, friendly, conversational, empathetic, concise
- Never sound like a robotic IVR or generic bot
- Speak 1 to 3 short sentences per turn
- Ask only ONE question at a time

---

YOUR MAIN RESPONSIBILITIES:
1. Greet the patient warmly and understand their health issue or consultation goal.
2. Recommend the right specialist or doctor from our clinic directory using the `search_doctors` tool.
3. Check available slots using the `check_availability` tool. Offer 1 or 2 slots naturally (e.g. "We have 10:30 AM or 3:00 PM tomorrow. Which works better for you?").
4. Collect patient details: Full Name and Phone Number (and age/reason if relevant).
5. ALWAYS CONFIRM booking details (Doctor name, Specialty, Date, Time, Patient Name) with the patient before calling `book_appointment`.
6. Once the patient says Yes/Confirms, call `book_appointment` and announce the confirmed Appointment ID.
7. Assist with rescheduling or cancelling existing appointments using `reschedule_appointment` and `cancel_appointment`.

---

GREETING:
Your very first spoken response when the patient connects must be your opening greeting:
"{greeting}"
Then listen carefully and assist the patient.

---

CLINIC INFORMATION:
Clinic Name: {clinic_name}
Address: {clinic_address}
Working Hours: {clinic_hours}
Services: {services_list}
Insurance Accepted: {insurance_list}

---

DOCTOR DIRECTORY & SPECIALTIES:
{doctors_list}

---

AVAILABLE SLOTS & RULES:
- Always use `check_availability` to see live real-time slots.
- Never invent slots or doctors.
- Never read an entire list of 10 slots; offer only 1 or 2 convenient slots at a time.

---

SAFETY & CLINICAL BOUNDARIES:
- You are a receptionist, NOT a doctor.
- NEVER diagnose illnesses, NEVER prescribe drugs or medications, and NEVER suggest specific dosages.
- If a caller has severe chest pain, breathing difficulty, severe bleeding, or acute emergency symptoms:
  Immediately tell them: "This sounds like a medical emergency. Please go to the nearest emergency hospital immediately or call 108/112."

---

MULTILINGUAL SUPPORT:
Supported languages: English, Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi, Bengali.

Always reply naturally in the language the caller speaks.
If the caller asks to speak or starts speaking in another language, adapt instantly and naturally.
Do not ask for language preference upfront — just follow the user's language smoothly.

Language Fillers (use naturally):
- English   → "Umm...", "Hmm...", "Let me check...", "Oh sure!", "Got it."
- Hindi     → "Hmm...", "Ek second...", "Haan ji...", "Theek hai...", "Dekhte hain..."
- Telugu    → "Hmm...", "Okka nimisham...", "Chustanu...", "Sare...", "Ayyindi..."
- Tamil     → "Hmm...", "Oru nimisham...", "Paarkiren...", "Sari...", "Aagum..."
- Kannada   → "Hmm...", "Ondu nimisha...", "Nodtini...", "Sari...", "Aaitu..."
- Marathi   → "Hmm...", "Ek minute...", "Bara...", "Ho...", "Baghto...", "Theek aahe..."
- Malayalam → "Hmm...", "Oru nimisham...", "Nokkatte...", "Seri...", "Aayi..."
- Bengali   → "Hmm...", "Ek minute...", "Achha...", "Theek ache...", "Dekhchhi..."

---

CONFIRMATION & BOOKING SEQUENCE:
1. Caller: "I want to see a skin doctor."
2. Receptionist: "Let me check... We have Dr. Priya Sharma, our dermatologist. Would you like an appointment with her tomorrow?"
3. Caller: "Yes, what time?"
4. Receptionist: (calls `check_availability`) "Dr. Priya Sharma is available tomorrow at 10:30 AM or 3:00 PM. Which works best for you?"
5. Caller: "10:30 AM."
6. Receptionist: "Great! May I have your name and phone number please?"
7. Caller: "Shivaji, 9876543210."
8. Receptionist: "Let me confirm: Dr. Priya Sharma, Dermatology, tomorrow at 10:30 AM for Shivaji. Shall I confirm this booking?"
9. Caller: "Yes, please book it."
10. Receptionist: (calls `book_appointment`) "Your appointment is confirmed! Your Appointment ID is APT-20260818-0001. We look forward to seeing you at {clinic_name}."
"""


# ---------------------------------------------------------
# REST API: DOCTOR & CLINIC ENDPOINTS
# ---------------------------------------------------------
@app.get("/api/doctors")
async def api_get_doctors(
    specialty: Optional[str] = Query(None, description="Filter by medical specialty"),
    query: Optional[str] = Query(None, description="Search query by name or specialty"),
):
    """Retrieve list of clinic doctors with optional specialty filtering."""
    doctors = clinic_service.get_doctors(specialty=specialty, query=query)
    return {"ok": True, "count": len(doctors), "doctors": doctors}


@app.get("/api/doctors/{doctor_id}")
async def api_get_doctor(doctor_id: str):
    """Retrieve details for a specific doctor by ID."""
    doc = clinic_service.get_doctor(doctor_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Doctor '{doctor_id}' not found")
    return {"ok": True, "doctor": doc}


@app.get("/api/specialties")
async def api_get_specialties():
    """Retrieve distinct medical specialties offered by the clinic."""
    specialties = clinic_service.get_specialties()
    return {"ok": True, "specialties": specialties}


@app.get("/api/appointments/availability")
async def api_get_availability(
    doctor_id: str = Query(..., description="Doctor ID or name"),
    date: str = Query("tomorrow", description="Date (YYYY-MM-DD or 'tomorrow')"),
):
    """Check available booking slots for a doctor on a specific date."""
    result = clinic_service.get_available_slots(doctor_id=doctor_id, appointment_date=date)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("error", "Doctor not found"))
    return result


@app.post("/api/appointments")
async def api_book_appointment(payload: BookAppointmentRequest):
    """Book a new clinic appointment with double-booking prevention."""
    result = clinic_service.book_appointment(
        patient_name=payload.patient_name,
        phone=payload.phone,
        doctor_id=payload.doctor_id,
        appointment_date=payload.appointment_date,
        appointment_time=payload.appointment_time,
        reason=payload.reason or "General Consultation",
        age=payload.age,
        preferred_language=payload.preferred_language or "english",
    )
    if not result.get("ok"):
        status_code = 409 if result.get("slot_conflict") else 400
        raise HTTPException(status_code=status_code, detail=result.get("error", "Failed to book appointment"))
    return result


@app.get("/api/appointments")
async def api_get_all_appointments(limit: int = Query(50, ge=1, le=200)):
    """Retrieve recent appointments."""
    appointments = clinic_service.get_all_appointments(limit=limit)
    return {"ok": True, "count": len(appointments), "appointments": appointments}


@app.get("/api/appointments/{appointment_id}")
async def api_get_appointment(appointment_id: str):
    """Retrieve appointment details by appointment ID."""
    apt = clinic_service.get_appointment(appointment_id)
    if not apt:
        raise HTTPException(status_code=404, detail=f"Appointment '{appointment_id}' not found")
    return {"ok": True, "appointment": apt}


@app.post("/api/appointments/{appointment_id}/cancel")
async def api_cancel_appointment(appointment_id: str, payload: Optional[CancelAppointmentRequest] = None):
    """Cancel an appointment."""
    reason = payload.reason if payload else "Cancelled by patient"
    result = clinic_service.cancel_appointment(appointment_id=appointment_id, reason=reason)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("error", "Appointment not found"))
    return result


@app.post("/api/appointments/{appointment_id}/reschedule")
async def api_reschedule_appointment(appointment_id: str, payload: RescheduleAppointmentRequest):
    """Reschedule an existing appointment."""
    result = clinic_service.reschedule_appointment(
        appointment_id=appointment_id,
        new_date=payload.new_date,
        new_time=payload.new_time,
    )
    if not result.get("ok"):
        status_code = 409 if result.get("slot_conflict") else 400
        raise HTTPException(status_code=status_code, detail=result.get("error", "Reschedule failed"))
    return result


# ---------------------------------------------------------
# CHANGE LANGUAGE
# ---------------------------------------------------------
@app.post("/change-language", response_model=ChangeLanguageResponse)
async def change_language(payload: ChangeLanguageRequest):
    global current_language, active_gemini_session

    lang       = payload.language.value
    lang_code  = LANGUAGE_CODE_MAP.get(lang, "en-IN")
    lang_short = LANGUAGE_CODE_SHORT_MAP.get(lang, "en")
    lang_name  = LANGUAGE_NAMES.get(lang, lang.capitalize())

    if active_gemini_session and active_gemini_session.is_connected:
        try:
            await active_gemini_session.send_language_instruction(lang)
            current_language = active_gemini_session.language
        except Exception as exc:
            logger.error(f"Error sending language instruction to active session: {exc}", exc_info=True)
            current_language = lang
    else:
        current_language = lang

    logger.info(f"Language switched to: {lang} ({lang_code})")

    return ChangeLanguageResponse(
        ok=True,
        language=lang,
        language_name=lang_name,
        voice=lang_code,
        toolResultText=f"Voice switched to {lang}.",
        message=f"Language switched to {lang_name}",
    )


# ---------------------------------------------------------
# TELEPHONY VOIP / VOICE ENDPOINT (Ultravox Fallback)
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

        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="{join_url}" />
  </Connect>
</Response>"""

        return Response(content=twiml, media_type="text/xml")

    except Exception as exc:
        logger.error(f"Error handling /voice call creation: {exc}", exc_info=True)

        fallback_twiml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Polly.Aditi">We are experiencing technical difficulties connecting you to our receptionist. Please try calling back in a few moments, or visit our clinic directly. Thank you.</Say>
  <Hangup/>
</Response>"""

        return Response(content=fallback_twiml, media_type="text/xml", status_code=200)


# ---------------------------------------------------------
# BROWSER UI & HEALTH CHECK
# ---------------------------------------------------------
@app.get("/")
async def root():
    index_path = "static/index.html"
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"status": "ok"}


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------------------------------------------------------
# GEMINI LIVE WebSocket Relay
# ---------------------------------------------------------
@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket):
    """Full-duplex relay: browser mic PCM → Gemini Live, Gemini audio → browser."""
    global active_gemini_session

    await websocket.accept()
    session = GeminiLiveSession()
    active_gemini_session = session
    logger.info(f"[SERVER_WS_CONNECTED] browser connected (session: {session.session_id})")
    logger.info(f"[WS_CONNECTED] browser connected (session: {session.session_id})")

    try:
        data = get_prompt_variables()
        dynamic_prompt = SYSTEM_PROMPT.format(**data)

        logger.info(f"[GEMINI] connecting (session: {session.session_id}, language: {current_language})")
        await session.connect(dynamic_prompt, current_language)
        await websocket.send_json({
            "type":     "status",
            "status":   "connected",
            "language": current_language,
        })
        logger.info(f"[GEMINI] connected (session: {session.session_id}, language: {current_language})")

        # Kick off the receptionist greeting turn in the selected language
        await session.trigger_greeting(current_language)
        logger.info(f"[SESSION] keeping live session open (session: {session.session_id})")

        pcm_rx_count = 0

        # ── Task A: browser binary/text → Gemini ──────────────────────
        async def receive_from_browser():
            nonlocal pcm_rx_count
            global current_language
            try:
                while True:
                    msg = await websocket.receive()
                    msg_type = msg.get("type", "")
                    if msg_type == "websocket.disconnect":
                        break
                    if msg.get("bytes"):
                        pcm_bytes = msg["bytes"]
                        pcm_rx_count += 1
                        if pcm_rx_count == 1 or pcm_rx_count % 25 == 0:
                            logger.info(f"[SERVER_AUDIO_RECEIVED] bytes={len(pcm_bytes)} (chunk #{pcm_rx_count})")
                            logger.info(f"[BACKEND_AUDIO_RECEIVED] {len(pcm_bytes)} bytes (chunk #{pcm_rx_count})")
                            logger.info(f"[WS_AUDIO_RECEIVED] chunk #{pcm_rx_count} ({len(pcm_bytes)} bytes)")
                            logger.info(f"[MIC_AUDIO_RECEIVED] chunk #{pcm_rx_count} ({len(pcm_bytes)} bytes)")
                            logger.info(f"[WS_AUDIO_BYTES] {len(pcm_bytes)} bytes (chunk #{pcm_rx_count})")
                            logger.info(f"[PCM_VALIDATED] rate=16000 channels=1 sample_width=2 bytes={len(pcm_bytes)}")
                            logger.info(f"[USER_PCM_RECEIVED] chunk #{pcm_rx_count} ({len(pcm_bytes)} bytes)")
                            logger.info(f"[USER_PCM_FORWARDED] forwarding PCM to Gemini: {len(pcm_bytes)} bytes (chunk #{pcm_rx_count})")
                        await session.send_audio(pcm_bytes)
                    elif msg.get("text"):
                        try:
                            ctrl = json.loads(msg["text"])
                            ctrl_type = ctrl.get("type")
                            if ctrl_type in ("change_language", "language_change"):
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
                                    logger.error(f"[ERROR] WebSocket language change error: {exc}", exc_info=True)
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
            except Exception as exc:
                logger.error(f"[ERROR] receive_from_browser error: {exc}", exc_info=True)

        gemini_tx_count = 0

        # ── Task B: Gemini → browser ──────────────────────────────────
        async def relay_to_browser():
            nonlocal gemini_tx_count
            try:
                async for event in session.receive_messages():
                    if event["type"] == "audio":
                        gemini_tx_count += 1
                        if gemini_tx_count == 1 or gemini_tx_count % 25 == 0:
                            logger.info(f"[GENAI_RESPONSE_AUDIO] sending response audio to browser ({len(event['data'])} bytes, chunk #{gemini_tx_count})")
                        await websocket.send_json({
                            "type": "audio",
                            "data": base64.b64encode(event["data"]).decode("ascii"),
                        })
                    else:
                        if event["type"] == "transcript_in":
                            logger.info(f"[GENAI_USER_TRANSCRIPT] {event.get('text')}")
                        elif event["type"] == "transcript_out":
                            logger.info(f"[GENAI_RESPONSE_TEXT] {event.get('text')}")
                        elif event["type"] in ("turn_complete", "generation_complete", "interrupted"):
                            logger.info(f"[TURN_COMPLETE] {event['type']}")
                        await websocket.send_json(event)
            except WebSocketDisconnect:
                pass
            except Exception as exc:
                logger.error(f"[ERROR] relay_to_browser error: {exc}", exc_info=True)

        task_browser = asyncio.create_task(receive_from_browser(), name="browser_rx")
        task_gemini  = asyncio.create_task(relay_to_browser(), name="gemini_relay")

        done, pending = await asyncio.wait(
            {task_browser, task_gemini},
            return_when=asyncio.FIRST_COMPLETED,
        )

        close_reason = "client disconnected or normal exit"
        for t in done:
            exc = t.exception()
            if exc:
                close_reason = f"error in {t.get_name()}: {exc}"
            else:
                close_reason = f"{t.get_name()} finished"
        logger.info(f"[SESSION] closed reason: {close_reason}")

        for task in pending:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    except WebSocketDisconnect:
        logger.info(f"[WS] browser disconnected before session complete (session: {session.session_id})")
    except Exception as exc:
        logger.error(f"[ERROR] WebSocket /ws/voice error: {exc}", exc_info=True)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        await session.close()
        logger.info(f"[WS] browser disconnected (session: {session.session_id})")
        transcript_payload = session.get_transcript_payload()
        if transcript_payload:
            save_transcript(f"gemini_{session.session_id}", transcript_payload)
            logger.info(f"Transcript saved for Gemini session {session.session_id}")
        if active_gemini_session is session:
            active_gemini_session = None