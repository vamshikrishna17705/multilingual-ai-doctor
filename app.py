import asyncio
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

from fastapi import FastAPI, Request
from fastapi.responses import Response, PlainTextResponse
from dotenv import load_dotenv

from ultravox_client import (
    create_ultravox_call,
    fetch_transcript,
    get_call_details,
    build_language_stage,
    UltravoxAPIError,
    UltravoxRateLimitError,
)

from transcript_manager import save_transcript
from mock_backend import get_prompt_variables

load_dotenv()

app = FastAPI(title="Multilingual AI Clinic Voice Assistant")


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
# CHANGE LANGUAGE (called by Ultravox changeLanguage tool)
# ---------------------------------------------------------
@app.post("/change-language")
async def change_language(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    raw_lang = body.get("language") if isinstance(body, dict) else None
    language = (raw_lang or "english").lower().strip()

    logger.info(f"Change language requested -> {language}")

    stage = build_language_stage(language)

    return Response(
        content=json.dumps(stage),
        media_type="application/json",
        headers={
            "X-Ultravox-Response-Type": "new-stage",
        },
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
# HEALTH CHECK
# ---------------------------------------------------------
@app.get("/")
async def root():
    return {
        "status": "ok"
    }