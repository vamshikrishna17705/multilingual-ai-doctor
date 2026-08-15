import os
import requests

from dotenv import load_dotenv

load_dotenv()

ULTRAVOX_API_KEY = os.getenv("ULTRAVOX_API_KEY")

ULTRAVOX_BASE_URL = "https://api.ultravox.ai/api"

# ---------------------------------------------------------
# LANGUAGE → VOICE ID MAP
# ---------------------------------------------------------
LANGUAGE_VOICE_MAP = {
    "english": os.getenv("ENGLISH_VOICE_ID"),
    "hindi": os.getenv("HINDI_VOICE_ID"),
    "telugu": os.getenv("TELUGU_VOICE_ID"),
    "tamil": os.getenv("TAMIL_VOICE_ID"),
    "kannada": os.getenv("KANNADA_VOICE_ID"),
    "marathi": os.getenv("MARATHI_VOICE_ID"),
    "malayalam": os.getenv("MALAYALAM_VOICE_ID"),
}

DEFAULT_VOICE_ID = os.getenv("ENGLISH_VOICE_ID")

# Public URL Ultravox calls back into for the language-switch tool.
APP_BASE_URL = (os.getenv("APP_BASE_URL") or "").strip().rstrip("/")

SUPPORTED_LANGUAGES = [
    "english",
    "hindi",
    "telugu",
    "tamil",
    "kannada",
    "malayalam",
]


def _change_language_tool() -> dict:
    """
    Server tool the agent calls to switch its voice mid-call.

    Ultravox cannot change voice within a stage, so this tool triggers a
    NEW STAGE: Ultravox POSTs {"language": "<lang>"} to /change-language,
    and that endpoint returns the new stage with the matching voice.
    """
    return {
        "temporaryTool": {
            "modelToolName": "changeLanguage",
            "description": (
                "Switch your spoken voice to match the caller's language. "
                "Call this immediately, BEFORE you reply, whenever the caller "
                "speaks in or asks for a different supported language so your "
                "voice matches theirs."
            ),
            "dynamicParameters": [
                {
                    "name": "language",
                    "location": "PARAMETER_LOCATION_BODY",
                    "schema": {
                        "type": "string",
                        "enum": SUPPORTED_LANGUAGES,
                        "description": "Language to speak the call in.",
                    },
                    "required": True,
                }
            ],
            "http": {
                "baseUrlPattern": f"{APP_BASE_URL}/change-language",
                "httpMethod": "POST",
            },
        }
    }


def _headers() -> dict:

    if not ULTRAVOX_API_KEY:
        raise RuntimeError(
            "ULTRAVOX_API_KEY missing in .env"
        )

    return {
        "X-API-Key": ULTRAVOX_API_KEY,
        "Content-Type": "application/json",
    }


# ---------------------------------------------------------
# CREATE ULTRAVOX CALL
# ---------------------------------------------------------
# IMPORTANT:
# No selectedTools.
# No temporaryTool.
# This preserves Twilio stability.
# ---------------------------------------------------------
def create_ultravox_call(
    system_prompt: str,
    max_duration: str = "300s",
) -> dict:

    url = f"{ULTRAVOX_BASE_URL}/calls"

    payload = {
        "voice": DEFAULT_VOICE_ID,

        "medium": {
            "twilio": {}
        },

        "systemPrompt": system_prompt,

        "maxDuration": max_duration,

        # Lets the agent switch voice mid-call via a new stage.
        "selectedTools": [_change_language_tool()],

        "voiceOverrides": {
            "elevenLabs": {
                "speed": 1.0,
                "stability": 0.6,
                "style": 0.5,
                "similarityBoost": 0.8,
                "useSpeakerBoost": True,
            }
        },
    }

    response = requests.post(
        url,
        headers=_headers(),
        json=payload,
        timeout=30,
    )

    print("UltraVox RAW RESPONSE:", response.text)

    response.raise_for_status()

    data = response.json()

    if (
        "joinUrl" not in data
        or "callId" not in data
    ):
        raise RuntimeError(
            f"UltraVox response missing joinUrl/callId: {data}"
        )

    return data


# ---------------------------------------------------------
# BUILD NEW-STAGE RESPONSE (voice switch)
# ---------------------------------------------------------
# NOTE: Ultravox does NOT support changing voice on a live call via REST
# (PATCH/PUT /calls/{id} returns 405). A voice change requires a NEW STAGE,
# which is returned from the changeLanguage tool's HTTP response. This helper
# builds that stage body; the X-Ultravox-Response-Type: new-stage header is
# added by the /change-language endpoint.
def build_language_stage(language: str) -> dict:

    language = (language or "english").lower().strip()

    voice_id = LANGUAGE_VOICE_MAP.get(language) or DEFAULT_VOICE_ID

    # Unspecified properties (systemPrompt, tools, history) are inherited
    # from the previous stage, so we only override the voice.
    return {
        "voice": voice_id,
        "toolResultText": (
            f"(Voice switched to {language}. "
            f"Continue the conversation in {language}.)"
        ),
    }


# ---------------------------------------------------------
# FETCH TRANSCRIPT
# ---------------------------------------------------------
def fetch_transcript(call_id: str) -> dict:

    url = (
        f"{ULTRAVOX_BASE_URL}/calls/"
        f"{call_id}/messages?mode=last_stage"
    )

    response = requests.get(
        url,
        headers=_headers(),
        timeout=30,
    )

    print(
        "UltraVox transcript RAW RESPONSE:",
        response.text,
    )

    response.raise_for_status()

    return response.json()