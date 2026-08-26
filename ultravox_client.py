import os
import time
import requests
import logging

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

ULTRAVOX_API_KEY = os.getenv("ULTRAVOX_API_KEY")

ULTRAVOX_BASE_URL = "https://api.ultravox.ai/api"


class UltravoxAPIError(Exception):
    """Base exception for Ultravox API errors."""
    pass


class UltravoxRateLimitError(UltravoxAPIError):
    """Raised when Ultravox returns 429 Too Many Requests / concurrency limit."""
    pass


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
    "bengali": os.getenv("BENGALI_VOICE_ID"),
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
    "marathi",
    "malayalam",
    "bengali",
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
        raise UltravoxAPIError(
            "ULTRAVOX_API_KEY missing in .env"
        )

    return {
        "X-API-Key": ULTRAVOX_API_KEY,
        "Content-Type": "application/json",
    }


# ---------------------------------------------------------
# CREATE ULTRAVOX CALL
# ---------------------------------------------------------
def create_ultravox_call(
    system_prompt: str,
    max_duration: str = "300s",
    max_retries: int = 2,
) -> dict:
    """
    Creates an Ultravox call session with safe retry logic for transient
    concurrency / rate-limit (HTTP 429) errors.
    """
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

    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                url,
                headers=_headers(),
                json=payload,
                timeout=30,
            )

            # Handle 429 Too Many Requests / concurrency limit safely
            if response.status_code == 429:
                err_msg = response.text or "Rate limit / concurrent call limit exceeded."
                logger.warning(
                    f"Ultravox 429 Too Many Requests (attempt {attempt + 1}/{max_retries + 1}): {err_msg}"
                )
                if attempt < max_retries:
                    backoff = 1.5 * (2 ** attempt)
                    time.sleep(backoff)
                    continue
                else:
                    raise UltravoxRateLimitError(
                        f"Ultravox concurrency / rate limit reached: {err_msg}"
                    )

            # Raise HTTP errors if not 2xx
            if not response.ok:
                logger.error(f"Ultravox API error (status {response.status_code}): {response.text}")
                response.raise_for_status()

            data = response.json()

            if (
                "joinUrl" not in data
                or "callId" not in data
            ):
                raise UltravoxAPIError(
                    f"UltraVox response missing joinUrl/callId: {data}"
                )

            return data

        except requests.exceptions.RequestException as exc:
            last_error = exc
            logger.warning(f"Ultravox request attempt {attempt + 1} failed: {exc}")
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
            else:
                break

    raise UltravoxAPIError(f"Failed to create Ultravox call after {max_retries + 1} attempts: {last_error}")


# ---------------------------------------------------------
# BUILD NEW-STAGE RESPONSE (voice switch)
# ---------------------------------------------------------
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
# FETCH TRANSCRIPT (FULL MULTI-STAGE CONVERSATION)
# ---------------------------------------------------------
def fetch_transcript(call_id: str) -> dict:
    """
    Fetches the full conversation messages across all call stages.
    Omitting '?mode=last_stage' ensures earlier stage messages are preserved.
    """
    url = f"{ULTRAVOX_BASE_URL}/calls/{call_id}/messages"

    response = requests.get(
        url,
        headers=_headers(),
        timeout=30,
    )

    response.raise_for_status()

    return response.json()


# ---------------------------------------------------------
# GET CALL DETAILS / STATUS
# ---------------------------------------------------------
def get_call_details(call_id: str) -> dict:
    """
    Fetches the call metadata and lifecycle status (e.g. active, ended).
    """
    url = f"{ULTRAVOX_BASE_URL}/calls/{call_id}"

    response = requests.get(
        url,
        headers=_headers(),
        timeout=15,
    )

    response.raise_for_status()

    return response.json()