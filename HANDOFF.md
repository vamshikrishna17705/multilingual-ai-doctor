# Handoff — Multilingual Voice Bot

#key Change : change-Voice ID switching midcall instead of using single voice id for every language. 

---

## How multilingual switching works

The bot starts every call in the default (English) voice. Ultravox **cannot**
change a live call's voice via REST (`PATCH /calls/{id}` returns `405`). The only
supported mechanism is **Call Stages**, triggered by a tool:

1. Every call is created with a `changeLanguage` server tool registered.
2. When the caller speaks/asks for another language, the agent calls `changeLanguage`.
3. Ultravox POSTs `{"language": "<lang>"}` to our `POST /change-language` endpoint.
4. That endpoint returns a **new stage** — body `{voice, toolResultText}` plus header
   `X-Ultravox-Response-Type: new-stage` — which swaps the voice. Other stage
   properties (system prompt, tools) are inherited automatically.

Language detection is done by the agent itself (multilingual), not by any
external detection library.

---

## Code changes

### `ultravox_client.py`
- **Added** `_change_language_tool()`, `SUPPORTED_LANGUAGES`, and `APP_BASE_URL`.
  The tool POSTs to `{APP_BASE_URL}/change-language`.
- **Registered** the tool on every call: `"selectedTools": [_change_language_tool()]`
  inside `create_ultravox_call()`.
- **Removed** the broken `switch_call_voice()` (used unsupported `PATCH` → 405).
- **Added** `build_language_stage(language)` → returns `{voice, toolResultText}`
  for the new stage, with per-language voice from `LANGUAGE_VOICE_MAP`.

### `app.py`
- **Added** UTF-8 console fix at the top (reconfigures `sys.stdout`/`sys.stderr`).
  Without it the server crashes when logging Indic-script text or `→` characters
  on Windows (cp1252), turning calls into 500s.
- **Added** endpoint `POST /change-language` — returns the new stage with the
  `X-Ultravox-Response-Type: new-stage` header and the matching voice.
- **Updated** the system prompt: added a "VOICE MATCHING" section instructing the
  agent to call `changeLanguage` on language switch; added Malayalam to the list.
- **Removed** `monitor_language_and_switch()` and its background task (relied on
  the broken PATCH).
- Updated imports (`build_language_stage` in, `switch_call_voice` out, added `json`).

### `.env`
- Per-language voice IDs use the `<LANG>_VOICE_ID` convention (ENGLISH, HINDI,
  TELUGU, TAMIL, KANNADA, MARATHI, MALAYALAM).
- **`APP_BASE_URL`** — see deployment note below.

### `language_detect.py`
- Deleted (replaced by agent-driven detection).

---

## Endpoints that must be publicly reachable

| Endpoint | Called by | Purpose |
|---|---|---|
| `POST /voice` | Twilio (telephony webhook) | Starts the call |
| `POST /change-language` | Ultravox | Switches voice mid-call |
| `GET /` | — | Health check |

---

## ⚠️ Web-dev / deployment action items

1. **`APP_BASE_URL` must always match the live public URL** (ngrok locally, the
   deployed domain in production). The `changeLanguage` tool embeds this URL into
   each call at creation time, so Ultravox calls back into
   `APP_BASE_URL/change-language`. **If it's stale or unreachable, voice switching
   silently fails** while the rest of the call still works — easy to miss.

2. **Expose `POST /voice` and `POST /change-language` publicly** (HTTPS).

3. **Point the telephony number's webhook** at `https://<public-url>/voice`.

4. **Secrets:** `.env` holds the Ultravox API key and telephony credentials — keep
   it out of version control and inject via environment/secret manager in prod.

5. **(Optional, recommended) Authenticate `/change-language`.** It is currently
   public and unauthenticated. Add a shared-secret (header or query param baked
   into the tool's `baseUrlPattern`) and verify it in the endpoint before
   exposing to the internet.

6. **Run command:** `uvicorn app:app --host 0.0.0.0 --port 8000`
   (on Windows, `PYTHONUTF8=1` is a useful belt-and-suspenders for console output).

---

## Adding another language later

1. Add `<LANG>_VOICE_ID` to `.env`.
2. Add the language to `LANGUAGE_VOICE_MAP` in `ultravox_client.py` and to
   `SUPPORTED_LANGUAGES` (the tool's `enum`).
3. Mention it in the system prompt's "Supported languages" line.
