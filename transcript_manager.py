import re
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

TRANSCRIPT_DIR = Path("transcripts")


def _sanitize_call_id(call_id: str) -> str:
    """Sanitizes call_id to prevent directory traversal or unsafe characters."""
    if not call_id:
        return "unknown_call"
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", str(call_id))


# Public alias for testability and clarity
sanitize_call_id = _sanitize_call_id


def save_transcript(call_id: str, transcript_payload: dict) -> tuple[Path, Path]:
    """
    Saves both a JSON copy and a readable TXT copy locally.
    Returns a tuple of (json_path, txt_path).
    """
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    safe_call_id = sanitize_call_id(call_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = TRANSCRIPT_DIR / f"{safe_call_id}_{timestamp}.json"
    txt_path = TRANSCRIPT_DIR / f"{safe_call_id}_{timestamp}.txt"

    # Save JSON
    json_path.write_text(
        json.dumps(transcript_payload, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Build readable text from messages
    messages = transcript_payload.get("results")
    if messages is None and isinstance(transcript_payload.get("messages"), list):
        messages = transcript_payload.get("messages")
    elif messages is None:
        messages = []

    lines = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("speaker") or "unknown").upper()
        text = msg.get("text") or msg.get("content") or ""
        if isinstance(text, list):
            # In case content is a list of parts
            text = " ".join([str(p.get("text", p)) if isinstance(p, dict) else str(p) for p in text])
        text = str(text).strip()
        if text:
            lines.append(f"{role}: {text}")

    if not lines:
        lines = ["No transcript available"]

    txt_path.write_text("\n".join(lines), encoding="utf-8")

    logger.info(f"Transcript saved: {json_path}")
    logger.info(f"Transcript saved: {txt_path}")

    return json_path, txt_path