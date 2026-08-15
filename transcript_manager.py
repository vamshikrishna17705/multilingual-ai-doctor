from pathlib import Path
from datetime import datetime
import json

TRANSCRIPT_DIR = Path("transcripts")
TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)


def save_transcript(call_id: str, transcript_payload: dict) -> None:
    """
    Saves both a JSON copy and a readable TXT copy locally.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = TRANSCRIPT_DIR / f"{call_id}_{timestamp}.json"
    txt_path = TRANSCRIPT_DIR / f"{call_id}_{timestamp}.txt"

    # Save JSON
    json_path.write_text(
        json.dumps(transcript_payload, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Build readable text
    messages = transcript_payload.get("results", [])
    lines = []
    for msg in messages:
        role = str(msg.get("role", "unknown")).upper()
        text = msg.get("text", "")
        if text:
            lines.append(f"{role}: {text}")

    if not lines:
        lines = ["No transcript available"]

    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"✅ Transcript saved: {json_path}")
    print(f"✅ Transcript saved: {txt_path}")