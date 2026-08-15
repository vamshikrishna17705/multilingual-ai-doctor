import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
import json
import asyncio
import os

from starlette.requests import Request

import app
import ultravox_client
import transcript_manager
import mock_backend


def make_request(data=None, method="POST", path="/", content_type="application/json") -> Request:
    """Constructs a test Request object using ASGI scope and receive callable."""
    headers = []
    if content_type:
        headers.append((b"content-type", content_type.encode("utf-8")))

    if data is not None:
        if isinstance(data, dict):
            body_bytes = json.dumps(data).encode("utf-8")
        elif isinstance(data, str):
            body_bytes = data.encode("utf-8")
        else:
            body_bytes = data
    else:
        body_bytes = b""

    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": headers,
        "query_string": b"",
        "server": ("127.0.0.1", 8000),
    }

    return Request(scope, receive)


class TestStage1(unittest.TestCase):

    # ---------------------------------------------------------
    # 1. Health Check
    # ---------------------------------------------------------
    def test_health_check(self):
        result = asyncio.run(app.root())
        self.assertEqual(result, {"status": "ok"})

    # ---------------------------------------------------------
    # 2. /change-language & Marathi Support
    # ---------------------------------------------------------
    def test_supported_languages_includes_marathi(self):
        self.assertIn("marathi", ultravox_client.SUPPORTED_LANGUAGES)
        self.assertIn("marathi", ultravox_client.LANGUAGE_VOICE_MAP)

    def test_change_language_marathi(self):
        req = make_request(data={"language": "marathi"}, path="/change-language")
        resp = asyncio.run(app.change_language(req))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("x-ultravox-response-type"), "new-stage")
        data = json.loads(resp.body.decode("utf-8"))
        self.assertIn("voice", data)
        self.assertIn("toolResultText", data)
        self.assertIn("marathi", data["toolResultText"].lower())

    def test_change_language_case_and_whitespace(self):
        req = make_request(data={"language": "  HINDI  "}, path="/change-language")
        resp = asyncio.run(app.change_language(req))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("x-ultravox-response-type"), "new-stage")
        data = json.loads(resp.body.decode("utf-8"))
        self.assertIn("hindi", data["toolResultText"].lower())

    def test_change_language_unknown_fallback(self):
        req = make_request(data={"language": "unknown_dialect"}, path="/change-language")
        resp = asyncio.run(app.change_language(req))
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertIn("voice", data)
        self.assertEqual(data["voice"], ultravox_client.DEFAULT_VOICE_ID)

    def test_change_language_empty_body(self):
        req = make_request(data="", path="/change-language")
        resp = asyncio.run(app.change_language(req))
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.body.decode("utf-8"))
        self.assertIn("voice", data)

    # ---------------------------------------------------------
    # 3. /voice Endpoint & Graceful TwiML Fallback
    # ---------------------------------------------------------
    @patch("app.create_ultravox_call")
    def test_voice_success(self, mock_create_call):
        mock_create_call.return_value = {
            "callId": "test-call-12345",
            "joinUrl": "wss://api.ultravox.ai/calls/test-call-12345/stream"
        }
        req = make_request(data={}, path="/voice")
        resp = asyncio.run(app.voice(req))
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/xml", resp.media_type)
        body_text = resp.body.decode("utf-8")
        self.assertIn("<Stream url=\"wss://api.ultravox.ai/calls/test-call-12345/stream\"", body_text)
        self.assertIn("<Connect>", body_text)

    @patch("app.create_ultravox_call")
    def test_voice_failure_graceful_fallback(self, mock_create_call):
        mock_create_call.side_effect = ultravox_client.UltravoxRateLimitError("Too many concurrent calls")
        req = make_request(data={}, path="/voice")
        resp = asyncio.run(app.voice(req))
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/xml", resp.media_type)
        body_text = resp.body.decode("utf-8")
        self.assertIn("<Say", body_text)
        self.assertIn("<Hangup/>", body_text)
        self.assertIn("technical difficulties", body_text)

    # ---------------------------------------------------------
    # 4. Ultravox Client: Concurrency / 429 Handling & Transcripts
    # ---------------------------------------------------------
    @patch("ultravox_client.requests.post")
    def test_create_ultravox_call_retry_on_429(self, mock_post):
        # 1st attempt: 429, 2nd attempt: 200 OK
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.ok = False
        resp_429.text = "Too many concurrent calls"

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.ok = True
        resp_200.json.return_value = {"callId": "retry-call-789", "joinUrl": "wss://example.com"}

        mock_post.side_effect = [resp_429, resp_200]

        with patch("ultravox_client.time.sleep", return_value=None):
            result = ultravox_client.create_ultravox_call("Test prompt", max_duration="60s")
            self.assertEqual(result["callId"], "retry-call-789")
            self.assertEqual(mock_post.call_count, 2)

    @patch("ultravox_client.requests.get")
    def test_fetch_transcript_omits_last_stage_filter(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.ok = True
        mock_resp.json.return_value = {"results": [{"role": "user", "text": "Hello"}]}
        mock_get.return_value = mock_resp

        call_id = "test-call-abc"
        ultravox_client.fetch_transcript(call_id)

        # Check requested URL has NO mode=last_stage
        requested_url = mock_get.call_args[0][0]
        self.assertNotIn("mode=last_stage", requested_url)
        self.assertTrue(requested_url.endswith(f"/calls/{call_id}/messages"))

    # ---------------------------------------------------------
    # 5. Transcript Manager: Sanitization & File Storage
    # ---------------------------------------------------------
    def test_call_id_sanitization(self):
        unsafe_id = "../../../etc/passwd; rm -rf /"
        safe_id = transcript_manager._sanitize_call_id(unsafe_id)
        self.assertNotIn("/", safe_id)
        self.assertNotIn("..", safe_id)
        self.assertNotIn(";", safe_id)

    def test_save_transcript_creates_valid_files(self):
        call_id = "test_unit_call_001"
        payload = {
            "results": [
                {"role": "agent", "text": "Hi, how can I help?"},
                {"role": "user", "text": "I want to book an appointment with Dr. Sharma"},
                {"role": "agent", "text": "Sure, Dr. Sharma is available at 10 AM."}
            ]
        }
        json_path, txt_path = transcript_manager.save_transcript(call_id, payload)
        self.assertTrue(json_path.exists())
        self.assertTrue(txt_path.exists())

        # Verify TXT content
        txt_content = txt_path.read_text(encoding="utf-8")
        self.assertIn("AGENT: Hi, how can I help?", txt_content)
        self.assertIn("USER: I want to book an appointment with Dr. Sharma", txt_content)

        # Verify JSON content
        json_content = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(len(json_content["results"]), 3)

        # Clean up test files
        try:
            json_path.unlink(missing_ok=True)
            txt_path.unlink(missing_ok=True)
        except Exception:
            pass

    # ---------------------------------------------------------
    # 6. Prompt Variables
    # ---------------------------------------------------------
    def test_get_prompt_variables(self):
        vars_dict = mock_backend.get_prompt_variables()
        self.assertIn("bot_name", vars_dict)
        self.assertIn("clinic_name", vars_dict)
        self.assertIn("doctors_list", vars_dict)
        self.assertIn("available_slots", vars_dict)


if __name__ == "__main__":
    unittest.main()
