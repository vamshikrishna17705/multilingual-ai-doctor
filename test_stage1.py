import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
import json
import asyncio
import os
import uuid

from pydantic import ValidationError
from starlette.requests import Request
from fastapi import HTTPException

import app
import ultravox_client
import transcript_manager
import mock_backend
import gemini_live_client
import clinic_service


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
        # GET / now serves the browser UI; health check is at GET /health.
        result = asyncio.run(app.health())
        self.assertEqual(result, {"status": "ok"})

    # ---------------------------------------------------------
    # 2. /change-language & Marathi / Bengali Support
    # ---------------------------------------------------------
    def test_supported_languages_includes_marathi(self):
        self.assertIn("marathi", ultravox_client.SUPPORTED_LANGUAGES)
        self.assertIn("marathi", ultravox_client.LANGUAGE_VOICE_MAP)

    def test_change_language_marathi(self):
        req = app.ChangeLanguageRequest(language="marathi")
        result = asyncio.run(app.change_language(req))
        self.assertIsInstance(result, app.ChangeLanguageResponse)
        self.assertEqual(result.language, "marathi")
        self.assertEqual(result.voice, "mr-IN")
        self.assertIn("marathi", result.toolResultText.lower())

    def test_change_language_bengali(self):
        """Test POST /change-language for Bengali returns deterministic success."""
        req = app.ChangeLanguageRequest(language="bengali")
        result = asyncio.run(app.change_language(req))
        self.assertIsInstance(result, app.ChangeLanguageResponse)
        self.assertEqual(result.language, "bengali")
        self.assertEqual(result.voice, "bn-IN")
        self.assertIn("bengali", result.toolResultText.lower())

    def test_change_language_case_and_whitespace(self):
        # Validator must strip whitespace and lowercase before enum lookup.
        req = app.ChangeLanguageRequest(language="  HINDI  ")
        result = asyncio.run(app.change_language(req))
        self.assertIsInstance(result, app.ChangeLanguageResponse)
        self.assertEqual(result.language, "hindi")
        self.assertEqual(result.voice, "hi-IN")
        self.assertIn("hindi", result.toolResultText.lower())

    def test_change_language_unknown_fallback(self):
        # Unsupported languages must now be rejected with a ValidationError
        # (FastAPI returns 422 at the HTTP level).
        with self.assertRaises(ValidationError):
            app.ChangeLanguageRequest(language="unknown_dialect")

    def test_change_language_empty_body(self):
        # Empty / missing language must be rejected with a ValidationError.
        with self.assertRaises(ValidationError):
            app.ChangeLanguageRequest(language="")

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

    def test_call_id_sanitization(self):
        unsafe = "../../etc/passwd"
        safe = transcript_manager.sanitize_call_id(unsafe)
        self.assertNotIn("..", safe)
        self.assertNotIn("/", safe)
        self.assertNotIn("\\", safe)
        self.assertTrue(safe.replace("_", "").isalnum())

    def test_save_transcript_creates_valid_files(self):
        call_id = "test_unit_call_001"
        payload = {
            "results": [
                {"role": "agent", "text": "Hello, welcome to SmileCare."},
                {"role": "user",  "text": "I need to see a dentist."},
            ]
        }
        json_path, txt_path = transcript_manager.save_transcript(call_id, payload)

        self.assertTrue(os.path.isfile(json_path))
        self.assertTrue(os.path.isfile(txt_path))

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertIn("results", data)
            self.assertEqual(len(data["results"]), 2)

        with open(txt_path, "r", encoding="utf-8") as f:
            content = f.read()
            self.assertIn("SmileCare", content)
            self.assertIn("dentist", content)

    @patch("ultravox_client.requests.get")
    def test_fetch_transcript_omits_last_stage_filter(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {"results": []}
        mock_get.return_value = mock_resp

        ultravox_client.fetch_transcript("call-abc-123")
        self.assertEqual(mock_get.call_count, 1)
        url_called = mock_get.call_args[0][0]
        self.assertNotIn("lastStage", url_called)

    def test_get_prompt_variables(self):
        vars_dict = mock_backend.get_prompt_variables()
        self.assertIn("bot_name", vars_dict)
        self.assertIn("clinic_name", vars_dict)
        self.assertIn("doctors_list", vars_dict)
        self.assertIn("available_slots", vars_dict)

    def test_change_language_swagger_has_request_body(self):
        schema = app.app.openapi()
        self.assertIn("/change-language", schema["paths"])
        post_op = schema["paths"]["/change-language"]["post"]
        self.assertIn("requestBody", post_op)

    # ---------------------------------------------------------
    # 5. Gemini Live Client Language and Tool Tests
    # ---------------------------------------------------------
    def test_gemini_language_code_map_covers_all_supported(self):
        for lang in ultravox_client.SUPPORTED_LANGUAGES:
            self.assertIn(
                lang,
                gemini_live_client.LANGUAGE_CODE_MAP,
                f"LANGUAGE_CODE_MAP is missing supported language '{lang}'",
            )
            self.assertIn(
                lang,
                gemini_live_client.LANGUAGE_CODE_SHORT_MAP,
                f"LANGUAGE_CODE_SHORT_MAP is missing supported language '{lang}'",
            )

    def test_change_language_telugu(self):
        req = app.ChangeLanguageRequest(language="telugu")
        result = asyncio.run(app.change_language(req))
        self.assertIsInstance(result, app.ChangeLanguageResponse)
        self.assertEqual(result.language, "telugu")
        self.assertEqual(result.voice, "te-IN")
        self.assertIn("telugu", result.toolResultText.lower())

    def test_gemini_session_language_instruction_valid_telugu(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True

        mock_live_session = MagicMock()
        mock_live_session.send_realtime_input = unittest.mock.AsyncMock()
        session._session = mock_live_session

        res = asyncio.run(session.send_language_instruction("telugu"))
        self.assertTrue(res["ok"])
        self.assertEqual(res["language"], "te")
        self.assertEqual(res["language_name"], "Telugu")
        mock_live_session.send_realtime_input.assert_called_once()
        call_kwargs = mock_live_session.send_realtime_input.call_args.kwargs
        self.assertIn("text", call_kwargs)
        self.assertIn("Telugu", call_kwargs["text"])

        res_code = asyncio.run(session.send_language_instruction("te"))
        self.assertTrue(res_code["ok"])
        self.assertEqual(res_code["language"], "te")

    def test_gemini_session_language_instruction_invalid_language(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True
        with self.assertRaises(gemini_live_client.GeminiSessionError):
            asyncio.run(session.send_language_instruction("klingon"))

    def test_gemini_session_language_instruction_no_hang(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True

        mock_live_session = MagicMock()
        mock_live_session.send_realtime_input = unittest.mock.AsyncMock()
        session._session = mock_live_session

        with patch("gemini_live_client.asyncio.wait_for", side_effect=asyncio.TimeoutError):
            with self.assertRaises(gemini_live_client.GeminiSessionError) as cm:
                asyncio.run(session.send_language_instruction("telugu"))
            self.assertIn("Timeout", str(cm.exception))

    def test_gemini_session_concurrent_language_changes(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True
        mock_live_session = MagicMock()
        mock_live_session.send_realtime_input = unittest.mock.AsyncMock()
        session._session = mock_live_session

        async def run_concurrent():
            t1 = asyncio.create_task(session.send_language_instruction("hindi"))
            t2 = asyncio.create_task(session.send_language_instruction("telugu"))
            r1, r2 = await asyncio.gather(t1, t2)
            return r1, r2

        r1, r2 = asyncio.run(run_concurrent())
        self.assertTrue(r1["ok"])
        self.assertTrue(r2["ok"])
        self.assertIn(session.language, ("hindi", "telugu"))

    def test_gemini_session_gemini_exception_handled(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True

        mock_live_session = MagicMock()
        mock_live_session.send_realtime_input = unittest.mock.AsyncMock(side_effect=ConnectionError("Live socket closed"))
        session._session = mock_live_session

        with self.assertRaises(gemini_live_client.GeminiSessionError):
            asyncio.run(session.send_language_instruction("tamil"))

    def test_gemini_session_cleanup_on_close(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True
        mock_cm = MagicMock()
        mock_cm.__aexit__ = unittest.mock.AsyncMock()
        session._cm = mock_cm
        session._session = MagicMock()

        asyncio.run(session.close())
        self.assertFalse(session.is_connected)
        self.assertIsNone(session._session)
        self.assertIsNone(session._cm)

    def test_gemini_session_receive_messages_yields_events(self):
        session = gemini_live_client.GeminiLiveSession()
        session._connected = True

        mock_sc = MagicMock()
        mock_sc.model_turn.parts = [MagicMock(inline_data=MagicMock(data=b"raw_audio_pcm_24k"))]
        mock_sc.input_transcription.text = "Hello doctor"
        mock_sc.output_transcription.text = "Hello, welcome to SmileCare"
        mock_sc.interrupted = False
        mock_sc.turn_complete = True
        mock_sc.generation_complete = True

        msg = MagicMock()
        msg.server_content = mock_sc
        msg.tool_call = None

        called = False
        async def mock_receive():
            nonlocal called
            if not called:
                called = True
                yield msg

        mock_live_session = MagicMock()
        mock_live_session.receive = mock_receive
        session._session = mock_live_session

        async def collect_events():
            events = []
            async for ev in session.receive_messages():
                events.append(ev)
            return events

        events = asyncio.run(collect_events())
        types_yielded = [e["type"] for e in events]
        self.assertIn("audio", types_yielded)
        self.assertIn("transcript_in", types_yielded)
        self.assertIn("transcript_out", types_yielded)
        self.assertIn("turn_complete", types_yielded)
        self.assertIn("generation_complete", types_yielded)

    # ---------------------------------------------------------
    # 6. Clinic REST APIs & Tool Execution Tests
    # ---------------------------------------------------------
    def test_api_get_doctors_and_specialties(self):
        docs_res = asyncio.run(app.api_get_doctors(specialty=None, query=None))
        self.assertTrue(docs_res["ok"])
        self.assertGreaterEqual(docs_res["count"], 8)

        # Test filter by specialty
        derm_res = asyncio.run(app.api_get_doctors(specialty="dermatologist", query=None))
        self.assertTrue(derm_res["ok"])
        self.assertTrue(any("Sharma" in d["name"] for d in derm_res["doctors"]))

        # Test get specific doctor
        doc_res = asyncio.run(app.api_get_doctor("doc_derm_03"))
        self.assertTrue(doc_res["ok"])
        self.assertEqual(doc_res["doctor"]["name"], "Dr. Priya Sharma")

        # Test specialties
        spec_res = asyncio.run(app.api_get_specialties())
        self.assertTrue(spec_res["ok"])
        self.assertIn("Dermatologist", spec_res["specialties"])
        self.assertIn("Dentist", spec_res["specialties"])

    def test_api_get_availability(self):
        avail = asyncio.run(app.api_get_availability(doctor_id="doc_den_02", date="tomorrow"))
        self.assertTrue(avail["ok"])
        self.assertEqual(avail["doctor_name"], "Dr. Arjun Mehta")
        self.assertIn("10:00 AM", avail["available_slots"])

    def test_api_appointment_booking_and_double_booking_prevention(self):
        unique_day = f"2026-11-{os.getpid() % 28 + 1:02d}"
        req = app.BookAppointmentRequest(
            patient_name="Unit Test Patient",
            phone="9988776655",
            doctor_id="doc_card_04",
            appointment_date=unique_day,
            appointment_time="11:00 AM",
            reason="Heart checkup"
        )
        res = asyncio.run(app.api_book_appointment(req))
        self.assertTrue(res["ok"])
        self.assertTrue(res["appointment_id"].startswith("APT-"))
        apt_id = res["appointment_id"]

        # Duplicate booking on the exact same doctor/date/time should throw HTTP 409
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(app.api_book_appointment(req))
        self.assertEqual(ctx.exception.status_code, 409)

        # Get appointment by ID
        get_res = asyncio.run(app.api_get_appointment(apt_id))
        self.assertTrue(get_res["ok"])
        self.assertEqual(get_res["appointment"]["patient_name"], "Unit Test Patient")

        # Reschedule appointment to a different slot
        resched_req = app.RescheduleAppointmentRequest(
            new_date=unique_day,
            new_time="02:00 PM"
        )
        resched_res = asyncio.run(app.api_reschedule_appointment(apt_id, resched_req))
        self.assertTrue(resched_res["ok"])
        self.assertEqual(resched_res["appointment_time"], "02:00 PM")

        # Cancel appointment
        cancel_req = app.CancelAppointmentRequest(reason="Test cancellation")
        cancel_res = asyncio.run(app.api_cancel_appointment(apt_id, cancel_req))
        self.assertTrue(cancel_res["ok"])
        self.assertEqual(cancel_res["status"], "cancelled")

    def test_gemini_session_tool_execution(self):
        session = gemini_live_client.GeminiLiveSession()

        # Execute search_doctors
        res_search = session._execute_tool("search_doctors", {"specialty": "dentist"})
        self.assertTrue(res_search["ok"])
        self.assertTrue(any("Arjun" in d["name"] for d in res_search["doctors"]))

        # Execute check_availability
        res_avail = session._execute_tool("check_availability", {"doctor_id": "doc_den_02", "appointment_date": "tomorrow"})
        self.assertTrue(res_avail["ok"])
        self.assertIn("available_slots", res_avail)

        # Execute book_appointment on an available slot
        slot_to_book = res_avail["available_slots"][0] if res_avail.get("available_slots") else "09:30 AM"
        unique_test_date = f"2027-01-{os.getpid() % 28 + 1:02d}"
        res_book = session._execute_tool("book_appointment", {
            "patient_name": "Test Shivaji",
            "phone": "9876543210",
            "doctor_id": "doc_den_02",
            "appointment_date": unique_test_date,
            "appointment_time": slot_to_book,
            "reason": "Teeth cleaning"
        })
        self.assertTrue(res_book["ok"])
        self.assertTrue(res_book["appointment_id"].startswith("APT-"))

        # Clean up
        session._execute_tool("cancel_appointment", {"appointment_id": res_book["appointment_id"]})


if __name__ == "__main__":
    unittest.main()
