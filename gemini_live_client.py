import os
import asyncio
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL = "gemini-3.1-flash-live-preview"


async def test_gemini_live():
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription={},
        output_audio_transcription={},
        system_instruction=types.Content(
            parts=[
                types.Part(
                    text=(
                        "You are a multilingual AI clinic voice assistant. "
                        "Speak clearly and naturally. "
                        "You can communicate with patients in English, Hindi, "
                        "Telugu, Marathi, Tamil, and Malayalam. "
                        "Do not diagnose serious medical conditions. "
                        "For emergencies, advise the patient to seek immediate "
                        "medical attention."
                    )
                )
            ]
        ),
    )

    print("Connecting to Gemini Live...")

    async with client.aio.live.connect(
        model=MODEL,
        config=config,
    ) as session:

        print("Gemini Live connected successfully!")
        print("Sending test message...")

        await session.send_client_content(
            turns={
                "role": "user",
                "parts": [
                    {
                        "text": "Hello Gemini. Please introduce yourself."
                    }
                ],
            },
            turn_complete=True,
        )

        async for response in session.receive():

            if response.server_content:

                if response.server_content.output_transcription:
                    print(
                        "Gemini:",
                        response.server_content.output_transcription.text
                    )

                if response.server_content.input_transcription:
                    print(
                        "User:",
                        response.server_content.input_transcription.text
                    )

                if response.server_content.model_turn:
                    for part in response.server_content.model_turn.parts:

                        if part.inline_data:
                            print(
                                "Received Gemini audio:",
                                len(part.inline_data.data),
                                "bytes"
                            )

            if (
                response.server_content
                and response.server_content.turn_complete
            ):
                break

        print("Gemini Live test completed.")


if __name__ == "__main__":
    asyncio.run(test_gemini_live())




