# AI Voice Receptionist for Clinics

An end-to-end real-time AI phone call agent built using Twilio and Ultravox.

This system allows clinics and hospitals to deploy their own AI receptionist that can:
- Answer calls
- Book appointments
- Recommend doctors
- Handle multilingual conversations
- Store call transcripts
- Generate structured booking data

---

## 🚀 Features

- Real-time AI phone calls using Twilio
- Voice AI powered by Ultravox
- Dynamic clinic configuration (multi-tenant support)
- Doctor recommendation based on patient problem
- Slot suggestion and booking flow
- Multilingual support (English, Hindi, Telugu, Tamil, Kannada)
- Transcript storage
- Automatic booking JSON extraction after call

---

## 🏗️ Architecture

```

Caller
↓
Twilio Voice
↓
FastAPI (/voice endpoint)
↓
Ultravox (ASR + LLM + TTS)
↓
Transcript API
↓
Booking Extractor (JSON output)

```

---

## 📁 Project Structure

```

project/
│
├── app.py                     # Main FastAPI server
├── ultravox_client.py         # Ultravox API integration
├── mock_backend.py            # Dynamic clinic data loader
├── booking_extractor.py       # Extract structured JSON from transcript
├── clinic_ai_bot_config.json  # Clinic configuration (multi-tenant)
├── transcripts/               # Saved call transcripts
├── requirements.txt
└── README.md

````

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo>
cd project
````

---

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Add environment variables

Create `.env` file:

```env
ULTRAVOX_API_KEY=your_ultravox_key
```

---

### 5. Run server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

### 6. Start ngrok

```bash
ngrok http 8000
```

---

### 7. Configure Twilio

Set webhook URL:

```
https://your-ngrok-url/voice
```

---

## 📞 How It Works

1. User calls Twilio number
2. Twilio hits `/voice`
3. Call is connected to Ultravox
4. AI handles full conversation
5. Transcript is fetched after call
6. Booking data is extracted as JSON

---

## 🧠 Dynamic AI Configuration

All clinic behavior is controlled via:

```
clinic_ai_bot_config.json
```

Supports:

* Bot name
* Greeting message
* Doctors
* Services
* Insurance
* Instructions
* Appointment rules

---

## 📦 Example Booking Output

```json
{
  "intent": "BOOK_APPOINTMENT",
  "patient_data": {
    "name": "Rahul",
    "phone_number": "9876543210",
    "doctor": "Dr Priya Sharma",
    "date": "2026-04-12",
    "time": "10 AM"
  }
}
```

---

## 🔐 Security Notes

* Do not expose API keys
* Use HTTPS in production
* Validate phone numbers before booking
* Avoid storing sensitive medical data

---

## 🚀 Future Improvements

* Real database integration
* Live slot booking (not mock)
* Payment integration
* WhatsApp confirmation
* Dashboard for clinics
* Analytics and call insights

---

## 👨‍💻 Author

Built for scalable AI receptionist systems for clinics and hospitals.

````

---

# 📦 requirements.txt

```txt
fastapi
uvicorn
requests
websockets==10.4
python-dotenv
````

---

# 📁 .env (IMPORTANT)

```env
ULTRAVOX_API_KEY=your_api_key_here
```

---

# 📁 .gitignore

```txt
venv/
__pycache__/
.env
*.pyc
transcripts/
```

---

# 📁 transcripts/ folder

Create this folder manually:

```bash
mkdir transcripts
```

---


