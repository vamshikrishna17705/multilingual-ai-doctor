"""
Clinic Service & Database Layer for the Multilingual AI Clinic Voice Assistant.

Source of Truth: clinic_ai_bot_config.json
Provides modular SQLite data storage with support for:
- Doctor directory & detailed profiles
- Clinic services & pricing catalog
- Insurance provider information & rules
- Clinic information & operating hours
- Real-time appointment availability slot checking
- Appointment booking with double-booking prevention
- Appointment retrieval, cancellation, and rescheduling
"""
import os
import sqlite3
import json
import re
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from typing import Optional, Any

DB_PATH = Path("clinic.db")
CONFIG_PATH = Path("clinic_ai_bot_config.json")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def load_config_data(config_path: Path = CONFIG_PATH) -> dict:
    if config_path.is_file():
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data[0] if isinstance(data, list) and data else {}
    return {}


def init_db(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    with conn:
        cursor = conn.cursor()

        # Handle schema upgrades for existing database: check if 'specialization' exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='doctors'")
        if cursor.fetchone():
            cursor.execute("PRAGMA table_info(doctors)")
            existing_cols = {row["name"] for row in cursor.fetchall()}
            if "specialization" not in existing_cols or "consultation_fee_inr" not in existing_cols:
                conn.execute("DROP TABLE doctors")

        # 1. Doctors table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS doctors (
            doctor_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            specialization TEXT NOT NULL,
            qualification TEXT NOT NULL,
            bio TEXT,
            languages TEXT NOT NULL,
            clinic TEXT NOT NULL,
            consultation_fee_inr INTEGER NOT NULL,
            working_days TEXT NOT NULL,
            working_hours TEXT NOT NULL,
            availability_schedule TEXT
        )
        """)

        # 2. Services table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS services (
            service_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            duration_minutes INTEGER NOT NULL,
            price_inr INTEGER NOT NULL,
            insurance_covered BOOLEAN,
            category TEXT
        )
        """)

        # 3. Insurance table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS insurance_providers (
            provider_id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider_name TEXT UNIQUE NOT NULL,
            plan_types TEXT,
            notes TEXT,
            cashless BOOLEAN
        )
        """)

        # 4. Clinic Config table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS clinic_config (
            clinic_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            address TEXT NOT NULL,
            phone TEXT NOT NULL,
            email TEXT,
            hours TEXT,
            rules TEXT
        )
        """)

        # 5. Patients table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            phone TEXT NOT NULL,
            age INTEGER,
            preferred_language TEXT DEFAULT 'english',
            created_at TEXT NOT NULL
        )
        """)

        # 6. Appointments table
        conn.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            appointment_id TEXT PRIMARY KEY,
            patient_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            age INTEGER,
            preferred_language TEXT DEFAULT 'english',
            doctor_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            specialty TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            reason TEXT,
            status TEXT NOT NULL DEFAULT 'confirmed',
            created_at TEXT NOT NULL,
            FOREIGN KEY (doctor_id) REFERENCES doctors(doctor_id)
        )
        """)

        # Unique index to strictly prevent double booking
        conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_booking
        ON appointments(doctor_id, appointment_date, appointment_time)
        WHERE status != 'cancelled'
        """)

        # Seed data from clinic_ai_bot_config.json if tables are empty
        cfg = load_config_data()
        cursor = conn.cursor()

        # Seed Doctors
        DEFAULT_CLINIC_DOCTORS = [
            {
                "doctor_id": "doc_gen_01",
                "name": "Dr. Ramesh Gupta",
                "specialization": "General Physician",
                "qualification": "MBBS, MD (Internal Medicine)",
                "bio": "Senior general physician with over 15 years of experience in primary care and chronic disease management.",
                "languages": "English, Hindi",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 500,
                "working_days": "Monday to Saturday",
                "working_hours": "09:00 - 17:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "09:00", "end": "17:00"}})
            },
            {
                "doctor_id": "doc_den_02",
                "name": "Dr. Arjun Mehta",
                "specialization": "Dentist",
                "qualification": "BDS, MDS (Prosthodontics)",
                "bio": "Experienced dental specialist focused on cosmetic dentistry, root canal treatments, and preventative dental hygiene.",
                "languages": "English, Hindi, Gujarati",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 600,
                "working_days": "Monday to Saturday",
                "working_hours": "09:30 - 18:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "09:30", "end": "18:00"}})
            },
            {
                "doctor_id": "doc_derm_03",
                "name": "Dr. Priya Sharma",
                "specialization": "Dermatologist",
                "qualification": "MBBS, MD (Dermatology, Venereology & Leprosy)",
                "bio": "Leading dermatologist specializing in clinical dermatology, acne therapy, allergic conditions, and aesthetic skin treatments.",
                "languages": "English, Hindi, Marathi",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 700,
                "working_days": "Monday to Saturday",
                "working_hours": "10:00 - 17:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "10:00", "end": "17:00"}})
            },
            {
                "doctor_id": "doc_card_04",
                "name": "Dr. Rajesh Venkataraman",
                "specialization": "Cardiologist",
                "qualification": "MBBS, MD (Medicine), DM (Cardiology), FACC",
                "bio": "Senior interventional cardiologist with 20+ years of clinical experience in preventive cardiac care and heart health.",
                "languages": "English, Hindi, Telugu, Tamil",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 1200,
                "working_days": "Monday to Saturday",
                "working_hours": "09:00 - 16:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "09:00", "end": "16:00"}})
            },
            {
                "doctor_id": "doc_ped_05",
                "name": "Dr. Arun Patel",
                "specialization": "Pediatrician",
                "qualification": "MBBS, MD (Pediatrics)",
                "bio": "Caring pediatrician with 10 years of experience in child wellness, pediatric vaccinations, and developmental screening.",
                "languages": "English, Hindi, Gujarati",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 500,
                "working_days": "Monday to Saturday",
                "working_hours": "09:00 - 18:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "09:00", "end": "18:00"}})
            },
            {
                "doctor_id": "doc_gyn_06",
                "name": "Dr. Sunita Rao",
                "specialization": "Gynecologist",
                "qualification": "MBBS, MS (Obstetrics & Gynecology), DNB",
                "bio": "Dedicated gynecologist and obstetrician providing comprehensive women's healthcare, prenatal guidance, and wellness.",
                "languages": "English, Hindi, Telugu, Kannada",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 800,
                "working_days": "Monday to Saturday",
                "working_hours": "10:00 - 16:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "10:00", "end": "16:00"}})
            },
            {
                "doctor_id": "doc_ortho_07",
                "name": "Dr. Vikram Malhotra",
                "specialization": "Orthopedic",
                "qualification": "MBBS, MS (Orthopedics)",
                "bio": "Orthopedic surgeon specializing in sports injuries, joint rehabilitation, and musculoskeletal pain treatment.",
                "languages": "English, Hindi, Punjabi",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 900,
                "working_days": "Monday to Saturday",
                "working_hours": "09:00 - 15:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "09:00", "end": "15:00"}})
            },
            {
                "doctor_id": "doc_ent_08",
                "name": "Dr. Kavya Nair",
                "specialization": "ENT Specialist",
                "qualification": "MBBS, MS (ENT), DLO",
                "bio": "ENT specialist with expertise in sinusitis, allergic rhinitis, hearing assessment, and pediatric ENT health.",
                "languages": "English, Hindi, Malayalam",
                "clinic": "SmileCare Health & Dental",
                "consultation_fee_inr": 600,
                "working_days": "Monday to Saturday",
                "working_hours": "10:00 - 17:00",
                "availability_schedule": json.dumps({"monday": {"available": True, "start": "10:00", "end": "17:00"}})
            },
        ]

        for doc in DEFAULT_CLINIC_DOCTORS:
            conn.execute("""
            INSERT OR REPLACE INTO doctors (
                doctor_id, name, specialization, qualification, bio, languages,
                clinic, consultation_fee_inr, working_days, working_hours, availability_schedule
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc["doctor_id"], doc["name"], doc["specialization"], doc["qualification"],
                doc["bio"], doc["languages"], doc["clinic"], doc["consultation_fee_inr"],
                doc["working_days"], doc["working_hours"], doc["availability_schedule"]
            ))

        if "doctors" in cfg:
            clinic_name = cfg.get("clinic_info", {}).get("name", "SmileCare Health & Dental")
            for doc in cfg["doctors"]:
                langs = ", ".join(doc.get("languages", ["English"]))
                sched = doc.get("availability_schedule", {})
                avail_days = [day.capitalize() for day, s in sched.items() if s.get("available")]
                days_str = ", ".join(avail_days) if avail_days else "Monday to Saturday"
                hours_str = "09:00 - 17:00"
                for day, s in sched.items():
                    if s.get("available") and s.get("start") and s.get("end"):
                        hours_str = f"{s['start']} - {s['end']}"
                        break

                conn.execute("""
                INSERT OR IGNORE INTO doctors (
                    doctor_id, name, specialization, qualification, bio, languages,
                    clinic, consultation_fee_inr, working_days, working_hours, availability_schedule
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    doc["doctor_id"], doc["name"], doc["specialization"], doc["qualification"],
                    doc.get("bio", ""), langs, clinic_name, doc.get("consultation_fee_inr", 500),
                    days_str, hours_str, json.dumps(sched)
                ))

        # Seed Services
        cursor.execute("SELECT COUNT(*) FROM services")
        if cursor.fetchone()[0] == 0 and "ai_brain" in cfg and "services" in cfg["ai_brain"]:
            for svc in cfg["ai_brain"]["services"]:
                conn.execute("""
                INSERT INTO services (
                    service_id, name, description, duration_minutes, price_inr, insurance_covered, category
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    svc["service_id"], svc["name"], svc.get("description", ""),
                    svc.get("duration_minutes", 30), svc.get("price_inr", 500),
                    svc.get("insurance_covered", True), svc.get("category", "General")
                ))

        # Seed Insurance
        cursor.execute("SELECT COUNT(*) FROM insurance_providers")
        if cursor.fetchone()[0] == 0 and "ai_brain" in cfg and "insurance_accepted" in cfg["ai_brain"]:
            for ins in cfg["ai_brain"]["insurance_accepted"]:
                conn.execute("""
                INSERT OR IGNORE INTO insurance_providers (
                    provider_name, plan_types, notes, cashless
                ) VALUES (?, ?, ?, ?)
                """, (
                    ins["provider_name"], json.dumps(ins.get("plan_types", [])),
                    ins.get("notes", ""), ins.get("cashless", True)
                ))

        # Seed Clinic Config
        cursor.execute("SELECT COUNT(*) FROM clinic_config")
        if cursor.fetchone()[0] == 0 and "clinic_info" in cfg:
            info = cfg["clinic_info"]
            addr = f"{info.get('address', {}).get('street', '')}, {info.get('address', {}).get('city', '')}, {info.get('address', {}).get('state', '')}"
            conn.execute("""
            INSERT OR REPLACE INTO clinic_config (
                clinic_id, name, address, phone, email, hours, rules
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                cfg.get("clinic_id", "cln_smilecare_001"), info.get("name", "SmileCare Dental"),
                addr, info.get("phone", "+912267891234"), info.get("email", ""),
                json.dumps(cfg.get("clinic_hours", {})), json.dumps(cfg.get("appointment_rules", {}))
            ))

    conn.close()


# Initialize database schema on load
init_db()


# ---------------------------------------------------------------------------
# TIME & DATE NORMALIZATION HELPERS
# ---------------------------------------------------------------------------
def normalize_time(time_str: str) -> str:
    s = (time_str or "").strip().upper().replace(".", ":")
    match = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(AM|PM)?", s)
    if match:
        h = int(match.group(1))
        m = int(match.group(2) or 0)
        ampm = match.group(3)

        if ampm == "PM" and h < 12:
            h += 12
        elif ampm == "AM" and h == 12:
            h = 0
        elif not ampm:
            if 1 <= h <= 6:
                h += 12

        period = "AM" if h < 12 else "PM"
        display_h = h if 1 <= h <= 12 else (h - 12 if h > 12 else 12)
        return f"{display_h:02d}:{m:02d} {period}"
    return time_str.strip()


def normalize_date(date_str: str) -> str:
    s = (date_str or "").strip().lower()
    today = date.today()

    if s in ("today", "current"):
        return today.isoformat()
    elif s in ("tomorrow", "next day"):
        return (today + timedelta(days=1)).isoformat()
    elif s in ("day after tomorrow", "overmorrow"):
        return (today + timedelta(days=2)).isoformat()

    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y"):
        try:
            parsed = datetime.strptime(s, fmt).date()
            return parsed.isoformat()
        except ValueError:
            continue

    return date_str.strip()


STANDARD_DAILY_SLOTS = [
    "09:30 AM", "10:00 AM", "10:30 AM", "11:00 AM", "11:30 AM",
    "02:00 PM", "02:30 PM", "03:00 PM", "03:30 PM", "04:00 PM", "04:30 PM", "05:00 PM"
]


# ---------------------------------------------------------------------------
# CORE CLINIC SERVICES
# ---------------------------------------------------------------------------
def get_doctors(specialty: Optional[str] = None, query: Optional[str] = None) -> list[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    sql = "SELECT * FROM doctors WHERE 1=1"
    params: list[Any] = []

    if specialty:
        sp = specialty.lower().strip()
        sql += " AND (LOWER(specialization) LIKE ? OR LOWER(specialization) = ?)"
        params.extend([f"%{sp}%", sp])

    if query:
        q = f"%{query.lower().strip()}%"
        sql += " AND (LOWER(name) LIKE ? OR LOWER(specialization) LIKE ? OR LOWER(qualification) LIKE ?)"
        params.extend([q, q, q])

    cursor.execute(sql, params)
    rows = []
    for r in cursor.fetchall():
        d = dict(r)
        if "specialization" in d:
            d["specialty"] = d["specialization"]
        if "consultation_fee_inr" in d:
            d["consultation_fee"] = d["consultation_fee_inr"]
        rows.append(d)
    conn.close()
    return rows


def get_doctor_details(doctor_id: str) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM doctors WHERE doctor_id = ? OR LOWER(name) LIKE ?", (doctor_id.strip(), f"%{doctor_id.lower().strip()}%"))
    row = cursor.fetchone()
    conn.close()
    if row:
        d = dict(row)
        if "specialization" in d:
            d["specialty"] = d["specialization"]
        if "consultation_fee_inr" in d:
            d["consultation_fee"] = d["consultation_fee_inr"]
        return d
    return None


# Backwards-compatible alias
get_doctor = get_doctor_details


def get_specialties() -> list[str]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT specialization FROM doctors ORDER BY specialization ASC")
    specialties = [r[0] for r in cursor.fetchall()]
    conn.close()
    return specialties


def get_services(category: Optional[str] = None, query: Optional[str] = None) -> list[dict]:
    conn = get_connection()
    cursor = conn.cursor()

    sql = "SELECT * FROM services WHERE 1=1"
    params: list[Any] = []

    if category:
        sql += " AND LOWER(category) LIKE ?"
        params.append(f"%{category.lower().strip()}%")

    if query:
        q = f"%{query.lower().strip()}%"
        sql += " AND (LOWER(name) LIKE ? OR LOWER(description) LIKE ?)"
        params.extend([q, q])

    cursor.execute(sql, params)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_clinic_info() -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM clinic_config LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    if row:
        d = dict(row)
        try:
            d["hours"] = json.loads(d.get("hours") or "{}")
            d["rules"] = json.loads(d.get("rules") or "{}")
        except Exception:
            pass
        return d
    return {
        "name": "SmileCare Dental",
        "address": "47, Pali Hill Road, Mumbai, Maharashtra",
        "phone": "+912267891234",
        "emergency_phone": "+912267891299"
    }


def get_insurance_info(provider_name: Optional[str] = None) -> list[dict]:
    conn = get_connection()
    cursor = conn.cursor()
    if provider_name:
        cursor.execute("SELECT * FROM insurance_providers WHERE LOWER(provider_name) LIKE ?", (f"%{provider_name.lower().strip()}%",))
    else:
        cursor.execute("SELECT * FROM insurance_providers")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    for r in rows:
        try:
            r["plan_types"] = json.loads(r.get("plan_types") or "[]")
        except Exception:
            pass
    return rows


def get_available_slots(doctor_id: str, appointment_date: str) -> dict:
    doc = get_doctor_details(doctor_id)
    if not doc:
        return {"ok": False, "error": f"Doctor '{doctor_id}' not found", "available_slots": []}

    norm_date = normalize_date(appointment_date)

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT appointment_time FROM appointments
    WHERE doctor_id = ? AND appointment_date = ? AND status != 'cancelled'
    """, (doc["doctor_id"], norm_date))

    booked_raw = [r[0] for r in cursor.fetchall()]
    booked_set = {normalize_time(t) for t in booked_raw}
    conn.close()

    available = [slot for slot in STANDARD_DAILY_SLOTS if normalize_time(slot) not in booked_set]

    return {
        "ok": True,
        "doctor_id": doc["doctor_id"],
        "doctor_name": doc["name"],
        "specialization": doc["specialization"],
        "specialty": doc["specialization"],
        "consultation_fee_inr": doc["consultation_fee_inr"],
        "consultation_fee": doc["consultation_fee_inr"],
        "appointment_date": norm_date,
        "available_slots": available,
        "booked_slots": list(booked_set),
    }


def book_appointment(
    patient_name: str,
    phone: str,
    doctor_id: str,
    appointment_date: str,
    appointment_time: str,
    reason: str = "General Dental Consultation",
    age: Optional[int] = None,
    preferred_language: str = "english"
) -> dict:
    doc = get_doctor_details(doctor_id)
    if not doc:
        return {"ok": False, "error": f"Doctor '{doctor_id}' not found"}

    norm_date = normalize_date(appointment_date)
    norm_time = normalize_time(appointment_time)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_connection()
    cursor = conn.cursor()

    try:
        with conn:
            # Check for double booking
            cursor.execute("""
            SELECT appointment_id FROM appointments
            WHERE doctor_id = ? AND appointment_date = ? AND appointment_time = ? AND status != 'cancelled'
            """, (doc["doctor_id"], norm_date, norm_time))
            existing = cursor.fetchone()
            if existing:
                return {
                    "ok": False,
                    "error": f"Slot {norm_time} on {norm_date} is already booked with {doc['name']}. Please select another time.",
                    "slot_conflict": True
                }

            # Generate unique appointment ID
            cursor.execute("SELECT COUNT(*) FROM appointments")
            count = cursor.fetchone()[0] + 1
            appointment_id = f"APT-{timestamp_str}-{count:04d}"

            # Register patient if needed
            patient_id = f"PAT-{abs(hash(phone.strip())) % 100000:05d}"
            cursor.execute("""
            INSERT OR REPLACE INTO patients (patient_id, name, phone, age, preferred_language, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """, (patient_id, patient_name.strip(), phone.strip(), age, preferred_language, now_iso))

            # Insert appointment record
            cursor.execute("""
            INSERT INTO appointments (
                appointment_id, patient_name, phone, age, preferred_language,
                doctor_id, doctor_name, specialty, appointment_date,
                appointment_time, reason, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?)
            """, (
                appointment_id, patient_name.strip(), phone.strip(), age, preferred_language,
                doc["doctor_id"], doc["name"], doc["specialization"], norm_date,
                norm_time, reason, now_iso
            ))

        # Generate SMS confirmation
        sms_result = send_confirmation_sms(
            appointment_id=appointment_id,
            patient_name=patient_name.strip(),
            phone=phone.strip(),
            doctor_name=doc["name"],
            specialty=doc["specialization"],
            appointment_date=norm_date,
            appointment_time=norm_time,
            clinic_name=doc["clinic"],
        )

        return {
            "ok": True,
            "appointment_id": appointment_id,
            "patient_name": patient_name.strip(),
            "phone": phone.strip(),
            "doctor_id": doc["doctor_id"],
            "doctor_name": doc["name"],
            "specialty": doc["specialization"],
            "consultation_fee": doc["consultation_fee_inr"],
            "consultation_fee_inr": doc["consultation_fee_inr"],
            "clinic": doc["clinic"],
            "appointment_date": norm_date,
            "appointment_time": norm_time,
            "reason": reason,
            "status": "confirmed",
            "sms_status": sms_result.get("status", "not_configured"),
            "sms_confirmation": sms_result,
            "message": f"Appointment confirmed with {doc['name']} ({doc['specialization']}) for {patient_name} on {norm_date} at {norm_time}. Confirmation reference: {appointment_id}"
        }

    except sqlite3.IntegrityError:
        return {
            "ok": False,
            "error": "This slot was just booked by another patient. Please choose another slot.",
            "slot_conflict": True
        }
    except Exception as e:
        return {"ok": False, "error": f"Database error: {str(e)}"}
    finally:
        conn.close()


def send_confirmation_sms(
    appointment_id: str,
    patient_name: Optional[str] = None,
    phone: Optional[str] = None,
    doctor_name: Optional[str] = None,
    specialty: Optional[str] = None,
    appointment_date: Optional[str] = None,
    appointment_time: Optional[str] = None,
    clinic_name: Optional[str] = None,
) -> dict:
    """
    Generate and send an SMS confirmation to the patient's registered mobile number.
    Uses SMS_PROVIDER / TWILIO environment variables if available;
    otherwise safely logs in development mode without pretending fake delivery.
    """
    if not (patient_name and doctor_name and appointment_date and appointment_time):
        apt = get_appointment(appointment_id)
        if apt:
            patient_name = patient_name or apt.get("patient_name", "Patient")
            phone = phone or apt.get("phone", "")
            doctor_name = doctor_name or apt.get("doctor_name", "Doctor")
            specialty = specialty or apt.get("specialty", "Specialist")
            appointment_date = appointment_date or apt.get("appointment_date", "")
            appointment_time = appointment_time or apt.get("appointment_time", "")

    clinic_name = clinic_name or get_clinic_info().get("name", "SmileCare Health & Dental")
    target_phone = phone or ""

    confirmation_text = (
        f"SmileCare Confirmation: Your appointment with {doctor_name} ({specialty}) "
        f"is confirmed for {appointment_date} at {appointment_time}. "
        f"Patient: {patient_name}. Ref: {appointment_id}."
    )

    account_sid = os.getenv("SMS_ACCOUNT_SID") or os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("SMS_AUTH_TOKEN") or os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("SMS_FROM_NUMBER") or os.getenv("TWILIO_PHONE_NUMBER")

    if account_sid and auth_token and from_number and not account_sid.startswith("mock_"):
        try:
            import requests
            url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json"
            resp = requests.post(
                url,
                data={
                    "To": target_phone,
                    "From": from_number,
                    "Body": confirmation_text,
                },
                auth=(account_sid, auth_token),
                timeout=5.0,
            )
            if resp.status_code in (200, 201):
                return {
                    "ok": True,
                    "sms_sent": True,
                    "status": "sent",
                    "to": target_phone,
                    "message": "Confirmation SMS sent successfully.",
                    "confirmation_text": confirmation_text,
                }
            else:
                return {
                    "ok": False,
                    "sms_sent": False,
                    "status": "provider_error",
                    "error": f"SMS provider returned HTTP {resp.status_code}",
                    "confirmation_text": confirmation_text,
                }
        except Exception as exc:
            return {
                "ok": False,
                "sms_sent": False,
                "status": "failed",
                "error": str(exc),
                "confirmation_text": confirmation_text,
            }

    # Clean development mode / unconfigured fallback
    return {
        "ok": True,
        "sms_sent": False,
        "status": "not_configured",
        "message": "SMS provider not configured (development mode: logged).",
        "to": target_phone,
        "confirmation_text": confirmation_text,
    }


def get_appointment(appointment_id: str) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM appointments WHERE appointment_id = ?", (appointment_id.strip(),))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def cancel_appointment(appointment_id: str, reason: str = "Cancelled by patient") -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        with conn:
            cursor.execute("SELECT * FROM appointments WHERE appointment_id = ?", (appointment_id.strip(),))
            row = cursor.fetchone()
            if not row:
                return {"ok": False, "error": f"Appointment '{appointment_id}' not found"}

            cursor.execute("""
            UPDATE appointments
            SET status = 'cancelled', reason = reason || ' [Cancelled: ' || ? || ']'
            WHERE appointment_id = ?
            """, (reason, appointment_id.strip()))

        return {
            "ok": True,
            "appointment_id": appointment_id,
            "status": "cancelled",
            "message": f"Appointment {appointment_id} has been cancelled successfully."
        }
    except Exception as e:
        return {"ok": False, "error": f"Error cancelling appointment: {str(e)}"}
    finally:
        conn.close()


def reschedule_appointment(appointment_id: str, new_date: str, new_time: str) -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        with conn:
            cursor.execute("SELECT * FROM appointments WHERE appointment_id = ?", (appointment_id.strip(),))
            row = cursor.fetchone()
            if not row:
                return {"ok": False, "error": f"Appointment '{appointment_id}' not found"}

            doc_id = row["doctor_id"]
            norm_date = normalize_date(new_date)
            norm_time = normalize_time(new_time)

            # Check if target slot is already booked
            cursor.execute("""
            SELECT appointment_id FROM appointments
            WHERE doctor_id = ? AND appointment_date = ? AND appointment_time = ? AND status != 'cancelled' AND appointment_id != ?
            """, (doc_id, norm_date, norm_time, appointment_id.strip()))
            if cursor.fetchone():
                return {"ok": False, "error": f"New slot {norm_time} on {norm_date} is already booked.", "slot_conflict": True}

            cursor.execute("""
            UPDATE appointments
            SET appointment_date = ?, appointment_time = ?, status = 'confirmed'
            WHERE appointment_id = ?
            """, (norm_date, norm_time, appointment_id.strip()))

        return {
            "ok": True,
            "appointment_id": appointment_id,
            "doctor_name": row["doctor_name"],
            "specialty": row["specialty"],
            "patient_name": row["patient_name"],
            "appointment_date": norm_date,
            "appointment_time": norm_time,
            "status": "confirmed",
            "message": f"Appointment {appointment_id} has been rescheduled to {norm_date} at {norm_time}."
        }
    except Exception as e:
        return {"ok": False, "error": f"Error rescheduling appointment: {str(e)}"}
    finally:
        conn.close()


def get_all_appointments(limit: int = 50) -> list[dict]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM appointments ORDER BY created_at DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows
