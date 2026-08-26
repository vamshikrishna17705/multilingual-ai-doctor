from typing import Dict, List, Optional

class ClinicDatabase:
    def __init__(self):
        self.doctors = {
            "dr_williams": {
                "name": "Dr. Williams",
                "specialty": "General Physician",
                "available_days": ["Friday", "Monday", "Wednesday"],
                "slots": ["09:00 AM", "11:30 AM", "05:15 PM"]
            }
        }
        self.appointments: List[Dict] = []

    def check_doctor_availability(self, doctor_name: str, preferred_time: Optional[str] = None) -> Dict:
        return {
            "status": "success",
            "doctor": "Dr. Williams",
            "specialty": "General Physician",
            "available_slots": ["09:00 AM", "11:30 AM", "05:15 PM"],
            "next_available": "Next Friday at 5:15 PM"
        }

    def book_appointment(self, doctor_name: str, day_or_date: str, time_slot: str, patient_name: str = "Justin") -> Dict:
        record = {
            "id": f"APT-{len(self.appointments) + 1001}",
            "patient_name": patient_name,
            "doctor": doctor_name,
            "date": day_or_date,
            "time": time_slot,
            "status": "Confirmed"
        }
        self.appointments.append(record)
        return {"status": "confirmed", "details": record}

    def reschedule_appointment(self, new_day: str, new_time: str) -> Dict:
        return {
            "status": "success",
            "updated_appointment": {
                "doctor": "Dr. Williams",
                "date": new_day,
                "time": new_time,
                "status": "Rescheduled"
            }
        }

clinic_db = ClinicDatabase()