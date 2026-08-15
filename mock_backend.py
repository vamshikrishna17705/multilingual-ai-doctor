import json
from datetime import datetime, timedelta

# -------------------------------
# LOAD CONFIG
# -------------------------------

def load_clinic_config(path="clinic_ai_bot_config.json"):
    with open(path, "r") as f:
        data = json.load(f)
    return data[0]   # pick first clinic


# -------------------------------
# FORMAT HELPERS
# -------------------------------

def format_address(address):
    return f"{address['street']}, {address['city']}, {address['state']}"


def format_services(services):
    return "\n".join([
        f"{s['name']} costing {s['price_inr']} rupees"
        for s in services[:5]
    ])


def format_insurance(insurances):
    return "\n".join([
        f"{i['provider_name']}"
        for i in insurances[:5]
    ])


def format_doctors_from_config(doctors):
    return "\n".join([
        f"{d['name']} is a {d['specialization']} with consultation fee {d['consultation_fee_inr']} rupees"
        for d in doctors
    ])


# -------------------------------
# SLOT GENERATION
# -------------------------------

def generate_slots(start, end, interval=30):
    slots = []
    start_time = datetime.strptime(start, "%H:%M")
    end_time = datetime.strptime(end, "%H:%M")

    while start_time < end_time:
        slots.append(start_time.strftime("%H:%M"))
        start_time += timedelta(minutes=interval)

    return slots


def format_time_for_speech(time_str):
    h, m = map(int, time_str.split(":"))
    suffix = "AM" if h < 12 else "PM"
    h = h if 1 <= h <= 12 else abs(h - 12) or 12

    if m == 0:
        return f"{h} {suffix}"
    else:
        return f"{h} {m:02d} {suffix}"


def format_slots_from_config(doctors):
    lines = []

    for doc in doctors:
        schedule = doc["availability_schedule"]

        # pick monday as example
        if schedule.get("monday", {}).get("available"):
            start = schedule["monday"]["start"]
            end = schedule["monday"]["end"]

            slots = generate_slots(start, end)[:2]
            spoken = [format_time_for_speech(s) for s in slots]

            if spoken:
                lines.append(
                    f"{doc['name']} is available at {' or '.join(spoken)}"
                )

    return "\n".join(lines)


# -------------------------------
# MAIN FUNCTION
# -------------------------------

def get_prompt_variables():
    config = load_clinic_config()

    bot_name = config["bot_identity"]["bot_name"]
    greeting = config["bot_identity"]["greeting"]

    clinic_name = config["clinic_info"]["name"]
    clinic_address = format_address(config["clinic_info"]["address"])

    clinic_hours = "9 AM to 7 PM"

    services_list = format_services(config["ai_brain"]["services"])
    insurance_list = format_insurance(config["ai_brain"]["insurance_accepted"])

    doctors_list = format_doctors_from_config(config["doctors"])
    available_slots = format_slots_from_config(config["doctors"])

    doctor_instructions = config["ai_brain"]["instructions"]

    return {
        "bot_name": bot_name,
        "greeting": greeting,
        "clinic_name": clinic_name,
        "clinic_address": clinic_address,
        "clinic_hours": clinic_hours,
        "services_list": services_list,
        "insurance_list": insurance_list,
        "doctors_list": doctors_list,
        "available_slots": available_slots,
        "doctor_instructions": doctor_instructions
    }