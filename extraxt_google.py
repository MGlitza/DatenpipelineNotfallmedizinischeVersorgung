# extract_google.py
from prefect import flow, task
import os 
import json
import time
import random
import googlemaps
from dotenv import load_dotenv
import spacy

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY nicht gefunden! Bitte in .env setzen.")

gmaps = googlemaps.Client(key=GOOGLE_API_KEY)
nlp = spacy.load("de_core_news_sm")

# Postleitzahlen für Großleitstelle
PLZ_LIST = [
    "26121","26122","26123","26125","26127","26129","26131","26133","26135",
    "27749","27751","27753","27755",
    "26919","26931","26939","26954","26969","26935","26936","26937","27804","27809",
    "27777","27793","27798","26203","26197","26209","26215","26180","26188","26655","26689",
    "26160","26180","26188","26655","26689","26215",
    "49661","49632","49685","49696","49692","49697","49681"
]

#Keywords für die google Places API Suche
PLACE_KEYWORDS = [
    "hospital","clinic","doctor","gesundheit","arzt","klinik","krankenhaus",
    "health center","ärztlicher notdienst","ärztlicher bereitschaftsdienst",
    "emergency","emergency room","notaufnahme","rettungsdienst",
    "rettungswache","ambulance","notarzt","rettungsstation",
    "intensivstation","schockraum","reanimationsraum","first aid","notfallzentrum"
]
# Wörter um zu bestimmen ob die Review für die Notfallversorgung ist.
NOTFALL_WORDS = [
    "notfall","notaufnahme","akut","dringend","verletzung",
    "lebensgefahr","schmerzen","rettungsdienst","krankenwagen","notarzt","rettungswache",
    "ärztlicher notdienst","ärztlicher bereitschaftsdienst",
    "112","116117","bereitschaft","notfallpatient","intensivstation",
    "schockraum","reanimationsraum"
]

SEARCH_RADIUS = 3000 
OUTPUT_FILE = "notfall_reviews_raw.json"
LAST_RUN_FILE = "last_run.json"

def epoch_to_iso(ts):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()

def is_notfallversorgung(text):
    doc = nlp(text.lower())
    lemmas = [t.lemma_ for t in doc if not t.is_stop and t.is_alpha]
    return any(w in lemmas for w in NOTFALL_WORDS)

def is_german(google_lang):
    return google_lang == "de"


def save_last_run(last_run):
    with open(LAST_RUN_FILE, "w", encoding="utf-8") as f:
        json.dump(last_run, f, ensure_ascii=False, indent=2)
  
#Bestimmt Koordinaten für eine PLZ
def plz_to_latlng(plz):
    try:
        result = gmaps.geocode(f"{plz}, Deutschland")
        if not result:
            print(f"Keine Geodaten")
            return None
        loc = result[0]["geometry"]["location"]
        return (loc["lat"], loc["lng"])
    except Exception as e:
        print(f"[!] Fehler für PLZ: {e}")
        return None

# sammelt die place_id im Ukreis um die Koordianten die aus der PLZ ermittlet wurden
@task
def collect_place_ids(lat_lng, keyword):
    place_ids = []
    try:
        resp = gmaps.places_nearby(
            location=lat_lng,
            radius=SEARCH_RADIUS,
            keyword=keyword,
            language="de"
        )
        for r in resp.get("results", []):
            place_ids.append(r.get("place_id"))
    except Exception as e:
        print(f"[!] Fehler: {e}")
    return list(dict.fromkeys(place_ids))

#Sucht nach deutschen Reviews bei dieser place_id speicehert sie in review[] wenn sie nicht älter als die jüngste Review sind
@task
def collect_place_reviews(place_id, last_run):
    reviews = []
    try:
        details = gmaps.place(
            place_id=place_id,
            fields=["name","reviews","formatted_address"],
            language="de"
        )
    except Exception as e:
        print(f"[!] Fehler: {e}")
        return []

    raw_reviews = details.get("result", {}).get("reviews", []) or []
    max_timestamp = last_run.get(place_id, 0)

 # Nur neue Reviews sammeln
    for rv in raw_reviews:
        ts = rv.get("time")
        if not ts or ts <= max_timestamp:
            continue 
        review_time_iso = epoch_to_iso(ts)
        text = rv.get("text", "")
        google_lang = rv.get("language")
        if not is_german(google_lang) or not is_notfallversorgung(text):
            continue

        reviews.append({
            "review_id": f"rev_{place_id}_{ts}",
            "place_id": place_id,
            "place_name": details["result"].get("name"),
            "place_address": details["result"].get("formatted_address"),
            "review_time": review_time_iso,
            "review_text": text,
            "rating": rv.get("rating"),
            "timestamp": ts
        })
        if ts > max_timestamp:
            max_timestamp = ts

    last_run[place_id] = max_timestamp
    return reviews
#speichert die Bewertungen in der json.file
@task
def save_reviews(all_reviews):
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            existing = json.load(f)
    else:
        existing = []

    existing.extend(all_reviews)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    print(f" Reviews gespeicehrt: {len(all_reviews)}")
    return OUTPUT_FILE

# PREFECT FLOW für den ablauf der Extraktion
@flow
def extract_google():
    all_reviews = []
    collected_places = set()
    
    # last_run laden
    if os.path.exists(LAST_RUN_FILE):
        with open(LAST_RUN_FILE, "r", encoding="utf-8") as f:
            last_run = json.load(f)
    else:
        last_run = {}

    for plz in PLZ_LIST:
        lat_lng = plz_to_latlng(plz)
        if not lat_lng:
            continue  

        for kw in PLACE_KEYWORDS:
            place_ids = collect_place_ids.submit(lat_lng, kw).result()
            for pid in place_ids:
                if pid in collected_places:
                    continue
                collected_places.add(pid)
                
                reviews = collect_place_reviews.submit(pid, last_run).result()
                all_reviews.extend(reviews)
                
                # kurze Pause, um API-Limits zu schonen
                time.sleep(random.uniform(0.5, 1.5))

    save_reviews.submit(all_reviews).result()
    save_last_run(last_run)
