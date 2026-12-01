"""Pure, testable business logic for Nyaya AI. No Streamlit side effects."""
import re
from typing import Dict, Tuple

MAX_TITLE_LENGTH = 120
MAX_DESCRIPTION_LENGTH = 2000
MAX_WARD_LENGTH = 20
MAX_LOCATION_LENGTH = 120

RULES = {
    "Water Supply": {
        "phrases": ["no water supply", "water shortage", "pipeline leak", "low water pressure",
                    "dirty water", "water leakage", "paani nahi", "pani nahi", "nal mein paani",
                    "पानी नहीं", "नल में पानी", "पानी की समस्या", "पाइपलाइन लीक"],
        "words": ["water", "pipeline", "leak", "tap", "paani", "pani", "पानी", "जलापूर्ति"]
    },
    "Road & Transport": {
        "phrases": ["road damage", "damaged road", "large pothole", "traffic jam",
                    "broken road", "sadak kharab", "sadak mein gaddhe",
                    "सड़क खराब", "सड़क में गड्ढे", "गड्ढा", "टूटी सड़क"],
        "words": ["road", "pothole", "traffic", "bridge", "footpath", "sadak", "gaddha", "सड़क"]
    },
    "Electricity": {
        "phrases": ["power cut", "power outage", "no electricity", "street lights not working",
                    "transformer fault", "bijli nahi", "light nahi",
                    "बिजली नहीं", "लाइट बंद", "स्ट्रीट लाइट बंद", "ट्रांसफॉर्मर खराब"],
        "words": ["electricity", "power", "light", "wire", "transformer", "bijli", "voltage", "बिजली"]
    },
    "Sanitation": {
        "phrases": ["garbage not collected", "overflowing dustbin", "drain blockage",
                    "sewage overflow", "kachra nahi", "naali band",
                    "कचरा नहीं उठा", "नाली जाम", "कूड़ा जमा", "कचरा जमा"],
        "words": ["garbage", "waste", "dustbin", "drain", "sewage", "kachra", "naali", "कचरा", "नाली"]
    },
    "Public Safety": {
        "phrases": ["unsafe area", "open manhole", "fallen electric wire", "dangerous building",
                    "public safety", "khula manhole", "खुला मैनहोल", "खुला नाला", "गिरा हुआ तार"],
        "words": ["safety", "danger", "security", "unsafe", "manhole", "crime", "suraksha", "सुरक्षा"]
    },
}

def clean(value: str) -> str:
    """Normalize user text while retaining Devanagari and Latin characters."""
    value = str(value or "").lower()
    value = re.sub(r"[^a-z0-9\u0900-\u097f\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def validate_complaint(title, description, ward, location):
    """Return a list of user-safe validation errors."""
    fields = {
        "Complaint title": (title, MAX_TITLE_LENGTH),
        "Description": (description, MAX_DESCRIPTION_LENGTH),
        "Ward": (ward, MAX_WARD_LENGTH),
        "Locality": (location, MAX_LOCATION_LENGTH),
    }
    errors = []
    for label, (value, limit) in fields.items():
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{label} is required.")
        elif len(value.strip()) > limit:
            errors.append(f"{label} must be {limit} characters or fewer.")
        elif any(ord(ch) < 32 and ch not in "\n\t\r" for ch in value):
            errors.append(f"{label} contains unsupported control characters.")
    return errors

def classify(text) -> Tuple[str, int, Dict[str, int], str]:
    """Transparent keyword rules. Indicator is heuristic, not calibrated probability."""
    normalized = clean(text)
    scores = {}
    for category, rules in RULES.items():
        phrase_score = sum(
            3 for phrase in rules["phrases"]
            if re.search(r"(?<!\w)" + re.escape(clean(phrase)) + r"(?!\w)", normalized)
        )
        word_score = sum(
            1 for word in rules["words"]
            if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", normalized)
        )
        scores[category] = phrase_score + word_score
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best, top = ranked[0]
    second = ranked[1][1]
    if top == 0:
        return "Other", 0, scores, "No clear category evidence. Manual review required."
    evidence = min(top / 6, 1)
    separation = max(0, (top - second) / max(top, 1))
    indicator = round(100 * (.65 * evidence + .35 * separation))
    note = ("Ambiguous match — operator review required." if top == second or indicator < 40
            else "Moderate match — review recommended." if indicator < 65
            else "Strong rule match — verify before official assignment.")
    return best, indicator, scores, note
