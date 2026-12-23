"""Central configuration for the Hospital Feedback Analyzer.

All shared labels, paths, keyword lists, SLA rules, and owner roles live here
so every module imports a single source of truth without duplicating constants.
"""

from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Project Metadata & Paths
# ---------------------------------------------------------------------------
APP_NAME: str = "Hospital Feedback Analyzer"
DISCLAIMER: str = (
    "Educational prototype. Not a medical device. Not for clinical use."
)
RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

DEFAULT_DATA_PATH: Path = DATA_DIR / "feedback.csv"
DEFAULT_DB_PATH: Path = DATA_DIR / "hospital_feedback.db"
DEFAULT_RESULTS_PATH: Path = REPORTS_DIR / "results.csv"
DEFAULT_REPORT_PATH: Path = REPORTS_DIR / "summary_report.md"

SENTIMENT_MODEL_PATH: Path = MODELS_DIR / "sentiment_model.joblib"
DEPT_MODEL_PATH: Path = MODELS_DIR / "dept_model.joblib"
URGENCY_MODEL_PATH: Path = MODELS_DIR / "urgency_model.joblib"
URGENCY_THRESHOLD_PATH: Path = MODELS_DIR / "urgency_threshold.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH: Path = MODELS_DIR / "confusion_matrix.png"

# ---------------------------------------------------------------------------
# Core Labels & Schema Constants
# ---------------------------------------------------------------------------
SENTIMENTS: List[str] = ["positive", "neutral", "negative"]

DEPARTMENTS: List[str] = [
    "Emergency",
    "Nursing",
    "Doctors",
    "Billing",
    "Pharmacy",
    "Cleanliness/Facilities",
    "Food",
    "Waiting Time",
]

SOURCES: List[str] = ["portal", "kiosk", "sms", "survey"]


def dept_to_col(department: str) -> str:
    """Convert a display department name into its CSV binary column name."""
    slug = (
        department.lower()
        .replace("/", "_")
        .replace(" ", "_")
        .replace("-", "_")
    )
    return f"dept_{slug}"


DEPT_COLUMNS: List[str] = [dept_to_col(dept) for dept in DEPARTMENTS]
COL_TO_DEPT: Dict[str, str] = {
    dept_to_col(dept): dept for dept in DEPARTMENTS
}

# ---------------------------------------------------------------------------
# SLA / Priority Table & Department Ownership
# ---------------------------------------------------------------------------
SLA_TABLE: Dict[str, Dict[str, object]] = {
    "urgent": {
        "label": "urgent",
        "respond_within_hours": 1,
        "description": "Immediate patient-safety or conduct escalation.",
    },
    "negative": {
        "label": "negative",
        "respond_within_hours": 24,
        "description": "Service recovery follow-up required.",
    },
    "other": {
        "label": "other",
        "respond_within_hours": 72,
        "description": "Standard review and quality tracking.",
    },
}

DEPT_OWNERS: Dict[str, str] = {
    "Emergency": "Emergency Department Head",
    "Nursing": "Chief Nursing Officer",
    "Doctors": "Medical Director",
    "Billing": "Patient Billing Manager",
    "Pharmacy": "Chief Pharmacist",
    "Cleanliness/Facilities": "Facilities & Infection Control Manager",
    "Food": "Hospital Nutrition Services Manager",
    "Waiting Time": "Patient Flow Coordinator",
    "General": "Patient Experience Manager",
}

SAFETY_OWNER: str = "Patient Safety Officer"

# ---------------------------------------------------------------------------
# Urgency / Patient-Safety Keywords & Phrases
# Lowercase phrases matched against cleaned text so rules stay deterministic.
# ---------------------------------------------------------------------------
URGENCY_KEYWORDS: List[str] = [
    # Medication safety
    "wrong medication",
    "wrong medicine",
    "wrong dose",
    "wrong dosage",
    "wrong pill",
    "wrong drug",
    "double dose",
    "overdose",
    "expired medication",
    "expired medicine",
    "medication error",
    "allergic reaction",
    "wrong prescription",
    # Falls & physical injury
    "fell out of bed",
    "slipped and fell",
    "patient fell",
    "i fell",
    "fall in the",
    "no bed rail",
    "wet floor fell",
    "hit my head",
    "fracture after fall",
    # Infection & hygiene hazards
    "got an infection",
    "hospital infection",
    "severe infection",
    "infected wound",
    "blood on the floor",
    "blood stain",
    "dirty needle",
    "used needle",
    "used syringe",
    "mold in",
    "sepsis",
    "unsterilized",
    # Ignored while in pain / medical neglect
    "ignored while in pain",
    "ignored my pain",
    "left in pain",
    "screaming in pain",
    "severe pain",
    "no one answered call button",
    "call button ignored",
    "call bell ignored",
    "nobody helped",
    "no one helped",
    "left bleeding",
    "unconscious",
    "trouble breathing",
    "could not breathe",
    "cannot breathe",
    "chest pain",
    # Missing discharge instructions
    "no discharge instructions",
    "without discharge instructions",
    "missing discharge instructions",
    "no instructions after discharge",
    "discharged without instructions",
    "discharged too early",
    "no follow up instructions",
    # Rude or abusive behavior
    "abusive",
    "yelled at me",
    "screamed at me",
    "cursed at",
    "swore at",
    "threatened me",
    "harassed",
    "shoved me",
    "pushed me",
    "slapped",
    "verbally abused",
    "discriminated",
    "racial slur",
    "extremely rude",
    "cruel",
    "mocked me",
]

# ---------------------------------------------------------------------------
# Department Keyword Dictionary (used for rule fallback & topic hints)
# ---------------------------------------------------------------------------
DEPT_KEYWORDS: Dict[str, List[str]] = {
    "Emergency": [
        "emergency",
        "er",
        "triage",
        "ambulance",
        "trauma",
        "urgent care",
        "casualty",
        "emergency room",
        "emergency department",
        "chest pain",
        "bleeding",
    ],
    "Nursing": [
        "nurse",
        "nurses",
        "nursing",
        "call button",
        "call bell",
        "iv",
        "bandage",
        "dressing",
        "bedside",
        "vital",
        "vitals",
        "ward staff",
        "caregiver",
        "attendant",
    ],
    "Doctors": [
        "doctor",
        "doctors",
        "dr",
        "physician",
        "surgeon",
        "specialist",
        "diagnosis",
        "consult",
        "consultation",
        "resident",
        "checkup",
        "examination",
        "discharge instructions",
        "bedside manner",
    ],
    "Billing": [
        "bill",
        "billing",
        "invoice",
        "charge",
        "charged",
        "overcharge",
        "overcharged",
        "insurance",
        "copay",
        "refund",
        "payment",
        "cost",
        "expensive",
        "receipt",
        "claim",
        "fee",
        "hidden fee",
    ],
    "Pharmacy": [
        "pharmacy",
        "pharmacist",
        "medication",
        "medicine",
        "meds",
        "prescription",
        "pill",
        "pills",
        "dose",
        "dosage",
        "refill",
        "drug",
        "antibiotic",
        "painkiller",
        "tablet",
        "tablets",
        "capsule",
    ],
    "Cleanliness/Facilities": [
        "clean",
        "cleanliness",
        "dirty",
        "filthy",
        "bathroom",
        "restroom",
        "toilet",
        "washroom",
        "room",
        "bed",
        "sheet",
        "sheets",
        "linen",
        "floor",
        "parking",
        "elevator",
        "ac",
        "air conditioning",
        "heater",
        "smell",
        "odor",
        "stain",
        "trash",
        "sanitized",
        "hygiene",
        "facility",
        "facilities",
        "mold",
        "needle",
    ],
    "Food": [
        "food",
        "meal",
        "meals",
        "breakfast",
        "lunch",
        "dinner",
        "cafeteria",
        "diet",
        "menu",
        "soup",
        "tea",
        "coffee",
        "water",
        "tray",
        "cold food",
        "tasteless",
        "bland",
        "kitchen",
        "canteen",
    ],
    "Waiting Time": [
        "wait",
        "waited",
        "waiting",
        "delay",
        "delayed",
        "delays",
        "slow",
        "queue",
        "line",
        "hours",
        "hour",
        "appointment",
        "late",
        "forever",
        "long time",
        "minutes",
        "backlog",
        "schedule",
        "check in",
    ],
}

# ---------------------------------------------------------------------------
# Rule-Based Sentiment Lexicon (fallback when ML model is unavailable)
# ---------------------------------------------------------------------------
POSITIVE_WORDS: List[str] = [
    "great",
    "good",
    "excellent",
    "amazing",
    "wonderful",
    "awesome",
    "kind",
    "caring",
    "compassionate",
    "helpful",
    "friendly",
    "polite",
    "attentive",
    "prompt",
    "fast",
    "quick",
    "spotless",
    "clean",
    "fresh",
    "tasty",
    "delicious",
    "warm",
    "smooth",
    "clear",
    "thorough",
    "professional",
    "reassuring",
    "grateful",
    "thankful",
    "thank",
    "thanks",
    "appreciate",
    "impressed",
    "comfortable",
    "best",
    "love",
    "loved",
    "happy",
    "satisfied",
    "fantastic",
    "outstanding",
    "efficient",
]

NEGATIVE_WORDS: List[str] = [
    "bad",
    "terrible",
    "horrible",
    "awful",
    "worst",
    "poor",
    "rude",
    "unprofessional",
    "slow",
    "delayed",
    "long",
    "ignored",
    "dismissive",
    "careless",
    "dirty",
    "filthy",
    "smelly",
    "cold",
    "bland",
    "tasteless",
    "overcharged",
    "expensive",
    "wrong",
    "error",
    "mistake",
    "confused",
    "confusing",
    "frustrating",
    "frustrated",
    "angry",
    "upset",
    "disappointed",
    "unacceptable",
    "pain",
    "infection",
    "fell",
    "broken",
    "missing",
    "never",
    "uncomfortable",
    "abusive",
    "screamed",
    "yelled",
    "unsafe",
    "disgusting",
    "stale",
    "expired",
    "denied",
    "wait",
    "waited",
    "hours",
    "nightmare",
    "mess",
    "chaotic",
]

# ---------------------------------------------------------------------------
# Text Preprocessing Constants
# ---------------------------------------------------------------------------
NEGATIONS: List[str] = [
    "no",
    "not",
    "never",
    "nor",
    "neither",
    "none",
    "nothing",
    "nobody",
    "nowhere",
    "hardly",
    "barely",
    "without",
    "cannot",
]

# Standard English stopwords with ALL negations intentionally excluded so
# phrases like "not clean" or "no instructions" keep their polarity.
STOPWORDS: List[str] = [
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "me", "more", "most", "my", "myself", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves", "also", "really",
    "got", "get", "went", "visit", "hospital", "patient", "day",
    "today", "yesterday", "week", "tbh", "btw", "imo", "smh", "ngl",
    "fr", "please", "pls", "plz",
]

CONTRACTIONS: Dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "ain't": "is not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "i'm": "i am",
    "we're": "we are",
    "they're": "they are",
    "you're": "you are",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "we'll": "we will",
    "they'll": "they will",
    "i'd": "i would",
    "we'd": "we would",
    "he's": "he is",
    "she's": "she is",
    "what's": "what is",
    "who's": "who is",
    "let's": "let us",
    "couldn": "could not",
    "didn": "did not",
    "don": "do not",
    "wasn": "was not",
    "weren": "were not",
}

# Common misspellings & SMS shorthand seen in hospital feedback forms.
TYPO_MAP: Dict[str, str] = {
    "docter": "doctor",
    "doctr": "doctor",
    "dctr": "doctor",
    "dr": "doctor",
    "nurs": "nurse",
    "nurss": "nurse",
    "nurses": "nurses",
    "meds": "medication",
    "med": "medication",
    "medicin": "medicine",
    "medcine": "medicine",
    "prescrption": "prescription",
    "presciption": "prescription",
    "emergncy": "emergency",
    "emrgency": "emergency",
    "biling": "billing",
    "billng": "billing",
    "overchrgd": "overcharged",
    "overchaged": "overcharged",
    "pharmcy": "pharmacy",
    "pharmasy": "pharmacy",
    "phrmacy": "pharmacy",
    "clen": "clean",
    "cleanlines": "cleanliness",
    "cleanlness": "cleanliness",
    "diry": "dirty",
    "batroom": "bathroom",
    "restrum": "restroom",
    "toliet": "toilet",
    "fod": "food",
    "brekfast": "breakfast",
    "waitng": "waiting",
    "wating": "waiting",
    "waittng": "waiting",
    "hrs": "hours",
    "hr": "hour",
    "mins": "minutes",
    "min": "minute",
    "terible": "terrible",
    "horible": "horrible",
    "awsome": "awesome",
    "excelent": "excellent",
    "excellnt": "excellent",
    "greate": "great",
    "gud": "good",
    "thx": "thank you",
    "thnx": "thank you",
    "tysm": "thank you",
    "pls": "please",
    "plz": "please",
    "rude": "rude",
    "ruud": "rude",
    "abusv": "abusive",
    "infction": "infection",
    "infectn": "infection",
    "dischrge": "discharge",
    "instrctions": "instructions",
    "instructns": "instructions",
    "recived": "received",
    "painfl": "painful",
    "ignord": "ignored",
    "asap": "immediately",
}

# Words whose natural spelling contains double letters, so collapsing 3+
# identical characters keeps 2 letters ("gooood" -> "good") while non-double
# words collapse to 1 ("sooo" -> "so").
DOUBLE_LETTER_WORDS: List[str] = [
    "good", "food", "poor", "blood", "floor", "door", "room", "need", "free",
    "sleep", "feet", "keep", "deep", "feel", "seem", "been", "seen", "soon",
    "cool", "too", "took", "look", "book", "staff", "well", "still", "all",
    "call", "fall", "bill", "will", "full", "pill", "hall", "bell", "tell",
    "mess", "less", "miss", "pass", "boss", "loss", "gross", "sorry", "worry",
    "hurry", "happy", "better", "little", "manner", "dinner", "coffee",
    "offer", "suffer", "agree", "three", "issue", "tissue", "speed", "sheet",
    "clean", "nurse", "slow", "rude", "wait", "bad", "no", "so",
]
