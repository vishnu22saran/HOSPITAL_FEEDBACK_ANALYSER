"""Synthetic dataset generator for the Hospital Feedback Analyzer.

Produces realistic, varied, multi-sentence and multi-department patient feedback
with controlled slang, typos, neutral filler, and patient-safety urgency flags.

Usage:
    python data_gen.py --samples 1500 --seed 42 --output data/feedback.csv
"""

from __future__ import annotations

import argparse
import logging
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Slot vocabularies for natural phrasing variety
# ---------------------------------------------------------------------------
TIME_SLOTS: List[str] = [
    "yesterday",
    "last Tuesday",
    "on Monday morning",
    "over the weekend",
    "last night",
    "this afternoon",
    "two days ago",
]

WAIT_HOURS: List[str] = ["3", "4", "5", "6", "7"]
WAIT_MINS: List[str] = ["20", "30", "45", "60", "90"]

NEUTRAL_FILLERS: List[str] = [
    "I arrived around noon for my appointment.",
    "This was my second visit this year.",
    "Just submitting this survey as requested.",
    "I checked in at the main reception desk.",
    "Parking near the side gate was average.",
    "The visit took place on a weekday.",
    "I came with a family member.",
    "Everything else went as usual.",
    "Nothing special to add beyond that.",
]

SLANG_PREFIXES: List[str] = [
    "tbh ",
    "imo ",
    "honestly ",
    "btw ",
    "ngl ",
    "just saying, ",
    "",
    "",
    "",
    "",
]

SLANG_SUFFIXES: List[str] = [
    " thx",
    " plz fix this",
    " smh",
    " pls improve",
    " fr",
    "",
    "",
    "",
    "",
    "",
]

# Occasional realistic typos injected into generated text.
TYPO_REPLACEMENTS: List[Tuple[str, str]] = [
    ("doctor", "docter"),
    ("waiting", "waitng"),
    ("pharmacy", "pharmcy"),
    ("billing", "biling"),
    ("terrible", "terible"),
    ("excellent", "excelent"),
    ("awesome", "awsome"),
    ("cleanliness", "cleanlines"),
    ("medication", "medcine"),
    ("overcharged", "overchrgd"),
    ("very", "verry"),
    ("so ", "sooo "),
    ("bad", "baaad"),
    ("good", "gooood"),
    ("slow", "slowww"),
]

# ---------------------------------------------------------------------------
# Department-specific templates by sentiment
# ---------------------------------------------------------------------------
POSITIVE_TEMPLATES: Dict[str, List[str]] = {
    "Emergency": [
        "The emergency room team acted quickly and calmed me down immediately.",
        "ER triage was super organized and I felt safe the whole time.",
        "Huge thanks to the emergency department for handling my trauma care so fast.",
        "Ambulance handoff and ER check-in were smooth and reassuring.",
    ],
    "Nursing": [
        "The nurse was incredibly kind, patient, and checked on my vitals often.",
        "Nursing staff answered my call button right away and kept me comfortable.",
        "My bedside nurse explained every IV step with genuine compassion.",
        "Shoutout to the ward nurses who were warm and attentive all night.",
    ],
    "Doctors": [
        "The doctor listened carefully and gave me a very clear diagnosis.",
        "My physician answered every question without rushing the consultation.",
        "The surgeon was thorough, reassuring, and explained the recovery plan well.",
        "Dr was professional, honest, and genuinely cared about my progress.",
    ],
    "Billing": [
        "Billing explained my insurance claim clearly with zero hidden fees.",
        "The payment desk processed my refund smoothly and sent an itemized receipt.",
        "Very transparent invoice and polite billing staff helped me sort copay.",
        "Checkout billing was quick, accurate, and easy to understand.",
    ],
    "Pharmacy": [
        "The pharmacy filled my prescription fast and explained the dosage clearly.",
        "Pharmacist double-checked my allergies and packaged my tablets neatly.",
        "Great service at the hospital pharmacy, refill took less than ten minutes.",
        "Meds were ready on time and instructions on every pill bottle were clear.",
    ],
    "Cleanliness/Facilities": [
        "My room and bathroom were spotless with fresh clean sheets every day.",
        "The entire facility smelled fresh, hallways were sanitized, and beds were comfy.",
        "Cleanliness stood out immediately, the washroom and lobby looked gleaming.",
        "Air conditioning worked nicely, elevators were clean, and parking was convenient.",
    ],
    "Food": [
        "The hospital food was surprisingly tasty, warm, and served on time.",
        "Meals matched my low-sodium diet and breakfast soup was actually delicious.",
        "Cafeteria menu had fresh healthy options and hot coffee.",
        "Dinner tray arrived warm with good portions and friendly kitchen staff.",
    ],
    "Waiting Time": [
        "Waiting time was very short and my appointment started right on schedule.",
        "No long queue at all, I was seen in under twenty minutes.",
        "Check-in moved fast and there were zero delays for my follow-up.",
        "Quick turnaround time from registration to seeing the specialist.",
    ],
}

NEUTRAL_TEMPLATES: Dict[str, List[str]] = {
    "Emergency": [
        "Visited the emergency room for a minor sprain and got standard care.",
        "ER triage process was straightforward, nothing extraordinary either way.",
        "The emergency department looked busy as expected on a weekday.",
        "I went to urgent care for evaluation and received routine treatment.",
    ],
    "Nursing": [
        "The nursing staff performed routine vitals checks during my stay.",
        "A nurse changed my bandage on schedule and updated the chart.",
        "Bedside nursing care met basic expectations without major issues.",
        "Ward nurses rotated shifts as normal and checked in periodically.",
    ],
    "Doctors": [
        "The doctor completed the checkup and scheduled a follow-up consultation.",
        "My physician reviewed the test results and outlined next steps.",
        "Standard examination from the specialist during my afternoon appointment.",
        "The doctor recommended observation and provided a normal care note.",
    ],
    "Billing": [
        "I received my invoice by email and will submit it to insurance.",
        "Billing counter verified my payment details and printed a receipt.",
        "The total charge seemed in line with standard hospital rates.",
        "My copay was processed at the billing desk without incident.",
    ],
    "Pharmacy": [
        "Picked up my regular prescription refill from the pharmacy window.",
        "The pharmacist handed over the tablets with the usual printed label.",
        "Pharmacy queue had a few people ahead of me and moved steadily.",
        "Medication was in stock and paid for normally at checkout.",
    ],
    "Cleanliness/Facilities": [
        "The room and bathroom were reasonably clean and fairly standard.",
        "Facilities such as the elevator and lobby worked normally.",
        "Beds and sheets were okay, typical for a busy public hospital.",
        "Temperature in the ward was acceptable and lighting was fine.",
    ],
    "Food": [
        "The lunch tray arrived at the regular time with plain soup and bread.",
        "Hospital meals were average, neither great nor terrible.",
        "Cafeteria food was decent enough for a quick meal between visits.",
        "Breakfast included tea and toast as listed on the standard menu.",
    ],
    "Waiting Time": [
        "I waited about {mins} minutes before being called for my appointment.",
        "The line at check-in took around {mins} minutes which felt normal.",
        "Waiting time was average for the middle of the week.",
        "There was a brief {mins} minute delay before seeing the staff.",
    ],
}

NEGATIVE_NON_URGENT_TEMPLATES: Dict[str, List[str]] = {
    "Emergency": [
        "The emergency room felt disorganized and communication at triage was poor.",
        "Emergency reception gave confusing updates about my room assignment.",
        "ER intake lost my clipboard twice and made the process stressful.",
        "Triage staff seemed overwhelmed and barely explained what comes next.",
    ],
    "Nursing": [
        "The nurse seemed distracted and forgot to bring an extra blanket.",
        "Nursing handoff was sloppy and I had to repeat my history three times.",
        "My IV bandage felt loose and took way too long to get replaced.",
        "Ward staff were brusque and did not explain the daily schedule.",
    ],
    "Doctors": [
        "The doctor rushed my consultation and spent barely three minutes talking.",
        "My physician gave vague answers and seemed dismissive of my questions.",
        "Specialist showed up late and did not review my previous scan.",
        "Consultation felt impersonal and confusing with too much jargon.",
    ],
    "Billing": [
        "Billing overcharged me for a lab test that was already covered.",
        "Received a confusing invoice with duplicate charges and no breakdown.",
        "Insurance claim was delayed because the billing office entered wrong info.",
        "Hidden fees showed up on my final bill and refund support is slow.",
    ],
    "Pharmacy": [
        "The pharmacy ran out of my prescribed antibiotic and offered no ETA.",
        "Pharmacist was slow and my refill took over an hour to prepare.",
        "Confusing pickup counter at the pharmacy and my prescription was delayed.",
        "They forgot to include one of my regular tablets in the pickup bag.",
    ],
    "Cleanliness/Facilities": [
        "The bathroom was dirty, trash bins were overflowing, and odor was bad.",
        "My room sheets were stained and the floor looked unwashed.",
        "Air conditioning broke down and the waiting area was uncomfortably warm.",
        "Restroom lacked soap and the elevator button panel looked filthy.",
    ],
    "Food": [
        "The hospital food arrived cold, bland, and completely tasteless.",
        "Lunch tray was missing the soup and the tea was lukewarm.",
        "Meals were repetitive and did not match my requested vegetarian diet.",
        "Cafeteria food was stale, overpriced, and disappointing.",
    ],
    "Waiting Time": [
        "Waited {hours} hours past my appointment time with zero updates.",
        "The queue was painfully slow and check-in backlog ruined my whole day.",
        "I waited {hours} hours in the lobby just to reschedule a simple test.",
        "Severe delays all afternoon and nobody updated the waiting schedule.",
    ],
}

# Urgent / patient-safety templates — ALWAYS labeled urgent=1, sentiment=negative
URGENT_TEMPLATES: Dict[str, List[str]] = {
    "Emergency": [
        "I waited {hours} hours in the ER with severe chest pain and nobody helped me.",
        "In the emergency room I had trouble breathing and was ignored while in pain.",
        "Left bleeding in the emergency triage corner while staff chatted nearby.",
        "My father had severe pain in the ER and no one helped for hours.",
    ],
    "Nursing": [
        "My elderly mother fell out of bed because there was no bed rail and call button ignored.",
        "The nurse ignored my pain all night and no one answered call button.",
        "I pressed the call bell repeatedly while screaming in pain and was left in pain.",
        "Nurse yelled at me and shoved me when I asked for help standing up.",
    ],
    "Doctors": [
        "The doctor discharged me with no discharge instructions after a major procedure.",
        "Discharged without instructions and I had no idea what signs of complication to watch.",
        "The physician cursed at me and was verbally abusive in front of my family.",
        "Doctor dismissed severe pain and I was discharged too early without follow up instructions.",
    ],
    "Pharmacy": [
        "Pharmacy gave me the wrong medication and I had a bad allergic reaction.",
        "I was given the wrong dose of blood thinner, a terrifying medication error.",
        "They handed me a wrong pill bottle with expired medication inside.",
        "Double dose given at the pharmacy counter and I nearly ended up with an overdose.",
    ],
    "Cleanliness/Facilities": [
        "There was blood on the floor and a dirty needle left beside the bathroom trash.",
        "I slipped and fell on a wet floor with no warning sign and hit my head.",
        "There was visible mold in the shower and my surgical cut got an infection.",
        "Unsterilized room conditions led to a severe hospital infection after surgery.",
    ],
    "Waiting Time": [
        "Waited {hours} hours with severe pain and trouble breathing while nobody helped.",
        "Ignored while in pain during a {hours} hour ER delay, totally unsafe.",
    ],
    "Billing": [
        "Billing staff was abusive, screamed at me, and threatened me over an insurance dispute.",
        "Extremely rude clerk mocked me and cursed at my elderly parent at the billing desk.",
    ],
    "Food": [
        "Kitchen served food with peanuts despite allergy warning causing an allergic reaction.",
        "Found spoiled moldy meal and got severely sick, completely unsafe food handling.",
    ],
}

# Primary urgent departments weighted so realistic clinical safety issues dominate.
URGENT_DEPT_WEIGHTS: Dict[str, float] = {
    "Emergency": 0.20,
    "Nursing": 0.22,
    "Doctors": 0.16,
    "Pharmacy": 0.20,
    "Cleanliness/Facilities": 0.12,
    "Waiting Time": 0.04,
    "Billing": 0.03,
    "Food": 0.03,
}


def _maybe_inject_noise(text: str, rng: random.Random) -> str:
    """Randomly inject light slang and typos to mimic real survey entries."""
    out = text
    # ~18% chance to introduce 1-2 realistic typos.
    if rng.random() < 0.18:
        candidates = [
            (orig, typo)
            for orig, typo in TYPO_REPLACEMENTS
            if orig in out.lower()
        ]
        if candidates:
            orig, typo = rng.choice(candidates)
            # Case-insensitive first occurrence replacement.
            idx = out.lower().find(orig)
            if idx != -1:
                out = out[:idx] + typo + out[idx + len(orig):]

    prefix = rng.choice(SLANG_PREFIXES)
    suffix = rng.choice(SLANG_SUFFIXES)
    out = (prefix + out + suffix).strip()
    if out and rng.random() < 0.08:
        # Simulate mobile users typing entirely in lowercase.
        out = out.lower()
    return out


def _fill_slots(template: str, rng: random.Random) -> str:
    """Populate numeric and time placeholders inside a template sentence."""
    return template.format(
        hours=rng.choice(WAIT_HOURS),
        mins=rng.choice(WAIT_MINS),
        time=rng.choice(TIME_SLOTS),
    )


def _pick_weighted_dept(weights: Dict[str, float], rng: random.Random) -> str:
    depts = list(weights.keys())
    probs = list(weights.values())
    return rng.choices(depts, weights=probs, k=1)[0]


def _generate_row(
    idx: int,
    rng: random.Random,
    today: date,
    target_bucket: str,
) -> Dict[str, object]:
    """Generate one labeled synthetic feedback record.

    target_bucket is one of: "positive", "neutral", "negative", "urgent".
    Ensures label consistency: urgent records are ALWAYS negative.
    """
    selected_depts: List[str] = []
    sentences: List[str] = []

    if target_bucket == "urgent":
        sentiment = "negative"
        urgent = 1
        primary = _pick_weighted_dept(URGENT_DEPT_WEIGHTS, rng)
        selected_depts.append(primary)
        sentences.append(_fill_slots(rng.choice(URGENT_TEMPLATES[primary]), rng))

        # ~40% of urgent reviews also mention a second department for realism.
        if rng.random() < 0.40:
            other_depts = [d for d in config.DEPARTMENTS if d not in selected_depts]
            second = rng.choice(other_depts)
            selected_depts.append(second)
            if rng.random() < 0.70:
                sentences.append(
                    _fill_slots(rng.choice(NEGATIVE_NON_URGENT_TEMPLATES[second]), rng)
                )
            else:
                sentences.append(
                    _fill_slots(rng.choice(POSITIVE_TEMPLATES[second]), rng)
                )

    elif target_bucket == "negative":
        sentiment = "negative"
        urgent = 0
        primary = rng.choice(config.DEPARTMENTS)
        selected_depts.append(primary)
        sentences.append(
            _fill_slots(rng.choice(NEGATIVE_NON_URGENT_TEMPLATES[primary]), rng)
        )

        # ~42% multi-department reviews (some mixed with a positive compliment).
        if rng.random() < 0.42:
            other_depts = [d for d in config.DEPARTMENTS if d not in selected_depts]
            second = rng.choice(other_depts)
            selected_depts.append(second)
            if rng.random() < 0.65:
                sentences.append(
                    _fill_slots(rng.choice(NEGATIVE_NON_URGENT_TEMPLATES[second]), rng)
                )
            else:
                sentences.append(
                    _fill_slots(rng.choice(NEUTRAL_TEMPLATES[second]), rng)
                )

    elif target_bucket == "positive":
        sentiment = "positive"
        urgent = 0
        primary = rng.choice(config.DEPARTMENTS)
        selected_depts.append(primary)
        sentences.append(_fill_slots(rng.choice(POSITIVE_TEMPLATES[primary]), rng))

        if rng.random() < 0.40:
            other_depts = [d for d in config.DEPARTMENTS if d not in selected_depts]
            second = rng.choice(other_depts)
            selected_depts.append(second)
            if rng.random() < 0.78:
                sentences.append(
                    _fill_slots(rng.choice(POSITIVE_TEMPLATES[second]), rng)
                )
            else:
                sentences.append(
                    _fill_slots(rng.choice(NEUTRAL_TEMPLATES[second]), rng)
                )

    else:  # neutral
        sentiment = "neutral"
        urgent = 0
        primary = rng.choice(config.DEPARTMENTS)
        selected_depts.append(primary)
        sentences.append(_fill_slots(rng.choice(NEUTRAL_TEMPLATES[primary]), rng))

        if rng.random() < 0.35:
            other_depts = [d for d in config.DEPARTMENTS if d not in selected_depts]
            second = rng.choice(other_depts)
            selected_depts.append(second)
            sentences.append(_fill_slots(rng.choice(NEUTRAL_TEMPLATES[second]), rng))

    # ~30% chance to add a neutral filler sentence for realistic length variation.
    if rng.random() < 0.30:
        sentences.append(rng.choice(NEUTRAL_FILLERS))

    # Shuffle multi-sentence order occasionally so models don't rely on position.
    if len(sentences) > 1 and rng.random() < 0.45:
        rng.shuffle(sentences)

    text = _maybe_inject_noise(" ".join(sentences), rng)

    # Spread dates across the last 90 days (0 = today, 89 = 89 days ago).
    days_ago = rng.randint(0, 89)
    feedback_date = (today - timedelta(days=days_ago)).isoformat()

    row: Dict[str, object] = {
        "id": f"FB-{idx:04d}",
        "text": text,
        "source": rng.choice(config.SOURCES),
        "date": feedback_date,
        "sentiment": sentiment,
    }
    for dept in config.DEPARTMENTS:
        row[config.dept_to_col(dept)] = int(dept in selected_depts)
    row["urgent"] = urgent
    return row


def generate_dataset(samples: int = 1500, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Create a balanced synthetic dataset with ~13.5% urgent safety items."""
    rng = random.Random(seed)
    today = date.today()

    # Exact bucket counts give roughly balanced sentiments and ~13.5% urgent:
    # positive ~33%, neutral ~30%, negative ~37% (23.5% non-urgent + 13.5% urgent).
    n_urgent = round(samples * 0.135)
    n_positive = round(samples * 0.335)
    n_neutral = round(samples * 0.300)
    n_negative_non_urgent = max(0, samples - n_urgent - n_positive - n_neutral)

    buckets = (
        ["urgent"] * n_urgent
        + ["positive"] * n_positive
        + ["neutral"] * n_neutral
        + ["negative"] * n_negative_non_urgent
    )
    rng.shuffle(buckets)

    rows = [
        _generate_row(idx + 1, rng, today, bucket)
        for idx, bucket in enumerate(buckets)
    ]
    return pd.DataFrame(rows)


def print_summary(df: pd.DataFrame) -> None:
    """Print a concise beginner-friendly summary of the generated dataset."""
    total = len(df)
    print("\n=== Synthetic Dataset Summary ===")
    print(f"Total records : {total}")
    print(f"Date range    : {df['date'].min()} to {df['date'].max()}")
    print("\nSentiment distribution:")
    for sent in config.SENTIMENTS:
        cnt = int((df["sentiment"] == sent).sum())
        pct = (cnt / total * 100) if total else 0.0
        print(f"  {sent:<10} : {cnt:>4} ({pct:5.1f}%)")

    urgent_cnt = int(df["urgent"].sum())
    print(f"\nUrgent cases  : {urgent_cnt} ({urgent_cnt / total * 100:5.1f}%)")

    print("\nSource distribution:")
    for src, cnt in df["source"].value_counts().items():
        print(f"  {src:<10} : {int(cnt):>4}")

    print("\nDepartment counts (multi-label):")
    for dept in config.DEPARTMENTS:
        col = config.dept_to_col(dept)
        print(f"  {dept:<24} : {int(df[col].sum()):>4}")
    print("=" * 33 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic hospital patient feedback CSV data."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1500,
        help="Number of synthetic feedback rows to generate (default: 1500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.DEFAULT_DATA_PATH,
        help="Output CSV file path (default: data/feedback.csv).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    df = generate_dataset(samples=args.samples, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")

    logger.info("Saved %d synthetic feedback rows to %s", len(df), args.output)
    print_summary(df)


if __name__ == "__main__":
    main()
