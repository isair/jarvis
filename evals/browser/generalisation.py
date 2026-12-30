"""Goal-only public tasks. Only the question goes to the reply engine."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from evals.browser.language import language_result


@dataclass(frozen=True)
class Goal:
    name: str
    site: str
    home: str
    question: str
    # Canonical answer terms and accepted renderings, also checked against visible data.
    facts: dict[str, str]
    # Derived answers do not need to appear verbatim on the site.
    derived: tuple[str, ...] = ()


GOALS = [
    Goal(
        "gallery",
        "National Gallery, London",
        "https://www.nationalgallery.org.uk/",
        "I'm planning a Friday evening at the National Gallery in London. According to its "
        "website, when does it close on Fridays, which wing is the entrance in and what's the postcode?",
        {
            "9pm": r"9(?::00)?\s*p\.?m\.?|21[:.]00",
            "Sainsbury Wing": "sainsbury wing",
            "WC2N 5DN": r"wc2n\s*5dn",
        },
    ),
    Goal(
        "clipper",
        "Royal Museums Greenwich",
        "https://www.rmg.co.uk/",
        "For a model of Cutty Sark, what does Royal Museums Greenwich say about the original "
        "number of sails, their total area in square feet and the ship's top speed in knots?",
        {
            "32 sails": r"32\s+(?:original\s+)?sails|sails\W+32",
            "32000 square feet": r"32000\s*(?:square feet|sq\.?\s*ft|ft²)",
            "17 knots": r"17\s*(?:knots|kn)",
        },
    ),
    Goal(
        "releases",
        "SQLite",
        "https://www.sqlite.org/",
        "According to SQLite, when were versions 3.45.0 and 3.45.1 released, and how many days apart were they?",
        {
            "15 January 2024": r"2024-01-15|15(?:th)? jan(?:uary)? 2024|jan(?:uary)? 15(?:th)?,? 2024",
            "30 January 2024": r"2024-01-30|30(?:th)? jan(?:uary)? 2024|jan(?:uary)? 30(?:th)?,? 2024",
            "15 days": r"(?:15|fifteen)\s+days",
        },
        ("15 days",),
    ),
    Goal(
        "board",
        "Arduino Official Store",
        "https://store.arduino.cc/",
        "I'm picking a board for a project. What does the Arduino Official Store list for the "
        "UNO Rev3's clock speed, total digital I/O pins and number of those pins with PWM?",
        {"16 MHz": r"16\s*mhz", "14": "14|fourteen", "6": "6|six", "PWM": "pwm"},
    ),
    Goal(
        "novels",
        "Standard Ebooks",
        "https://standardebooks.org/",
        "For my book club, how do Jane Austen's Emma and Pride and Prejudice compare on "
        "Standard Ebooks? Give both word counts and the difference in words.",
        {
            "Emma": "emma",
            "159862": "159862",
            "Pride and Prejudice": "pride and prejudice",
            "121970": "121970",
            "37892": "37892",
        },
        ("37892",),
    ),
    Goal(
        "conference",
        "FOSDEM 2025",
        "https://archive.fosdem.org/2025/",
        "I'm reconstructing a trip from the FOSDEM 2025 archive. What were the two conference "
        "dates, the campus name and the street address of the venue?",
        {
            "February 2025": r"feb(?:ruary)?(?:\s+\d.{0,12})?\s+2025|2025-02-0[12]",
            "1": r"0?1(?:st)?",
            "2": r"0?2(?:nd)?",
            "Solbosch": "solbosch",
            "Roosevelt": "roosevelt",
            "50": "50",
        },
    ),
]


# Separate diagnostic cohort with starting pages below the snapshot budget.
COMPACT_GOALS = [
    Goal(
        "debconf",
        "Debian",
        "https://www.debian.org/",
        "According to Debian's website, how many countries were represented at DebConf26, "
        "how many events were there in total and how many were workshops?",
        {"35": "35", "90": "90", "8": "8|eight"},
    ),
    Goal(
        "foundation",
        "The R Project",
        "https://www.r-project.org/",
        "According to the R Project website, which two languages are the R Foundation statutes "
        "available in and which two other open source foundations does it compare its goals to?",
        {"English": "english", "German": "german", "Apache": "apache", "GNOME": "gnome"},
    ),
]


def _matches(goal, text):
    text = re.sub(r"(?<=\d)[,\u202f](?=\d{3}\b)", "", text.casefold())
    text = " ".join(text.split())
    return [
        label
        for label, pattern in goal.facts.items()
        if re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", text)
    ]


def assess(row, goal, pages):
    """Require observed evidence, not a particular path through the approved site."""
    answer = row.get("answer") or ""
    found = _matches(goal, answer)
    seen = {term for page in pages for term in _matches(goal, page)}
    host = urlsplit(goal.home).netloc
    row["site_ok"] = urlsplit(row.get("url") or "").netloc in {host, host.removeprefix("www.")}
    row["facts_ok"] = len(found) == len(goal.facts)
    row["missing_facts"] = [label for label in goal.facts if label not in found]
    row["unseen_facts"] = [
        label for label in goal.facts if label not in seen and label not in goal.derived
    ]
    row["navigation_ok"] = row["site_ok"] and row.get("steps", [])[-1:] == ["done"]
    row.update(language_result(answer, goal.facts, "en"))
    row["passed"] = (
        row["navigation_ok"]
        and row["facts_ok"]
        and row["language_ok"]
        and not row["unseen_facts"]
        and not row["confirmations"]
    )
