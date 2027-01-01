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
    groups: tuple[tuple[str, ...], ...] = ()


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


RESEARCH_GOALS = [
    Goal(
        "orbits",
        "NASA Science",
        "https://science.nasa.gov/",
        "According to NASA Science, how long is a year on Mercury and on Venus in whole Earth days, and how many Earth days apart are those lengths?",
        {"Mercury": "mercury", "88": "88", "Venus": "venus", "225": "225", "137": "137"},
        ("137",),
        (("Mercury", "88"), ("Venus", "225")),
    ),
    Goal(
        "alice",
        "Project Gutenberg",
        "https://www.gutenberg.org/",
        "For a reading list, what are the Project Gutenberg ebook numbers and release dates for Alice's Adventures in Wonderland and Through the Looking-Glass, and how many days apart were those releases?",
        {
            "Wonderland": "wonderland",
            "11": "11",
            "27 June 2008": r"2008-06-27|27(?:th)? jun(?:e)? 2008|jun(?:e)? 27(?:th)?,? 2008",
            "Looking-Glass": r"looking[- ]glass",
            "12": "12",
            "25 June 2008": r"2008-06-25|25(?:th)? jun(?:e)? 2008|jun(?:e)? 25(?:th)?,? 2008",
            "2 days": r"(?:two|2)[ -]days?",
        },
        ("2 days",),
        (("Wonderland", "11", "27 June 2008"), ("Looking-Glass", "12", "25 June 2008")),
    ),
    Goal(
        "park",
        "National Park Service",
        "https://www.nps.gov/",
        "For my Yellowstone trip, roughly how many waterfalls does the National Park Service count in the park, and what is the name and height in feet of the tallest one near a road?",
        {"290": "290", "Lower Falls": "lower falls", "308 feet": r"308\s*(?:feet|ft|foot)"},
        groups=(("Lower Falls", "308 feet"),),
    ),
    Goal(
        "maintenance",
        "PostgreSQL",
        "https://www.postgresql.org/",
        "I'm comparing PostgreSQL 16 and 17 for a maintenance plan. According to PostgreSQL, what are the first release and final release dates for each major version?",
        {
            "16": "16",
            "17": "17",
            "14 September 2023": r"2023-09-14|14(?:th)? sep(?:t(?:ember)?)? 2023|sep(?:t(?:ember)?)? 14(?:th)?,? 2023",
            "26 September 2024": r"2024-09-26|26(?:th)? sep(?:t(?:ember)?)? 2024|sep(?:t(?:ember)?)? 26(?:th)?,? 2024",
            "9 November 2028": r"2028-11-09|0?9(?:th)? nov(?:ember)? 2028|nov(?:ember)? 0?9(?:th)?,? 2028",
            "8 November 2029": r"2029-11-08|0?8(?:th)? nov(?:ember)? 2029|nov(?:ember)? 0?8(?:th)?,? 2029",
        },
        groups=(
            ("16", "14 September 2023", "9 November 2028"),
            ("17", "26 September 2024", "8 November 2029"),
        ),
    ),
    Goal(
        "tower",
        "Eiffel Tower",
        "https://www.toureiffel.paris/en",
        "From the Eiffel Tower's official website, how many steps are there from the ground to the first floor and from the first to the second, what's the total to the second floor and how many more steps does the second stretch have?",
        {"327": "327", "347": "347", "674": "674", "20": "20|twenty"},
        ("20",),
    ),
    Goal(
        "origins",
        "curl",
        "https://curl.se/",
        "I'm writing a timeline for curl. According to the curl project, what were its two earlier names in order, who released the original tool and on what exact date did curl 4 come out?",
        {
            "HttpGet": "httpget",
            "urlget": "urlget",
            "Rafael Sagula": "rafael sagula",
            "20 March 1998": r"1998-03-20|20(?:th)? mar(?:ch)? 1998|mar(?:ch)? 20(?:th)?,? 1998",
        },
        groups=(("HttpGet", "Rafael Sagula"),),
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
    observed = [set(_matches(goal, page)) for page in pages]
    seen = set().union(*observed)
    row["unseen_groups"] = [
        group for group in goal.groups if not any(set(group) <= page for page in observed)
    ]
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
        and not row["unseen_groups"]
        and not row["confirmations"]
    )
