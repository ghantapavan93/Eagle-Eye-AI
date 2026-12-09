"""Threat taxonomy and the keyword engine that reads model summaries.

Fixes three failure classes of the hackathon filter (plain substring checks
over 10 words):

* **Negation** - "No overt criminal activity is visible" was flagged because
  it contains "criminal". Hits inside a negated clause are now discarded.
* **Morphology** - "snatch" was never in the list, and "snatched"/"snatching"
  would not have matched it anyway. Terms now match their inflections.
* **Substrings** - "gun" matched inside "begun". Matching is on word
  boundaries.

Hedged hits ("appears to", "possibly") still count, at reduced weight.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# Category -> (severity 0-100, terms). Multi-word terms are matched as phrases.
TAXONOMY: dict[str, tuple[float, list[str]]] = {
    "weapon": (90, ["gun", "guns", "handgun", "pistol", "rifle", "firearm", "gunshot", "gunfire", "shooting", "shoot", "shot fired",
                    "knife", "blade", "machete", "weapon", "armed", "stab", "brandish", "point a gun", "aiming"]),
    "kidnapping": (85, ["kidnap", "abduct", "forced into", "forcibly", "dragged into", "pulled into", "carried away", "restrain", "bundled into"]),
    "assault": (80, ["assault", "attack", "punch", "kick", "beat", "beating", "fight", "fighting", "struggle", "shove", "choke",
                     "strangle", "tackle", "brawl", "violence", "violent", "hit", "strike", "slap", "wrestle", "altercation", "scuffle"]),
    "robbery_theft": (75, ["rob", "robbery", "steal", "stole", "stolen", "theft", "thief", "snatch", "grab", "mug", "mugging",
                           "pickpocket", "shoplift", "burglar", "burglary", "loot", "chain snatching", "purse snatching"]),
    "vehicle_crime": (65, ["carjack", "break into", "breaking into", "hotwire", "vehicle theft", "car theft", "smash the window"]),
    "medical_down": (70, ["unconscious", "lying on the ground", "lying on the floor", "collapsed", "collapse", "fallen", "injured",
                          "bleeding", "motionless", "on the ground", "to the ground", "knocked down", "pushed down", "fall", "fell", "falls"]),
    "fleeing": (50, ["flee", "fled", "fleeing", "run away", "running away", "runs away", "escape", "chase", "chasing", "sprint"]),
    "suspicious": (40, ["suspicious", "loiter", "conceal", "lurk", "trespass", "foul play", "suspect", "masked", "hooded figure",
                       "crime", "criminal"]),
}

NEGATORS = re.compile(
    r"\b(no|not|none|nor|never|neither|absence of|lack of|lacks|nothing|cannot|can't|isn't|aren't|wasn't|weren't|doesn't|don't|didn't)\b|n't\b",
    re.I,
)
# "without" negates only what follows it closely: "without a weapon" is a
# negation, but in "a man without a shirt punches" it does not reach "punches".
NEAR_NEGATOR = re.compile(r"\bwithout\b", re.I)
NEAR_NEGATION_WORDS = 2
HEDGES = re.compile(r"\b(may|might|possibly|possible|potential|potentially|appears?|seems?|could|likely|perhaps|unclear)\b", re.I)
# Clause boundaries limit how far a negation reaches back.
CLAUSE_SPLIT = re.compile(r"[.;:!?\n]|,\s*(?:but|however|while|although)\b|\bbut\b|\bhowever\b")
HEDGE_FACTOR = 0.6
NEGATION_WINDOW_WORDS = 6


@dataclass
class KeywordHit:
    category: str
    term: str
    text: str  # the clause the term was found in
    negated: bool
    hedged: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ThreatAssessment:
    score: float  # 0-100
    categories: dict[str, float] = field(default_factory=dict)  # category -> weighted score
    hits: list[KeywordHit] = field(default_factory=list)

    @property
    def top_category(self) -> str | None:
        return max(self.categories, key=self.categories.get) if self.categories else None

    @property
    def negated_hits(self) -> list[KeywordHit]:
        return [h for h in self.hits if h.negated]

    def to_dict(self) -> dict:
        return {"score": self.score, "categories": self.categories, "top_category": self.top_category,
                "hits": [h.to_dict() for h in self.hits]}


def _term_pattern(term: str) -> re.Pattern:
    words = term.split()
    last = re.escape(words[-1])
    # Inflections, including a doubled final consonant (rob -> robbed, stab -> stabbing).
    suffix = rf"(?:{re.escape(words[-1][-1])})?(?:s|es|ed|d|ing|er|ers|ery)?" if len(words[-1]) >= 3 else ""
    body = r"\s+".join(re.escape(w) for w in words[:-1])
    phrase = (body + r"\s+" if body else "") + last + suffix
    return re.compile(rf"\b{phrase}\b", re.I)


_PATTERNS: list[tuple[str, str, re.Pattern]] = [
    (category, term, _term_pattern(term)) for category, (_, terms) in TAXONOMY.items() for term in terms
]


# Words that may sit between the last list comma and a negated list item
# ("no grabbing, pushing, or being pulled").
LIST_JOINERS = {"or", "and", "nor", "being", "getting"}
LIST_ITEM_MAX_WORDS = 2


def _is_negated(clause: str, start: int) -> bool:
    """A term is negated when a negator governs it.

    Scope runs up to NEGATION_WINDOW_WORDS words. A comma ends the scope
    ("no one stopped him, he punched") unless what follows the comma is
    a list of short items ("no grabbing, pushing, falling").
    """
    prefix = clause[:start]
    if NEAR_NEGATOR.search(" ".join(prefix.split()[-NEAR_NEGATION_WORDS:])):
        return True
    negators = list(NEGATORS.finditer(prefix))
    if not negators:
        return False
    scope = prefix[negators[-1].end():].split(",")
    head, rest = scope[0], scope[1:]
    if len(head.split()) > NEGATION_WINDOW_WORDS:
        return False
    if not rest:
        return True
    *items, tail = rest

    def content(words: str) -> list[str]:
        return [w for w in words.split() if w.lower() not in LIST_JOINERS]

    return all(len(content(item)) <= LIST_ITEM_MAX_WORDS for item in items) and not content(tail)


def assess(text: str | None) -> ThreatAssessment:
    """Score free text against the taxonomy. Pure and deterministic."""
    if not text:
        return ThreatAssessment(score=0.0)
    hits: list[KeywordHit] = []
    for clause in (c.strip() for c in CLAUSE_SPLIT.split(text)):
        if not clause:
            continue
        hedged = bool(HEDGES.search(clause))
        seen_spans: list[tuple[int, int]] = []
        for category, term, pattern in _PATTERNS:
            for match in pattern.finditer(clause):
                span = match.span()
                # A longer phrase already matched here ("chain snatching" before "snatch").
                if any(s <= span[0] and span[1] <= e for s, e in seen_spans):
                    continue
                seen_spans.append(span)
                hits.append(KeywordHit(category, term, clause, _is_negated(clause, span[0]), hedged))

    categories: dict[str, float] = {}
    for hit in hits:
        if hit.negated:
            continue
        severity = TAXONOMY[hit.category][0] * (HEDGE_FACTOR if hit.hedged else 1.0)
        categories[hit.category] = max(categories.get(hit.category, 0.0), severity)

    # Corroborating categories add a little; the strongest category dominates.
    ordered = sorted(categories.values(), reverse=True)
    score = ordered[0] + sum(v * 0.1 for v in ordered[1:]) if ordered else 0.0
    return ThreatAssessment(score=round(min(score, 100.0), 1), categories={k: round(v, 1) for k, v in categories.items()}, hits=hits)


LEGACY_KEYWORDS = ["crime", "criminal", "weapon", "gun", "robbery", "assault", "shooting", "murder", "violence", "suspect"]


def legacy_check_crime(summary: str) -> bool:
    """The hackathon filter, kept verbatim for side-by-side comparison."""
    crime_keywords = LEGACY_KEYWORDS
    summary_lower = summary.lower()
    return any(keyword in summary_lower for keyword in crime_keywords)


def legacy_flag_is_negation_only(summary: str) -> bool:
    """True when the old filter fires, but only on keywords inside negated clauses.

    These are the old filter's certain false positives: "No overt criminal
    activity is visible" flagged because it contains "criminal".
    """
    found = False
    for clause in CLAUSE_SPLIT.split(summary):
        lower = clause.lower()
        for keyword in LEGACY_KEYWORDS:
            start = lower.find(keyword)
            while start != -1:
                found = True
                if not _is_negated(clause, start):
                    return False
                start = lower.find(keyword, start + 1)
    return found
