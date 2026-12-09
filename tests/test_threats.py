"""Keyword engine: the failure classes of the hackathon filter, each with a control."""

import pytest

from eagleeye.threats import assess, legacy_check_crime


# --- Negation: a hit inside a negated clause must not count --------------
@pytest.mark.parametrize("text", [
    "No overt criminal activity is visible.",
    "There is no weapon in view.",
    "The man does not appear to attack anyone.",
    "Nothing suggests a robbery.",
    "He walks past without a knife.",
    "No signs of a struggle.",
])
def test_negated_mentions_do_not_score(text):
    assert assess(text).score == 0


def test_legacy_filter_flags_negated_text():
    # Documents the hackathon bug this module fixes.
    assert legacy_check_crime("No overt criminal activity is visible.")


@pytest.mark.parametrize("text, category", [
    ("A man with a knife threatens a woman.", "weapon"),
    ("He punches the other man twice.", "assault"),
    ("The suspect snatched a gold chain from her neck.", "robbery_theft"),
    ("A woman is forced into a van.", "kidnapping"),
    ("A person is lying on the ground, motionless.", "medical_down"),
])
def test_positive_controls(text, category):
    assert category in assess(text).categories


# --- Negation must not leak across clauses or far away -------------------
def test_negation_scope_stops_at_clause_boundary():
    result = assess("No one else is around, but a man punches the cashier.")
    assert "assault" in result.categories


def test_without_only_negates_what_follows_closely():
    assert "assault" in assess("A man without a shirt punches another man.").categories


# --- Morphology -------------------------------------------------------------
@pytest.mark.parametrize("word", ["snatches", "snatched", "snatching", "robbed", "robbing", "robber", "stabbed", "grabbing", "kidnapped"])
def test_inflections_match(word):
    assert assess(f"A man {word} the victim.").score > 0


# --- Substrings -------------------------------------------------------------
@pytest.mark.parametrize("text", ["The meeting has begun.", "A man in a burgundy shirt waits.", "She carries a shotglass? no, a mug of tea"])
def test_no_substring_false_positives(text):
    result = assess(text)
    assert "weapon" not in result.categories


def test_hedged_hits_score_lower_than_certain_ones():
    certain = assess("A man attacks a woman.").score
    hedged = assess("A man appears to attack a woman.").score
    assert 0 < hedged < certain


def test_strongest_category_dominates_and_score_is_capped():
    result = assess("Armed robbery: a man with a gun beats and kidnaps a victim, then flees.")
    assert result.top_category == "weapon"
    assert result.score <= 100


def test_empty_text():
    assert assess("").score == 0 and assess(None).score == 0


def test_legacy_negation_only_detector():
    from eagleeye.threats import legacy_flag_is_negation_only
    assert legacy_flag_is_negation_only("No overt criminal activity is visible.")
    assert not legacy_flag_is_negation_only("No one helps. A man fires a gun.")
    assert not legacy_flag_is_negation_only("Two people talk on a bench.")


def test_negation_carries_through_an_enumeration():
    text = ("No aggressive actions such as grabbing, pushing, falling, running off, or being pulled are observed. "
            "No individuals are shown grabbing, pushing, falling, running off, or being pulled.")
    result = assess(text)
    assert result.score == 0 and not result.categories


def test_comma_after_negation_does_not_negate_a_new_clause():
    result = assess("No one stopped him, he punched the man and he fell")
    assert "assault" in result.categories
