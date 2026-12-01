
import pytest
from nyaya_core import classify, clean, validate_complaint


def test_clean_keeps_hindi_and_normalizes_spaces():
    assert clean("  पानी   नहीं आ रहा!! ") == "पानी नहीं आ रहा"


@pytest.mark.parametrize("text,expected", [
    ("No water supply in ward 5", "Water Supply"),
    ("सड़क में गड्ढे हैं", "Road & Transport"),
    ("बिजली नहीं आ रही", "Electricity"),
    ("नाली जाम है और कचरा जमा है", "Sanitation"),
    ("खुला मैनहोल सड़क पर है", "Public Safety"),
])
def test_classifier_recognizes_examples(text, expected):
    category, indicator, scores, note = classify(text)
    assert category == expected
    assert 0 <= indicator <= 100
    assert isinstance(scores, dict)
    assert note


def test_unknown_text_requires_manual_review():
    category, indicator, _, note = classify(
        "A community event is planned next week"
    )
    assert category == "Other"
    assert indicator == 0
    assert "Manual review" in note


def test_validation_accepts_normal_complaint():
    assert validate_complaint(
        "Water issue",
        "No water since morning",
        "5",
        "Shanti Nagar"
    ) == []


def test_validation_rejects_empty_fields():
    errors = validate_complaint("", "Description", "5", "Locality")
    assert any("title" in error.lower() for error in errors)


def test_validation_rejects_overlong_description():
    errors = validate_complaint("Title", "x" * 2001, "5", "Locality")
    assert any("2000" in error for error in errors)
