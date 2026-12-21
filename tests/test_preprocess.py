from pathlib import Path

import pytest

from vbjudge.extract import extract_from_files
from vbjudge.preprocess import clean_text, mask_pii, preprocess_calls

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_clean_text_removes_fillers_noise_and_stutter():
    text, _ = clean_text("hi um I I want to [inaudible] cancel uh my policy")
    assert text == "Hi I want to cancel my policy."


def test_clean_text_marks_questions():
    assert clean_text("can I switch to yearly payment")[0].endswith("?")
    assert clean_text("I want to speak to a person")[0].endswith(".")


@pytest.mark.parametrize(
    "raw, kind",
    [
        ("my policy number is LP-482913", "POLICY_NO"),
        ("status of claim C-204471", "CLAIM_NO"),
        ("call me on 0176 555 0142", "PHONE"),
        ("write to max.muster@example.com", "EMAIL"),
        ("my iban is DE89 3704 0044 0532 0130 00", "IBAN"),
    ],
)
def test_pii_is_masked(raw, kind):
    masked, kinds = mask_pii(raw)
    assert kinds == [kind]
    assert f"<{kind}>" in masked
    assert not any(ch.isdigit() for ch in masked)


def test_text_without_personal_data_is_unchanged():
    assert mask_pii("I want to cancel my policy") == ("I want to cancel my policy", [])


def test_preprocess_calls_on_the_dataset():
    calls = preprocess_calls(extract_from_files(RAW))
    assert len(calls) == 60
    assert sum(bool(c["pii_masked"]) for c in calls) == 3          # policy no., claim no., phone
    assert all(len(c["clean_turns"]) == len(c["turns"]) for c in calls)
    assert not any("[inaudible]" in c["clean_text"] for c in calls)