"""Layer 1 (code assertions), the judge-output parser and layer 3 (reference overlap)."""
import pytest
from evaluators import TAG_VOCABULARY, _parse_judge_response, _verdict_to_score, code_assertions, reference_match

SRC = "雨の中、ずぶ濡れになった天使と出会うまでは。"


def test_clean_translation_passes():
    r = code_assertions("Until I met the angel, soaked in the rain.", SRC)
    assert r["score"] == 1.0 and r["failures"] == []


@pytest.mark.parametrize(
    "prediction,flag",
    [
        ("", "empty"),
        ("天使と出会う", "contains_cjk"),
        ("12345 !!!", "no_english_letters"),
        ("none", "refusal"),
        ("word " * 200, "excessive_length"),
    ],
)
def test_each_failure_mode_is_flagged(prediction, flag):
    r = code_assertions(prediction, SRC)
    assert r["score"] == 0.0
    assert flag in r["failures"]


def test_source_echo_is_flagged():
    assert "source_echo" in code_assertions("hello there", "hello there")["failures"]


def test_judge_json_is_recovered_from_fenced_chatty_output():
    raw = 'Sure!\n```json\n{"critique": "Accurate but stiff.", "accuracy": 5, "fluency": 3, "faithfulness": 4, "completeness": 9, "tags": ["awkward_phrasing", "made_up_tag"]}\n```'
    v = _parse_judge_response(raw)
    assert v is not None
    assert (v.accuracy, v.fluency, v.faithfulness, v.completeness) == (5, 3, 4, 5)  # 9 is clamped to 5
    assert all(t in TAG_VOCABULARY for t in v.tags)  # unknown tags are dropped
    assert v.critique == "Accurate but stiff."


def test_unparseable_judge_output_returns_none():
    assert _parse_judge_response("no json here") is None
    assert _parse_judge_response("") is None


def test_verdict_score_is_normalised():
    perfect = _parse_judge_response('{"accuracy":5,"fluency":5,"faithfulness":5,"completeness":5}')
    worst = _parse_judge_response('{"accuracy":1,"fluency":1,"faithfulness":1,"completeness":1}')
    assert _verdict_to_score(perfect) == 1.0
    assert _verdict_to_score(worst) == 0.0


def test_reference_overlap_is_token_jaccard():
    r = reference_match("the angel in the rain", "an angel in the rain")
    # prediction tokens {the, angel, in, rain}; reference {an, angel, in, the, rain} -> 4 shared / 5 total
    assert r["score"] == pytest.approx(0.8)
    assert reference_match("anything", None) is None
    assert reference_match("", "gold")["score"] == 0.0
