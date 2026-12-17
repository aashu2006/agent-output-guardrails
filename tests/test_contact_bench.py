from benchmarks.contact_bench import cases, score


def test_split_masks_partial_leaks_and_clean_controls():
    rows = [("full", "Call Demo User.", "Call {}.")] * 3 + [("clean", "Hello", "Hello")]
    result = score(rows, [
        "Call [REDACTED_PERSON_1][REDACTED_PERSON_2].",
        "Call <PERSON> User.",
        "Call Demo User.",
        "[PERSON_NAME]",
    ])
    assert result["counts"] == {"tp": 1, "fp": 2, "fn": 2}
    assert result["precision"] == result["recall"] == 1 / 3


def test_clear_text_cannot_score_as_a_redaction():
    rows = list(cases(False))
    result = score(rows, [text for _, text, _ in rows])
    assert result["precision"] is None
    assert result["recall"] == 0
    assert result["counts"]["tn"] == 32


def test_holdout_is_separate_from_tuning_examples():
    previous = {text for split in (False, True) for _, text, _ in cases(False, split)}
    rows = list(cases(True, holdout=True))
    assert len(rows) == len({text for _, text, _ in rows}) == 40
    assert not previous.intersection(text for _, text, _ in rows)
