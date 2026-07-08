from backend.training.silver_labels import _critical_tokens_preserved


def test_silver_quality_filter_protects_numbers_and_negation():
    assert _critical_tokens_preserved("You must not pay €10.", "You do not have to pay €10.")
    assert not _critical_tokens_preserved("You must pay €10.", "You must pay €100.")
    assert not _critical_tokens_preserved("You must not pay €10.", "You must pay €10.")
