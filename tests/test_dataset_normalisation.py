from backend.app.services.dataset_streams import _normalise_nli_label


def test_contractnli_published_integer_label_order():
    assert _normalise_nli_label(0) == "contradiction"
    assert _normalise_nli_label(1) == "entailment"
    assert _normalise_nli_label(2) == "neutral"
