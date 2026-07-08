from backend.evaluation.flb_builder import _balanced_quotas


def test_flb_size_represents_unique_clauses_across_all_six_classes():
    labels = [
        "Auto-Renewal",
        "Hidden Fee",
        "Liability Waiver",
        "Data Sharing",
        "Penalty Clause",
        "Safe",
    ]
    quotas = _balanced_quotas(labels, 500)
    assert sum(quotas.values()) == 500
    assert set(quotas) == set(labels)
    assert max(quotas.values()) - min(quotas.values()) <= 1
