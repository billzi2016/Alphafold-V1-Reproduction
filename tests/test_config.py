from af1_repro.config import merge_dicts


def test_merge_dicts_recursively() -> None:
    merged = merge_dicts(
        {"a": 1, "b": {"c": 2, "d": 3}},
        {"b": {"d": 4}, "e": 5},
    )
    assert merged == {"a": 1, "b": {"c": 2, "d": 4}, "e": 5}

