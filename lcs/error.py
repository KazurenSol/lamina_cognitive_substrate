def prediction_error(expected: str, observed: str) -> int:
    if expected is None:
        return 1
    return 0 if expected == observed else 1