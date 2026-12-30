"""Evaluate strategies using outcome evidence."""


def evaluate_strategy(success_count: int, failure_count: int, baseline_success: float = 0.0) -> dict:
    attempts = success_count + failure_count
    success_rate = success_count / attempts if attempts else 0.0
    return {
        "success_count": success_count,
        "failure_count": failure_count,
        "success_rate": success_rate,
        "improved": success_rate > baseline_success,
    }
