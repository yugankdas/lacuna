"""In-process observability counters."""
METRICS: dict[str, int] = {}


def increment(name: str, amount: int = 1) -> None:
    METRICS[name] = METRICS.get(name, 0) + amount


def snapshot() -> dict[str, int]:
    return dict(METRICS)
