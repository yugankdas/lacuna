"""Compare capability versions using explicit metrics."""


def is_improvement(candidate: dict, incumbent: dict) -> bool:
    candidate_success = float(candidate.get("success_rate", 0.0))
    incumbent_success = float(incumbent.get("success_rate", 0.0))
    if candidate_success != incumbent_success:
        return candidate_success > incumbent_success
    candidate_latency = float(candidate.get("duration_ms", float("inf")))
    incumbent_latency = float(incumbent.get("duration_ms", float("inf")))
    return candidate_latency < incumbent_latency
