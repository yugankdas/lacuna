"""Formal capability state transitions."""
VALID_TRANSITIONS = {
    "proposed": {"experimental", "rejected"},
    "experimental": {"validated", "rejected"},
    "validated": {"awaiting_approval", "rejected"},
    "awaiting_approval": {"active", "rejected", "disabled"},
    "active": {"disabled", "deprecated"},
    "disabled": {"active", "deprecated"},
    "deprecated": set(),
    "rejected": set(),
}


def transition(state: str, target: str) -> str:
    if target not in VALID_TRANSITIONS.get(state, set()):
        raise ValueError(f"Invalid capability transition: {state} -> {target}")
    return target
