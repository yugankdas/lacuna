"""Searchable in-memory capability registry."""
from agent_harness.capabilities.models import Capability, CapabilityState

CAPABILITY_REGISTRY: dict[str, Capability] = {}


def register_capability(capability: Capability) -> Capability:
    existing = CAPABILITY_REGISTRY.get(capability.capability_id)
    if existing is not None:
        raise ValueError("Capability ID already registered")
    CAPABILITY_REGISTRY[capability.capability_id] = capability
    return capability


def get_capability(capability_id: str) -> Capability | None:
    return CAPABILITY_REGISTRY.get(capability_id)


def find_capabilities(query: str = "", state: CapabilityState | None = None) -> list[Capability]:
    needle = query.lower()
    return [
        item for item in CAPABILITY_REGISTRY.values()
        if (not needle or needle in item.name.lower() or needle in item.description.lower())
        and (state is None or item.state == state or item.state.value == state)
    ]


def activate_capability(capability_id: str) -> Capability:
    capability = get_capability(capability_id)
    if capability is None:
        raise ValueError("Unknown capability")
    capability.state = CapabilityState.ACTIVE
    return capability


def disable_capability(capability_id: str) -> Capability:
    capability = get_capability(capability_id)
    if capability is None:
        raise ValueError("Unknown capability")
    capability.state = CapabilityState.DISABLED
    return capability
