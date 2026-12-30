"""Capability version bookkeeping."""
from dataclasses import dataclass


@dataclass
class CapabilityVersion:
    capability_id: str
    version: int
    implementation: str
    metrics: dict
    state: str = "experimental"
