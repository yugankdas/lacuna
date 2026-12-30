"""Host-owned integration oracles for coordinated invention batches."""
from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class TrustedIntegrationOracle:
    oracle_id: str
    requirements: tuple[str, ...]
    test_source: str
    description: str

    @property
    def source_sha256(self) -> str:
        return hashlib.sha256(self.test_source.encode("utf-8")).hexdigest()


_ORACLES: dict[tuple[str, ...], TrustedIntegrationOracle] = {}


def register_trusted_integration_oracle(
    oracle: TrustedIntegrationOracle,
) -> None:
    if not oracle.oracle_id.strip() or not oracle.description.strip():
        raise ValueError("Trusted integration oracles require an ID and description.")
    if not oracle.requirements or not oracle.test_source.strip():
        raise ValueError("Trusted integration oracles require requirements and tests.")
    key = tuple(sorted(set(oracle.requirements)))
    if len(key) != len(oracle.requirements):
        raise ValueError("Integration oracle requirements must be unique.")
    if key in _ORACLES:
        raise ValueError(f"An integration oracle is already registered for {key!r}.")
    _ORACLES[key] = oracle


def find_trusted_integration_oracle(
    requirements: list[str],
) -> TrustedIntegrationOracle | None:
    return _ORACLES.get(tuple(sorted(set(requirements))))


def clear_trusted_integration_oracles() -> None:
    _ORACLES.clear()
