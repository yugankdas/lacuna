"""Structured, secret-free logging helpers."""
import json
from datetime import datetime, timezone


def structured_event(event_type: str, **data) -> str:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "data": data,
    }
    return json.dumps(payload, ensure_ascii=False)
