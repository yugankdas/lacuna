"""Experience recording."""
import sqlite3
from agent_harness.experience.models import Experience

EXPERIENCES: list[Experience] = []


def record_experience(experience: Experience) -> Experience:
    EXPERIENCES.append(experience)
    try:
        from agent_harness.storage.repositories import insert_experience
        insert_experience(experience)
    except sqlite3.Error as exc:
        print(f"[database-error] Could not save experience: {exc}")
    return experience
