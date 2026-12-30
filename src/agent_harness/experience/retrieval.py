"""Relevant experience retrieval."""
from agent_harness.experience.recorder import EXPERIENCES


def retrieve_experiences(objective: str, limit: int = 5):
    words = set(objective.lower().split())
    ranked = []
    for experience in EXPERIENCES:
        overlap = len(words.intersection(set(experience.objective.lower().split())))
        ranked.append((overlap, experience))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [experience for _, experience in ranked[:limit] if experience]
