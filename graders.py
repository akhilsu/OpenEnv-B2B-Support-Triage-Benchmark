from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

from models import GraderResult

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "tasks.json"
EPSILON = 0.001


def load_task_fixtures() -> Dict[str, Dict[str, Any]]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _normalized_weighted_score(criteria: Dict[str, float], weights: Dict[str, float]) -> float:
    total_weight = sum(weights.values())
    if total_weight <= 0:
        return 0.0

    weighted_sum = 0.0
    for key, weight in weights.items():
        value = criteria.get(key, 0.0)
        bounded = min(max(value, 0.0), 1.0)
        weighted_sum += bounded * weight

    return min(max(weighted_sum / total_weight, 0.0), 1.0)


def _open_interval_score(score: float) -> float:
    """Clamp score into the strict open interval (0, 1)."""
    return min(max(score, EPSILON), 1.0 - EPSILON)


def _text_requirements_fraction(reply_text: str, required_phrases: list[str]) -> float:
    if not required_phrases:
        return 1.0

    text = (reply_text or "").lower()
    matched = sum(1 for phrase in required_phrases if phrase.lower() in text)
    return matched / len(required_phrases)


def _grade_easy(expected: Dict[str, Any], decisions: Dict[str, Any]) -> GraderResult:
    criteria = {
        "category": 1.0 if decisions.get("category") == expected.get("category") else 0.0,
        "priority": 1.0 if decisions.get("priority") == expected.get("priority") else 0.0,
    }
    weights = {"category": 0.6, "priority": 0.4}
    score = _open_interval_score(_normalized_weighted_score(criteria, weights))
    return GraderResult(score=round(score, 6), criteria=criteria)


def _grade_medium(expected: Dict[str, Any], decisions: Dict[str, Any]) -> GraderResult:
    criteria = {
        "category": 1.0 if decisions.get("category") == expected.get("category") else 0.0,
        "priority": 1.0 if decisions.get("priority") == expected.get("priority") else 0.0,
        "route_queue": 1.0 if decisions.get("route_queue") == expected.get("route_queue") else 0.0,
        "sla_minutes": 1.0 if decisions.get("sla_minutes") == expected.get("sla_minutes") else 0.0,
    }
    weights = {
        "category": 0.35,
        "priority": 0.25,
        "route_queue": 0.25,
        "sla_minutes": 0.15,
    }
    score = _open_interval_score(_normalized_weighted_score(criteria, weights))
    return GraderResult(score=round(score, 6), criteria=criteria)


def _grade_hard(expected: Dict[str, Any], decisions: Dict[str, Any]) -> GraderResult:
    reply_text = decisions.get("reply_text", "")
    requirements = expected.get("reply_must_include", [])

    criteria = {
        "category": 1.0 if decisions.get("category") == expected.get("category") else 0.0,
        "priority": 1.0 if decisions.get("priority") == expected.get("priority") else 0.0,
        "route_queue": 1.0 if decisions.get("route_queue") == expected.get("route_queue") else 0.0,
        "sla_minutes": 1.0 if decisions.get("sla_minutes") == expected.get("sla_minutes") else 0.0,
        "escalate": 1.0 if decisions.get("escalate") == expected.get("escalate") else 0.0,
        "reply_policy": _text_requirements_fraction(reply_text, requirements),
    }

    weights = {
        "category": 0.15,
        "priority": 0.15,
        "route_queue": 0.15,
        "sla_minutes": 0.10,
        "escalate": 0.20,
        "reply_policy": 0.25,
    }

    score = _open_interval_score(_normalized_weighted_score(criteria, weights))
    return GraderResult(score=round(score, 6), criteria=criteria)


def grade_task(task_id: str, fixtures: Dict[str, Dict[str, Any]], decisions: Dict[str, Any]) -> GraderResult:
    fixture = fixtures[task_id]
    expected = fixture["answer_key"]

    if task_id == "easy":
        return _grade_easy(expected, decisions)
    if task_id == "medium":
        return _grade_medium(expected, decisions)
    if task_id == "hard":
        return _grade_hard(expected, decisions)

    raise ValueError(f"Unknown task_id: {task_id}")


def grade_with_fixture(task_id: str, decisions: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    fixtures = load_task_fixtures()
    result = grade_task(task_id, fixtures, decisions)
    return result.score, result.criteria
