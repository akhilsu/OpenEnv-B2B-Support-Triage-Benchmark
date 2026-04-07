from graders import grade_task, load_task_fixtures


def test_perfect_scores_are_one() -> None:
    fixtures = load_task_fixtures()

    for task_id, fixture in fixtures.items():
        answer = fixture["answer_key"]
        decisions = {
            "category": answer["category"],
            "priority": answer["priority"],
            "route_queue": answer["route_queue"],
            "sla_minutes": answer["sla_minutes"],
            "escalate": answer["escalate"],
            "reply_text": "We have escalated this to our security team and escalated the case. Please reset your API key. We will update you in 2 hours.",
        }
        result = grade_task(task_id, fixtures, decisions)
        assert 0.99 <= result.score < 1.0


def test_partial_medium_score_is_weighted() -> None:
    fixtures = load_task_fixtures()
    decisions = {
        "category": "billing",
        "priority": "high",
    }

    result = grade_task("medium", fixtures, decisions)
    assert result.score == 0.6


def test_hard_reply_fraction_is_deterministic() -> None:
    fixtures = load_task_fixtures()
    decisions = {
        "category": "security",
        "priority": "urgent",
        "route_queue": "security-incident-response",
        "sla_minutes": 120,
        "escalate": True,
        "reply_text": "We escalated this to our security team and ask that you reset your API key.",
    }

    result_one = grade_task("hard", fixtures, decisions)
    result_two = grade_task("hard", fixtures, decisions)

    assert result_one.score == result_two.score
    assert 0.0 <= result_one.score <= 1.0
    assert result_one.criteria["reply_policy"] == 0.75
