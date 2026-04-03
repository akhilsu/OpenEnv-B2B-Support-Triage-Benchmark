from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

from graders import grade_task, load_task_fixtures
from models import (
    ActionType,
    B2BSupportTriageAction,
    B2BSupportTriageObservation,
    B2BSupportTriageState,
    RewardBreakdown,
    VisibleTicket,
)


class B2BSupportTriageEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._fixtures = load_task_fixtures()
        self._task_id = "easy"
        self._task_fixture = self._fixtures[self._task_id]
        self._episode_done = False
        self._last_action_signature = ""
        self._stagnation_steps = 0

        self._state = B2BSupportTriageState(
            episode_id=str(uuid4()),
            step_count=0,
            task_id=self._task_id,
            seed=None,
            max_steps=self._task_fixture["max_steps"],
            cumulative_reward=0.0,
            last_action_error=None,
            applied_decisions={},
            action_history=[],
            completion_flags={k: False for k in self._criteria_keys(self._task_id)},
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: str = "easy",
        **kwargs: Any,
    ) -> B2BSupportTriageObservation:
        selected_task = kwargs.get("task_id", task_id)
        last_error = None

        if selected_task not in self._fixtures:
            last_error = f"unknown_task:{selected_task}; defaulted_to:easy"
            selected_task = "easy"

        self._task_id = selected_task
        self._task_fixture = self._fixtures[self._task_id]
        self._episode_done = False
        self._last_action_signature = ""
        self._stagnation_steps = 0

        self._state = B2BSupportTriageState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            task_id=self._task_id,
            seed=seed,
            max_steps=self._task_fixture["max_steps"],
            cumulative_reward=0.0,
            last_action_error=last_error,
            applied_decisions={},
            action_history=[],
            completion_flags={k: False for k in self._criteria_keys(self._task_id)},
        )

        return self._build_observation(
            reward=0.0,
            done=False,
            last_action_error=last_error,
            reward_breakdown=RewardBreakdown(),
            criteria_scores={k: 0.0 for k in self._criteria_keys(self._task_id)},
        )

    def step(self, action: B2BSupportTriageAction, timeout_s: Optional[float] = None, **kwargs: Any) -> B2BSupportTriageObservation:  # type: ignore[override]
        del timeout_s, kwargs

        self._state.step_count += 1
        breakdown = RewardBreakdown()
        error: Optional[str] = None

        if self._episode_done:
            breakdown.invalid_penalty = -0.08
            error = "episode_already_done"
            reward = round(self._reward_from_breakdown(breakdown), 6)
            self._state.cumulative_reward += reward
            self._state.last_action_error = error
            return self._build_observation(
                reward=reward,
                done=True,
                last_action_error=error,
                reward_breakdown=breakdown,
                criteria_scores=self._state.completion_flags,
            )

        ticket_id = self._task_fixture["visible_ticket"]["ticket_id"]
        before_decisions = deepcopy(self._state.applied_decisions)
        before_grade = grade_task(self._task_id, self._fixtures, before_decisions)

        action_signature = self._action_signature(action)
        if action_signature == self._last_action_signature:
            breakdown.repeat_penalty -= 0.02

        invalid = False
        contradiction = False

        if action.action_type != ActionType.SUBMIT and action.ticket_id != ticket_id:
            invalid = True
            error = f"ticket_id_mismatch:expected:{ticket_id}"
        else:
            try:
                contradiction = self._apply_action(action)
            except ValueError as exc:
                invalid = True
                error = str(exc)

        after_decisions = deepcopy(self._state.applied_decisions)
        after_grade = grade_task(self._task_id, self._fixtures, after_decisions)

        score_delta = max(0.0, after_grade.score - before_grade.score)
        breakdown.correctness_delta = round(score_delta, 6)

        if invalid:
            breakdown.invalid_penalty -= 0.08
        elif contradiction:
            breakdown.repeat_penalty -= 0.03

        if score_delta <= 0.0 and not invalid and action.action_type != ActionType.SUBMIT:
            self._stagnation_steps += 1
            breakdown.repeat_penalty -= min(0.01 * self._stagnation_steps, 0.03)
        else:
            self._stagnation_steps = 0

        if action.action_type == ActionType.DRAFT_REPLY and not invalid:
            reply_text = (action.payload.reply_text or "").lower()
            if len(reply_text) >= 40 and any(token in reply_text for token in ["please", "we", "team"]):
                breakdown.policy_bonus += 0.02

        done = action.action_type == ActionType.SUBMIT
        if self._state.step_count >= self._state.max_steps:
            done = True
            if error is None and action.action_type != ActionType.SUBMIT:
                error = "max_steps_reached"

        final_grade = after_grade
        if done:
            terminal = round(0.2 * final_grade.score, 6)
            breakdown.terminal_bonus += terminal
            self._episode_done = True
            self._state.completion_flags = {
                key: value >= 1.0 for key, value in final_grade.criteria.items()
            }

        reward = round(self._reward_from_breakdown(breakdown), 6)
        self._state.cumulative_reward += reward
        self._state.last_action_error = error
        self._last_action_signature = action_signature

        self._state.action_history.append(
            {
                "step": self._state.step_count,
                "action_type": action.action_type.value,
                "ticket_id": action.ticket_id,
                "payload": action.payload.model_dump(exclude_none=True),
                "reward": reward,
                "done": done,
                "score": final_grade.score,
                "error": error,
            }
        )

        return self._build_observation(
            reward=reward,
            done=done,
            last_action_error=error,
            reward_breakdown=breakdown,
            criteria_scores=final_grade.criteria,
        )

    @property
    def state(self) -> B2BSupportTriageState:
        return self._state

    def _apply_action(self, action: B2BSupportTriageAction) -> bool:
        contradiction = False
        allowed = self._task_fixture["allowed_values"]

        if action.action_type == ActionType.CLASSIFY:
            category = (action.payload.category or "").strip().lower()
            if category not in allowed["categories"]:
                raise ValueError(f"invalid_category:{category}")
            contradiction = self._set_decision("category", category)

        elif action.action_type == ActionType.SET_PRIORITY:
            priority = (action.payload.priority or "").strip().lower()
            if priority not in allowed["priorities"]:
                raise ValueError(f"invalid_priority:{priority}")
            contradiction = self._set_decision("priority", priority)

        elif action.action_type == ActionType.ROUTE:
            queue = (action.payload.route_queue or "").strip().lower()
            if queue not in allowed["queues"]:
                raise ValueError(f"invalid_route_queue:{queue}")
            contradiction = self._set_decision("route_queue", queue) or contradiction

            sla_minutes = action.payload.sla_minutes
            if sla_minutes is None:
                raise ValueError("missing_sla_minutes")
            contradiction = self._set_decision("sla_minutes", int(sla_minutes)) or contradiction

            if action.payload.escalate is not None:
                contradiction = self._set_decision("escalate", bool(action.payload.escalate)) or contradiction

        elif action.action_type == ActionType.DRAFT_REPLY:
            reply_text = (action.payload.reply_text or "").strip()
            if len(reply_text) < 10:
                raise ValueError("reply_too_short")
            contradiction = self._set_decision("reply_text", reply_text) or contradiction

        elif action.action_type == ActionType.SUBMIT:
            pass

        return contradiction

    def _set_decision(self, key: str, value: Any) -> bool:
        existing = self._state.applied_decisions.get(key)
        self._state.applied_decisions[key] = value
        return existing is not None and existing != value

    def _action_signature(self, action: B2BSupportTriageAction) -> str:
        payload = action.payload.model_dump(exclude_none=True)
        return f"{action.action_type.value}|{action.ticket_id}|{payload}"

    def _reward_from_breakdown(self, breakdown: RewardBreakdown) -> float:
        return (
            breakdown.correctness_delta
            + breakdown.policy_bonus
            + breakdown.repeat_penalty
            + breakdown.invalid_penalty
            + breakdown.terminal_bonus
        )

    def _criteria_keys(self, task_id: str) -> list[str]:
        if task_id == "easy":
            return ["category", "priority"]
        if task_id == "medium":
            return ["category", "priority", "route_queue", "sla_minutes"]
        return ["category", "priority", "route_queue", "sla_minutes", "escalate", "reply_policy"]

    def _current_plan(self) -> list[str]:
        required = []
        decisions = self._state.applied_decisions

        if "category" not in decisions:
            required.append("Use classify with payload.category")
        if "priority" not in decisions:
            required.append("Use set_priority with payload.priority")
        if "route_queue" not in decisions or "sla_minutes" not in decisions:
            required.append("Use route with payload.route_queue and payload.sla_minutes")
        if self._task_id == "hard":
            if "escalate" not in decisions:
                required.append("For hard task, set payload.escalate=true in route action")
            if "reply_text" not in decisions:
                required.append("Use draft_reply with policy-compliant response")

        required.append("Use submit when triage is complete")

        policy_hints = self._task_fixture.get("policy_hints", [])
        return required + policy_hints

    def _build_observation(
        self,
        reward: float,
        done: bool,
        last_action_error: Optional[str],
        reward_breakdown: RewardBreakdown,
        criteria_scores: Dict[str, Any],
    ) -> B2BSupportTriageObservation:
        ticket = VisibleTicket(**self._task_fixture["visible_ticket"])

        progress_score = grade_task(self._task_id, self._fixtures, self._state.applied_decisions).score

        return B2BSupportTriageObservation(
            task_id=self._task_id,
            step_index=self._state.step_count,
            max_steps=self._state.max_steps,
            visible_ticket=ticket,
            current_plan=self._current_plan(),
            applied_decisions=deepcopy(self._state.applied_decisions),
            last_action_error=last_action_error,
            progress_score=round(progress_score, 6),
            reward_breakdown=reward_breakdown,
            done=done,
            reward=reward,
            metadata={
                "objective": self._task_fixture["objective"],
                "difficulty": self._task_fixture["difficulty"],
                "criteria_scores": criteria_scores,
            },
        )
