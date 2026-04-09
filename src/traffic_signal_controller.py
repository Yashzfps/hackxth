"""
traffic_signal_controller.py
============================
Core traffic signal decision engine.

Decision flow
-------------
1. Collect lane statuses from :class:`IntersectionAnalyzer`.
2. Query :class:`AmbulanceDetector` for any emergency vehicles.
3. If ambulance present → emergency path.
4. Else → RL agent or rule-based path (density/priority).
5. Apply yellow-transition before switching.
6. Enforce min/max green durations.
7. Skip / shorten green for empty lanes.
8. Emit decision log for analysis.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from src.lane_analyzer import IntersectionAnalyzer, LaneStatus, SignalState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class ControlMode(str, Enum):
    RULE_BASED = "rule_based"
    RL_AGENT = "rl_agent"
    MANUAL = "manual"


# ---------------------------------------------------------------------------
# Decision record (for logging / dashboard)
# ---------------------------------------------------------------------------

@dataclass
class SignalDecision:
    timestamp: float
    active_green_lane: int
    green_duration: float
    reason: str
    is_emergency: bool
    mode: ControlMode


# ---------------------------------------------------------------------------
# TrafficSignalController
# ---------------------------------------------------------------------------

class TrafficSignalController:
    """
    Controls a 4-lane traffic signal intersection.

    Parameters
    ----------
    intersection : IntersectionAnalyzer
    ambulance_detector : AmbulanceDetector | None
        If None, ambulance priority is disabled.
    rl_agent : RLAgent | None
        If provided, the RL agent chooses actions; otherwise rule-based.
    config : dict | None
        Overrides from config.yaml ``signal_controller`` section.
    """

    DEFAULT_CONFIG = {
        "min_green_duration": 5,
        "max_green_duration": 60,
        "yellow_duration": 3,
        "default_green_duration": 20,
        "empty_lane_threshold": 2,
        "empty_lane_green_duration": 5,
        "priority_weights": {
            "density": 0.6,
            "wait_time": 0.3,
            "queue_growth": 0.1,
        },
    }

    def __init__(
        self,
        intersection: IntersectionAnalyzer,
        ambulance_detector=None,
        rl_agent=None,
        config: Optional[dict] = None,
    ) -> None:
        self.intersection = intersection
        self.ambulance_detector = ambulance_detector
        self.rl_agent = rl_agent
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

        self._mode = ControlMode.RL_AGENT if rl_agent else ControlMode.RULE_BASED
        self._active_lane: int = 0
        self._phase: str = "green"       # "green" | "yellow" | "red"
        self._phase_start: float = time.time()
        self._current_green_duration: float = self.cfg["default_green_duration"]
        self._decisions: List[SignalDecision] = []
        self._step: int = 0

        # Initialise lane signals
        self._apply_green(0, self._current_green_duration, reason="startup")

    # ------------------------------------------------------------------
    # Main tick – call once per control cycle (e.g. every 0.5 s)
    # ------------------------------------------------------------------

    def tick(self) -> Optional[SignalDecision]:
        """
        Evaluate signal state and switch if needed.

        Returns the new :class:`SignalDecision` if a switch occurred,
        otherwise None.
        """
        self._step += 1
        now = time.time()
        elapsed = now - self._phase_start

        # ── Yellow-phase countdown ───────────────────────────────────────
        if self._phase == "yellow":
            if elapsed >= self.cfg["yellow_duration"]:
                return self._commit_switch()
            return None

        # ── Green-phase evaluation ───────────────────────────────────────
        statuses = self.intersection.get_all_statuses()
        active_status = statuses[self._active_lane]

        # 1. Emergency check – pre-empt current green immediately
        if self.ambulance_detector and self.ambulance_detector.any_ambulance_present:
            priority_lane = self.ambulance_detector.get_priority_lane(
                densities=self.intersection.densities()
            )
            if priority_lane is not None and priority_lane != self._active_lane:
                logger.warning(
                    "🚨 Emergency pre-empt: switching to Lane %d.", priority_lane
                )
                return self._start_yellow_then_switch(
                    target_lane=priority_lane,
                    reason=f"ambulance in lane {priority_lane}",
                    is_emergency=True,
                    green_duration=self.cfg["max_green_duration"],
                )

        # 2. Empty-lane early skip
        if (
            active_status.vehicle_count <= self.cfg["empty_lane_threshold"]
            and elapsed >= self.cfg["empty_lane_green_duration"]
        ):
            next_lane = self._choose_next_lane(statuses)
            if next_lane != self._active_lane:
                logger.info(
                    "Lane %d empty – skipping to Lane %d.", self._active_lane, next_lane
                )
                return self._start_yellow_then_switch(
                    target_lane=next_lane,
                    reason=f"lane {self._active_lane} empty",
                    is_emergency=False,
                    green_duration=self._compute_green_duration(statuses[next_lane]),
                )

        # 3. Max green duration reached → switch
        if elapsed >= self._current_green_duration:
            next_lane = self._choose_next_lane(statuses)
            return self._start_yellow_then_switch(
                target_lane=next_lane,
                reason="max green time reached",
                is_emergency=False,
                green_duration=self._compute_green_duration(statuses[next_lane]),
            )

        return None

    # ------------------------------------------------------------------
    # Manual override
    # ------------------------------------------------------------------

    def force_green(self, lane_id: int, duration: Optional[float] = None) -> SignalDecision:
        """Immediately give green to *lane_id* (manual override)."""
        self._mode = ControlMode.MANUAL
        dur = duration or self.cfg["default_green_duration"]
        return self._apply_green(lane_id, dur, reason="manual override", is_emergency=False)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _choose_next_lane(self, statuses: List[LaneStatus]) -> int:
        """Select the next lane to receive green signal."""
        if self.rl_agent is not None:
            state = self._build_rl_state(statuses)
            action = self.rl_agent.choose_action(state)
            return self._action_to_lane(action, statuses)
        return self._rule_based_choice(statuses)

    def _rule_based_choice(self, statuses: List[LaneStatus]) -> int:
        """Rule-based lane selection: highest priority score (excluding current)."""
        scores = self.intersection.priority_scores(self.cfg["priority_weights"])
        # Prefer not to re-select the same lane unless it's the only non-empty one
        candidates = [i for i in range(len(scores)) if i != self._active_lane]
        if not candidates:
            candidates = list(range(len(scores)))
        return max(candidates, key=lambda i: scores[i])

    def _compute_green_duration(self, status: LaneStatus) -> float:
        """Dynamic green duration based on lane density."""
        min_g = self.cfg["min_green_duration"]
        max_g = self.cfg["max_green_duration"]
        duration = min_g + (max_g - min_g) * status.density
        return round(max(min_g, min(max_g, duration)), 1)

    def _start_yellow_then_switch(
        self,
        target_lane: int,
        reason: str,
        is_emergency: bool,
        green_duration: float,
    ) -> Optional[SignalDecision]:
        """Begin yellow phase; switch will be committed after yellow expires."""
        self._pending_target = target_lane
        self._pending_green_duration = green_duration
        self._pending_reason = reason
        self._pending_is_emergency = is_emergency
        # Set current lane to yellow
        self.intersection.set_signal(self._active_lane, SignalState.YELLOW)
        self._phase = "yellow"
        self._phase_start = time.time()
        logger.debug("Yellow phase started for lane %d.", self._active_lane)
        return None   # decision committed after yellow expires

    def _commit_switch(self) -> SignalDecision:
        """Called after yellow phase: set red on old lane, green on new."""
        old_lane = self._active_lane
        self.intersection.set_signal(old_lane, SignalState.RED)
        decision = self._apply_green(
            self._pending_target,
            self._pending_green_duration,
            reason=self._pending_reason,
            is_emergency=self._pending_is_emergency,
        )
        logger.info(
            "Signal switched: Lane %d → Lane %d | reason: %s | green=%.1f s",
            old_lane,
            self._active_lane,
            decision.reason,
            decision.green_duration,
        )
        return decision

    def _apply_green(
        self,
        lane_id: int,
        duration: float,
        reason: str = "",
        is_emergency: bool = False,
    ) -> SignalDecision:
        """Set all lanes red then give green to *lane_id*."""
        for i in range(len(self.intersection.lanes)):
            self.intersection.set_signal(i, SignalState.RED)
        self.intersection.set_signal(lane_id, SignalState.GREEN, duration)
        self._active_lane = lane_id
        self._phase = "green"
        self._phase_start = time.time()
        self._current_green_duration = duration

        decision = SignalDecision(
            timestamp=time.time(),
            active_green_lane=lane_id,
            green_duration=duration,
            reason=reason,
            is_emergency=is_emergency,
            mode=self._mode,
        )
        self._decisions.append(decision)
        return decision

    def _build_rl_state(self, statuses: List[LaneStatus]) -> list:
        """Build RL state vector from current lane statuses."""
        densities = [s.density for s in statuses]
        ambulances = [1.0 if s.ambulance_present else 0.0 for s in statuses]
        elapsed_frac = min(
            (time.time() - self._phase_start) / max(self._current_green_duration, 1),
            1.0,
        )
        wait_norm = [min(s.wait_time / 120.0, 1.0) for s in statuses[:3]]
        return densities + ambulances + [float(self._active_lane) / 3.0, elapsed_frac] + wait_norm

    def _action_to_lane(self, action: int, statuses: List[LaneStatus]) -> int:
        """Map RL action index to a target lane."""
        n = len(statuses)
        if action < n:
            return action
        # Action n = extend: stay on current lane
        return self._active_lane

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def active_lane(self) -> int:
        return self._active_lane

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def decisions(self) -> List[SignalDecision]:
        return list(self._decisions)

    @property
    def mode(self) -> ControlMode:
        return self._mode

    @mode.setter
    def mode(self, value: ControlMode) -> None:
        self._mode = value
