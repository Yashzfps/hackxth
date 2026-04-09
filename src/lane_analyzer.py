"""
lane_analyzer.py
================
Per-lane traffic analysis: density estimation, queue length, wait time,
and priority scoring.

Each lane maintains a sliding-window history of vehicle counts so that
density/queue metrics are smoothed over recent frames rather than reacting
to single-frame noise.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class CongestionLevel(str, Enum):
    EMPTY = "empty"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SignalState(str, Enum):
    RED = "red"
    GREEN = "green"
    YELLOW = "yellow"


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class LaneStatus:
    """Snapshot of one lane's current state."""
    lane_id: int
    lane_name: str
    vehicle_count: int
    density: float                      # 0.0 – 1.0
    congestion_level: CongestionLevel
    ambulance_present: bool
    signal_state: SignalState
    wait_time: float                    # seconds current vehicles have waited
    green_timer: float                  # seconds remaining on green (0 if red)
    priority_score: float               # higher = more urgent
    queue_growth_rate: float            # Δvehicles/second (positive = growing)


# ---------------------------------------------------------------------------
# LaneAnalyzer
# ---------------------------------------------------------------------------

class LaneAnalyzer:
    """
    Analyses traffic conditions for a single lane.

    Parameters
    ----------
    lane_id : int
    lane_name : str
    max_vehicles : int
        Vehicle count considered 100 % density.
    smoothing_window : int
        Number of frames to average vehicle counts over.
    density_thresholds : dict
        Keys ``low``, ``medium``, ``high`` (float 0-1).
    """

    DEFAULT_THRESHOLDS = {"low": 0.2, "medium": 0.5, "high": 0.8}

    def __init__(
        self,
        lane_id: int,
        lane_name: str = "",
        max_vehicles: int = 20,
        smoothing_window: int = 5,
        density_thresholds: Optional[dict] = None,
    ) -> None:
        self.lane_id = lane_id
        self.lane_name = lane_name or f"Lane {lane_id}"
        self.max_vehicles = max_vehicles
        self.smoothing_window = smoothing_window
        self.thresholds = density_thresholds or self.DEFAULT_THRESHOLDS

        self._count_history: Deque[int] = deque(maxlen=smoothing_window)
        self._density_history: Deque[float] = deque(maxlen=smoothing_window)
        self._signal_state: SignalState = SignalState.RED
        self._green_start: Optional[float] = None
        self._green_duration: float = 0.0
        self._wait_start: Optional[float] = None
        self._last_update: float = time.time()
        self._ambulance_present: bool = False

        # For queue growth rate
        self._prev_count: int = 0
        self._prev_time: float = time.time()

    # ------------------------------------------------------------------
    # Update interface
    # ------------------------------------------------------------------

    def update(
        self,
        vehicle_count: int,
        ambulance_present: bool = False,
    ) -> None:
        """
        Feed a new observation into the lane analyzer.

        Call once per detection frame.
        """
        now = time.time()
        self._count_history.append(vehicle_count)
        density = min(vehicle_count / max(self.max_vehicles, 1), 1.0)
        self._density_history.append(density)
        self._ambulance_present = ambulance_present

        # Accumulate wait time when lane is red/yellow and vehicles present
        if self._signal_state != SignalState.GREEN and vehicle_count > 0:
            if self._wait_start is None:
                self._wait_start = now
        else:
            self._wait_start = None

        self._prev_count = vehicle_count
        self._prev_time = now
        self._last_update = now

    def set_signal(
        self,
        state: SignalState,
        green_duration: float = 0.0,
    ) -> None:
        """Update the signal state for this lane."""
        self._signal_state = state
        if state == SignalState.GREEN:
            self._green_start = time.time()
            self._green_duration = green_duration
            self._wait_start = None   # reset wait timer on green
        else:
            self._green_start = None

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @property
    def smoothed_count(self) -> float:
        """Average vehicle count over the smoothing window."""
        if not self._count_history:
            return 0.0
        return sum(self._count_history) / len(self._count_history)

    @property
    def smoothed_density(self) -> float:
        """Average density over the smoothing window (0–1)."""
        if not self._density_history:
            return 0.0
        return sum(self._density_history) / len(self._density_history)

    @property
    def congestion_level(self) -> CongestionLevel:
        d = self.smoothed_density
        if d == 0.0:
            return CongestionLevel.EMPTY
        if d < self.thresholds["low"]:
            return CongestionLevel.LOW
        if d < self.thresholds["medium"]:
            return CongestionLevel.MEDIUM
        if d < self.thresholds["high"]:
            return CongestionLevel.HIGH
        return CongestionLevel.CRITICAL

    @property
    def wait_time(self) -> float:
        """Seconds vehicles have been waiting at a red/yellow signal."""
        if self._wait_start is None:
            return 0.0
        return time.time() - self._wait_start

    @property
    def green_time_remaining(self) -> float:
        """Seconds remaining in current green phase (0 if not green)."""
        if self._signal_state != SignalState.GREEN or self._green_start is None:
            return 0.0
        elapsed = time.time() - self._green_start
        return max(0.0, self._green_duration - elapsed)

    @property
    def is_empty(self) -> bool:
        return self.smoothed_count < 1.0

    @property
    def queue_growth_rate(self) -> float:
        """Δ vehicles / second based on the last two samples."""
        if len(self._count_history) < 2:
            return 0.0
        delta_count = self._count_history[-1] - self._count_history[-2]
        dt = max(time.time() - self._prev_time, 0.001)
        return delta_count / dt

    # ------------------------------------------------------------------
    # Priority score
    # ------------------------------------------------------------------

    def priority_score(
        self,
        weights: Optional[dict] = None,
    ) -> float:
        """
        Compute a numeric priority score for signal scheduling.

        Higher score → more urgent.

        Parameters
        ----------
        weights : dict  Keys ``density``, ``wait_time``, ``queue_growth``.
        """
        w = weights or {"density": 0.6, "wait_time": 0.3, "queue_growth": 0.1}

        norm_wait = min(self.wait_time / 120.0, 1.0)   # cap at 2 min
        norm_growth = min(max(self.queue_growth_rate / 2.0, 0.0), 1.0)

        score = (
            w.get("density", 0.6) * self.smoothed_density
            + w.get("wait_time", 0.3) * norm_wait
            + w.get("queue_growth", 0.1) * norm_growth
        )

        # Emergency vehicles always get maximum priority
        if self._ambulance_present:
            score = 10.0 + score

        return round(score, 4)

    # ------------------------------------------------------------------
    # Status snapshot
    # ------------------------------------------------------------------

    def get_status(self) -> LaneStatus:
        return LaneStatus(
            lane_id=self.lane_id,
            lane_name=self.lane_name,
            vehicle_count=int(round(self.smoothed_count)),
            density=round(self.smoothed_density, 3),
            congestion_level=self.congestion_level,
            ambulance_present=self._ambulance_present,
            signal_state=self._signal_state,
            wait_time=round(self.wait_time, 1),
            green_timer=round(self.green_time_remaining, 1),
            priority_score=self.priority_score(),
            queue_growth_rate=round(self.queue_growth_rate, 3),
        )

    def reset(self) -> None:
        """Reset all accumulated state."""
        self._count_history.clear()
        self._density_history.clear()
        self._signal_state = SignalState.RED
        self._green_start = None
        self._wait_start = None
        self._ambulance_present = False


# ---------------------------------------------------------------------------
# Multi-lane wrapper
# ---------------------------------------------------------------------------

class IntersectionAnalyzer:
    """
    Manages a collection of :class:`LaneAnalyzer` instances.

    Parameters
    ----------
    num_lanes : int
    lane_names : list[str]
    max_vehicles : int
    smoothing_window : int
    density_thresholds : dict
    """

    def __init__(
        self,
        num_lanes: int = 4,
        lane_names: Optional[List[str]] = None,
        max_vehicles: int = 20,
        smoothing_window: int = 5,
        density_thresholds: Optional[dict] = None,
    ) -> None:
        names = lane_names or [f"Lane {i}" for i in range(num_lanes)]
        self.lanes: List[LaneAnalyzer] = [
            LaneAnalyzer(
                lane_id=i,
                lane_name=names[i],
                max_vehicles=max_vehicles,
                smoothing_window=smoothing_window,
                density_thresholds=density_thresholds,
            )
            for i in range(num_lanes)
        ]

    def update(
        self,
        vehicle_counts: List[int],
        ambulance_flags: Optional[List[bool]] = None,
    ) -> None:
        """Update all lanes with new observations."""
        flags = ambulance_flags or [False] * len(self.lanes)
        for lane, count, ambu in zip(self.lanes, vehicle_counts, flags):
            lane.update(count, ambu)

    def set_signal(
        self,
        lane_id: int,
        state: SignalState,
        green_duration: float = 0.0,
    ) -> None:
        self.lanes[lane_id].set_signal(state, green_duration)

    def get_all_statuses(self) -> List[LaneStatus]:
        return [lane.get_status() for lane in self.lanes]

    def densities(self) -> List[float]:
        return [lane.smoothed_density for lane in self.lanes]

    def priority_scores(self, weights: Optional[dict] = None) -> List[float]:
        return [lane.priority_score(weights) for lane in self.lanes]

    def highest_priority_lane(self, weights: Optional[dict] = None) -> int:
        scores = self.priority_scores(weights)
        return int(max(range(len(scores)), key=lambda i: scores[i]))

    def reset(self) -> None:
        for lane in self.lanes:
            lane.reset()
