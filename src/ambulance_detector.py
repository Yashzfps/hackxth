"""
ambulance_detector.py
=====================
Ambulance detection and emergency-vehicle priority logic.

Responsibilities
----------------
- Track which lanes currently contain an ambulance.
- Maintain arrival timestamps so the earliest-arriving ambulance lane
  gets priority when multiple lanes have ambulances.
- Expose a priority-ordered list of emergency lanes.
- Provide a "clear" notification when the ambulance has crossed (lane
  becomes empty after being flagged).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class AmbulanceEvent:
    """Records a detected ambulance in a specific lane."""
    lane_id: int
    first_detected_at: float = field(default_factory=time.time)
    last_seen_at: float = field(default_factory=time.time)
    detection_count: int = 1
    cleared: bool = False

    @property
    def wait_seconds(self) -> float:
        return time.time() - self.first_detected_at


# ---------------------------------------------------------------------------
# AmbulanceDetector
# ---------------------------------------------------------------------------

class AmbulanceDetector:
    """
    Manages ambulance-presence state across all lanes.

    Usage
    -----
    After each detection cycle, call :meth:`update` with the ambulance
    counts per lane (from ``FrameDetectionResult.ambulance_count``).
    Then query :meth:`get_priority_lane` or :meth:`active_ambulance_lanes`.

    Parameters
    ----------
    num_lanes : int
        Number of traffic lanes (default 4).
    confirmation_frames : int
        Number of consecutive frames an ambulance must appear in before
        the lane is considered "confirmed" (reduces false positives).
    clearance_timeout : float
        Seconds of non-detection before a lane is marked as cleared.
    """

    def __init__(
        self,
        num_lanes: int = 4,
        confirmation_frames: int = 3,
        clearance_timeout: float = 5.0,
    ) -> None:
        self.num_lanes = num_lanes
        self.confirmation_frames = confirmation_frames
        self.clearance_timeout = clearance_timeout

        # lane_id → AmbulanceEvent (only present while ambulance is active)
        self._events: Dict[int, AmbulanceEvent] = {}
        # pending confirmation counters
        self._pending: Dict[int, int] = {i: 0 for i in range(num_lanes)}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, ambulance_counts: List[int]) -> None:
        """
        Update ambulance state based on current-frame detection counts.

        Parameters
        ----------
        ambulance_counts : list[int]
            Length must equal ``num_lanes``.  Each value is the number of
            ambulances detected in that lane this frame (0 = none).
        """
        now = time.time()
        for lane_id, count in enumerate(ambulance_counts):
            if count > 0:
                self._pending[lane_id] += 1
                if self._pending[lane_id] >= self.confirmation_frames:
                    if lane_id not in self._events:
                        self._events[lane_id] = AmbulanceEvent(lane_id=lane_id)
                        logger.warning(
                            "🚨 Ambulance DETECTED in Lane %d!", lane_id
                        )
                    else:
                        self._events[lane_id].last_seen_at = now
                        self._events[lane_id].detection_count += 1
            else:
                self._pending[lane_id] = 0  # reset confirmation streak
                if lane_id in self._events:
                    elapsed = now - self._events[lane_id].last_seen_at
                    if elapsed > self.clearance_timeout:
                        logger.info(
                            "✅ Ambulance CLEARED from Lane %d (timeout %.1f s).",
                            lane_id,
                            elapsed,
                        )
                        self._events[lane_id].cleared = True
                        del self._events[lane_id]

    def has_ambulance(self, lane_id: int) -> bool:
        """Return True if lane currently has a confirmed ambulance."""
        return lane_id in self._events

    @property
    def any_ambulance_present(self) -> bool:
        """True if at least one lane has an active ambulance."""
        return len(self._events) > 0

    @property
    def active_ambulance_lanes(self) -> List[int]:
        """List of lane IDs with active ambulances."""
        return list(self._events.keys())

    def get_priority_lane(self, densities: Optional[List[float]] = None) -> Optional[int]:
        """
        Return the highest-priority ambulance lane.

        Priority rules (matches spec):
        1. If only one ambulance lane → return it.
        2. If multiple → pick the lane with the **earliest** first detection
           (longest waiting), breaking ties by highest density.

        Parameters
        ----------
        densities : list[float] | None
            Current traffic density per lane (0–1).  Used as tie-breaker.

        Returns
        -------
        int | None  Lane ID, or None if no ambulance present.
        """
        if not self._events:
            return None
        if len(self._events) == 1:
            return next(iter(self._events))

        # Sort: earliest arrival first; break ties by density (descending)
        def sort_key(lane_id: int):
            arrival = self._events[lane_id].first_detected_at
            density = densities[lane_id] if densities else 0.0
            return (arrival, -density)

        return min(self._events.keys(), key=sort_key)

    def get_status_dict(self) -> Dict[int, dict]:
        """Return a serialisable status dict for the dashboard."""
        return {
            lane_id: {
                "first_detected_at": evt.first_detected_at,
                "last_seen_at": evt.last_seen_at,
                "wait_seconds": round(evt.wait_seconds, 1),
                "detection_count": evt.detection_count,
            }
            for lane_id, evt in self._events.items()
        }

    def reset(self) -> None:
        """Clear all ambulance state (use between simulations)."""
        self._events.clear()
        self._pending = {i: 0 for i in range(self.num_lanes)}
        logger.debug("AmbulanceDetector state reset.")
