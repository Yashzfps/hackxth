"""
tests/test_controller.py
========================
Unit tests for LaneAnalyzer, IntersectionAnalyzer, and
TrafficSignalController.
"""

import time

import pytest

from src.ambulance_detector import AmbulanceDetector
from src.lane_analyzer import (
    CongestionLevel,
    IntersectionAnalyzer,
    LaneAnalyzer,
    SignalState,
)
from src.traffic_signal_controller import ControlMode, TrafficSignalController


# ---------------------------------------------------------------------------
# LaneAnalyzer tests
# ---------------------------------------------------------------------------

class TestLaneAnalyzer:
    def _make(self, max_vehicles=10) -> LaneAnalyzer:
        return LaneAnalyzer(lane_id=0, lane_name="North", max_vehicles=max_vehicles)

    def test_initial_state(self):
        la = self._make()
        assert la.smoothed_count == 0.0
        assert la.smoothed_density == 0.0
        assert la.congestion_level == CongestionLevel.EMPTY
        assert la.is_empty

    def test_density_clamp(self):
        la = self._make(max_vehicles=10)
        la.update(100)   # way above max
        assert la.smoothed_density <= 1.0

    def test_congestion_levels(self):
        la = self._make(max_vehicles=10)
        la.update(0)
        assert la.congestion_level == CongestionLevel.EMPTY

        la.update(1)  # density ~0.1 → LOW
        assert la.congestion_level == CongestionLevel.LOW

        la2 = self._make(max_vehicles=10)
        for _ in range(5):
            la2.update(4)  # density 0.4 → MEDIUM
        assert la2.congestion_level == CongestionLevel.MEDIUM

        la3 = self._make(max_vehicles=10)
        for _ in range(5):
            la3.update(7)  # density 0.7 → HIGH
        assert la3.congestion_level == CongestionLevel.HIGH

        la4 = self._make(max_vehicles=10)
        for _ in range(5):
            la4.update(10)  # density 1.0 → CRITICAL
        assert la4.congestion_level == CongestionLevel.CRITICAL

    def test_priority_score_ambulance(self):
        la = self._make()
        la.update(5, ambulance_present=True)
        assert la.priority_score() > 10.0   # ambulance bonus

    def test_priority_score_no_ambulance(self):
        la = self._make(max_vehicles=10)
        la.update(8)
        score = la.priority_score()
        assert 0 < score < 10.0

    def test_green_timer(self):
        la = self._make()
        la.set_signal(SignalState.GREEN, green_duration=20.0)
        assert la.green_time_remaining > 0
        assert la.green_time_remaining <= 20.0

    def test_wait_time_accumulates(self):
        la = self._make()
        la.update(5)  # red + vehicles → wait timer starts
        time.sleep(0.05)
        la.update(5)
        assert la.wait_time > 0

    def test_wait_time_resets_on_green(self):
        la = self._make()
        la.update(5)
        time.sleep(0.05)
        la.set_signal(SignalState.GREEN, 20.0)
        la.update(5)
        assert la.wait_time == 0.0

    def test_reset(self):
        la = self._make()
        la.update(10)
        la.reset()
        assert la.smoothed_count == 0.0
        assert la._signal_state == SignalState.RED

    def test_get_status_returns_lane_status(self):
        la = self._make()
        la.update(5)
        status = la.get_status()
        assert status.lane_id == 0
        assert status.lane_name == "North"


# ---------------------------------------------------------------------------
# IntersectionAnalyzer tests
# ---------------------------------------------------------------------------

class TestIntersectionAnalyzer:
    def test_update_all_lanes(self):
        ia = IntersectionAnalyzer(num_lanes=4)
        ia.update([5, 3, 0, 8])
        statuses = ia.get_all_statuses()
        assert len(statuses) == 4

    def test_highest_priority_lane_no_ambulance(self):
        ia = IntersectionAnalyzer(num_lanes=4, max_vehicles=10)
        for _ in range(5):
            ia.update([1, 1, 8, 1])  # lane 2 has most vehicles
        assert ia.highest_priority_lane() == 2

    def test_densities(self):
        ia = IntersectionAnalyzer(num_lanes=4, max_vehicles=10)
        for _ in range(5):
            ia.update([5, 0, 10, 2])
        d = ia.densities()
        assert len(d) == 4
        assert d[2] == 1.0
        assert d[1] == 0.0

    def test_set_signal(self):
        ia = IntersectionAnalyzer(num_lanes=4)
        ia.set_signal(0, SignalState.GREEN, 30.0)
        assert ia.lanes[0]._signal_state == SignalState.GREEN

    def test_reset(self):
        ia = IntersectionAnalyzer(num_lanes=4)
        ia.update([10, 10, 10, 10])
        ia.reset()
        for lane in ia.lanes:
            assert lane.smoothed_count == 0.0


# ---------------------------------------------------------------------------
# TrafficSignalController tests
# ---------------------------------------------------------------------------

class TestTrafficSignalController:
    def _make_controller(self, min_green=1, empty_green=1, max_green=5):
        ia = IntersectionAnalyzer(num_lanes=4, max_vehicles=10)
        ad = AmbulanceDetector(num_lanes=4, confirmation_frames=1)
        cfg = {
            "min_green_duration": min_green,
            "max_green_duration": max_green,
            "yellow_duration": 0.05,   # very short for tests
            "default_green_duration": 2,
            "empty_lane_threshold": 1,
            "empty_lane_green_duration": empty_green,
            "priority_weights": {"density": 0.6, "wait_time": 0.3, "queue_growth": 0.1},
        }
        ctrl = TrafficSignalController(intersection=ia, ambulance_detector=ad, config=cfg)
        return ctrl, ia, ad

    def test_initial_green_on_lane0(self):
        ctrl, _, _ = self._make_controller()
        assert ctrl.active_lane == 0
        assert ctrl.phase == "green"

    def test_mode_is_rule_based_without_rl(self):
        ctrl, _, _ = self._make_controller()
        assert ctrl.mode == ControlMode.RULE_BASED

    def test_emergency_pre_empt(self):
        ctrl, ia, ad = self._make_controller(max_green=60)
        # Give lane 0 green
        assert ctrl.active_lane == 0
        # Inject ambulance in lane 2
        ad.update([0, 0, 1, 0])
        ia.update([5, 5, 5, 5], [False, False, True, False])
        # Tick – should trigger yellow phase transition to lane 2
        for _ in range(20):
            ctrl.tick()
            time.sleep(0.02)
        # After yellow + switch, active lane should be 2
        assert ctrl.active_lane == 2

    def test_empty_lane_skip(self):
        ctrl, ia, _ = self._make_controller(min_green=1, empty_green=1, max_green=30)
        # Feed 0 vehicles to lane 0 (green) and lots to lane 2
        for _ in range(10):
            ia.update([0, 0, 8, 3])
            time.sleep(0.02)
            ctrl.tick()
        # Wait past the empty_lane_green_duration threshold
        time.sleep(1.2)
        # Tick until we see a switch or yellow phase
        switched = False
        for _ in range(30):
            ia.update([0, 0, 8, 3])
            ctrl.tick()
            time.sleep(0.03)
            if ctrl.active_lane != 0 or ctrl.phase == "yellow":
                switched = True
                break
        assert switched, (
            f"Expected switch from lane 0 but still active={ctrl.active_lane}, phase={ctrl.phase}"
        )

    def test_manual_override(self):
        ctrl, _, _ = self._make_controller()
        ctrl.force_green(3, duration=10.0)
        assert ctrl.active_lane == 3
        assert ctrl.mode == ControlMode.MANUAL

    def test_decisions_log_grows(self):
        ctrl, ia, _ = self._make_controller(max_green=1)
        for _ in range(50):
            ia.update([5, 5, 5, 5])
            ctrl.tick()
            time.sleep(0.03)
        # At least one switch should have occurred
        assert len(ctrl.decisions) >= 1

    def test_rule_based_choice_excludes_current_lane(self):
        """Rule-based selection should prefer a different lane when possible."""
        ctrl, ia, _ = self._make_controller(max_green=60)
        # Feed equal density to all lanes; rule-based should still pick != current
        for _ in range(5):
            ia.update([5, 5, 5, 5])
        next_lane = ctrl._rule_based_choice(ia.get_all_statuses())
        assert next_lane != ctrl.active_lane

    def test_compute_green_duration_scales_with_density(self):
        ctrl, ia, _ = self._make_controller(min_green=5, max_green=60)
        ia.update([0, 0, 0, 0])  # empty
        status_empty = ia.lanes[0].get_status()
        dur_empty = ctrl._compute_green_duration(status_empty)

        ia2 = IntersectionAnalyzer(num_lanes=4, max_vehicles=10)
        ctrl2 = TrafficSignalController(
            intersection=ia2,
            config={"min_green_duration": 5, "max_green_duration": 60,
                    "yellow_duration": 3, "default_green_duration": 20,
                    "empty_lane_threshold": 2, "empty_lane_green_duration": 5,
                    "priority_weights": {}},
        )
        for _ in range(5):
            ia2.update([10, 10, 10, 10])
        status_full = ia2.lanes[0].get_status()
        dur_full = ctrl2._compute_green_duration(status_full)

        assert dur_full > dur_empty
