"""
tests/test_detection.py
=======================
Unit tests for the vehicle detection and ambulance detection modules.
Does NOT require YOLO weights or a camera – tests the logic layers only.
"""

import numpy as np
import pytest

from src.ambulance_detector import AmbulanceDetector, AmbulanceEvent
from src.vehicle_detection import Detection, FrameDetectionResult, VehicleDetector


# ---------------------------------------------------------------------------
# Detection dataclass tests
# ---------------------------------------------------------------------------

class TestDetection:
    def test_center_computed(self):
        det = Detection(
            class_id=2, class_name="car", confidence=0.9,
            bbox=(100, 200, 300, 400),
        )
        assert det.center == (200, 300)

    def test_is_ambulance_flag(self):
        det = Detection(
            class_id=99, class_name="ambulance", confidence=0.85,
            bbox=(0, 0, 50, 50), is_ambulance=True,
        )
        assert det.is_ambulance is True


class TestFrameDetectionResult:
    def test_vehicle_count(self):
        dets = [
            Detection(2, "car", 0.9, (0, 0, 10, 10)),
            Detection(5, "bus", 0.8, (20, 20, 80, 80)),
        ]
        result = FrameDetectionResult(lane_id=0, frame_index=1, detections=dets)
        assert result.vehicle_count == 2

    def test_ambulance_count(self):
        dets = [
            Detection(2, "car", 0.9, (0, 0, 10, 10)),
            Detection(99, "ambulance", 0.95, (50, 50, 100, 100), is_ambulance=True),
        ]
        result = FrameDetectionResult(lane_id=1, frame_index=5, detections=dets)
        assert result.ambulance_count == 1

    def test_empty_result(self):
        result = FrameDetectionResult(lane_id=0, frame_index=0)
        assert result.vehicle_count == 0
        assert result.ambulance_count == 0


# ---------------------------------------------------------------------------
# VehicleDetector tests (model-free – no .pt file needed)
# ---------------------------------------------------------------------------

class TestVehicleDetector:
    """These tests verify logic that does not require YOLO weights."""

    def test_is_ambulance_matching(self, tmp_path):
        """Test ambulance keyword matching independently of YOLO."""
        # Create a detector but skip model loading by patching
        det = VehicleDetector.__new__(VehicleDetector)
        det.ambulance_keywords = ["ambulance"]
        assert det._is_ambulance("Ambulance") is True
        assert det._is_ambulance("ambulance_van") is True
        assert det._is_ambulance("car") is False

    def test_in_roi(self):
        roi = (100, 100, 400, 400)  # x1, y1, x2, y2
        # Center inside ROI
        assert VehicleDetector._in_roi(90, 90, 150, 150, roi) is True   # centre=(120,120) inside
        # Center outside ROI
        assert VehicleDetector._in_roi(0, 0, 50, 50, roi) is False      # centre=(25,25) outside

    def test_get_roi_pixels(self):
        det = VehicleDetector.__new__(VehicleDetector)
        det.roi = (0.0, 0.3, 1.0, 1.0)
        result = det._get_roi_pixels(640, 480)
        assert result == (0, 144, 640, 480)

    def test_detect_returns_empty_on_none_frame(self, tmp_path):
        """Graceful handling of None/empty frame."""
        det = VehicleDetector.__new__(VehicleDetector)
        det.model_path = "nonexistent.pt"
        det.confidence = 0.45
        det.iou = 0.5
        det.device = "cpu"
        det.vehicle_class_ids = [2, 3, 5, 7]
        det.ambulance_keywords = ["ambulance"]
        det.roi = None
        det._model = None
        det._class_names = []

        frame = np.zeros((0, 0, 3), dtype=np.uint8)
        result = det.detect(frame, lane_id=0, frame_index=0)
        assert result.vehicle_count == 0


# ---------------------------------------------------------------------------
# AmbulanceDetector tests
# ---------------------------------------------------------------------------

class TestAmbulanceDetector:
    def _make(self, confirmation=2, timeout=1.0) -> AmbulanceDetector:
        return AmbulanceDetector(
            num_lanes=4,
            confirmation_frames=confirmation,
            clearance_timeout=timeout,
        )

    def test_no_ambulance_initially(self):
        ad = self._make()
        assert not ad.any_ambulance_present
        assert ad.active_ambulance_lanes == []

    def test_single_ambulance_confirmation(self):
        ad = self._make(confirmation=2)
        ad.update([0, 1, 0, 0])   # frame 1 – pending
        assert not ad.any_ambulance_present
        ad.update([0, 1, 0, 0])   # frame 2 – confirmed
        assert ad.any_ambulance_present
        assert ad.has_ambulance(1)

    def test_priority_lane_single(self):
        ad = self._make(confirmation=1)
        ad.update([0, 0, 1, 0])
        assert ad.get_priority_lane() == 2

    def test_priority_lane_multiple_by_arrival(self):
        import time
        ad = self._make(confirmation=1)
        ad.update([1, 0, 0, 0])    # lane 0 arrives first
        time.sleep(0.05)
        ad.update([1, 0, 1, 0])    # lane 2 arrives later
        prio = ad.get_priority_lane()
        assert prio == 0   # lane 0 waited longer

    def test_priority_lane_multiple_by_density(self):
        """When both lanes arrive at the same time, use density as tie-breaker."""
        ad = self._make(confirmation=1)
        # Confirm both lanes in the same update call (essentially simultaneous)
        ad.update([1, 1, 0, 0])
        # Manually make first_detected_at identical for a deterministic test
        import time
        t = time.time()
        for lane_id in ad._events:
            ad._events[lane_id].first_detected_at = t
        prio = ad.get_priority_lane(densities=[0.2, 0.8, 0.0, 0.0])
        # Both arrived at the same time → highest density (lane 1) wins
        assert prio == 1

    def test_clearance_after_timeout(self):
        import time
        ad = AmbulanceDetector(num_lanes=4, confirmation_frames=1, clearance_timeout=0.1)
        ad.update([1, 0, 0, 0])
        assert ad.has_ambulance(0)
        time.sleep(0.2)
        ad.update([0, 0, 0, 0])   # lane 0 no longer detected + timeout elapsed
        assert not ad.has_ambulance(0)

    def test_reset(self):
        ad = self._make(confirmation=1)
        ad.update([1, 1, 0, 0])
        ad.reset()
        assert not ad.any_ambulance_present

    def test_get_status_dict(self):
        ad = self._make(confirmation=1)
        ad.update([0, 0, 0, 1])
        status = ad.get_status_dict()
        assert 3 in status
        assert "wait_seconds" in status[3]
