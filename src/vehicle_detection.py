"""
vehicle_detection.py
====================
YOLOv8-based vehicle detection for a single camera lane.

Key responsibilities
--------------------
- Load a YOLOv8 model (nano by default).
- Run inference on a BGR frame (OpenCV format).
- Filter detections to vehicle classes only.
- Draw bounding boxes and class labels on the frame.
- Return structured detection results for downstream modules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """Single object detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) in pixels
    is_ambulance: bool = False
    center: Tuple[int, int] = field(default=(0, 0))

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass
class FrameDetectionResult:
    """All detections for one video frame."""
    lane_id: int
    frame_index: int
    detections: List[Detection] = field(default_factory=list)
    vehicle_count: int = 0
    ambulance_count: int = 0
    annotated_frame: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.vehicle_count = len(self.detections)
        self.ambulance_count = sum(1 for d in self.detections if d.is_ambulance)


# ---------------------------------------------------------------------------
# VehicleDetector
# ---------------------------------------------------------------------------

class VehicleDetector:
    """
    Wraps a YOLOv8 model to detect vehicles in video frames.

    Parameters
    ----------
    model_path : str
        Path to the YOLOv8 ``.pt`` weights file.
    confidence : float
        Detection confidence threshold (0–1).
    iou : float
        NMS IoU threshold (0–1).
    device : str
        ``"cpu"`` or ``"cuda"``.
    vehicle_class_ids : list[int]
        COCO class IDs to count as vehicles (default: car, motorcycle, bus, truck).
    ambulance_keywords : list[str]
        Substrings that identify an ambulance in the class name.
    roi : tuple[float, float, float, float] | None
        Region-of-interest as fractions ``(x1, y1, x2, y2)`` of the frame
        dimensions.  Detections outside the ROI are ignored.
    """

    # Default COCO vehicle class IDs
    DEFAULT_VEHICLE_CLASS_IDS = [2, 3, 5, 7]   # car, motorcycle, bus, truck
    DEFAULT_AMBULANCE_KEYWORDS = ["ambulance"]

    # Colour map for bounding boxes (BGR)
    _COLOURS = {
        "car": (0, 255, 0),
        "motorcycle": (0, 200, 255),
        "bus": (255, 100, 0),
        "truck": (0, 0, 255),
        "ambulance": (255, 255, 255),
        "default": (200, 200, 200),
    }

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence: float = 0.45,
        iou: float = 0.50,
        device: str = "cpu",
        vehicle_class_ids: Optional[List[int]] = None,
        ambulance_keywords: Optional[List[str]] = None,
        roi: Optional[Tuple[float, float, float, float]] = None,
    ) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.vehicle_class_ids = vehicle_class_ids or self.DEFAULT_VEHICLE_CLASS_IDS
        self.ambulance_keywords = ambulance_keywords or self.DEFAULT_AMBULANCE_KEYWORDS
        self.roi = roi   # (x1_frac, y1_frac, x2_frac, y2_frac)

        self._model = None
        self._class_names: List[str] = []
        self._load_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        frame: np.ndarray,
        lane_id: int = 0,
        frame_index: int = 0,
        draw: bool = True,
    ) -> FrameDetectionResult:
        """
        Run detection on a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray  BGR image (H × W × 3).
        lane_id : int       Identifier of the camera lane.
        frame_index : int   Sequential frame counter (for logging).
        draw : bool         If True, annotate the frame with bounding boxes.

        Returns
        -------
        FrameDetectionResult
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame received for lane %d", lane_id)
            return FrameDetectionResult(lane_id=lane_id, frame_index=frame_index)

        h, w = frame.shape[:2]
        roi_box = self._get_roi_pixels(w, h)
        annotated = frame.copy() if draw else None

        detections: List[Detection] = []

        if self._model is not None:
            results = self._model.predict(
                source=frame,
                conf=self.confidence,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = (
                        self._class_names[cls_id]
                        if cls_id < len(self._class_names)
                        else str(cls_id)
                    )
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    is_ambulance = self._is_ambulance(cls_name)

                    if not is_ambulance and cls_id not in self.vehicle_class_ids:
                        continue
                    if roi_box and not self._in_roi(x1, y1, x2, y2, roi_box):
                        continue

                    det = Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        is_ambulance=is_ambulance,
                    )
                    detections.append(det)

                    if draw and annotated is not None:
                        self._draw_box(annotated, det)
        else:
            # Model not loaded – return empty result (graceful degradation)
            logger.debug("Model not loaded; returning empty detections for lane %d", lane_id)

        if draw and annotated is not None:
            self._draw_roi(annotated, roi_box)
            self._draw_overlay(annotated, lane_id, len(detections))

        return FrameDetectionResult(
            lane_id=lane_id,
            frame_index=frame_index,
            detections=detections,
            annotated_frame=annotated,
        )

    def release(self) -> None:
        """Free model resources."""
        self._model = None
        logger.info("VehicleDetector released.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Attempt to load YOLOv8 model; log error but don't crash."""
        try:
            from ultralytics import YOLO  # type: ignore
            self._model = YOLO(self.model_path)
            self._model.to(self.device)
            # Extract class names
            self._class_names = list(self._model.names.values())
            logger.info("YOLOv8 model loaded from '%s'.", self.model_path)
        except Exception as exc:
            logger.error(
                "Failed to load YOLOv8 model from '%s': %s – running without detection.",
                self.model_path,
                exc,
            )
            self._model = None

    def _is_ambulance(self, class_name: str) -> bool:
        name_lower = class_name.lower()
        return any(kw in name_lower for kw in self.ambulance_keywords)

    def _get_roi_pixels(
        self, w: int, h: int
    ) -> Optional[Tuple[int, int, int, int]]:
        if self.roi is None:
            return None
        x1f, y1f, x2f, y2f = self.roi
        return (int(x1f * w), int(y1f * h), int(x2f * w), int(y2f * h))

    @staticmethod
    def _in_roi(
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        roi: Tuple[int, int, int, int],
    ) -> bool:
        rx1, ry1, rx2, ry2 = roi
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        return rx1 <= cx <= rx2 and ry1 <= cy <= ry2

    def _draw_box(self, frame: np.ndarray, det: Detection) -> None:
        if not _CV2_AVAILABLE:
            return
        x1, y1, x2, y2 = det.bbox
        colour = (
            self._COLOURS["ambulance"]
            if det.is_ambulance
            else self._COLOURS.get(det.class_name, self._COLOURS["default"])
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), colour, -1)
        cv2.putText(
            frame, label, (x1, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
        )

    @staticmethod
    def _draw_roi(
        frame: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]],
    ) -> None:
        if not _CV2_AVAILABLE or roi is None:
            return
        x1, y1, x2, y2 = roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)

    @staticmethod
    def _draw_overlay(frame: np.ndarray, lane_id: int, count: int) -> None:
        if not _CV2_AVAILABLE:
            return
        text = f"Lane {lane_id} | Vehicles: {count}"
        cv2.putText(
            frame, text, (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
        )
