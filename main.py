"""
main.py
=======
Entry point for the AI-Based Intelligent Traffic Signal Control System.

Modes
-----
  python main.py --mode live      # process camera feeds + rule-based / RL control
  python main.py --mode sumo      # SUMO simulation + TraCI control
  python main.py --mode dashboard # Streamlit dashboard only (demo data)
  python main.py --mode demo      # headless demo with synthetic data (no cameras)

Usage
-----
  python main.py [--mode MODE] [--config config/config.yaml] [--rl-model PATH]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Logging setup (before any other import)
# ---------------------------------------------------------------------------

def _setup_logging(cfg: dict) -> None:
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    handlers: list[logging.Handler] = []
    if log_cfg.get("log_to_console", True):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        handlers.append(ch)
    log_file = log_cfg.get("log_file")
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        handlers.append(fh)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Live camera / video mode
# ---------------------------------------------------------------------------

def run_live(cfg: dict, rl_model_path: str | None = None) -> None:
    """Process real camera / video feeds with signal control."""
    import cv2

    from src.ambulance_detector import AmbulanceDetector
    from src.dashboard import DashboardState, LaneDashboardData
    from src.lane_analyzer import IntersectionAnalyzer
    from src.reinforcement_learning import create_agent
    from src.traffic_signal_controller import TrafficSignalController
    from src.vehicle_detection import VehicleDetector

    det_cfg = cfg.get("detection", {})
    lc_cfg = cfg.get("signal_controller", {})
    inter_cfg = cfg.get("intersection", {})
    la_cfg = cfg.get("lane_analysis", {})

    num_lanes: int = inter_cfg.get("num_lanes", 4)
    lane_names: list = inter_cfg.get("lane_names", [f"Lane {i}" for i in range(num_lanes)])
    sources: list = inter_cfg.get("lane_sources", list(range(num_lanes)))

    # ── Open captures ──────────────────────────────────────────────────
    caps = []
    for src in sources[:num_lanes]:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            logger.warning("Cannot open source '%s' – using blank frames.", src)
        caps.append(cap)

    # ── Build modules ──────────────────────────────────────────────────
    detector = VehicleDetector(
        model_path=det_cfg.get("model_path", "models/yolov8n.pt"),
        confidence=det_cfg.get("confidence_threshold", 0.45),
        iou=det_cfg.get("iou_threshold", 0.50),
        device=det_cfg.get("device", "cpu"),
        vehicle_class_ids=det_cfg.get("vehicle_classes"),
        ambulance_keywords=det_cfg.get("ambulance_keywords"),
        roi=det_cfg.get("roi"),
    )

    intersection = IntersectionAnalyzer(
        num_lanes=num_lanes,
        lane_names=lane_names,
        max_vehicles=la_cfg.get("max_vehicles_reference", 20),
        smoothing_window=la_cfg.get("smoothing_window", 5),
        density_thresholds=la_cfg.get("density_thresholds"),
    )

    ambu_detector = AmbulanceDetector(num_lanes=num_lanes)

    # Load RL agent if provided
    rl_agent = None
    if rl_model_path and Path(rl_model_path).exists():
        try:
            rl_cfg = cfg.get("reinforcement_learning", {})
            rl_agent = create_agent(
                algorithm=rl_cfg.get("algorithm", "dqn"),
                state_size=rl_cfg.get("state_size", 13),
                action_size=rl_cfg.get("action_size", 6),
            )
            rl_agent.load(rl_model_path)
            rl_agent.epsilon = 0.0   # pure exploitation
            logger.info("RL agent loaded from '%s'.", rl_model_path)
        except Exception as exc:
            logger.warning("Could not load RL model: %s – falling back to rule-based.", exc)
            rl_agent = None

    controller = TrafficSignalController(
        intersection=intersection,
        ambulance_detector=ambu_detector,
        rl_agent=rl_agent,
        config=lc_cfg,
    )

    # ── Dashboard state ────────────────────────────────────────────────
    dash_state = DashboardState()
    start_time = time.time()
    frame_skip = det_cfg.get("frame_skip", 2)
    frame_idx = 0

    logger.info("Starting live processing loop. Press Ctrl+C to stop.")

    try:
        while True:
            frame_idx += 1
            vehicle_counts: list[int] = []
            ambu_counts: list[int] = []

            for lane_id, cap in enumerate(caps):
                ret, frame = cap.read()
                if not ret:
                    # Loop video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()

                annotated = frame

                if ret and (frame_idx % frame_skip == 0):
                    result = detector.detect(
                        frame, lane_id=lane_id, frame_index=frame_idx, draw=True
                    )
                    vehicle_counts.append(result.vehicle_count)
                    ambu_counts.append(result.ambulance_count)
                    annotated = result.annotated_frame
                else:
                    vehicle_counts.append(0)
                    ambu_counts.append(0)

                # Update dashboard lane data
                status = intersection.lanes[lane_id].get_status()
                dash_state.update_lane(LaneDashboardData(
                    lane_id=lane_id,
                    lane_name=lane_names[lane_id],
                    vehicle_count=status.vehicle_count,
                    density=status.density,
                    ambulance_present=ambu_detector.has_ambulance(lane_id),
                    signal_state=status.signal_state.value,
                    green_timer=status.green_timer,
                    priority_score=status.priority_score,
                    wait_time=status.wait_time,
                    frame=annotated,
                ))

            # Update analysis modules
            ambu_flags = [c > 0 for c in ambu_counts]
            intersection.update(vehicle_counts, ambu_flags)
            ambu_detector.update(ambu_counts)

            # Tick controller
            decision = controller.tick()
            if decision:
                dash_state.total_decisions += 1
                dash_state.decision_log.append({
                    "time": f"{decision.timestamp:.1f}",
                    "lane": decision.active_green_lane,
                    "duration": decision.green_duration,
                    "reason": decision.reason,
                    "emergency": decision.is_emergency,
                })

            dash_state.active_green_lane = controller.active_lane
            dash_state.uptime_seconds = time.time() - start_time
            dash_state.mode = controller.mode.value

            time.sleep(0.05)   # ~20 Hz control loop

    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        for cap in caps:
            cap.release()
        detector.release()


# ---------------------------------------------------------------------------
# Demo mode (no cameras needed)
# ---------------------------------------------------------------------------

def run_demo(cfg: dict) -> None:
    """Headless demo using synthetic random data."""
    import random

    from src.ambulance_detector import AmbulanceDetector
    from src.lane_analyzer import IntersectionAnalyzer
    from src.traffic_signal_controller import TrafficSignalController

    inter_cfg = cfg.get("intersection", {})
    num_lanes = inter_cfg.get("num_lanes", 4)
    lane_names = inter_cfg.get("lane_names", [f"Lane {i}" for i in range(num_lanes)])

    intersection = IntersectionAnalyzer(num_lanes=num_lanes, lane_names=lane_names)
    ambu_detector = AmbulanceDetector(num_lanes=num_lanes)
    controller = TrafficSignalController(
        intersection=intersection,
        ambulance_detector=ambu_detector,
        config=cfg.get("signal_controller", {}),
    )

    logger.info("Running demo mode for 60 seconds. Press Ctrl+C to stop.")
    start = time.time()

    try:
        while time.time() - start < 60:
            counts = [random.randint(0, 15) for _ in range(num_lanes)]
            ambu_counts = [1 if random.random() < 0.05 else 0 for _ in range(num_lanes)]
            ambu_flags = [c > 0 for c in ambu_counts]

            intersection.update(counts, ambu_flags)
            ambu_detector.update(ambu_counts)
            decision = controller.tick()

            statuses = intersection.get_all_statuses()
            for s in statuses:
                marker = "🟢" if s.signal_state.value == "green" else "🔴"
                ambu_str = " 🚨" if s.ambulance_present else ""
                logger.info(
                    "%s %s | vehicles=%d | density=%.2f | score=%.3f%s",
                    marker, s.lane_name, s.vehicle_count, s.density, s.priority_score, ambu_str,
                )

            if decision:
                logger.info(
                    ">>> Signal switched to Lane %d | %.1f s | %s",
                    decision.active_green_lane, decision.green_duration, decision.reason,
                )

            time.sleep(1)

    except KeyboardInterrupt:
        pass

    logger.info("Demo complete. Total decisions: %d", len(controller.decisions))


# ---------------------------------------------------------------------------
# SUMO mode
# ---------------------------------------------------------------------------

def run_sumo(cfg: dict) -> None:
    """Run with SUMO simulation."""
    from src.ambulance_detector import AmbulanceDetector
    from src.lane_analyzer import IntersectionAnalyzer
    from src.sumo_integration import SUMOIntegration
    from src.traffic_signal_controller import TrafficSignalController

    sumo_cfg = cfg.get("sumo", {})
    intersection = IntersectionAnalyzer(
        num_lanes=cfg["intersection"]["num_lanes"],
        lane_names=cfg["intersection"]["lane_names"],
    )
    ambu_detector = AmbulanceDetector(num_lanes=cfg["intersection"]["num_lanes"])
    controller = TrafficSignalController(
        intersection=intersection,
        ambulance_detector=ambu_detector,
        config=cfg.get("signal_controller", {}),
    )

    sumo = SUMOIntegration(
        net_file=sumo_cfg.get("net_file", "data/sumo_map.net.xml"),
        route_file=sumo_cfg.get("route_file", "data/sumo_routes.rou.xml"),
        sumo_binary=sumo_cfg.get("sumo_binary", "sumo"),
        step_length=sumo_cfg.get("step_length", 1.0),
        junction_id=sumo_cfg.get("junction_id", "J0"),
        traffic_light_id=sumo_cfg.get("traffic_light_id", "TL0"),
        lane_ids=sumo_cfg.get("lane_ids"),
    )

    if not sumo.start():
        logger.error("Could not start SUMO. Exiting.")
        return

    logger.info("SUMO simulation running. Press Ctrl+C to stop.")
    try:
        for _ in range(3600):
            sumo.step()
            counts = sumo.get_vehicle_counts()
            ambu_counts = sumo.get_ambulance_counts()
            ambu_flags = [c > 0 for c in ambu_counts]

            intersection.update(counts, ambu_flags)
            ambu_detector.update(ambu_counts)
            decision = controller.tick()

            if decision:
                sumo.set_green_lane(decision.active_green_lane, decision.green_duration)
                logger.info(
                    "SUMO signal → Lane %d (%.1f s) | %s",
                    decision.active_green_lane, decision.green_duration, decision.reason,
                )

    except KeyboardInterrupt:
        logger.info("Stopping SUMO simulation.")
    finally:
        sumo.close()


# ---------------------------------------------------------------------------
# Dashboard-only mode
# ---------------------------------------------------------------------------

def run_dashboard(cfg: dict) -> None:
    """Start Streamlit dashboard (demo data)."""
    import subprocess

    dashboard_cfg = cfg.get("dashboard", {})
    port = dashboard_cfg.get("port", 8501)
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        "src/dashboard.py",
        "--server.port", str(port),
    ]
    logger.info("Launching Streamlit dashboard on port %d …", port)
    subprocess.run(cmd, check=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Based Intelligent Traffic Signal Control System"
    )
    parser.add_argument(
        "--mode",
        choices=["live", "sumo", "dashboard", "demo"],
        default="demo",
        help="Operating mode (default: demo)",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to configuration YAML (default: config/config.yaml)",
    )
    parser.add_argument(
        "--rl-model",
        default=None,
        help="Path to trained RL model (optional)",
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)
    _setup_logging(cfg)

    logger.info("=== AI Traffic Signal Control System ===")
    logger.info("Mode: %s", args.mode)

    if args.mode == "live":
        run_live(cfg, rl_model_path=args.rl_model)
    elif args.mode == "sumo":
        run_sumo(cfg)
    elif args.mode == "dashboard":
        run_dashboard(cfg)
    else:
        run_demo(cfg)


if __name__ == "__main__":
    main()
