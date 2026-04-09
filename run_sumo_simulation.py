"""
run_sumo_simulation.py
======================
Standalone script to run the AI traffic controller with SUMO.

Prerequisites
-------------
1. SUMO installed and ``$SUMO_HOME`` set.
2. ``$SUMO_HOME/tools`` on ``PYTHONPATH`` (for TraCI).
3. ``data/sumo_map.net.xml`` and ``data/sumo_routes.rou.xml`` present.

Usage
-----
  python run_sumo_simulation.py
  python run_sumo_simulation.py --gui            # opens SUMO-GUI
  python run_sumo_simulation.py --steps 1800     # 30-min simulation
  python run_sumo_simulation.py --rl-model models/trained_rl_model.pkl
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_simulation(
    config_path: str = "config/config.yaml",
    gui: bool = False,
    steps: int = 3600,
    rl_model_path: str | None = None,
) -> None:
    cfg = _load_config(config_path)
    sumo_cfg = cfg.get("sumo", {})
    inter_cfg = cfg.get("intersection", {})

    from src.ambulance_detector import AmbulanceDetector
    from src.lane_analyzer import IntersectionAnalyzer
    from src.sumo_integration import SUMOIntegration
    from src.traffic_signal_controller import TrafficSignalController

    num_lanes = inter_cfg.get("num_lanes", 4)
    lane_names = inter_cfg.get("lane_names", [f"Lane {i}" for i in range(num_lanes)])

    intersection = IntersectionAnalyzer(num_lanes=num_lanes, lane_names=lane_names)
    ambu_detector = AmbulanceDetector(num_lanes=num_lanes)

    rl_agent = None
    if rl_model_path and Path(rl_model_path).exists():
        try:
            from src.reinforcement_learning import create_agent
            rl_agent = create_agent(
                algorithm=cfg.get("reinforcement_learning", {}).get("algorithm", "dqn"),
                state_size=cfg.get("reinforcement_learning", {}).get("state_size", 13),
                action_size=cfg.get("reinforcement_learning", {}).get("action_size", 6),
            )
            rl_agent.load(rl_model_path)
            rl_agent.epsilon = 0.0
            logger.info("RL model loaded from '%s'.", rl_model_path)
        except Exception as exc:
            logger.warning("Could not load RL model: %s", exc)
            rl_agent = None

    controller = TrafficSignalController(
        intersection=intersection,
        ambulance_detector=ambu_detector,
        rl_agent=rl_agent,
        config=cfg.get("signal_controller", {}),
    )

    sumo = SUMOIntegration(
        net_file=sumo_cfg.get("net_file", "data/sumo_map.net.xml"),
        route_file=sumo_cfg.get("route_file", "data/sumo_routes.rou.xml"),
        sumo_binary="sumo-gui" if gui else sumo_cfg.get("sumo_binary", "sumo"),
        step_length=sumo_cfg.get("step_length", 1.0),
        junction_id=sumo_cfg.get("junction_id", "J0"),
        traffic_light_id=sumo_cfg.get("traffic_light_id", "TL0"),
        lane_ids=sumo_cfg.get("lane_ids"),
    )

    if not sumo.start(gui=gui):
        logger.error("Failed to start SUMO. Ensure SUMO is installed and configured.")
        return

    logger.info("SUMO simulation started. Running %d steps …", steps)
    stats: dict = {"total_wait": 0.0, "decisions": 0, "ambulance_events": 0}

    try:
        for step in range(steps):
            sumo.step()

            counts = sumo.get_vehicle_counts()
            ambu_counts = sumo.get_ambulance_counts()
            ambu_flags = [c > 0 for c in ambu_counts]

            intersection.update(counts, ambu_flags)
            ambu_detector.update(ambu_counts)

            if any(ambu_flags):
                stats["ambulance_events"] += 1

            decision = controller.tick()
            if decision:
                sumo.set_green_lane(decision.active_green_lane, decision.green_duration)
                stats["decisions"] += 1
                if step % 100 == 0:
                    logger.info(
                        "Step %5d | Green=Lane%d | %.1f s | %s%s",
                        step,
                        decision.active_green_lane,
                        decision.green_duration,
                        decision.reason,
                        " 🚨" if decision.is_emergency else "",
                    )

            # Accumulate wait stats
            for st in intersection.get_all_statuses():
                stats["total_wait"] += st.wait_time

    except KeyboardInterrupt:
        logger.info("Simulation interrupted by user.")
    finally:
        sumo.close()

    logger.info("=== Simulation Complete ===")
    logger.info("Steps run       : %d", steps)
    logger.info("Signal decisions: %d", stats["decisions"])
    logger.info("Ambulance events: %d", stats["ambulance_events"])
    logger.info("Total wait-time : %.1f lane-seconds", stats["total_wait"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Traffic Control with SUMO")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--gui", action="store_true", help="Open SUMO-GUI")
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--rl-model", default=None)
    args = parser.parse_args()

    run_simulation(
        config_path=args.config,
        gui=args.gui,
        steps=args.steps,
        rl_model_path=args.rl_model,
    )


if __name__ == "__main__":
    main()
