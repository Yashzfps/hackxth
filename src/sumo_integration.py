"""
sumo_integration.py
====================
SUMO traffic simulation integration via TraCI.

Provides a high-level wrapper around TraCI that:
- Launches / connects to a SUMO process.
- Steps the simulation forward.
- Reads per-lane vehicle counts and speeds.
- Detects ambulances inside the SUMO network.
- Applies green-signal phases as directed by the controller.
- Closes the simulation cleanly.

SUMO must be installed separately (https://sumo.dlr.de).
``traci`` ships with SUMO; add ``$SUMO_HOME/tools`` to PYTHONPATH.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Optional TraCI import – graceful degradation if SUMO not installed
try:
    import traci  # type: ignore
    _TRACI_AVAILABLE = True
except ImportError:
    _TRACI_AVAILABLE = False
    logger.warning(
        "TraCI not found – SUMO integration disabled. "
        "Install SUMO and add $SUMO_HOME/tools to PYTHONPATH."
    )


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class LaneMetrics:
    lane_id: str
    lane_index: int
    vehicle_count: int
    mean_speed: float           # m/s
    occupancy: float            # 0–100 %
    ambulance_count: int
    halting_vehicles: int


# ---------------------------------------------------------------------------
# SUMOIntegration
# ---------------------------------------------------------------------------

class SUMOIntegration:
    """
    High-level SUMO/TraCI interface for the traffic signal controller.

    Parameters
    ----------
    net_file : str
    route_file : str
    sumo_binary : str   ``"sumo"`` or ``"sumo-gui"``
    step_length : float  Seconds per simulation step.
    junction_id : str   SUMO junction controlled by our system.
    traffic_light_id : str
    lane_ids : list[str]  SUMO lane IDs for the 4 approaches.
    ambulance_type_id : str  vType ID used for ambulances in routes file.
    """

    def __init__(
        self,
        net_file: str = "data/sumo_map.net.xml",
        route_file: str = "data/sumo_routes.rou.xml",
        sumo_binary: str = "sumo",
        step_length: float = 1.0,
        junction_id: str = "J0",
        traffic_light_id: str = "TL0",
        lane_ids: Optional[List[str]] = None,
        ambulance_type_id: str = "ambulance",
    ) -> None:
        self.net_file = net_file
        self.route_file = route_file
        self.sumo_binary = sumo_binary
        self.step_length = step_length
        self.junction_id = junction_id
        self.tl_id = traffic_light_id
        self.lane_ids: List[str] = lane_ids or ["E0_0", "E1_0", "E2_0", "E3_0"]
        self.ambulance_type_id = ambulance_type_id

        self._process: Optional[subprocess.Popen] = None
        self._connected: bool = False
        self._sim_step: int = 0
        self._phase_map: Dict[int, int] = {0: 0, 1: 2, 2: 4, 3: 6}  # lane → SUMO phase
        self._yellow_map: Dict[int, int] = {0: 1, 1: 3, 2: 5, 3: 7}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, port: int = 8813, gui: bool = False) -> bool:
        """Launch SUMO and connect via TraCI."""
        if not _TRACI_AVAILABLE:
            logger.error("TraCI unavailable – cannot start SUMO simulation.")
            return False

        binary = "sumo-gui" if gui else self.sumo_binary
        cmd = [
            binary,
            "--net-file", self.net_file,
            "--route-files", self.route_file,
            "--step-length", str(self.step_length),
            "--no-warnings", "true",
            "--remote-port", str(port),
        ]
        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(1.5)   # give SUMO time to start
            traci.init(port)
            self._connected = True
            logger.info("SUMO started and TraCI connected on port %d.", port)
            return True
        except Exception as exc:
            logger.error("Failed to start SUMO: %s", exc)
            return False

    def connect(self, host: str = "localhost", port: int = 8813) -> bool:
        """Connect to an already-running SUMO instance."""
        if not _TRACI_AVAILABLE:
            return False
        try:
            traci.init(port, host=host)
            self._connected = True
            logger.info("TraCI connected to %s:%d.", host, port)
            return True
        except Exception as exc:
            logger.error("TraCI connection failed: %s", exc)
            return False

    def close(self) -> None:
        """Disconnect TraCI and terminate the SUMO process."""
        if self._connected and _TRACI_AVAILABLE:
            try:
                traci.close()
            except Exception:
                pass
            self._connected = False
        if self._process is not None:
            self._process.terminate()
            self._process = None
        logger.info("SUMO simulation closed.")

    # ------------------------------------------------------------------
    # Simulation step
    # ------------------------------------------------------------------

    def step(self) -> None:
        """Advance the simulation by one step."""
        if not self._connected:
            return
        traci.simulationStep()
        self._sim_step += 1

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def get_lane_metrics(self) -> List[LaneMetrics]:
        """Read traffic metrics for all configured lanes."""
        if not self._connected:
            return []
        metrics = []
        for idx, lane_id in enumerate(self.lane_ids):
            try:
                veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
                count = len(veh_ids)
                speed = traci.lane.getLastStepMeanSpeed(lane_id)
                occupancy = traci.lane.getLastStepOccupancy(lane_id) * 100
                halting = traci.lane.getLastStepHaltingNumber(lane_id)

                # Detect ambulances
                ambu_count = sum(
                    1
                    for vid in veh_ids
                    if traci.vehicle.getTypeID(vid) == self.ambulance_type_id
                )
                metrics.append(LaneMetrics(
                    lane_id=lane_id,
                    lane_index=idx,
                    vehicle_count=count,
                    mean_speed=round(speed, 2),
                    occupancy=round(occupancy, 2),
                    ambulance_count=ambu_count,
                    halting_vehicles=halting,
                ))
            except Exception as exc:
                logger.debug("Lane metrics error (%s): %s", lane_id, exc)
        return metrics

    def get_vehicle_counts(self) -> List[int]:
        """Return list of vehicle counts indexed by lane."""
        return [m.vehicle_count for m in self.get_lane_metrics()]

    def get_ambulance_counts(self) -> List[int]:
        return [m.ambulance_count for m in self.get_lane_metrics()]

    # ------------------------------------------------------------------
    # Signal control
    # ------------------------------------------------------------------

    def set_green_lane(self, lane_index: int, duration: float = 20.0) -> None:
        """
        Set the specified lane to green and all others to red.

        Uses a direct phase override via TraCI.
        """
        if not self._connected:
            return
        phase_idx = self._phase_map.get(lane_index, 0)
        try:
            traci.trafficlight.setPhase(self.tl_id, phase_idx)
            traci.trafficlight.setPhaseDuration(self.tl_id, duration)
            logger.debug(
                "SUMO signal: Lane %d → green (phase %d, %.1f s).",
                lane_index, phase_idx, duration,
            )
        except Exception as exc:
            logger.error("Failed to set SUMO traffic light phase: %s", exc)

    def set_yellow_lane(self, lane_index: int) -> None:
        """Set yellow for the specified lane."""
        if not self._connected:
            return
        phase_idx = self._yellow_map.get(lane_index, 1)
        try:
            traci.trafficlight.setPhase(self.tl_id, phase_idx)
        except Exception as exc:
            logger.error("Failed to set SUMO yellow phase: %s", exc)

    def add_vehicle(
        self,
        vehicle_id: str,
        route_id: str,
        vehicle_type: str = "car",
        depart: float = -3.0,   # -3 = "now"
    ) -> bool:
        """Insert a vehicle into the simulation."""
        if not self._connected:
            return False
        try:
            traci.vehicle.add(
                vehicle_id,
                route_id,
                typeID=vehicle_type,
                depart=str(depart),
            )
            return True
        except Exception as exc:
            logger.error("Failed to add vehicle '%s': %s", vehicle_id, exc)
            return False

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def sim_step(self) -> int:
        return self._sim_step

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "SUMOIntegration":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
