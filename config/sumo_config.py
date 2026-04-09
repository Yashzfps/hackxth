"""
SUMO simulation configuration constants and helpers.
"""

# ── SUMO binary paths ──────────────────────────────────────────────────────────
SUMO_BINARY = "sumo"            # headless; use "sumo-gui" for the GUI
SUMO_GUI_BINARY = "sumo-gui"

# ── Simulation parameters ──────────────────────────────────────────────────────
STEP_LENGTH: float = 1.0        # seconds per simulation step
MAX_SIMULATION_STEPS: int = 3600  # 1 simulated hour

# ── Network / junction IDs (must match sumo_map.net.xml) ──────────────────────
JUNCTION_ID: str = "J0"
TRAFFIC_LIGHT_ID: str = "TL0"

# SUMO edge IDs for each approach lane (index == lane index 0-3)
LANE_EDGE_IDS: list = ["E0", "E1", "E2", "E3"]
LANE_IDS: list = ["E0_0", "E1_0", "E2_0", "E3_0"]

# ── Traffic-light phase definitions ───────────────────────────────────────────
# SUMO phase strings: 'G'=green, 'y'=yellow, 'r'=red
# 4-lane intersection; one lane green at a time
PHASE_DEFINITIONS: dict = {
    0: {"name": "Lane0_Green", "state": "Grrr", "duration": 20},
    1: {"name": "Lane0_Yellow", "state": "yrrr", "duration": 3},
    2: {"name": "Lane1_Green", "state": "rGrr", "duration": 20},
    3: {"name": "Lane1_Yellow", "state": "ryrr", "duration": 3},
    4: {"name": "Lane2_Green", "state": "rrGr", "duration": 20},
    5: {"name": "Lane2_Yellow", "state": "rryr", "duration": 3},
    6: {"name": "Lane3_Green", "state": "rrrG", "duration": 20},
    7: {"name": "Lane3_Yellow", "state": "rrry", "duration": 3},
}

# Green phase index for each lane (0-indexed lane → SUMO phase index)
GREEN_PHASE_FOR_LANE: dict = {0: 0, 1: 2, 2: 4, 3: 6}
YELLOW_PHASE_FOR_LANE: dict = {0: 1, 1: 3, 2: 5, 3: 7}

# ── Vehicle type definitions (SUMO vType IDs) ─────────────────────────────────
VEHICLE_TYPES: dict = {
    "car": {"length": 5.0, "maxSpeed": 13.89, "color": "0.8,0.8,0.0"},
    "bus": {"length": 12.0, "maxSpeed": 11.11, "color": "0.0,0.0,1.0"},
    "truck": {"length": 8.0, "maxSpeed": 11.11, "color": "0.6,0.3,0.0"},
    "motorcycle": {"length": 2.5, "maxSpeed": 16.67, "color": "1.0,0.5,0.0"},
    "ambulance": {"length": 6.0, "maxSpeed": 16.67, "color": "1.0,1.0,1.0"},
}

# ── TraCI connection ───────────────────────────────────────────────────────────
TRACI_PORT: int = 8813
TRACI_LABEL: str = "traffic_sim"
