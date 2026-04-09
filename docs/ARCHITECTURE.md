# AI-Based Intelligent Traffic Signal Control System
## Architecture Document

---

## 1. System Overview

This system implements a smart-city traffic management solution that:

1. **Monitors** 4 traffic lanes via live camera feeds or video files.
2. **Detects** vehicles (cars, bikes, buses, trucks) and ambulances using YOLOv8.
3. **Analyses** per-lane congestion, density, and queue growth.
4. **Controls** traffic signals dynamically using rule-based logic and Reinforcement Learning.
5. **Simulates** traffic scenarios using SUMO + TraCI.
6. **Visualises** the entire system state on a real-time Streamlit dashboard.

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Input Sources                                │
│  Camera 0 │ Camera 1 │ Camera 2 │ Camera 3 │ SUMO Simulation    │
└─────┬──────────┬──────────┬──────────┬────────────────┬──────────┘
      │          │          │          │                │
      ▼          ▼          ▼          ▼                ▼
┌──────────────────────────────────┐  ┌───────────────────────────┐
│     VehicleDetector (YOLOv8)     │  │    SUMOIntegration        │
│  - Detect cars/buses/trucks      │  │    (TraCI API)            │
│  - Detect ambulances             │  │  - Simulate traffic       │
│  - Count vehicles per frame      │  │  - Read lane metrics      │
└──────────────────┬───────────────┘  └──────────┬────────────────┘
                   │                             │
                   ▼                             ▼
┌──────────────────────────────────────────────────────────────────┐
│               IntersectionAnalyzer / LaneAnalyzer                │
│  - Smoothed vehicle counts  - Density estimation                 │
│  - Wait time tracking       - Queue growth rate                  │
│  - Priority scoring         - Signal state tracking              │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                   ┌───────────┴───────────┐
                   ▼                       ▼
        ┌─────────────────┐    ┌──────────────────────┐
        │ AmbulanceDetect │    │   RL Agent (DQN /    │
        │ - Track events  │    │   Q-Learning)        │
        │ - Priority lane │    │  - State encoding    │
        │ - Clearance     │    │  - Action selection  │
        └────────┬────────┘    └──────────┬───────────┘
                 │                        │
                 └──────────┬─────────────┘
                            ▼
           ┌────────────────────────────────────┐
           │    TrafficSignalController          │
           │  Rule 1: Ambulance → priority lane  │
           │  Rule 2: Multi-ambu → earliest/     │
           │          highest density            │
           │  Rule 3: No ambu → highest score    │
           │  Rule 4: Empty → skip early         │
           │  Rule 5: Dynamic green duration     │
           └────────────────┬───────────────────┘
                            │
             ┌──────────────┴──────────────┐
             ▼                             ▼
  ┌─────────────────────┐       ┌──────────────────────┐
  │   Traffic Lights    │       │  Streamlit Dashboard │
  │  (Camera lanes or   │       │  - Lane video panels │
  │   SUMO TL API)      │       │  - Signal status     │
  └─────────────────────┘       │  - Decision log      │
                                │  - RL training chart │
                                └──────────────────────┘
```

---

## 3. Module Descriptions

### 3.1 `src/vehicle_detection.py` – VehicleDetector
| Item | Detail |
|---|---|
| Model | YOLOv8 nano (ultralytics) |
| Input | BGR video frame (OpenCV) |
| Output | `FrameDetectionResult` with `Detection` list |
| Key features | ROI filtering, ambulance keyword matching, bounding box drawing |

### 3.2 `src/ambulance_detector.py` – AmbulanceDetector
| Item | Detail |
|---|---|
| Purpose | Track ambulance presence per lane |
| Confirmation | N consecutive frames required (reduces false positives) |
| Clearance | Timeout-based (ambulance gone for T seconds) |
| Priority | Earliest-arrival first; density as tie-breaker |

### 3.3 `src/lane_analyzer.py` – LaneAnalyzer / IntersectionAnalyzer
| Item | Detail |
|---|---|
| Smoothing | Sliding window over last K frames |
| Density | `vehicle_count / max_vehicles` (capped at 1.0) |
| Wait time | Accumulated seconds at red/yellow with vehicles present |
| Priority score | Weighted sum of density + wait + queue growth |

### 3.4 `src/traffic_signal_controller.py` – TrafficSignalController
| Item | Detail |
|---|---|
| Modes | `rule_based`, `rl_agent`, `manual` |
| Phase sequence | green → yellow (transition) → red / next green |
| Emergency | Ambulance pre-empts current green immediately |
| Empty skip | Lane with ≤ threshold vehicles skips early |
| Green duration | Min 5 s, max 60 s, scaled by density |

### 3.5 `src/reinforcement_learning.py` – RL Agents
| Item | Detail |
|---|---|
| Algorithms | Q-Learning (tabular) and DQN (PyTorch) |
| State | 13 features: density×4, ambulance×4, green_lane_norm, elapsed_frac, wait×3 |
| Actions | 6: switch to lane 0/1/2/3, extend green, keep green |
| Reward | –wait penalty –queue penalty –idle penalty +ambulance bonus |
| Environment | `TrafficEnvironment` (synthetic, no SUMO needed for training) |

### 3.6 `src/sumo_integration.py` – SUMOIntegration
| Item | Detail |
|---|---|
| Interface | TraCI (SUMO's Python API) |
| Control | `set_green_lane()` → SUMO phase override |
| Observations | Vehicle counts, mean speed, occupancy, ambulance detection |
| Lifecycle | `start()` → `step()` loop → `close()` |

### 3.7 `src/dashboard.py` – Dashboard
| Item | Detail |
|---|---|
| Framework | Streamlit |
| Layout | 4-column lane panels + header metrics |
| Updates | 2 Hz polling of shared `DashboardState` |
| Features | Video frames, signal icons, ambulance alerts, decision log, RL chart |

---

## 4. Data Flow

```
Frame N arrives from camera / SUMO
   │
   ├─► VehicleDetector.detect()
   │       └─► FrameDetectionResult (counts, ambulance_count, annotated_frame)
   │
   ├─► IntersectionAnalyzer.update(counts, ambu_flags)
   │       └─► per-lane density, wait, score updated
   │
   ├─► AmbulanceDetector.update(ambu_counts)
   │       └─► emergency lanes confirmed / cleared
   │
   └─► TrafficSignalController.tick()
           ├─► check ambulance → emergency switch?
           ├─► check empty lane → early skip?
           ├─► max green reached → rule/RL choice?
           └─► SignalDecision emitted → signal hardware / SUMO
```

---

## 5. State Machine (Signal Controller)

```
         ┌────────────────────────────────────────┐
         │                GREEN                   │
         │  (active lane receiving green signal)  │
         └──┬──────────────────────────────────┬──┘
            │ max_time OR empty skip OR         │ ambulance pre-empt
            │ ambulance pre-empt                │ (immediate)
            ▼                                  ▼
         ┌─────────┐                      ┌─────────┐
         │ YELLOW  │                      │ YELLOW  │
         │ (3 s)   │                      │ (3 s)   │
         └────┬────┘                      └────┬────┘
              │ yellow expires                  │
              ▼                                ▼
         ┌─────────┐                      ┌─────────┐
         │   RED   │ ◄──────────────────► │  GREEN  │
         │ (all)   │   switch to next      │ (new)   │
         └─────────┘                      └─────────┘
```

---

## 6. RL Design Detail

### State Vector (13 features)
```
Index  Feature                    Range
-----  -------------------------  -------
0-3    Normalised density per lane  [0, 1]
4-7    Ambulance present per lane   {0, 1}
8      Current green lane / 3       [0, 1]
9      Elapsed green / max_green    [0, 1]
10-12  Normalised wait time (lanes 0-2) [0, 1]
```

### Action Space (6 actions)
```
Action  Meaning
------  --------------------------------
0       Switch green to Lane 0 (North)
1       Switch green to Lane 1 (South)
2       Switch green to Lane 2 (East)
3       Switch green to Lane 3 (West)
4       Extend current green by +5 s
5       Keep current green (no-op)
```

### Reward Function
```
r = –0.1 × Σ(wait_times)
  – 0.5 × (total_vehicles / max_vehicles)
  – 2.0 × (green_lane_empty)
  + 5.0 × (ambulance_lane_is_green)
  – 10.0 × (ambulance_present AND ambulance_lane_not_green)
```

---

## 7. Performance Targets
| Metric | Target |
|---|---|
| Vehicle detection accuracy | > 85 % |
| Ambulance detection accuracy | > 95 % |
| Dashboard frame rate | ≥ 15 FPS |
| RL convergence | < 500 episodes |
| Average waiting time reduction | ≥ 20 % vs fixed-timing |
