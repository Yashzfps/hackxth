# API Reference

## `src.vehicle_detection`

### `class Detection`
```
Detection(class_id, class_name, confidence, bbox, is_ambulance=False)
```
Single detection result.

| Attribute | Type | Description |
|---|---|---|
| `class_id` | int | COCO class index |
| `class_name` | str | Human-readable class label |
| `confidence` | float | Detection confidence [0,1] |
| `bbox` | tuple(int,int,int,int) | (x1,y1,x2,y2) pixels |
| `is_ambulance` | bool | True if this is an ambulance |
| `center` | tuple(int,int) | Computed bounding-box centre |

---

### `class FrameDetectionResult`
```
FrameDetectionResult(lane_id, frame_index, detections, annotated_frame)
```
| Attribute | Type | Description |
|---|---|---|
| `vehicle_count` | int | Total detected vehicles |
| `ambulance_count` | int | Number of ambulances detected |
| `annotated_frame` | ndarray\|None | Frame with boxes drawn |

---

### `class VehicleDetector`
```python
VehicleDetector(model_path, confidence, iou, device,
                vehicle_class_ids, ambulance_keywords, roi)
```

**Methods**

| Method | Returns | Description |
|---|---|---|
| `detect(frame, lane_id, frame_index, draw)` | `FrameDetectionResult` | Run detection on a BGR frame |
| `release()` | None | Free model resources |

---

## `src.ambulance_detector`

### `class AmbulanceDetector`
```python
AmbulanceDetector(num_lanes, confirmation_frames, clearance_timeout)
```

**Methods**

| Method | Returns | Description |
|---|---|---|
| `update(ambulance_counts)` | None | Feed new-frame ambulance counts |
| `has_ambulance(lane_id)` | bool | Check single lane |
| `get_priority_lane(densities)` | int\|None | Highest-priority emergency lane |
| `get_status_dict()` | dict | Serialisable status |
| `reset()` | None | Clear all state |

**Properties**

| Property | Type | Description |
|---|---|---|
| `any_ambulance_present` | bool | At least one lane has ambulance |
| `active_ambulance_lanes` | list[int] | All lanes with active ambulances |

---

## `src.lane_analyzer`

### `class LaneAnalyzer`
```python
LaneAnalyzer(lane_id, lane_name, max_vehicles, smoothing_window,
             density_thresholds)
```

**Methods**

| Method | Description |
|---|---|
| `update(vehicle_count, ambulance_present)` | Feed new observation |
| `set_signal(state, green_duration)` | Update signal state |
| `priority_score(weights)` | Compute priority score |
| `get_status()` | Return `LaneStatus` snapshot |
| `reset()` | Clear accumulated state |

**Properties**: `smoothed_count`, `smoothed_density`, `congestion_level`,
`wait_time`, `green_time_remaining`, `is_empty`, `queue_growth_rate`

---

### `class IntersectionAnalyzer`
Manages a list of `LaneAnalyzer` instances.

| Method | Description |
|---|---|
| `update(vehicle_counts, ambulance_flags)` | Update all lanes |
| `set_signal(lane_id, state, green_duration)` | Set one lane's signal |
| `get_all_statuses()` | List of `LaneStatus` |
| `densities()` | List of float densities |
| `priority_scores(weights)` | List of float scores |
| `highest_priority_lane(weights)` | Index of highest priority lane |
| `reset()` | Reset all lanes |

---

## `src.traffic_signal_controller`

### `class TrafficSignalController`
```python
TrafficSignalController(intersection, ambulance_detector, rl_agent, config)
```

**Methods**

| Method | Returns | Description |
|---|---|---|
| `tick()` | `SignalDecision`\|None | Evaluate and possibly switch signal |
| `force_green(lane_id, duration)` | `SignalDecision` | Manual override |

**Properties**: `active_lane`, `phase`, `decisions`, `mode`

---

## `src.reinforcement_learning`

### `class TrafficEnvironment`
```python
TrafficEnvironment(seed)
```
Synthetic traffic simulator for offline RL training.

| Method | Returns | Description |
|---|---|---|
| `reset()` | ndarray[13] | Reset; return initial state |
| `step(action)` | (ndarray, float, bool) | (next_state, reward, done) |

---

### `class QLearningAgent`
```python
QLearningAgent(state_size, action_size, learning_rate, gamma,
               epsilon_start, epsilon_min, epsilon_decay, n_bins)
```

| Method | Returns | Description |
|---|---|---|
| `choose_action(state)` | int | ε-greedy action selection |
| `learn(state, action, reward, next_state, done)` | float | TD error |
| `decay_epsilon()` | None | Apply ε decay |
| `save(path)` | None | Pickle Q-table |
| `load(path)` | None | Restore Q-table |

---

### `class DQNAgent`
Same interface as `QLearningAgent` plus:

| Method | Returns | Description |
|---|---|---|
| `remember(state, action, reward, next_state, done)` | None | Store transition |
| `learn()` | float\|None | Sample batch and update network |

---

### `create_agent(algorithm, **kwargs)`
Factory function. Returns `DQNAgent` or `QLearningAgent`.

---

## `src.sumo_integration`

### `class SUMOIntegration`
```python
SUMOIntegration(net_file, route_file, sumo_binary, step_length,
                junction_id, traffic_light_id, lane_ids,
                ambulance_type_id)
```

| Method | Returns | Description |
|---|---|---|
| `start(port, gui)` | bool | Launch SUMO + connect TraCI |
| `connect(host, port)` | bool | Connect to running SUMO |
| `close()` | None | Disconnect + terminate |
| `step()` | None | Advance simulation by one step |
| `get_lane_metrics()` | list[LaneMetrics] | Per-lane stats |
| `get_vehicle_counts()` | list[int] | Vehicle counts by lane |
| `get_ambulance_counts()` | list[int] | Ambulance counts by lane |
| `set_green_lane(lane_index, duration)` | None | Override signal phase |
| `set_yellow_lane(lane_index)` | None | Set yellow phase |
| `add_vehicle(vid, route_id, vtype, depart)` | bool | Insert vehicle |

---

## `src.dashboard`

### `class DashboardState`
Thread-safe container for UI data.

| Method | Description |
|---|---|
| `update_lane(LaneDashboardData)` | Update a lane's data |
| `snapshot()` | Return copy for UI thread |

### `build_dashboard(state)`
Starts the Streamlit UI. Blocks until closed.
