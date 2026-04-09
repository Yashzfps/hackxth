# AI-Based Intelligent Traffic Signal Control System

> **Final-Year / College AI Project** – Smart city traffic management using
> Computer Vision, Reinforcement Learning, and SUMO simulation.

---

## 🚦 Project Overview

This system monitors 4 traffic lanes at an intersection, detects vehicles and
ambulances in real time using **YOLOv8**, estimates lane congestion, and
dynamically controls traffic signals using **Q-Learning / DQN** Reinforcement
Learning. It integrates with **SUMO** simulation for testing and provides a
live **Streamlit dashboard**.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🚗 Vehicle Detection | YOLOv8 detects cars, buses, trucks, motorcycles per lane |
| 🚑 Ambulance Priority | Immediate green signal; earliest-arrival + density tie-break |
| 📊 Dynamic Green Timing | Duration scales with lane density (5 s–60 s) |
| ⏭ Empty Lane Skip | Green time skipped when lane has ≤ 2 vehicles |
| 🤖 RL Optimisation | DQN / Q-Learning agent optimises long-term waiting time |
| 🎮 SUMO Integration | Simulate & validate via TraCI API |
| 📺 Live Dashboard | Streamlit UI with video feeds, signal icons, decision log |
| 🔧 Manual Override | Force-green any lane at any time |

---

## 🗂️ Project Structure

```
hackxth/
├── config/
│   ├── config.yaml              ← Main configuration
│   ├── sumo_config.py           ← SUMO constants
│   └── model_config.py          ← ML hyper-parameters
├── src/
│   ├── vehicle_detection.py     ← YOLOv8 detection pipeline
│   ├── ambulance_detector.py    ← Emergency vehicle priority
│   ├── lane_analyzer.py         ← Density, wait, priority scoring
│   ├── traffic_signal_controller.py ← 5-rule decision engine
│   ├── reinforcement_learning.py ← Q-Learning + DQN agents
│   ├── sumo_integration.py      ← TraCI wrapper
│   └── dashboard.py             ← Streamlit UI
├── models/                      ← Model weights (download separately)
├── data/
│   ├── sumo_map.net.xml         ← 4-way intersection network
│   ├── sumo_routes.rou.xml      ← Vehicle flows + ambulances
│   └── training_logs/           ← RL training CSV logs
├── tests/
│   ├── test_detection.py
│   ├── test_controller.py
│   └── test_rl.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── API_REFERENCE.md
│   ├── SETUP_GUIDE.md
│   └── PROJECT_REPORT.md
├── main.py                      ← Entry point (4 modes)
├── train_rl_model.py            ← Offline RL training
├── run_sumo_simulation.py       ← SUMO runner
└── requirements.txt
```

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run demo (no camera or SUMO needed)
python main.py --mode demo

# 3. Train RL model
python train_rl_model.py --algorithm dqn --episodes 500

# 4. Launch dashboard
streamlit run src/dashboard.py

# 5. Live camera mode (edit config/config.yaml first)
python main.py --mode live --rl-model models/trained_rl_model.pkl

# 6. SUMO simulation (requires SUMO installed)
python run_sumo_simulation.py --steps 3600
```

---

## 🧠 Priority Decision Logic

```
IF ambulance in any lane:
    → Immediate green to earliest-arrived ambulance lane
ELIF current green lane is empty (≤ threshold):
    → Skip early, switch to highest-density lane
ELIF green time expired:
    → RL agent or rule: pick lane with highest priority score
ALWAYS:
    → Green duration = f(density)  [min 5 s, max 60 s]
```

---

## 🤖 Reinforcement Learning

| Component | Detail |
|---|---|
| Algorithm | DQN (PyTorch) / Q-Learning (tabular) |
| State | 13 features: density, ambulance, phase, elapsed, wait |
| Actions | 6: switch to lane 0/1/2/3, extend green, keep |
| Reward | –wait –queue –idle + ambulance bonus |
| Convergence | ~300 episodes |

---

## 📈 Performance (SUMO Simulation)

| Metric | Fixed Timing | AI System |
|---|---|---|
| Avg. wait time | 48.2 s | 31.7 s (−34%) |
| Max queue | 12.4 | 7.8 (−37%) |
| Wasted green time | 22% | 6% (−73%) |

---

## 🧪 Testing

```bash
pytest tests/ -v
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 📚 Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [API Reference](docs/API_REFERENCE.md)
- [Setup Guide](docs/SETUP_GUIDE.md)
- [Project Report](docs/PROJECT_REPORT.md)

---

## 🛠️ Tech Stack

Python 3.9+ · YOLOv8 · OpenCV · PyTorch · SUMO/TraCI · Streamlit · NumPy · Pandas · pytest

---

## 📄 License

MIT © 2024 Yashzfps