# Setup Guide

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.9+ |
| pip | 23+ |
| (Optional) SUMO | 1.18+ |
| (Optional) CUDA | 11.8+ (for GPU) |

---

## 1. Clone the Repository

```bash
git clone https://github.com/Yashzfps/hackxth.git
cd hackxth
```

---

## 2. Create a Virtual Environment

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

---

## 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU support**: Install the CUDA-enabled PyTorch wheel first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> pip install -r requirements.txt
> ```

---

## 4. Download YOLOv8 Weights

YOLOv8 weights are downloaded automatically on first use by `ultralytics`.
Alternatively, download manually:

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
mv yolov8n.pt models/yolov8n.pt
```

---

## 5. (Optional) Install SUMO

### Linux
```bash
sudo add-apt-repository ppa:sumo/stable
sudo apt-get update
sudo apt-get install sumo sumo-tools sumo-doc
echo 'export SUMO_HOME=/usr/share/sumo' >> ~/.bashrc
echo 'export PYTHONPATH=$SUMO_HOME/tools:$PYTHONPATH' >> ~/.bashrc
source ~/.bashrc
```

### macOS (Homebrew)
```bash
brew tap dlr-ts/sumo
brew install sumo
```

### Windows
Download from https://sumo.dlr.de/docs/Downloads.php and add
`%SUMO_HOME%\tools` to your `PYTHONPATH`.

---

## 6. Run the Demo (No Camera Required)

```bash
python main.py --mode demo
```

This runs a 60-second synthetic simulation and prints signal decisions to
the console.

---

## 7. Train the RL Model

```bash
# Quick DQN training (500 episodes, ~2 min on CPU)
python train_rl_model.py --algorithm dqn --episodes 500

# Faster tabular Q-Learning
python train_rl_model.py --algorithm q_learning --episodes 1000
```

Model saved to `models/trained_rl_model.pkl` (Q-Learning) or `.pt` (DQN).
Training rewards plot saved to `data/training_logs/`.

---

## 8. Start the Dashboard

```bash
streamlit run src/dashboard.py
# Open http://localhost:8501 in your browser
```

---

## 9. Live Camera Mode

Edit `config/config.yaml` → `intersection.lane_sources` to point to your
video files or camera indices, then:

```bash
python main.py --mode live
```

Use `--rl-model` to run with a trained model:

```bash
python main.py --mode live --rl-model models/trained_rl_model.pkl
```

---

## 10. SUMO Simulation

Ensure SUMO is installed and `$SUMO_HOME` is set, then:

```bash
python run_sumo_simulation.py --steps 3600
# Add --gui to open SUMO-GUI
python run_sumo_simulation.py --gui --steps 1800

# With RL model
python run_sumo_simulation.py --rl-model models/trained_rl_model.pkl
```

---

## 11. Run Tests

```bash
pytest tests/ -v
# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

---

## 12. Project Configuration

All tuneable parameters live in `config/config.yaml`:

| Section | Key parameters |
|---|---|
| `intersection` | `num_lanes`, `lane_sources` |
| `detection` | `model_path`, `confidence_threshold`, `roi` |
| `signal_controller` | `min_green_duration`, `max_green_duration`, `empty_lane_threshold` |
| `reinforcement_learning` | `algorithm`, `training_episodes`, `learning_rate` |
| `sumo` | `net_file`, `route_file`, `sumo_binary` |
| `dashboard` | `port`, `update_interval_ms` |

---

## 13. Directory Structure Quick Reference

```
hackxth/
├── config/          ← YAML + Python config files
├── src/             ← Core Python modules
├── models/          ← Model weights (download separately)
├── data/            ← SUMO maps, routes, training logs
├── tests/           ← pytest test suite
├── docs/            ← Documentation
├── main.py          ← Main entry point
├── train_rl_model.py ← RL training pipeline
├── run_sumo_simulation.py ← SUMO runner
└── requirements.txt
```
