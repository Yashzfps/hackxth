"""
ML / RL model hyper-parameters and architecture configuration.
"""

# ── YOLOv8 Detection ──────────────────────────────────────────────────────────
YOLO_MODEL_PATH: str = "models/yolov8n.pt"
YOLO_CONFIDENCE: float = 0.45
YOLO_IOU: float = 0.50
YOLO_DEVICE: str = "cpu"          # "cuda" for GPU
YOLO_IMG_SIZE: int = 640

# COCO class IDs considered as vehicles
VEHICLE_CLASS_IDS: list = [2, 3, 5, 7]  # car, motorcycle, bus, truck
# Class names that indicate an ambulance
AMBULANCE_CLASS_NAMES: list = ["ambulance"]

# ── Q-Learning Hyper-parameters ───────────────────────────────────────────────
Q_LEARNING_ALPHA: float = 0.1       # learning rate
Q_LEARNING_GAMMA: float = 0.95      # discount factor
Q_LEARNING_EPSILON_START: float = 1.0
Q_LEARNING_EPSILON_MIN: float = 0.05
Q_LEARNING_EPSILON_DECAY: float = 0.995

# ── DQN Hyper-parameters ──────────────────────────────────────────────────────
DQN_HIDDEN_LAYERS: list = [128, 64]  # neurons in each hidden layer
DQN_LEARNING_RATE: float = 1e-3
DQN_GAMMA: float = 0.95
DQN_EPSILON_START: float = 1.0
DQN_EPSILON_MIN: float = 0.05
DQN_EPSILON_DECAY: float = 0.995
DQN_REPLAY_BUFFER_SIZE: int = 10_000
DQN_BATCH_SIZE: int = 64
DQN_TARGET_UPDATE_FREQ: int = 100    # steps between target-net syncs

# ── State / Action Spaces ─────────────────────────────────────────────────────
# State vector layout (13 features):
#   [density_0, density_1, density_2, density_3,
#    ambulance_0, ambulance_1, ambulance_2, ambulance_3,
#    current_green_lane (0-3),
#    elapsed_green_fraction (0-1),
#    norm_wait_0, norm_wait_1, norm_wait_2]
STATE_SIZE: int = 13

# Actions:
#   0-3 → switch green to lane 0/1/2/3
#   4   → extend current green by 5 s
#   5   → keep current green (no change)
ACTION_SIZE: int = 6

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPISODES: int = 500
MAX_STEPS_PER_EPISODE: int = 200
SAVE_MODEL_EVERY: int = 50          # episodes

MODEL_SAVE_PATH: str = "models/trained_rl_model.pkl"
SCALER_SAVE_PATH: str = "models/scaler.pkl"
LOG_DIR: str = "data/training_logs"
