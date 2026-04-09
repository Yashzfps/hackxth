"""
reinforcement_learning.py
=========================
Q-Learning and Deep Q-Network (DQN) agents for traffic signal control.

State vector (13 features)
--------------------------
  [density_0, density_1, density_2, density_3,
   ambulance_0, ambulance_1, ambulance_2, ambulance_3,
   current_green_lane_norm,
   elapsed_green_fraction,
   norm_wait_0, norm_wait_1, norm_wait_2]

Actions (6)
-----------
  0–3 : switch green to lane 0 / 1 / 2 / 3
  4   : extend current green by +5 s
  5   : keep current green (no-op)

Reward
------
  r = – (sum of waiting times) – α × idle_green_penalty + β × ambulance_bonus
"""

from __future__ import annotations

import logging
import os
import pickle
import random
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional PyTorch import
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available – DQN agent disabled, using Q-Learning only.")


# ===========================================================================
# Traffic Environment (standalone simulation for RL training)
# ===========================================================================

class TrafficEnvironment:
    """
    Lightweight simulated traffic environment for RL training.

    Simulates 4 lanes with random vehicle arrivals and departures.
    No actual video/YOLO needed – suitable for offline training.
    """

    NUM_LANES = 4
    MAX_VEHICLES = 20
    MIN_GREEN = 5
    MAX_GREEN = 60
    YELLOW_DURATION = 3
    ARRIVAL_RATE = 0.3      # vehicles per step per lane (Poisson mean)
    DEPARTURE_RATE = 0.5    # vehicles departing per step when green

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        self._counts = self.rng.integers(0, 8, size=self.NUM_LANES).astype(float)
        self._wait_times = np.zeros(self.NUM_LANES)
        self._ambulance = np.zeros(self.NUM_LANES)
        self._green_lane = 0
        self._elapsed = 0.0
        self._step_count = 0
        # random ambulance spawning
        if self.rng.random() < 0.1:
            lane = int(self.rng.integers(0, self.NUM_LANES))
            self._ambulance[lane] = 1.0
        return self._get_state()

    # ------------------------------------------------------------------
    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Execute one simulation step.

        Parameters
        ----------
        action : int  0-5 (see module docstring).

        Returns
        -------
        (next_state, reward, done)
        """
        self._step_count += 1

        # ── Interpret action ────────────────────────────────────────
        if action < self.NUM_LANES:
            new_green = action
        elif action == 4:                       # extend
            new_green = self._green_lane
            self._elapsed += 5.0
        else:                                   # keep (no-op)
            new_green = self._green_lane

        switched = new_green != self._green_lane
        if switched:
            self._elapsed = 0.0
            self._green_lane = new_green

        # ── Traffic flow ────────────────────────────────────────────
        for lane in range(self.NUM_LANES):
            # Arrivals (Poisson)
            arrivals = self.rng.poisson(self.ARRIVAL_RATE)
            self._counts[lane] = min(
                self._counts[lane] + arrivals, self.MAX_VEHICLES
            )
            # Departures only from green lane
            if lane == self._green_lane:
                departures = min(
                    self.rng.poisson(self.DEPARTURE_RATE),
                    self._counts[lane],
                )
                self._counts[lane] -= departures
                self._wait_times[lane] = 0.0
            else:
                self._wait_times[lane] += 1.0

        self._elapsed += 1.0

        # ── Ambulance lifecycle ─────────────────────────────────────
        for lane in range(self.NUM_LANES):
            if self._ambulance[lane] == 1.0 and lane == self._green_lane:
                # Ambulance clears when its lane is green
                if self.rng.random() < 0.4:
                    self._ambulance[lane] = 0.0
        # Random new ambulance spawn
        if self.rng.random() < 0.02:
            lane = int(self.rng.integers(0, self.NUM_LANES))
            self._ambulance[lane] = 1.0

        # ── Reward ──────────────────────────────────────────────────
        total_wait = float(np.sum(self._wait_times))
        queue_penalty = float(np.sum(self._counts)) / self.MAX_VEHICLES
        idle_penalty = 2.0 if self._counts[self._green_lane] == 0 else 0.0
        ambu_bonus = 5.0 if (
            self._ambulance[self._green_lane] == 1.0
        ) else 0.0
        ambu_penalty = 10.0 if (
            np.any(self._ambulance > 0) and self._ambulance[self._green_lane] == 0.0
        ) else 0.0

        reward = (
            -0.1 * total_wait
            - 0.5 * queue_penalty
            - idle_penalty
            + ambu_bonus
            - ambu_penalty
        )

        done = self._step_count >= 200
        return self._get_state(), float(reward), done

    # ------------------------------------------------------------------
    def _get_state(self) -> np.ndarray:
        densities = self._counts / self.MAX_VEHICLES
        elapsed_frac = min(self._elapsed / self.MAX_GREEN, 1.0)
        green_norm = self._green_lane / (self.NUM_LANES - 1)
        wait_norm = np.clip(self._wait_times[:3] / 120.0, 0, 1)
        state = np.concatenate([
            densities,
            self._ambulance,
            [green_norm, elapsed_frac],
            wait_norm,
        ])
        return state.astype(np.float32)

    @property
    def state_size(self) -> int:
        return 13

    @property
    def action_size(self) -> int:
        return 6


# ===========================================================================
# Q-Learning Agent (tabular – discretised state)
# ===========================================================================

class QLearningAgent:
    """
    Tabular Q-Learning agent with discretised state space.

    Suitable for quick experimentation without GPU.

    Parameters
    ----------
    state_size : int
    action_size : int
    learning_rate : float
    gamma : float  discount factor
    epsilon_start / epsilon_min / epsilon_decay : float  ε-greedy schedule
    n_bins : int  bins per continuous state feature
    """

    def __init__(
        self,
        state_size: int = 13,
        action_size: int = 6,
        learning_rate: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        n_bins: int = 5,
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_bins = n_bins

        # Q-table: dict mapping discrete-state tuple → Q-values array
        self.q_table: Dict[tuple, np.ndarray] = {}
        self.bins = [np.linspace(0, 1, n_bins) for _ in range(state_size)]

        # Metrics
        self.episode_rewards: List[float] = []
        self.training_steps: int = 0

    # ------------------------------------------------------------------
    def _discretise(self, state: np.ndarray) -> tuple:
        return tuple(
            int(np.digitize(s, b) - 1)
            for s, b in zip(state, self.bins)
        )

    def _get_q(self, dstate: tuple) -> np.ndarray:
        if dstate not in self.q_table:
            self.q_table[dstate] = np.zeros(self.action_size)
        return self.q_table[dstate]

    def choose_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        dstate = self._discretise(np.asarray(state))
        return int(np.argmax(self._get_q(dstate)))

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float:
        ds = self._discretise(np.asarray(state))
        dns = self._discretise(np.asarray(next_state))
        q = self._get_q(ds)
        q_next = self._get_q(dns)
        target = reward + (0 if done else self.gamma * np.max(q_next))
        error = target - q[action]
        q[action] += self.lr * error
        self.training_steps += 1
        return float(abs(error))

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, f)
        logger.info("Q-table saved to '%s'.", path)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data.get("epsilon", self.epsilon_min)
        logger.info("Q-table loaded from '%s'.", path)


# ===========================================================================
# DQN Agent
# ===========================================================================

if _TORCH_AVAILABLE:

    class _QNetwork(nn.Module):
        def __init__(self, state_size: int, action_size: int, hidden: List[int]) -> None:
            super().__init__()
            layers: List[nn.Module] = []
            in_dim = state_size
            for h in hidden:
                layers += [nn.Linear(in_dim, h), nn.ReLU()]
                in_dim = h
            layers.append(nn.Linear(in_dim, action_size))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            return self.net(x)

    class DQNAgent:
        """
        Deep Q-Network agent using experience replay and a target network.

        Parameters
        ----------
        state_size : int
        action_size : int
        hidden_layers : list[int]
        learning_rate : float
        gamma : float
        epsilon_start / epsilon_min / epsilon_decay : float
        replay_buffer_size : int
        batch_size : int
        target_update_freq : int  steps between target-network syncs
        device : str  "cpu" | "cuda"
        """

        def __init__(
            self,
            state_size: int = 13,
            action_size: int = 6,
            hidden_layers: Optional[List[int]] = None,
            learning_rate: float = 1e-3,
            gamma: float = 0.95,
            epsilon_start: float = 1.0,
            epsilon_min: float = 0.05,
            epsilon_decay: float = 0.995,
            replay_buffer_size: int = 10_000,
            batch_size: int = 64,
            target_update_freq: int = 100,
            device: str = "cpu",
        ) -> None:
            self.state_size = state_size
            self.action_size = action_size
            self.gamma = gamma
            self.epsilon = epsilon_start
            self.epsilon_min = epsilon_min
            self.epsilon_decay = epsilon_decay
            self.batch_size = batch_size
            self.target_update_freq = target_update_freq
            self.device = torch.device(device)

            hidden = hidden_layers or [128, 64]
            self.policy_net = _QNetwork(state_size, action_size, hidden).to(self.device)
            self.target_net = _QNetwork(state_size, action_size, hidden).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()

            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
            self.loss_fn = nn.SmoothL1Loss()

            self.replay_buffer: Deque[Tuple[Any, ...]] = deque(maxlen=replay_buffer_size)
            self.training_steps: int = 0
            self.episode_rewards: List[float] = []
            self.losses: List[float] = []

        # --------------------------------------------------------------
        def choose_action(self, state: np.ndarray) -> int:
            if random.random() < self.epsilon:
                return random.randrange(self.action_size)
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                q_values = self.policy_net(s)
            return int(q_values.argmax(dim=1).item())

        def remember(
            self,
            state: np.ndarray,
            action: int,
            reward: float,
            next_state: np.ndarray,
            done: bool,
        ) -> None:
            self.replay_buffer.append((state, action, reward, next_state, done))

        def learn(self) -> Optional[float]:
            if len(self.replay_buffer) < self.batch_size:
                return None
            batch = random.sample(self.replay_buffer, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)

            s = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
            a = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
            r = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
            ns = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
            d = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

            q_vals = self.policy_net(s).gather(1, a)
            with torch.no_grad():
                q_next = self.target_net(ns).max(1)[0].unsqueeze(1)
            q_target = r + self.gamma * q_next * (1 - d)

            loss = self.loss_fn(q_vals, q_target)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
            self.optimizer.step()

            self.training_steps += 1
            if self.training_steps % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            loss_val = float(loss.item())
            self.losses.append(loss_val)
            return loss_val

        def decay_epsilon(self) -> None:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        def save(self, path: str) -> None:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(
                {
                    "policy_state_dict": self.policy_net.state_dict(),
                    "target_state_dict": self.target_net.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "epsilon": self.epsilon,
                },
                path,
            )
            logger.info("DQN model saved to '%s'.", path)

        def load(self, path: str) -> None:
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
            self.target_net.load_state_dict(checkpoint["target_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
            logger.info("DQN model loaded from '%s'.", path)

else:  # pragma: no cover
    class DQNAgent:  # type: ignore[no-redef]
        """Stub when PyTorch is not available."""
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required for DQNAgent.")


# ===========================================================================
# Factory
# ===========================================================================

def create_agent(algorithm: str = "dqn", **kwargs: Any):
    """
    Factory function to instantiate the appropriate RL agent.

    Parameters
    ----------
    algorithm : str  ``"dqn"`` or ``"q_learning"``
    **kwargs       Forwarded to the agent constructor.
    """
    algorithm = algorithm.lower()
    if algorithm == "dqn":
        if not _TORCH_AVAILABLE:
            logger.warning("PyTorch unavailable – falling back to Q-Learning.")
            return QLearningAgent(**{
                k: v for k, v in kwargs.items()
                if k in QLearningAgent.__init__.__code__.co_varnames
            })
        return DQNAgent(**kwargs)
    if algorithm in ("q_learning", "qlearning"):
        return QLearningAgent(**kwargs)
    raise ValueError(f"Unknown algorithm '{algorithm}'. Choose 'dqn' or 'q_learning'.")
