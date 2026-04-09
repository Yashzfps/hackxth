"""
tests/test_rl.py
================
Unit tests for the RL module: TrafficEnvironment, QLearningAgent, DQNAgent.
"""

import numpy as np
import pytest

from src.reinforcement_learning import (
    QLearningAgent,
    TrafficEnvironment,
    create_agent,
)

try:
    from src.reinforcement_learning import DQNAgent, _TORCH_AVAILABLE
except ImportError:
    _TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# TrafficEnvironment tests
# ---------------------------------------------------------------------------

class TestTrafficEnvironment:
    def _make(self) -> TrafficEnvironment:
        return TrafficEnvironment(seed=42)

    def test_reset_returns_state(self):
        env = self._make()
        state = env.reset()
        assert state.shape == (13,)

    def test_step_returns_tuple(self):
        env = self._make()
        env.reset()
        next_state, reward, done = env.step(0)
        assert next_state.shape == (13,)
        assert isinstance(reward, float)
        assert isinstance(done, bool)

    def test_done_after_max_steps(self):
        env = self._make()
        env.reset()
        done = False
        for _ in range(200):
            _, _, done = env.step(5)
        assert done is True

    def test_state_in_valid_range(self):
        env = self._make()
        state = env.reset()
        # Density features (indices 0-3) should be in [0, 1]
        assert all(0.0 <= v <= 1.0 for v in state[:4])

    def test_all_actions_accepted(self):
        env = self._make()
        for action in range(env.action_size):
            env.reset()
            _, reward, _ = env.step(action)
            assert isinstance(reward, float)

    def test_state_size_and_action_size(self):
        env = self._make()
        assert env.state_size == 13
        assert env.action_size == 6


# ---------------------------------------------------------------------------
# QLearningAgent tests
# ---------------------------------------------------------------------------

class TestQLearningAgent:
    def _make(self) -> QLearningAgent:
        return QLearningAgent(
            state_size=13,
            action_size=6,
            learning_rate=0.1,
            gamma=0.95,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.9,
            n_bins=5,
        )

    def test_choose_action_range(self):
        agent = self._make()
        state = np.zeros(13, dtype=np.float32)
        for _ in range(20):
            action = agent.choose_action(state)
            assert 0 <= action < 6

    def test_learn_updates_q_table(self):
        agent = self._make()
        state = np.zeros(13, dtype=np.float32)
        next_state = np.ones(13, dtype=np.float32) * 0.5
        error = agent.learn(state, 0, -1.0, next_state, False)
        assert isinstance(error, float)
        assert len(agent.q_table) > 0

    def test_epsilon_decays(self):
        agent = self._make()
        eps_before = agent.epsilon
        agent.decay_epsilon()
        assert agent.epsilon < eps_before

    def test_epsilon_minimum_floor(self):
        agent = self._make()
        for _ in range(1000):
            agent.decay_epsilon()
        assert agent.epsilon >= agent.epsilon_min

    def test_save_and_load(self, tmp_path):
        agent = self._make()
        state = np.zeros(13, dtype=np.float32)
        next_s = np.ones(13, dtype=np.float32) * 0.3
        agent.learn(state, 1, 2.0, next_s, False)
        save_file = str(tmp_path / "qmodel.pkl")
        agent.save(save_file)

        agent2 = self._make()
        agent2.load(save_file)
        assert len(agent2.q_table) == len(agent.q_table)

    def test_full_episode(self):
        """Smoke test: run a complete episode without errors."""
        env = TrafficEnvironment(seed=0)
        agent = self._make()
        state = env.reset()
        total_reward = 0.0
        for _ in range(50):
            action = agent.choose_action(state)
            next_s, reward, done = env.step(action)
            agent.learn(state, action, reward, next_s, done)
            state = next_s
            total_reward += reward
            if done:
                break
        assert isinstance(total_reward, float)


# ---------------------------------------------------------------------------
# DQNAgent tests (skipped if PyTorch not available)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
class TestDQNAgent:
    def _make(self) -> "DQNAgent":
        return DQNAgent(
            state_size=13,
            action_size=6,
            hidden_layers=[32, 16],
            learning_rate=1e-3,
            gamma=0.95,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.9,
            replay_buffer_size=500,
            batch_size=32,
            target_update_freq=10,
            device="cpu",
        )

    def test_choose_action_range(self):
        agent = self._make()
        state = np.zeros(13, dtype=np.float32)
        for _ in range(20):
            action = agent.choose_action(state)
            assert 0 <= action < 6

    def test_remember_and_learn(self):
        agent = self._make()
        state = np.zeros(13, dtype=np.float32)
        next_s = np.ones(13, dtype=np.float32) * 0.5
        for _ in range(40):
            agent.remember(state, 0, -1.0, next_s, False)
        loss = agent.learn()
        assert loss is not None
        assert isinstance(loss, float)

    def test_epsilon_decay(self):
        agent = self._make()
        eps_before = agent.epsilon
        agent.decay_epsilon()
        assert agent.epsilon < eps_before

    def test_save_and_load(self, tmp_path):
        agent = self._make()
        state = np.zeros(13, dtype=np.float32)
        next_s = np.ones(13, dtype=np.float32) * 0.3
        for _ in range(40):
            agent.remember(state, 1, 2.0, next_s, False)
        agent.learn()
        save_file = str(tmp_path / "dqn.pt")
        agent.save(save_file)

        agent2 = self._make()
        agent2.load(save_file)
        assert agent2.epsilon == agent.epsilon

    def test_full_episode(self):
        env = TrafficEnvironment(seed=1)
        agent = self._make()
        state = env.reset()
        for _ in range(50):
            action = agent.choose_action(state)
            next_s, reward, done = env.step(action)
            agent.remember(state, action, reward, next_s, done)
            if len(agent.replay_buffer) >= agent.batch_size:
                agent.learn()
            state = next_s
            if done:
                break


# ---------------------------------------------------------------------------
# Factory tests
# ---------------------------------------------------------------------------

class TestCreateAgent:
    def test_creates_q_learning(self):
        agent = create_agent("q_learning", state_size=13, action_size=6)
        assert isinstance(agent, QLearningAgent)

    def test_creates_dqn_or_fallback(self):
        agent = create_agent("dqn", state_size=13, action_size=6)
        if _TORCH_AVAILABLE:
            assert isinstance(agent, DQNAgent)
        else:
            assert isinstance(agent, QLearningAgent)

    def test_invalid_algorithm_raises(self):
        with pytest.raises(ValueError):
            create_agent("unknown_algo")
