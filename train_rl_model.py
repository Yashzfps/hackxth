"""
train_rl_model.py
=================
Offline RL training pipeline for the traffic signal controller.

The training uses :class:`TrafficEnvironment` (a lightweight synthetic
simulator) so no cameras or SUMO installation is required.

Usage
-----
  python train_rl_model.py                          # DQN with defaults
  python train_rl_model.py --algorithm q_learning   # tabular Q-Learning
  python train_rl_model.py --episodes 300 --lr 5e-4
  python train_rl_model.py --config config/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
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


def train(
    algorithm: str = "dqn",
    episodes: int = 500,
    max_steps: int = 200,
    lr: float = 1e-3,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    batch_size: int = 64,
    replay_size: int = 10_000,
    target_update: int = 100,
    save_path: str = "models/trained_rl_model.pkl",
    log_dir: str = "data/training_logs",
    save_every: int = 50,
    seed: int = 42,
) -> None:
    from src.reinforcement_learning import TrafficEnvironment, create_agent

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    env = TrafficEnvironment(seed=seed)

    agent_kwargs: dict = dict(
        state_size=env.state_size,
        action_size=env.action_size,
        learning_rate=lr,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
    )
    if algorithm == "dqn":
        agent_kwargs.update(
            replay_buffer_size=replay_size,
            batch_size=batch_size,
            target_update_freq=target_update,
        )

    agent = create_agent(algorithm, **agent_kwargs)
    logger.info(
        "Training %s | episodes=%d | max_steps=%d | lr=%g",
        algorithm.upper(), episodes, max_steps, lr,
    )

    all_rewards: list[float] = []
    log_file = os.path.join(log_dir, f"training_{algorithm}_{int(time.time())}.csv")

    with open(log_file, "w", encoding="utf-8") as lf:
        lf.write("episode,reward,epsilon,steps\n")

        for ep in range(1, episodes + 1):
            state = env.reset()
            ep_reward = 0.0
            step = 0

            while step < max_steps:
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                ep_reward += reward

                if algorithm == "dqn":
                    agent.remember(state, action, reward, next_state, done)
                    agent.learn()
                else:
                    agent.learn(state, action, reward, next_state, done)

                state = next_state
                step += 1
                if done:
                    break

            agent.decay_epsilon()
            all_rewards.append(ep_reward)

            lf.write(f"{ep},{ep_reward:.4f},{agent.epsilon:.4f},{step}\n")

            if ep % 10 == 0:
                recent = np.mean(all_rewards[-10:])
                logger.info(
                    "Episode %4d/%d | reward=%.2f | avg10=%.2f | ε=%.4f",
                    ep, episodes, ep_reward, recent, agent.epsilon,
                )

            if ep % save_every == 0:
                agent.save(save_path)

    # Final save
    agent.save(save_path)
    logger.info("Training complete. Model saved to '%s'.", save_path)
    logger.info("Training log saved to '%s'.", log_file)

    # Quick summary plot
    _plot_rewards(all_rewards, log_dir, algorithm)


def _plot_rewards(rewards: list[float], log_dir: str, algorithm: str) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(rewards, alpha=0.4, label="Episode reward")
        window = min(20, len(rewards))
        if window > 1:
            ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(range(window - 1, len(rewards)), ma, label=f"{window}-ep moving avg")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total reward")
        ax.set_title(f"RL Training Rewards ({algorithm.upper()})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = os.path.join(log_dir, f"rewards_{algorithm}.png")
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        logger.info("Reward plot saved to '%s'.", path)
    except Exception as exc:
        logger.warning("Could not create reward plot: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL traffic signal controller")
    parser.add_argument("--algorithm", choices=["dqn", "q_learning"], default="dqn")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-size", type=int, default=10_000)
    parser.add_argument("--target-update", type=int, default=100)
    parser.add_argument("--save-path", default="models/trained_rl_model.pkl")
    parser.add_argument("--log-dir", default="data/training_logs")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=None, help="Override from config YAML")
    args = parser.parse_args()

    # Optionally load from config YAML
    if args.config:
        cfg = _load_config(args.config)
        rl_cfg = cfg.get("reinforcement_learning", {})
        args.algorithm = rl_cfg.get("algorithm", args.algorithm)
        args.episodes = rl_cfg.get("training_episodes", args.episodes)
        args.lr = rl_cfg.get("learning_rate", args.lr)
        args.save_path = rl_cfg.get("save_path", args.save_path)
        args.log_dir = rl_cfg.get("log_dir", args.log_dir)

    train(
        algorithm=args.algorithm,
        episodes=args.episodes,
        max_steps=args.max_steps,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        batch_size=args.batch_size,
        replay_size=args.replay_size,
        target_update=args.target_update,
        save_path=args.save_path,
        log_dir=args.log_dir,
        save_every=args.save_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
