"""
trainer.py
==========
Main training loop that connects the ChromeDinoEnv game environment
to the DQNAgent.

Features
--------
- Full episode loop with step-by-step experience collection
- Real-time console stats (score, epsilon, loss, speed)
- CSV logging of every episode for later analysis
- Checkpoint saving every N episodes
- Best-model saving whenever a new high score is reached
- Resume training from existing checkpoint
- Optional headless mode for faster (no-window) training
"""

import os
import csv
import sys
import time
import logging
import datetime
from pathlib import Path
from typing import Optional

from src.env.chrome_env import ChromeDinoEnv
from src.ai.dqn_agent import DQNAgent
from src.training.plotter import LivePlotter

logger = logging.getLogger(__name__)


class Trainer:
    """
    Orchestrates training: environment ↔ agent loop, logging, checkpointing.

    Parameters
    ----------
    html_path          : str  — path to game.html
    n_episodes         : int  — total episodes to train for
    headless           : bool — run browser without a visible window
    frames_per_step    : int  — game frames advanced per agent action
    checkpoint_every   : int  — save checkpoint every N episodes
    log_every          : int  — print stats to console every N episodes
    resume_from        : str  — load checkpoint from this path before training
    model_dir          : str  — directory to save model checkpoints
    log_dir            : str  — directory for CSV training log
    live_plot          : bool — show a live matplotlib score graph
    """

    def __init__(
        self,
        html_path:        str  = "game.html",
        n_episodes:       int  = 2000,
        headless:         bool = False,
        frames_per_step:  int  = 4,
        checkpoint_every: int  = 50,
        log_every:        int  = 10,
        resume_from:      Optional[str] = None,
        model_dir:        str  = "models",
        log_dir:          str  = "logs",
        live_plot:        bool = True,
        # DQN hyperparameters (passed through to agent)
        lr:               float = 1e-3,
        gamma:            float = 0.99,
        epsilon_start:    float = 1.0,
        epsilon_min:      float = 0.01,
        epsilon_decay:    float = 0.995,
        batch_size:       int   = 64,
        buffer_capacity:  int   = 50_000,
        min_replay_size:  int   = 1_000,
        target_sync_freq: int   = 1_000,
    ):
        self.html_path        = html_path
        self.n_episodes       = n_episodes
        self.headless         = headless
        self.frames_per_step  = frames_per_step
        self.checkpoint_every = checkpoint_every
        self.log_every        = log_every
        self.resume_from      = resume_from
        self.model_dir        = Path(model_dir)
        self.log_dir          = Path(log_dir)
        self.live_plot        = live_plot

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.model_dir / "checkpoints").mkdir(exist_ok=True)

        # Build agent
        self.agent = DQNAgent(
            state_size       = ChromeDinoEnv.STATE_SIZE,
            n_actions        = ChromeDinoEnv.N_ACTIONS,
            lr               = lr,
            gamma            = gamma,
            epsilon_start    = epsilon_start,
            epsilon_min      = epsilon_min,
            epsilon_decay    = epsilon_decay,
            batch_size       = batch_size,
            buffer_capacity  = buffer_capacity,
            min_replay_size  = min_replay_size,
            target_sync_freq = target_sync_freq,
        )

        # Load existing checkpoint if requested
        if resume_from and Path(resume_from).exists():
            self.agent.load(resume_from)
            print(f"[RESUME] Loaded checkpoint: {resume_from}")
            print(f"         Episode: {self.agent.episode_count}  ε: {self.agent.epsilon:.4f}")

        # Stats tracking
        self.all_scores:   list = []
        self.all_rewards:  list = []
        self.best_score:   int  = 0
        self.csv_path = self.log_dir / "training_stats.csv"

        # CSV header
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "episode", "score", "total_reward", "steps",
                    "epsilon", "loss", "speed", "timestamp"
                ])

        # Optional live plotter
        self.plotter: Optional[LivePlotter] = None
        if live_plot:
            try:
                self.plotter = LivePlotter()
            except Exception as e:
                logger.warning("Live plot unavailable: %s", e)
                self.plotter = None

    # ──────────────────────────────────────────────────────────────
    # Main training entry point
    # ──────────────────────────────────────────────────────────────

    def train(self) -> None:
        """
        Run the full training loop.

        Each iteration:
          1. Reset the game → get initial state
          2. Loop: select action → step env → store transition → train step
          3. Log stats, decay epsilon, checkpoint
        """
        print("\n" + "=" * 65)
        print("  🦕  AI DINO TRAINING STARTED")
        print(f"  Episodes      : {self.n_episodes}")
        print(f"  Headless      : {self.headless}")
        print(f"  Frames/step   : {self.frames_per_step}")
        print(f"  Device        : {self.agent.device}")
        print("=" * 65 + "\n")

        env = ChromeDinoEnv(
            html_path       = self.html_path,
            headless        = self.headless,
            frames_per_step = self.frames_per_step,
        )

        start_ep    = self.agent.episode_count
        total_start = time.time()

        try:
            for ep in range(start_ep, start_ep + self.n_episodes):
                episode_reward, episode_steps, episode_loss_sum = self._run_episode(env, ep)

                # Decay epsilon after every episode
                self.agent.decay_epsilon()

                score = env._episode_score
                self.all_scores.append(score)
                self.all_rewards.append(episode_reward)
                avg_loss = episode_loss_sum / max(1, episode_steps)

                # Best model
                if score > self.best_score:
                    self.best_score = score
                    self.agent.save(str(self.model_dir / "best_model.pth"))

                # Periodic checkpoint
                if (ep + 1) % self.checkpoint_every == 0:
                    ckpt_path = self.model_dir / "checkpoints" / f"ep_{ep+1:05d}.pth"
                    self.agent.save(str(ckpt_path))

                # Console log
                if (ep + 1) % self.log_every == 0:
                    self._print_stats(ep, score, episode_reward, avg_loss, total_start)

                # CSV log
                self._log_csv(ep, score, episode_reward, episode_steps, avg_loss)

                # Live plot update
                if self.plotter:
                    self.plotter.update(self.all_scores)

        except KeyboardInterrupt:
            print("\n[STOPPED] Training interrupted by user.")
        finally:
            env.close()
            # Save final state
            final_path = str(self.model_dir / "final_model.pth")
            self.agent.save(final_path)
            print(f"\n[SAVED]  Final model → {final_path}")
            print(f"[BEST ]  Score: {self.best_score}  (saved to models/best_model.pth)")

            # Save final graph
            from src.training.plotter import save_graph
            graph_path = "graphs/performance.png"
            Path("graphs").mkdir(exist_ok=True)
            save_graph(self.all_scores, graph_path)
            print(f"[GRAPH]  Performance graph → {graph_path}")

            if self.plotter:
                self.plotter.close()

    # ──────────────────────────────────────────────────────────────
    # Single episode
    # ──────────────────────────────────────────────────────────────

    def _run_episode(self, env: ChromeDinoEnv, ep: int):
        """Run one complete episode. Returns (total_reward, steps, loss_sum)."""
        state = env.reset()
        total_reward = 0.0
        steps        = 0
        loss_sum     = 0.0
        done         = False

        while not done:
            # 1. Agent selects action
            action = self.agent.select_action(state, training=True)

            # 2. Advance game
            next_state, reward, done, info = env.step(action)

            # 3. Store transition
            self.agent.remember(state, action, reward, next_state, done)

            # 4. Train
            loss = self.agent.train_step()
            if loss is not None:
                loss_sum += loss

            # 5. Update HUD in browser (non-critical)
            if steps % 10 == 0:
                env.update_hud(
                    action  = action,
                    epsilon = self.agent.epsilon,
                    episode = ep + 1,
                    score   = info["score"],
                )

            state         = next_state
            total_reward += reward
            steps        += 1

        return total_reward, steps, loss_sum

    # ──────────────────────────────────────────────────────────────
    # Logging helpers
    # ──────────────────────────────────────────────────────────────

    def _print_stats(self, ep, score, reward, avg_loss, start_time) -> None:
        recent = self.all_scores[-10:]
        avg10  = sum(recent) / len(recent) if recent else 0
        elapsed = time.time() - start_time
        mins, secs = divmod(int(elapsed), 60)
        warmup_tag = " [WARMUP]" if self.agent.is_warming_up else ""

        bar_len   = 20
        fill      = int(bar_len * min(ep / max(1, self.n_episodes), 1.0))
        bar       = "█" * fill + "░" * (bar_len - fill)

        print(
            f"  Ep {ep+1:>5} [{bar}]  "
            f"Score: {score:>5}  "
            f"Avg10: {avg10:>6.1f}  "
            f"Best: {self.best_score:>5}  "
            f"ε: {self.agent.epsilon:.4f}  "
            f"Loss: {avg_loss:.4f}  "
            f"⏱ {mins:02d}:{secs:02d}"
            f"{warmup_tag}"
        )

    def _log_csv(self, ep, score, reward, steps, avg_loss) -> None:
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ep + 1, score, f"{reward:.2f}", steps,
                f"{self.agent.epsilon:.6f}", f"{avg_loss:.6f}",
                0.0,  # speed placeholder
                datetime.datetime.now().isoformat(timespec="seconds"),
            ])

    # ──────────────────────────────────────────────────────────────
    # Watch mode (evaluation — no training)
    # ──────────────────────────────────────────────────────────────

    def watch(self, model_path: str, n_episodes: int = 5) -> None:
        """
        Load a trained model and watch it play (no exploration, no training).

        Parameters
        ----------
        model_path : str — path to .pth checkpoint
        n_episodes : int — how many games to watch
        """
        self.agent.load(model_path)
        self.agent.set_eval_mode()

        print(f"\n[WATCH] Loading model: {model_path}")
        print(f"[WATCH] Running {n_episodes} evaluation episodes...")

        env = ChromeDinoEnv(
            html_path       = self.html_path,
            headless        = False,   # always visible in watch mode
            frames_per_step = self.frames_per_step,
        )
        scores = []
        try:
            for ep in range(n_episodes):
                state = env.reset()
                done  = False
                steps = 0
                while not done:
                    action = self.agent.select_action(state, training=False)
                    state, _, done, info = env.step(action)
                    env.update_hud(action=action, epsilon=0.0,
                                   episode=ep+1, score=info["score"])
                    steps += 1
                score = env._episode_score
                scores.append(score)
                print(f"  Episode {ep+1}: Score = {score}  Steps = {steps}")
        finally:
            env.close()

        if scores:
            print(f"\n  Average score : {sum(scores)/len(scores):.1f}")
            print(f"  Best score    : {max(scores)}")
