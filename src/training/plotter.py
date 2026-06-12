"""
plotter.py
==========
Real-time and static performance visualisation for DQN training.

Two utilities:
  LivePlotter — updates a matplotlib window every N episodes during training.
  save_graph  — saves a polished static PNG of training performance.
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _moving_average(values: List[float], window: int) -> List[float]:
    """Compute a simple moving average."""
    if not values:
        return []
    result = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        result.append(sum(values[lo : i + 1]) / (i - lo + 1))
    return result


class LivePlotter:
    """
    Non-blocking matplotlib window that updates the score curve in real-time.

    Usage
    -----
        plotter = LivePlotter()
        for ep in training_loop:
            ...
            plotter.update(all_scores)
        plotter.close()
    """

    def __init__(self, update_every: int = 5, window_title: str = "Dino AI — Training"):
        try:
            import matplotlib
            matplotlib.use("TkAgg")          # non-blocking backend
            import matplotlib.pyplot as plt
            self.plt = plt
        except ImportError:
            raise ImportError("matplotlib is required for live plotting.")

        self.update_every = update_every
        self._call_count  = 0

        self.fig, self.ax = self.plt.subplots(figsize=(10, 4))
        self.fig.canvas.manager.set_window_title(window_title)
        self.fig.patch.set_facecolor("#1a1a2e")
        self.ax.set_facecolor("#0f0f1a")

        self.plt.ion()   # interactive (non-blocking) mode
        self.plt.tight_layout(pad=2.0)
        self.plt.show(block=False)

    def update(self, scores: List[float]) -> None:
        """Refresh the plot with the latest scores list."""
        self._call_count += 1
        if self._call_count % self.update_every != 0:
            return
        if len(scores) < 2:
            return

        try:
            self.ax.clear()
            episodes = list(range(1, len(scores) + 1))
            avg50    = _moving_average(scores, 50)

            self.ax.plot(episodes, scores,  color="#4466ff", alpha=0.4,
                         linewidth=0.8, label="Score")
            self.ax.plot(episodes, avg50,   color="#ff6644", linewidth=2.0,
                         label="Avg-50")

            self.ax.set_title("Training Performance", color="white", fontsize=13)
            self.ax.set_xlabel("Episode",     color="#aaaacc")
            self.ax.set_ylabel("Score",       color="#aaaacc")
            self.ax.tick_params(colors="#aaaacc")
            self.ax.legend(facecolor="#1a1a2e", labelcolor="white")
            for spine in self.ax.spines.values():
                spine.set_edgecolor("#333355")

            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        except Exception as e:
            logger.debug("LivePlotter update error: %s", e)

    def close(self) -> None:
        """Close the matplotlib window."""
        try:
            self.plt.close(self.fig)
        except Exception:
            pass


def save_graph(scores: List[float], output_path: str = "graphs/performance.png") -> None:
    """
    Save a polished static performance graph as a PNG file.

    Parameters
    ----------
    scores      : list of episode scores
    output_path : file path for the saved image
    """
    if not scores:
        logger.warning("No scores to plot.")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")          # non-interactive backend for saving
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        logger.error("matplotlib not installed — cannot save graph.")
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    episodes = list(range(1, len(scores) + 1))
    avg10    = _moving_average(scores, 10)
    avg50    = _moving_average(scores, 50)

    fig = plt.figure(figsize=(14, 8), facecolor="#1a1a2e")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── Top-left: raw scores + rolling averages ───────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#0f0f1a")
    ax1.plot(episodes, scores, color="#4466ff", alpha=0.3, linewidth=0.7, label="Score")
    ax1.plot(episodes, avg10,  color="#44ddff", linewidth=1.2, label="Avg-10")
    ax1.plot(episodes, avg50,  color="#ff6644", linewidth=2.0, label="Avg-50")

    # Shade under avg50
    ax1.fill_between(episodes, avg50, alpha=0.08, color="#ff6644")

    # Mark best episode
    best_ep = int(np.argmax(scores)) + 1
    best_sc = max(scores)
    ax1.axvline(best_ep, color="#00ff88", linestyle="--", linewidth=1, alpha=0.6)
    ax1.annotate(
        f"Best: {best_sc}",
        xy=(best_ep, best_sc), xytext=(best_ep + len(scores) * 0.02, best_sc * 0.9),
        color="#00ff88", fontsize=9,
        arrowprops=dict(arrowstyle="->", color="#00ff88"),
    )

    ax1.set_title("Episode Score Over Training", color="white", fontsize=13, pad=10)
    ax1.set_xlabel("Episode", color="#aaaacc")
    ax1.set_ylabel("Score",   color="#aaaacc")
    ax1.tick_params(colors="#aaaacc")
    ax1.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)
    for sp in ax1.spines.values(): sp.set_edgecolor("#333355")

    # ── Bottom-left: score distribution histogram ─────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#0f0f1a")
    ax2.hist(scores, bins=30, color="#4466ff", edgecolor="#222244", alpha=0.8)
    ax2.set_title("Score Distribution", color="white", fontsize=11)
    ax2.set_xlabel("Score",   color="#aaaacc")
    ax2.set_ylabel("Episodes", color="#aaaacc")
    ax2.tick_params(colors="#aaaacc")
    for sp in ax2.spines.values(): sp.set_edgecolor("#333355")

    # ── Bottom-right: best score per 100-episode bucket ───────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#0f0f1a")
    bucket = 100
    bests = []
    for i in range(0, len(scores), bucket):
        chunk = scores[i : i + bucket]
        bests.append(max(chunk))
    ax3.bar(range(1, len(bests) + 1), bests, color="#ff6644", alpha=0.8, edgecolor="#442200")
    ax3.set_title(f"Best Score per {bucket} Episodes", color="white", fontsize=11)
    ax3.set_xlabel(f"Bucket (×{bucket})", color="#aaaacc")
    ax3.set_ylabel("Best Score",          color="#aaaacc")
    ax3.tick_params(colors="#aaaacc")
    for sp in ax3.spines.values(): sp.set_edgecolor("#333355")

    # Summary text
    fig.text(
        0.5, 0.01,
        f"Total episodes: {len(scores)}  |  "
        f"Best: {best_sc}  |  "
        f"Final avg-50: {avg50[-1]:.1f}  |  "
        f"Final avg-10: {avg10[-1]:.1f}",
        ha="center", color="#aaaacc", fontsize=9,
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Performance graph saved → %s", output_path)
    print(f"[GRAPH]  Saved → {output_path}")
