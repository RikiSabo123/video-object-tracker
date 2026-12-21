"""Timeline chart: how many objects of each class are visible over time."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402


def plot_timeline(timeline: dict[str, list[int]], fps: float, out_path: str | Path, top_k: int = 5) -> None:
    if not timeline:
        return
    top = sorted(timeline.items(), key=lambda kv: -sum(kv[1]))[:top_k]
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, counts in top:
        ax.plot([i / fps for i in range(len(counts))], counts, label=name, linewidth=1.6)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Objects in frame")
    ax.set_title("Objects detected over time")
    ax.legend()
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
