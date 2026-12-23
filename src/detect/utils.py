"""Small shared helpers for the notebooks: paths, drawing, timing."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def project_root() -> Path:
    """Repo root, whether called from notebooks/ or the root itself."""
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return here


ROOT = project_root()
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
WEIGHTS.mkdir(exist_ok=True)

# a qualitative palette with enough distinct colours for 15 classes
PALETTE = plt.get_cmap("tab20").colors


def draw_boxes(ax, boxes_xyxy, labels=None, names=None, scores=None, lw=1.0, fontsize=6,
               show_text=True):
    """Draw axis-aligned boxes (absolute xyxy) on a matplotlib axis."""
    boxes_xyxy = np.asarray(boxes_xyxy).reshape(-1, 4)
    labels = None if labels is None else np.asarray(labels)
    scores = None if scores is None else np.asarray(scores)
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        c = PALETTE[int(labels[i]) % len(PALETTE)] if labels is not None else "lime"
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=c, lw=lw))
        if show_text and labels is not None and names is not None:
            txt = names[int(labels[i])]
            if scores is not None:
                txt += f" {scores[i]:.2f}"
            ax.text(x1, y1 - 2, txt, color="white", fontsize=fontsize,
                    bbox=dict(facecolor=c, alpha=0.7, pad=0.5, lw=0))


def time_fn(fn, warmup: int = 2, runs: int = 5) -> tuple[float, float]:
    """Median and std latency of fn() in milliseconds."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.std(ts))


def n_params(module) -> float:
    """Parameter count in millions."""
    return sum(p.numel() for p in module.parameters()) / 1e6
