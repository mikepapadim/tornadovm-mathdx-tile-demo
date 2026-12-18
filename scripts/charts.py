"""Render results/bench.json as docs/race.svg: NVIDIA's C++ samples vs the same kernels in Java."""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root = pathlib.Path(__file__).resolve().parent.parent
bench = json.loads((root / "results" / "bench.json").read_text())
races = bench["races"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, axes = plt.subplots(len(races), 1, figsize=(11, 1.55 * len(races) + 1.4), facecolor="#0d1117")
nvidia, java, text, grey = "#76b900", "#f89820", "#e6edf3", "#8b949e"
for ax, race in zip(axes, races):
    ax.set_facecolor("#0d1117")
    cpp, jv = race["cpp_ms"], race["java_ms"]
    unit, scale = ("ms", 1.0) if cpp >= 1 else ("us", 1000.0)
    values = [cpp * scale, jv * scale]
    bars = ax.barh([1, 0], values, color=[nvidia, java], height=0.62)
    top = max(values) * 1.32
    ax.set_xlim(0, top)
    ax.set_yticks([1, 0], ["NVIDIA C++ sample", "Java (TornadoVM)"], color=text)
    for bar, v in zip(bars, values):
        ax.text(v + top * 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.1f} {unit}", va="center", color=text, fontweight="bold")
    speedup = cpp / jv
    ax.set_title(f"{race['name']}", color=text, loc="left", fontsize=13, fontweight="bold")
    ax.set_title(f"{race['detail']}   ·   Java {speedup:.2f}x faster", color=java, loc="right", fontsize=11)
    ax.tick_params(axis="x", colors=grey)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.suptitle(f"Same NVIDIA libraries, same GPU ({bench['gpu']}), kernel time: lower is better", color=grey, fontsize=11, y=0.02)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = root / "docs" / "race.svg"
fig.savefig(out, facecolor=fig.get_facecolor())
fig.savefig(out.with_suffix(".png"), facecolor=fig.get_facecolor(), dpi=130)
print("wrote", out, "and", out.with_suffix(".png"))
