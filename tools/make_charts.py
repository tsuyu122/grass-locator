"""Draw the pictures of the README into docs/.

    python tools/make_charts.py

docs/results.json holds the measured numbers. It is refreshed from data/result-*-window.json when
those exist (see tools/evaluate.py), so the charts can be redrawn without the captured data. The
"what it reads" picture also needs the game's jar.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator import pipeline  # noqa: E402
from locator.camera import Camera  # noqa: E402

DOCS = ROOT / "docs"
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, GOOD, REFUSED, WRONG = "#257de0", "#008a17", "#b4b4b4", "#ec4647"
SETS = [("test", "Held-out test, 1.21.1"), ("blocks", "Stone, deepslate, bedrock, netherrack"),
        ("v1132", "Version 1.13.2"), ("v1144", "Version 1.14.4"), ("v1152", "Version 1.15.2"),
        ("v1201", "Version 1.20.1"), ("v1212", "Version 1.21.2"), ("v1214", "Version 1.21.4")]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def bare(ax, keep=("bottom",)):
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)
        spine.set_color(GRID)
    ax.tick_params(length=0)


def measured():
    """{set: {correct, refused, wrong, total}}, updating docs/results.json."""
    store = DOCS / "results.json"
    results = json.loads(store.read_text()) if store.exists() else {}
    for name, _ in SETS:
        path = ROOT / "data" / f"result-{name}-window.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        count = lambda outcome: sum(r["outcome"] == outcome for r in rows)  # noqa: E731
        results[name] = {"correct": count("correct"), "refused": count("refused"),
                         "approximate": count("approx"), "wrong": count("WRONG"),
                         "total": len(rows)}
    store.write_text(json.dumps(results, indent=1) + "\n")
    return results


def results_chart(results):
    rows = [(label, results[name]) for name, label in SETS if name in results]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 1.5), dpi=160)
    kinds = [("correct", "Correct", GOOD), ("refused", "Refused (said it could not tell)", REFUSED),
             ("approximate", "Marked approximate", "#f2a600"), ("wrong", "Wrong answer", WRONG)]
    for y, (label, row) in enumerate(rows):
        left = 0.0
        for key, _, colour in kinds:
            share = 100 * row[key] / row["total"]
            if share:
                ax.barh(y, share, left=left, color=colour, height=0.55, edgecolor=SURFACE,
                        linewidth=1.5)
                left += share
        ax.text(101.5, y, f"{row['correct']} of {row['total']} correct, {row['wrong']} wrong",
                va="center", color=MUTED, fontsize=10)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    bare(ax, keep=())
    used = [k for k in kinds if any(row[k[0]] for _, row in rows) or k[0] == "wrong"]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in used], [t for _, t, _ in used],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(used), frameon=False,
              fontsize=10, handlelength=1, borderaxespad=0)
    fig.tight_layout()
    fig.savefig(DOCS / "results.png")
    plt.close(fig)


def blocks_needed_chart():
    blocks = np.arange(8, 41)
    false = pipeline.DEFAULT_SPACE * 4.0 ** -blocks
    needed = int(blocks[false <= 0.01][0])
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    ax.plot(blocks, false, color=BLUE, linewidth=2)
    ax.set_yscale("log")
    ax.axhline(0.01, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(8.2, 0.02, "answer only below 0.01", color=MUTED, fontsize=10)
    ax.plot(needed, pipeline.DEFAULT_SPACE * 4.0 ** -needed, "o", color=BLUE, markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.annotate(f"{needed} blocks are enough", (needed, pipeline.DEFAULT_SPACE * 4.0 ** -needed),
                xytext=(10, 8), textcoords="offset points", fontsize=11)
    ax.set_title("Wrong positions that would fit by pure chance, within 100 000 blocks of 0,0",
                 loc="left", fontsize=12, color=INK)
    ax.set_xlabel("blocks read without a mistake")
    ax.set_yticks([1e-9, 1e-5, 1e-1, 1e3, 1e7], ["0.000000001", "0.00001", "0.1", "1 000",
                                                  "10 000 000"])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    bare(ax)
    ax.tick_params(axis="y", colors=MUTED)
    fig.tight_layout()
    fig.savefig(DOCS / "blocks-needed.png")
    plt.close(fig)


def speed_chart(speeds):
    """speeds: [(label, billion candidates per second)]"""
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=160)
    for y, (_, value) in enumerate(speeds):
        ax.barh(y, value, color=BLUE, height=0.55)
        ax.text(value + 5, y, f"{value:,.0f}" if value >= 10 else f"{value:.1f}", va="center",
                fontsize=10, color=INK)
    ax.set_yticks(range(len(speeds)), [label for label, _ in speeds])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, max(v for _, v in speeds) * 1.12)
    ax.set_title("Billion positions tested per second (i5-12400F, RX 6750 XT)", loc="left",
                 fontsize=12, color=INK)
    bare(ax, keep=("left",))
    fig.tight_layout()
    fig.savefig(DOCS / "speed.png")
    plt.close(fig)


def reading_picture():
    """The example screenshot with every block the program read, and the turn it saw."""
    image = cv2.imread(str(DOCS / "example.jpg"))
    reading = pipeline.read_image(image, "1.21.1")
    camera = Camera.from_params(reading.params, image.shape[1], image.shape[0])
    overlay = (image * 0.8).astype(np.uint8)
    colours = {"grass": (255, 255, 255), "path": (0, 215, 255), "dirt": (80, 160, 255),
               "sand": (200, 80, 40)}
    for (dx, dz, level), penalties, surface in zip(reading.offsets, reading.penalties,
                                                   reading.surfaces):
        x, z = reading.reference + (dx, dz)
        y = level - (1 / 16 if surface == "path" else 0)
        square = np.array([(x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1)], float)
        pixels, _ = camera.project(square)
        cv2.polylines(overlay, [np.rint(pixels).astype(np.int32)], True, colours[surface], 2,
                      cv2.LINE_AA)
        # arrow from the block centre towards where the texture's "up" was found to point
        turn = int(np.argmin(penalties[0]))
        step = [(0, -0.3), (0.3, 0), (0, 0.3), (-0.3, 0)][turn]
        ends, _ = camera.project(np.array([(x + 0.5 - step[0], y, z + 0.5 - step[1]),
                                           (x + 0.5 + step[0], y, z + 0.5 + step[1])]))
        tail, head = np.rint(ends).astype(int)
        cv2.arrowedLine(overlay, tail.tolist(), head.tolist(), colours[surface], 2, cv2.LINE_AA,
                        tipLength=0.35)
    cv2.imwrite(str(DOCS / "reading.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    DOCS.mkdir(exist_ok=True)
    results_chart(measured())
    blocks_needed_chart()
    speed_chart([("CPU, Rust on 12 threads", 0.10), ("GPU, block by block", 72.0),
                 ("GPU, with the parity table", 408.0)])
    reading_picture()
    print("written to", DOCS)


if __name__ == "__main__":
    main()
