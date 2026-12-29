"""The figure in the README, from the files `make study` and `make bench` write.

    python3 scripts/plot.py        (needs matplotlib)
"""

import argparse
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, RED, GREY, GREEN = "#1a73e8", "#d93025", "#5f6368", "#188038"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    for name, target in (("study.json", "make study"), ("traces.csv", "make study"), ("bench.json", "make bench")):
        if not (arguments.results / name).exists():
            raise SystemExit(f"{arguments.results / name} is missing: run `{target}` first")
    study = json.loads((arguments.results / "study.json").read_text())
    bench = json.loads((arguments.results / "bench.json").read_text())
    with open(arguments.results / "traces.csv") as handle:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    time = [row["time"] for row in rows]
    cart = study["cart_pole"]
    figure, ((position, force), (lean, speed)) = plt.subplots(2, 2, figsize=(13, 9.2))

    position.axhline(-cart["track"], color=GREY, lw=1, ls="--")
    position.text(3.95, -cart["track"] - 0.012, "end of the track", ha="right", va="top", fontsize=8.5, color=GREY)
    position.plot(time, [row["regulator_position"] for row in rows], color=RED, lw=2, label="Regulator, force clipped")
    position.plot(time, [row["predictive_position"] for row in rows], color=BLUE, lw=2, label="Predictive, knows the track")
    position.set_xlim(0, 4)
    position.set_xlabel("seconds")
    position.set_ylabel("cart position (m)")
    position.set_title("A move to the right that starts 2 cm from the left end")
    position.legend(frameon=False, fontsize=9, loc="center right")

    for limit in (-cart["force_limit"], cart["force_limit"]):
        force.axhline(limit, color=GREY, lw=1, ls="--")
    force.plot(time, [row["regulator_force"] for row in rows], color=RED, lw=1.8, label="Regulator, force clipped")
    force.plot(time, [row["predictive_force"] for row in rows], color=BLUE, lw=1.8, label="Predictive, knows the track")
    force.set_xlim(0, 2)
    force.set_xlabel("seconds")
    force.set_ylabel("force on the cart (N)")
    force.set_title("The forces they use (limit 10 N)")
    force.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.93))

    names = [name for name in cart["largest_lean"] if "80 steps" not in name]
    short = [name.replace("Predictive, ", "").replace(" steps ahead", " ahead").replace(", knows the track", ",\nknows the track").replace(", force clipped", ",\nforce clipped") for name in names]
    where = range(len(names))
    lean.bar([w - 0.2 for w in where], [cart["largest_lean"][n]["upright"] for n in names], 0.4, color="#a8c7fa", label="pole saved")
    lean.bar([w + 0.2 for w in where], [cart["largest_lean"][n]["on_track"] for n in names], 0.4, color=BLUE, label="pole saved and cart on the track")
    lean.set_xticks(list(where))
    lean.set_xticklabels(short, fontsize=7.5)
    lean.set_ylabel("largest starting lean (degrees)")
    lean.set_title("How far the pole may lean and still be saved")
    lean.legend(frameon=False, fontsize=9, loc="upper left")
    lean.set_ylim(0, 34)

    warm = [row for row in bench["rows"] if row["warm"]]
    horizons = [row["horizon"] for row in warm]
    for key, label, colour, mark in (("median_us", "median", BLUE, "o"), ("p99_us", "99 in 100 within", "#f29900", "s"), ("worst_us", "worst", RED, "^")):
        speed.plot(horizons, [row[key] for row in warm], color=colour, marker=mark, lw=2, label=label)
    speed.axhline(bench["control_period_us"], color=GREY, lw=1, ls="--")
    speed.text(horizons[0], bench["control_period_us"] * 0.8, "one control period (20 ms)", ha="left", va="top", fontsize=8.5, color=GREY)
    speed.set_xscale("log")
    speed.set_yscale("log")
    speed.set_xticks(horizons)
    speed.set_xticklabels([str(h) for h in horizons])
    speed.minorticks_off()
    speed.set_xlabel("steps planned ahead")
    speed.set_ylabel("microseconds per control step")
    speed.set_title("Time to plan, starting from the last plan")
    speed.legend(frameon=False, fontsize=9, loc="lower right")

    for axis in (position, force, lean, speed):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
