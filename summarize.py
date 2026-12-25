"""Collects results/raw/*.json into CSV tables (mean and standard deviation over seeds) and draws the figures."""
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "results" / "raw", ROOT / "results"


def read(pattern):
    return [json.loads(p.read_text())["results"] for p in sorted(RAW.glob(pattern))]


def mean_sd(values):
    return st.mean(values), st.stdev(values) if len(values) > 1 else 0.0


def table(runs, path, key):
    """One row per method, with mean and sd columns for every number in the results."""
    summary = {}
    for name in runs[0]:
        fields = [f for f, v in runs[0][name].items() if f != "sweep" and v is not None]
        summary[name] = {f: mean_sd([r[name][f] for r in runs]) for f in fields}
    fields = list(dict.fromkeys(f for row in summary.values() for f in row))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([key, "runs"] + [f"{f}_{s}" for f in fields for s in ("mean", "sd")])
        for name, row in summary.items():
            cells = [f"{v:.2f}" for f in fields for v in row[f]] if all(f in row for f in fields) else [
                (f"{row[f][i]:.2f}" if f in row else "") for f in fields for i in (0, 1)]
            w.writerow([name, len(runs)] + cells)
    return summary


def best_opponent(summary, kind):
    """The opponent strength with the highest mean validation accuracy. Test results are not used."""
    names = [n for n in summary if n.startswith(f"opponent, {kind}")]
    return max(names, key=lambda n: summary[n]["validation"][0])


def main():
    from make_figures import attack_figure, example_figure, shortcut_figure
    for d in ("mnist", "fashion"):
        s = table(read(f"attacks_{d}_seed*.json"), OUT / f"attacks_{d}.csv", "training")
        print(d, json.dumps(s, indent=1))
    example_figure()
    attack_figure({d: read(f"attacks_{d}_seed*.json") for d in ("mnist", "fashion")})
    s = table(read("shortcuts_seed*.json"), OUT / "shortcuts.csv", "training")
    chosen = {k: best_opponent(s, k) for k in ("varied", "biased")}
    (OUT / "chosen_opponents.json").write_text(json.dumps(chosen, indent=1))
    print(json.dumps(s, indent=1), chosen)
    shortcut_figure(read("shortcuts_seed*.json"), chosen["varied"])


if __name__ == "__main__":
    main()
