"""Read per-model eval JSONs and produce a markdown comparison table."""
import argparse, json
from pathlib import Path


def fmt(val_dict, key):
    s = val_dict.get(key, {})
    if not s or s.get("n", 0) == 0:
        return "n/a"
    return f"{s['mean']:.3f} ± {s['std']:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="+", help="One or more eval JSON files")
    p.add_argument("--out", type=Path, default=Path("outputs/results_table.md"))
    args = p.parse_args()

    rows = []
    metrics_seen = []
    for fp in args.results:
        with open(fp) as f:
            data = json.load(f)
        name = fp.stem
        row = {"model": name}
        for k, v in data.items():
            if k.startswith("_"): continue
            row[k] = v
            if k not in metrics_seen:
                metrics_seen.append(k)
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        f.write("| Model | " + " | ".join(metrics_seen) + " |\n")
        f.write("|" + "---|" * (len(metrics_seen) + 1) + "\n")
        for r in rows:
            f.write(f"| {r['model']} | " + " | ".join(fmt(r, m) for m in metrics_seen) + " |\n")
    print(f"[saved] {args.out}")
    with open(args.out) as f:
        print(f.read())


if __name__ == "__main__":
    main()
