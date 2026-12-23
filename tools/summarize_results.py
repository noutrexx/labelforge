"""Collects every detector run under results/ into two tables.

results/ozet.csv        one row per run: label quality, test mAP, share of the upper bound
results/ozet_sinif.csv  test AP@0.5 per class for the seed-42 runs, with the gap to the upper bound

Also prints how label precision and recall rank against detector mAP.

Usage: python tools/summarize_results.py   (Python 3.12+, standard library only)
"""
import csv
import json
from statistics import correlation
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
NOISE = RESULTS / "04_noise" / "hata_deneyi_sonuclar.csv"   # per-run json files were not kept for notebook 04


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    runs = {}
    for f in sorted(RESULTS.glob("*/sonuc_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        assert r["deney"] not in runs, f"duplicate run: {r['deney']}"
        runs[r["deney"]] = r
    top = runs["ust_sinir"]

    rows = []
    for name, r in runs.items():
        q = r["etiket_kalitesi"]
        rows.append({"deney": name, "egitim_goruntu": r.get("egitim_goruntu", 15751),   # 01 did not record it
                     "etiket_precision": q["precision"], "etiket_recall": q["recall"],
                     "test_mAP50": r["test_mAP50"], "test_mAP50_95": r["test_mAP50_95"]})
    with open(NOISE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["deney"] not in runs:
                rows.append({"deney": r["deney"], "egitim_goruntu": int(float(r["egitim_goruntu"])),
                             "etiket_precision": float(r["etiket_precision"]), "etiket_recall": float(r["etiket_recall"]),
                             "test_mAP50": float(r["test_mAP50"]), "test_mAP50_95": float(r["test_mAP50_95"])})
    for r in rows:
        r["ust_sinirin_yuzdesi"] = round(100 * r["test_mAP50"] / top["test_mAP50"], 1)
    rows.sort(key=lambda r: (-r["test_mAP50"], r["deney"]))
    write(RESULTS / "ozet.csv", rows)

    seed42 = [n for n in runs if not n.endswith(("_s1", "_s2"))]
    seed42.sort(key=lambda n: -runs[n]["test_mAP50"])
    classes = []
    for c, ap in top["sinif_AP50"].items():
        row = {"sinif": c, **{n: runs[n]["sinif_AP50"].get(c, 0.0) for n in seed42}}
        for n in ("gdino", "owlv2"):
            row[f"{n}_fark"] = round(row[n] - ap, 4)
        classes.append(row)
    write(RESULTS / "ozet_sinif.csv", classes)
    print(f"{len(rows)} runs, {len(classes)} classes")

    # Seed-42 runs on the full image set: only the labels differ between them
    full = [r for r in rows if r["egitim_goruntu"] == 15751 and not r["deney"].endswith(("_s1", "_s2"))]
    for key in ("etiket_precision", "etiket_recall"):
        rho = correlation([r[key] for r in full], [r["test_mAP50"] for r in full], method="ranked")
        print(f"Spearman({key}, test_mAP50) = {rho:.2f} over {len(full)} runs")


if __name__ == "__main__":
    main()
