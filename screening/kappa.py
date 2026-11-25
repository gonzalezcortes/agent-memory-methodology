"""Acuerdo entre los dos LLMs (kappa de Cohen) y contra la validación humana.

Uso:
  python screening/kappa.py screen            # LLM-A vs LLM-B en include/exclude/uncertain
  python screening/kappa.py code              # kappa por eje (código primario)
  python screening/kappa.py human             # humano vs cada LLM y vs consenso (muestra de 50)
Salidas: results/screening/kappa_<etapa>.json y .csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_config, norm_decision, path, read_csv_any, write_json  # noqa: E402

PROVIDERS = ["openai", "anthropic"]


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def kappa_block(a, b, labels=None):
    pairs = [(x, y) for x, y in zip(a, b) if x not in ("", "error") and y not in ("", "error")]
    if len(pairs) < 2:
        return {"n": len(pairs), "kappa": None, "agreement": None}
    x, y = zip(*pairs)
    labs = labels or sorted(set(x) | set(y))
    k = cohen_kappa_score(x, y, labels=labs)
    return {"n": len(pairs), "kappa": None if k != k else round(float(k), 3),   # NaN -> None
            "agreement": round(sum(i == j for i, j in pairs) / len(pairs), 3),
            "labels": labs, "confusion": confusion_matrix(x, y, labels=labs).tolist()}


def interp(k):
    if k is None:
        return "n/a"
    return ("poor" if k < 0 else "slight" if k <= .2 else "fair" if k <= .4 else
            "moderate" if k <= .6 else "substantial" if k <= .8 else "almost perfect")


def main():
    cfg = load_config()
    out = path(cfg, "screening_out")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "code", "human", "tiebreak"])
    args = ap.parse_args()
    res, rows_out = {}, []

    if args.stage == "screen":
        rows = read_csv(out / "screening_results.csv")
        a = [r["openai_decision"] for r in rows]
        b = [r["anthropic_decision"] for r in rows]
        res["three_class"] = kappa_block(a, b, ["include", "exclude", "uncertain"])
        bin_ = lambda v: v if v in ("", "error") else ("include" if v == "include" else "not_include")
        res["binary_include_vs_rest"] = kappa_block([bin_(v) for v in a], [bin_(v) for v in b],
                                                    ["include", "not_include"])
        res["consensus_counts"] = {k: sum(r["consensus"] == k for r in rows)
                                   for k in ("include", "exclude", "human_review")}
        for k, v in res.items():
            if isinstance(v, dict) and "kappa" in v:
                rows_out.append({"comparison": k, "n": v["n"], "kappa": v["kappa"],
                                 "agreement": v["agreement"], "interpretation": interp(v["kappa"])})

    elif args.stage == "code":
        rows = read_csv(out / "coding_results.csv")
        axes = [c[len("agree_"):] for c in rows[0] if c.startswith("agree_")]
        ks = []
        for ax in axes:
            v = kappa_block([r[f"openai_{ax}"] for r in rows], [r[f"anthropic_{ax}"] for r in rows])
            res[ax] = v
            if v["kappa"] is not None:
                ks.append(v["kappa"])
            rows_out.append({"comparison": ax, "n": v["n"], "kappa": v["kappa"],
                             "agreement": v["agreement"], "interpretation": interp(v["kappa"])})
        res["mean_kappa_over_axes"] = round(sum(ks) / len(ks), 3) if ks else None
        rows_out.append({"comparison": "MEAN", "n": "", "kappa": res["mean_kappa_over_axes"],
                         "agreement": "", "interpretation": interp(res["mean_kappa_over_axes"])})

    elif args.stage == "tiebreak":
        # (a) muestra ciega de conflictos resueltos por el 3er LLM; (b) todos los conflictos donde
        # también hay decisión humana en conflicts_for_human.csv
        tb = {r["uid"]: norm_decision(r["llm_tiebreak"]) for r in read_csv_any(out / "tiebreak_results.csv")}
        comps = {}
        sp = out / "tiebreak_validation_sample.csv"
        if sp.exists():
            comps["human_vs_tiebreak_blind_sample"] = [
                (norm_decision(r["human_decision"]), tb.get(r["uid"], "")) for r in read_csv_any(sp)
                if norm_decision(r.get("human_decision")) in ("include", "exclude")]
        cp = out / "conflicts_for_human.csv"
        if cp.exists():
            comps["human_vs_tiebreak_all_conflicts"] = [
                (norm_decision(r["human_decision"]), tb.get(r["uid"], "")) for r in read_csv_any(cp)
                if norm_decision(r.get("human_decision")) in ("include", "exclude")
                and tb.get(r["uid"]) in ("include", "exclude")]
        if not any(comps.values()):
            sys.exit("Todavía no hay decisiones humanas para comparar con el tiebreak.")
        for name, pairs in comps.items():
            pairs = [(h, t) for h, t in pairs if t in ("include", "exclude")]
            if not pairs:
                continue
            v = kappa_block([h for h, _ in pairs], [t for _, t in pairs], ["include", "exclude"])
            res[name] = v
            rows_out.append({"comparison": name, "n": v["n"], "kappa": v["kappa"],
                             "agreement": v["agreement"], "interpretation": interp(v["kappa"])})

    else:  # human
        hs = read_csv_any(out / "human_validation_sample.csv")
        key = {r["uid"]: r for r in read_csv(out / "human_validation_key.csv")}
        done = [r for r in hs if r.get("human_decision", "").strip()]
        if not done:
            sys.exit("human_validation_sample.csv no tiene decisiones humanas todavía.")
        h = [r["human_decision"].strip().lower() for r in done]
        norm = lambda v: "include" if v == "include" else "not_include"
        for who in PROVIDERS + ["consensus"]:
            col = f"{who}_decision" if who != "consensus" else "consensus"
            llm = [key[r["uid"]][col] for r in done]
            llm = ["include" if v == "include" else ("not_include" if v not in ("", "error") else v) for v in llm]
            v = kappa_block([norm(x) for x in h], llm, ["include", "not_include"])
            res[f"human_vs_{who}"] = v
            rows_out.append({"comparison": f"human_vs_{who}", "n": v["n"], "kappa": v["kappa"],
                             "agreement": v["agreement"], "interpretation": interp(v["kappa"])})
        # sensibilidad/recall de los LLM respecto al humano (papers que el humano incluye)
        hinc = [r for r in done if r["human_decision"].strip().lower() == "include"]
        res["llm_consensus_recall_on_human_includes"] = (
            round(sum(key[r["uid"]]["consensus"] in ("include", "human_review") for r in hinc) / len(hinc), 3)
            if hinc else None)

    write_json(out / f"kappa_{args.stage}.json", res)
    with open(out / f"kappa_{args.stage}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "n", "kappa", "agreement", "interpretation"])
        w.writeheader()
        w.writerows(rows_out)
    for r in rows_out:
        print(r)


if __name__ == "__main__":
    main()
