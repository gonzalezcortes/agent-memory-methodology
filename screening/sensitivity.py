"""Sensitivity of the taxonomy to the inclusion route (no API calls).

Compares, axis by axis, the code distribution (split rule: 1 if both coders
agree, 0.5/0.5 if they disagree) in three sets:
  (a) all   : all coded papers (consensus + human + tie-break + refs.bib)
  (b) noTB  : without those included by the third LLM (tie-break)
  (c) core  : only two-LLM consensus + human decisions (no tie-break, no refs.bib)
Plus: (d) tie-break-only vs core (the most diagnostic comparison) and a variant
with agreed codes only, as a check of the split-rule effect.

Metrics per axis: share (%) by category, percentage-point difference vs (a),
Jensen-Shannon divergence (base 2, in [0, 1]) and Cramér's V (tie-break route
vs the rest, by category), and whether the most frequent reported category
(excluding NR) changes.

Writes results/screening/sensitivity.json, sensitivity_shares.csv, sensitivity_axes.csv.
Usage: python screening/sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from coding_utils import (ALL_FIELDS, AXIS_NAMES, LABELS, SO, dist,  # noqa: E402
                          jload, load_coding, weights)

SETS = {
    "all": lambda d: d,
    "noTB": lambda d: d[d.route != "tiebreak"],
    "core": lambda d: d[d.route.isin(["consensus", "human"])],
    "TBonly": lambda d: d[d.route == "tiebreak"],
}


def shares(s: pd.Series) -> pd.Series:
    return 100 * s / s.sum() if s.sum() else s


def top_reported(s: pd.Series) -> str:
    s = s.drop(labels=[c for c in ("NR",) if c in s.index])
    return s.idxmax()


def gap(s: pd.Series) -> float:
    """Diferencia (pp) entre las dos categorías reportadas más frecuentes."""
    v = s.drop(labels=[c for c in ("NR",) if c in s.index]).sort_values(ascending=False).values
    return float(v[0] - v[1]) if len(v) > 1 else float("nan")


def cramers_v(tab: np.ndarray) -> float:
    tab = tab[:, tab.sum(0) > 0]
    if tab.shape[1] < 2:
        return float("nan")
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def main():
    d = load_coding()
    groups = {k: f(d) for k, f in SETS.items()}
    n = {k: len(v) for k, v in groups.items()}
    rows, axes = [], []
    for f in ALL_FIELDS:
        D = {k: dist(g, f) for k, g in groups.items()}
        DA = {k: dist(g, f, agreed_only=True) for k, g in groups.items() if k in ("all", "core")}
        S = {k: shares(v) for k, v in D.items()}
        SA = {k: shares(v) for k, v in DA.items()}
        cats = list(D["all"].index)
        for c in cats:
            rows.append({"field": f, "code": c, "label": LABELS[f].get(c, c),
                         **{f"share_{k}": round(float(S[k].get(c, 0)), 2) for k in S},
                         "pp_noTB_vs_all": round(float(S["noTB"].get(c, 0) - S["all"].get(c, 0)), 2),
                         "pp_core_vs_all": round(float(S["core"].get(c, 0) - S["all"].get(c, 0)), 2),
                         "pp_TBonly_vs_core": round(float(S["TBonly"].get(c, 0) - S["core"].get(c, 0)), 2),
                         "share_all_agreed": round(float(SA["all"].get(c, 0)), 2)})
        vec = lambda s: np.array([s.get(c, 0.0) for c in cats], dtype=float)  # noqa: E731
        jsd = lambda a, b: float(jensenshannon(vec(a), vec(b), base=2) ** 2)  # noqa: E731
        w = weights(d, f)
        istb = (d.route == "tiebreak").values
        tab = np.vstack([w[istb].sum().values, w[~istb].sum().values])
        maxpp = lambda a, b: float(max(abs(vec(S[a]) - vec(S[b]))))  # noqa: E731
        axes.append({
            "field": f, "name": AXIS_NAMES[f],
            "top_all": top_reported(D["all"]), "top_noTB": top_reported(D["noTB"]),
            "top_core": top_reported(D["core"]), "top_TBonly": top_reported(D["TBonly"]),
            "top_all_agreed": top_reported(DA["all"]),
            "top_changes": int(len({top_reported(D[k]) for k in ("all", "noTB", "core")}) > 1),
            "maxpp_noTB_vs_all": round(maxpp("noTB", "all"), 2),
            "maxpp_core_vs_all": round(maxpp("core", "all"), 2),
            "maxpp_TBonly_vs_core": round(maxpp("TBonly", "core"), 2),
            "maxpp_agreed_vs_split": round(float(max(abs(vec(SA["all"]) - vec(S["all"])))), 2),
            "jsd_noTB_vs_all": round(jsd(D["noTB"], D["all"]), 4),
            "jsd_core_vs_all": round(jsd(D["core"], D["all"]), 4),
            "jsd_TBonly_vs_core": round(jsd(D["TBonly"], D["core"]), 4),
            "cramers_v_TB_vs_rest": round(cramers_v(tab), 3),
            "top2_gap_pp_max": round(max(gap(S[k]) for k in ("all", "noTB", "core")), 2),
            "nr_share_all": round(float(S["all"].get("NR", 0)), 1),
            "nr_share_TBonly": round(float(S["TBonly"].get("NR", 0)), 1),
            "nr_share_core": round(float(S["core"].get("NR", 0)), 1),
        })
    ax = pd.DataFrame(axes)
    pd.DataFrame(rows).to_csv(SO / "sensitivity_shares.csv", index=False)
    ax.to_csv(SO / "sensitivity_axes.csv", index=False)

    # Calidad del tiebreak en la muestra ciega (filas = humano, columnas = 3er LLM)
    kt = jload(SO / "kappa_tiebreak.json") or {}
    blk = next((kt[k] for k in kt if k.endswith("_vs_tiebreak_blind_sample")), {})
    tb_q = {}
    if blk:
        labs, cm = blk["labels"], blk["confusion"]
        ii, ee = labs.index("include"), labs.index("exclude")
        tb_inc = cm[ii][ii] + cm[ee][ii]
        tb_q = {"n": blk["n"], "kappa": blk["kappa"], "agreement": blk["agreement"],
                "tb_include": tb_inc, "tb_include_human_agrees": cm[ii][ii],
                "tb_include_precision": round(cm[ii][ii] / tb_inc, 3) if tb_inc else None,
                "tb_include_rate": round(tb_inc / blk["n"], 3),
                "human_include_rate": round((cm[ii][ii] + cm[ii][ee]) / blk["n"], 3)}
    summary = {
        "n": n, "split_rule": "agreed code weight 1; disagreement 0.5/0.5",
        "max_jsd_noTB_vs_all": float(ax.jsd_noTB_vs_all.max()),
        "max_jsd_core_vs_all": float(ax.jsd_core_vs_all.max()),
        "max_jsd_TBonly_vs_core": float(ax.jsd_TBonly_vs_core.max()),
        "max_pp_noTB_vs_all": float(ax.maxpp_noTB_vs_all.max()),
        "max_pp_core_vs_all": float(ax.maxpp_core_vs_all.max()),
        "max_pp_TBonly_vs_core": float(ax.maxpp_TBonly_vs_core.max()),
        "max_cramers_v": float(ax.cramers_v_TB_vs_rest.max()),
        "n_top_changes": int(ax.top_changes.sum()),
        "fields_top_changes": ax.loc[ax.top_changes == 1, "field"].tolist(),
        "field_max_pp_core": ax.loc[ax.maxpp_core_vs_all.idxmax(), "field"],
        "tiebreak_blind_sample": tb_q,
    }
    (SO / "sensitivity.json").write_text(json.dumps({"summary": summary, "axes": axes}, indent=2), encoding="utf-8")


    print(json.dumps(summary, indent=2))
    print(ax[["field", "top_all", "top_core", "top_TBonly", "maxpp_noTB_vs_all", "maxpp_core_vs_all",
              "maxpp_TBonly_vs_core", "jsd_core_vs_all", "jsd_TBonly_vs_core", "cramers_v_TB_vs_rest",
              "nr_share_core", "nr_share_TBonly"]].to_string(index=False))
    print(f"\nOutputs: {SO / 'sensitivity.json'}, sensitivity_axes.csv, sensitivity_shares.csv")


if __name__ == "__main__":
    main()
