"""Descriptive analysis of the coding (no API calls).

Reads results/screening, results/search and results/bibliometrics.
Counting rule ("split rule"): a code agreed by both LLMs weighs 1; if they
disagree, 0.5 and 0.5. Writes tables, figures and CSV under results/analysis/.
Usage: python analysis/analyze_results.py   (after screening/sensitivity.py)
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from coding_utils import (AXIS_SHORT, ALL_FIELDS, AXES, AXIS_NAMES, BO, LABELS, METH, RO, SHORT, SO,  # noqa: E402
                          dist, fmt_int, jload, load_coding, weights)

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})
class Findings:
    """Collect named summary statistics and write them as JSON."""

    def __init__(self):
        self.data_plain = {}
        self.data_keyed = {}

    def plain(self, name, val):
        self.data_plain[name] = val

    def keyed(self, prefix, key, val):
        self.data_keyed.setdefault(prefix, {})[str(key)] = val

    def write(self, p):
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"plain": self.data_plain, "keyed": self.data_keyed}
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


FIG_W1, FIG_W2 = 3.45, 7.1  # single / double column (inches)
M = Findings()


def pct(x, tot, nd=1):
    return f"{100 * x / tot:.{nd}f}" if tot else "0"


def save(fig, name):
    fig.savefig(RO / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(RO / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def crosstab(d, f1, f2, drop_nr=True):
    w1, w2 = weights(d, f1), weights(d, f2)
    ct = pd.DataFrame(w1.values.T @ w2.values, index=w1.columns, columns=w2.columns)
    if drop_nr:
        ct = ct.drop(index=[c for c in ("NR",) if c in ct.index], columns=[c for c in ("NR",) if c in ct.columns])
    return ct


def heatmap(ct, f1, f2, name, title, w=FIG_W1, h=2.3):
    rowpct = ct.div(ct.sum(1).replace(0, np.nan), axis=0) * 100
    fig, ax = plt.subplots(figsize=(w, h))
    ax.imshow(rowpct.fillna(0).values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels([LABELS[f2].get(c, c) for c in ct.columns], rotation=40, ha="right")
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([f"{LABELS[f1].get(c, c)} (n={ct.loc[c].sum():.0f})" for c in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = rowpct.iloc[i, j]
            if not np.isnan(v) and v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if v > 55 else "black")
    ax.set_title(title)
    save(fig, name)
    return rowpct


def main():
    d = load_coding()
    N = len(d)
    recs = pd.read_csv(METH / "search" / "output" / "records_dedup.csv", dtype=str, keep_default_na=False)
    recs = recs.set_index("uid")
    M.plain("nCoded", fmt_int(N))
    M.plain("nCodedAbstract", fmt_int((d.text_source == "abstract").sum()))
    M.plain("nCodedFull", fmt_int((d.text_source == "fulltext_pdf").sum()))
    M.plain("pctCodedAbstract", pct((d.text_source == "abstract").sum(), N))
    nr = pd.read_csv(SO / "coding_not_retrieved.csv", dtype=str) if (SO / "coding_not_retrieved.csv").exists() else []
    M.plain("nNoText", fmt_int(len(nr)))
    for r, k in (("consensus", "Consensus"), ("human", "Human"), ("tiebreak", "Tiebreak"), ("bib", "Bib")):
        M.plain(f"nRoute{k}", fmt_int((d.route == r).sum()))

    # ---------------- años ----------------
    yr = d.year.fillna(0).astype(int)
    years = sorted(y for y in yr.unique() if y > 0)
    ycount = yr.value_counts()
    M.plain("yearMin", str(min(years)))
    M.plain("yearMax", str(max(years)))
    for y in years:
        M.keyed("yr", str(y), fmt_int(ycount.get(y, 0)))
    recent = ycount[[y for y in years if y >= 2025]].sum()
    M.plain("pctRecent", pct(recent, N, 0))
    if ycount.get(2024, 0):
        M.plain("growthTwentyFive", f"{ycount.get(2025, 0) / ycount.get(2024, 0):.1f}")
    M.plain("nYearUnknown", str(int((yr == 0).sum())))

    # contribución por año (fig)
    wct = weights(d, "CT")
    bins = ["\u22642023", "2024", "2025", "2026"]
    yb = yr.map(lambda y: "\u22642023" if 0 < y <= 2023 else str(y))
    fig, ax = plt.subplots(figsize=(FIG_W1, 1.9))
    bottom = np.zeros(len(bins))
    colors = {"system": "#3b6ea8", "benchmark": "#e1a03a", "survey": "#7a9e4a", "analysis": "#a35a8c"}
    for c in [c for c in LABELS["CT"] if c in wct.columns]:
        vals = np.array([wct.loc[yb == b, c].sum() for b in bins])
        ax.bar(bins, vals, bottom=bottom, label=LABELS["CT"][c], color=colors.get(c))
        bottom += vals
    for i, v in enumerate(bottom):
        ax.text(i, v + 15, f"{v:.0f}", ha="center", fontsize=6)
    ax.set_ylabel("Papers")
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.legend(frameon=False, fontsize=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Included papers by publication year and contribution type")
    save(fig, "fig_years")

    # ---------------- fuentes ----------------
    src_rows = []
    for u, o in zip(d.uid, d.origin):
        if str(o).startswith("other_sources"):
            src_rows.append(["other"])
        else:
            s = recs.loc[u, "sources"] if u in recs.index else ""
            src_rows.append([x for x in s.split(";") if x] or ["unknown"])
    src_n = {k: sum(k in r for r in src_rows) for k in ("openalex", "semanticscholar", "arxiv", "other")}
    single = sum(len(r) == 1 and r[0] != "other" for r in src_rows)
    for k, nm in (("openalex", "OpenAlex"), ("semanticscholar", "SemSch"), ("arxiv", "Arxiv"), ("other", "Other")):
        M.plain(f"nSrc{nm}", fmt_int(src_n[k]))
    M.plain("nSrcSingle", fmt_int(single))
    typ = pd.Series([recs.loc[u, "type"] if u in recs.index else "other sources" for u in d.uid]).replace("", "unknown")
    tcount = typ.value_counts()
    M.plain("pctPreprint", pct(tcount.get("preprint", 0), N, 0))

    # ---------------- distribuciones por eje ----------------
    dist_rows = []
    for f in ALL_FIELDS:
        s = dist(d, f)
        rep = s.drop(labels=[c for c in ("NR",) if c in s.index]).sum()
        k = SHORT[f]
        for c, v in s.items():
            dist_rows.append({"field": f, "axis": AXIS_NAMES[f], "code": c, "label": LABELS[f].get(c, c),
                              "n_weighted": round(float(v), 1), "pct_all": round(100 * v / N, 1),
                              "pct_reported": (round(100 * v / rep, 1) if c != "NR" and rep else None)})
            M.keyed("rn", f"{k}:{c}", fmt_int(v))
            M.keyed("rp", f"{k}:{c}", pct(v, N))
            if c != "NR":
                M.keyed("rr", f"{k}:{c}", pct(v, rep))
                M.keyed("ri", f"{k}:{c}", pct(v, rep, 0))
        M.keyed("rnr", k, pct(s.get("NR", 0), N, 0))
        M.keyed("ragree", k, f"{100 * d[f'agreeX_{f}'].mean():.0f}")
        M.keyed("rrep", k, fmt_int(rep))
    DD = pd.DataFrame(dist_rows)
    DD.to_csv(RO / "axis_distributions.csv", index=False)

    # 3x3 axis figure
    fig, axs = plt.subplots(3, 3, figsize=(FIG_W2, 4.6))
    for ax, f in zip(axs.flat, AXES):
        sub = DD[DD.field == f]
        cols = ["#bbbbbb" if c == "NR" else "#3b6ea8" for c in sub.code]
        ax.barh(range(len(sub)), sub.pct_all, color=cols)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub.label)
        ax.invert_yaxis()
        for i, v in enumerate(sub.pct_all):
            ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=5.5)
        ax.set_xlim(0, max(100, sub.pct_all.max() + 8) if sub.pct_all.max() > 85 else sub.pct_all.max() + 12)
        ax.set_title(f"{SHORT[f]}. {AXIS_NAMES[f]}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("% of papers")
    fig.tight_layout()
    save(fig, "fig_axes")

    # ---------------- hallazgos agregados ----------------
    s = dist(d, "F_forgetting")
    mech = sum(s.get(c, 0) for c in ("DECAY", "CACHE", "TASK", "LEARNED"))
    M.plain("pctForgetMech", pct(mech, N))
    M.plain("nForgetMech", fmt_int(mech))
    M.plain("pctForgetMechRep", pct(mech, s.drop("NR").sum(), 0))
    M.plain("pctForgetDecayCache", pct(s.get("DECAY", 0) + s.get("CACHE", 0), N))
    s = dist(d, "I_productive")
    meas = sum(s.get(c, 0) for c in ("TASK", "HUMAN", "ORG"))
    M.plain("pctProdMeasured", pct(meas, N, 0))
    M.plain("pctProdBeyondTask", pct(s.get("HUMAN", 0) + s.get("ORG", 0), N))
    M.plain("nOrgAgreed", str(int(((d.c1_I_productive == "ORG") & (d.c2_I_productive == "ORG")).sum())))
    M.plain("nOrgAny", str(int(((d.c1_I_productive == "ORG") | (d.c2_I_productive == "ORG")).sum())))
    s = dist(d, "G_scope")
    M.plain("pctSharedUser", pct(s.get("SHARED", 0) + s.get("USER", 0), N))
    s = dist(d, "PS")
    M.plain("pctIndustrial", pct(s.get("industrial", 0), N))
    M.plain("pctSimulated", pct(s.get("simulated-generic", 0), N, 0))
    # NR por fuente de texto (ejes A-H)
    nr_ab, nr_ft = [], []
    for f in AXES[:8]:
        nr_ab.append(dist(d[d.text_source == "abstract"], f).get("NR", 0) / (d.text_source == "abstract").sum())
        nr_ft.append(dist(d[d.text_source == "fulltext_pdf"], f).get("NR", 0) / max(1, (d.text_source == "fulltext_pdf").sum()))
    M.plain("pctNRabstract", f"{100 * np.mean(nr_ab):.0f}")
    M.plain("pctNRfull", f"{100 * np.mean(nr_ft):.0f}")
    M.plain("pctNRmean", f"{100 * np.mean([dist(d, f).get('NR', 0) / N for f in AXES[:8]]):.0f}")

    # ---------------- cruces ----------------
    ct_ab = crosstab(d, "A_content", "B_substrate")
    rp = heatmap(ct_ab, "A_content", "B_substrate", "fig_heat_AB", "Memory content x substrate (row %)")
    M.plain("pctSemanticGraph", f"{rp.loc['S', 'G']:.0f}")
    M.plain("pctProceduralCode", f"{rp.loc['P', 'CODE']:.0f}")
    M.plain("pctEpisodicText", f"{rp.loc['E', 'T']:.0f}")
    M.plain("pctEpisodicVector", f"{rp.loc['E', 'V']:.0f}")
    ct_de = crosstab(d, "D_retrieval", "E_update")
    rp = heatmap(ct_de, "D_retrieval", "E_update", "fig_heat_DE", "Retrieval x writing/updating (row %)")
    M.plain("pctGraphEvent", f"{rp.loc['GRAPH', 'EVENT']:.0f}")
    M.plain("pctSimRefl", f"{rp.loc['SIM', 'REFL']:.0f}")
    ct_pa = crosstab(d, "PS", "A_content")
    rp = heatmap(ct_pa, "PS", "A_content", "fig_heat_PSA", "Application setting x memory content (row %)")
    ct_pi = crosstab(d, "PS", "I_productive", drop_nr=False)
    ct_pi = ct_pi.drop(columns=[c for c in ("NR",) if c in ct_pi.columns])
    rp = heatmap(ct_pi, "PS", "I_productive", "fig_heat_PSI", "Application setting x productive impact (row %)")
    meas_cols = [c for c in ("TASK", "HUMAN", "ORG") if c in rp.columns]
    M.plain("pctIndustrialMeasured", f"{rp.loc['industrial', meas_cols].sum():.0f}")
    M.plain("pctSimulatedMeasured", f"{rp.loc['simulated-generic', meas_cols].sum():.0f}")
    M.plain("pctIndustrialHuman", f"{rp.loc['industrial', 'HUMAN']:.0f}" if "HUMAN" in rp.columns else "0")
    for nm, ct in (("A_x_B", ct_ab), ("D_x_E", ct_de), ("PS_x_A", ct_pa), ("PS_x_I", ct_pi)):
        ct.round(1).to_csv(RO / f"crosstab_{nm}.csv")

    # tendencia del contenido por año
    wa = weights(d, "A_content")
    fig, ax = plt.subplots(figsize=(FIG_W1, 1.9))
    yb2 = yb[yb.isin(bins)]
    for c in [c for c in LABELS["A_content"] if c != "NR"]:
        vals = [100 * wa.loc[yb == b, c].sum() / max(1, (yb == b).sum()) for b in bins]
        ax.plot(bins, vals, marker="o", ms=3, label=LABELS["A_content"][c])
    ax.set_ylabel("% of papers in year")
    ax.legend(frameon=False, fontsize=5.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Cognitive content by publication year")
    save(fig, "fig_content_trend")
    _ = yb2

    # ---------------- fiabilidad ----------------
    kc = jload(SO / "kappa_code.json") or {}
    cc = jload(SO / "code_model_comparison.json") or {}
    pairs = cc.get("pairs", {})
    pk = {"oa": next((k for k in pairs if k.startswith("openai_")), None),
          "an": next((k for k in pairs if k.startswith("anthropic_")), None),
          "rr": next((k for k in pairs if k.startswith("baseline_ref_")), None),
          "cc": next((k for k in pairs if k.startswith("baseline_cheap_")), None)}
    rel = []
    for f in ALL_FIELDS:
        key = {"CT": "contribution_type", "PS": "productive_setting"}.get(f, f)
        full = kc.get(f, {}).get("kappa")
        if full is None:
            full = cohen_kappa_score(d[f"c1_{f}"], d[f"c2_{f}"])
        row = {"field": f, "kappa_cheap_full": round(float(full), 3),
               "agree_cheap_full": round(float(d[f"agreeX_{f}"].mean()), 3)}
        for t_, k in pk.items():
            fd = pairs.get(k, {}).get("fields", {}).get(key, {}) if k else {}
            v = fd.get("kappa")
            # kappa indefinido (una sola categoría en ambos codificadores) -> n/a
            undefined = v is None or (isinstance(v, float) and np.isnan(v)) or (v == 0 and fd.get("agreement", 0) >= 0.999)
            row[f"kappa_{t_}"] = None if undefined else round(float(v), 3)
            row[f"para_{t_}"] = int(not undefined and v < 0.2 and fd.get("agreement", 0) >= 0.9)
        rel.append(row)
    R = pd.DataFrame(rel)
    R.to_csv(RO / "reliability.csv", index=False)
    means = {c: R[R.field.isin(AXES)][c].dropna().mean() for c in ("kappa_cheap_full", "kappa_oa", "kappa_an", "kappa_rr", "kappa_cc")}
    M.plain("kappaFullMeanAll", f"{means['kappa_cheap_full']:.2f}")
    M.plain("kappaFullCT", f"{R.set_index('field').loc['CT', 'kappa_cheap_full']:.2f}")
    M.plain("kappaFullPS", f"{R.set_index('field').loc['PS', 'kappa_cheap_full']:.2f}")
    if pk["rr"]:
        M.plain("kappaRefRefMean", f"{pairs[pk['rr']]['summary']['mean_kappa_axes']:.2f}")
    if pk["cc"]:
        M.plain("kappaLightLightSubMean", f"{pairs[pk['cc']]['summary']['mean_kappa_axes']:.2f}")
    if pk["oa"]:
        M.plain("kappaOAMean", f"{pairs[pk['oa']]['summary']['mean_kappa_axes']:.2f}")
    if pk["an"]:
        M.plain("kappaANMean", f"{pairs[pk['an']]['summary']['mean_kappa_axes']:.2f}")

    # tie-break + human validation of the screening
    ktj = jload(SO / "kappa_tiebreak.json") or {}
    kt = next((ktj[k] for k in ktj if k.endswith("_vs_tiebreak_blind_sample")), None)
    kh = jload(SO / "kappa_human.json") or {}
    hc = kh.get("human_vs_consensus")
    if hc:
        cm, labs = hc["confusion"], hc["labels"]
        i = labs.index("include")
        e = 1 - i
        M.plain("consensusPrecisionSample", pct(cm[i][i], cm[i][i] + cm[e][i], 0))
        M.plain("consensusRecallSample", pct(cm[i][i], cm[i][i] + cm[i][e], 0))

    # ---------------- bibliometría ----------------
    tp = BO / "topics_nmf.csv"
    if tp.exists():
        T = pd.read_csv(tp)
        ta = pd.read_csv(BO / "topic_assignments_nmf.csv", dtype=str)
        dd = d.merge(ta[["uid", "topic"]], on="uid", how="inner")
        M.plain("nTopics", str(len(T)))
        M.plain("nTopicDocs", fmt_int(len(ta)))
        tcsv = []
        for _, r in T.sort_values("size", ascending=False).iterrows():
            sub = dd[dd.topic == str(r.topic)]
            a = dist(sub, "A_content").drop("NR")
            b = dist(sub, "B_substrate").drop("NR")
            ta_, tb_ = a.idxmax(), b.idxmax()
            terms = ", ".join([x.strip() for x in str(r.top_terms).split(",")][:8])
            tcsv.append({"topic": r.topic, "size": r["size"], "terms": terms, "top_content": ta_, "top_substrate": tb_})
        pd.DataFrame(tcsv).to_csv(RO / "topics_profile.csv", index=False)
    kp = BO / "keyword_clusters.csv"
    if kp.exists():
        K = pd.read_csv(kp)
        fg = K[K.keyword.isin(["forgetting", "catastrophic forgetting"])]
        if len(fg):
            M.plain("kwForgetting", str(int(K[K.keyword == "forgetting"].occurrences.sum())))
    ns = jload(BO / "network_stats.json") or {}
    if ns:
        M.plain("nKwRecords", fmt_int(ns["keyword_network"]["records"]))
        M.plain("nCocitNodes", str(ns["cocitation_network"]["nodes"]))
        M.plain("nCocitClusters", str(ns["cocitation_network"]["clusters"]))
        M.plain("nCocitRecords", fmt_int(ns["cocitation_network"]["records_with_references"]))
    # ---------------- figura de sensibilidad ----------------
    sh = pd.read_csv(SO / "sensitivity_shares.csv")
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W2 * 0.8, 2.3))
    for ax, (x, y, ttl) in zip(axs, (("share_all", "share_core", "All coded vs. core set"),
                                      ("share_core", "share_TBonly", "Core set vs. third-model inclusions"))):
        ax.scatter(sh[x], sh[y], s=6, alpha=0.7, c=["#bbbbbb" if c == "NR" else "#3b6ea8" for c in sh.code])
        lim = max(sh[x].max(), sh[y].max()) + 3
        ax.plot([0, lim], [0, lim], "k--", lw=0.6)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(f"% ({x.replace('share_', '')})")
        ax.set_ylabel(f"% ({y.replace('share_', '')})")
        ax.set_title(ttl)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_sensitivity")

    M.write(RO / "findings.json")
    print(f"OK: {N} papers. Outputs in {RO}")


if __name__ == "__main__":
    main()
