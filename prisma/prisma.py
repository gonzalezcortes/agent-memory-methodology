"""Diagrama de flujo PRISMA 2020 (PDF/PNG) a partir de los conteos del pipeline.

Uso:  python prisma/prisma.py
Lee:  results/search/counts.json, results/screening/screening_results.csv,
      results/screening/conflicts_for_human.csv, results/screening/coding_results.csv,
      prisma/manual_counts.yaml
Los conteos que aún no existen aparecen como "n = [pending]" (no se inventan).
Salidas: prisma/output/prisma_flow.pdf, .png y prisma_counts.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_config, path, resolve_screening, write_json  # noqa: E402

P = "[pending]"


def read_csv(p):
    if not p.exists():
        return None
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def collect(cfg):
    c = json.loads((path(cfg, "search_out") / "counts.json").read_text(encoding="utf-8"))
    man = yaml.safe_load((HERE / "manual_counts.yaml").read_text(encoding="utf-8")) or {}
    so = path(cfg, "screening_out")
    k = {"openalex": c["sources"].get("openalex", {}).get("retrieved", P),
         "semanticscholar": c["sources"].get("semanticscholar", {}).get("retrieved", P),
         "arxiv": c["sources"].get("arxiv", {}).get("retrieved", P),
         "db_total": c["identified_total"], "duplicates": c["duplicates_removed"],
         "db_unique": c["unique_after_dedup"]}
    o = c.get("other_sources", {})
    k["snow_raw"] = o.get("snowball_raw", 0)
    k["snow_filtered"] = o.get("after_year_and_keyword_filter", 0)
    k["snow_new"] = o.get("new_unique_records", 0)
    k["snow_dups"] = o.get("duplicates_of_database_records_or_internal", 0)
    k["screened"] = c.get("corpus_for_screening", k["db_unique"])
    sr = read_csv(so / "screening_results.csv")
    if sr:
        k["screened"] = len(sr)
        k["excl_both"] = sum(r["consensus"] == "exclude" for r in sr)
        k["incl_both"] = sum(r["consensus"] == "include" for r in sr)
        k["conflicts"] = sum(r["consensus"] == "human_review" for r in sr)
        res = resolve_screening(cfg)
        cf = [d for d in res.values() if d["consensus"] == "human_review"]
        cnt = lambda s, d: sum(1 for x in cf if x["source"] == s and x["decision"] == d)
        k["conf_incl_human"], k["conf_excl_human"] = cnt("human", "include"), cnt("human", "exclude")
        k["conf_incl_tiebreak"] = cnt("llm_tiebreak", "include")
        k["conf_excl_tiebreak"] = cnt("llm_tiebreak", "exclude")
        k["conf_incl"] = k["conf_incl_human"] + k["conf_incl_tiebreak"]
        k["conf_excl"] = k["conf_excl_human"] + k["conf_excl_tiebreak"]
        k["conf_pending"] = sum(1 for x in cf if x["decision"] == "pending")
        k["excluded_screen"] = k["excl_both"] + k["conf_excl"] + k["conf_pending"]
        k["to_fulltext"] = k["incl_both"] + k["conf_incl"]
    else:
        for x in ("excl_both", "incl_both", "conflicts", "conf_incl", "conf_excl", "excluded_screen",
                  "to_fulltext", "conf_pending", "conf_incl_human", "conf_excl_human",
                  "conf_incl_tiebreak", "conf_excl_tiebreak"):
            k[x] = P
    cr = read_csv(so / "coding_results.csv")
    if cr:
        nrr = read_csv(so / "coding_not_retrieved.csv") or []
        k["bib_added"] = sum(r.get("origin", "").startswith("other") for r in cr + nrr)
        k["coded_fulltext"] = sum(r["text_source"] == "fulltext_pdf" for r in cr)
        k["coded_abstract"] = sum(r["text_source"] == "abstract" for r in cr)
        k["included"] = len(cr)
        k["not_retrieved"] = len(read_csv(so / "coding_not_retrieved.csv") or [])
    else:
        k["bib_added"] = k["coded_fulltext"] = k["coded_abstract"] = k["included"] = P
        k["not_retrieved"] = P
    if man.get("fulltext_excluded") is not None:
        k["ft_excluded"] = man["fulltext_excluded"]
        if isinstance(k["included"], int):
            k["included"] -= man["fulltext_excluded"]
    else:
        k["ft_excluded"] = 0 if cr else P
    if man.get("included_override") is not None:
        k["included"] = man["included_override"]
    k["ft_reasons"] = man.get("fulltext_excluded_reasons") or {}
    return k


def box(ax, x, y, w, h, text, fc="#ffffff", fs=6.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.01",
                                fc=fc, ec="#333333", lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#333333"))


def draw(k, out):
    fig, ax = plt.subplots(figsize=(3.5, 4.6))   # una columna IEEE
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    L, R, W, WR = 0.02, 0.56, 0.50, 0.42
    n = lambda v: f"n = {v:,}" if isinstance(v, int) else f"n = {v}"
    # Identificación
    box(ax, L, 0.82, W, 0.15,
        f"Records identified from databases\n({n(k['db_total'])})\nOpenAlex {n(k['openalex'])}\n"
        f"Semantic Scholar {n(k['semanticscholar'])}\narXiv {n(k['arxiv'])}", "#eef3fb")
    box(ax, R, 0.86, WR, 0.11,
        f"Records from citation searching\n(5 seeds, back/forward)\nafter year+keyword\nfilter {n(k['snow_filtered'])}", "#eef3fb", 5.6)
    box(ax, R, 0.70, WR, 0.10, f"Duplicates removed\ndatabases {n(k['duplicates'])}\ncitation search {n(k['snow_dups'])}", fs=5.8)
    # Screening
    box(ax, L, 0.60, W, 0.12, f"Records screened on title/abstract\nby two LLMs\n({n(k['screened'])})\n"
        f"conflicts {n(k['conflicts'])} -> 3rd LLM + human", "#fdf6e3", 5.8)
    box(ax, R, 0.53, WR, 0.15,
        f"Records excluded {n(k['excluded_screen'])}\nboth LLMs exclude {n(k['excl_both'])}\n"
        f"conflicts: 3rd LLM {n(k['conf_excl_tiebreak'])};\nhuman {n(k['conf_excl_human'])}; "
        f"pending {n(k['conf_pending'])}", fs=5.2)
    box(ax, L, 0.38, W, 0.12,
        f"Records eligible for coding\n({n(k['to_fulltext'])})\nboth LLMs include {n(k['incl_both'])}\n"
        f"conflicts: 3rd LLM {n(k['conf_incl_tiebreak'])};\nhuman {n(k['conf_incl_human'])}", "#fdf6e3", 5.4)
    rs = "\n".join(f"{a}: {b}" for a, b in k["ft_reasons"].items())
    box(ax, R, 0.38, WR, 0.12, f"Reports not retrieved\n(no abstract or PDF) {n(k['not_retrieved'])}\n"
        f"Reports excluded {n(k['ft_excluded'])}" + (f"\n{rs}" if rs else ""), fs=5.6)
    box(ax, R, 0.22, WR, 0.12, f"Added from expert-curated\nreference list (refs.bib)\n{n(k['bib_added'])}", "#eef3fb", 5.8)
    # Inclusión
    box(ax, L, 0.06, W, 0.14,
        f"Studies included and coded\non the 9-axis taxonomy\n({n(k['included'])})\nfull text {n(k['coded_fulltext'])}; "
        f"abstract only {n(k['coded_abstract'])}", "#e8f5e9", 5.8)
    arrow(ax, L + W / 2, 0.82, L + W / 2, 0.72)
    arrow(ax, R + WR / 2, 0.86, R + WR / 2, 0.80)
    arrow(ax, R, 0.75, L + W, 0.68)
    arrow(ax, L + W, 0.66, R, 0.62)
    arrow(ax, L + W / 2, 0.60, L + W / 2, 0.50)
    arrow(ax, L + W, 0.44, R, 0.44)
    arrow(ax, L + W / 2, 0.38, L + W / 2, 0.20)
    arrow(ax, R, 0.28, L + W, 0.16)
    for y, lab in ((0.895, "Identification"), (0.61, "Screening"), (0.12, "Included")):
        ax.text(-0.01, y, lab, rotation=90, fontsize=6, va="center", ha="right", color="#555555")
    fig.tight_layout()
    fig.savefig(out / "prisma_flow.pdf")
    fig.savefig(out / "prisma_flow.png", dpi=220)
    plt.close(fig)


def main():
    cfg = load_config()
    out = path(cfg, "prisma_out")
    k = collect(cfg)
    draw(k, out)
    write_json(out / "prisma_counts.json", k)
    print(json.dumps(k, indent=2))


if __name__ == "__main__":
    main()
