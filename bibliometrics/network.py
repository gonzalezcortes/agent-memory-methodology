"""Redes bibliométricas: co-ocurrencia de keywords y co-citación.

Uso:
  python bibliometrics/network.py                  # usa los incluidos si existe el screening
  python bibliometrics/network.py --corpus all     # todo el corpus recuperado (preliminar)
Salidas (bibliometrics/output/):
  fig_keyword_network.pdf/.png, fig_cocitation_network.pdf/.png
  keyword_network.graphml, cocitation_network.graphml              (Gephi, etc.)
  vosviewer_keywords_map.txt + _network.txt, vosviewer_cocitation_map.txt + _network.txt
  keyword_clusters.csv, cocitation_top.csv, network_stats.json
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import requests  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_config, path, resolve_screening, write_json  # noqa: E402

# sinónimos -> forma canónica
CANON = {"llm": "large language model", "llms": "large language model",
         "large language models": "large language model", "large language model (llm)": "large language model",
         "vlm": "vision-language model", "vision-language models": "vision-language model",
         "vision language model": "vision-language model", "rag": "retrieval-augmented generation",
         "retrieval augmented generation": "retrieval-augmented generation",
         "robots": "robot", "robotics": "robot", "scene graphs": "scene graph",
         "world models": "world model", "knowledge graphs": "knowledge graph"}
STOP = {"computer science", "artificial intelligence", "robot", "embodied", "memory", "agent",
        "language model", "large language model"}   # demasiado generales: dominan la red


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_corpus(cfg, mode):
    recs = read_csv(path(cfg, "search_out") / "records_dedup.csv")
    sr = path(cfg, "screening_out") / "screening_results.csv"
    if mode == "included" or (mode == "auto" and sr.exists()):
        if not sr.exists():
            sys.exit("No existe screening_results.csv; usa --corpus all.")
        inc = {u for u, d in resolve_screening(cfg).items() if d["decision"] == "include"}
        return [r for r in recs if r["uid"] in inc], "included"
    return recs, "all_retrieved"


def canon(k):
    k = re.sub(r"\s+", " ", k.strip().lower())
    return CANON.get(k, k)


def record_keywords(r, vocab_res, use):
    ks = set()
    if use in ("openalex", "both") and r.get("keywords"):
        ks |= {canon(k) for k in r["keywords"].split(";") if k.strip()}
    if use in ("vocab", "both"):
        txt = f"{r['title']} {r['abstract']}"
        ks |= {canon(t) for t, rx in vocab_res if rx.search(txt)}
    return {k for k in ks if k and k not in STOP}


def vos_export(G, prefix, weight_attr="occ"):
    ids = {n: i for i, n in enumerate(G.nodes, 1)}
    with open(f"{prefix}_map.txt", "w", encoding="utf-8") as f:
        f.write("id\tlabel\tcluster\tweight<Occurrences>\n")
        for n, i in ids.items():
            f.write(f"{i}\t{G.nodes[n].get('label', n)}\t{G.nodes[n].get('cluster', 0) + 1}\t{G.nodes[n].get(weight_attr, 1)}\n")
    with open(f"{prefix}_network.txt", "w", encoding="utf-8") as f:
        for a, b, d in G.edges(data=True):
            f.write(f"{ids[a]}\t{ids[b]}\t{d['weight']}\n")


def communities(G, seed):
    if G.number_of_edges() == 0:
        return
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    comms = sorted(comms, key=lambda c: -sum(G.nodes[n].get("occ", 1) for n in c))
    for ci, c in enumerate(comms):
        for n in c:
            G.nodes[n]["cluster"] = ci
    return comms


def draw(G, out_base, title, label_top=60, seed=42, edge_quantile=0.75):
    """Figura de red. Para legibilidad solo se DIBUJAN las aristas más fuertes (cuantil
    edge_quantile); el layout y los clusters usan todas."""
    fig = plt.figure(figsize=(7.16, 4.4))   # ancho de doble columna IEEE (7.16 in)
    n = max(1, len(G))
    pos = nx.spring_layout(G, weight="weight", seed=seed, k=3.0 / n ** 0.5, iterations=300)
    occ = [G.nodes[x].get("occ", 1) for x in G]
    mx = max(occ) if occ else 1
    cmap = plt.get_cmap("tab10")
    ws = sorted(d["weight"] for *_, d in G.edges(data=True))
    thr = ws[int(len(ws) * edge_quantile)] if ws else 0
    E = [(a, b, d) for a, b, d in G.edges(data=True) if d["weight"] >= thr]
    wmax = max((d["weight"] for *_, d in E), default=1)
    nx.draw_networkx_edges(G, pos, edgelist=[(a, b) for a, b, _ in E],
                           width=[0.2 + 2.2 * d["weight"] / wmax for *_, d in E],
                           alpha=0.22, edge_color="#666666")
    nx.draw_networkx_nodes(G, pos, node_size=[25 + 520 * o / mx for o in occ],
                           node_color=[cmap(G.nodes[x].get("cluster", 0) % 10) for x in G],
                           alpha=0.85, linewidths=0.3, edgecolors="white")
    top = sorted(G, key=lambda x: -G.nodes[x].get("occ", 1))[:label_top]
    for x in top:
        xx, yy = pos[x]
        plt.text(xx, yy + 0.025, G.nodes[x].get("label", x), fontsize=5.2, ha="center", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))
    plt.title(title, fontsize=7.5)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{out_base}.pdf")
    plt.savefig(f"{out_base}.png", dpi=200)
    plt.close(fig)


def keyword_network(recs, cfg, out, use):
    b = cfg["bibliometrics"]
    vocab_res = [(t, re.compile(r"\b" + re.escape(t.lower()).replace(r"\ ", r"[\s-]").replace(r"\-", r"[\s-]") + r"s?\b", re.I))
                 for t in b["vocabulary"]]
    per = [record_keywords(r, vocab_res, use) for r in recs]
    occ = Counter(k for ks in per for k in ks)
    keep = [k for k, c in occ.most_common() if c >= b["min_keyword_occurrences"]][: b["max_keyword_nodes"]]
    keep_s = set(keep)
    G = nx.Graph()
    for k in keep:
        G.add_node(k, occ=occ[k], label=k)
    co = Counter()
    for ks in per:
        for a, c in itertools.combinations(sorted(ks & keep_s), 2):
            co[(a, c)] += 1
    for (a, c), w in co.items():
        G.add_edge(a, c, weight=w)
    comms = communities(G, b["louvain_seed"]) or []
    nx.write_graphml(G, out / "keyword_network.graphml")
    vos_export(G, str(out / "vosviewer_keywords"))
    with open(out / "keyword_clusters.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "keyword", "occurrences", "degree"])
        for ci, c in enumerate(comms):
            for n in sorted(c, key=lambda n: -G.nodes[n]["occ"]):
                w.writerow([ci + 1, n, G.nodes[n]["occ"], G.degree(n)])
    return G, {"records": len(recs), "records_with_keywords": sum(1 for ks in per if ks),
               "nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "clusters": len(comms),
               "top_keywords": occ.most_common(25)}


def openalex_titles(ids, cache_p):
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    todo = [i for i in ids if i not in cache]
    for k in range(0, len(todo), 50):
        chunk = todo[k:k + 50]
        p = {"filter": "openalex_id:" + "|".join(chunk), "per_page": 50,
             "select": "id,display_name,publication_year,authorships"}
        if os.environ.get("OPENALEX_API_KEY"):
            p["api_key"] = os.environ["OPENALEX_API_KEY"]
        if os.environ.get("OPENALEX_EMAIL"):
            p["mailto"] = os.environ["OPENALEX_EMAIL"]
        try:
            r = requests.get("https://api.openalex.org/works", params=p, timeout=60)
            r.raise_for_status()
            for w in r.json().get("results", []):
                au = (w.get("authorships") or [{}])
                first = ((au[0].get("author") or {}).get("display_name") or "?").split()[-1] if au else "?"
                cache[w["id"].rsplit("/", 1)[-1]] = {"title": w.get("display_name") or "",
                                                     "year": w.get("publication_year"), "first_author": first}
        except Exception as e:  # noqa: BLE001
            print(f"   OpenAlex títulos falló ({e}); se usan IDs como etiqueta")
            break
        time.sleep(0.2)
    cache_p.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return cache


def cocitation_network(recs, cfg, out):
    b = cfg["bibliometrics"]
    refs = [set(r["referenced_works"].split("; ")) - {""} for r in recs if r.get("referenced_works")]
    cnt = Counter(w for rs in refs for w in rs)
    top = [w for w, _ in cnt.most_common(b["max_cocited_nodes"])]
    top_s = set(top)
    meta = openalex_titles(top, out / "openalex_titles_cache.json")
    G = nx.Graph()
    for w in top:
        m = meta.get(w, {})
        lab = f"{m.get('first_author', w)} {m.get('year', '')}".strip() if m else w
        G.add_node(w, occ=cnt[w], label=lab, title=m.get("title", ""))
    co = Counter()
    for rs in refs:
        for a, c in itertools.combinations(sorted(rs & top_s), 2):
            co[(a, c)] += 1
    for (a, c), w in co.items():
        if w >= b["min_cocitation"]:
            G.add_edge(a, c, weight=w)
    comms = communities(G, b["louvain_seed"]) or []
    nx.write_graphml(G, out / "cocitation_network.graphml")
    vos_export(G, str(out / "vosviewer_cocitation"))
    with open(out / "cocitation_top.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["openalex_id", "label", "title", "times_cited_in_corpus", "cluster"])
        for n in top:
            w.writerow([n, G.nodes[n]["label"], G.nodes[n]["title"], cnt[n], G.nodes[n].get("cluster", 0) + 1])
    return G, {"records_with_references": len(refs), "nodes": G.number_of_nodes(),
               "edges": G.number_of_edges(), "clusters": len(comms)}


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["auto", "included", "all"], default="auto")
    ap.add_argument("--keywords", choices=["openalex", "vocab", "both"], default="vocab",
                    help="fuente de keywords (por defecto vocabulario controlado: reproducible)")
    args = ap.parse_args()
    out = path(cfg, "biblio_out")
    recs, label = load_corpus(cfg, args.corpus)
    print(f"Corpus: {label} ({len(recs)} registros)")
    Gk, sk = keyword_network(recs, cfg, out, args.keywords)
    tag = "" if label == "included" else " [PRELIMINARY: all retrieved records, before screening]"
    draw(Gk, out / "fig_keyword_network",
         f"Keyword co-occurrence network (n={len(recs)} papers){tag}")
    Gc, sc = cocitation_network(recs, cfg, out)
    if Gc.number_of_nodes():
        draw(Gc, out / "fig_cocitation_network",
             f"Co-citation network of the {Gc.number_of_nodes()} most cited works{tag}", label_top=50)
    stats = {"corpus": label, "keyword_source": args.keywords, "keyword_network": sk, "cocitation_network": sc}
    write_json(out / "network_stats.json", stats)
    print(json.dumps({k: (v if k != "keyword_network" else {kk: vv for kk, vv in v.items() if kk != "top_keywords"})
                      for k, v in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
