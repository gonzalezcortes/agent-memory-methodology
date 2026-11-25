"""Tópicos temáticos del corpus. BERTopic si está instalado (opcional); si no, NMF sobre TF-IDF.

Uso:
  python bibliometrics/topics.py                 # auto: BERTopic si existe, si no NMF
  python bibliometrics/topics.py --method nmf    # forzar el método liviano
  pip install bertopic                            # (opcional, pesado: instala torch)
Salidas: bibliometrics/output/topics_<method>.csv, topic_assignments_<method>.csv, fig_topics_<method>.pdf
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import load_config, path  # noqa: E402
from network import load_corpus  # noqa: E402

EXTRA_STOP = {"paper", "propose", "proposed", "approach", "method", "methods", "results", "model",
              "models", "based", "using", "task", "tasks", "show", "novel", "framework", "performance",
              "code", "available", "https", "github", "com", "large", "language", "llm", "llms"}


def nmf_topics(docs, k, seed=42):
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP), ngram_range=(1, 2),
                          min_df=3, max_df=0.5, max_features=20000)
    X = vec.fit_transform(docs)
    nmf = NMF(n_components=k, random_state=seed, init="nndsvda", max_iter=600)
    W = nmf.fit_transform(X)
    terms = vec.get_feature_names_out()
    topics = [[terms[i] for i in comp.argsort()[::-1][:10]] for comp in nmf.components_]
    assign = W.argmax(axis=1)
    return topics, assign


def bertopic_topics(docs, k, seed=42):
    from bertopic import BERTopic
    from umap import UMAP
    um = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
    tm = BERTopic(umap_model=um, nr_topics=k + 1, calculate_probabilities=False, verbose=True)
    assign, _ = tm.fit_transform(docs)
    info = tm.get_topic_info()
    topics = []
    ids = [t for t in info.Topic if t != -1]
    remap = {t: i for i, t in enumerate(ids)}
    for t in ids:
        topics.append([w for w, _ in tm.get_topic(t)][:10])
    return topics, [remap.get(a, -1) for a in assign]


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["auto", "bertopic", "nmf"], default="auto")
    ap.add_argument("--corpus", choices=["auto", "included", "all"], default="auto")
    ap.add_argument("--k", type=int, default=cfg["bibliometrics"]["topics"])
    args = ap.parse_args()
    recs, label = load_corpus(cfg, args.corpus)
    recs = [r for r in recs if r["abstract"]]
    docs = [f"{r['title']}. {r['abstract']}" for r in recs]
    method = args.method
    if method == "auto":
        try:
            import bertopic  # noqa: F401
            method = "bertopic"
        except ImportError:
            method = "nmf"
    k = min(args.k, max(2, len(docs) // 10))
    topics, assign = (bertopic_topics if method == "bertopic" else nmf_topics)(docs, k)
    out = path(cfg, "biblio_out")
    sizes = [sum(1 for a in assign if a == i) for i in range(len(topics))]
    with open(out / f"topics_{method}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "size", "top_terms", "label_to_fill_by_hand"])
        for i, t in enumerate(topics):
            w.writerow([i + 1, sizes[i], ", ".join(t), ""])
    with open(out / f"topic_assignments_{method}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "title", "year", "topic"])
        for r, a in zip(recs, assign):
            w.writerow([r["uid"], r["title"], r["year"], int(a) + 1 if a >= 0 else "outlier"])
    # figura: tamaño de tópico por año (evolución)
    years = sorted({r["year"] for r in recs if r["year"]})
    fig, ax = plt.subplots(figsize=(3.5, 2.6))   # una columna IEEE
    bottom = [0] * len(years)
    cmap = plt.get_cmap("tab20")
    for i, t in enumerate(topics):
        vals = [sum(1 for r, a in zip(recs, assign) if a == i and r["year"] == y) for y in years]
        ax.bar(years, vals, bottom=bottom, color=cmap(i % 20), label=f"T{i+1}: {', '.join(t[:2])}")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("papers", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=4, ncol=2, frameon=False, loc="upper left")
    ax.set_title(f"Topics by year ({method}, {label}, n={len(recs)})", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"fig_topics_{method}.pdf")
    plt.close(fig)
    print(f"{method}: {len(topics)} tópicos sobre {len(docs)} docs ({label})")
    for i, t in enumerate(topics):
        print(f"  T{i+1} ({sizes[i]}): {', '.join(t[:8])}")


if __name__ == "__main__":
    main()
