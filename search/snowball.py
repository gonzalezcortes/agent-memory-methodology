"""Snowballing (hacia atrás y adelante) desde semillas, vía Semantic Scholar Graph API.

Uso:  python search/snowball.py        (después de search/search.py)

Agrega a results/search/records_dedup.csv los candidatos NUEVOS (no duplicados) con
sources="snowball" y actualiza counts.json (bloque "other_sources") y recall_check.csv.
Es idempotente: si se vuelve a correr, primero quita los registros snowball anteriores.
"""
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, path, write_json  # noqa: E402
import json  # noqa: E402
from search import FIELDS, S2_FIELDS, get, keys_of, recall_check, s2_headers, s2_record, write_csv  # noqa: E402

API = "https://api.semanticscholar.org/graph/v1/paper"


def term_re(terms):
    pats = [re.escape(t.lower().replace("-", " ")).replace(r"\ ", r"[\s-]") + r"s?" for t in terms]
    return re.compile(r"\b(" + "|".join(pats) + r")\b", re.I)


def fetch(seed_id, direction, cap):
    edge = "references" if direction == "backward" else "citations"
    node = "citedPaper" if direction == "backward" else "citingPaper"
    out, offset = [], 0
    while True:
        r = get(f"{API}/arXiv:{seed_id}/{edge}",
                params={"fields": S2_FIELDS, "limit": 1000, "offset": offset},
                headers=s2_headers()).json()
        data = r.get("data") or []
        out += [d[node] for d in data if d.get(node) and d[node].get("title")]
        nxt = r.get("next")
        if not nxt or len(out) >= cap or not data:
            break
        offset = nxt
        time.sleep(1.2)
    return out


def main():
    cfg = load_config()
    out = path(cfg, "search_out")
    sb, s = cfg["snowball"], cfg["search"]
    mem_re, ag_re = term_re(s["blocks"]["memory"]), term_re(s["blocks"]["agent"])
    raw, per_seed = [], {}
    for name, sid in sb["seeds"].items():
        for d in sb["directions"]:
            print(f"== {name} ({sid}) {d}", flush=True)
            try:
                papers = fetch(sid, d, sb["max_citations_per_seed"])
            except Exception as e:  # noqa: BLE001
                print(f"   falló: {e}")
                papers = []
            per_seed[f"{name}:{d}"] = len(papers)
            for p in papers:
                rec = s2_record(p)
                rec["source"] = "snowball"
                rec["seed"] = f"{name}:{d}"
                raw.append(rec)
            time.sleep(1.2)

    def eligible(r):
        try:
            y = int(r["year"])
        except (TypeError, ValueError):
            return False
        if not (s["year_from"] <= y <= s["year_to"]):
            return False
        txt = f"{r['title']} {r['abstract']}"
        return bool(mem_re.search(txt) and ag_re.search(txt))

    filt = [r for r in raw if eligible(r)]
    # dedup interno + contra el corpus de la búsqueda
    recs_p = out / "records_dedup.csv"
    with open(recs_p, encoding="utf-8", newline="") as f:
        recs = [r for r in csv.DictReader(f) if r["sources"] != "snowball"]
    seen = set()
    for r in recs:
        seen.update(keys_of(r))
    new, dup_corpus = [], 0
    for r in filt:
        ks = keys_of(r)
        if any(k in seen for k in ks):
            dup_corpus += 1
            continue
        seen.update(ks)
        new.append(r)
    n0 = len(recs)
    for i, r in enumerate(new, 1):
        r["uid"] = f"S{i:05d}"
        r["sources"] = "snowball"
        r["arxiv_categories"] = ""
        recs.append(r)
    write_csv(recs_p, recs, FIELDS + ["arxiv_categories"])
    write_csv(out / "snowball_raw.csv", raw, [f for f in FIELDS if f not in ("uid", "sources")] + ["seed"])

    cp = out / "counts.json"
    counts = json.loads(cp.read_text(encoding="utf-8"))
    counts["other_sources"] = {
        "method": "backward+forward citation searching (Semantic Scholar) from seeds",
        "seeds": sb["seeds"], "retrieved_per_seed": per_seed,
        "snowball_raw": len(raw), "after_year_and_keyword_filter": len(filt),
        "duplicates_of_database_records_or_internal": len(filt) - len(new),
        "new_unique_records": len(new),
    }
    counts["corpus_for_screening"] = n0 + len(new)
    counts["recall_vs_refs_bib_with_snowball"] = recall_check(recs, path(cfg, "refs_bib"),
                                                              out / "recall_check.csv")
    write_json(cp, counts)
    print(json.dumps(counts["other_sources"], indent=2))
    print("corpus_for_screening:", counts["corpus_for_screening"])
    print("recall:", counts["recall_vs_refs_bib_with_snowball"])


if __name__ == "__main__":
    main()
