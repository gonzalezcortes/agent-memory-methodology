"""Búsqueda sistemática en OpenAlex, Semantic Scholar y arXiv (APIs gratuitas).

Uso:
    python search/search.py                      # bloques por defecto (config.yaml)
    python search/search.py --blocks memory agent   # solo los dos bloques del protocolo
    python search/search.py --sources openalex arxiv --no-enrich

Salidas (results/search/):
    raw_<fuente>.csv        registros crudos por fuente
    records_dedup.csv       corpus deduplicado (DOI / arXiv id / título normalizado)
    counts.json             conteos para PRISMA
    queries.txt             strings exactos usados (para el apéndice / reproducibilidad)
    recall_check.csv        cuáles de las refs de refs.bib recupera la búsqueda
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (arxiv_from_doi, load_config, norm_arxiv, norm_doi,  # noqa: E402
                    norm_title, parse_bib, path, write_json)

UA = "RememberingToAct-SLR/1.0 (academic research; mailto:{mail})"
FIELDS = ["uid", "sources", "title", "abstract", "year", "pub_date", "doi", "arxiv_id",
          "venue", "authors", "cited_by", "keywords", "openalex_id", "s2_id",
          "referenced_works", "type"]


# ----------------------------------------------------------------- HTTP
def get(url, params=None, headers=None, tries=6, timeout=90):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                wait = min(60, 2 ** k * 3)
                print(f"   HTTP {r.status_code}, reintento en {wait}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
        except requests.RequestException as e:
            wait = min(60, 2 ** k * 3)
            print(f"   error {e!r}, reintento en {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Falló {url} tras {tries} intentos")


# ----------------------------------------------------------------- queries
def q_openalex(blocks):
    return " AND ".join("(" + " OR ".join(f'"{t}"' for t in b) + ")" for b in blocks)


def q_s2(blocks):
    return " + ".join("(" + " | ".join(f'"{t}"' for t in b) + ")" for b in blocks)


def q_arxiv(blocks, fields=("ti", "abs")):
    parts = []
    for b in blocks:
        terms = []
        for t in b:
            tt = f'"{t}"' if (" " in t or "-" in t) else t
            terms += [f"{f}:{tt}" for f in fields]
        parts.append("(" + " OR ".join(terms) + ")")
    return " AND ".join(parts)


# ----------------------------------------------------------------- OpenAlex
OA_SELECT = ("id,doi,title,display_name,publication_year,publication_date,ids,primary_location,"
             "authorships,abstract_inverted_index,keywords,referenced_works,cited_by_count,type")


def oa_abstract(inv):
    if not inv:
        return ""
    pos = [(i, w) for w, idx in inv.items() for i in idx]
    return " ".join(w for _, w in sorted(pos))


def oa_record(w):
    ids = w.get("ids") or {}
    doi = norm_doi(w.get("doi") or ids.get("doi"))
    loc = (w.get("primary_location") or {}).get("source") or {}
    arx = arxiv_from_doi(doi)
    if not arx:
        for l in [w.get("primary_location") or {}]:
            u = (l.get("landing_page_url") or "")
            if "arxiv.org" in u:
                arx = norm_arxiv(u)
    return {
        "title": w.get("title") or w.get("display_name") or "",
        "abstract": oa_abstract(w.get("abstract_inverted_index")),
        "year": w.get("publication_year") or "",
        "pub_date": w.get("publication_date") or "",
        "doi": doi, "arxiv_id": arx,
        "venue": loc.get("display_name") or "",
        "authors": "; ".join((a.get("author") or {}).get("display_name") or ""
                             for a in (w.get("authorships") or [])),
        "cited_by": w.get("cited_by_count") or 0,
        "keywords": "; ".join(k.get("display_name", "") for k in (w.get("keywords") or [])),
        "openalex_id": (w.get("id") or "").rsplit("/", 1)[-1],
        "s2_id": "",
        "referenced_works": "; ".join(r.rsplit("/", 1)[-1] for r in (w.get("referenced_works") or [])),
        "type": w.get("type") or "",
    }


def openalex_filter_dates(cfg):
    s = cfg["search"]
    return f"from_publication_date:{s['year_from']}-01-01,to_publication_date:{s['year_to']}-12-31"


def oa_params(base, mail):
    """Añade mailto y api_key (env OPENALEX_API_KEY). Desde 2026 OpenAlex da un presupuesto
    diario gratuito muy chico a requests sin key (compartido por IP); con key gratis es $1/día."""
    p = dict(base)
    if mail:
        p["mailto"] = mail
    if os.environ.get("OPENALEX_API_KEY"):
        p["api_key"] = os.environ["OPENALEX_API_KEY"]
    return p


def search_openalex(blocks, cfg, mail):
    q = q_openalex(blocks)
    flt = f"title_and_abstract.search:{q},{openalex_filter_dates(cfg)}"
    # Paginación por página (hasta 10.000 resultados); el cursor exige API key en 2026.
    out, total, page = [], None, 1
    while True:
        r = get("https://api.openalex.org/works",
                params=oa_params({"filter": flt, "per_page": 200, "page": page,
                                  "select": OA_SELECT}, mail)).json()
        total = r["meta"]["count"] if total is None else total
        res = r.get("results", [])
        out += [oa_record(w) for w in res]
        print(f"   OpenAlex {len(out)}/{total}", flush=True)
        if not res or len(out) >= min(total, 10000):
            break
        page += 1
        time.sleep(0.3)
    return out, total, q


def count_openalex(blocks, cfg, mail):
    flt = f"title_and_abstract.search:{q_openalex(blocks)},{openalex_filter_dates(cfg)}"
    p = oa_params({"filter": flt, "per_page": 1}, mail)
    return get("https://api.openalex.org/works", params=p).json()["meta"]["count"]


# ----------------------------------------------------------------- Semantic Scholar
S2_FIELDS = "title,abstract,year,publicationDate,externalIds,venue,authors,citationCount,publicationTypes"


def s2_headers():
    k = os.environ.get("S2_API_KEY")
    return {"x-api-key": k} if k else {}


def s2_record(p):
    ext = p.get("externalIds") or {}
    return {
        "title": p.get("title") or "", "abstract": p.get("abstract") or "",
        "year": p.get("year") or "", "pub_date": p.get("publicationDate") or "",
        "doi": norm_doi(ext.get("DOI")), "arxiv_id": norm_arxiv(ext.get("ArXiv")),
        "venue": p.get("venue") or "",
        "authors": "; ".join(a.get("name") or "" for a in (p.get("authors") or [])),
        "cited_by": p.get("citationCount") or 0, "keywords": "",
        "openalex_id": "", "s2_id": p.get("paperId") or "", "referenced_works": "",
        "type": ",".join(p.get("publicationTypes") or []),
    }


def search_s2(blocks, cfg):
    q = q_s2(blocks)
    s = cfg["search"]
    params = {"query": q, "year": f"{s['year_from']}-{s['year_to']}", "fields": S2_FIELDS}
    out, total = [], None
    while True:
        r = get("https://api.semanticscholar.org/graph/v1/paper/search/bulk",
                params=params, headers=s2_headers()).json()
        total = r.get("total") if total is None else total
        out += [s2_record(p) for p in r.get("data") or []]
        print(f"   Semantic Scholar {len(out)}/{total}", flush=True)
        tok = r.get("token")
        if not tok:
            break
        params["token"] = tok
        time.sleep(1.2)
    return out, total, q


def count_s2(blocks, cfg):
    s = cfg["search"]
    p = {"query": q_s2(blocks), "year": f"{s['year_from']}-{s['year_to']}", "fields": "title"}
    return get("https://api.semanticscholar.org/graph/v1/paper/search/bulk",
               params=p, headers=s2_headers()).json().get("total")


# ----------------------------------------------------------------- arXiv
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}


def arxiv_dates(cfg):
    s = cfg["search"]
    return f" AND submittedDate:[{s['year_from']}01010000 TO {s['year_to']}12312359]"


def search_arxiv(blocks, cfg, page=200):
    q = q_arxiv(blocks) + arxiv_dates(cfg)
    out, total, start = [], None, 0
    while True:
        r = get("https://export.arxiv.org/api/query",
                params={"search_query": q, "start": start, "max_results": page,
                        "sortBy": "submittedDate", "sortOrder": "ascending"}, timeout=120)
        root = ET.fromstring(r.content)
        if total is None:
            total = int(root.find("os:totalResults", NS).text)
        entries = root.findall("a:entry", NS)
        if not entries and start < total:
            # arXiv a veces devuelve páginas vacías transitorias: reintentar una vez
            time.sleep(5)
            r = get("https://export.arxiv.org/api/query",
                    params={"search_query": q, "start": start, "max_results": page,
                            "sortBy": "submittedDate", "sortOrder": "ascending"}, timeout=120)
            entries = ET.fromstring(r.content).findall("a:entry", NS)
            if not entries:
                print("   arXiv: página vacía persistente; se corta aquí", flush=True)
                break
        for e in entries:
            aid = norm_arxiv(e.find("a:id", NS).text)
            doi_el = e.find("arxiv:doi", NS)
            jr = e.find("arxiv:journal_ref", NS)
            pub = (e.find("a:published", NS).text or "")[:10]
            out.append({
                "title": " ".join((e.find("a:title", NS).text or "").split()),
                "abstract": " ".join((e.find("a:summary", NS).text or "").split()),
                "year": pub[:4], "pub_date": pub,
                "doi": norm_doi(doi_el.text) if doi_el is not None else "",
                "arxiv_id": aid,
                "venue": (jr.text.strip() if jr is not None and jr.text else "arXiv"),
                "authors": "; ".join(a.find("a:name", NS).text for a in e.findall("a:author", NS)),
                "cited_by": "", "keywords": "; ".join(c.get("term") for c in e.findall("a:category", NS)),
                "openalex_id": "", "s2_id": "", "referenced_works": "", "type": "preprint",
            })
        print(f"   arXiv {len(out)}/{total}", flush=True)
        start += page
        if start >= total:
            break
        time.sleep(3.2)
    # keywords de arXiv son categorías (cs.RO, cs.AI): se guardan aparte
    for o in out:
        o["arxiv_categories"] = o.pop("keywords")
        o["keywords"] = ""
    return out, total, q


def count_arxiv(blocks, cfg):
    q = q_arxiv(blocks) + arxiv_dates(cfg)
    r = get("https://export.arxiv.org/api/query", params={"search_query": q, "max_results": 1}, timeout=120)
    return int(ET.fromstring(r.content).find("os:totalResults", NS).text)


# ----------------------------------------------------------------- dedup
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def keys_of(r):
    ks = []
    if r.get("doi") and not r["doi"].startswith("10.48550/"):
        ks.append("doi:" + r["doi"])
    a = r.get("arxiv_id") or arxiv_from_doi(r.get("doi", ""))
    if a:
        ks.append("arx:" + a)
    t = norm_title(r.get("title"))
    if len(t) >= 25:          # títulos muy cortos no se usan como llave
        ks.append("ti:" + t)
    return ks


PRIORITY = {"openalex": 0, "semanticscholar": 1, "arxiv": 2}


def dedup(records):
    uf, seen = UF(len(records)), {}
    for i, r in enumerate(records):
        for k in keys_of(r):
            if k in seen:
                uf.u(i, seen[k])
            else:
                seen[k] = i
    groups = {}
    for i in range(len(records)):
        groups.setdefault(uf.f(i), []).append(records[i])
    merged = []
    for g in groups.values():
        g.sort(key=lambda r: PRIORITY[r["source"]])
        m = {f: "" for f in FIELDS}
        m["sources"] = ";".join(sorted({r["source"] for r in g}))
        for f in FIELDS:
            if f in ("uid", "sources"):
                continue
            vals = [r.get(f) for r in g if r.get(f) not in (None, "")]
            if not vals:
                continue
            if f == "abstract":
                m[f] = max(vals, key=len)
            elif f == "doi":
                real = [v for v in vals if not str(v).startswith("10.48550/")]
                m[f] = real[0] if real else vals[0]
            elif f == "cited_by":
                m[f] = max(int(v) for v in vals if str(v).isdigit()) if any(str(v).isdigit() for v in vals) else ""
            else:
                m[f] = vals[0]
        if not m["arxiv_id"]:
            m["arxiv_id"] = arxiv_from_doi(m["doi"])
        cats = [r.get("arxiv_categories") for r in g if r.get("arxiv_categories")]
        m["arxiv_categories"] = cats[0] if cats else ""
        merged.append(m)
    merged.sort(key=lambda r: (str(r["year"]), norm_title(r["title"])))
    for i, m in enumerate(merged, 1):
        m["uid"] = f"R{i:05d}"
    return merged


# ----------------------------------------------------------------- enrichment
def enrich_openalex(records, mail, batch=50):
    """Completa referenced_works/keywords desde OpenAlex para registros sin openalex_id."""
    todo = [r for r in records if not r["openalex_id"] and (r["doi"] or r["arxiv_id"])]
    print(f"   Enriqueciendo {len(todo)} registros vía OpenAlex (DOI)...", flush=True)
    by_doi = {}
    for r in todo:
        d = r["doi"] if r["doi"] else f"10.48550/arxiv.{r['arxiv_id']}"
        by_doi.setdefault(d.lower(), []).append(r)
    dois = list(by_doi)
    hit = 0
    for i in range(0, len(dois), batch):
        chunk = dois[i:i + batch]
        p = oa_params({"filter": "doi:" + "|".join(chunk), "per_page": 200, "select": OA_SELECT}, mail)
        for w in get("https://api.openalex.org/works", params=p).json().get("results", []):
            rec = oa_record(w)
            for r in by_doi.get(rec["doi"], []):
                hit += 1
                for f in ("openalex_id", "referenced_works", "keywords"):
                    if not r[f]:
                        r[f] = rec[f]
                if not r["cited_by"]:
                    r["cited_by"] = rec["cited_by"]
        time.sleep(0.15)
    print(f"   Enriquecidos: {hit}", flush=True)
    return hit


# ----------------------------------------------------------------- recall
def recall_check(records, bib_path, out_csv):
    bib = parse_bib(bib_path)
    idx = {}
    for r in records:
        for k in keys_of(r):
            idx.setdefault(k, r["uid"])
        if r.get("doi"):
            idx.setdefault("doi:" + r["doi"], r["uid"])
    rows, stats = [], {"technical": [0, 0], "productive": [0, 0], "technical_2023plus": [0, 0]}
    for b in bib:
        group = "technical" if (b["arxiv"] or b["key"] == "openeqa") else "productive"
        via, uid = "", ""
        for k, lab in ((("doi:" + b["doi"]) if b["doi"] else None, "doi"),
                       (("arx:" + b["arxiv"]) if b["arxiv"] else None, "arxiv"),
                       ("ti:" + norm_title(b["title"]), "title")):
            if k and k in idx:
                via, uid = lab, idx[k]
                break
        stats[group][1] += 1
        stats[group][0] += bool(uid)
        if group == "technical" and str(b["year"])[:4].isdigit() and int(str(b["year"])[:4]) >= 2023:
            stats["technical_2023plus"][1] += 1
            stats["technical_2023plus"][0] += bool(uid)
        rows.append({"key": b["key"], "group": group, "title": b["title"], "found": int(bool(uid)),
                     "matched_via": via, "uid": uid})
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = [stats["technical"][0] + stats["productive"][0], stats["technical"][1] + stats["productive"][1]]
    return {"technical_found": stats["technical"][0], "technical_total": stats["technical"][1],
            "technical_2023plus_found": stats["technical_2023plus"][0],
            "technical_2023plus_total": stats["technical_2023plus"][1],
            "productive_found": stats["productive"][0], "productive_total": stats["productive"][1],
            "all_found": tot[0], "all_total": tot[1]}


def write_csv(p, rows, fields):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------- main
def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", default=cfg["search"]["default_blocks"])
    ap.add_argument("--sources", nargs="+", default=cfg["search"]["sources"])
    ap.add_argument("--no-enrich", action="store_true")
    ap.add_argument("--no-sensitivity", action="store_true",
                    help="no consultar el conteo de la variante de 2 bloques")
    args = ap.parse_args()

    out = path(cfg, "search_out")
    mail = os.environ.get("OPENALEX_EMAIL") or cfg["search"].get("openalex_mailto") or ""
    blocks = [cfg["search"]["blocks"][b] for b in args.blocks]
    run_date = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    allrecs, counts, queries = [], {"run_date": run_date, "blocks": args.blocks,
                                    "year_from": cfg["search"]["year_from"],
                                    "year_to": cfg["search"]["year_to"], "sources": {}}, {}
    fns = {"openalex": lambda: search_openalex(blocks, cfg, mail),
           "semanticscholar": lambda: search_s2(blocks, cfg),
           "arxiv": lambda: search_arxiv(blocks, cfg)}
    for s in args.sources:
        print(f"== {s}", flush=True)
        recs, total, q = fns[s]()
        for r in recs:
            r["source"] = s
        write_csv(out / f"raw_{s}.csv", recs, [f for f in FIELDS if f not in ("uid", "sources")] + ["arxiv_categories"])
        counts["sources"][s] = {"api_total": total, "retrieved": len(recs)}
        queries[s] = q
        allrecs += recs

    merged = dedup(allrecs)
    counts["identified_total"] = len(allrecs)
    counts["unique_after_dedup"] = len(merged)
    counts["duplicates_removed"] = len(allrecs) - len(merged)
    counts["by_year"] = {}
    for r in merged:
        counts["by_year"][str(r["year"])] = counts["by_year"].get(str(r["year"]), 0) + 1
    counts["overlap"] = {}
    for r in merged:
        counts["overlap"][r["sources"]] = counts["overlap"].get(r["sources"], 0) + 1

    if not args.no_enrich:
        counts["enriched_from_openalex"] = enrich_openalex(merged, mail)
    counts["with_abstract"] = sum(1 for r in merged if r["abstract"])
    counts["with_references"] = sum(1 for r in merged if r["referenced_works"])

    write_csv(out / "records_dedup.csv", merged, FIELDS + ["arxiv_categories"])
    bib_path = path(cfg, "refs_bib")
    if bib_path.exists():
        counts["recall_vs_refs_bib"] = recall_check(merged, bib_path, out / "recall_check.csv")

    if not args.no_sensitivity and set(args.blocks) != {"memory", "agent"}:
        b2 = [cfg["search"]["blocks"]["memory"], cfg["search"]["blocks"]["agent"]]
        sens = {}
        for s, fn in (("openalex", lambda: count_openalex(b2, cfg, mail)),
                      ("semanticscholar", lambda: count_s2(b2, cfg)),
                      ("arxiv", lambda: count_arxiv(b2, cfg))):
            if s in args.sources:
                try:
                    sens[s] = fn()
                except Exception as e:  # noqa: BLE001
                    sens[s] = f"error: {e}"
                time.sleep(3)
        counts["sensitivity_two_blocks_api_totals"] = sens

    write_json(out / "counts.json", counts)
    with open(out / "queries.txt", "w", encoding="utf-8") as f:
        f.write(f"# Run: {run_date}\n# Blocks: {args.blocks}\n\n")
        for s, q in queries.items():
            f.write(f"[{s}]\n{q}\n\n")
    print(json.dumps({k: v for k, v in counts.items() if k not in ("by_year", "overlap")}, indent=2))


if __name__ == "__main__":
    main()
