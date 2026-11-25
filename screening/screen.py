"""Screening (título+abstract) y codificación (texto completo) con dos LLMs.

Etapas:
  python screening/screen.py screen [--dry-run] [--limit N] [--providers openai anthropic]
  python screening/screen.py code   [--dry-run] [--limit N] [--include-bib-technical]
  python screening/screen.py tiebreak [--dry-run] [--limit N]   (3er LLM, xAI/Grok, solo conflictos)

- Keys: variables de entorno OPENAI_API_KEY y ANTHROPIC_API_KEY (nunca en archivos).
- Modelos, temperatura (0), precios y versiones de prompt: config.yaml.
- Prompts versionados: screening/prompts/<version>.txt (cambiar la versión invalida la caché).
- Caché: results/screening/cache/ (re-correr no repite llamadas ya hechas).
- Log de cada llamada: results/logs/llm_calls_log.jsonl (modelo pedido y devuelto, fecha,
  tokens, sha del prompt). Resumen para la declaración de IA: ai_usage_manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import (csv_delimiter, load_config, model_tag, norm_arxiv, norm_decision,  # noqa: E402
                    norm_title, parse_bib, path, read_csv_any, resolve_screening, write_json)
from llm_clients import LLM, MockLLM, load_prompt, sha256  # noqa: E402
import os  # noqa: E402

DECISIONS = {"include", "exclude", "uncertain"}


# ------------------------------------------------------------------ data
def read_csv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict], fields=None):
    fields = fields or (list(rows[0]) if rows else ["uid"])
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fill(template: str, **kw) -> str:
    # str.format con llaves dobles en el template para el JSON de ejemplo
    return template.format(**{k: ("" if v is None else v) for k, v in kw.items()})


# ------------------------------------------------------------------ full text
def pdf_index(pdf_dir: Path) -> dict:
    idx = {}
    if pdf_dir.exists():
        for p in pdf_dir.glob("*.pdf"):
            a = norm_arxiv(p.stem)
            if a:
                idx[a] = p
    return idx


def extract_text(pdf: Path, cache_dir: Path, max_chars: int) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / (pdf.stem + ".txt")
    if cp.exists():
        txt = cp.read_text(encoding="utf-8")
    else:
        from pypdf import PdfReader
        try:
            reader = PdfReader(str(pdf))
            txt = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        except Exception as e:  # noqa: BLE001
            print(f"   pypdf falló en {pdf.name}: {e}")
            txt = ""
        cp.write_text(txt, encoding="utf-8")
    # cortar la bibliografía (último encabezado References/Bibliography)
    ms = list(re.finditer(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", txt))
    if ms and ms[-1].start() > len(txt) * 0.4:
        txt = txt[:ms[-1].start()]
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt[:max_chars]


# ------------------------------------------------------------------ validators
def screen_validator(d):
    p = []
    if d.get("decision") not in DECISIONS:
        p.append(f"decision must be one of {sorted(DECISIONS)}")
    return p


def make_code_validator(codebook):
    def v(d):
        p = []
        for ax, spec in codebook["axes"].items():
            val = d.get(ax)
            if not isinstance(val, dict) or val.get("primary") not in spec["codes"]:
                p.append(f"{ax}.primary must be one of {list(spec['codes'])}")
        return p
    return v


# ------------------------------------------------------------------ models
def build_models(cfg, stage, providers, out, dry):
    key = {"screen": "screening_models", "code": "coding_models", "tiebreak": "tiebreak_models"}[stage]
    log = out / "llm_calls_log.jsonl"
    if os.environ.get("MEM_MOCK") == "1":
        cb = yaml.safe_load((HERE / "codebook.yaml").read_text(encoding="utf-8"))
        return {pr: MockLLM(pr, cfg["llm"][key][pr], codebook=cb) for pr in providers}
    return {pr: LLM(pr, cfg["llm"][key][pr], cfg, out / "cache", log, dry_run=dry) for pr in providers}


def estimate_cost(cfg, stage, models, prompts_chars):
    est_out = cfg["llm"]["est_output_tokens"][{"screen": "screening", "code": "coding",
                                               "tiebreak": "tiebreak"}[stage]]
    tin = sum(prompts_chars) / 4
    res = {}
    for pr, m in models.items():
        price = cfg["llm"]["prices"].get(m.model.removeprefix("MOCK-"))
        n = len(prompts_chars)
        cost = (tin * price[0] + n * est_out * price[1]) / 1e6 if price else None
        res[pr] = {"model": m.model, "calls": n, "est_input_tokens": int(tin),
                   "est_output_tokens": n * est_out,
                   "est_cost_usd": round(cost, 2) if cost is not None else "precio no configurado"}
    return res


def run_parallel(models, jobs, cfg):
    """jobs: list of dicts(uid, system, user, ...). Devuelve {provider: {uid: result}}."""
    results = {pr: {} for pr in models}
    workers = cfg["llm"].get("workers", 4)
    for pr, m in models.items():
        print(f"== {pr}: {m.model} ({len(jobs)} papers)", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(m.call, **{k: v for k, v in j.items() if k != "meta"}): j["uid"]
                    for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                results[pr][futs[f]] = f.result()
                if i % 50 == 0 or i == len(jobs):
                    print(f"   {pr}: {i}/{len(jobs)}", flush=True)
    return results


def update_manifest(out, cfg, stage, models, prompt_version, prompt_sha, n):
    mp = out / "ai_usage_manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"stages": {}}
    calls = []
    lp = out / "llm_calls_log.jsonl"
    if lp.exists():
        calls = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
    want = {pr: m.model for pr, m in models.items()}
    # solo las llamadas de ESTOS modelos (en el log conviven p.ej. codificación cara y barata)
    sc = [c for c in calls if c.get("stage") == stage and "error" not in c
          and want.get(c.get("provider")) == c.get("model_requested")]
    entry = {
        "papers": n,
        "prompt_version": prompt_version, "prompt_sha256": prompt_sha,
        "temperature_config": cfg["llm"]["temperature"],
        "models": {pr: {"requested": m.model,
                        "returned": sorted({c["model_returned"] for c in sc if c["provider"] == pr}),
                        "temperature_used": sorted({str(c["temperature"]) for c in sc if c["provider"] == pr}),
                        "api_calls": sum(1 for c in sc if c["provider"] == pr),
                        "input_tokens": sum(c.get("input_tokens") or 0 for c in sc if c["provider"] == pr),
                        "output_tokens": sum(c.get("output_tokens") or 0 for c in sc if c["provider"] == pr)}
                   for pr, m in models.items()},
        "first_call": min((c["timestamp"] for c in sc), default=None),
        "last_call": max((c["timestamp"] for c in sc), default=None),
        "errors": sum(1 for c in calls if c.get("stage") == stage and "error" in c
                      and want.get(c.get("provider")) == c.get("model_requested")),
        "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    man["stages"][stage] = entry                       # última corrida de la etapa
    man.setdefault("runs", {})[f"{stage}:{model_tag(want)}"] = entry   # historial por modelos
    write_json(mp, man)


# ------------------------------------------------------------------ stage: screen
def stage_screen(cfg, args):
    out = path(cfg, "screening_out")
    recs = read_csv(path(cfg, "search_out") / "records_dedup.csv")
    if args.limit:
        recs = recs[: args.limit]
    pv = cfg["llm"]["prompt_versions"]["screening"]
    system, tmpl, psha = load_prompt(HERE / "prompts", pv)
    jobs, no_abs = [], 0
    for r in recs:
        abstract = r["abstract"] or "(no abstract available)"
        no_abs += not r["abstract"]
        user = fill(tmpl, title=r["title"], year=r["year"], venue=r["venue"], abstract=abstract)
        jobs.append({"stage": "screen", "uid": r["uid"], "system": system, "user": user,
                     "prompt_version": pv, "prompt_sha": psha, "validator": screen_validator,
                     "max_tokens": cfg["llm"]["screening_max_tokens"]})
    models = build_models(cfg, "screen", args.providers, out, args.dry_run)
    est = estimate_cost(cfg, "screen", models, [len(j["system"]) + len(j["user"]) for j in jobs])
    if args.dry_run:
        (out / "dry_run_example_prompt_screen.txt").write_text(
            "## SYSTEM\n" + jobs[0]["system"] + "\n\n## USER\n" + jobs[0]["user"], encoding="utf-8")
        summ = {"stage": "screen", "papers": len(jobs), "papers_without_abstract": no_abs,
                "prompt_version": pv, "prompt_sha256": psha, "estimate": est}
        write_json(out / "dry_run_summary_screen.json", summ)
        print(json.dumps(summ, indent=2))
        return
    res = run_parallel(models, jobs, cfg)
    rows = []
    for r in recs:
        row = {"uid": r["uid"], "title": r["title"], "year": r["year"], "doi": r["doi"],
               "arxiv_id": r["arxiv_id"], "has_abstract": int(bool(r["abstract"]))}
        decs = []
        for pr in args.providers:
            p = res[pr][r["uid"]]["parsed"] or {}
            d = p.get("decision", "error")
            decs.append(d)
            row[f"{pr}_decision"] = d
            row[f"{pr}_criteria"] = ";".join(p.get("criteria_met", []) or [])
            row[f"{pr}_exclusion"] = ";".join(p.get("exclusion_reasons", []) or [])
            row[f"{pr}_survey_or_benchmark"] = p.get("is_survey_or_benchmark", "")
            row[f"{pr}_confidence"] = p.get("confidence", "")
            row[f"{pr}_rationale"] = p.get("rationale", "")
        # Regla: ambos include -> include; ambos exclude -> exclude; resto -> revisión humana
        if all(d == "include" for d in decs):
            row["consensus"] = "include"
        elif all(d == "exclude" for d in decs):
            row["consensus"] = "exclude"
        else:
            row["consensus"] = "human_review"
        rows.append(row)
    write_csv(out / "screening_results.csv", rows)
    conf = [r for r in rows if r["consensus"] == "human_review"]
    for r in conf:
        r["human_decision"] = ""
        r["human_notes"] = ""
    hr = out / "conflicts_for_human.csv"
    if not hr.exists() or args.overwrite_conflicts:
        write_csv(hr, conf, (list(conf[0]) if conf else ["uid", "title", "human_decision", "human_notes"]))
    else:
        print(f"   {hr.name} ya existe (no se sobrescribe; usa --overwrite-conflicts)")
    update_manifest(out, cfg, "screen", models, pv, psha, len(jobs))
    c = {k: sum(1 for r in rows if r["consensus"] == k) for k in ("include", "exclude", "human_review")}
    print("Consenso:", c)


# ------------------------------------------------------------------ stage: code
def included_set(cfg, out, args):
    sr = out / "screening_results.csv"
    if not sr.exists():
        sys.exit("Falta screening_results.csv: corre primero la etapa 'screen'.")
    # Regla: consenso LLM; en conflictos, humano > tercer LLM (tiebreak) > pendiente
    res = resolve_screening(cfg)
    pending = [u for u, d in res.items() if d["decision"] == "pending"]
    if pending and not args.ignore_pending:
        print(f"OJO: {len(pending)} conflictos sin decisión (ni humana ni tiebreak); se tratan como "
              f"excluidos. Completa human_decision en conflicts_for_human.csv o usa --ignore-pending.")
    src = {}
    for d in res.values():
        if d["consensus"] == "human_review":
            src[f"{d['source']}:{d['decision']}"] = src.get(f"{d['source']}:{d['decision']}", 0) + 1
    if src:
        print("Conflictos resueltos:", src)
    inc = {u for u, d in res.items() if d["decision"] == "include"}
    recs = {r["uid"]: r for r in read_csv(path(cfg, "search_out") / "records_dedup.csv")}
    items = [dict(recs[u], origin="search") for u in sorted(inc) if u in recs]
    if args.include_bib_technical:
        # agrega papers técnicos de refs.bib (otras fuentes / snowballing) que la búsqueda no trajo
        # solo los que NO están en el corpus screened (identificados por "otras fuentes" en PRISMA);
        # los que sí estaban y el screening excluyó no se reincorporan automáticamente.
        have_arx = {r["arxiv_id"] for r in recs.values() if r["arxiv_id"]}
        have_ti = {norm_title(r["title"]) for r in recs.values()}
        for b in parse_bib(path(cfg, "refs_bib")):
            if b["arxiv"] and b["arxiv"] not in have_arx and norm_title(b["title"]) not in have_ti:
                items.append({"uid": f"BIB_{b['key']}", "title": b["title"], "year": b["year"],
                              "abstract": "", "arxiv_id": b["arxiv"], "doi": b["doi"],
                              "venue": "", "origin": "other_sources(refs.bib)"})
    return items


def stage_code(cfg, args):
    out = path(cfg, "screening_out")
    codebook = yaml.safe_load((HERE / "codebook.yaml").read_text(encoding="utf-8"))
    items = included_set(cfg, out, args)
    if args.only_reference_cached:
        # mismos papers que ya codificaron los modelos de referencia (caros): para code_compare
        ref = cfg["llm"].get("coding_reference_models", {})
        have = None
        for pr, mdl in ref.items():
            d = out / "cache" / pr / mdl
            u = {json.loads(p.read_text(encoding="utf-8")).get("meta", {}).get("uid")
                 for p in d.glob("code_*.json")} if d.exists() else set()
            have = u if have is None else have & u
        items = [i for i in items if i["uid"] in (have or set())]
        print(f"   --only-reference-cached: {len(items)} papers codificados antes con {ref}")
    if args.limit:
        items = items[: args.limit]
    pv = cfg["llm"]["prompt_versions"]["coding"]
    system, tmpl, psha = load_prompt(HERE / "prompts", pv)
    pidx = pdf_index(path(cfg, "pdf_dir"))
    maxc = cfg["llm"]["max_fulltext_chars"]
    jobs, src_count = [], {"fulltext_pdf": 0, "abstract": 0, "none": 0}
    meta = {}
    for it in items:
        pdf = pidx.get(it.get("arxiv_id", ""))
        if pdf:
            text, src = extract_text(pdf, out / "fulltext_cache", maxc), "full text (PDF)"
            if len(text) < 2000:
                text, src = (it.get("abstract") or text), "abstract (PDF extraction failed)"
        elif it.get("abstract"):
            text, src = it["abstract"], "title and abstract only"
        else:
            text, src = "", "none"
        key = "fulltext_pdf" if src.startswith("full") else ("abstract" if text else "none")
        src_count[key] += 1
        meta[it["uid"]] = {"text_source": key, "pdf": pdf.name if pdf else "", "chars": len(text),
                           "origin": it.get("origin", "")}
        if not text:
            continue
        user = fill(tmpl, title=it["title"], year=it["year"], text_source=src, text=text)
        jobs.append({"stage": "code", "uid": it["uid"], "system": system, "user": user,
                     "prompt_version": pv, "prompt_sha": psha,
                     "validator": make_code_validator(codebook),
                     "max_tokens": cfg["llm"]["coding_max_tokens"]})
    models = build_models(cfg, "code", args.providers, out, args.dry_run)
    est = estimate_cost(cfg, "code", models, [len(j["system"]) + len(j["user"]) for j in jobs])
    if args.dry_run:
        if jobs:
            ex = jobs[0]["user"]
            (out / "dry_run_example_prompt_code.txt").write_text(
                "## SYSTEM\n" + jobs[0]["system"] + "\n\n## USER\n" + ex[:6000] +
                ("\n...[truncado en este ejemplo]..." if len(ex) > 6000 else ""), encoding="utf-8")
        summ = {"stage": "code", "papers": len(items), "with_text": len(jobs),
                "text_sources": src_count, "prompt_version": pv, "prompt_sha256": psha,
                "estimate": est}
        write_json(out / "dry_run_summary_code.json", summ)
        write_csv(out / "dry_run_code_inputs.csv",
                  [dict(uid=u, title=next(i["title"] for i in items if i["uid"] == u), **m)
                   for u, m in meta.items()])
        print(json.dumps(summ, indent=2))
        return
    res = run_parallel(models, jobs, cfg)
    axes = list(codebook["axes"])
    rows = []
    for it in items:
        if it["uid"] not in res[args.providers[0]]:
            continue
        row = {"uid": it["uid"], "title": it["title"], "year": it["year"],
               "arxiv_id": it.get("arxiv_id", ""), "doi": it.get("doi", ""), **meta[it["uid"]]}
        for pr in args.providers:
            p = res[pr][it["uid"]]["parsed"] or {}
            row[f"{pr}_system_name"] = p.get("system_name", "")
            row[f"{pr}_contribution_type"] = p.get("contribution_type", "")
            row[f"{pr}_setting"] = p.get("productive_setting", "")
            for ax in axes:
                v = p.get(ax) or {}
                row[f"{pr}_{ax}"] = v.get("primary", "error")
                row[f"{pr}_{ax}_secondary"] = ";".join(v.get("secondary") or [])
                row[f"{pr}_{ax}_evidence"] = v.get("evidence", "")
        for ax in axes:
            vals = {row[f"{pr}_{ax}"] for pr in args.providers}
            row[f"agree_{ax}"] = int(len(vals) == 1)
            row[f"final_{ax}"] = vals.pop() if len(vals) == 1 else ""   # vacío = resolver a mano
        rows.append(row)
    tag = model_tag({pr: m.model for pr, m in models.items()})
    write_csv(out / f"coding_results__{tag}.csv", rows)          # siempre, por modelos
    partial = bool(args.limit or args.only_reference_cached)
    if not partial:
        main_p = out / "coding_results.csv"
        if main_p.exists():                                     # nunca pisar sin respaldo
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.copy2(main_p, out / f"coding_results.prev-{stamp}.csv")
        write_csv(main_p, rows)
    else:
        print(f"   Corrida parcial: resultados en coding_results__{tag}.csv (coding_results.csv no se toca)")
    nr = [dict(uid=u, title=next(i["title"] for i in items if i["uid"] == u), **m)
          for u, m in meta.items() if m["text_source"] == "none"]
    write_csv(out / "coding_not_retrieved.csv", nr,
              ["uid", "title", "text_source", "pdf", "chars", "origin"])
    update_manifest(out, cfg, "code", models, pv, psha, len(jobs))
    print(f"Codificados: {len(rows)}  (fuentes de texto: {src_count})")


# ------------------------------------------------------------------ stage: tiebreak
TB_COLS = ["uid", "title", "llm_tiebreak", "tiebreak_decision", "tiebreak_criteria", "tiebreak_exclusion",
           "tiebreak_confidence", "tiebreak_rationale", "tiebreak_model"]


def stage_tiebreak(cfg, args):
    """Tercer LLM (xAI/Grok) desempata los conflictos del screening con el MISMO prompt screen_v1.
    Escribe tiebreak_results.csv y agrega las columnas llm_tiebreak / tiebreak_rationale a
    conflicts_for_human.csv SIN tocar human_decision. 'uncertain' queda para revisión humana."""
    out = path(cfg, "screening_out")
    cp = out / "conflicts_for_human.csv"
    if not cp.exists():
        sys.exit("Falta conflicts_for_human.csv: corre primero la etapa 'screen'.")
    conf = read_csv_any(cp)
    if args.limit:
        conf = conf[: args.limit]
    recs = {r["uid"]: r for r in read_csv(path(cfg, "search_out") / "records_dedup.csv")}
    pv = cfg["llm"]["prompt_versions"]["screening"]
    system, tmpl, psha = load_prompt(HERE / "prompts", pv)
    jobs = []
    for c in conf:
        r = recs.get(c["uid"])
        if not r:
            continue
        user = fill(tmpl, title=r["title"], year=r["year"], venue=r["venue"],
                    abstract=r["abstract"] or "(no abstract available)")
        jobs.append({"stage": "tiebreak", "uid": r["uid"], "system": system, "user": user,
                     "prompt_version": pv, "prompt_sha": psha, "validator": screen_validator,
                     "max_tokens": cfg["llm"]["screening_max_tokens"]})
    providers = list(cfg["llm"]["tiebreak_models"])
    models = build_models(cfg, "tiebreak", providers, out, args.dry_run)
    est = estimate_cost(cfg, "tiebreak", models, [len(j["system"]) + len(j["user"]) for j in jobs])
    if args.dry_run:
        summ = {"stage": "tiebreak", "conflicts": len(jobs), "prompt_version": pv,
                "prompt_sha256": psha, "estimate": est}
        write_json(out / "dry_run_summary_tiebreak.json", summ)
        print(json.dumps(summ, indent=2))
        return
    res = run_parallel(models, jobs, cfg)
    pr = providers[0]
    old = {r["uid"]: r for r in read_csv_any(out / "tiebreak_results.csv")} if (out / "tiebreak_results.csv").exists() else {}
    for j in jobs:
        d = res[pr][j["uid"]]
        p = d["parsed"] or {}
        dec = p.get("decision", "error")
        old[j["uid"]] = {
            "uid": j["uid"], "title": recs[j["uid"]]["title"],
            "llm_tiebreak": dec if dec in ("include", "exclude") else "",
            "tiebreak_decision": dec,
            "tiebreak_criteria": ";".join(p.get("criteria_met", []) or []),
            "tiebreak_exclusion": ";".join(p.get("exclusion_reasons", []) or []),
            "tiebreak_confidence": p.get("confidence", ""),
            "tiebreak_rationale": p.get("rationale", ""),
            "tiebreak_model": (d.get("meta") or {}).get("model_returned", models[pr].model),
        }
    order = [c["uid"] for c in read_csv_any(cp)]
    rows = [old[u] for u in order if u in old]
    write_csv(out / "tiebreak_results.csv", rows, TB_COLS)
    # Agregar columnas al CSV de conflictos (relee el archivo actual para no pisar lo que ya llenaste)
    try:
        cur = read_csv_any(cp)
        fields = list(cur[0].keys()) if cur else []
        for col in ("llm_tiebreak", "tiebreak_rationale"):
            if col not in fields:
                fields.append(col)
        for r in cur:
            t = old.get(r["uid"])
            if t:
                r["llm_tiebreak"] = t["llm_tiebreak"] or f"({t['tiebreak_decision']})"
                r["tiebreak_rationale"] = t["tiebreak_rationale"]
        with open(cp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter=csv_delimiter(cp), extrasaction="ignore")
            w.writeheader()
            w.writerows(cur)
    except PermissionError:
        print(f"   No pude escribir {cp.name} (¿abierto en Excel?). Los resultados están igual en "
              f"tiebreak_results.csv y cuentan para la decisión final.")
    update_manifest(out, cfg, "tiebreak", models, pv, psha, len(jobs))
    from collections import Counter
    cnt = Counter(r["tiebreak_decision"] for r in rows)
    print(f"Tiebreak ({models[pr].model}): {dict(cnt)}  -> 'uncertain'/'error' quedan para revisión humana")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "code", "tiebreak"])
    ap.add_argument("--dry-run", action="store_true", help="arma prompts y estima costo sin llamar a APIs")
    ap.add_argument("--limit", type=int, default=0, help="procesar solo los primeros N (prueba)")
    ap.add_argument("--providers", nargs="+", default=["openai", "anthropic"])
    ap.add_argument("--include-bib-technical", action="store_true",
                    help="(code) suma papers técnicos de refs.bib que la búsqueda no recuperó")
    ap.add_argument("--ignore-pending", action="store_true")
    ap.add_argument("--only-reference-cached", action="store_true",
                    help="(code) solo los papers ya codificados por coding_reference_models (test-cost)")
    ap.add_argument("--overwrite-conflicts", action="store_true")
    ap.add_argument("--mock", action="store_true",
                    help="prueba SIN keys con un LLM falso; salidas en results/mocks/screening")
    args = ap.parse_args()
    if args.mock:
        os.environ["MEM_MOCK"] = "1"
    cfg = load_config()
    {"screen": stage_screen, "code": stage_code, "tiebreak": stage_tiebreak}[args.stage](cfg, args)


if __name__ == "__main__":
    main()
