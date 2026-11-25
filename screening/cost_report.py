"""Costo real por llamada según llm_calls_log.jsonl y proyección para N papers.

Uso:
  python screening/cost_report.py code          # tras `screen.py code --limit 20` (make test-cost)
  python screening/cost_report.py tiebreak
  python screening/cost_report.py screen
Precios: config.yaml (llm.prices, USD por 1M tokens). La proyección de 'code' usa el N de
incluidos según la regla final (consenso LLM; conflictos: humano > tiebreak).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_config, path, read_csv_any, resolve_screening  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "code", "tiebreak"])
    ap.add_argument("--n", type=int, default=0, help="N a proyectar (por defecto se calcula)")
    args = ap.parse_args()
    out = path(cfg, "screening_out")
    lp = out / "llm_calls_log.jsonl"
    if not lp.exists():
        sys.exit("No hay llm_calls_log.jsonl todavía.")
    calls = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
    calls = [c for c in calls if c.get("stage") == args.stage and "error" not in c]
    if not calls:
        sys.exit(f"No hay llamadas exitosas de la etapa '{args.stage}' en el log.")
    n = args.n
    if not n:
        if args.stage == "code":
            res = resolve_screening(cfg)
            n = sum(1 for d in res.values() if d["decision"] == "include")
            pend = sum(1 for d in res.values() if d["decision"] == "pending")
            print(f"Incluidos según la regla actual: {n}  (+{pend} conflictos pendientes, sin contar refs.bib)")
        elif args.stage == "tiebreak":
            n = len(read_csv_any(out / "conflicts_for_human.csv"))
        else:
            n = len(read_csv_any(out / "screening_results.csv"))
    key = {"screen": "screening_models", "code": "coding_models", "tiebreak": "tiebreak_models"}[args.stage]
    current = cfg["llm"][key]
    groups = sorted({(c["provider"], c["model_requested"]) for c in calls})
    total, shown = 0.0, False
    for prov, model in groups:
        cs = [c for c in calls if c["provider"] == prov and c["model_requested"] == model]
        is_cur = current.get(prov) == model
        price = cfg["llm"]["prices"].get(model)
        tin = sum(c.get("input_tokens") or 0 for c in cs) / len(cs)
        tout = sum(c.get("output_tokens") or 0 for c in cs) / len(cs)
        tag = "ACTUAL " if is_cur else "otro   "
        if not price:
            print(f"{tag}{prov} {model}: sin precio en config.yaml (avg in {tin:.0f}, out {tout:.0f} tokens)")
            continue
        per = (tin * price[0] + tout * price[1]) / 1e6
        print(f"{tag}{prov:9s} {model:30s} llamadas={len(cs):5d}  avg in={tin:7.0f}  avg out={tout:6.0f}  "
              f"US${per:.4f}/paper  -> {n} papers ~ US${per * n:.2f}")
        if is_cur:
            total += per * n
            shown = True
    if shown:
        print(f"TOTAL proyectado etapa '{args.stage}' con los modelos ACTUALES {current} ({n} papers): ~US${total:.2f}")
    else:
        print(f"Aún no hay llamadas de los modelos actuales {current} en esta etapa "
              f"(corre primero `make test-cost`).")


if __name__ == "__main__":
    main()
