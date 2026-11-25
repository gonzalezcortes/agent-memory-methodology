"""Muestra aleatoria (semilla fija) para validación humana del screening.

Uso:  python screening/human_sample.py [--n 50] [--stratified]
Genera:
  results/screening/human_validation_sample.csv  -> para que TÚ completes human_decision
       (include / exclude) y human_notes, SIN ver lo que dijeron los LLMs (ciego).
  results/screening/human_validation_key.csv     -> decisiones de los LLMs (no abrir antes).
Con --stratified la muestra mezcla mitad consenso-include y mitad resto (más informativa
cuando hay pocos incluidos); por defecto es aleatoria simple sobre todo el corpus screened.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import load_config, path, read_csv_any  # noqa: E402


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["validation"]["sample_size"])
    ap.add_argument("--seed", type=int, default=cfg["validation"]["seed"])
    ap.add_argument("--stratified", action="store_true")
    ap.add_argument("--force", action="store_true", help="sobrescribir una muestra ya existente")
    ap.add_argument("--tiebreak", action="store_true",
                    help="muestra de conflictos resueltos por el 3er LLM (tiebreak_validation_sample.csv)")
    args = ap.parse_args()
    out = path(cfg, "screening_out")
    if args.tiebreak:
        return tiebreak_sample(cfg, out, args)
    sp = out / "human_validation_sample.csv"
    if sp.exists() and not args.force:
        sys.exit(f"{sp.name} ya existe (podría tener tus decisiones). Usa --force para rehacerla.")
    rows = read_csv(out / "screening_results.csv")
    recs = {r["uid"]: r for r in read_csv(path(cfg, "search_out") / "records_dedup.csv")}
    rng = random.Random(args.seed)
    if args.stratified:
        inc = [r for r in rows if r["consensus"] == "include"]
        rest = [r for r in rows if r["consensus"] != "include"]
        k = min(len(inc), args.n // 2)
        sample = rng.sample(inc, k) + rng.sample(rest, min(len(rest), args.n - k))
        rng.shuffle(sample)
    else:
        sample = rng.sample(rows, min(args.n, len(rows)))
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "title", "year", "venue", "link", "abstract", "human_decision", "human_notes"])
        for r in sample:
            rec = recs.get(r["uid"], {})
            link = (f"https://doi.org/{rec.get('doi')}" if rec.get("doi") else
                    f"https://arxiv.org/abs/{rec.get('arxiv_id')}" if rec.get("arxiv_id") else "")
            w.writerow([r["uid"], r["title"], r["year"], rec.get("venue", ""), link,
                        rec.get("abstract", ""), "", ""])
    with open(out / "human_validation_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "openai_decision", "anthropic_decision", "consensus"])
        for r in sample:
            w.writerow([r["uid"], r.get("openai_decision", ""), r.get("anthropic_decision", ""), r["consensus"]])
    print(f"Muestra de {len(sample)} (seed={args.seed}) -> {sp}")


def tiebreak_sample(cfg, out, args):
    """Muestra ciega (semilla fija) de conflictos que el 3er LLM resolvió como include/exclude."""
    n = args.n if args.n != cfg["validation"]["sample_size"] else cfg["validation"].get("tiebreak_sample_size", 60)
    sp = out / "tiebreak_validation_sample.csv"
    if sp.exists() and not args.force:
        sys.exit(f"{sp.name} ya existe (podría tener tus decisiones). Usa --force para rehacerla.")
    tp = out / "tiebreak_results.csv"
    if not tp.exists():
        sys.exit("Falta tiebreak_results.csv: corre primero 'screen.py tiebreak'.")
    tb = [r for r in read_csv_any(tp) if r.get("llm_tiebreak") in ("include", "exclude")]
    recs = {r["uid"]: r for r in read_csv(path(cfg, "search_out") / "records_dedup.csv")}
    sample = random.Random(args.seed).sample(tb, min(n, len(tb)))
    with open(sp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["uid", "title", "year", "venue", "link", "abstract", "human_decision", "human_notes"])
        for r in sample:
            rec = recs.get(r["uid"], {})
            link = (f"https://doi.org/{rec.get('doi')}" if rec.get("doi") else
                    f"https://arxiv.org/abs/{rec.get('arxiv_id')}" if rec.get("arxiv_id") else "")
            w.writerow([r["uid"], rec.get("title", r["title"]), rec.get("year", ""), rec.get("venue", ""),
                        link, rec.get("abstract", ""), "", ""])
    with open(out / "tiebreak_validation_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "llm_tiebreak", "tiebreak_model"])
        for r in sample:
            w.writerow([r["uid"], r["llm_tiebreak"], r.get("tiebreak_model", "")])
    print(f"Muestra tiebreak de {len(sample)} (seed={args.seed}) -> {sp}")
    print("Ojo: si en esta muestra decides distinto que el LLM, manda tu decisión (humano > LLM).")


if __name__ == "__main__":
    main()
