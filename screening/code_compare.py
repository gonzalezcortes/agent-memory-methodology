"""Robustness check: codificación con modelos livianos vs modelos de referencia (caros).

Uso:  python screening/code_compare.py
Lee las respuestas en caché (results/screening/cache/<proveedor>/<modelo>/code_*.json) de:
  - modelos actuales de codificación   (config llm.coding_models, p.ej. gpt-6-luna, claude-haiku-5-5)
  - modelos de referencia              (config llm.coding_reference_models, gpt-6.2-sol, claude-sonnet-5-5)
y compara, en los papers codificados por ambos, campo por campo:
  - categóricos (código primario de cada eje, contribution_type, productive_setting): kappa de Cohen + % acuerdo
  - multi-etiqueta (primario ∪ secundarios de cada eje): Jaccard promedio + % de coincidencia exacta
Pares: mismo proveedor (barato vs caro), cruzados, y barato-barato / caro-caro como línea base.
Marca los campos con kappa < 0.6 (o indefinido). Salidas: code_model_comparison.json / .csv
Además registra la corrida de referencia en ai_usage_manifest.json (stages.code_reference).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import load_config, path, write_json  # noqa: E402
from kappa import interp, kappa_block  # noqa: E402

THRESH = 0.6
CAT_EXTRA = ["contribution_type", "productive_setting"]


def load_cache(out: Path, provider: str, model: str) -> dict:
    d = out / "cache" / provider / model
    res = {}
    if not d.exists():
        return res
    for p in sorted(d.glob("code_*.json"), key=lambda p: p.stat().st_mtime):
        j = json.loads(p.read_text(encoding="utf-8"))
        uid, parsed = (j.get("meta") or {}).get("uid"), j.get("parsed")
        if uid and parsed:
            res[uid] = j      # el más reciente gana
    return res


def labels(v) -> set:
    if not isinstance(v, dict):
        return set()
    s = {v.get("primary")} | set(v.get("secondary") or [])
    return {x for x in s if isinstance(x, str) and x}


def norm_cat(x):
    return (str(x).strip().lower() if x not in (None, "") else "")


def compare(a: dict, b: dict, axes: list) -> tuple[dict, int]:
    uids = sorted(set(a) & set(b))
    fields = {}
    for ax in axes:
        pa = [norm_cat((a[u]["parsed"].get(ax) or {}).get("primary")) for u in uids]
        pb = [norm_cat((b[u]["parsed"].get(ax) or {}).get("primary")) for u in uids]
        k = kappa_block(pa, pb)
        js, ex = [], []
        for u in uids:
            la, lb = labels(a[u]["parsed"].get(ax)), labels(b[u]["parsed"].get(ax))
            if la or lb:
                js.append(len(la & lb) / len(la | lb))
                ex.append(la == lb)
        fields[ax] = {"type": "categorical(primary)+multilabel", "n": k["n"], "kappa": k["kappa"],
                      "agreement": k["agreement"], "interpretation": interp(k["kappa"]),
                      "jaccard_mean": round(sum(js) / len(js), 3) if js else None,
                      "exact_set_match": round(sum(ex) / len(ex), 3) if ex else None,
                      "low_agreement": k["kappa"] is None or k["kappa"] < THRESH}
    for f in CAT_EXTRA:
        pa = [norm_cat(a[u]["parsed"].get(f)) for u in uids]
        pb = [norm_cat(b[u]["parsed"].get(f)) for u in uids]
        k = kappa_block(pa, pb)
        fields[f] = {"type": "categorical", "n": k["n"], "kappa": k["kappa"], "agreement": k["agreement"],
                     "interpretation": interp(k["kappa"]),
                     "low_agreement": k["kappa"] is None or k["kappa"] < THRESH}
    return fields, len(uids)


def summarize(fields: dict, axes: list) -> dict:
    ks = [fields[a]["kappa"] for a in axes if fields[a]["kappa"] is not None]
    ag = [fields[a]["agreement"] for a in axes if fields[a]["agreement"] is not None]
    js = [fields[a]["jaccard_mean"] for a in axes if fields[a].get("jaccard_mean") is not None]
    return {"mean_kappa_axes": round(sum(ks) / len(ks), 3) if ks else None,
            "min_kappa_axes": min(ks) if ks else None, "max_kappa_axes": max(ks) if ks else None,
            "mean_agreement_axes": round(sum(ag) / len(ag), 3) if ag else None,
            "mean_jaccard_axes": round(sum(js) / len(js), 3) if js else None,
            "low_agreement_fields": [f for f, v in fields.items() if v["low_agreement"]]}


def log_reference(out: Path, cfg: dict, ref: dict):
    lp, mp = out / "llm_calls_log.jsonl", out / "ai_usage_manifest.json"
    if not lp.exists():
        return
    calls = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
    sc = [c for c in calls if c.get("stage") == "code" and "error" not in c
          and ref.get(c.get("provider")) == c.get("model_requested")]
    if not sc:
        return
    man = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"stages": {}}
    man["stages"]["code_reference"] = {
        "purpose": "robustness check: subsample coded with larger models",
        "papers": len({c["uid"] for c in sc}),
        "prompt_version": sc[-1].get("prompt_version"), "prompt_sha256": sc[-1].get("prompt_sha256"),
        "models": {pr: {"requested": m,
                        "returned": sorted({c["model_returned"] for c in sc if c["provider"] == pr}),
                        "temperature_used": sorted({str(c["temperature"]) for c in sc if c["provider"] == pr}),
                        "api_calls": sum(1 for c in sc if c["provider"] == pr),
                        "input_tokens": sum(c.get("input_tokens") or 0 for c in sc if c["provider"] == pr),
                        "output_tokens": sum(c.get("output_tokens") or 0 for c in sc if c["provider"] == pr)}
                   for pr, m in ref.items()},
        "first_call": min(c["timestamp"] for c in sc), "last_call": max(c["timestamp"] for c in sc),
        "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json(mp, man)


def main():
    cfg = load_config()
    out = path(cfg, "screening_out")
    axes = list(yaml.safe_load((HERE / "codebook.yaml").read_text(encoding="utf-8"))["axes"])
    cheap, ref = cfg["llm"]["coding_models"], cfg["llm"]["coding_reference_models"]
    data = {("cheap", p): load_cache(out, p, m) for p, m in cheap.items()}
    data |= {("ref", p): load_cache(out, p, m) for p, m in ref.items()}
    for (kind, p), d in data.items():
        mdl = (cheap if kind == "cheap" else ref)[p]
        print(f"   caché {kind:5s} {p:9s} {mdl:22s}: {len(d)} papers codificados")
    pairs = {
        f"openai_{cheap['openai']}_vs_{ref['openai']}": (("cheap", "openai"), ("ref", "openai")),
        f"anthropic_{cheap['anthropic']}_vs_{ref['anthropic']}": (("cheap", "anthropic"), ("ref", "anthropic")),
        f"cross_{cheap['openai']}_vs_{ref['anthropic']}": (("cheap", "openai"), ("ref", "anthropic")),
        f"cross_{cheap['anthropic']}_vs_{ref['openai']}": (("cheap", "anthropic"), ("ref", "openai")),
        f"baseline_cheap_{cheap['openai']}_vs_{cheap['anthropic']}": (("cheap", "openai"), ("cheap", "anthropic")),
        f"baseline_ref_{ref['openai']}_vs_{ref['anthropic']}": (("ref", "openai"), ("ref", "anthropic")),
    }
    res = {"generated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "threshold_kappa": THRESH, "cheap_models": cheap, "reference_models": ref, "pairs": {}}
    rows = []
    for name, (ka, kb) in pairs.items():
        fields, n = compare(data[ka], data[kb], axes)
        if n == 0:
            res["pairs"][name] = {"n_papers": 0, "note": "sin papers en común todavía"}
            continue
        res["pairs"][name] = {"n_papers": n, "summary": summarize(fields, axes), "fields": fields}
        for f, v in fields.items():
            rows.append({"pair": name, "field": f, "n": v["n"], "kappa": v["kappa"],
                         "agreement": v["agreement"], "jaccard_mean": v.get("jaccard_mean", ""),
                         "exact_set_match": v.get("exact_set_match", ""), "interpretation": v["interpretation"],
                         "low_agreement_flag": int(v["low_agreement"])})
    # summary: same-provider pairs
    same = [v for k, v in res["pairs"].items() if not k.startswith(("cross", "baseline")) and v.get("n_papers")]
    if same:
        ks = [v["summary"]["mean_kappa_axes"] for v in same if v["summary"]["mean_kappa_axes"] is not None]
        res["paper_summary"] = {
            "n_papers": min(v["n_papers"] for v in same),
            "mean_kappa_same_provider": round(sum(ks) / len(ks), 3) if ks else None,
            "min_kappa_same_provider": min((v["summary"]["min_kappa_axes"] for v in same
                                            if v["summary"]["min_kappa_axes"] is not None), default=None),
            "mean_agreement_same_provider": round(sum(v["summary"]["mean_agreement_axes"] or 0 for v in same) / len(same), 3),
            "low_agreement_fields": sorted({f for v in same for f in v["summary"]["low_agreement_fields"]}),
        }
    write_json(out / "code_model_comparison.json", res)
    with open(out / "code_model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "field", "n", "kappa", "agreement", "jaccard_mean",
                                          "exact_set_match", "interpretation", "low_agreement_flag"])
        w.writeheader()
        w.writerows(rows)
    log_reference(out, cfg, ref)
    print()
    for name, v in res["pairs"].items():
        if not v.get("n_papers"):
            print(f"{name}: {v.get('note')}")
            continue
        s = v["summary"]
        print(f"{name}: n={v['n_papers']}  kappa medio ejes={s['mean_kappa_axes']}  "
              f"(min {s['min_kappa_axes']}, max {s['max_kappa_axes']})  acuerdo medio={s['mean_agreement_axes']}  "
              f"Jaccard={s['mean_jaccard_axes']}")
        if s["low_agreement_fields"]:
            print(f"    ⚠ campos con kappa < {THRESH} o indefinido: {', '.join(s['low_agreement_fields'])}")
    if "paper_summary" in res:
        print("\nSummary:", json.dumps(res["paper_summary"], ensure_ascii=False))
    print(f"\nDetalle: {out / 'code_model_comparison.csv'}")


if __name__ == "__main__":
    main()
