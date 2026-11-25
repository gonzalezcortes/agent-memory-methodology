"""Utilidades compartidas para el análisis de resultados de la codificación (sin llamadas a APIs).

- Ruta de inclusión por paper (consenso LLM / humano / tiebreak / refs.bib), replicando la regla de
  common.resolve_screening pero SIN importar common.py (que carga .env).
- Pesos por código: si los dos codificadores coinciden en un eje, el código pesa 1; si discrepan,
  cada código pesa 0.5 ("split rule"). Así se usan los 1.592 papers sin adjudicación manual.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import os

import pandas as pd
import yaml

METH = Path(__file__).resolve().parents[1]  # methodology/


def _results_dir() -> Path:
    """Resolve the private results/ folder without importing common.py (which loads .env)."""
    env = (os.environ.get("RESULTS_DIR") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    wr = (os.environ.get("WORKSPACE_ROOT") or "").strip()
    if wr:
        return (Path(wr).expanduser() / "results").resolve()
    parent = METH.parent
    if (parent / "results").exists() or (parent / ".memory-paper-workspace").exists():
        return (parent / "results").resolve()
    return (METH / "data").resolve()


ROOT = METH.parent
RD = _results_dir()
SO = RD / "screening"
BO = RD / "bibliometrics"
RO = RD / "analysis"
RO.mkdir(parents=True, exist_ok=True)

AXES = ["A_content", "B_substrate", "C_grounding", "D_retrieval", "E_update", "F_forgetting",
        "G_scope", "H_world_model", "I_productive"]
EXTRA = {"CT": "contribution_type", "PS": "setting"}  # columnas openai_/anthropic_
AXIS_NAMES = {
    "A_content": "Cognitive content", "B_substrate": "Storage substrate",
    "C_grounding": "Spatio-temporal grounding", "D_retrieval": "Retrieval",
    "E_update": "Writing and updating", "F_forgetting": "Forgetting and compression",
    "G_scope": "Scope and ownership", "H_world_model": "Relation to world models",
    "I_productive": "Productive and organizational impact",
    "CT": "Contribution type", "PS": "Application setting",
}
# Etiquetas cortas en inglés para tablas/figuras
LABELS = {
    "A_content": {"W": "Working", "E": "Episodic", "S": "Semantic", "P": "Procedural", "H": "Hybrid", "NR": "Not reported"},
    "B_substrate": {"T": "Text/logs", "V": "Vector DB", "G": "Symbolic graph", "N": "Dense neural/visual",
                    "PARAM": "Parameters", "CODE": "Code library", "MIX": "Mixed", "NR": "Not reported"},
    "C_grounding": {"NONE": "None", "TIME": "Time only", "SPACE": "Space only", "ST": "Space+time",
                    "HIER": "Hierarchical spatial", "NR": "Not reported"},
    "D_retrieval": {"FULL": "Full context", "SIM": "Similarity search", "RIR": "Recency-importance-relevance",
                    "GRAPH": "Graph traversal", "TOOL": "Tool/query", "HIERR": "Hierarchical", "NR": "Not reported"},
    "E_update": {"APP": "Append", "REFL": "Reflection/summary", "EVENT": "Event-triggered",
                 "PARAM": "Weight consolidation", "STATIC": "Static", "NR": "Not reported"},
    "F_forgetting": {"NONE": "None (explicit)", "DECAY": "Decay", "CACHE": "Capacity/cache",
                     "TASK": "Task-driven", "LEARNED": "Learned/user", "CF": "Catastrophic only", "NR": "Not reported"},
    "G_scope": {"EPISODE": "Episode", "TRIALS": "Across trials", "LIFELONG": "Lifelong", "SHARED": "Shared (multi-agent)",
                "USER": "Per user", "NR": "Not reported"},
    "H_world_model": {"HIST": "History only", "STATE": "Explicit state", "DYN": "Dynamics model",
                      "NONE": "No relation", "NR": "Not reported"},
    "I_productive": {"NONE": "Technical metrics only", "TASK": "Task efficiency", "HUMAN": "Human/operator",
                     "ORG": "Organizational", "DISC": "Discussed only", "NR": "Not reported"},
    "CT": {"system": "System", "benchmark": "Benchmark", "survey": "Survey", "analysis": "Analysis"},
    "PS": {"industrial": "Industrial", "domestic": "Domestic", "service": "Service", "healthcare": "Healthcare",
           "simulated-generic": "Simulated/generic", "other": "Other"},
}
AXIS_SHORT = {"A_content": "Content", "B_substrate": "Substrate", "C_grounding": "Grounding",
              "D_retrieval": "Retrieval", "E_update": "Updating", "F_forgetting": "Forgetting",
              "G_scope": "Scope", "H_world_model": "World model", "I_productive": "Productive impact",
              "CT": "Contribution", "PS": "Setting"}
SHORT = {"A_content": "A", "B_substrate": "B", "C_grounding": "C", "D_retrieval": "D", "E_update": "E",
         "F_forgetting": "F", "G_scope": "G", "H_world_model": "H", "I_productive": "I", "CT": "CT", "PS": "PS"}
ALL_FIELDS = AXES + ["CT", "PS"]


def _norm(v) -> str:
    v = str(v or "").strip().lower()
    if v == "nan":
        v = ""
    return {"incluir": "include", "i": "include", "inc": "include", "yes": "include", "si": "include",
            "sí": "include", "excluir": "exclude", "e": "exclude", "exc": "exclude", "no": "exclude"}.get(v, v)


def read_any(p: Path) -> pd.DataFrame:
    with open(p, encoding="utf-8-sig", newline="") as f:
        head = f.read(4096)
    try:
        sep = csv.Sniffer().sniff(head, delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(p, sep=sep, dtype=str, encoding="utf-8-sig", keep_default_na=False)


def routes() -> dict:
    """uid -> 'consensus' | 'human' | 'tiebreak' | 'excluded' | 'pending' (sólo para records del screening)."""
    sr = read_any(SO / "screening_results.csv")
    human, tb = {}, {}
    for f in ("conflicts_for_human.csv", "tiebreak_validation_sample.csv"):
        fp = SO / f
        if fp.exists():
            d = read_any(fp)
            if "human_decision" in d.columns:
                for u, h in zip(d["uid"], d["human_decision"]):
                    h = _norm(h)
                    if h in ("include", "exclude"):
                        human.setdefault(u, h)
    tp = SO / "tiebreak_results.csv"
    if tp.exists():
        d = read_any(tp)
        for u, t in zip(d["uid"], d["llm_tiebreak"]):
            t = _norm(t)
            if t in ("include", "exclude"):
                tb[u] = t
    out = {}
    for u, c in zip(sr["uid"], sr["consensus"]):
        if c == "include":
            out[u] = "consensus"
        elif c == "exclude":
            out[u] = "excluded"
        elif u in human:
            out[u] = "human" if human[u] == "include" else "excluded"
        elif u in tb:
            out[u] = "tiebreak" if tb[u] == "include" else "excluded"
        else:
            out[u] = "pending"
    return out


def load_coding() -> pd.DataFrame:
    d = pd.read_csv(SO / "coding_results.csv", dtype=str, keep_default_na=False)
    rt = routes()
    d["route"] = [("bib" if str(o).startswith("other_sources") else rt.get(u, "unknown"))
                  for u, o in zip(d["uid"], d["origin"])]
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    for k, col in EXTRA.items():
        d[f"openai_{k}"] = d[f"openai_{col}"]
        d[f"anthropic_{k}"] = d[f"anthropic_{col}"]
    for f in ALL_FIELDS:
        a, b = d[f"openai_{f}"].str.strip(), d[f"anthropic_{f}"].str.strip()
        if f == "PS":  # normalizar variantes ("simulated / generic", etc.)
            a, b = a.str.lower().str.replace(" ", ""), b.str.lower().str.replace(" ", "")
        d[f"c1_{f}"], d[f"c2_{f}"] = a, b
        d[f"agreeX_{f}"] = (a == b).astype(int)
    return d


def weights(d: pd.DataFrame, f: str) -> pd.DataFrame:
    """Matriz paper x código con la split rule (1 si coinciden, 0.5/0.5 si no)."""
    rows = []
    for a, b in zip(d[f"c1_{f}"], d[f"c2_{f}"]):
        w = {}
        if a == b:
            w[a] = 1.0
        else:
            w[a] = w.get(a, 0) + 0.5
            w[b] = w.get(b, 0) + 0.5
        rows.append(w)
    m = pd.DataFrame(rows, index=d.index).fillna(0.0)
    order = [c for c in LABELS[f] if c in m.columns] + [c for c in m.columns if c not in LABELS[f]]
    return m[order]


def dist(d: pd.DataFrame, f: str, agreed_only: bool = False) -> pd.Series:
    if agreed_only:
        d = d[d[f"agreeX_{f}"] == 1]
    w = weights(d, f).sum()
    for c in LABELS[f]:
        if c not in w.index:
            w[c] = 0.0
    return w[[c for c in LABELS[f]] + [c for c in w.index if c not in LABELS[f]]]


def fmt_int(n) -> str:
    return str(int(round(n)))



def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
