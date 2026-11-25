"""Utilidades compartidas del pipeline (rutas, config, normalización, IDs)."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

import yaml

METH = Path(__file__).resolve().parent  # this package


def workspace_root() -> Path:
    """Workspace that holds this package and its results/ sibling.

    Override with WORKSPACE_ROOT. Otherwise: the parent of this folder if it
    looks like this project (sibling results/ or paper/, or a marker file).
    A standalone clone of this package falls back to METH (no random parent .env).
    """
    wr = (os.environ.get("WORKSPACE_ROOT") or "").strip()
    if wr:
        return Path(wr).expanduser().resolve()
    parent = METH.parent
    if (parent / "results").exists() or (parent / "paper").exists() or (parent / ".memory-paper-workspace").exists():
        return parent.resolve()
    return METH


PROJECT_ROOT = workspace_root()  # .env at workspace root, if any


def results_dir() -> Path:
    env = (os.environ.get("RESULTS_DIR") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    ws = workspace_root()
    if ws != METH:
        return (ws / "results").resolve()
    return (METH / "data").resolve()


def paper_dir() -> Path:
    env = (os.environ.get("PAPER_DIR") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    ws = workspace_root()
    if (ws / "paper").is_dir():
        return (ws / "paper").resolve()
    return ws.resolve()


def load_env() -> list[str]:
    """Load .env from the workspace root and/or methodology/ with python-dotenv.

    Variables: OPENAI_API_KEY, ANTHROPIC_API_KEY, optional XAI_API_KEY,
    S2_API_KEY, OPENALEX_API_KEY, OPENALEX_EMAIL. Existing environment
    variables are not overwritten. Does not load a parent .env unless that
    parent is this project's workspace.
    """
    loaded = []
    try:
        from dotenv import load_dotenv
    except ImportError:
        return loaded
    seen = set()
    for p in (workspace_root() / ".env", METH / ".env"):
        p = p.resolve()
        if p in seen or not p.exists():
            continue
        seen.add(p)
        load_dotenv(p, override=False)
        loaded.append(str(p))
    return loaded


load_env()


def load_config() -> dict:
    with open(METH / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Override de modelos de codificación por variables de entorno (Makefile / PowerShell)
    for prov, var in (("openai", "CODING_OPENAI_MODEL"), ("anthropic", "CODING_ANTHROPIC_MODEL")):
        v = (os.environ.get(var) or "").strip()
        if v:
            cfg["llm"]["coding_models"][prov] = v
    return cfg


def model_tag(models: dict) -> str:
    return "__".join(models[p] for p in sorted(models))


_OUT_SUBDIRS = {
    "search_out": "search",
    "screening_out": "screening",
    "biblio_out": "bibliometrics",
    "prisma_out": "prisma",
    "analysis_out": "analysis",
}


def path(cfg: dict, key: str) -> Path:
    """Resolve a configured path. Output dirs live under RESULTS_DIR (default: ../results).
    refs_bib lives under PAPER_DIR (default: ../paper/refs.bib).
    MEM_MOCK=1 sends screening/biblio/prisma outputs to results/mocks/<name>/.
    """
    if key == "refs_bib":
        p = paper_dir() / "refs.bib"
    elif key == "pdf_dir":
        p = results_dir() / "papers" / "pdf"
    elif key in _OUT_SUBDIRS:
        sub = _OUT_SUBDIRS[key]
        if os.environ.get("MEM_MOCK") == "1" and key in ("screening_out", "biblio_out", "prisma_out"):
            p = results_dir() / "mocks" / sub
        else:
            p = results_dir() / sub
    else:
        rel = cfg["paths"][key]
        p = (METH / rel).resolve()
    if key.endswith("_out") or key == "pdf_dir":
        p.mkdir(parents=True, exist_ok=True)
    return p


def norm_title(t: str | None) -> str:
    if not t:
        return ""
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?", re.I)


def norm_arxiv(s: str | None) -> str:
    if not s:
        return ""
    m = ARXIV_RE.search(str(s))
    return m.group(1) if m else ""


def norm_doi(s: str | None) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    s = s.removeprefix("doi:")
    return s


def arxiv_from_doi(doi: str) -> str:
    d = norm_doi(doi)
    if d.startswith("10.48550/arxiv."):
        return norm_arxiv(d.split("arxiv.", 1)[1])
    return ""


def _split_entries(text: str):
    i = 0
    while True:
        m = re.compile(r"@(\w+)\s*\{").search(text, i)
        if not m:
            return
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        yield m.group(1).lower(), text[m.end():j - 1]
        i = j


def parse_bib(bib_path: Path) -> list[dict]:
    """Parser mínimo de BibTeX (suficiente para refs.bib: key, title, doi, eprint, url)."""
    text = bib_path.read_text(encoding="utf-8")
    out = []
    for typ, inner in _split_entries(text):
        if typ in ("ieeetranbstctl", "comment", "string", "preamble"):
            continue
        key, _, body = inner.partition(",")
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\"[^\"]*\"|\d+)", body):
            v = fm.group(2).strip()
            if v[0] in "{\"":
                v = v[1:-1]
            fields[fm.group(1).lower()] = re.sub(r"[{}]", "", v).strip()
        url = fields.get("url", "")
        arx = norm_arxiv(fields.get("eprint")) or (norm_arxiv(url) if "arxiv" in url else "")
        out.append({
            "key": key.strip(), "type": typ, "title": fields.get("title", ""),
            "doi": norm_doi(fields.get("doi")), "arxiv": arx,
            "year": fields.get("year", ""),
        })
    return out


def write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- CSV editados a mano
def read_csv_any(p: Path) -> list[dict]:
    """Lee un CSV que pudo pasar por Excel: BOM UTF-8, cp1252 y separador , ; o tab."""
    import csv
    raw = Path(p).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.split("\n", 1)[0]
    delim = max([",", ";", "\t"], key=first.count)
    import io
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delim))
    # normalizar nombres de columna (espacios / BOM residual)
    return [{(k or "").strip().lstrip("\ufeff"): (v if v is not None else "") for k, v in r.items()}
            for r in rows]


def csv_delimiter(p: Path) -> str:
    try:
        first = Path(p).read_bytes().decode("utf-8-sig", errors="ignore").split("\n", 1)[0]
    except OSError:
        return ","
    return max([",", ";", "\t"], key=first.count) if first else ","


def norm_decision(v: str | None) -> str:
    v = (v or "").strip().lower()
    return {"incluir": "include", "i": "include", "inc": "include", "yes": "include", "si": "include",
            "sí": "include", "excluir": "exclude", "e": "exclude", "exc": "exclude", "no": "exclude"}.get(v, v)


def resolve_screening(cfg: dict) -> dict:
    """Decisión final por registro tras el screening.

    Regla: consenso de los 2 LLMs; en conflictos -> decisión humana (conflicts_for_human.csv o la
    muestra tiebreak_validation_sample.csv) si existe; si no, la del tercer LLM (llm_tiebreak) si es
    include/exclude; si no, queda 'pending'. Devuelve {uid: {"decision","source","consensus"}}.
    """
    so = path(cfg, "screening_out")
    sr = so / "screening_results.csv"
    if not sr.exists():
        return {}
    human, tb = {}, {}
    for f in ("conflicts_for_human.csv", "tiebreak_validation_sample.csv"):
        fp = so / f
        if fp.exists():
            for r in read_csv_any(fp):
                d = norm_decision(r.get("human_decision"))
                if d in ("include", "exclude") and r.get("uid"):
                    human.setdefault(r["uid"], d)
    tp = so / "tiebreak_results.csv"
    if tp.exists():
        for r in read_csv_any(tp):
            d = norm_decision(r.get("llm_tiebreak"))
            if d in ("include", "exclude"):
                tb[r["uid"]] = d
    out = {}
    for r in read_csv_any(sr):
        c = r["consensus"]
        if c in ("include", "exclude"):
            out[r["uid"]] = {"decision": c, "source": "llm_consensus", "consensus": c}
        elif r["uid"] in human:
            out[r["uid"]] = {"decision": human[r["uid"]], "source": "human", "consensus": c}
        elif r["uid"] in tb:
            out[r["uid"]] = {"decision": tb[r["uid"]], "source": "llm_tiebreak", "consensus": c}
        else:
            out[r["uid"]] = {"decision": "pending", "source": "pending", "consensus": c}
    return out
