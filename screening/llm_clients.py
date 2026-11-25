"""Clientes LLM (OpenAI y Anthropic) con temperatura 0, JSON, reintentos, caché y log.

Las keys se leen SOLO de variables de entorno: OPENAI_API_KEY y ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_prompt(prompt_dir: Path, version: str) -> tuple[str, str, str]:
    """Devuelve (system, user_template, sha256 del archivo)."""
    raw = (prompt_dir / f"{version}.txt").read_text(encoding="utf-8")
    m = re.search(r"## SYSTEM\s*\n(.*?)\n## USER\s*\n(.*)", raw, re.S)
    if not m:
        raise ValueError(f"Prompt {version} sin secciones ## SYSTEM / ## USER")
    return m.group(1).strip(), m.group(2).strip(), sha256(raw)


def parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON object in response")
    return json.loads(t[a:b + 1])


class LLM:
    def __init__(self, provider: str, model: str, cfg: dict, cache_dir: Path, log_path: Path,
                 dry_run: bool = False):
        self.provider, self.model, self.cfg = provider, model, cfg
        self.cache_dir = cache_dir / provider / model
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self.dry_run = dry_run
        self.temperature = cfg["llm"]["temperature"]
        self.temp_supported = True
        self.json_mode = True
        self.client = None
        if not dry_run:
            if provider == "openai":
                from openai import OpenAI
                self.client = OpenAI(max_retries=cfg["llm"]["max_retries"])
            elif provider == "anthropic":
                import anthropic
                self.client = anthropic.Anthropic(max_retries=cfg["llm"]["max_retries"])
            elif provider == "xai":
                # xAI (Grok): API compatible con OpenAI; key en XAI_API_KEY (.env)
                import os
                from openai import OpenAI
                key = os.environ.get("XAI_API_KEY")
                if not key:
                    raise SystemExit("Falta XAI_API_KEY en el .env de la raíz del proyecto.")
                self.client = OpenAI(api_key=key, base_url=cfg["llm"].get("xai_base_url", "https://api.x.ai/v1"),
                                     max_retries=cfg["llm"]["max_retries"])
            else:
                raise ValueError(provider)

    # --------------------------------------------------------------
    def _raw_call(self, system: str, user: str, max_tokens: int):
        kw_temp = {"temperature": self.temperature} if self.temp_supported else {}
        if self.provider in ("openai", "xai"):
            kw = {"response_format": {"type": "json_object"}} if self.json_mode else {}
            kw["max_completion_tokens" if self.provider == "openai" else "max_tokens"] = max_tokens
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **kw, **kw_temp)
            text = r.choices[0].message.content or ""
            usage = {"input_tokens": getattr(r.usage, "prompt_tokens", None),
                     "output_tokens": getattr(r.usage, "completion_tokens", None)}
            return text, r.model, usage
        r = self.client.messages.create(
            model=self.model, system=system, max_tokens=max_tokens,
            messages=[{"role": "user", "content": user}], **kw_temp)
        text = "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
        usage = {"input_tokens": getattr(r.usage, "input_tokens", None),
                 "output_tokens": getattr(r.usage, "output_tokens", None)}
        return text, r.model, usage

    def call(self, *, stage: str, uid: str, system: str, user: str, prompt_version: str,
             prompt_sha: str, validator=None, max_tokens: int | None = None) -> dict:
        """Llama (o lee de caché) y devuelve {'parsed':..., 'meta':...}."""
        key = sha256("|".join([self.provider, self.model, stage, prompt_version, prompt_sha, uid,
                               sha256(user)]))
        cp = self.cache_dir / f"{stage}_{uid}_{key[:16]}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            d["meta"]["from_cache"] = True
            return d
        if self.dry_run:
            return {"parsed": None, "meta": {"dry_run": True}}

        max_tokens = max_tokens or self.cfg["llm"]["max_output_tokens"]
        last_err, extra = None, ""
        for attempt in range(5):
            t0 = time.time()
            try:
                text, returned_model, usage = self._raw_call(system, user + extra, max_tokens)
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                if self.temp_supported and "temperature" in msg:
                    # algunos modelos de razonamiento no aceptan temperature: se registra
                    self.temp_supported = False
                    print(f"   [{self.provider}:{self.model}] no acepta temperature; sigo sin ella")
                    continue
                if self.json_mode and "response_format" in msg:
                    self.json_mode = False
                    print(f"   [{self.provider}:{self.model}] no acepta response_format; sigo con JSON por prompt")
                    continue
                last_err = repr(e)
                time.sleep(2 ** attempt * 5)
                continue
            try:
                parsed = parse_json(text)
                if validator:
                    problems = validator(parsed)
                    if problems:
                        raise ValueError("; ".join(problems))
            except Exception as e:  # noqa: BLE001
                last_err = f"invalid output: {e}"
                extra = (f"\n\nYour previous answer was invalid ({e}). "
                         "Return ONLY the JSON object with the allowed codes.")
                continue
            meta = {
                "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "stage": stage, "uid": uid, "provider": self.provider,
                "model_requested": self.model, "model_returned": returned_model,
                "temperature": self.temperature if self.temp_supported else "default (not supported)",
                "prompt_version": prompt_version, "prompt_sha256": prompt_sha,
                "latency_s": round(time.time() - t0, 2), "attempt": attempt + 1, **usage,
                "from_cache": False,
            }
            d = {"parsed": parsed, "raw": text, "meta": meta}
            cp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            with _LOCK, open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            return d
        err = {"timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "stage": stage, "uid": uid, "provider": self.provider, "model_requested": self.model,
               "error": last_err}
        with _LOCK, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(err, ensure_ascii=False) + "\n")
        return {"parsed": None, "meta": err}


class MockLLM:
    """LLM FALSO para probar el pipeline sin keys (MEM_MOCK=1 / --mock). Respuestas
    deterministas pseudoaleatorias: NO sirven como resultados, solo para smoke tests."""

    def __init__(self, provider, model, codebook=None, **_):
        import random
        self.provider, self.model = provider, f"MOCK-{model}"
        self.codebook = codebook
        self._random = random

    def call(self, *, stage, uid, system, user, prompt_version, prompt_sha, validator=None,
             max_tokens=None):
        rng = self._random.Random(f"{self.provider}|{uid}|{stage}")
        if stage in ("screen", "tiebreak"):
            low = user.split("Paper:", 1)[-1].lower()
            score = sum(w in low for w in ("memory", "robot", "embodied", "llm", "language model"))
            dec = "include" if score + rng.random() * 1.5 >= 3.6 else ("uncertain" if rng.random() < .05 else "exclude")
            parsed = {"decision": dec, "criteria_met": ["IC1"] if dec == "include" else [],
                      "exclusion_reasons": [] if dec == "include" else ["EC2"],
                      "is_survey_or_benchmark": False, "confidence": round(rng.random(), 2),
                      "rationale": "MOCK"}
        else:
            parsed = {"system_name": "MOCK", "contribution_type": "system",
                      "productive_setting": "simulated-generic", "notes": "MOCK"}
            for ax, spec in self.codebook["axes"].items():
                codes = list(spec["codes"])
                parsed[ax] = {"primary": codes[min(int(rng.random() ** 2 * len(codes)), len(codes) - 1)],
                              "secondary": [], "evidence": "MOCK"}
        return {"parsed": parsed, "meta": {"provider": self.provider, "model_returned": self.model,
                                           "mock": True}}
