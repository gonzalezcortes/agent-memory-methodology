"""Download freely available PDFs from results/papers/list_papers.txt into results/papers/pdf/."""
from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

METH = Path(__file__).resolve().parents[1]  # methodology/


def _results_dir() -> Path:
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


ROOT = METH.parent  # workspace
RD = _results_dir()
LIST = RD / "papers" / "list_papers.txt"
PDFDIR = RD / "papers" / "pdf"
PDFDIR.mkdir(parents=True, exist_ok=True)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
CTX = ssl.create_default_context()


def parse_entries(text: str) -> list[dict]:
    parts = re.split(r"(?m)^(?=\d+\. )", text)
    entries = []
    for p in parts:
        m = re.match(r"(\d+)\.\s+(.*)", p, re.S)
        if not m:
            continue
        n = int(m.group(1))
        body = m.group(2)
        urls = re.findall(r"https?://\S+", body)
        url = urls[0] if urls else None
        title_line = body.strip().splitlines()[0]
        arxiv = re.search(r"arXiv:(\d{4}\.\d{4,5})", body, re.I)
        if not arxiv and url:
            arxiv = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", url)
        entries.append(
            {
                "n": n,
                "title": title_line,
                "url": url,
                "arxiv": arxiv.group(1) if arxiv else None,
            }
        )
    return entries


def fetch(url: str, dest: Path, timeout: int = 90) -> int:
    req = urllib.request.Request(
        url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"}
    )
    with urllib.request.urlopen(req, context=CTX, timeout=timeout) as r:
        data = r.read()
        ctype = (r.headers.get("Content-Type") or "").lower()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"not a PDF (ctype={ctype}, first={data[:60]!r})")
    dest.write_bytes(data)
    return len(data)


def main() -> None:
    entries = parse_entries(LIST.read_text(encoding="utf-8"))
    results: dict[int, tuple[str, str, int]] = {}

    for e in entries:
        n, aid = e["n"], e["arxiv"]
        if not aid:
            continue
        dest = PDFDIR / f"{n:02d}_{aid}.pdf"
        if dest.exists() and dest.stat().st_size > 1000:
            results[n] = ("ok_exists", dest.name, dest.stat().st_size)
            print(f"[{n:02d}] EXISTS {dest.name}", flush=True)
            continue
        url = f"https://arxiv.org/pdf/{aid}.pdf"
        try:
            size = fetch(url, dest)
            results[n] = ("downloaded", dest.name, size)
            print(f"[{n:02d}] OK arxiv {aid} ({size} bytes)", flush=True)
        except Exception as ex:  # noqa: BLE001
            results[n] = ("failed", str(ex), 0)
            print(f"[{n:02d}] FAIL arxiv {aid}: {ex}", flush=True)
            if dest.exists():
                dest.unlink()
        time.sleep(0.35)

    # OpenEQA (CVPR open access)
    dest = PDFDIR / "54_OpenEQA_CVPR2024.pdf"
    pdf_url = (
        "https://openaccess.thecvf.com/content/CVPR2024/papers/"
        "Majumdar_OpenEQA_Embodied_Question_Answering_in_the_Era_of_"
        "Foundation_Models_CVPR_2024_paper.pdf"
    )
    try:
        size = fetch(pdf_url, dest)
        results[54] = ("downloaded", dest.name, size)
        print(f"[54] OK cvf ({size} bytes)", flush=True)
    except Exception as ex:  # noqa: BLE001
        results[54] = ("failed", str(ex), 0)
        print(f"[54] FAIL cvf: {ex}", flush=True)
        if dest.exists():
            dest.unlink()

    # MDPI open access Robotics review
    dest = PDFDIR / "72_matheson2019_robotics.pdf"
    try:
        size = fetch("https://www.mdpi.com/2218-6581/8/4/100/pdf", dest)
        results[72] = ("downloaded", dest.name, size)
        print(f"[72] OK mdpi ({size} bytes)", flush=True)
    except Exception as ex:  # noqa: BLE001
        results[72] = ("failed", str(ex), 0)
        print(f"[72] FAIL mdpi: {ex}", flush=True)
        if dest.exists():
            dest.unlink()

    # SSRN working paper (often free)
    dest = PDFDIR / "63_dellacqua2023_ssrn.pdf"
    ssrn_urls = [
        "https://papers.ssrn.com/sol3/Delivery.cfm/SSRN_ID4573321_code2479792.pdf?abstractid=4573321&mirid=1",
        "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4573321",
    ]
    ssrn_ok = False
    for url in ssrn_urls:
        try:
            size = fetch(url, dest)
            results[63] = ("downloaded", dest.name, size)
            print(f"[63] OK ssrn ({size} bytes)", flush=True)
            ssrn_ok = True
            break
        except Exception as ex:  # noqa: BLE001
            print(f"[63] SSRN attempt failed: {ex}", flush=True)
            if dest.exists():
                dest.unlink()
    if not ssrn_ok:
        results[63] = ("failed", "ssrn download failed", 0)
        print("[63] FAIL ssrn", flush=True)

    for e in entries:
        if e["n"] in results:
            continue
        if e["url"] and "doi.org" in e["url"]:
            results[e["n"]] = ("skipped_paywall", e["url"], 0)
            print(f"[{e['n']:02d}] SKIP paywall", flush=True)

    out = {str(k): list(v) for k, v in sorted(results.items())}
    (RD / "papers" / "download_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    ok = sum(1 for v in results.values() if v[0] in ("downloaded", "ok_exists"))
    fail = sum(1 for v in results.values() if v[0] == "failed")
    skip = sum(1 for v in results.values() if v[0] == "skipped_paywall")
    print(f"\nSUMMARY ok={ok} failed={fail} skipped_paywall={skip}", flush=True)


if __name__ == "__main__":
    main()
