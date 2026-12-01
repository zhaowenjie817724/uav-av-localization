"""Fetch public source documents only; never downloads STARSS23 evaluation labels."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import urllib.request
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent / "research"
SOURCES = {
    "pseld_readme.md": "https://raw.githubusercontent.com/Jinbo-Hu/PSELDNets/main/README.md",
    "pseld_license.txt": "https://raw.githubusercontent.com/Jinbo-Hu/PSELDNets/main/LICENSE",
    "sony_readme.md": "https://raw.githubusercontent.com/SonyResearch/OpenVocabularySELD/main/README.md",
    "sony_license.txt": "https://raw.githubusercontent.com/SonyResearch/OpenVocabularySELD/main/LICENSE",
    "avq.html": "https://cis.eecs.qmul.ac.uk/projects/avq/",
    "ban2019.pdf": "https://arxiv.org/pdf/1809.10961",
    "gurvich2024.pdf": "https://arxiv.org/pdf/2309.08295",
    "conformal2021.pdf": "https://arxiv.org/pdf/2107.07511",
}


def fetch(name, url):
    path = HERE / name
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "research-source-audit/1.0"})
        with urllib.request.urlopen(request, timeout=35) as response:
            body = response.read(20_000_001)
        if len(body) > 20_000_000:
            raise ValueError("Source exceeds 20 MB research download limit")
        path.write_bytes(body)
    body = path.read_bytes()
    if path.suffix == ".pdf":
        import fitz
        with fitz.open(path) as doc:
            path.with_suffix(".txt").write_text("\n".join(f"PAGE {i+1}\n{page.get_text()}" for i, page in enumerate(doc)), encoding="utf-8")
    return dict(file=name, url=url, bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), status="fetched")


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, name, url): (name, url) for name, url in SOURCES.items()}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as exc:
                name, url = futures[future]
                row = dict(file=name, url=url, status="failed", reason=f"{type(exc).__name__}: {exc}")
            results.append(row)
            print(json.dumps(row), flush=True)
    (HERE / "sources.json").write_text(json.dumps(dict(retrieved_at_utc=datetime.now(timezone.utc).isoformat(), sources=results), indent=2), encoding="utf-8")
