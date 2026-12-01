"""Read-only availability probes; no evaluation metadata bodies or large media downloads."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import urllib.request

HERE = Path(__file__).resolve().parent / "research"


def fetch(name, url):
    request = urllib.request.Request(url, headers={"User-Agent": "research-source-audit/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read(3_000_001)
        if len(body) > 3_000_000:
            raise ValueError("Metadata-only limit exceeded")
        (HERE / name).write_bytes(body)
        return dict(name=name, url=url, status="ok", bytes=len(body))
    except Exception as exc:
        return dict(name=name, url=url, status="failed", reason=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    urls = {
        "starss23-dev-release.json": "https://zenodo.org/api/records/7880637",
        "sony-weights-release.json": "https://zenodo.org/api/records/17481905",
        "pseld-config.yaml": "https://raw.githubusercontent.com/Jinbo-Hu/PSELDNets/main/configs/experiment/starss23/finetune_maccdoa_augmix1.yaml",
        "sony-inference.sh": "https://raw.githubusercontent.com/SonyResearch/OpenVocabularySELD/main/script/inference_seld_foa.sh",
        "sony-requirements.txt": "https://raw.githubusercontent.com/SonyResearch/OpenVocabularySELD/main/requirements.txt",
        "pseld-data-config.yaml": "https://raw.githubusercontent.com/Jinbo-Hu/PSELDNets/main/configs/data/starss23/default.yaml",
        "pseld-model-config.yaml": "https://raw.githubusercontent.com/Jinbo-Hu/PSELDNets/main/configs/model/default.yaml",
    }
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fetch, name, url) for name, url in urls.items()]
        for job in as_completed(jobs):
            result = job.result()
            rows.append(result)
            print(json.dumps(result), flush=True)
    for host, port in [("spit.eecs.qmul.ac.uk", 21), ("spit.eecs.qmul.ac.uk", 443),
                       ("example.invalid", 28245)]:
        try:
            with socket.create_connection((host, port), timeout=8):
                result = dict(host=host, port=port, status="tcp_open")
        except Exception as exc:
            result = dict(host=host, port=port, status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        rows.append(result)
        print(json.dumps(result), flush=True)
    (HERE / "access-check.json").write_text(json.dumps(dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), results=rows), indent=2))
