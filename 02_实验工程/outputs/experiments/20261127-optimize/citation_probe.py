"""Read Crossref title metadata; candidate records require human/agent title verification."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import urllib.parse
import urllib.request

QUERIES = [
    "Multi-Speaker Tracking From an Audio-Visual Sensing Device",
    "Audio-Visual Tracking of Concurrent Speakers",
    "Multi-modal Localization and Enhancement of Multiple Sound Sources from a Micro Aerial Vehicle",
    "Deep-Learning-Assisted Sound Source Localization From a Flying Drone",
    "Variational Bayesian Inference for Audio-Visual Tracking of Multiple Speakers",
    "A Real-Time Active Speaker Detection System Integrating an Audio-Visual Signal with a Spatial Querying Mechanism",
]


def query(title):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"query.title": title, "rows": 2})
    with urllib.request.urlopen(url, timeout=25) as response:
        records = json.load(response)["message"]["items"]
    return dict(query=title, url=url, candidates=[{key: item.get(key) for key in
        ("title", "DOI", "author", "container-title", "published", "volume", "issue", "page", "link")} for item in records])


if __name__ == "__main__":
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(query, title): title for title in QUERIES}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = dict(query=futures[future], error=str(exc))
            rows.append(result)
            print(json.dumps(result, ensure_ascii=True), flush=True)
    path = Path(__file__).resolve().parent / "research/crossref-candidates.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
