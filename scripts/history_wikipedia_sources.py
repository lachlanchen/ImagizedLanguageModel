"""Resolve two fixed encyclopedia revisions to original Commons files and source records."""

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "references/evidence/character_history_cross_source"
CACHE = ROOT / "artifacts/character_history_cross_source"
REVISIONS = [1373048246, 1386170335]
NAME = re.compile(r"([\u3400-\u9fff])-(oracle|bronze|seal)\.svg")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def fetch():
    session = requests.Session()
    session.headers["User-Agent"] = "ILM-history-study/1.0 (https://github.com/lachlanchen/ImagizedLanguageModel)"
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504])))

    def api(domain, **params):
        r = session.get(f"https://{domain}/w/api.php", params=dict(format="json", **params), timeout=25)
        r.raise_for_status()
        return r.json()

    articles = []
    roster = {}
    for revision in REVISIONS:
        page = api("en.wikipedia.org", action="parse", oldid=revision, prop="images|revid")["parse"]
        assert page["revid"] == revision
        articles.append(dict(title=page["title"], revision=revision, images=len(page["images"])))
        for name in page["images"]:
            if NAME.fullmatch(name):
                roster.setdefault(name, []).append(revision)
    files = []
    names = sorted(roster)
    for start in range(0, len(names), 30):
        chunk = names[start:start+30]
        pages = api("commons.wikimedia.org", action="query", prop="imageinfo", titles="|".join("File:"+n for n in chunk),
                    iiprop="url|sha1|timestamp|extmetadata", iiextmetadatafilter="LicenseShortName|Artist|Credit|LicenseUrl")["query"]["pages"]
        for page in sorted(pages.values(), key=lambda p: p["title"]):
            name = page["title"].removeprefix("File:")
            head, stage = NAME.fullmatch(name).groups()
            item = dict(name=name, head=head, stage=stage, articles=roster[name])
            files.append(item)
            if not page.get("imageinfo"):
                item["status"] = "no original file"
                continue
            info = page["imageinfo"][0]
            item.update(page=info["descriptionurl"], timestamp=info["timestamp"], sha1=info["sha1"],
                        metadata={k:v["value"] for k,v in info["extmetadata"].items()})
            u = urlsplit(info["url"])
            original = urlunsplit((u.scheme,u.netloc,u.path,"",""))
            item["original"] = original
            local = CACHE / "commons" / (info["sha1"]+".svg")
            if not local.exists():
                r = session.get(original, timeout=25)
                r.raise_for_status()
                assert hashlib.sha1(r.content).hexdigest() == info["sha1"]
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(r.content)
            data = local.read_bytes()
            assert hashlib.sha1(data).hexdigest() == info["sha1"]
            item.update(status="verified", sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    assert {f["name"] for f in files} == set(names)
    write(OUT/"sources.json", dict(articles=articles, files=files))


if __name__ == "__main__":
    fetch()
