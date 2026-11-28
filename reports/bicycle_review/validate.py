"""Check offline media integrity, local links, anchors and embedded JS syntax."""

import base64
import hashlib
import io
import json
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REPORT = ROOT / "reports/bicycle_experiments.html"
manifest = json.loads((HERE / "manifest.json").read_text())
expected_hashes = {v["sha256"] for v in manifest["embedded_media"].values()}


class ReviewParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.media = []
        self.scripts = []
        self.current_script = None
        self.attempts = self.videos = self.images = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            assert attrs["id"] not in self.ids, attrs["id"]
            self.ids.add(attrs["id"])
        if tag == "a":
            self.links.append(attrs.get("href", ""))
        if tag == "article" and attrs.get("class") == "attempt":
            self.attempts += 1
        if tag == "video":
            self.videos += 1
            assert attrs.get("preload") == "none"
            assert "controls" in attrs
        if tag == "img" and attrs.get("src"):
            self.images += 1
        for name in ("src", "poster"):
            if attrs.get(name):
                self.media.append(attrs[name])
        if tag == "script":
            assert "src" not in attrs  # No CDN or network script dependency.
            self.current_script = [] if attrs.get("type") != "application/json" else None

    def handle_data(self, data):
        if self.current_script is not None:
            self.current_script.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.current_script is not None:
            self.scripts.append("".join(self.current_script))
            self.current_script = None


p = ReviewParser()
p.feed(REPORT.read_text())
assert p.attempts == manifest["attempts"] == 47
assert p.videos == 8
assert p.images == 8
for href in p.links:
    if href.startswith("#"):
        assert href[1:] in p.ids, href
    else:
        assert not href.startswith(("http:", "https:", "javascript:")), href
        assert (REPORT.parent / unquote(href)).exists(), href
media_hashes = set()
for uri in p.media:
    assert uri.startswith("data:"), uri[:100]
    header, encoded = uri.split(",", 1)
    binary = base64.b64decode(encoded, validate=True)
    digest = hashlib.sha256(binary).hexdigest()
    assert digest in expected_hashes
    media_hashes.add(digest)
    if header.startswith("data:image/"):
        with Image.open(io.BytesIO(binary)) as img:
            img.verify()
assert media_hashes == expected_hashes
js = HERE / "validated_interactions.js"
js.write_text("\n".join(p.scripts))
subprocess.run(["node", "--check", str(js)], check=True)
videos = []
for name in manifest["embedded_media"]:
    if name.endswith(".mp4"):
        check = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=width,height,nb_frames", "-show_entries", "format=duration", "-of", "json", str(ROOT / name)],
            capture_output=True, text=True, check=True,
        )
        info = json.loads(check.stdout)
        assert float(info["format"]["duration"]) > 0
        videos.append({"file": name, **info})
result = {
    "validated": True, "html_bytes": REPORT.stat().st_size, "attempts": p.attempts,
    "local_links_checked": len(p.links), "unique_media_checked": len(media_hashes),
    "images": p.images, "videos": videos, "embedded_javascript_syntax": "node --check passed",
    "browser_visual_check": "not performed: available Firefox snap/runtime cannot start in this environment",
}
(HERE / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "videos"}, ensure_ascii=False))
