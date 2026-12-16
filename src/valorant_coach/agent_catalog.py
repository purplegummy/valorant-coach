"""Optional HUD reference library. No network access during video extraction."""

import base64
import hashlib
import json
import re
import struct
from copy import copy
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ICON = re.compile(r"https://media\.valorant-api\.com/agents/[0-9a-f-]{36}/displayicon\.png")
SIZE = 96
LIMIT = 2 * 1024 * 1024
MANIFEST = Path("fixtures/agents.json")
CACHE = Path("data/agent-catalog.json")


def _fetch(url):
    if not ICON.fullmatch(url):
        raise ValueError("Unexpected portrait URL")
    with urlopen(url, timeout=20) as response:
        if response.url != url:
            raise ValueError("Unexpected portrait redirect")
        return response.read(LIMIT + 1)


def _encode(data):
    if not 24 <= len(data) <= LIMIT or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected a bounded PNG portrait")
    if not all(32 <= n <= 2048 for n in struct.unpack(">II", data[16:24])):
        raise ValueError("Unexpected portrait dimensions")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError("Expected a portrait with an alpha channel")
    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    alpha = image[:, :, 3]
    premultiplied = cv2.multiply(gray, alpha, scale=1 / 255)
    small = cv2.resize(
        cv2.merge([premultiplied, alpha]), (SIZE, SIZE), interpolation=cv2.INTER_AREA
    )
    if small[:, :, 0].std() < 6:
        raise ValueError("Blank portrait")
    return base64.b64encode(small.tobytes()).decode("ascii")


def refresh(manifest=MANIFEST, path=CACHE):
    """Use the reviewed list of URLs. Publish only after all icons decode."""
    spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not spec["agents"]:
        raise ValueError("Empty portrait manifest")
    icons = {}
    for name, url in spec["agents"].items():
        raw = _fetch(url)
        icons[name] = {
            "url": url,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "pixels": _encode(raw),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(
        json.dumps({"version": 1, "as_of": spec["as_of"], "icons": icons}), encoding="utf-8"
    )
    tmp.replace(path)
    return len(icons)


def _decode(encoded):
    raw = base64.b64decode(encoded, validate=True)
    pixels = np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 2)
    if pixels[:, :, 0].std() < 6:
        raise ValueError("Blank portrait")
    return pixels


def _portrait(pixels):
    """Project an unmirrored transparent icon into the standard 35 px observer plate."""
    icon = cv2.resize(pixels, (35, 35), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray, alpha = cv2.split(icon)
    # A neutral matte between the two team colors. Lower-left pixels are
    # obscured by a bright broadcast badge, regardless of the agent.
    image = gray + 140 * (1 - alpha / 255)
    patch = cv2.getRectSubPix(image, (29, 31), (16.5, 17))
    patch[23:, :8] = 180
    return patch.astype(np.uint8)


def apply_catalog(profile, path):
    """Fill only missing portraits. Local chips and minimap markers take precedence."""
    result = copy(profile)
    result.portraits = {name: list(chips) for name, chips in profile.portraits.items()}
    if path is None or not Path(path).is_file():
        return result
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("icons"), dict)
        or not data["icons"]
    ):
        raise ValueError("Invalid portrait catalog")
    for name, record in data["icons"].items():
        if (
            not name.strip()
            or not isinstance(record, dict)
            or not isinstance(record.get("pixels"), str)
        ):
            raise ValueError("Invalid portrait record")
        if not result.portraits.get(name):
            result.portraits[name] = [_portrait(_decode(record["pixels"]))]
    return result


if __name__ == "__main__":
    print(f"Refreshed {refresh()} portraits in {CACHE}")
