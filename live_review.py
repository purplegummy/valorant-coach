"""Loopback viewer for a short rolling HLS cache. Never writes training inputs."""

import json
import re
import subprocess
import threading
import time
import traceback
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import xgboost as xgb

from continue_training import current
from live_capture import CACHE
from valorant_coach.action_evidence import Evidence
from valorant_coach.action_reader import _hud, ability_bars
from valorant_coach.agent_catalog import apply_catalog
from valorant_coach.broadcast import cut, phase, read_panel, roster
from valorant_coach.pipeline import load, load_hud
from valorant_coach.public_feed import merge_eliminations
from valorant_coach.service import Coach
from valorant_coach.storage import SQLite
from valorant_coach.video import LocalMedia
from valorant_coach.vision import Vision
from watch_training import CONFIG, DB

FRONT = Path("frontend/live")
STATUS = {"status": "Loading the live reader", "segments": []}


class Reader:
    def __init__(self):
        with closing(SQLite(DB)) as repo:
            vision = Vision(DB)
            profile = vision.broadcast(Coach(repo, LocalMedia(), vision).video("prxg2"))
            self.p = apply_catalog(profile, DB.parent / "agent-catalog.json")
        self.config = load_hud(CONFIG)
        self.bars = ability_bars(self.config, "live")
        self.evidence = Evidence(self.p, self.config)
        self.templates = {
            k: [(n, np.asarray(ref, np.float32)) for n, ref in bank]
            for k, bank in self.p.templates.items()
        }
        folder = current()
        self.report = load(folder / "report.json")
        self.tree = xgb.Booster(params={"nthread": 1})
        self.tree.load_model(folder / "xgboost.json")
        self.reset()

    def reset(self):
        self.last = deque(maxlen=4)
        self.feed = deque(maxlen=55)
        self.timer = None

    def frame(self, f, t):
        p = self.p
        layout = p.layout
        identity, why = p.identify(f)
        result = dict(t=t, reason=why, events=[])
        if why == "missing_broadcast_header":
            self.reset()
            return result

        def number(box, key):
            digits = read_panel(cut(f, box), p.panel[key])
            return int("".join(map(str, digits))) if digits and len(digits) <= 2 else None

        score = [number(box, "score") for box in layout.score_boxes]
        score = score if None not in score else None
        stage = phase(f, layout)
        digits = read_panel(cut(f, layout.clock_box), p.panel["timer"]) if stage == "clock" else []
        clock = (
            60 * digits[0] + 10 * digits[1] + digits[2]
            if digits and len(digits) == 3 and digits[1] < 6
            else None
        )
        counts, order = roster(f, layout)
        result.update(score=score, phase=stage, clock=clock)
        if not counts:
            self.reset()
            result["reason"] = "no_roster"
            return result
        result.update(order=order)
        if self.last and (
            not 0 < t - self.last[-1]["t"] <= 0.45
            or order != self.last[-1]["order"]
            or (score and self.last[-1]["score"] and score != self.last[-1]["score"])
        ):
            self.reset()
        if stage != "clock" or not score:
            self.timer = None
        elif clock is not None:
            self.timer = (t, clock, score)
        elif self.timer and self.timer[2] == score and 0 < t - self.timer[0] <= 1.2:
            # Only bridge a short timer OCR dropout in the same uninterrupted round.
            clock = max(0, self.timer[1] - round(t - self.timer[0]))
            result.update(clock=clock, estimated_clock=True)
        ms = round(t * 1000)
        self.feed.append(
            dict(
                ms=ms,
                map="live",
                score=score,
                phase=stage,
                feed=list(self.evidence._feed(f)),
                actor=None,
                segment=0,
                live=False,
            )
        )
        if self.feed[-1]["feed"]:
            for e in merge_eliminations([], self.feed):
                if e["ms"] == ms:
                    ev = e["evidence"]
                    result["events"].append(ev["killer"] + " eliminated " + ev["victim"])
        raw = dict(
            t=t, identity=identity, counts=counts, order=order, score=score, stage=stage, charges={}
        )
        prior = self.last[-1] if self.last else None
        self.last.append(raw)
        if not prior or counts != prior["counts"] or stage != prior["stage"]:
            result["reason"] = "confirming"
            return result
        result["alive"] = counts
        if not identity or prior["identity"] != identity:
            result["reason"] = "switch" if identity else why
            return result
        agent, team = identity
        side = layout.sides[team]
        values = _hud(f, agent, layout.hues[team], self.templates, self.bars)
        raw["charges"] = values["charges"]
        slots = {k: v if prior["charges"].get(k) == v else None for k, v in raw["charges"].items()}
        if len(self.last) == 4 and all(r["identity"] == identity for r in self.last):
            for k, v in slots.items():
                if v is not None and all(self.last[i]["charges"].get(k) == v + 1 for i in (0, 1)):
                    result["events"].append(agent + " · " + k + " likely used")
        result.update(
            agent=agent, side=side, health=values["health"], armor=values["armor"], slots=slots
        )
        if stage != "planted" and (stage != "clock" or clock is None or not 15 <= clock <= 100):
            result["reason"] = "clock"
            return result
        features = dict(
            attacking=int(side == "attack"),
            alive_advantage=counts[team] - counts[1 - team],
            total_alive=sum(counts),
            clock_seconds=clock,
            planted=int(stage == "planted"),
            health=values["health"],
            armor=values["armor"],
        )
        for kind, names in self.config["utility"].get(agent, {}).items():
            if all(slots.get(k) is not None for k in names):
                features["utility_" + kind] = int(any(slots[k] for k in names))
        x = np.array([[features.get(k) for k in self.tree.feature_names]], dtype=np.float32)
        prob = float(self.tree.inplace_predict(x)[0])
        result.update(attack=round(100 * (prob if side == "attack" else 1 - prob)), reason="scored")
        return result


def process(reader, directory, filename):
    target = CACHE / "reading.mp4"
    target.write_bytes((directory / "init.mp4").read_bytes() + (directory / filename).read_bytes())
    start = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=start_time",
                "-of",
                "csv=p=0",
                str(target),
            ]
        )
    )
    cap = cv2.VideoCapture(str(target))
    samples = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps / 5))
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, f = cap.retrieve()
                if ok:
                    samples.append(
                        reader.frame(cv2.resize(f, (1280, 720)), round(start + i / fps, 3))
                    )
            i += 1
        if not samples:
            raise ValueError("Missing video samples")
        return dict(name=filename, start=start, end=start + i / fps, rows=samples)
    finally:
        cap.release()


def analyze():
    global STATUS
    cv2.setNumThreads(1)
    reader = Reader()
    segments = deque(maxlen=20)
    generation = None
    while True:
        try:
            state = load(CACHE / "capture.json")
            if state.get("generation") != generation:
                segments.clear()
                reader.reset()
                generation = state.get("generation")
            state["rounds"] = reader.report["rounds"]
            if not generation or state["status"] != "Live":
                STATUS = dict(state, segments=[])
                time.sleep(1)
                continue
            directory = CACHE / generation
            manifest = (directory / "live.m3u8").read_text()
            files = re.findall(r"^s[0-9]+\.m4s$", manifest, re.M)
            if not files:
                time.sleep(0.4)
                continue
            raw = (directory / "init.mp4").read_bytes()
            idx = raw.index(b"avcC")
            state["codec"] = "avc1." + raw[idx + 5 : idx + 8].hex()
            previous = segments[-1]["name"] if segments else None
            # A single upstream burst may publish five or more short fragments at once.
            if previous in files:
                pending = files[files.index(previous) + 1 :]
            else:
                segments.clear()
                reader.reset()
                pending = files[-3:]
            for filename in pending:
                segment = process(reader, directory, filename)
                segments.append(segment)
                print(
                    filename,
                    len(segment["rows"]),
                    sum("attack" in row for row in segment["rows"]),
                    flush=True,
                )
                STATUS = dict(state, segments=list(segments))
            time.sleep(0.35)
        except Exception:
            traceback.print_exc()
            time.sleep(1)


class Page(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/state":
            body = json.dumps(STATUS, allow_nan=False).encode()
            mime = "application/json"
        else:
            assets = {
                "/": ("index.html", "text/html"),
                "/live.css": ("live.css", "text/css"),
                "/live.js": ("live.js", "text/javascript"),
            }
            if path in assets:
                file, mime = assets[path]
                resource = FRONT / file
            elif m := re.fullmatch(r"/media/(\d+)/(init\.mp4|s\d+\.m4s)", path):
                if m[1] != STATUS.get("generation"):
                    return self.send_error(404)
                resource = CACHE / m[1] / m[2]
                mime = "video/mp4"
            else:
                return self.send_error(404)
            try:
                body = resource.read_bytes()
            except OSError:
                return self.send_error(404)
        self.send_response(200)
        self.send_header(
            "Content-Type", mime + "; charset=utf-8" if mime.startswith("text/") else mime
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, OSError):
            pass


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8774), Page) as server:
        threading.Thread(target=analyze, daemon=True).start()
        server.serve_forever()
