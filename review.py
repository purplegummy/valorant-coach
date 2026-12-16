"""Loopback-only player for a small, prepared queue of real review clips."""

import argparse
import json
import os
import re
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "data" / "roundview"
DB = ROOT / "data" / "real.sqlite"
# Curated query moments in the supplied clip. Titles describe the query only.
QUEUE = [
    (84000, "C Mound archway"),
    (62000, "B Main opening"),
    (30000, "C Bend corner"),
    (4000, "A Tree approach"),
]


def event_queue(events):
    """Alternate available trigger types, preserving source order within each type."""
    from itertools import zip_longest

    from valorant_coach.opportunities import KINDS

    groups = [[e["event_ms"] for e in events if e["kind"] == k and e["searchable"]] for k in KINDS]
    return [
        (ms, kind.replace("_", " ").capitalize())
        for row in zip_longest(*groups)
        for kind, ms in zip(KINDS, row, strict=True)
        if ms is not None
    ]


def prepare(context=False, events=False, continuous=False):
    from valorant_coach.service import Coach
    from valorant_coach.storage import SQLite
    from valorant_coach.video import LocalMedia
    from valorant_coach.vision import Vision

    if not DB.is_file():
        raise ValueError("Prepare the supplied library first. See README.md.")
    BUNDLE.mkdir(parents=True, exist_ok=True)
    vision = Vision(DB)
    items = []
    with closing(SQLite(DB)) as store:
        coach = Coach(store, LocalMedia(), vision)
        query = coach.video("silver")
        ref = vision.reference_for(query.map)

        def excerpt(key, label, source, at, observation, event):
            video_name = f"{key}.mp4"
            result = {
                "src": "/media/" + video_name,
                "label": label,
                "at_ms": at,
                "observation": observation,
            }
            if event:
                result["event"] = event
            content = coach.clip(source, at - radius, at + radius)
            (BUNDLE / video_name).write_bytes(content)
            normalized = (observation["positions"] or {}).get("normalized")
            if normalized and ref:
                png = f"{key}.png"
                (BUNDLE / png).write_bytes(ref.preview(normalized))
                result["map_preview"] = "/media/" + png
            return result

        results = {}
        if continuous:
            scan = coach.continuous(query.id)
            results = {r["query_ms"]: r for r in scan["pairs"] + scan["location_only"]}
            queue = [
                (
                    ms,
                    entry["side"].capitalize()
                    + " · "
                    + str(ms // 60000)
                    + f":{ms // 1000 % 60:02d}",
                )
                for ms, entry in results.items()
            ]
        else:
            queue = event_queue(coach.events(query.id)) if events else QUEUE
        for ms, title in queue:
            print(f"Preparing {title}…", flush=True)
            if continuous:
                pair = results[ms]
                match = dict(
                    pair,
                    source={
                        "id": pair["source"],
                        "duration_ms": coach.video(pair["source"]).duration_ms,
                    },
                    observation=coach.observe(pair["source"], pair["at_ms"])[0],
                )
                report = dict(
                    matches=[match],
                    observation=coach.observe(query.id, ms)[0],
                    compared=scan["expert_windows"],
                )
            elif events:
                report = coach.opportunity(query.id, ms, limit=1)
            else:
                report = coach.visual(query.id, ms, scene_only=not context)
            if events and not report["matches"]:
                print(f"No matching event for {ms} ms", flush=True)
                continue
            if not report["matches"]:
                raise ValueError("Index the matching pro VOD before preparing this queue.")
            match = report["matches"][0]
            if context and len(match["similarity"]["components"]) < 2:
                raise ValueError(
                    "Calibrate the map and rebuild the pro index before HUD comparison."
                )
            source = match["source"]
            at = match["event"]["event_ms"] if events else match["at_ms"]
            radius = min(2000, ms, at, query.duration_ms - ms, source["duration_ms"] - at)
            if radius < 500:
                continue
            key = f"silver-{ms}"
            items.append(
                {
                    "id": key,
                    "title": title,
                    "map": query.map,
                    "agent": query.agent,
                    "query": excerpt(
                        key + "-player",
                        "Lotus Silver",
                        query.id,
                        ms,
                        report["observation"],
                        report.get("event"),
                    ),
                    "match": excerpt(
                        key + "-pro",
                        source["id"],
                        source["id"],
                        at,
                        match["observation"],
                        match.get("event"),
                    ),
                    "similarity": match["similarity"],
                    "geometry": match["geometry"],
                    "compared": report["compared"],
                    "side": match.get("side"),
                    "context_gaps": match.get("context_gaps", []),
                }
            )
    if not items and not continuous:
        raise ValueError("No playable pairs. Scan the player and an eligible pro VOD first.")
    payload = {"items": items, "tournament_only": True}
    if continuous:
        payload["continuous"] = {
            k: scan[k] for k in ("query_windows", "expert_windows", "shortlisted", "query_pov")
        }
        print(f"{len(items)} pairs from {scan['query_windows']} player windows")
    (BUNDLE / "playlist.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def byte_range(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError("Invalid range")
    a, b = match.groups()
    start = int(a) if a else max(0, size - int(b))
    end = min(int(b), size - 1) if a and b else size - 1
    if start > end:
        raise ValueError("Unsatisfiable range")
    return start, end


def assets(events=False):
    public = ROOT / "frontend"
    paths = {
        "/": public / "index.html",
        "/style.css": public / "style.css",
        "/review.js": public / "review.js",
        "/playlist.json": BUNDLE / "playlist.json",
    }
    moments = [ms for ms, _ in QUEUE]
    if events:
        items = json.loads(paths["/playlist.json"].read_text(encoding="utf-8"))["items"]
        moments = [item["query"]["at_ms"] for item in items if type(item["query"]["at_ms"]) is int]
    for ms in moments:
        for role in ("player", "pro"):
            for ext in ("mp4", "png"):
                name = f"silver-{ms}-{role}.{ext}"
                paths["/media/" + name] = BUNDLE / name
    return paths


FILES = assets()
TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".html": "text/html; charset=utf-8",
    ".mp4": "video/mp4",
    ".json": "application/json",
    ".png": "image/png",
}


class ReviewHandler(BaseHTTPRequestHandler):
    def local_api(self, head=False, write=False):
        from activity import activity, notes

        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.send_error(403)
            return
        try:
            if write:
                if (
                    self.headers.get("Origin") != f"http://{host}"
                    or self.headers.get_content_type() != "application/json"
                ):
                    self.send_error(403)
                    return
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError
                entry = json.loads(self.rfile.read(size))
                if not isinstance(entry, dict):
                    raise ValueError
                result = notes(entry)
            else:
                result = activity() if self.path == "/activity.json" else notes()
        except ValueError:
            self.send_error(400)
            return
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def do_POST(self):
        if self.path == "/notes.json" and "/activity.js" in FILES:
            self.local_api(write=True)
        else:
            self.send_error(404)

    def do_HEAD(self):
        self.send_asset(head=True)

    def do_GET(self):
        self.send_asset(head=False)

    def player_json(self, path, head):
        """Allow startup before the first atomic publication, and cheap subsequent polls."""
        if path.is_symlink():
            self.send_error(404)
            return
        try:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                tag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
                unchanged = self.headers.get("If-None-Match") == tag
                body = None if unchanged or head else stream.read()
        except FileNotFoundError:
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        except OSError:
            self.send_error(503)
            return
        self.send_response(304 if unchanged else 200)
        self.send_header("ETag", tag)
        self.send_header("Cache-Control", "private, no-cache")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(stat.st_size))
        self.end_headers()
        if body is not None:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def send_asset(self, head):
        if self.path in ("/activity.json", "/notes.json") and "/activity.js" in FILES:
            self.local_api(head)
            return
        route = urlsplit(self.path).path
        path = FILES.get(route)
        if "/progress.json" in FILES:
            if route in ("/playlist.json", "/progress.json"):
                self.player_json(path, head)
                return
            if not path and re.fullmatch(r"/media/[\w-]+\.mp4", route):
                # A new checkpoint can introduce new clips while the server is running.
                # Authorize only exact local filenames listed in the published queue.
                playlist = FILES["/playlist.json"]
                if not playlist.is_symlink():
                    try:
                        data = json.loads(playlist.read_bytes())
                        revisions = [data, *data.get("history", [])]
                        if any(route == clip["src"] for r in revisions for clip in r["items"]):
                            path = BUNDLE / route.removeprefix("/media/")
                            FILES[route] = path
                    except (OSError, ValueError, AttributeError, KeyError, TypeError):
                        pass
        if not path or not path.is_file() or path.is_symlink():
            self.send_error(404)
            return
        size = path.stat().st_size
        requested = self.headers.get("Range")
        try:
            start, end = byte_range(requested, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", TYPES[path.suffix])
        self.send_header("Cache-Control", "private, no-cache")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if not head:
            with path.open("rb") as stream:
                stream.seek(start)
                try:
                    remaining = end - start + 1
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Rebuild the local queue and exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--context", action="store_true", help="Use map and HUD similarity")
    mode.add_argument(
        "--events", action="store_true", help="Compare detected decision opportunities"
    )
    mode.add_argument(
        "--continuous", action="store_true", help="Show close matches across the whole clip"
    )
    mode.add_argument("--wins", action="store_true", help="Play round probability estimates")
    mode.add_argument("--actions", action="store_true", help="Inspect player action evidence")
    mode.add_argument("--pov", action="store_true", help="Review local player POV clips")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.pov:
        args.actions = True
        BUNDLE = ROOT / "data" / "roundview-personal"
    elif args.actions:
        BUNDLE = ROOT / "data" / "roundview-player"
    elif args.wins:
        BUNDLE = ROOT / "data" / "roundview-wins"
    elif args.context:
        BUNDLE = ROOT / "data" / "roundview-context"
    elif args.events:
        BUNDLE = ROOT / "data" / "roundview-events"
    elif args.continuous:
        BUNDLE = ROOT / "data" / "roundview-continuous"
    if args.port is None:
        args.port = (
            8771
            if args.pov
            else 8770
            if args.actions
            else 8769
            if args.wins
            else 8768
            if args.continuous
            else 8767
            if args.events
            else 8766
            if args.context
            else 8765
        )
    if args.prepare or (not args.actions and not (BUNDLE / "playlist.json").exists()):
        if args.pov:
            from pov_review import prepare_pov

            prepare_pov(DB, BUNDLE, args.manifest or ROOT / "fixtures/pov-review.json")
        elif args.actions:
            from actions_review import prepare_actions

            manifest = args.manifest or ROOT / "fixtures/tournaments.json"
            expanded = DB.with_name(DB.name + ".expanded")
            if (expanded / "current.json").is_file():
                from valorant_coach.pipeline import load

                checkpoint = (
                    expanded / "checkpoints" / load(expanded / "current.json")["dataset_digest"]
                )
                prepare_actions(
                    DB,
                    BUNDLE,
                    manifest,
                    checkpoint=checkpoint,
                    examples=load(expanded / "observations.json"),
                )
            else:
                prepare_actions(DB, BUNDLE, manifest)
        elif args.wins:
            from wins_review import prepare_wins

            prepare_wins(DB, BUNDLE, args.manifest or ROOT / "fixtures/tournaments.json")
        else:
            prepare(args.context, args.events, args.continuous)
    if not args.prepare:
        if args.wins or args.actions:
            page = "actions" if args.actions else "wins"
            FILES = {
                "/": ROOT / "frontend" / (page + ".html"),
                "/style.css": ROOT / "frontend" / "style.css",
                "/wins.css": ROOT / "frontend" / "wins.css",
                f"/{page}.js": ROOT / "frontend" / (page + ".js"),
                "/playlist.json": BUNDLE / "playlist.json",
            }
            if args.actions:
                FILES["/progress.json"] = BUNDLE / "progress.json"
                FILES["/activity.js"] = ROOT / "frontend" / "activity.js"
                FILES["/activity.css"] = ROOT / "frontend" / "activity.css"
            else:
                items = json.loads(FILES["/playlist.json"].read_text(encoding="utf-8"))["items"]
                for i in range(len(items)):
                    name = f"round-{i}.mp4"
                    FILES["/media/" + name] = BUNDLE / name
        else:
            FILES = assets(args.events or args.continuous)
        with ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler) as server:
            print(f"Roundview  http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
