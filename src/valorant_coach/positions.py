"""Pixel-only Omen HUD evidence, in a 1280x720 reference frame."""

import cv2
import numpy as np

# Top-left map ROI. Portrait centers and icon sizes assume the standard HUD.
MAP = (0, 26, 302, 307)


def scoreboard(frame):
    """Standard 16:9 scoreboard has broad colored rows and two long horizontal rules."""
    if abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04:
        return False
    image = cv2.resize(frame, (1280, 720))[220:510, 400:880].astype(np.int16)
    _, green, red = cv2.split(image)
    if (
        np.mean(green[12:115] - red[12:115] > 22) < 0.42
        or np.mean(red[170:270] - green[170:270] > 22) < 0.42
    ):
        return False
    return all(
        np.mean(green[y - 2 : y + 3].max(axis=0) - green[y + 5 : y + 9].mean(axis=0) > 25) > 0.60
        for y in (6, 273)
    )


def phase(frame):
    """A tapered red icon and a white digit strip are positive, distinct cues."""
    image = frame[12:60, 614:666].astype(np.int16)
    b, g, r = cv2.split(image)
    red = (r > 135) & (r - np.maximum(b, g) > 75)
    if (
        red[4:15, 6:46].mean() > 0.38
        and red[30:42, 21:31].mean() > 0.35
        and red[30:42, :10].mean() < 0.15
        and red[30:42, 42:].mean() < 0.15
    ):
        return "planted"
    digits = image[11:28, 5:47]
    white = (digits.min(axis=2) > 185) & (np.ptp(digits, axis=2) < 38)
    if (
        red.mean() < 0.12
        and 0.08 < white.mean() < 0.55
        and all(group.mean() > 0.04 for group in np.array_split(white, 3, axis=1))
    ):
        return "clock"
    return None


def portraits(gray, centers):
    occupied = []
    for x in centers:
        patch = gray[14:37, x - 11 : x + 11]
        detail = np.abs(cv2.Laplacian(patch, cv2.CV_32F)).mean()
        if detail > 19 and patch.std() > 21:
            occupied.append(True)
        elif detail < 14 or patch.std() < 15:
            occupied.append(False)
        else:
            return None
    # The HUD packs survivors inward. A gap implies an obstructed or unreliable read.
    if occupied != sorted(occupied, reverse=True) or not any(occupied):
        return None
    return sum(occupied)


def roster(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return (portraits(gray, range(486, 300, -44)), portraits(gray, range(794, 980, 44)))


def density(mask, lo, hi):
    y, x = np.mgrid[-8:9, -8:9]
    dist = np.hypot(x, y)
    kernel = ((dist >= lo) & (dist < hi)).astype(np.float32)
    return cv2.filter2D(
        mask.astype(np.float32), -1, kernel / kernel.sum(), borderType=cv2.BORDER_CONSTANT
    )


def peaks(response, threshold, limit):
    maxima = cv2.dilate(response, np.ones((11, 11), np.uint8))
    ys, xs = np.where((response >= threshold) & (response == maxima))
    result = []
    for x, y in sorted(
        zip(xs.tolist(), ys.tolist(), strict=True), key=lambda p: -response[p[1], p[0]]
    ):
        if all(np.hypot(x - a, y - b) > 11 for a, b in result):
            result.append((x, y))
            if len(result) >= limit:
                break
    return result


def minimap(image):
    b, g, r = cv2.split(image.astype(np.float32))
    white = (g > 170) & (b > 155) & (r > 153) & (abs(g - r) < 40)
    dark = r + g + b < 230
    blue = (b > r + 18) & (b > g + 10) & (r < 155)
    cyan = (g > r + 22) & (b > r + 15) & (g > 110) & (g > b - 15)
    red = (r > g + 22) & (r > b + 15) & (r > 80) & (abs(g - b) < 41)
    neutral = (
        (np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r) < 24)
        & (g > 70)
        & (g < 215)
    )
    surround = cv2.blur(neutral.astype(np.float32), (25, 25))
    # Omen's own portrait has a dark blue disk and a light rim/cone.
    disk = density(blue, 0, 4.5)
    rim = density(white, 4.5, 7.5)
    own = disk + 0.5 * rim + 0.3 * density(dark, 0, 4.5) - 0.7 * density(blue, 6, 8)
    own[(disk < 0.33) | (rim < 0.07) | (density(dark, 0, 4.5) < 0.14)] = 0
    ys, xs = np.indices(blue.shape)
    outside = (xs - 154) ** 2 + (ys - 141) ** 2 > 143**2
    own[outside] = 0
    candidates = peaks(own, 0.62, 2)
    me = candidates[0] if candidates else None
    if len(candidates) > 1 and own[me[1], me[0]] - own[candidates[1][1], candidates[1][0]] < 0.10:
        me = None

    def markers(color):
        ring = density(color, 4, 7.5)
        core = density(dark, 0, 4)
        score = ring + 0.45 * core - 0.45 * density(color, 0, 3.5) - 0.6 * density(color, 7.5, 8.5)
        score[(ring < 0.17) | (core < 0.06) | outside] = 0
        if me:
            score[(xs - me[0]) ** 2 + (ys - me[1]) ** 2 < 100] = 0
        score[surround < 0.28] = 0
        if color is red:
            score[(ring < 0.22) | (density(red, 7.5, 8.5) > 0.18) | (core < 0.28)] = 0
        return peaks(score, 0.29, 8)

    allies = markers(cyan)
    foes = [p for p in markers(red) if all(distance(p, q) > 10 for q in allies)]
    return me, allies, foes


def distance(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def consistent(points, previous):
    return [p for p in points if any(distance(p, q) <= 12 for q in previous)]


def outlines(image):
    """Candidate highlight shapes only. Color cannot establish line of sight."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    found = []
    for name, band in (
        ("red", (h < 5) | (h > 174)),
        ("yellow", (h >= 22) & (h < 36)),
        ("purple", (h >= 139) & (h <= 162)),
    ):
        if name == "yellow":
            bright = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, np.ones((17, 17), np.uint8))
            mask = ((s > 70) & (v > 150) & (bright > 35) & band).astype(np.uint8)
        else:
            mask = ((s > 155) & (v > 175) & band).astype(np.uint8)
        mask[:100] = mask[590:] = mask[:, :120] = mask[:, 1150:] = 0
        mask[350:, 730:] = 0
        mask[26:314, :302] = 0
        mask[:210, 940:] = 0
        blobs = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((10, 5), np.uint8))
        for x, y, w, height, _ in cv2.connectedComponentsWithStats(blobs)[2][1:].tolist():
            if not (15 <= height <= 220 and 0.15 <= w / height <= 0.90):
                continue
            part = mask[y : y + height, x : x + w]
            if 0.05 < part.mean() < 0.85 and (part.sum(axis=1) > 0).mean() > 0.40:
                found.append({"color": name, "box": [x, y, w, height]})
    return found


def hud_frames(frames, facecam=None):
    if not frames or any(abs(frame.shape[1] / frame.shape[0] - 16 / 9) > 0.04 for frame in frames):
        raise ValueError("Position extraction requires uncropped 16:9 footage")
    normalized = [cv2.resize(f, (1280, 720)) for f in frames]
    if facecam:
        left, t, r, b = facecam
        for image in normalized:
            image[
                int(t * 7.2) : int(np.ceil(b * 7.2)), int(left * 12.8) : int(np.ceil(r * 12.8))
            ] = 0
    return normalized


def extract_positions(frames, facecam=None, replay=False):
    normalized = hud_frames(frames, facecam)
    counts = [(*roster(frame), phase(frame)) for frame in normalized]

    def stable(i):
        value = counts[-1][i]
        return value if sum(c[i] == value for c in counts) >= 2 else None

    allies, enemies = stable(0), stable(1)
    teammates = None if allies is None else allies - 1
    x, y, right, bottom = MAP
    blocked = (
        facecam and facecam[0] * 12.8 < right and facecam[1] * 7.2 < bottom and facecam[3] * 7.2 > y
    )
    me = grouped = team = enemy = None
    missing = teammates
    if not blocked:
        observations = [minimap(f[y:bottom, x:right]) for f in normalized]
        me, team, enemy = observations[-1]
        old = observations[:-1]
        if me and not any(p and distance(me, p) < 12 for p, _, _ in old):
            me = None
        team = consistent(team, [p for _, points, _ in old for p in points])
        enemy = consistent(enemy, [p for _, _, points in old for p in points])
        if teammates is not None:
            team = team[:teammates]
            missing = teammates - len(team)
        if enemies is not None:
            enemy = enemy[:enemies]
        grouped = [(a, b) for i, a in enumerate(team) for b in team[i + 1 :] if distance(a, b) < 28]
    visible = None if replay else outlines(normalized[-1])
    # Only corroborated shapes may contribute weak evidence to retrieval.
    repeated = None
    if visible is not None:
        previous = [box for image in normalized[:-1] for box in outlines(image)] if visible else []
        repeated = any(
            a["color"] == b["color"] and distance(a["box"][:2], b["box"][:2]) <= 35
            for a in visible
            for b in previous
        )
    clusters = []
    for a, b in grouped or []:
        clusters.append(
            {
                "center_xy": ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2),
                "radius_px": round(distance(a, b) / 2) + 9,
            }
        )
    return {
        "phase": stable(2),
        "allies_including_pov": allies,
        "teammates_alive": teammates,
        "enemies_alive": enemies,
        "map_box_xyxy": MAP,
        "map_obstructed": bool(blocked),
        "own_xy": me,
        "teammate_xy": team,
        "unresolved_teammates": missing,
        "nearby_pairs": grouped,
        "possible_groups": clusters if grouped is not None else None,
        "enemy_map_candidates_xy": None if replay else enemy,
        "outline_candidates": visible,
        "repeated_outline": repeated,
        "replay": replay,
    }


def render_positions(frame, info):
    """Draw only observed candidates. Missing teammate slots have no invented location."""
    preview = cv2.resize(frame, (1280, 720))
    x, y, right, bottom = MAP
    for group in info["possible_groups"] or []:
        px, py = group["center_xy"]
        cv2.circle(preview, (x + px, y + py), group["radius_px"], (255, 255, 255), 1, cv2.LINE_AA)
    for key, color in [
        ("teammate_xy", (235, 250, 0)),
        ("enemy_map_candidates_xy", (0, 70, 255)),
        ("own_xy", (255, 80, 240)),
    ]:
        points = info[key]
        if not points:
            continue
        for px, py in [points] if key == "own_xy" else points:
            cv2.circle(preview, (x + px, y + py), 10, color, 2, cv2.LINE_AA)
    for candidate in info["outline_candidates"] or []:
        x, y, w, h = candidate["box"]
        cv2.rectangle(preview, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 165, 255), 2)
    return cv2.imencode(".png", preview)[1].tobytes()
