"""Schema v1. All offsets use the source timeline, in milliseconds."""

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from urllib.parse import urlsplit

VERSION = 1


class Category(StrEnum):
    EXPERT = "expert"
    USER = "user"
    SYNTHETIC = "synthetic"


class Action(StrEnum):
    JIGGLE = "jiggle_peek"
    WIDE = "wide_swing"
    HOLD = "hold_angle"
    OTHER = "other"
    UNKNOWN = "unknown"


class Origin(StrEnum):
    MANUAL = "manual"
    HEURISTIC = "heuristic"
    SYNTHETIC = "synthetic"


class Side(StrEnum):
    ATTACK = "attack"
    DEFENSE = "defense"


class Spike(StrEnum):
    CARRIED = "carried"
    DROPPED = "dropped"
    PLANTED = "planted"


class Cover(StrEnum):
    BEHIND = "behind"
    EDGE = "edge"
    EXPOSED = "exposed"


class Weapon(StrEnum):
    SIDEARM = "sidearm"
    SMG = "smg"
    SHOTGUN = "shotgun"
    RIFLE = "rifle"
    SNIPER = "sniper"
    HEAVY = "heavy"
    MELEE = "melee"
    OTHER = "other"


def integer(value: int, low: int, high: int, name: str):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")


def required(*values):
    for value in values:
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError("Expected nonblank text")


def optional(*values):
    required(*(v for v in values if v is not None))


def validate_window(start: int, decision: int, end: int, duration: int):
    integer(start, 0, duration, "start_ms")
    integer(decision, start, duration - 1, "decision_ms")
    integer(end, decision + 1, duration, "end_ms")


@dataclass(frozen=True)
class Video:
    id: str
    path: str | None
    player: str
    category: Category
    map: str | None
    agent: str | None
    duration_ms: int
    provenance: str
    source_url: str | None = None
    facecam: tuple[int, int, int, int] | None = None
    hud_ms: tuple[int, int, int] | None = None
    replay: bool = False
    tournament: str | None = None
    observer: bool = False

    def eligible_reference(self, synthetic: bool = False) -> bool:
        if synthetic:
            return self.category == Category.SYNTHETIC
        return self.category == Category.EXPERT and self.tournament is not None

    def validate_facecam(self):
        if self.facecam is None:
            return
        if not isinstance(self.facecam, (tuple, list)) or len(self.facecam) != 4:
            raise ValueError("Facecam needs four percentages")
        left, top, right, bottom = self.facecam
        integer(left, 0, 99, "left")
        integer(top, 0, 99, "top")
        integer(right, left + 1, 100, "right")
        integer(bottom, top + 1, 100, "bottom")
        object.__setattr__(self, "facecam", tuple(self.facecam))

    def __post_init__(self):
        required(self.id, self.player, self.provenance)
        optional(self.map, self.agent, self.path, self.source_url)
        Category(self.category)
        optional(self.tournament)
        if self.tournament and self.category != Category.EXPERT:
            raise ValueError("Tournament references must be expert sources")
        if type(self.observer) is not bool or (self.observer and not self.tournament):
            raise ValueError("Observer footage needs a named tournament")
        if self.observer and (self.map or self.agent or self.hud_ms):
            raise ValueError("Observer map and agent are measured per moment")
        self.validate_facecam()
        if type(self.replay) is not bool:
            raise ValueError("Replay must be boolean")
        if self.hud_ms is not None:
            if not isinstance(self.hud_ms, (list, tuple)) or len(self.hud_ms) != 3:
                raise ValueError("HUD needs own, spectator and buy timestamps")
            for t in self.hud_ms:
                integer(t, 0, self.duration_ms - 1, "HUD timestamp")
            object.__setattr__(self, "hud_ms", tuple(self.hud_ms))
        if self.category != Category.SYNTHETIC:
            required(self.path)
        if self.source_url:
            url = urlsplit(self.source_url)
            if url.scheme not in ("http", "https") or not url.hostname:
                raise ValueError("Invalid source URL")
        integer(self.duration_ms, 1, 2**63 - 1, "duration_ms")


@dataclass(frozen=True)
class State:
    map: str | None = None
    side: Side | None = None
    zone: str | None = None
    agent: str | None = None
    weapon_class: Weapon | None = None
    allies_alive: int | None = None
    enemies_alive: int | None = None
    round_time_s: int | None = None
    spike_status: Spike | None = None
    visible_threat: bool | None = None
    cover_context: Cover | None = None

    def __post_init__(self):
        optional(self.map, self.zone, self.agent)
        for enum, value in [
            (Side, self.side),
            (Weapon, self.weapon_class),
            (Spike, self.spike_status),
            (Cover, self.cover_context),
        ]:
            if value is not None:
                enum(value)
        for count in [self.allies_alive, self.enemies_alive]:
            if count is not None:
                integer(count, 0, 5, "alive count")
        if self.round_time_s is not None:
            integer(self.round_time_s, 0, 100, "round_time_s")
        if self.visible_threat is not None and type(self.visible_threat) is not bool:
            raise ValueError("visible_threat must be boolean or null")


@dataclass(frozen=True)
class Prediction:
    action: Action
    reason: str
    timestamps_ms: tuple[int, ...] = ()
    label_origin: Origin = Origin.HEURISTIC

    def __post_init__(self):
        Action(self.action)
        required(self.reason)
        if self.label_origin != Origin.HEURISTIC:
            raise ValueError("Prediction must be heuristic")


@dataclass(frozen=True)
class Decision:
    id: str
    video_id: str
    start_ms: int
    decision_ms: int
    end_ms: int
    state: State
    action: Action = Action.UNKNOWN
    label_origin: Origin = Origin.MANUAL
    reviewed: bool = False
    evidence_ms: tuple[int, ...] = ()
    round: int | None = None
    outcome: str | None = None
    prediction: Prediction | None = None
    notes: str | None = None

    def __post_init__(self):
        required(self.id, self.video_id)
        optional(self.outcome, self.notes)
        validate_window(self.start_ms, self.decision_ms, self.end_ms, 2**63 - 1)
        if not isinstance(self.state, State) or type(self.reviewed) is not bool:
            raise ValueError("Invalid state or review flag")
        Action(self.action)
        Origin(self.label_origin)
        if self.reviewed and self.label_origin == Origin.HEURISTIC:
            raise ValueError("Confirm the action with a manual label")
        if self.round is not None:
            integer(self.round, 1, 2**31 - 1, "round")
        for t in self.evidence_ms:
            integer(t, self.start_ms, self.end_ms - 1, "evidence_ms")
        if self.prediction is not None:
            for t in self.prediction.timestamps_ms:
                integer(t, self.decision_ms, self.end_ms - 1, "prediction timestamp")

    def check_source(self, video: Video):
        if self.video_id != video.id or self.end_ms > video.duration_ms:
            raise ValueError("Wrong video or window exceeds video duration")
        for field in ("map", "agent"):
            a, b = getattr(video, field), getattr(self.state, field)
            if a and b and a != b:
                raise ValueError(f"{field} differs from source")
        if self.label_origin == Origin.SYNTHETIC and video.category != Category.SYNTHETIC:
            raise ValueError("Synthetic labels require synthetic video")


def parse_decision(row: dict) -> Decision:
    fields = dict(row)
    fields["state"] = State(**fields["state"])
    fields["evidence_ms"] = tuple(fields.get("evidence_ms", ()))
    if fields.get("prediction") is not None:
        pred = dict(fields["prediction"])
        pred["timestamps_ms"] = tuple(pred.get("timestamps_ms", ()))
        fields["prediction"] = Prediction(**pred)
    return Decision(**fields)


@dataclass(frozen=True)
class Dataset:
    videos: tuple[Video, ...]
    decisions: tuple[Decision, ...]

    def __post_init__(self):
        sources = {v.id: v for v in self.videos}
        if len(sources) != len(self.videos) or len({d.id for d in self.decisions}) != len(
            self.decisions
        ):
            raise ValueError("Duplicate id")
        for d in self.decisions:
            if d.video_id not in sources:
                raise ValueError(f"Missing video for {d.id}")
            d.check_source(sources[d.video_id])

    def dumps(self) -> str:
        return json.dumps({"schema_version": VERSION, **asdict(self)}, indent=2)

    @staticmethod
    def loads(text: str) -> "Dataset":
        try:
            body = json.loads(text)
            version = body["schema_version"]
            if type(version) is not int or version != VERSION:
                raise ValueError("Unsupported schema version")
            return Dataset(
                tuple(Video(**v) for v in body["videos"]),
                tuple(parse_decision(d) for d in body["decisions"]),
            )
        except (TypeError, KeyError) as error:
            raise ValueError(f"Malformed dataset: {error}") from error
