"""Time-stamped HUD readings, independent of the video decoder."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    ms: int
    teammates: int | None
    enemies: int | None
    phase: str | None
    mode: str = "playing"
    cut: bool = False

    def values(self):
        return (self.teammates, self.enemies, self.phase)


def segments(readings):
    """Never infer a change across unavailable POV, cuts, resets or large jumps."""
    segment = []
    last = -1
    for row in readings:
        if row.ms <= last:
            raise ValueError("HUD timestamps must increase")
        last = row.ms
        usable = row.mode in ("playing", "unchecked")
        if segment:
            prev = segment[-1]
            counts = [
                old - new
                for old, new in zip(prev.values()[:2], row.values()[:2], strict=True)
                if old is not None and new is not None
            ]
            phase_change = bool(prev.phase and row.phase and prev.phase != row.phase)
            if (
                not usable
                or row.cut
                or row.ms - prev.ms > 400
                or prev.mode != row.mode
                or (
                    row.enemies is not None
                    and prev.enemies is None
                    and len(segment) >= 2
                    and segment[-2].enemies is None
                )
                or any(n not in (0, 1) for n in counts)
                or (phase_change and prev.phase == "planted")
                or sum(counts) + phase_change > 1
            ):
                yield segment
                segment = []
        if usable:
            segment.append(row)
    if segment:
        yield segment
