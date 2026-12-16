"""Score-derived round outcomes and a descriptive round-win baseline."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from statistics import mean


@dataclass(frozen=True)
class Sample:
    ms: int
    map_name: str
    score: tuple[int, int]
    phase: str | None = None
    clock: int | None = None
    attack_column: int | None = None
    attackers: int | None = None
    defenders: int | None = None
    pov: bool = False


@dataclass(frozen=True)
class State:
    ms: int
    attackers: int
    defenders: int
    phase: str
    clock: int | None

    @property
    def key(self):
        advantage = max(-2, min(2, self.attackers - self.defenders))
        return f"{self.phase}/{advantage:+d}"


@dataclass(frozen=True)
class Round:
    source: str
    map_name: str
    number: int
    before: tuple
    after: tuple
    outcome_ms: int
    attack_won: bool
    states: tuple[State, ...]
    first_live_ms: int | None = None


def match_blocks(blocks):
    """Keep the longest uninterrupted run of unit score increments on each map.
    A playlist job is one series. Short later recaps must not become extra games.
    """
    groups = {}
    previous = None
    for block in blocks:
        name, score, rows = block
        continuous = False
        if previous:
            prior_map, old, earlier = previous
            delta = tuple(y - x for x, y in zip(old, score, strict=True))
            gap = rows[0].ms - earlier[-1].ms
            # A missing scoreboard block need not discard the rest of the game.
            # Require a plausible outage. label_rounds still rejects the jump itself.
            skipped = min(delta) >= 0 and sum(delta) == 2 and gap >= 60000
            continuous = (
                prior_map == name and 0 < gap <= 600000 and (delta in ((1, 0), (0, 1)) or skipped)
            )
        if not continuous:
            groups.setdefault(name, []).append([])
        groups[name][-1].append(block)
        previous = block
    return [b for runs in groups.values() for b in max(runs, key=len)]


def label_rounds(source, samples):
    """A label needs a corroborated, single-column increment in the same game."""
    blocks = []
    for (name, score), group in groupby(samples, key=lambda s: (s.map_name, s.score)):
        rows = list(group)
        if len(rows) >= 2 and any(
            0 < b.ms - a.ms <= 2000 for a, b in zip(rows, rows[1:], strict=False)
        ):
            blocks.append((name, score, rows))
    blocks = match_blocks(blocks)
    result = []
    used = set()
    for (name, score, rows), (n, new, next_rows) in zip(blocks, blocks[1:], strict=False):
        delta = tuple(y - x for x, y in zip(score, new, strict=True))
        if name != n or delta not in ((1, 0), (0, 1)) or (name, tuple(score)) in used:
            continue
        end = next_rows[0].ms
        if end - rows[-1].ms > 90000 or end - rows[0].ms > 600000:
            continue
        columns = Counter(r.attack_column for r in rows if r.pov and r.attack_column is not None)
        if not columns:
            continue
        column, votes = columns.most_common(1)[0]
        if votes < 3 or votes < 0.9 * columns.total():
            continue
        states = []
        prior = None
        first_live_ms = None
        planted = False
        for r in rows:
            # Stop at the visible score transition. Each input uses only earlier/current observations.
            if (
                first_live_ms is None
                and r.phase == "clock"
                and r.clock is not None
                and 45 <= r.clock <= 100
            ):
                first_live_ms = r.ms
            if r.phase == "planted":
                planted = True
            valid = (
                r.pov
                and r.attack_column == column
                and r.attackers
                and r.defenders
                and (
                    r.phase == "planted"
                    or (
                        r.phase == "clock"
                        and not planted
                        and r.clock is not None
                        and 15 <= r.clock <= 100
                    )
                )
            )
            if first_live_ms is None or not valid:
                prior = None
                continue
            if (
                prior
                and 0 < r.ms - prior.ms <= 1500
                and (r.attackers, r.defenders, r.phase)
                == (prior.attackers, prior.defenders, prior.phase)
            ):
                states.append(State(r.ms, r.attackers, r.defenders, r.phase, r.clock))
            prior = r
        if states:
            used.add((name, tuple(score)))
            result.append(
                Round(
                    source,
                    name,
                    sum(score) + 1,
                    tuple(score),
                    tuple(new),
                    end,
                    bool(delta[column]),
                    tuple(states),
                    first_live_ms,
                )
            )
    return result


def counts(rounds):
    """Each round has at most one vote per situation, regardless of duration."""
    bins = defaultdict(lambda: [0, 0])
    for r in rounds:
        for key in sorted({s.key for s in r.states}):
            bins[key][0] += int(r.attack_won)
            bins[key][1] += 1
    return dict(bins)


def estimate(table, state):
    wins, n = table.get(state.key, (0, 0))
    # Symmetric Beta(2,2) smoothing. No evidence is reported as unknown.
    return {"attack_win": (wins + 2) / (n + 4) if n else None, "rounds": n, "attack_wins": wins}


def evaluate_rounds(rounds):
    """Hold out a whole source where possible, otherwise a whole map. Equal round weight."""

    def fold(r):
        return r.source if independent else (r.source, r.map_name)

    independent = len({r.source for r in rounds}) > 1
    folds = sorted({fold(r) for r in rounds})
    results = []
    if len(folds) > 1:
        for key in folds:
            train = [r for r in rounds if fold(r) != key]
            test = [r for r in rounds if fold(r) == key]
            table = counts(train)
            base = (sum(r.attack_won for r in train) + 2) / (len(train) + 4)
            errors = []
            naive = []
            covered = 0
            for r in test:
                probs = [estimate(table, s)["attack_win"] for s in r.states]
                covered += sum(p is not None for p in probs)
                errors.append(
                    mean(((p if p is not None else 0.5) - r.attack_won) ** 2 for p in probs)
                )
                naive.append((base - r.attack_won) ** 2)
            results.append(
                dict(
                    held_out=key,
                    rounds=len(test),
                    supported_states=covered,
                    states=sum(len(r.states) for r in test),
                    brier=mean(errors),
                    base_brier=mean(naive),
                )
            )
    return dict(unit="broadcast" if independent else "source_map", folds=results)
