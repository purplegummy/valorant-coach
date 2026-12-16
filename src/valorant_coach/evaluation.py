"""Compare state search with an ID-ordered same-zone baseline on unseen sources."""

from .domain import Dataset
from .similarity import retrieve, same_zone


def evaluate(data: Dataset, held_out: set[str], judgments: dict | None = None) -> dict:
    experts = {v.id: v for v in data.videos if v.eligible_reference()}
    if not held_out or not held_out < experts.keys():
        raise ValueError("Select held-out expert video IDs and leave at least one development VOD")
    dev = set(experts) - held_out
    pool = tuple(d for d in data.decisions if d.video_id in dev)
    queries = [d for d in data.decisions if d.video_id in held_out]
    if not queries or not pool:
        raise ValueError("Need decision windows on both sides of the split")

    def shared(field):
        return sorted(
            {getattr(experts[k], field) for k in dev}
            & {getattr(experts[k], field) for k in held_out} - {None}
        )

    if shared("source_url") or shared("path"):
        raise ValueError("Same source on both sides of split")
    corpus = Dataset(tuple(experts.values()), pool)
    rankings = {"weighted": {}, "same_zone": {}}
    pairs = {}
    for q in queries:
        weighted = [m.decision.id for m in retrieve(corpus, q).matches]
        baseline = sorted(d.id for d in pool if same_zone(q.state, d.state))[:5]
        rankings["weighted"][q.id] = weighted
        rankings["same_zone"][q.id] = baseline
        pairs[q.id] = dict.fromkeys(sorted(set(weighted + baseline)))
    if judgments is None:
        return pairs
    if (
        not isinstance(judgments, dict)
        or judgments.keys() != pairs.keys()
        or any(
            not isinstance(judgments[q], dict)
            or judgments[q].keys() != ids.keys()
            or any(type(v) is not bool for v in judgments[q].values())
            for q, ids in pairs.items()
        )
    ):
        raise ValueError("Provide a true/false relevance judgment for every requested pair")
    result = {
        "held_out": sorted(held_out),
        "development": sorted(dev),
        "shared_players": shared("player"),
        "queries": len(queries),
        "candidate_windows": len(pool),
    }
    for name, lists in rankings.items():
        hits = sum(judgments[q][k] for q, ids in lists.items() for k in ids)
        result[name] = {
            "relevant": hits,
            "returned": sum(map(len, lists.values())),
            "empty_queries": sum(not ids for ids in lists.values()),
            "relevance@5": hits / (5 * len(queries)),
        }
    return result
