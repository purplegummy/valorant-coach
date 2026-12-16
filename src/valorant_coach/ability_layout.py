"""Resolve the visible slot layout independently of media, player identity and results."""

import hashlib
import json

SLOT_CENTERS = (527, 602, 678, 753)
CELL_OFFSETS = {1: (0,), 2: (-12, 12), 3: (-16, 0, 16)}


def layout_name(config, source):
    return config.get("recordings", {}).get(source, {}).get("layout")


def cells(config, source, agent, spec):
    layout = layout_name(config, source)
    known = config.get("layouts", {})
    if layout is not None and layout not in known:
        raise ValueError(f"Unknown ability layout for {source}")
    name = spec["name"]
    default = spec["charges"]
    if layout is None and any(
        version.get(agent, {}).get(name, default) != default for version in known.values()
    ):
        # A lit bar can still support a visual indicator. Don't infer a charge count.
        return None
    count = known.get(layout, {}).get(agent, {}).get(name, default)
    if count is not None and (type(count) is not int or count not in CELL_OFFSETS):
        raise ValueError(f"Unsupported charge layout for {agent} {name}")
    return count


def fingerprint(config, source):
    """Do not invalidate unrelated broadcasts when a historical override changes."""
    resolved = {
        agent: [(s["name"], cells(config, source, agent, s)) for s in specs]
        for agent, specs in config.get("abilities", {}).items()
    }
    options = {
        k: v
        for k, v in config.items()
        if k
        not in (
            "layouts",
            "recordings",
            "ability_profiles",
            "abilities",
            "utility",
            "sites",
            "ammo",
        )
    }
    options.update(abilities=resolved, ammo=config.get("ammo", {}).get(source))
    return hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
