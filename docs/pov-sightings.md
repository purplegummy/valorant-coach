# Personal POV minimap audit

This is a local diagnostic on reviewed player recordings. No broadcast, training or player files are modified. From the prepared workspace run

```powershell
$env:PYTHONPATH="$PWD\src"
.\.venv\Scripts\python.exe tools/pov_sightings.py
```

Inspect `data/pov-sightings/candidates.json` and the timestamped PNG crops. Times are approximate source milliseconds from the excerpt start plus decoded presentation time. Coordinates are pixels within the rotating minimap crop. A null value means insufficient evidence. A marked frame is a possible team-visible red marker. It cannot establish personal line of sight, identify an opponent or confirm that a blind connected.

The script requires the reviewed personal queue and matching fixture intervals. It skips excerpts without scored samples, including the replay. These are clip eligibility checks only. The detector reads pixels at 5 Hz and uses no prediction, outcome, kill feed or future frame. The loose baseline checks for a compact red patch near neutral map corridors across two samples. The stricter pass rejects bright symbols and strongly red centers common on death crosses. It requires nearby candidates in the current and two preceding samples, adding roughly 400 ms of latency. These are exploratory 720p thresholds, tuned while inspecting these same clips.

## Observations

Six excerpts produced 355 samples. The loose pass flagged 72 frames and the stricter pass flagged nine. All nine were in two short windows from the same Abyss round. A frame count is not a count of encounters.

| Recording and source time | Visual review | Result |
| --- | --- | --- |
| mine2 Abyss 33.5 s | Opponent visible above the ledge | Missed by the strict pass |
| mine2 Abyss 38.4 s | Red minimap marker and opponent at left edge | Flagged 38.412–38.814 s |
| mine2 Abyss 40.4 s | Red marker and visible opponent in front | Flagged 40.206–41.212 s |
| silver Lotus 27.6 s | Red death cross | Loose false positive, rejected |
| pro2 Lotus 119.8 s | Portrait-like red marker, player view obscured | Loose only, possible miss |
| pro2 Lotus 134.4 s | Overlapping death crosses | Loose false positive, rejected |
| pro2 Lotus 276.8 s | Bright red symbol inside a yellow circle | Loose false positive, rejected |
| pro1 Split 166.0 s | Camera overlay covers most of the minimap | Loose false positive, rejected |

Results are development checks with no independent accuracy estimate. Rotating maps, fast camera turns, red accents, last-known icons and overlapping markers can invalidate the heuristic. Recent marker evidence should expire across gaps and view switches. Do not infer a hidden player's current location from the marker. Before using this signal, collect independent player POV labels for live portraits, stale markers, death crosses, utility and unreadable frames. Observer-only positions must stay excluded.
