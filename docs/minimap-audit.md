# Does the tournament minimap show who was spotted?

**Treat an enemy sighting from these minimaps as unknown.** Both sides have markers even when the camera is behind cover. A directional pointer gives some orientation information. I found no reliable signal in these frames that tells us whether an opponent had been seen by the player or their team.

## Observations from the original MP4s

The table uses decoded timestamps in milliseconds from the start of each source. I checked nine frames in three rounds. These examples can disprove a rule that equates every marker with a sighting. They cannot establish detector accuracy.

| Recording | Source time (ms) | Evidence |
| --- | --- | --- |
| NS–PRX, Corrode R3 | 6,215,092 | Defense Vyse is the only defender alive. Attack Yoru appears as a red silhouette behind a pillar. His portrait already appears on the observer minimap. |
| Same view | 6,215,493 and 6,215,593 | Yoru emerges and his character model becomes visible. His map portrait remains visible through the transition. A death cross replaces it at the elimination. The cross comes too late to establish when he was first seen. |
| NS–PRX, Abyss R3 | 12,358,546 and 12,359,397 | The observer switches from attack Waylay to defense Yoru. Both team colors persist on the map as the camera moves from B Main to B Tower. The red character directly ahead in the first view is a teammate. |
| Same round | 12,363,801 and 12,364,702 | Attack Waylay faces defense Waylay on the stairs. The camera changes to defense Waylay after the elimination. Agent alone would conflate two players. |
| PRX–G2, Lotus R8 | 7,093,153 and 7,093,954 | The camera switches from defense Yoru to attack Omen. At the second timestamp smoke fills the view, the overlay shows teal silhouettes, and teal portraits remain on the map. |

An obstructed sightline does not rule out previous contact, team communication, or a reveal ability. The minimap alone leaves those explanations unresolved. Recording an enemy coordinate whenever a portrait appears would expose observer information to a model intended for ordinary player recordings.

## Next experiment

Use the Corrode sequence as a negative and positive control for **direct screen visibility**. Validate candidates with the original scene before attributing any sighting. Synchronize spectator footage with a permitted ordinary player recording of the same round to test whether a separate **team** visibility signal exists. Until then, keep any candidate detector in offline review. Key confirmed evidence by source time, round, side and camera segment. Clear direct sighting history on a switch or unknown camera. Never backfill a sighting from a later kill.

## Reproduce

Run from the repository root in the prepared environment. These commands read local originals, use the existing minimap crop and save comparison sheets under the ignored `data/minimap-audit/` directory. Each row shows the unmarked minimap and full camera frame together with the actual decoded timestamp. Seek rounding can vary. The script performs no model or database writes.

```powershell
.\.venv\Scripts\python.exe tools/minimap_audit.py nsprx 6215100 6215500 6215600
.\.venv\Scripts\python.exe tools/minimap_audit.py nsprx 12358550 12359400 12363800 12364700
.\.venv\Scripts\python.exe tools/minimap_audit.py prxg2 7093150 7093950
```
