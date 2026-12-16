# Can we separate broadcast highlights from visible opponents?

Three selected Santiago examples show a useful visual difference. Behind cover the observer draws a largely flat team-coloured silhouette. Exposed parts show clothing and body detail. The name and health bar can persist throughout. Whether the player noticed an opponent remains unknown.

These are manual development examples from the original 1280×720 MP4s. Times are source milliseconds from OpenCV. Boxes use pixel coordinates (left, top, right, bottom), with right and bottom excluded. All pairs stay on one camera. The final column measures edge detail in each hand-selected box.

| Source and camera | Observer silhouette | Rendered opponent | Detail |
|---|---|---|---|
| nsprx · Corrode R3 · defense Vyse · NS Francis in red | 6215209 (651,348,692,437) | 6215509 (619,348,649,436) | 2.97 → 23.63 |
| santiago5 · Breeze R4 · defense Cypher · G2 leaf in red | 6608602 (714,388,774,477) | 6608902 (615,354,643,441) | 7.34 → 26.69 |
| santiago6 · Abyss R10 · attack Waylay · NRG skuba in teal | 7774000 (583,353,601,401) | 7774600 (632,353,651,405) | 13.60 → 30.94 |

Use the source IDs in `fixtures/tournaments.json`. Seek a little before each timestamp and decode forward to the first frame whose rounded presentation time reaches it. The calculation on the original BGR frame is

```python
g = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
detail = np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean()
```

## Where the cue fails

- Corrode at 6215309 has just a leg exposed. Its box (629,348,694,437) scores 7.01. An effect obscures the torso at 6215609 and scores 15.37 in (618,348,649,436).
- Breeze at 6608802 shows a textured body next to a flat red strip covering the hidden part of the same opponent. The later body box already scores 20.14 here.
- Abyss at 7774600 has one exposed opponent, one teal silhouette behind cover and a red teammate. A blue reticle crossing the hidden silhouette gives 15.62 in (547,352,569,402). Counting coloured blobs or trusting edge detail alone would be misleading.

## Proposed next check

Keep `action_reader._positions` limited to the player and teammates. Use the observed camera team to interpret colour. In a separate review pass, propose body regions near broadcast nameplates, excluding the plates themselves. Check for textured body interiors and mixed occlusion across consecutive frames of the same POV. Treat partial bodies, effects, unreliable sides and camera switches as uncertain. A sighting can only begin once confirmed, and any memory must clear at a switch or round boundary. Keep observer coordinates and identities out of model features.

The examples establish neither automated localization nor accuracy. Compare against independently reviewed frames across unseen broadcasts, including quiet scenes and utility effects. Measure false sightings, missed sightings, abstentions and detection delay. Where paired player footage exists, check what actually rendered there. Until validated, keep these cues in review only.

## Automatic region proposal experiment

Run from the project root with local tournament media. These commands reproduce three development pairs without manual boxes.

```powershell
.\.venv\Scripts\python.exe tools/broadcast_texture.py nsprx 6215209 6215509 --sheet data/corrode-texture.jpg
.\.venv\Scripts\python.exe tools/broadcast_texture.py santiago5 6608602 6608902 --sheet data/breeze-texture.jpg
.\.venv\Scripts\python.exe tools/broadcast_texture.py santiago6 7774000 7774600 --sheet data/abyss-texture.jpg
```

The offline script proposes image patches above green horizontal broadcast bars. It measures mean absolute grayscale Laplacian in each patch. The HSV ranges, screen exclusions and dimensions are provisional for the 720p overlay. The output includes both teams and false proposals. Each pair below follows a person matched by eye across the frames. A score measures local edge detail only.

| Map | First frame | Later frame |
| --- | ---: | ---: |
| Corrode | 4.00 | 25.27 |
| Breeze | 3.54 | 21.83 |
| Abyss | 13.24 | 37.11 |

For a separate stress check, sampled 300 ms before the first feed appearance of four detected on-camera kills each from santiago4, nrgprx and prxg2. These are selected examples, with no ground-truth visibility labels. A player was clearly rendered near the centre in santiago4 at 3194909 ms and prxg2 at 4129909 ms, yet the method proposed no patches near them. On nrgprx at 15637305 ms both hidden silhouettes were proposed and the rendered character was missed. Effects and background detail also change the measurement. Do not use this metric as a visibility classifier or use a missing patch as evidence of no enemy. Next evaluate a detector of rendered characters independent of nameplates and compare against manually reviewed footage from new series.
