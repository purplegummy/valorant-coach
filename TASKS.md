# Implementation checklist

Execute in order; update checkboxes only after verification. Record exact commands and outcomes. If one item is blocked, proceed with independent work and explain the blocker.

## 1. Foundation
- [x] Inspect repo, create minimal package, pyproject, .gitignore, README, docs/decisions.md. Record modular monolith rationale with textbook chapters 6–7.
- [x] Implement domain records, validation, JSON serialization and synthetic fixture generator. Tests: invalid times/counts, unknowns, round trip.
- [x] Implement SQLite adapter and service. Tests: persistence, foreign keys, atomic writes, duplicate handling, manual correction preserves prediction.

## 2. Retrieval vertical slice
- [x] Implement SPEC scoring with explicit contributions and deterministic ties. Tests: exact match, missing fields, coverage rejection, mismatched map/zone/side, leakage exclusions, no action/outcome influence.
- [x] CLI commands for demo generation, import/export, query; synthetic demo works without real VODs. Document exact invocation.
- [x] Show source references and counts; test empty results, unknown labels, dataset separation.

## 3. Video and annotation
- [x] Register local video, validate metadata, extract timestamped frames, produce playable clip; handle missing file, corrupt media and unavailable FFmpeg explicitly. Use a tiny generated video for integration tests if tooling permits.
- [x] Streamlit UI for selecting video/time window, entering pre-action fields and action labels, querying and reviewing ranked clips. No polished frontend needed. Ensure edits persist and invalid inputs are rejected.

## 4. Experimental automation

Scope change during implementation. The user put action labelling on hold and prioritized visual retrieval without action labels. The two original action tasks remain open. Manual annotation is available. Neither automated action suggestions nor action metrics are claimed.

- [x] Extract pre-action layout, color and optical flow. Index local moments, support source-specific facecam and POV filtering, show top-five evidence with a geometric check, and test against supplied clips.
- [x] Provide a held-out relevance comparison for annotated state search. Require independent judgments before reporting.

- [x] Add visual-only position and roster readouts for query and matches, grouped and unresolved markers, replay handling, JSON and marked frame output.

### User-directed follow-up

- [x] Align minimap walls using a per-map local reference. Test rotation, scale, translation, unknowns, corruption, overlap and side switches.
- [x] Score the extracted state alongside scene appearance and expose the comparison against scene-only results. Test assignment, missing evidence, HUD filtering and cache persistence.

- [x] Provide separate local comparison players, verify both manifests and media, and exercise the paired Next button and score breakdown in the browser.

- [x] Track HUD readings and detect three estimated triggers with evidence times. Reject likely cuts, resets, unavailable POV and unstable readings. Test on synthetic media and spot-check supplied recordings.
- [x] Keep an independent event index and compare pre-event context within the same trigger, map and agent. Expose scanning, search and paired playback with event filters.

- [x] Search whole periodic indexes across trigger types, calibrate fixed minimap sides, estimate facing, require scene alignment and separate weak location-only results in both UIs.

### Deferred action work
- [ ] Implement motion feature adapter and conservative action suggestion baseline with configurable thresholds, quality checks and abstention. Tests for static, reversal, sustained motion, cuts and missing evidence using controlled signals; synthetic tests are not gameplay validation.
- [ ] Add suggestion review/correction workflow and evaluation script for labeled VODs. Report held-out metrics only when real data exists. If not, document how to run evaluation later.

## 5. Delivery
- [x] Run pytest and Ruff; fix failures or disclose unresolved issues. Verify clean install and documented demo commands as environment permits.
- [x] Record major design choices, tradeoffs and chapter references. Confirm no unrelated changes, no secrets/media committed, no fabricated measurements.
- [x] Summarize implemented vs deferred features, actual test output, and instructions to supply five VODs and 30–50 human annotations.

## Future moments database work

Deferred at the user's request. Keep the current SQLite schema for now. The list of fields for each moment is provisional and will grow as the visual extraction work develops.

- [ ] Revisit the moment fields before the next schema change. Preserve source video ID, time, extraction version, evidence and unknowns. Keep inferred observations separate from manual corrections.
- [ ] Benchmark preprocessing and search on a larger library. Consider storing reusable observations per moment, indexing map and agent in SQLite and filtering candidates there before scoring.

## Verification log

Commands run in PowerShell at the project root with .venv\Scripts first on PATH. Each checkpoint uses `python -m ruff check .` and `.\.venv\Scripts\python.exe -m pytest -q` after formatting. See README for install and demo commands.

1. Ruff passed. 18 passed in 0.12s. Windows sandbox denied temp access during pip and pytest setup (17 passed, 1 setup error). Retried with normal temporary directory access.
2. Ruff passed. 29 passed in 0.17s after fixing a test that summed dictionary keys. Ran the README demo through export. Imported 7 synthetic videos and 7 decisions. Query returned 4 reviewed known labels and 1 unknown.
3. Ruff passed. 32 passed in 19.32s, including generated MP4 frame and clip checks and Streamlit persistence. Corrected the test runner's relative path to app.py.
4. After the scope change, 33 tests passed with all actions unknown in a ranking regression. Visual checks then passed Ruff and 37 tests in 7.20s. The README playable demo produced a 950 ms PNG and an MP4. The README registration and index commands used only supplied local files. On pro1 the heuristic excluded 251 buy, 212 spectator, 53 unknown and 43 insufficient windows. On pro2 the corresponding counts were 222, 128, 47 and 18. These are software outputs, not ground truth. The mine2 index retained 64 unchecked windows. The 20 s query found no same-map expert and 59 eligible same-video windows.
5. Verified `python -m venv .venv-verify`, `.\.venv-verify\Scripts\python.exe -m pip install -e ".[dev]" --disable-pip-version-check`, and `.\.venv-verify\Scripts\python.exe -m pip check` (no broken requirements). In that environment `python -m ruff check .` passed, `python -m ruff format --check .` reported 22 files already formatted, and `python -m pytest -q` reported 39 passed in 6.49s. The suite uses controlled media. Separate local checks ran the visual CLI and service against silver at 4, 30, 62 and 84 s, mine1 at 15 s and mine2 at 20 s. Extracted and probed ten short local excerpts under data/review. Streamlit AppTest selected silver at 84000 ms, found pro2 at 17000 ms and rendered one video after Play window. Retried with ordinary Windows permissions after sandbox temp cleanup failed. No browser playback quality or accuracy claim.
6. Checked `git status --short --untracked-files=all`. No media, secrets or SQLite files staged or committed. Original AGENTS.md, SPEC.md and archive preserved. README and docs/decisions.md cover limitations, outstanding inputs, calibration, verification and the deferred action tasks.
7. Position extension. Repeated the clean environment Ruff and pytest commands in step 5. All checks passed, 24 files already formatted, 42 passed in 5.99s. Ran `coach --db data/real.sqlite index mine1 --replay --step-ms 2000` (35 indexed, 4 skipped). Tested `coach --db data/real.sqlite positions silver 62000 --preview data/review/pos62.png`, `coach --db data/real.sqlite positions pro2 17000 --preview data/review/lotus-group.png`, `coach --db data/real.sqlite positions pro2 605000 --preview data/review/lotus-b.png` and `coach --db data/real.sqlite positions pro2 420000`. The last abstained in spectator mode. Ran `coach --db data/real.sqlite visual silver 62000` and tested both position buttons with Streamlit AppTest. The query reported two teammates, zero unresolved, three enemies. The top result reported four teammates, one unresolved, five enemies. These are heuristic outputs only.
8. Calibration. In a separate local database ran `coach --db data/calibration-check.sqlite register pro2 data/pro/OMENVOD2.mp4 "Pro POV 2 (unverified)" "User supplied" --category expert --map Lotus --agent Omen`, `coach --db data/calibration-check.sqlite calibrate-map pro2 17000 139000 390000 605000 857000`, then `coach --db data/calibration-check.sqlite positions pro2 1515000`. Reproduced lotus-v1-afa37505e4b52bf1, with a 180.13° rotation and 0.8808 wall support at 1515 s. On cached 302×281 pre-action crops the alignment returned transforms on 12 pro and 12 Silver frames, including the five pro calibration frames. Estimated A/B/C letter centers in the reference were (264,100), (153,139), (65,146). In three separate samples at pro2 1515 s, silver 84 and 159 s, manually read letter centers projected within 0.46–1.25 crop pixels of those estimates. This is a development sanity check on landmarks only.
9. Initial HUD index. Ran `coach --db data/real.sqlite index pro2 --step-ms 2000` on the prepared library. Of 596 retained windows, 499 supplied a normalized own marker. Compared scene and HUD rankings for 12 Silver times. Inspected the first matches and found a scoreboard at pro2 1967 s. Added explicit scoreboard suppression and repeated round HUD detection. `coach --db data/real.sqlite positions pro2 1967000` then abstained with scoreboard. `coach --db data/real.sqlite positions silver 4000` returned planted. Clean-environment Ruff and pytest commands in step 5 passed with 29 formatted files and 58 tests in 13.94s. `node --check frontend/review.js` passed.
10. Final comparison. Repeated `coach --db data/real.sqlite index pro2 --step-ms 2000` with the stored facecam and POV references. Retained 539 of 1,011. Excluded 222 buy, 128 spectator, 47 unknown, 59 scoreboard and 16 insufficient windows. The index returned 452 own projections, 481 moments with at least one teammate marker, 528 teammate counts and 501 enemy counts. Round readouts were 395 clocks, 101 planted and 43 unknown. These describe output availability only. Ran `.\.venv\Scripts\python.exe review.py --context --prepare` and `.\.venv\Scripts\python.exe review.py --context`. Verified both local players, all 16 MP4 range responses (206), the map previews and contribution sums. Verified the new A Tree result at 23:49, HUD point breakdown and Next wrapping to 01:24 vs 14:01 in the browser. The baseline at 8765 uses the original cached examples. All four original first results were also reproduced by scene-only scoring against the filtered index. See README for the results table. No additional weights or VODs downloaded.
11. Event detection. Ran `coach --db data/real.sqlite scan silver` and `coach --db data/real.sqlite scan pro2`. Silver supplied 803 samples, with 9 teammate deaths, 19 enemy deaths and one plant estimated and searchable. Pro2 supplied 8,089 samples, with 26, 40 and 7 detected respectively and 25, 38 and 7 searchable. Spot-checked the HUD before and after changes including Silver 54.007, 56.012 and 125.009 s and pro2 43.750, 33.500 and 147.500 s. An initial false detection at Silver 123.505 s spanned an edit from the round ending to another scene. Added an enemy roster discontinuity guard, rescanned and confirmed it was excluded. These are development checks only.
12. Ran `coach --db data/real.sqlite events silver` and `coach --db data/real.sqlite opportunity silver 125009`. The top result was pro2 258750 ms from seven plant candidates. Ran `.\.venv\Scripts\python.exe review.py --events --prepare` and `.\.venv\Scripts\python.exe review.py --events`. Checked all 29 manifest pairs for matching types, earlier evidence and contribution sums. Verified all 58 videos decode and serve byte ranges. Browser checks covered Next, trigger filtering and the midpoint. Disabled the midpoint command while loading to avoid a race. Streamlit AppTest returned seven compared candidates on the plant search. Retried with normal Windows temporary directory access after a sandbox cleanup error. Clean environment commands from step 5 passed, 32 files formatted and 73 tests passed in 10.13s, including generated HUD video. `node --check frontend/review.js` passed. Git status excludes media, caches and databases.
13. Followed the README Close matches commands. Indexed 197 of 200 Silver moments at one-second intervals. Estimated side anchor rotations of 0.12° and 180.16° for Silver, 359.92° and 180.13° for pro2. Compared 197 × 539 indexed moments. 84 scored pairs reached perspective and geometry screening before deduplication. Verified three distinct pairs, six playable MP4s, range requests, timestamps, score sums, browser Next and Streamlit playback. The initial Streamlit check looked for an incorrect image element type. Rechecked rendered image elements, result cards and Play window. Following the 01:50 review, rebuilt the queue and verified in the browser that only Silver 00:53 vs pro2 18:33 remains in Close matches and 01:50 and 01:16 are under Location only. Repeated step 5 checks with 34 files formatted, Ruff passing, 86 tests passed in 9.11s. Node syntax passed. No real relevance or divergence metrics claimed.

## Tournament POV experiment requested after the original MVP

- [x] Separate scoreboard labels, player evidence and features. Exclude opponent locations, damage dealt and private enemy information. Preserve public alive counts and eliminations.
- [x] Check the 30-agent icon and four-slot configuration against each roster. Validate historical layouts and record evidence for rarely observed slots separately. On Santiago's grand final, the new training windows missed Raze. Read all four HUD slots twice at 9656000–9657000 ms outside the training sample. Those supplemental frames contribute zero training rows.
- [x] Repair the missing timer and resource digits. Recheck score, timer, health and armor banks before dense extraction. Verify the Waylay clock at 1.5 s in the live playlist and recover 114 readings across 55 of the original 105 windows using the original video timestamps.
- [x] Keep the user's selected side fixed across camera changes. Derive both percentages from one unrounded value, display actual missing inputs and separate public events from personal events.
- [x] Add automatic extraction on finalized downloads, coverage checks, round-weighted fitting, whole-broadcast evaluation, automatic review excerpts and atomic playlist updates. The watcher is local and requires an explicit manifest. Current PowerShell commands are in README.
- [x] Recheck the first three sources after the HUD change. 171 labeled windows, 169 usable rounds, 1,833 observations, 49 personal kills and 17 confirmed ability-use candidates. These are extractor counts. No ground-truth event precision or recall follows from these totals.
- [ ] Measure HUD accuracy, action precision and recall on annotated unseen recordings. Validate real player POV accuracy before drawing individual conclusions. The last full suite before the new work passed 154 tests in 11.23 s. The later user direction prioritized extraction and model evaluation over running the suite again.


- [x] Four-source checkpoint. Shanghai PRX–G2 contributed 59 usable rounds, Santiago NS–PRX 45, NRG–PRX 65 and Santiago Day 6 91. The two Day 6 series stay in one holdout. Verified 263 cached windows with 260 usable rounds, 2,753 rows and 18 roster agents across the four sources. Detected 73 personal kills, 32 deaths, 23 ability uses and six trades. These remain unannotated candidate events.
- [x] Recomputed evaluate_pov.py from the saved raw observations and matched evaluation.json exactly after ordering by the saved source list. Basic XGBoost 0.167177, full XGBoost 0.171142 and full logistic 0.176074. The separate three-variable logistic comparison scored 0.165450. Each Brier score weights rounds equally. The full XGBoost 5v5 subset scored 0.251250 across 75 rounds, versus 0.125937 on uneven teams across 176 rounds. Subsets overlap.
- [x] A sandbox temp-folder failure interrupted publication of the 169-round checkpoint. Published those excerpts with normal Windows temporary-directory access, then changed the watcher to render to a unique local MP4 and validate it before renaming. The 260-round submission published with standard workspace permissions. Reloaded the three saved models, checked 2,753 predictions per model, verified additive explanations on 534 replay instants and received HTTP 206 on all nine clips. Verified the live playlist reads attack Waylay with 100 HP at 1:17. Ruff and Node syntax checks passed. The watcher remains active for additional configured local MP4s.


- [x] Local Omen playback. Prepared seven visually checked intervals across five recordings in a separate player queue. HTTP 206 on all seven, 474 scored observations across six player-view clips, no predictions for the replay, and 17 likely uses. Verified displayed availability against the post-change charge for all 17 timestamps. Checked the additive explanations for all three models, Ruff and JavaScript syntax. No training or full test run.


## Tournament activity and remote review

- [x] Resumed the full-round worker at 37/263 using cached extraction. Confirmed progress past 70/263 with the 260-round model still serving during expansion.
- [x] Started the bounded 720p download queue. Linked the six tournament lineups to the three incoming broadcasts. Checked portrait, ability and reference-map availability. The map matcher found five valid reference times each for Corrode, Split and Abyss on the existing grand final using other tournament recordings as references.
- [x] Verified live progress, switched from 260 to 169 rounds and back, and confirmed video byte-range delivery. An isolated HTTP check accepted a note and returned it on a fresh request. It rejected blank and cross-origin writes. Ruff and Node syntax checks passed. Full pytest suite deferred per request.
- [ ] Verify all incoming footage clears the per-source checks and compare the new broadcast-excluded scores after the full pass. Confirm off-site access from the MacBook with the user's own Chrome Remote Desktop PIN.
- [x] Confirmed the first 6.68 GB MP4 finalized, five map references passed the landmark checks, santiago5 was registered and the next transfer started automatically. Source-level scoreboard and HUD coverage gates still apply.

## Player-visible enemy evidence

- [x] Checked tournament minimap leakage across camera switches, built an offline texture diagnostic and compared three silhouette transitions plus 12 separate stress frames. See docs/broadcast-visibility.md and docs/minimap-audit.md.
- [x] Compared a player POV minimap prototype on 355 samples. See docs/pov-sightings.md for detected and missed cases. No enemy positions or sightings were added to model inputs.
- [x] Bounded retry on a temporary Windows permission failure replacing an atomic progress file. Simulated transient and persistent errors and confirmed retry and eventual propagation. Preserved the current live checkpoint.
- [ ] Verify independent sighting labels before evaluating any new enemy input.

## Portable friend review

- [x] Packaged a single HTML app and ZIP with the 435-round checkpoint, two explicitly selected tournament examples and a browser-only reader for personal clips.
- [x] Node matched 474 saved Python XGBoost predictions within 0.000001. FFmpeg-decoded tests scored 46/58 samples for the planted example and 93/165 for the clock example. Confirmed both Omen casts, no overlapping estimate at the teleport and rejection of a blank frame. Browser file selection and replay produced 9.1 seconds of estimates on the 11.5-second Omen clip with three observed changes. Confirmed both tournament examples and event seeking. Ruff and JavaScript syntax checks passed. No full pytest run.
- [ ] Validate player HUD coverage and predictions on independent recordings and additional browsers. Rebuild the portable file for newer checkpoints.

## Live tournament playback

- [x] Recover from missing AAC packets. Verified video-only playback in the open tab, then audio and live estimates after reconnecting. Checked 360 H.264 packets across three fragments with unchanged start time.

- [x] Connected the requested Red Bull broadcast to a loopback player and the 543-round checkpoint. Verified advancing video, non-silent AAC, Go live and live HUD readings on Lotus at 7–1. Verified a replay yielded no estimate. Fixed skipped fragments when a burst contained more than four segments. Ruff and Node syntax passed.
- [ ] Validate on additional broadcast layouts and measure detection accuracy and end-to-end latency independently.

## Continuous personal review

- [x] Stopped the window recorder, preserved the 654-second match and prepared 18 Medal videos. The saved 543-round checkpoint produced 657 Swiftplay estimates and 2,561 Medal estimates. Verified six round chapters, both sides, continuous playback and range responses for all 19 files.
- [x] Compared the first estimate at 1:30 on each of six round clocks with observed scores. Brier 0.279 vs 0.250 for a constant half. This is a single-match diagnostic.
- [ ] Validate on independently annotated personal matches. Automate the remaining source setup, handle missed starts and overtime, and verify ability recall and team assignment across HUD configurations.

## GRID Open Access feasibility

- [x] Read-only probe of series 2881142. Confirmed 30 player-map positions, 123 ability records and 630 player-round health and armor readings. All 63 rounds contained only a freeze-time subsegment. No historical position timeline verified. The documented file-list host returned HTTP 403 for this series.
- [ ] Verify event-history entitlement and permitted ML usage before training. Keep final round state out of earlier predictions.
