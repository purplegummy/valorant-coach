# Valorant Coach

## Monitor tournament training on this PC

Open [Activity](http://127.0.0.1:8770/?activity). The download queue, disk space, full-round extraction and published model are separate. Select **Review** to load a checkpoint. Choose **Notes** beside a broadcast, or open **VOD notes** over the replay. Typing starts a note for that broadcast. When it matches the current clip, the note includes the current round, VOD time, checkpoint and selected model. Press **Save note**. Notes persist in `data/review-notes.sqlite` and are excluded from training.

From a MacBook, use [Chrome Remote Desktop](https://remotedesktop.google.com/access) with the same Google account, choose the online Windows PC and enter your private PIN. Open the dashboard inside that Windows session. The server listens on Windows loopback only. Keep the PC awake, online and signed in. A restart or sign-out stops the jobs.

In this prepared workspace, restart only stopped jobs from separate PowerShell windows in `Z:\valorant-coach`. The optional downloader requires yt-dlp (here in `data/tools/yt`), network access and permission to download the selected VODs.

```powershell
.\.venv\Scripts\python.exe -u review.py --actions
.\.venv\Scripts\python.exe -u watch_training.py
.\.venv\Scripts\python.exe -u stage_broadcasts.py --watch
.\.venv\Scripts\python.exe -u download_queue.py --count 3
```

The current queue selects the three configured Santiago broadcasts from March 8–10. Downloads are sequential, capped at 9 GiB per recording with a 35 GiB reserve. The staging worker waits up to 12 hours, checks sampled live HUD frames against previously verified minimap layouts, and appends accepted sources to `fixtures/tournaments.json`. Use this batch setup only when each map occurs once in a recording. A failed check holds that source for review. Each map's roster and source link are in `fixtures/santiago-batch.json`.

Once the full-round pass is enabled, the watcher reuses per-round caches after interruption and continues full XGBoost from the saved model. The first expansion adds five trees and later batches add one. Basic XGBoost and logistic regression stay frozen for comparison. The training worker publishes only after the coverage and evaluation steps. The progress bar counts scanned rounds including those with no usable samples. The number of rounds in the model can differ.

Local offline analysis of permitted recordings. No footage or trained models ship with the package. The current experiment uses only confirmed professional tournament broadcasts for expert results. Historical unverified recordings can still supply calibration pixels. The earlier review modes below describe development experiments. Their old pro2 matches no longer qualify.

## Player-perspective win estimates

Open [Roundview](http://127.0.0.1:8770/). From this prepared workspace, restart with `.\.venv\Scripts\python.exe review.py --actions`. The inspection excerpts include [Waylay on Abyss](http://127.0.0.1:8770/?t=6.81) and [Vyse on Corrode](http://127.0.0.1:8770/?round=nsprx-Corrode-3&t=14.9). Use Frame data to inspect the visual readings, model inputs and JSON export. The header switches checkpoints without rewinding. Older checkpoints marked old HUD used incomplete ability extraction. The default XGBoost display, basic XGBoost and logistic regression predictions each exclude the entire replay broadcast from fitting. The model estimates the observed player's **team** win probability. Roundview follows Attack by default. Both percentages derive from one probability and add to 100. A camera switch changes the available information. Gaps show which inputs are missing. Click a change or an event to pause there. Drag the seek bar, press F or click the corners to toggle fullscreen. Use the window icon and drag handle to float the video.

Run these from the repository root in PowerShell. Model fitting is a separate, explicitly requested offline experiment requiring the optional training extra. The review server alone needs no training packages. Install FFmpeg and ffprobe on PATH for rendering and decoding.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,training]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

### Local POV review

Open [the Omen queue](http://127.0.0.1:8771/?round=mine2-Abyss-7&t=4.92). To regenerate and serve this queue from the registered library and saved models, use the following commands.

```powershell
.\.venv\Scripts\python.exe review.py --pov --prepare
.\.venv\Scripts\python.exe review.py --pov
```

The intervals, side and starting scores in `fixtures/pov-review.json` were checked manually. Each window should contain one continuous player view in one round. Keep edited transitions out of the window. Specify another file with `--manifest` when preparing. The standard player HUD reader measures ability changes, phase, resources and alive counts. It does not read spectator enemy positions. Replays show ability evidence only. Full XGBoost is the default. Basic XGBoost uses side, player advantage and plant status. The continuation worker rescores these personal clips after each new checkpoint.

### Continuous local updates

Start these in separate PowerShell windows at the repository root. Reuse an already running server or watcher. The watcher sets a writer lock. Do not start the manual extraction or fitting commands while it runs.

```powershell
.\.venv\Scripts\python.exe watch_training.py
```

```powershell
.\.venv\Scripts\python.exe review.py --actions
```

Open [Abyss round 3 at 1.5 seconds](http://127.0.0.1:8770/?round=nsprx-Abyss-3&t=1.5). The page checks the progress and playlist every 12 seconds. Use the checkpoint selector to compare snapshots and the model selector to compare estimates for the same replay. Stop either process with Ctrl+C. For one pass through finalized files use `watch_training.py --once`. The watcher never fetches videos or schedules new downloads.

Add a permitted broadcast to `fixtures/tournaments.json` with a unique source ID and URL, a local MP4, its HUD profile, map reference timestamps, and a roster file keyed by source and map. See `fixtures/santiago-rosters.json`. Use `interval_ms` for a single series within a longer stream, expressed as [start inclusive, end exclusive] on the original timeline. Use a distinct copy path with `prepare_copy` to generate a 1 Hz analysis copy. Keep at least 12 GiB available before copy generation. Complete the MP4 by rename and remove the download's .part marker only when finished. The source must be unchanged across two polls in watch mode. A broadcast with missing inputs stays queued or blocked while the previous player remains available.

Inspect `data/roundview-player/progress.json` and the files under `data/real.sqlite.pov`. The watcher saves per-source coverage, training examples, the model comparison, and held-out calibration bins. After training, the player keeps curated clips and selects an action excerpt from each new broadcast where possible. Excerpt selection never enters model fitting. Run `.\.venv\Scripts\python.exe evaluate_pov.py` to independently recompute the saved scores when processing is idle.

### Manual commands

With the current registered library you can run the steps independently. The action command refuses to overwrite an existing file. Times are source milliseconds. Each dense review window in the training experiment covers up to eight seconds per round. Use `actions` with a longer interval to inspect a complete round. `fixtures/action-review.json` lists additional manually chosen inspection windows.

```powershell
.\.venv\Scripts\coach.exe --db data/real.sqlite actions prxg2 957000 973000 --config fixtures/action-hud.json --areas fixtures/areas.json --output data/plant-review.json
.\.venv\Scripts\coach.exe --db data/real.sqlite extract-rounds --workers 4
.\.venv\Scripts\coach.exe --db data/real.sqlite check-features
.\.venv\Scripts\coach.exe --db data/real.sqlite train-rounds
.\.venv\Scripts\python.exe evaluate_pov.py
.\.venv\Scripts\python.exe review.py --actions --prepare
.\.venv\Scripts\python.exe review.py --actions
```

Alternatively `.\.venv\Scripts\coach.exe --db data/real.sqlite train-rounds --watch` processes local manifest entries as they finish downloading and fits on each newly available set with at least two usable broadcasts. Finalize each MP4 by rename after download. A matching .part postpones scanning. This command never downloads media. Run only one writer. The ordinary `wins fixtures/tournaments.json --watch` produces only the earlier frequency table and score observations. The training command requires all expected action windows in its selected sources and coverage of every declared agent slot. Run `check-features` to inspect missing slots and usable rows. For a smaller balanced comparison after extraction, pass `--max-rounds 40` to `train-rounds`. Rebuild the review queue with `--prepare` after training. Existing examples are kept when they remain available. Restart the server if video keys change.

### Rebuild the visual sources in a fresh workspace

The manifest expects the permitted, full-length 16:9 [Shanghai](https://www.youtube.com/watch?v=z_aPp2s4d_o) and [Santiago](https://www.youtube.com/watch?v=PrISVQoOv6E) MP4s with the original timelines under data/pro. Their video files are required. Do not repeat registration or calibration on the prepared database. For identical health and armor glyphs and the Lotus reference, first register the local calibration recordings silver and pro2 described below, create the Lotus reference, and run `coach --db data/real.sqlite calibrate-digits fixtures/hud-calibration.json`. Without them, a new map reference can still be created and the available digit bank is smaller. Area polygons are intentionally disabled when a map fingerprint differs.

```powershell
.\.venv\Scripts\coach.exe --db data/real.sqlite register prxg2 data/pro/z_aPp2s4d_o.mp4 "PRX vs G2" "User-provided broadcast link" --category expert --tournament "Champions Shanghai Group Stage" --url "https://www.youtube.com/watch?v=z_aPp2s4d_o"
.\.venv\Scripts\coach.exe --db data/real.sqlite calibrate-broadcast prxg2 fixtures/shanghai-hud.json
ffmpeg -nostdin -loglevel error -n -i data/pro/z_aPp2s4d_o.mp4 -an -vf fps=5 -c:v libx264 -threads 4 -preset veryfast -crf 19 -g 10 -bf 0 data/prx-analysis.mp4
ffmpeg -nostdin -loglevel error -n -i data/pro/PrISVQoOv6E.mp4 -an -vf fps=1 -c:v libx264 -threads 4 -preset veryfast -crf 17 -g 5 -bf 0 data/santiago-analysis.mp4
.\.venv\Scripts\coach.exe --db data/real.sqlite calibrate-roster
.\.venv\Scripts\coach.exe --db data/real.sqlite wins fixtures/tournaments.json
```

Adding a recording requires an appropriate broadcast profile, map anchors and a five-per-side lineup per map in `fixtures/rosters.json`. Update `fixtures/tournaments.json`, `fixtures/observer-portraits.json` and the recording layout in `fixtures/action-hud.json`. For the supplied Santiago playoffs, the source-specific roster lives in `fixtures/santiago-rosters.json`. Day 6 contains NS–NRG on Bind and Abyss plus PRX–G2 on Haven, Breeze and Corrode. The full MP4 goes under `data/pro/pFzVJ90iDDM.mp4`. NRG–PRX uses `data/pro/1p1jaU85omE.mp4`. Use the full source timelines with the supplied anchors. A separate optional online import ` .\.venv\Scripts\python.exe -m valorant_coach.agent_catalog` refreshes local icon references from the reviewed list in `fixtures/agents.json`. Local footage takes precedence. The list and `fixtures/ability-profiles.json` must be extended when new agents debut. Rerun roster calibration and ingestion before extraction if references changed.

Proxy size varies with duration, frame rate and codec. Reuse cached .samples.json files after removing proxies. For sensitive storage budgets omit each copy key from a separate manifest and scan the original more slowly. Different codecs and frame timing can change the usable observations. Source-specific calibration must match the recording. The optional Changsha HUD example refers to the local excerpt starting near 15030 seconds, not the full YouTube video. That short sample supplied no model labels.

The cache next to real.sqlite separates score reads (.rounds), original-timeline snapshots (.actions) and predictions (.pov). Model files are model.json for NumPy logistic inference, xgboost.json for the full feature set and basic-xgboost.json for the three-input comparison. They use all eligible rounds in a checkpoint. Only held-out predictions are displayed. See [design decisions](docs/decisions.md) and [measurement limits](docs/assumptions.md) before interpreting any result.

## Historical retrieval workflows

The following sections preserve the original commands and observations for reproducibility. Earlier queue counts and links predate tournament-only filtering. Use the new player above for predictions. Rebuild legacy comparison queues with eligible references before use.

## Close matches across the whole clip

[Open the close-match player](http://127.0.0.1:8768/). To restart the prepared queue, run `.\.venv\Scripts\python.exe review.py --continuous` from the repository root. Refresh after rebuilding. **Close matches** defaults to conservative situation comparisons. **Location only** shows nearby scenes excluded from that group and explains why. No events or action labels are required. If all candidates fail the checks, the default queue is empty.

To reproduce from the registered, map-calibrated library with pro2 already indexed, run the following in PowerShell. The two side references are specific to these recordings. The existing workspace has already been prepared.

```powershell
.\.venv\Scripts\coach.exe --db data/real.sqlite index silver --step-ms 1000
.\.venv\Scripts\coach.exe --db data/real.sqlite calibrate-sides silver 54000 140000
.\.venv\Scripts\coach.exe --db data/real.sqlite calibrate-sides pro2 1113000 1515000
.\.venv\Scripts\coach.exe --db data/real.sqlite continuous silver
.\.venv\Scripts\python.exe review.py --continuous --prepare
```

In Streamlit choose **Close matches** and **Compare whole clip**. For new recordings, register and calibrate the map, build both periodic indexes, then supply a clear playing timestamp in ms on attack followed by one on defense for each video. Both sides must be present, with a fixed minimap that flips 180° on the side switch. Rotating maps and fixed north-up maps are unsupported for this mode. Each new calibration replaces the previous side references for that recording. If available, a current event scan provides recent context.

The player uses Silver as its demo source. Its 197 usable indexed moments and the pro VOD's 539 yielded one default pair at 00:53 and two location-only examples. Positions, facing, side and contact cues are estimates. Angles run clockwise from right in the reference image. Scores exclude later footage. They cannot establish that the same fight will happen. See [the scoring and abstention rules](docs/decisions.md).

## Review decision opportunities

Open [the event player](http://127.0.0.1:8767/) locally. To restart it from PowerShell, run

```powershell
Set-Location Z:\valorant-coach
.\.venv\Scripts\python.exe review.py --events
```

Use **All events** to filter by teammate death, enemy death or spike planted. Next switches both videos. Press M to pause at the first sampled HUD change. Expand **Map & HUD estimates** for the earlier state, exact timestamps, prior triggers and scoring details. Clips are centered on each estimated event, usually two seconds on either side. The first pair is shorter because the event occurs near the start of the recording.

The prepared Silver queue has 29 pairs, including 9 estimated teammate deaths, 19 enemy deaths and one plant. It chooses the top same-trigger match for each searchable event with an eligible pro result. There are 25, 38 and 7 respective pro candidates in the supplied Lotus VOD. A top result can still be weak. Silver is an edited montage with unchecked POV. Some events may be missed or reflect editing, spectator footage or HUD changes. Only pro2 has a calibrated POV filter in this comparison. No independently labeled accuracy measurement is available.

For a different registered Omen recording, open Streamlit as below and select **Decision opportunities**. Run **Scan this recording** for each expert and query source. Pick an event and select **Find matching events** for up to five ranked results. Configure masks and HUD references under Visual search before scanning. The browser queue in review.py uses the registered `silver` source. The times and matches come from the index.

### Rebuild or inspect the prepared events

The commands below assume the local library is registered. Rebuilding is unnecessary for this workspace. Scanning decodes the entire MP4. Repeat after changing source settings, calibration or extraction code. Each scan replaces only the generated event index for that video. Events without usable earlier views remain listed as unsearchable.

```powershell
.\.venv\Scripts\coach.exe --db data/real.sqlite scan pro2
.\.venv\Scripts\coach.exe --db data/real.sqlite scan silver
.\.venv\Scripts\coach.exe --db data/real.sqlite events silver
.\.venv\Scripts\coach.exe --db data/real.sqlite opportunity silver 125009
.\.venv\Scripts\python.exe review.py --events --prepare
```

Pass an exact `event_ms` from the list. The trigger filters the candidate pool. For ranking, `moment_ms` and match `at_ms` give the earlier visual cutoff, equal to the last unchanged sample. The score also considers prior detected events over up to five seconds. See [tracking rules and design rationale](docs/decisions.md).

## Compare the two rankings

The local proof of concept loops four pairs from the supplied Lotus Omen recordings. Start one or both commands in separate PowerShell terminals at the project root.

```powershell
.\.venv\Scripts\python.exe review.py --context
.\.venv\Scripts\python.exe review.py
```

Open [Scene + HUD](http://127.0.0.1:8766/) and [Scene only](http://127.0.0.1:8765/). Both use the same hardcoded Silver timestamps and descriptive queue titles in review.py. The pro timestamps come from retrieval. Each excerpt is four seconds long. Next or the arrow keys change both clips together. Space pauses, M jumps to the comparison moment, Q opens the queue, and ? shows shortcuts. Click a speaker to enable audio for one side. The first load starts muted. Expand **Map & HUD estimates** for marker evidence and the points breakdown in the new player.

This player uses the prepared local library below. It requires FFmpeg for preparation. The first launch prepares a missing queue. After changing the index or scoring, rerun each command with `--prepare` appended, then refresh the page. Clips and manifests stay under ignored data/roundview and data/roundview-context. The original player can keep running during preparation of the second queue. For another clip or timestamp, use the Streamlit interface.

## Open the prepared workspace

```powershell
Set-Location Z:\valorant-coach
$env:COACH_DB = "data/real.sqlite"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Choose **Lotus Silver (user label) · silver**, keep **Visual search**, enter **84000** under Moment (ms), and click **Find similar views**. Inspect the two frames, use Play window, then open Visual evidence for per-component scores and original timestamps. Try 62000 and 4000 to see how results vary. For a position readout, try **62000** and click **Read positions** under the query or a result. The visual search works without saving a decision. Select **Annotated state** for SPEC.md's separate state-based search. The local real database has no human decision annotations yet.

## Fresh install

Use Python 3.11+ and run from this directory in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

## Synthetic demo

For a fresh checkout, run the following once. Outputs are create-only. Duplicate IDs or paths roll back the entire import. For another run choose fresh output names and use the same `coach --db data/another.sqlite` prefix on each database command.

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
coach demo data/demo.json
coach import data/demo.json
coach query query | ConvertFrom-Json | Select-Object synthetic,denominator,unknown_count,counts
coach export data/export.json
coach query query
```

The first `query` names the command and the second is a synthetic decision ID. The full JSON includes sources, timestamps and normalized contributions. Five of six candidates return, with four reviewed known actions and one unknown. Unknowns and unreviewed counts can overlap. A null contribution means missing data. A zero means observed disagreement. Same known map, side and zone are mandatory, using exact spelling. At least 7 of 13 weight units must be jointly known. No fallback widens the search. See SPEC.md for weights and scales. Scores describe shared observations, never optimal play.

Data stays in `data/coach.sqlite` by default. JSON exports include local paths, source metadata, outcomes and reviewer notes. Keep exports private. Media is referenced by path and never copied into SQLite.

## Playable test cards and UI

Install FFmpeg with libx264 and ffprobe on PATH for clips. No external service is used. Without ffprobe the adapter estimates duration from frame count and FPS. Without FFmpeg the metadata, frame and annotation workflows still work. Use short windows and constant-frame-rate MP4 for best timestamp alignment. Variable-rate recordings may seek approximately.

These optional commands create a separate database with 3-second synthetic moving shapes. Their motion has no relationship to the mock labels.

```powershell
coach demo data/playable.json --media-dir data/cards
coach --db data/playable.sqlite import data/playable.json
coach --db data/playable.sqlite frame synthetic-0 950 data/frames
coach --db data/playable.sqlite clip example-1 data/window.mp4
$env:COACH_DB = "data/playable.sqlite"
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the displayed localhost address. Select Mock 0 and query, then switch to Annotated state. Play a window or inspect a pre-action frame, then scroll to the five matches. Stop with Ctrl+C. The UI reads COACH_DB. Set it to `data/coach.sqlite` for the metadata demo or a fresh path for real data. Use the corresponding CLI `--db` path.

For your own permitted footage, use **Register local MP4** in the sidebar. Enter a local path, player, category (user for your POV, expert for professional sources), map, agent if known, permission/provenance and optional URL. CLI equivalent with placeholders to replace:

```powershell
coach --db data/real.sqlite register vod1 "C:\VODs\one.mp4" "Player name" "Permission details" --category expert --map Ascent --agent "Agent name"
```

Select the video, choose **New annotation**, and set start, decision and exclusive end in source milliseconds. Enter only pre-action observations. Use the same zone spelling throughout. Count the POV among allies. Enter the remaining round clock in seconds (0–100), keeping spike status separate. Leave unknowns blank. Leave Action unknown or save an observed label, optional round, in-window evidence timestamps, outcome and ambiguity notes. Mark Reviewed after human checking. Saving runs retrieval. Reopen the decision to correct it. Source URLs are metadata only.

## Visual search without action labels

The following commands assume the project environment is on PATH as in the synthetic demo. Use `--db data/real.sqlite` on the CLI even if COACH_DB is set. The UI reads that environment variable. Do not re-register videos already in that database.

```powershell
coach --db data/real.sqlite visual silver 84000
coach --db data/real.sqlite visual silver 84000 --scene-only
coach --db data/real.sqlite visual mine1 15000
coach --db data/real.sqlite visual mine2 20000 --same-video
```

Register additional MP4s in the sidebar or CLI. Set map and agent to match the footage. The initial map default is Ascent. Dropping files in data/pro or data/mine alone does not register them. Build the expert index once from the UI or use `coach --db data/real.sqlite index VIDEO_ID --step-ms 1000`. Index a query video only for within-source search or to configure its masks. Each build replaces derived rows for that video. Rebuild after changing the file or adding new decision bookmarks. Exported JSON contains metadata and annotations. Rebuild indexes after import.

The optional facecam rectangle is left, top, right, bottom as integer percentages of the entire frame. HUD calibration accepts three source timestamps in milliseconds. Pick visible own-agent ability icons, a spectator frame with the switch-player prompt, and a buy-phase banner. The first and third can share a frame. These are references for template matching. Without references, the mode is unchecked. Use `--clear-hud` or `--clear-facecam` on index to reset. See [algorithm notes, limitations and upgrades](docs/decisions.md).

### Rebuild the supplied library only if needed

These settings are specific to the five local files inspected in this session. Pick a fresh database path for a second copy. Do not reuse these HUD timestamps on different footage.

```powershell
coach --db data/real.sqlite register pro1 data/pro/OMENVOD1.mp4 "Pro POV (unverified)" "User-supplied OMENVOD1, map and agent inferred from footage" --category expert --map Split --agent Omen
coach --db data/real.sqlite register mine1 data/mine/OMEN.mp4 "User POV" "User-supplied OMEN replay, visible replay outlines, map and agent inferred" --category user --map Split --agent Omen
coach --db data/real.sqlite register pro2 data/pro/OMENVOD2.mp4 "Pro POV 2 (unverified)" "User-supplied OMENVOD2, map and agent inferred from footage" --category expert --map Lotus --agent Omen
coach --db data/real.sqlite register mine2 data/mine/OMEN2.mp4 "User POV 2" "User-supplied OMEN2, map inferred from Mid Library and Mid Catwalk" --category user --map Abyss --agent Omen
coach --db data/real.sqlite register silver data/mine/OMENLOTUSSILVER.mp4 "Lotus Silver (user label)" "User-supplied Lotus clip, rank not verified" --category user --map Lotus --agent Omen
coach --db data/real.sqlite index pro1 --step-ms 1000 --facecam 0 0 26 31 --hud-ms 150000 1050000 150000
coach --db data/real.sqlite calibrate-map pro2 17000 139000 390000 605000 857000
coach --db data/real.sqlite index pro2 --step-ms 2000 --facecam 0 43 24 71 --hud-ms 110000 420000 110000
coach --db data/real.sqlite index mine2 --step-ms 1000
coach --db data/real.sqlite index mine1 --replay --step-ms 2000
```

### Map calibration and context scoring

The prepared database already has a Lotus reference. On a fresh database, register a permitted source with a known alphanumeric map name. Before indexing, run `calibrate-map` with 3–15 distinct source times in ms showing a stationary, unobstructed full minimap at one zoom and orientation. The command refuses to overwrite an existing reference. It saves wall pixels, the source ID, sample times and a reference ID next to the database, for example `data/real.sqlite.lotus.json`. Rebuild each matching expert index after calibration. Registration and search share one algorithm for every map. Only Lotus has been checked with real calibration data. The current player-marker detector assumes Omen and standard 16:9 HUD placement.

The default Omen search on a calibrated map blends scene appearance and motion with available pre-action information. It compares the POV marker, one-to-one teammate positions, surviving players on both teams, planted icon or round clock, and weak enemy marker or repeated outline evidence. An unresolved ally has no assigned position. Missing query evidence is omitted. Missing evidence on a candidate contributes no points for that field. Compare scores within the same query and mode. The CLI returns `components`, `contributions` and `coverage`. See [the exact rules](docs/decisions.md). No calibrated reference means scene-only retrieval. The scene-only option keeps the same candidate filtering and disables the HUD score.

### Scene and HUD comparison on the prepared library

With the calibrated HUD extractor, 539 pro2 windows were retained. The following are development examples, with no independent accuracy evaluation.

| Silver moment | Scene only | Scene + HUD | Observed tradeoff |
| --- | --- | --- | --- |
| 01:24 | 00:17 | 14:01 | The original has stronger scene alignment. The new one has more similar alive counts. |
| 01:02 | 10:05 | 10:07 | Both show B Main, with different team layouts from the query. |
| 00:30 | 14:17 | 14:17 | Similar C Bend position, different round HUD. |
| 00:04 | 10:21 | 23:49 | The new match shows A Tree. Its round timer differs from the query's planted icon. |

### Original scene-only spot checks

The initial index retained 1,267 of 1,826 moments from pro1 and 596 of 1,011 from pro2. These are heuristic filter counts. See [verification log](TASKS.md). Inspect the corresponding [local excerpts](data/review/) and JSON outputs. For example, silver-84000-query.mp4 and silver-84000-result.mp4 each show about two seconds on either side of the moment. Only frames before the moment enter the search.

| Query | First result | What to check |
| --- | --- | --- |
| silver 84 s | pro2 17 s | Lotus arch and smoke, 78 aligned points |
| silver 62 s | pro2 605 s | B Main opening, 10 aligned points |
| silver 4 s | pro2 621 s | A Tree vs C Bend, false match with only 2 aligned points |
| mine1 15 s | pro1 889 s | Split A Site, 35 aligned points. Query has replay outlines |
| mine2 20 s | No eligible expert | Abyss is absent from the pro library. Within-video search is available |

Map labels were assigned from visible footage and callouts, cross-checked against [Split](https://valorantscout.com/valorant-callouts/split), [Lotus](https://www.kjcesports.com/guide/valorant-lotus-map-callouts-you-should-know/) and [Abyss](https://valorantscout.com/valorant-callouts/abyss). The system does not automatically read maps. User-supplied clips can contain edits, facecams, spectator periods and replay-only information.

## Read the HUD from pixels

Use **Read positions** with the query or any returned view. You can also select an expert video directly. The last of three pre-action frames is marked. Player counts and positions are experimental estimates and never become manual labels. The CLI returns JSON for any eligible moment and optionally saves an annotated PNG to a fresh path.

```powershell
coach --db data/real.sqlite positions silver 62000 --preview data/silver-62.png
coach --db data/real.sqlite positions pro2 17000 --preview data/pro-17.png
coach --db data/real.sqlite positions pro2 420000
```

The position reader expects an Omen POV at 16:9 with a standard HUD. Portraits estimate the number alive. Teammates exclude the POV player. The minimap and main scene are scanned independently. Pink indicates a possible own marker, cyan indicates teammate markers and white circles enclose nearby pairs. Red circles are possible enemy minimap markers. Orange boxes are possible enemy highlights in the main view. A detected group does not explain every unresolved position. Null means unavailable. An empty array means no candidates passed the filters.

Marker coordinates are pixels from the top-left of the minimap crop after scaling the frame to 1280×720. Scene boxes use full-frame pixels. With a reference, the additional normalized coordinates range from 0 to 1 with x increasing right and y down. Only compare points with the same reference ID. These are relative to the reference image, with no game-world distance units. Poor wall overlap or an ambiguous orientation prevents projection. The reader cannot see through overlays or determine a hidden player's actual position. Check **Replay with extra information** when indexing replay sources to suppress enemy map and outline estimates. Underlying video pixels still contain replay overlays. Uncalibrated POVs can include spectator frames. Enemy marker and outline cues are only weak positive evidence. Neither establishes direct visibility. The annotated state score remains independent of automatic estimates.

## Evaluation still needed

Collect five permitted full pro POVs with overlapping map and agent coverage, ideally from different players. The current two are on different maps. For an Ascent-only study, supply five Ascent POVs. Include player identity, source and permission, map, agent and HUD/overlay details. For the annotated baseline mark 30–50 windows across those videos. Record uncertainty in notes and ideally have a second person annotate independently. Decide the split first. Hold out complete VODs, keep players separate where possible, remove duplicate source copies, and tune only on development footage.

For annotated state retrieval, replace vod5 below with a held-out expert ID. Generate the union of the two result sets without showing ranks. Ask an independent reviewer to inspect the referenced windows and replace every null with JSON true or false. Keep IDs unchanged.

```powershell
coach --db data/real.sqlite evaluate --hold-out vod5 | Set-Content -Encoding utf8 data/judgments.json
coach --db data/real.sqlite evaluate --hold-out vod5 --judgments data/judgments.json
```

The baseline requires the same known map, side and zone and orders by ID. Relevance@5 is relevant results divided by five slots per held-out query, counting unfilled slots as misses. Inspect empty queries, sample size and shared players alongside it. This command evaluates **annotated state search only**. For visual search, separately blind and review the top five across held-out user clips. The supplied spot checks are development examples only. Action prediction is deferred. Future evaluation needs a confusion matrix, class precision/recall, abstentions and counts on independent manual labels.

Tested on Windows with Python 3.13.1, OpenCV headless 4.14.0.94, NumPy 2.5.5, Streamlit 1.68.0, pytest 9.2.0, Ruff 0.17.7 and FFmpeg/ffprobe N-118328-g504df09c34-20250121. Dependency installation may need internet. All runtime processing is local.

## Send Roundview to another player

Send only `data/share/Roundview.zip`. Extract and open `Roundview.html` in Chrome or Edge. Examples include Split round 1 and Abyss round 10 with saved tournament analysis. **Open your clip** accepts a browser-decodable video. Choose agent and side, select up to 90 seconds of uninterrupted live first-person play and click **Analyze clip**. Use standard 16:9 HUD at 720p or higher. H.264 MP4 is recommended. No server, account or remote upload is required. Switching files or closing the page discards the analysis.

The browser samples five frames per second. It estimates alive counts, the clock or spike phase, health, armor and supported charge changes. Personal uploads have no kill attribution, map tracking or reliable enemy sightings. Omit spectator, replay, buy and death screens yourself. The bundled model is frozen at export and has no independent accuracy estimate for personal recordings.

To rebuild from the currently published expanded tournament checkpoint in this prepared workspace, run the following commands from PowerShell. Python requires the installed project, local calibration files and FFmpeg. The two optional verification commands require Node, FFmpeg and the separate local POV review queue.

```powershell
.\.venv\Scripts\python.exe build_share.py
node tools/check_portable.cjs
node tools/check_portable.cjs --clock
```

## Watch complete personal recordings

Open [My recordings](http://127.0.0.1:8775/) on the capture PC. The player opens at the first detected round. Start returns to the beginning. Use the chapter buttons or click the chart to seek. Next switches recordings. The chart stays on your team after halftime. Unscored footage remains playable. Browser copies in this batch are video only.

To restart the viewer from the prepared workspace in PowerShell, run

```powershell
$env:PYTHONPATH="$PWD\src"
.\.venv\Scripts\python.exe session_review.py data/ranked/manifest.json
```

To recompute the readings, use the same command with `--prepare` and refresh the page after completion. This reads the original files in the local manifest, calibration and current expanded checkpoint. It never trains. The viewer serves only listed browser copies named after each recording ID, the session data and frontend assets. The manifest, recordings and results stay under ignored local data or the original Medal directory.

The local manifest supplies ID, title, input path, agent, map or unknown, starting side, and a clear own HUD frame time in milliseconds. The first video supplies spectator and buy reference times. A single-round excerpt needs its score. For an uninterrupted match, set `half` to the regulation side-swap round count instead. The scanner uses two agreeing high-clock score readings and expects consecutive score increments. A missing early clock, cuts or overtime may prevent correct chapter or side detection. The recorder uses optional windows-capture 2.0.1 and FFmpeg NVENC. It captures only the specified Valorant window at 720p24 without audio. Minimizing can blank or freeze frames.

## Watch the requested live tournament feed

Open [Roundview Live](http://127.0.0.1:8774/) in a desktop Chromium browser. Go live jumps near the newest analyzed fragment. The playback offset is measured from the local buffer. YouTube and analysis add further delay. The player offers audio, pause and fullscreen. A timer with ≈ bridges up to 1.2 seconds of missing clock readings on the same scoreboard. Estimates, events and portraits are heuristic. A blank number means the required HUD evidence was unavailable.

If the broadcast stops sending audio, the player can switch to **Video only** and keep showing synchronized analysis. **Go live** retries audio from the current capture. If the capture itself has lost the audio track, restart just the capture in its terminal to reconnect to YouTube.

The following commands are for restarting stopped processes in separate PowerShell windows at the repository root. They use the existing local yt-dlp, FFmpeg/ffprobe, calibration data and published XGBoost checkpoint. Only run one capture and one viewer.
 
```powershell
.\.venv\Scripts\python.exe live_capture.py BoxO-giXsSg
.\.venv\Scripts\python.exe live_review.py
```

The header and YouTube link refer to SEN vs G2 at Red Bull Home Ground. Playback requires the linked video to still be broadcasting a supported 720p stream. Capture keeps a rolling queue of about 40 segments, stops after up to six hours or at broadcast end, and checks for 2 GiB of free space. Closing the tab alone leaves the local worker running. No live frames are added to training.
