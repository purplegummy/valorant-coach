# Valorant Coach — MVP specification

## Goal
Test whether a player's offline POV decision can be matched to comparable professional decisions and reviewed with source clips. The initial hypothesis is retrieval usefulness, not optimal play prediction. Start with Ascent, one agent if enough footage exists, and five permitted professional POV VODs when supplied. No real VODs are currently available to this specification.

## User flow
1. Register local MP4 files with player/source metadata; extract timestamped frames and playable clips.
2. Annotate a decision window and pre-action game state; optionally accept or correct experimental action suggestions.
3. Save expert examples and query with a user clip plus its annotated state.
4. See up to five comparable expert clips, similarity breakdown, observed actions, sample size and limitations. Display source and timestamp for every match; allow seeking in original video or playing a local clip.

## Architecture
Single local modular monolith; domain and application logic separate from infrastructure and presentation. Reference: AGENTS.md, textbook chapters 6–7. Proposed structure (do not create empty abstractions):
```
pyproject.toml
README.md
AGENTS.md
SPEC.md
TASKS.md
src/valorant_coach/
  domain.py          # validated records, enums, invariants
  similarity.py      # pure scoring and ranking
  actions.py         # pure temporal feature classification
  service.py         # use cases and repository contract
  storage.py         # SQLite implementation
  video.py           # OpenCV/FFmpeg adapters
  cli.py             # reproducible commands
app.py               # thin Streamlit review UI
tests/
docs/decisions.md
data/                # ignored local media and database
fixtures/            # small synthetic examples only
```
UI/CLI call service; service uses domain, pure algorithms and injected storage/video boundaries. Infrastructure implements those boundaries; domain never imports infrastructure or UI. Use SQLite via standard library, OpenCV for decoding and optional motion features, FFmpeg/ffprobe for clip handling if available, Streamlit for review. No vector DB or LLM required. Document dependency versions actually tested.

## Data contract
Use stable identifiers and schema version; store times in integer milliseconds relative to source video. Video: id, local path, source URL optional, player, expert/user/synthetic category, map, agent, duration, provenance. Decision: id, video_id, start_ms, decision_ms, end_ms, round optional, state, action, label_origin (manual/heuristic/synthetic), reviewer status, evidence timestamps, optional outcome. Require 0 <= start <= decision < end <= duration; validate enums and ranges. State: map, side, zone, agent, weapon class, allies_alive, enemies_alive, round_time_s, spike status, visible threat, cover context; unknown values null. State must represent information available before action; no outcome or future observation in similarity. Store outcomes separately. Use typed records and JSON export/import; SQLite foreign keys and transactions. Never mix synthetic examples with real results by default.

## Action vocabulary and baseline
Primary mutually exclusive labels: jiggle_peek (brief exposure then retreat behind same cover), wide_swing (substantial outward movement past cover with committed exposure), hold_angle (little translation while watching an angle), other, unknown. These are operational labels, not inferred intent. Provide manual annotation and correction first. Then add experimental motion features: sampled timestamps, robust optical flow, horizontal direction reversal, duration, motion magnitude; reject cuts, HUD regions and low-quality tracks. Camera rotation and player translation are confounded in POV; use cover cues/manual confirmation when possible. No claim that optical flow alone identifies a peek. Put provisional thresholds in config and document how calibrated. If evidence insufficient, abstain. Never label a detected reversal a jiggle with certainty. Export review queue and predictions; retain manual label separately.

## Similarity baseline
Hard filter same known map and side; require same known zone for initial baseline. Exclude query clip, overlapping intervals from same video, and synthetic/real cross-matches. Compare known fields only: agent 1, weapon class 1, allies_alive 2, enemies_alive 2, round_time_s 1, spike status 2, visible threat 2, cover context 2. Categorical exact match; alive counts similarity max(0,1-abs(a-b)/4); time max(0,1-abs(a-b)/60). Weighted mean over jointly observed fields, multiplied by observed-weight/total-weight coverage; require at least 50% coverage. Return per-field contributions, coverage, and deterministic ranking (score descending, id ascending). Report no matches rather than quietly relax filters. Weights are unvalidated starting assumptions, not probabilities. Action and outcome never enter score. Aggregate action counts over returned reviewed known labels only; display denominator and unknown count. No causal claims or optimal-action assertions.

## Evaluation
Use synthetic fixtures for functional correctness only. When real videos arrive, manually label 30–50 decisions across five videos; record ambiguity and ideally second reviewer agreement. Split by source VOD (and player when possible), tune only on development set, report held-out confusion matrix, per-class precision/recall, abstention rate and sample sizes; report retrieval relevance@5 using independent human relevance labels and compare same-zone baseline. Avoid leakage from overlapping clips. No preset real-world accuracy target until data is inspected. User-facing coaching is descriptive and evidence-linked, not a skill score.

## Definition of MVP
A fresh environment can install, run tests, generate labeled synthetic fixtures, import them, annotate a local clip, retrieve matching expert examples and inspect evidence. A missing real dataset must be prominently disclosed. Automatic action suggestions may abstain; manual workflow must work. No authentication, live coaching, automatic full-match understanding, custom ML, polished frontend, monetization, or large-scale deployment.
