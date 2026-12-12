# Demo validation · 2026-12-13

- `python tools/demo/check_site.py`: passed local links/IDs, original figure hashes, all 66 lossless pixel crops, all 147 result pairs against the archived paper, eight case records, two log hashes, video duration/resolution and six caption chapters.
- `node --check docs/app.js` and `node --check docs/data.js`: passed.
- `git diff --check`: passed.
- Browser preview at 1280 px: no missing images or console errors; concept scene/weather toggles, method figure switching, weather reveal at 0/100% and keyboard increments, correct/incorrect retrieval transitions, recipe selection and clipboard copy verified.
- All 30 experiment/condition/metric combinations rendered descending bars with matching table row counts and values in the 0–100 range. Both InfoGeo variants remain individually identified.
- Video metadata reports 60 seconds; chapter seek/play/pause and English captions were verified in the browser. Framework and results frames were visually inspected.
- Responsive preview at 390×844: no page-level horizontal overflow; concept selector, cards and exact tables remain usable. The scene selector was widened to prevent clipped labels. Temporary viewport overrides were reset.

The demo replays published evidence and does not run a model benchmark. Published main-table/appendix differences are documented in `docs/assets/SOURCES.md`. Model code, weights and training behavior were not changed.
