# Static InfoGeo research demo

The GitHub Pages site in `docs/` needs no backend, API keys, CDN libraries or model download. All interactions replay published evidence. Original ICML figure artwork is retained.

## Rebuild assets and film

```bash
python -m pip install -r tools/demo/requirements.txt
python tools/demo/prepare_assets.py
python tools/demo/render_film.py
python tools/demo/check_site.py
node tools/demo/serve.mjs 4174
```

On Windows, use `py -3` in place of `python`. The movie renderer defaults to Arial in `C:/Windows/Fonts`; elsewhere set `INFOGEO_FONT_REGULAR` and `INFOGEO_FONT_BOLD` to font file paths. `imageio-ffmpeg` supplies FFmpeg. The ignored `.demo-work/` directory caches the pinned arXiv HTML/source archive and rendered check frames. It does not contain model weights or private data.

`prepare_assets.py` preserves original figures, makes lossless crops, extracts Tables 1/3/9/10 and reads the two committed evaluation logs. Six Fog + rain crops use the committed `weather-display.png`, whose red annotation strokes have been locally retouched. All other figure pixels are unchanged. `render_film.py` makes a 60-second silent MP4 with captions. `check_site.py` verifies asset paths, original hashes/crops, the exact retouch boundary, numeric evidence, CSV and video metadata. See `IMAGE_EDITS.md` for the edit prompt and `apply_weather_edit.ps1` for the narrow-band composition step.

## Contents

- Original motivation, framework, concept reasoner and inference figures, with full-resolution links.
- Three concept scenes, clear/weather query toggles, original feature PCA and affinity panels.
- Three weather comparisons with synchronized drag/keyboard reveal sliders.
- Four retrieval cases at two altitudes, including persistent errors.
- Four published experiment groups, metric selectors, exact tables and a 147-row CSV.
- Separate released checkpoint records, installation/evaluation recipes and citation copy buttons.

Source details and transformations: [`docs/assets/SOURCES.md`](../../docs/assets/SOURCES.md). Exact image boxes and hashes: [`provenance.json`](../../docs/assets/provenance.json).

## Publish

GitHub Pages serves `main:/docs`. Keep `.nojekyll` committed. Commit generated assets with the source changes. Preview locally, verify desktop/mobile interactions, then push. Existing model code and experiment launchers are independent of this static site.
