# Weather annotation removal · 2026-12-13

Tool: built-in imagegen (not the fallback CLI). Input: the original `docs/assets/weather.png`. Final saved display asset: `docs/assets/weather-display.png`; six Fog + rain WebP crops and the overview video consume it. The original is retained unchanged.

Final prompt:

> Edit target: the provided scientific figure. Remove ONLY the six thin RED rectangular annotation outlines in the TOP row (Fog Rain), one rectangle in each of six panels. Reconstruct the very thin pixels underneath each red line from its immediate surrounding image. Preserve absolutely everything outside these six line outlines: exact 3-row 6-column layout, image placement, all photographs, all pixelated PCA cell colors and boundaries, all text, all blue/purple outlines in lower rows, white gutters, dimensions and aspect ratio. No smoothing, no enhancing, no new objects, no recoloring, no restyling. This is precision removal of overlaid red rectangle strokes, not a regeneration of the research visualization. Output should register exactly to the supplied figure.

The generated output was registered to the original dimensions, then composited **only** into six five-pixel-wide rectangular outline bands using `apply_weather_edit.ps1`. All generated pixels elsewhere were discarded. `check_site.py` checks that no pixels outside those bands changed. The covered pixels are reconstructed presentation content, not exact recovered empirical values. Do not use the retouched bands as quantitative model output. The website links the original Figure 12 and identifies the display retouch.
