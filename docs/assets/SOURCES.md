# InfoGeo demo sources

The demo presents the authors' original ICML figures and published results. It is an interactive evidence viewer, not an online model inference service. Model weights and evaluation recipes are linked separately.

Pinned paper: [arXiv:2605.07099v5](https://arxiv.org/html/2605.07099v5). Original assets come from the [v5 source archive](https://arxiv.org/src/2605.07099v5). File hashes and exact crop coordinates are in [provenance.json](provenance.json).

## Artwork and interactions

| Demo | Original source | Transformation |
| --- | --- | --- |
| Motivation | Figure 1, `imgs/test.png` | Original PNG; lossless WebP display copy |
| Framework | Figure 2, `imgs/overall.png` | Original PNG; lossless WebP display copy |
| Concept reasoner | Figure 3, `imgs/cvvr.png` | Original PNG; lossless WebP display copy |
| Object concepts | Figure 4, `imgs/ocl.png` | Pixel-exact crops; switch clear/weather query and affinity images |
| Inference variants | Figure 9, `imgs/inference.png` | Original PNG; lossless WebP display copy |
| Weather comparison | Figure 12, `imgs/dino_weather.png` | Six Fog + rain display crops have red annotation outlines retouched; other crops are pixel-exact |
| Retrieval cases | Figure 13, `imgs/retrieval.png` | Pixel-exact crops; switch location and altitude |

The paper's original figures, including the framework and motivation artwork, are retained unchanged. The six red rectangle outlines in the Fog + rain website display are removed with a built-in imagegen edit, restricted by exact compositing to 12,990 pixels in narrow outline bands (0.73% of Figure 12). Outside those bands every pixel is identical to the original. Pixels hidden by the red strokes are reconstructed for presentation, not recovered model measurements. The blue/purple outlines in other weather rows are unchanged. The unedited `weather.png` remains accessible beside the comparison. See `tools/demo/IMAGE_EDITS.md` for the prompt and `provenance.json` for the precise boundaries and hash.

No generated replacement framework, motivation artwork, semantic masks, affinity values or retrieval scores are included. PCA colors are not calibrated confidence or semantic classes. Location 1–4 are the paper's case identifiers, not released dataset IDs.

Figure 13 shows four failures at 150 m. At 300 m, locations 1 and 2 are correct; locations 3 and 4 remain incorrect. These selected examples do not estimate dataset accuracy. Explanations follow [Appendix D.3](https://arxiv.org/html/2605.07099v5#A4.SS3).

## Measurements

The result explorer and [CSV](results.csv) preserve 147 reported R@1/AP pairs from Tables 1, 3, 9 and 10. InfoGeo is the full model; InfoGeo* includes relational distillation. Table 1 SUES entries and Table 3 weather entries are reported altitude averages. Tables 9 and 10 contain individual altitude results. Each table's values are retained as published. Some main-table values do not equal averages recomputed from the appendix: for example, Table 1 gives InfoGeo University→SUES R@1 as 93.38%, whereas averaging the four Table 9 entries gives 94.365%. The demo does not reconcile or silently correct those source differences. All website comparison bars use a 0–100% axis. Improvements in the website are computed in percentage points from the strongest non-InfoGeo baseline in the selected column.

The checkpoint records are read separately from `results/dense_to_sues150/eval.log` and `results/university_to_sues150/eval.log`. They are not new runs and are not substituted into the paper tables. Their source hashes are stored in `../data.js`.

## Overview video

`infogeo-overview.mp4` is a 60-second, 1280×720, 24 fps silent montage rendered from these images and reported values, including the same red-outline-retouched Fog + rain display copies. It has six English caption chapters in `overview.vtt`. The weather chapter identifies the retouch. The final chart animates bar length to its reported value; it does not simulate training or inference. The poster juxtaposes published panels to introduce the method; it is not a new retrieval result.

## University identity

`cuhk-shenzhen.png` is the [original bilingual university logo](https://www.cuhk.edu.cn/sites/default/files/zh-hans_logo.png) from the [CUHK-Shenzhen homepage](https://www.cuhk.edu.cn/en). The crest and names are displayed together in their original proportions.

## Conference identity

`ICML-logo.svg` is the unmodified official logo served by [ICML](https://icml.cc/static/core/img/ICML-logo.svg) and displayed on the [2026 conference site](https://icml.cc/Conferences/2026). The adjacent year is webpage text, not a modification of the logo. The mark belongs to its respective owner.

## Rebuild

See [`tools/demo/README.md`](https://github.com/HRT00/Official_InfoGeo/blob/main/tools/demo/README.md). Paper assets remain attributable to the authors and their original sources. Repository licensing does not grant new rights to the underlying benchmark imagery.
