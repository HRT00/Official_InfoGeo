# InfoGeo project page

A buildless, responsive academic project page inspired by OpenEmbed, with original InfoGeo artwork and content.

## Preview locally

From the repository root, serve the docs directory using any static HTTP server. For example:

```bash
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. No package installation or build is required.

## Publish with GitHub Pages

After merging these files to main, open this repository's **Settings → Pages**. Select **Deploy from a branch**, then **main** and **/docs**, and save. GitHub publishes the site at:

https://hrt00.github.io/Official_InfoGeo/

The README project-page link targets that address; it becomes available after Pages is enabled and deployment completes. No custom domain is required.

## Maintain

- `index.html`: authors, paper links, results, news, setup commands and BibTeX.
- `style.css`: responsive layout and system light/dark themes.
- `app.js`: recipe selector and clipboard controls, with manual-copy fallback.
- `static/overview.png`: copy of `../assets/overview.png`; update both when the paper figure changes.
- `../assets/banner_light.svg` and `banner_dark.svg`: original README banners.

Metrics are transcribed from `../results/*/eval.log`. Keep the README, page, captions, environments and citation consistent when updating them. No model inference runs in the browser.
