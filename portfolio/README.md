# Portfolio chapter

This folder is a ready-made chapter for the portfolio website. Its content is maintained here.

| Path | What it is |
| --- | --- |
| `chapter.js` | Card text, skills, links and settings |
| `index.html` | The project page |
| `scene.js` | The 3D scene |
| `lab/` | Charts, data and interactive pages. Self-contained, about 16 MB, largest file under 2 MB |

To publish: copy this folder to `PortfolioWebsite/drafts/how-regularizers-shape-learning/` and check it there. It replaces the older `drafts/learning-dynamics/`. Then move it to `evidence/` and run `node scripts/chapters.mjs`.

`index.html` and `scene.js` use the portfolio site's shared stylesheet and drawing kit, so they only look right inside that site. The pages in `lab/` work on their own.
