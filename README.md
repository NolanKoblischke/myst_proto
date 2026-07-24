# Vertical Waves in Gaia DR2

An ASTRA-structured computational reproduction of the vertical-wave analysis
from Bennett & Bovy (2019), rendered as a live MyST article with MySTRA.

- Original paper: [MNRAS 482, 1417](https://doi.org/10.1093/mnras/sty2813)
- Preprint: [arXiv:1809.03507](https://arxiv.org/abs/1809.03507)
- Live viewer: <https://myst-viewer.vercel.app/NolanKoblischke/myst_proto>

The scientific method and target measurements belong to Morgan Bennett and Jo
Bovy. This repository is an independent computational reproduction; it is not
authored or endorsed by the original paper's authors. No repository author is
declared in the publication metadata.

## View locally

Install a current [MyST CLI](https://mystmd.org/guide/installing):

```bash
npm install -g mystmd
myst start
```

The site uses the pinned
[MySTRA v0.0.7](https://github.com/LightconeResearch/MySTRA/releases/tag/v0.0.7)
plugin and the published
[ASTRA article theme](https://github.com/EiffL/astra-article-theme).

## Validate

```bash
uvx --from astra-tools==0.2.11 astra validate astra.yaml
myst build --html
```

## Repository contents

- `astra.yaml`: ASTRA 0.0.12 analysis specification.
- `universes/baseline.yaml`: paper-faithful decision selections.
- `index.md`: MyST report; values, figures, decisions, and findings are pulled
  from ASTRA by reference.
- `results/baseline/<output-id>/`: committed lightweight artifacts used by the
  article.
- `scripts/`: reproduction implementation.
- `references/`: digitized paper values used for validation.

Raw Gaia, APOGEE, and GALAH catalogues are not committed. They are large public
inputs fetched by the analysis loaders and remain excluded by `.gitignore`.
