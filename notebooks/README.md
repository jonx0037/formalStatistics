# formalStatistics notebooks

Each published formalStatistics topic has a companion notebook in `notebooks/<folder>/`. The topic's `notebookPath` frontmatter names the exact file, and the videos point here.

## Running a notebook

Clone the repository, then work inside the topic's folder. Every folder has a `requirements.txt`. The commands below use [uv](https://docs.astral.sh/uv/); plain `pip` works too.

```bash
cd notebooks/<folder>
uv run --python 3.12 --with-requirements requirements.txt --with jupyterlab jupyter lab
```

To run a notebook top to bottom without opening it:

```bash
uv run --python 3.12 --with-requirements requirements.txt --with nbconvert --with ipykernel \
  jupyter nbconvert --to notebook --execute --output /tmp/out.ipynb <notebook>.ipynb
```

The notebooks are tested with Python 3.12. A few `requirements.txt` files cap a package version because a newer release removed an API the notebook calls (`matplotlib<3.9`, `scipy<1.18`, `scikit-learn<1.9`).

Run each notebook from its own folder. Notebooks that save figures write them to `public/images/` or `images/` inside it, and a few write data files to `data/`.

### Notebooks that depend on other files

- **Topics 35 and 36** read fixtures from `src/components/viz/shared/__fixtures__/`, so run them inside a full clone.
- **Topic 36 (State-Space Models)** reads `stationary-time-series-and-arma/data/sunspots.json`, which Topic 35 writes. Run Topic 35 first.
- **Topic 33 (Empirical Bayes)** downloads the prostate-cancer z-scores from the *Computer Age Statistical Inference* data page on its first run, then reads them from `data/`.

## What lives here

Each topic folder holds the notebook and its `requirements.txt`. Figures and data files the notebooks write, backups, run logs, caches and virtual environments are kept out of git by `.gitignore`. HTML exports aren't needed: the `.ipynb` already carries every output, and GitHub renders it.
