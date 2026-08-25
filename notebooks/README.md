# Notebooks

This directory is reserved for exploratory analysis only. The production data/training/evaluation
pipeline is entirely script/module-based (`src/`, `scripts/`) and does not depend on any notebook
— see the root `README.md`'s reproducibility section and the `Makefile` for the canonical
end-to-end pipeline.

No notebooks are currently checked in; add exploratory `.ipynb` files here as needed, but keep any
logic that the pipeline actually depends on in `src/`.
