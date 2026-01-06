# Anonymized Face Recognition Pipeline

## Overview

This repository orchestrates a reproducible image anonymization workflow that feeds into a facial recognition training loop. The `mok/pipeline/pipeline.py` module strings together anonymization, training, and evaluation, while `mok/pipeline/predict.py` exercises the trained model on both the anonymized training data and curated variants of a user’s face.

## Anonymization Methods

- **PEEP (Per-Subject Eigenfaces with Noise)** – The default anonymization path in `pipeline.py`. Each subject’s stack of images is projected onto a reduced eigenface basis (`n_components_ratio`, default `0.8`), and noise is applied separately to the projection (`epsilon_projection`, default `1.0`) and the eigenvectors (`epsilon_eigenvectors`, default `10.0`).
- **DP-SVD** – A fast differential privacy SVD from `mok/scripts/dp_svd.py`. It introduces noise using `epsilon_dp_svd` (default `0.4`) before reconstructing the images. It also uses `n_singular_values` (default `15`) and `block_size` (default `25`) to control the noise and the reconstruction quality.
- **K-Same-Pixel** – Groups `k` images per subject (`k` default `10`) and averages them per pixel to hide identifying information while keeping the general structure.

Each method writes its outputs to a dedicated subfolder under `datasets/` (`peep`, `dp_svd`, or `k_same_pixel_faces`), which then becomes the training set for the downstream model.

## Running the Pipeline (`mok/pipeline/pipeline.py`)

`pipeline.py` runs in two stages: anonymize via the chosen method, and then train the CNN on the anonymized images.

```bash
python -m mok.pipeline.pipeline \
  --method peep \
  --input-dir datasets/my_face \
  --output-dir datasets/peep \
  --img-width 100 \
  --img-height 100 \
  --n-components-ratio 0.8 \
  --epsilon-projection 1.0 \
  --epsilon-eigenvectors 10.0 \
  --epsilon-dp-svd 0.4 \
  --k 10 \
  --n-singular-values 15 \
  --block-size 25
```

- `--method` swaps between `peep`, `dp_svd`, and `k_same_pixel`.
- `--input-dir` points to the raw dataset (flat or grouped); `--output-dir` is where anonymized images are saved.
- `--epsilon-*` flags control the strength of the privacy noise for each method.

After training, the script saves curves, reports, and confusion matrices under `data/ml_models/trained/<model>/` along with TensorBoard logs (`data/ml_models/logs/`).

## Running Predictions (`mok/pipeline/predict.py`)

`predict.py` validates the trained `simple_cnn_yale_anony_v1` model in two batches:

1. Run predictions against the anonymized training subjects located under `datasets/{method}` (`method` matches the anonymization choice).
2. Apply a secondary anonymization (or `none`) to your personal `--my-face-dir` dataset and predict each variant in `--my-face-anonymized-dir/<method>/`.

Example:

```bash
python -m mok.pipeline.predict \
  --method peep \
  --my-face-dir datasets/my_face \
  --my-face-subject-id 16 \
  --my-face-anonymization dp_svd \
  --my-face-anonymized-dir datasets/my_face_anonymized \
  --my-face-width 100 \
  --my-face-height 100 \
  --my-face-k 5 \
  --my-face-epsilon-dp-svd 0.25
```

- `--my-face-anonymization` mirrors (or overrides) the primary method and stores variants under `--my-face-anonymized-dir/<method>`.
- Validation plots land in `data/results/validation_results_{method}.png` and `validation_results_my_face_{method}.png`, letting you compare confidence trajectories for both the training set and your curated variants.

## Training and Privacy Parameters

Training relies on a `100×100` grayscale `simple_cnn_yale_anony_v1` model with:

- Input shape: `(100, 100, 1)`
- Division strategy: `stratified` with test `0.2`, validation `0.15`, and `random_state = 42`
- `N_TRAIN_PER_SUBJECT = 7` (controls the fixed per-subject quota when constructing splits)
- Learning rate: `0.0005`
- Batch size: `16`
- Epochs: `140`
- Early stopping patience: `20` epochs
- Transfer base: `MobileNetV2` (frozen by default if transfer learning is active)
- Privacy epsilons:
  - `epsilon_projection = 1.0` (default noise for projections in PEEP)
  - `epsilon_eigenvectors = 10.0` (noise for eigenvectors in PEEP)
  - `epsilon_dp_svd = 0.4` (noise scale for DP-SVD reconstructions)
  - `k = 10` (group size for k-same-pixel)
  - `n_components_ratio = 0.8` (fraction of eigenfaces retained per subject)
  - `n_singular_values = 15` (number of singular values to keep for DP-SVD)
  - `block_size = 25` (size of the blocks for block-based DP-SVD)

## Testing Backgrounds, Lighting, and Expressions

- Seed `datasets/my_face/` with variants that tweak backgrounds, illumination, and facial expressions, then run `predict.py` to measure how accuracy and confidence fluctuate.
- The `anonymize_my_face_images()` helper emits PNGs under `--my-face-anonymized-dir/<method>`, so you can visually confirm how each anonymization handles those variations before inference.
- Compare the logs and saved plots (`data/results/validation_results_*.png`) across combinations (PEEP vs. DP-SVD vs. K-Same-Pixel) to spot environments where models become brittle.
- Use `--my-face-anonymization none` to isolate the base recognition performance without re-anonymizing the evaluation set, then progressively reintroduce privacy noise to study the trade-offs in confidence.
