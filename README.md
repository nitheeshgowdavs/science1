# Pellet Analysis Starter Workflow

This repo now contains a **working baseline algorithm** to analyze pellet images and extract:

- total pellet count,
- diameter of each pellet,
- damaged vs non-damaged pellet counts.

The script is `pellet_analysis.py`.

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Run on one image

```bash
python pellet_analysis.py \
  --image /path/to/pellet_image.png \
  --output-dir outputs \
  --pixel-size 0.02 \
  --invert \
  --separate-touching
```

### Important arguments

- `--pixel-size`: physical size per pixel (example: `0.02` mm/pixel). This converts diameter from pixels to mm.
- `--invert`: use if pellets are darker than the background.
- `--separate-touching`: split touching pellets using watershed.
- `--circularity-threshold` and `--solidity-threshold`: tune damaged classification.

## 3) What output you get

Inside `outputs/`:

- `pellet_metrics.csv` (one row per pellet)
- `mask.png` (segmentation mask)
- `annotated.png` (detected pellets + diameter labels)

CSV fields include:

- centroid coordinates,
- area and perimeter,
- equivalent diameter in pixels and physical units,
- circularity and solidity,
- damaged label (`True/False`).

## 4) Damaged vs non-damaged logic

A pellet is currently marked as damaged when:

- circularity < threshold **or**
- solidity < threshold.

You can tune this with:

```bash
--circularity-threshold 0.85 --solidity-threshold 0.96
```

## 5) Recommended development path (to improve accuracy)

1. Build a small labeled dataset (at least 50-100 pellets).
2. Tune segmentation first (`invert`, lighting normalization, morphological kernel).
3. Tune touching-pellet separation (watershed threshold).
4. Evaluate diameter error against manual measurements.
5. Replace rule-based damage classification with ML classifier using features from CSV.
6. Add batch processing for folders once single-image results are stable.

## 6) Next steps (I suggest)

- Share 5-10 representative sample images.
- I can help you tune threshold presets per imaging condition.
- Then we can add a folder-level batch script and summary report (mean diameter, std, damaged %).

