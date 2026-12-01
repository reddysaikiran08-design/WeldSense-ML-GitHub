# Data

No dataset is included in this repository. The two datasets are unrelated and show different welds.

## Electrical signals: *Metal Arc Welding*

- **Source:** https://doi.org/10.5281/zenodo.15497262 (Zenodo, CC BY 4.0). Cite the record if you use it.
- **File:** `welding_data.csv`, 2,668,380,550 bytes, MD5 `63489186e5ddae7fed6941444041cb68`
- **Place at:** `data/raw/welding_data.csv`
- **Content:** 403 columns (`label`, `exp_id`, `welding_run_id`, 200 current and 200 voltage samples at 100 kHz);
  labels −1 unlabelled (204,069), 0 bad (90,746), 1 good (67,219). Runs are identified by `exp_id` and
  `welding_run_id` together.

The extraction steps in the main README write feature files to `data/processed/`. The scripts only read the raw file.

## Weld-bead images: LoHi-WELD

- **Source:** https://github.com/SylvioBlock/LoHi-Weld (follow its README to download the image dataset with
  annotations and k-folds).
- **Terms:** its README allows research and commercial use free of charge with citation; the repository has no
  licence file. Check the current terms yourself.
- **Archive used here:** `weld-dataset.zip`, 630,791,890 bytes, SHA-256
  `D611FEBA92713B55E84E73F9B73103D173B841480E2A9AC12029F87F2F3CC800`
- **Place at:** `data/image/raw/LoHi-WELD/weld-dataset/` (extracted)
- **Content:** 1,022 high-resolution and 2,000 low-resolution images with 22,412 boxes in four classes.

`python -m src.image_detection.prepare` writes the grouped split (2,114 / 453 / 455 images, 22,411 boxes) to
`data/image/processed/lohi_weld_yolo/`. Scripts shipped inside the archive are not needed.

## Expected layout

```
data/
├── raw/welding_data.csv
├── processed/                         (generated)
├── sample/                            (generated, synthetic prototype)
└── image/
    ├── raw/LoHi-WELD/weld-dataset/
    ├── processed/lohi_weld_yolo/      (generated)
    └── pretrained/yolo11s.pt          (see models/README.md)
```
