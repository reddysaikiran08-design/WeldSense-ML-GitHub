# Models

No trained model or checkpoint is included in this repository, and none is currently offered for download. The code
looks for models at these locations:

| Model | Expected location | How to obtain |
|---|---|---|
| COCO-pretrained YOLO11s | `data/image/pretrained/yolo11s.pt` | Ultralytics (AGPL-3.0). SHA-256 used here: `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| Fine-tuned detector | `results/image_detection/runs/yolo11s_bf16_full/weights/best.pt` | `python -m src.image_detection.train --name yolo11s_bf16_full --amp bf16 --monitor` |
| Signal demonstration model | `results/real_data_models/final_lr_46.joblib` | `python -m src.final_model` (after the signal pipeline) |
| Image reliability model | `results/reliability/image/image_reliability_model.joblib` | `python -m src.reliability.image_experiment` |
| Synthetic prototype | `results/models/` | `python -m src.train --regenerate` |

- The signal demonstration model is trained on all labelled cycles. It is never used for a reported metric; those come
  from leave-one-experiment-out evaluation.
- Retraining the detector may not reproduce identical weights. The reliability model belongs to specific weights and
  must be regenerated after retraining.
- `.pt` and `.joblib` files can execute code when loaded. Load only files you trust.
