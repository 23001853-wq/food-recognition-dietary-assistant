# Food-101 V3 evaluation

Official test, 25,250 images per model.
Model selected before test by validation Macro-F1: **efficientnet_b0**.
Latency measured on CPU, batch 1, after five validation warmups.

| model | run_id | validation_macro_f1 | top1_accuracy | macro_precision | macro_recall | macro_f1 | top3_accuracy | mean_ms | p50_ms | p95_ms | weights_bytes | weights_mib | sample_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0 | v3-rtx3050-v1 | 0.7763 | 0.8249 | 0.8281 | 0.8249 | 0.8224 | 0.9378 | 30.9948 | 38.3701 | 41.3522 | 16846859 | 16.0664 | 25250 |
| resnet18 | v3-rtx3050-v1 | 0.7182 | 0.7710 | 0.7748 | 0.7710 | 0.7668 | 0.9035 | 58.9182 | 57.1437 | 72.2144 | 44992779 | 42.9085 | 25250 |
| hog_svm | v3-hog-cpu-20261202_234536_176 | 0.0366 | 0.0481 | 0.0394 | 0.0481 | 0.0407 | 0.1110 | 2.1526 | 1.6206 | 3.3094 | 1470077 | 1.4020 | 25250 |
