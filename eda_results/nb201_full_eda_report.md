# NASBench-201: full accuracy EDA

Source: datas/NAS-Bench-201-v1_1-096897.pth; results extracted by streaming pickle opcode, no torch.load.
Complete: 15,625 architectures x 18 accuracy groups = 281,250 groups; 12/200 training HP.
Accuracy in percent. Each architecture has its trials averaged first; distribution statistics are computed over architectures.

## Distributions by dataset / split / budget

| dataset | split | hp | architectures | mean | median | std | p05 | p95 | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ImageNet16-120 | ori-test | 12 | 15625 | 22.172 | 23.083 | 6.521 | 10.85 | 32.183 | 0.833 | 38.467 |
| ImageNet16-120 | ori-test | 200 | 15625 | 33.681 | 36.483 | 9.372 | 15.617 | 43.967 | 0.833 | 46.844 |
| ImageNet16-120 | x-test | 12 | 15625 | 21.801 | 22.767 | 6.464 | 10.7 | 31.633 | 0.833 | 38.267 |
| ImageNet16-120 | x-test | 200 | 15625 | 33.568 | 36.367 | 9.514 | 15.133 | 44.044 | 0.833 | 47.311 |
| ImageNet16-120 | x-valid | 12 | 15625 | 22.544 | 23.5 | 6.597 | 10.873 | 32.7 | 0.833 | 38.667 |
| ImageNet16-120 | x-valid | 200 | 15625 | 33.793 | 36.55 | 9.242 | 16.067 | 43.883 | 0.833 | 46.733 |
| cifar10 | ori-test | 12 | 15625 | 75.984 | 79.62 | 13.415 | 54.43 | 86.7 | 10.0 | 89.16 |
| cifar10 | ori-test | 200 | 15625 | 87.056 | 90.73 | 12.937 | 73.51 | 93.279 | 10.0 | 94.373 |
| cifar10-valid | ori-test | 12 | 15625 | 68.598 | 71.88 | 12.669 | 48.49 | 81.485 | 10.0 | 84.82 |
| cifar10-valid | ori-test | 200 | 15625 | 83.394 | 86.975 | 12.714 | 70.285 | 89.827 | 10.0 | 91.523 |
| cifar10-valid | x-valid | 12 | 15625 | 68.852 | 72.278 | 12.781 | 48.67 | 81.722 | 9.712 | 84.892 |
| cifar10-valid | x-valid | 200 | 15625 | 83.674 | 87.296 | 12.805 | 70.744 | 90.119 | 9.712 | 91.607 |
| cifar100 | ori-test | 12 | 15625 | 40.432 | 42.44 | 11.041 | 22.67 | 55.278 | 1.0 | 61.22 |
| cifar100 | ori-test | 200 | 15625 | 61.335 | 65.23 | 12.156 | 42.65 | 69.99 | 1.0 | 73.503 |
| cifar100 | x-test | 12 | 15625 | 40.404 | 42.22 | 11.007 | 22.56 | 55.34 | 1.0 | 61.18 |
| cifar100 | x-test | 200 | 15625 | 61.388 | 65.273 | 12.172 | 42.53 | 70.1 | 1.0 | 73.513 |
| cifar100 | x-valid | 12 | 15625 | 40.46 | 42.64 | 11.083 | 22.66 | 55.22 | 1.0 | 61.32 |
| cifar100 | x-valid | 200 | 15625 | 61.282 | 65.153 | 12.143 | 42.575 | 69.947 | 1.0 | 73.493 |

## HP 12 vs HP 200 rank correlation (validation)

| dataset | split | n_architectures | pearson_12_vs_200 | spearman_12_vs_200 |
| --- | --- | --- | --- | --- |
| cifar10-valid | x-valid | 15625 | 0.912 | 0.8223 |
| cifar100 | x-valid | 15625 | 0.8711 | 0.8227 |
| ImageNet16-120 | x-valid | 15625 | 0.9038 | 0.8247 |

Important: HP=12 and HP=200 use separate training configurations, not epochs from an identical training trajectory.

## Generalization gap within same protocol (HP=200)

| dataset | n_architectures | mean_validation_minus_test_pp | median_validation_minus_test_pp | pct_validation_higher_than_test |
| --- | --- | --- | --- | --- |
| cifar10-valid | 15625 | 0.28 | 0.288 | 89.542 |
| cifar100 | 15625 | -0.106 | -0.093 | 40.205 |
| ImageNet16-120 | 15625 | 0.225 | 0.217 | 62.291 |

## Chance-level diagnostic, validation HP=200, within chance + 1 percentage point

| dataset | chance_percent | threshold_percent | n_architectures_within_threshold | pct_within_threshold |
| --- | --- | --- | --- | --- |
| cifar10-valid | 10.0 | 11.0 | 341 | 2.182 |
| cifar100 | 1.0 | 2.0 | 341 | 2.182 |
| ImageNet16-120 | 0.833 | 1.833 | 342 | 2.189 |

## Top architectures selected ONLY by validation (HP=200)

| dataset | architecture_index | validation_accuracy_percent | test_accuracy_percent | n_trials |
| --- | --- | --- | --- | --- |
| cifar10-valid | 6111 | 91.607 | 91.09 | 3 |
| cifar10-valid | 10872 | 91.568 | 90.87 | 1 |
| cifar10-valid | 9930 | 91.553 | 91.247 | 3 |
| cifar100 | 9930 | 73.493 | 73.513 | 3 |
| cifar100 | 13714 | 73.307 | 73.093 | 3 |
| cifar100 | 2581 | 73.127 | 73.167 | 3 |
| ImageNet16-120 | 10676 | 46.733 | 46.2 | 2 |
| ImageNet16-120 | 3731 | 46.556 | 46.589 | 3 |
| ImageNet16-120 | 11777 | 46.517 | 46.45 | 2 |

## Cross-dataset Spearman of validation rankings (HP=200)

| dataset | ImageNet16-120 | cifar10-valid | cifar100 |
| --- | --- | --- | --- |
| ImageNet16-120 | 1.0 | 0.959 | 0.959 |
| cifar10-valid | 0.959 | 1.0 | 0.975 |
| cifar100 | 0.959 | 0.975 | 1.0 |

## Notes

- CIFAR-10: validation = cifar10-valid/x-valid, test = cifar10-valid/ori-test, both under same training protocol.
- cifar10/ori-test uses another CIFAR-10 training protocol that trains on train+validation; do not mix its results in a validation-test gap.
- CIFAR-100 and ImageNet16-120: validation=x-valid, test=x-test.
- Where n_trials=1, trial standard deviation is undefined and represented as NaN.
- Three datasets have different numbers of classes and difficulty; do not compare raw accuracy as a direct algorithm score.
- Avoid test-set selection bias: choose architectures using validation, report test only afterwards.

## Outputs

- nb201_full_accuracy_by_arch.csv; nb201_full_eda_summary.csv; nb201_full_rank_correlations.csv
- nb201_full_best_architectures.csv; nb201_full_generalization.csv
- nb201_full_trials_distribution.csv; nb201_full_trial_variability.csv
- nb201_full_chance_level.csv; nb201_full_cross_dataset_spearman.csv; figures/nb201_*.png
