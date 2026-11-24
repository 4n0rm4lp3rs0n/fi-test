# NASBench-201 — Full Accuracy EDA

Nguồn gốc: datas/NAS-Bench-201-v1_1-096897.pth
Nguồn thống kê: eda_results/nb201_full_accuracy_by_arch.csv
Đã kiểm toán: 15.625 kiến trúc, 18 nhóm/kiến trúc, 281.250 dòng; không trùng tổ hợp.
Các trial được lấy trung bình trước, sau đó tính thống kê trên các kiến trúc.

## Validation accuracy (%) trên toàn bộ 15.625 kiến trúc

| dataset_label | hp | count | mean | median | std | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | 12 | 15625 | 68.852 | 72.278 | 12.781 | 9.712 | 84.892 |
| CIFAR-10 | 200 | 15625 | 83.674 | 87.296 | 12.805 | 9.712 | 91.607 |
| CIFAR-100 | 12 | 15625 | 40.46 | 42.64 | 11.083 | 1.0 | 61.32 |
| CIFAR-100 | 200 | 15625 | 61.282 | 65.153 | 12.143 | 1.0 | 73.493 |
| ImageNet16-120 | 12 | 15625 | 22.544 | 23.5 | 6.597 | 0.833 | 38.667 |
| ImageNet16-120 | 200 | 15625 | 33.793 | 36.55 | 9.242 | 0.833 | 46.733 |

## Correlation giữa HP 12 và HP 200

| dataset | architectures | pearson_12_vs_200 | spearman_12_vs_200 | top_1pct_overlap | top_5pct_overlap |
| --- | --- | --- | --- | --- | --- |
| CIFAR-10 | 15625 | 0.912 | 0.8223 | 0.6667 | 0.7298 |
| CIFAR-100 | 15625 | 0.8711 | 0.8227 | 0.5577 | 0.5237 |
| ImageNet16-120 | 15625 | 0.9038 | 0.8247 | 0.4615 | 0.4315 |

## Validation - Test gap (200 HP, cùng protocol)

| dataset | mean_gap_pp | median_gap_pp | validation_higher_pct |
| --- | --- | --- | --- |
| CIFAR-10 | 0.28 | 0.288 | 89.542 |
| CIFAR-100 | -0.106 | -0.093 | 40.205 |
| ImageNet16-120 | 0.225 | 0.217 | 62.291 |

## Near chance + 1 percentage point

| dataset | chance_accuracy | threshold | n_near_chance | pct_near_chance |
| --- | --- | --- | --- | --- |
| CIFAR-10 | 10.0 | 11.0 | 341 | 2.182 |
| CIFAR-100 | 1.0 | 2.0 | 341 | 2.182 |
| ImageNet16-120 | 0.833 | 1.833 | 342 | 2.189 |

## Spearman giữa các datasets (200 HP)

| index | CIFAR-10 | CIFAR-100 | ImageNet16-120 |
| --- | --- | --- | --- |
| CIFAR-10 | 1.0 | 0.9751 | 0.959 |
| CIFAR-100 | 0.9751 | 1.0 | 0.9593 |
| ImageNet16-120 | 0.959 | 0.9593 | 1.0 |

## Cảnh báo diễn giải
- HP 12 và HP 200 là hai training configurations khác nhau, không phải các điểm epoch liên tiếp cùng một lần chạy.
- CIFAR-10 validation chọn từ cifar10-valid/x-valid; test từ cifar10-valid/ori-test. Không trộn train+val cifar10/ori-test.
- Accuracy có đơn vị phần trăm (%).
- Những kiến trúc có n_trials=1 không có trial std.
- Xếp hạng top theo validation, báo cáo test sau khi chọn.
- Không đối chiếu raw accuracy với NASBench-101 khi search space hoặc protocol khác.
