# So sánh ba file NASBench

| Nguồn | Benchmark | Định dạng | Kiến trúc | Bản ghi | Epoch | Tập ảnh | Search space | Mean Test Accuracy | Kích thước MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nasbench101_flat_dataset.csv | NASBench-101 | CSV | 423624 | 5083488 | 4 / 12 / 36 / 108 | CIFAR-10 | <=7 node, <=9 cạnh, 3 ops | 63.32% (gộp 4 mức epoch) | 979.6 |
| nasbench_only108.tfrecord | NASBench-101 | TFRecord + JSON + protobuf | 423624 | 1270872 | 108 | CIFAR-10 | <=7 node, <=9 cạnh, 3 ops | 89.68% (108 epoch) | 498.5 |
| NAS-Bench-201-v1_1-096897.pth | NASBench-201 | PyTorch legacy pickle .pth | 15625 | Không phải CSV row | 12 / 200 | CIFAR-10 / CIFAR-100 / ImageNet16-120 | 4 node, 6 cạnh, 5 ops | Nhiều dataset/split; xem bảng EDA full NASBench-201 | 4771.4 |

## Đọc dữ liệu thực tế

- NASBench-101 full CSV: tất cả bốn budget 4/12/36/108 epoch.
- NASBench-101 only108: 423.624 kiến trúc, đúng 3 trials/kiến trúc, mean Test Accuracy 89,68%. Cross-check với epoch108 CSV đã PASS.
- NASBench-201 PTH: có đủ 15.625 kiến trúc khác nhau, mỗi cell có 6 cạnh chọn từ 5 ops; 100 kiến trúc đầu file được trích xuất metric dưới dạng scalar.
- Mẫu accuracy 100 kiến trúc đầu file KHÔNG đại diện cho toàn bộ NASBench-201.
- Không xếp hạng trực tiếp NASBench-101 vs NASBench-201 theo mean accuracy vì khác search space/dataset/budget.

## NASBench-201: mẫu accuracy 100 kiến trúc đầu file

| hp | dataset | split | epoch | count | mean | std | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | ImageNet16-120 | ori-test | 12 | 100 | 22.648 | 7.058 | 0.833 | 36.7 |
| 12 | ImageNet16-120 | x-test | 12 | 100 | 22.283 | 6.99 | 0.833 | 35.933 |
| 12 | ImageNet16-120 | x-valid | 12 | 100 | 23.013 | 7.14 | 0.833 | 37.467 |
| 12 | cifar10 | ori-test | 12 | 100 | 75.473 | 15.253 | 10.0 | 88.66 |
| 12 | cifar10-valid | ori-test | 12 | 100 | 68.625 | 14.304 | 10.0 | 83.91 |
| 12 | cifar10-valid | x-valid | 12 | 100 | 68.856 | 14.451 | 9.712 | 83.96 |
| 12 | cifar100 | ori-test | 12 | 100 | 40.578 | 12.053 | 1.0 | 60.17 |
| 12 | cifar100 | x-test | 12 | 100 | 40.472 | 12.04 | 1.0 | 59.92 |
| 12 | cifar100 | x-valid | 12 | 100 | 40.684 | 12.074 | 1.0 | 60.42 |
| 200 | ImageNet16-120 | ori-test | 200 | 100 | 33.416 | 9.824 | 0.833 | 45.933 |
| 200 | ImageNet16-120 | x-test | 200 | 100 | 33.29 | 9.98 | 0.833 | 46.567 |
| 200 | ImageNet16-120 | x-valid | 200 | 100 | 33.542 | 9.69 | 0.833 | 45.3 |
| 200 | cifar10 | ori-test | 200 | 100 | 86.097 | 15.195 | 10.0 | 94.44 |
| 200 | cifar10-valid | ori-test | 200 | 100 | 82.415 | 15.109 | 10.0 | 91.39 |
| 200 | cifar10-valid | x-valid | 200 | 100 | 82.692 | 15.25 | 9.712 | 91.496 |
| 200 | cifar100 | ori-test | 200 | 100 | 60.27 | 14.118 | 1.0 | 72.19 |
| 200 | cifar100 | x-test | 200 | 100 | 60.355 | 14.091 | 1.0 | 71.96 |
| 200 | cifar100 | x-valid | 200 | 100 | 60.185 | 14.152 | 1.0 | 72.42 |
