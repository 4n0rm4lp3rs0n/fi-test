# Gate01 đa benchmark: protocol draft và kiểm tra khả thi

Ngày: 2026-12-15  
Trạng thái: **DRAFT — chưa khóa protocol, chưa chấm outcome.** Tên Gate01 tạm chỉ nghiên cứu nối tiếp Gate 0 trên benchmark/horizon mới; không thay kết luận Gate 0 đã đóng.

## Quyết định thiết kế đã thống nhất

SAFI sẽ được **huấn luyện riêng theo từng benchmark, dataset và budget**. Không chuyển nguyên model NAS-Bench-101 sang NAS-Bench-201 vì search space, mã hóa kiến trúc và phân phối nhãn khác nhau. Mỗi task có model/cutoff riêng; cutoff 0,002862 của Gate 0 không được tái sử dụng.

## Câu hỏi nghiên cứu

Trên các pool ứng viên do D1 tạo ra, liệu một SAFI structural RF được fit bằng nhãn benchmark của đúng task có thể nhận diện call chất lượng thấp và/hoặc xếp hạng ứng viên trong cùng pool đủ tốt để hỗ trợ D1? Đây là đánh giá external-prior offline. Nó không chứng minh tác động nhân quả lên trajectory của GA tích hợp SAFI.

## Benchmark và task dự kiến

| Benchmark | Task/budget | Số lần chạy nhãn dự kiến | Ghi chú |
|---|---|---|---|
| NAS-Bench-101 full | CIFAR-10 validation ở 4, 12, 36, 108 epoch | 3 repeat/kiến trúc/budget | 108 là mốc tương thích nghiên cứu Gate 0; ba budget sớm là task riêng. D1 search phải chạy lại theo budget nếu muốn kết luận theo budget. |
| NAS-Bench-201 v1.1 | 12 epoch: CIFAR-10 validation (`cifar10-valid`), CIFAR-100, ImageNet16-120. 200 epoch: CIFAR-100, ImageNet16-120; CIFAR-10 chỉ nếu có validation field trong file | Theo coverage thực tế của từng dataset/budget | “Cao nhất” được hiểu là 200 epoch. API mô tả `cifar10` full-training chỉ có train và original test, không có validation; vì Gate 0 cấm test accuracy nên mặc định không chạy CIFAR-10 ở 200 epoch. Chỉ thêm nếu audit xác nhận có validation split 200-epoch độc lập. Đếm trial thực tế trước khi khóa. |

Tất cả model/pool/outcome được tách theo task/budget. Không gộp CIFAR, epoch hoặc repeat để tăng cỡ mẫu. Không dùng test accuracy. API hiện mô tả `cifar10-valid` có validation split, còn `cifar10` full-training có train/test; CIFAR-100 và ImageNet16-120 có x-valid và x-test. Vì vậy CIFAR-10 200 epoch bị loại nếu chỉ có test, theo nguyên tắc không nhìn test.

## SAFI và chia hash

- Dùng structural Random Forest làm model chính; raw-feature RF là đối chứng theo Gate 0. Chốt lại feature schema và hyperparameter trước khi xem test/holdout outcomes.
- Chia theo canonical architecture hash vào các bucket cố định: 0–7 fit, 8 tune, 9 holdout. Headline dự kiến là pool candidates ở N∪H (không nằm trực tiếp trong fit/tune); ALL làm tham chiếu; H-only chỉ báo khi đủ coverage. Lý do chọn N∪H làm headline: Gate 0 cho thấy ALL chứa fit-overlap và H-only gần như thiếu pool để ước lượng ranking.
- Dùng nhãn mean validation ở đúng task/budget; nếu số trial khác nhau, ghi trial count theo hash và báo thêm sensitivity trên các hash có đủ repeat. Dùng validation score quan sát một trial cho fitness GA, nhưng đánh giá chất lượng cuối bằng mean validation qua các trial khả dụng. Ở budget chỉ có một trial, ghi rõ không thể ước lượng trial variance.
- Elite threshold task-specific: phân vị 90% nhãn train (không dùng ngưỡng tuyệt đối V4.4). Cutoff veto task-specific: phân vị 30% của OOF probability trên train theo quy trình đông cứng trước khi chấm. Lưu cutoff, seed, split hash và manifest cho từng task.

## Pool D1 và phạm vi thực nghiệm

- Giữ D1 dedup theo canonical hash, first-unseen (`k=1`) trong pool sau sáu lần crossover (`m=6`); mỗi pool có tối đa 12 proposal. Không dedup bằng SAFI feature similarity.
- Gate01 runner mới ghi pool D1 riêng theo từng task; không tái dùng trajectory cũ. Tất cả search pool được tạo từ toàn bộ task search space; phần headline comparison giữ candidate bucket 9 để tách khỏi fit/tune.
- NAS-Bench-101 adapter dùng `NASBench101Space.vanilla_crossover` và `vanilla_mutation` với mutation rate 0,05. NAS-Bench-201 dùng one-point crossover trên sáu cạnh và mutation categorical độc lập từng cạnh với rate 0,05. Cả hai dùng 9 common initialization calls, population 5 (top five common), tournament 3, sáu crossover attempts / tối đa 12 proposals mỗi pool, D1 canonical first-unseen `k=1`, fallback least-used, 68 search calls/seed; cấu hình đóng trong `v4/configs/gate01.yaml`. Đây là adaptation mới cho Gate01, không phải nguyên runner V4.1/V4.3; cần giữ khác biệt này trong diễn giải.
- Fitness mỗi lần gọi GA lấy một trial validation ngẫu nhiên từ benchmark archive; target dùng cho SAFI/metrics là mean validation qua các trials. Pool JSONL và common JSONL lưu observed fitness để audit. Test labels không được truy cập.
- Đề xuất 180 seed mỗi task/budget để khớp cỡ V4.3; đây là quyết định cần xác nhận trong prereg trước khi sinh seed/cell. Mỗi task chạy tối đa 68 search calls/seed; không đưa finalist verification vào call-share.

## Độ đo và decision rules kế thừa Gate 0

Áp dụng riêng từng task/budget; bootstrap theo seed 2.000 lần, seed 0. Khoảng tin cậy mô tả, decision dùng point estimate:

1. **Below-cutoff call-share upper bound:** tỷ lệ D1 selected calls có structural score dưới cutoff.
2. **Recoverable-call share (primary efficiency):** trong các call dưới cutoff, tỷ lệ có candidate khác cùng pool, chưa dùng, D1-eligible và trên cutoff.
3. **D1-eligible within-pool Spearman:** score so với true mean validation ở pool có ít nhất 4 unique eligible candidate; tổng hợp cân bằng theo pool/seed.
4. **Conditional Spearman trong vùng elite:** dùng task-specific elite threshold; mô tả và kiểm tra khả năng xếp hạng top-region.
5. **Within-pool AUC:** chỉ tính pool có đủ hai lớp.
6. **Elite finalist false-veto:** tỷ lệ finalist D1 elite bị cutoff loại, ghi rõ mẫu số. Báo riêng selected-architecture veto.

Ngưỡng kế thừa từ Gate 0 cho mỗi task: recoverable-call share GO ≥15%, NO-GO <10%, vùng giữa inconclusive; Spearman GO ≥0,30, NO-GO <0,15, vùng giữa inconclusive; elite finalist false-veto GO ≤2%, NO-GO >2%. Kết quả một task không bù hoặc phủ quyết task khác; báo bảng riêng theo benchmark/dataset/budget.

Veto hậu kiểm, xếp hạng top-2, hoặc threshold quantile trong pool là hypothesis phụ. Không chọn mức veto 10% từ Gate 0 call outcomes rồi coi như confirmatory. Nếu muốn thử pool-relative ranking, khóa quy tắc bằng split dev riêng trước khi mở confirmatory seed.

## Kiểm tra khả thi hiện tại và blocker

- Workspace có `datas/nasbench_full.tfrecord` (2,085,986,016 bytes), `datas/nasbench_only108.tfrecord` (522,767,376 bytes) và `datas/NAS-Bench-201-v1_1-096897.pth` (5,003,180,601 bytes).
- NAS-Bench-101 local API ghi rõ full file có budgets 4/12/36/108, còn only108 chỉ có epoch 108. NAS-Bench-201 local API hỗ trợ dataset `cifar10-valid`, `cifar10`, `cifar100`, `ImageNet16-120` và hyperparameter 12/200. Streaming inventory của nasbench_full.tfrecord đã xác nhận 5.083.488 record: 1.270.872 mỗi budget 4/12/36/108, tương ứng đủ 423.624 hash ở mỗi budget (3 repeat/architecture/budget). Kết quả nằm ở `v4_runs/gate0_audit/nasbench_full_stream_inventory.json`.
- NAS-Bench-201 API hiện trong repo dùng `torch.load(..., map_location='cpu')` rồi deep-copy metadata/deserialize architecture results. Máy hiện chỉ có khoảng 5,7 GB RAM khả dụng trong tổng 15,9 GB; nạp file 5,0 GB có nguy cơ vượt RAM. Chưa cố nạp file để tránh OOM hoặc làm máy treo. Cần đo coverage bằng audit có giới hạn bộ nhớ hoặc chạy khi có thêm RAM khả dụng.
- Helper scripts hiện có: `v4/tools/gate01_prepare_features.py` (NB101 streaming TFRecord và NB201 API), `v4/tools/gate01_generate_pools.py` (pool D1 task-isolated), `v4/tools/gate01_compare.py` (SAFI fit/metrics) và launcher `v4/tools/gate01_run_all.py`. Chưa chạy trên dữ liệu confirmatory, chưa fit outcome model thật và chưa xem kết quả Gate01.

## Cổng trước confirmatory scoring

1. Audit archive output của từng task: hash coverage, repeat counts, validation labels, split buckets.
2. Chạy dev-only smoke với ít seed; audit pool provenance, first-unseen choices, 68-call cap, repeat draw log và unmatched holdout coverage.
3. Freeze config/code hashes và prereg trước confirmatory seeds.
4. Chạy full task matrix trên máy đủ RAM; verifier coverage/seed independence.
5. Chấm Gate0 metrics độc lập từng task, báo bootstrap và missing/low coverage. Không đổi Gate0 cũ, không gọi external-prior replay là causal.

## Chưa khóa

Cỡ mẫu 180 seed/task là config hiện hành nhưng vẫn cần prereg freeze trước khi xem confirmatory outcome. CIFAR-10 200 epoch bị loại nếu chỉ có train/test. NB201 API load cần RAM trống tối thiểu 12 GiB theo guard cấu hình. Chưa tạo kết luận GO/NO-GO cho Gate01.
