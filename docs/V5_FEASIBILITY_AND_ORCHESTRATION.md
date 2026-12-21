# Báo cáo Thẩm định Khả thi & Kế hoạch Điều phối Nghiên cứu V5

**Phiên bản:** 1.0 (Chốt sau Phản biện Chéo Stage 0)  
**Ngày lập:** 2026-12-17  
**Tài liệu gốc:** [V5_PROPOSAL_3_DIRECTIONS.md](file:///f:/vinh/vscs/fi/docs/V5_PROPOSAL_3_DIRECTIONS.md), [V5_ORCHESTRATOR_PROMPT.md](file:///f:/vinh/vscs/fi/docs/V5_ORCHESTRATOR_PROMPT.md)  
**Trạng thái:** Sẵn sàng nghiệm thu Stage 0 để mở Stage 1 (Code) & Stage 2 (Exploratory Pilot 20 seeds, dừng bắt buộc tại Decision Gate 1).

---

## 1. Tóm tắt Điều hành (Executive Summary)

Qua kiểm tra trực tiếp dữ liệu sạch, benchmark tốc độ/RAM trên môi trường thực tế Windows PowerShell 5.1 + Python 3.7.9 (`.\venv37\Scripts\python.exe`), phân tích power thống kê và phản biện chéo độc lập của `auditor`, toàn bộ kế hoạch V5 (**V5-A**, **V5-B**, **V5-C** cùng ma trận Ablation 2×2) **ĐẠT KHẢ THI KỸ THUẬT VÀ PHƯƠNG PHÁP LUẬN**, không có blocker chưa giải quyết.

### Năm điểm chốt kỹ thuật bắt buộc khóa trước Stage 1 (từ Phản biện Chéo Stage 0):
1. **NB201 D1 Deduplication vs `struct_active`:** Giữ **`struct_active`** (19 chiều chỉ đếm op trên cạnh hoạt động) làm đặc trưng cho surrogate (`+0,07..+0,11` Spearman), **nhưng giữ `arch_string` chuẩn (`15.625` khóa)** làm `dedup_keys` cho D1 (không dùng `active_pruned_arch_string` vì `BatchNorm2d` trong `InferCell` tạo bias khác 0 khiến các kiến trúc cùng cạnh active vẫn chênh nhau tới `0,0403–0,0747`).
2. **NB101 Khóa 9 chiều Bất biến Đẳng cấu (`struct[:, 10:]`):** Dùng thống nhất 9 đặc trưng bất biến (`n_live..n_pool`, `5.579` vector duy nhất) cho cả `SearchSpaceData.struct` và bộ trích xuất runtime trên NB101 để loại bỏ phụ thuộc thứ tự đánh số nút và tăng tín hiệu cỡ mẫu nhỏ (`+0,017..+0,063` tại `n = 20..40`).
3. **V5-C Cross-Fidelity Surrogate + Cổng OOF + Nhịp Refit:** Dùng **`RandomForestRegressor` Residual** (`(struct, val_obs_low) -> delta = val_obs_high - val_obs_low`) kèm **cổng kiểm tra 5-fold OOF Spearman online** (`n >= 16`: chỉ kích hoạt Cross-Fidelity UCB khi `oof_rho(CF) > oof_rho(val_low)`, ngược lại fallback về xếp hạng `val_low`), bảo vệ NB101 nơi `val_low` đạt `0,755` Spearman trong top-30%. Refit `f_low` mỗi `2` batch (`4` đánh giá low) giúp cắt tổng thời gian Pilot `76 * E_high` từ ~18 phút xuống **~10 phút**.
4. **Tỉ lệ ngân sách Multi-Fidelity (`r_low`) & Công bằng AUAC / Speedup:** Khóa `r_low = 0,30` trên NB201 (`12e→200e`, nâng cấp ~`13,9%–15,0%`) và **`r_low = 0,50`** trên NB101 (`36e→108e`, nâng cấp ~`33,3%–33,9%`, tránh lỗi `r_low = 0,30` nâng cấp tới `77,9%`). Báo cáo song song `auac` (chính) và `confirmed_high_auac` (nhạy), và bắt buộc dùng **thời điểm đạt ngưỡng đã xác nhận ở `E_high` (`confirmed_high` `b_hit`)** cho **Speedup-to-Target**.
5. **CRN Băm Tất định Tách khỏi Search RNG:** Chỉ số trial và `visit_idx` lấy từ hàm băm tất định `sha256_u32(seed, arch_hash, fidelity, visit_idx) % n_trials` để `val_obs` và `train_time_obs` bất biến theo thứ tự thăm của từng nhánh và không làm nhiễu luồng RNG tiến hóa.

---

## 2. Thẩm định Khả thi theo 6 Trục

### Trục (a): Dữ liệu & Công bằng Ngân sách

#### 1. Kiểm kê 6 Archive Sạch cho Pilot (`v4_runs/gate01/*/features.npz`)
Tất cả 6 file được nạp một lần vào RAM bằng `np.array(z[k])` (tuyệt đối không index `NpzFile` trong vòng lặp), 0 NaN trong `target`, thỏa `0 < target <= 1.0`, hoàn toàn sạch lỗi chia đơn vị `<= 1%`, và `|target - nanmean(target_trials)| <= 1.19e-7`. Thứ tự `hashes` giữa tập Low và High khớp tuyệt đối (`exact_order=True`, `same_set=True`).

| Task Archive | Số kiến trúc | `raw` | `struct` | `target` `[min, max]` | Phân bố số trials (`target_trials`) | Dung lượng mảng |
|---|---:|---|---|---|---:|---:|
| `nb201_cifar100_12` | `15.625` | `(15625, 30) int16` | `(15625, 19) float32` | `[0.01000, 0.61320]` | `{1: 15625}` (`0` NaN) | `9,802 MB` |
| `nb201_cifar100_200` | `15.625` | `(15625, 30) int16` | `(15625, 19) float32` | `[0.01000, 0.73493]` | `{1: 2225, 2: 5439, 3: 7961}` (`9889` NaN) | `9,921 MB` |
| `nb201_imagenet16_120_12` | `15.625` | `(15625, 30) int16` | `(15625, 19) float32` | `[0.00833, 0.38667]` | `{1: 15625}` (`0` NaN) | `9,802 MB` |
| `nb201_imagenet16_120_200` | `15.625` | `(15625, 30) int16` | `(15625, 19) float32` | `[0.00833, 0.46733]` | `{1: 2225, 2: 5439, 3: 7961}` (`9889` NaN) | `9,921 MB` |
| `nb101_cifar10_36` | `423.624` | `(423624, 26) int16` | `(423624, 19) float32` | `[0.09455, 0.93376]` | `{3: 423624}` (`0` NaN) | `265,439 MB` |
| `nb101_cifar10_108` | `423.624` | `(423624, 26) int16` | `(423624, 19) float32` | `[0.09475, 0.95055]` | `{3: 423624}` (`0` NaN) | `265,439 MB` |

- **Độ nhiễu giữa các trials (đo trực tiếp trên `target_trials`):**
  - `nb201_cifar100_12` & `nb201_imagenet16_120_12`: `1` trial duy nhất (`trial_sd = 0`).
  - `nb201_cifar100_200`: `trial_sd_mean = 0,00493` (top-10%: `0,00438`).
  - `nb201_imagenet16_120_200`: `trial_sd_mean = 0,00541` (top-10%: `0,00509`).
  - `nb101_cifar10_36`: `trial_sd_mean = 0,01901` (top-10%: `0,00417`).
  - `nb101_cifar10_108`: `trial_sd_mean = 0,00918` (top-10%: `0,00258`).

#### 2. Dữ liệu `test_accuracy` Report-Only & Thời gian Huấn luyện (`train_times`)
- **NB201 Test CSV (`eda_results/nb201_full_accuracy_by_arch.csv`):** Tại `hp=200`, đủ `15.625` dòng cho `x-valid`, `x-test`, `ori-test` với sai số tối đa so với `features.npz` là `2,98e-8` (`cifar100`) và `1,49e-8` (`ImageNet16-120`). Tương quan `x-valid` vs `ori-test` đạt `0,99982` (`cifar100`) và `0,99937` (`ImageNet16-120`).
- **NB101 TFRecord Streaming (`datas/nasbench_full.tfrecord`, `2,086 GB`):** Đọc streaming toàn bộ `5.083.488` bản ghi mất **`51,37 giây`** để trích `evaluation_data[2]` ở `36e` và `108e` (`max |val_mean - npz.target| = 2,98e-8`).
  - `36e train_time_mean`: min `97,96s`, median `536,24s`, p95 `1270,02s`, max `1851,98s`.
  - `108e train_time_mean`: min `284,50s`, median `1560,52s`, p95 `3785,67s`, max `5521,80s`.
  - `108e test_mean`: `[0,09976, 0,90638 med, 0,94318 max]`.
  - **Quyết định Stage 1:** Trích xuất 1 lần trong ~51s thành `v5_runs/cache/nb101_train_times.npz` (an toàn cho search) và `v5_runs/cache/nb101_report_only_test.npz` (cách ly tuyệt đối cho report-only).
- **NB201 `.pth` Opcode Probe (`datas/NAS-Bench-201-v1_1-096897.pth`, `5,003 GB`):** Probe `pickletools.genops` 10 giây đọc `37,38 MB` (`3,73 MB/s`) → ước lượng toàn bộ file mất **`~1342,1 giây` (~22,4 phút)**, vượt xa ngưỡng 3 phút. **Quyết định:** NB201 Pilot dùng **Equal-Epoch**, trì hoãn trích xuất `nb201_train_times` có checkpoint sang Stage 3 trước Confirmatory.

#### 3. Khóa Biểu diễn Đặc trưng (`struct_active` & 9-dim Invariant) vs Khóa D1 (`dedup_keys`)
- **NB201:** Chuyển sang `struct_active` (đếm phép toán trên cạnh active, độ dài 19) nâng Spearman ở `n = 20 / 40 / 80 / 150` thêm `+0,077..+0,113` (ET) và `+0,067..+0,104` (RF), lên tới `0,897` (`CIFAR-100`) và `0,887` (`ImageNet16-120`). Tuy nhiên, kiểm tra của `auditor` trên các lớp tương đương khi cắt tỉa cạnh chết (`9.445` lớp trên `15.625` kiến trúc) phát hiện trong lớp `(2,0,0,0,2,0)`, kiến trúc `#173` (`val_true = 0,5468`) và `#1064` (`val_true = 0,5871`) lệch nhau **`+0,0403`** (spread tối đa `0,07467`) do lớp `BatchNorm2d` trong `InferCell` có bias `beta != 0`. Vì vậy, **KHÔNG** gộp khóa D1 theo active-pruned string: giữ nguyên `arch_string` (`15.625` khóa) làm `dedup_keys` trên NB201.
- **NB101:** Khóa **9 đặc trưng bất biến đẳng cấu** (`struct[:, 10:]`: `n_live..n_pool`, giảm từ `40.351` xuống `5.579` vector duy nhất), loại bỏ sai lệch do đánh số lại thứ tự nút (`live1..5, opeff1..5`) và cải thiện Spearman cỡ mẫu nhỏ (`+0,017..+0,063` tại `n = 20..40`).

---

### Trục (b): Chi tiết Thuật toán `V5-A / V5-B / V5-C`

#### 1. So sánh Surrogate Online (`ExtraTrees` vs `RandomForest`, `n_jobs=1, n_estimators=100, min_samples_leaf=2`)
Đo trung bình 10 seed với kích thước pool `M = 24`:
- **Độ trễ (Fit + Predict 24 ứng viên, `n = 20..150`):** `ET` mất `34,7–56,1 ms` (NB101: `39,0–60,2 ms`), nhanh hơn ~28% so với `RF` (`47,8–76,3 ms`; NB101: `60,3–68,6 ms`).
- **Spearman Online (`val_obs -> val_true`):**
  - `nb201_cifar100_200`: `raw` ET `0,223..0,540` / RF `0,402..0,740` vs **`struct_active` ET `0,714 / 0,798 / 0,863 / 0,897`** và **RF `0,740 / 0,812 / 0,854 / 0,886`**.
  - `nb201_imagenet16_120_200`: `raw` ET `0,220..0,574` / RF `0,404..0,763` vs **`struct_active` ET `0,738 / 0,789 / 0,856 / 0,887`** và **RF `0,769 / 0,806 / 0,850 / 0,881`**.
  - `nb101_cifar10_108`: `raw` ET `0,204..0,517` / RF `0,273..0,575` vs `struct (19d)` ET `0,560..0,777` / RF `0,586..0,785` (và `9d invariant` ET `0,500..0,762` / RF `0,561..0,770`).
  - `struct+raw` làm giảm hiệu năng ở `n = 20..40` (`-0,07..-0,16`), nên nhánh chính chỉ dùng `struct` (`struct_active` NB201 / `9-dim` NB101).
  - Khuyến nghị: dùng **`ExtraTreesRegressor`** cho `f_low` của `V5-A` (nhanh hơn 28%, rất mạnh trên `struct_active`) và **`RandomForestRegressor`** cho `f_high` của `V5-C` (ổn định hơn ET ở `n = 12..30`).

#### 2. Cross-Fidelity Surrogate (`(struct, val_obs_low) -> delta`) & Cổng OOF Online trong `V5-C`
Đo Spearman trên **top-30% ứng viên theo `val_low_obs`** (mô phỏng chính xác `Low-Archive` ở Promotion Gate) tại `n = 12 / 20 / 30 / 50`:
- `nb201_cifar100 (12e→200e)` (`val_low` thuần = `0,448`): `ET residual` `0,491..0,614`, **`RF residual` `0,517 / 0,545 / 0,590 / 0,660`** (vượt `ET/RF direct` ở `n = 12..20` và vượt `val_low` ở mọi `n`; `Ridge direct` đạt `0,690..0,834`).
- `nb201_imagenet16_120 (12e→200e)` (`val_low` thuần = `0,527`): `ET residual` `0,578..0,709`, **`RF residual` `0,589 / 0,657 / 0,694 / 0,751`** (vượt `val_low` ở mọi `n`).
- `nb101_cifar10 (36e→108e)` (`val_low` thuần = `0,752–0,757`): `ET residual` chỉ đạt `0,488–0,642`, `RF residual` đạt `0,612 / 0,647 / 0,703 / 0,726`. Nếu bật Cross-Fidelity mù quáng ở `n = 12..30` trên NB101 sẽ **thua chính `val_low`**!
- **Giải pháp chốt cho `V5-C`:** Luôn dùng `RF residual` (`(struct, val_obs_low) -> delta`) và chỉ kích hoạt dự đoán UCB khi thỏa **cổng 5-fold OOF Spearman online** (`n >= 16` và `oof_spearman(RF_residual) > oof_spearman(val_low)` trên chính `High-Archive`); ngược lại tự động fallback về xếp hạng `val_obs_low`.

#### 3. Bảng Siêu tham số & Toán học Ngân sách cho Đủ 8 Nhánh Pilot
- **Tham số chung cho mọi nhánh GA (`vanilla, d1, v5a_raw, v5a_struct, v5b_2stage, v5b_interleaved, v5c`):** `init_common(seed) = 10` kiến trúc duy nhất, `pop_size = 10` (Aging/FIFO), `tournament_size = 3`, `mutation_rate = 0,05`, `batch_size B = 2`, `pool_size M = 24`.
- **Tham số Surrogate:** `n_estimators = 100`, `min_samples_leaf = 2`, `n_jobs = 1`, `n_warmup = 16`, `beta = 0,5`, chọn lô lai `(1 argmax UCB + 1 random explore)`, `n_min_cf = 16` (cổng OOF), `f_low` refit mỗi `2` batch (`4` đánh giá low).
- **Khử lỗi tất định NB101:** Lưu/khôi phục `random.getstate()`/`setstate()` quanh `random.seed(sub_seed)` khi gọi `selfmade.nb101` + LRU cache `(code, tuple(ops)) -> arch_key` (~`400x` tăng tốc tra cứu lặp).

| Nhánh | NB201 (`12e→200e`, `B=15.200e` / `30.000e`) | NB101 (`36e→108e`, `B=8.208e` / `16.200e`) | Ghi chú công bằng |
|---|---|---|---|
| `vanilla` | `76` calls × `200e` = `15.200e` (ext: `150` = `30.000e`) | `76` calls × `108e` = `8.208e` (ext: `150` = `16.200e`) | Baseline gốc, không khử trùng D1 |
| `d1` | `76` calls × `200e` = `15.200e` (ext: `30.000e`) | `76` calls × `108e` = `8.208e` (ext: `16.200e`) | Baseline V4 mạnh nhất (khử trùng) |
| `v5a_raw`, `v5a_struct` | `76` calls × `200e` = `15.200e` (ext: `30.000e`) | `76` calls × `108e` = `8.208e` (ext: `16.200e`) | Chung `init_common`, `M=24`, `B=2` |
| `random_mf`, `v5b_2stage` | `r_low=0,30`: `380` low + `53` high = `15.160e` (`13,9%` prom) | `r_low=0,50`: `114` low + `38` high = `8.208e` (`33,3%` prom) | Ext: NB201 `750+105`; NB101 `225+75` |
| `v5b_interleaved`, `v5c` | `(n_init=10, k_init=2, L_low=14, k_prom=2)`: `360` low + `54` high = `15.120e` (`15,0%` prom) | `(n_init=10, k_init=2, L_low=6, k_prom=2)`: `112` low + `38` high = `8.136e` (`33,9%` prom) | Cùng nhịp `(L_low, k_prom)` để tách đúng hiệu ứng `struct` + CF |

---

### Trục (c): Hiệu năng CPU & RAM trên Windows 16 GB `venv37`

- **RAM:** Tổng dung lượng mảng của cả 6 archive là `570,32 MB`; RSS sau khi nạp đồng thời cả 6 là `646,1 MB` (đỉnh `794,2 MB`, từ nền `73,4 MB`). Dùng chung `hashes`/`raw`/`struct` giữa cặp Low–High của NB101 tiết kiệm thêm ~`255 MB`. Hoàn toàn an toàn trong mức `4–6 GB` RAM trống (với điều kiện tuyệt đối cấm `torch.load` `.pth`).
- **Thời gian chạy CPU:** Đo thực tế với `n_jobs=1` ở `B = 76 * E_high`: `v5b_2stage` `0,31s/seed`, `v5a_struct` `1,10s–2,59s/seed`, `v5c` (refit mỗi batch `2`) `11,40s–12,84s/seed` (~18 phút tổng cho 20 seed × 8 nhánh × 3 task). Khi áp dụng lịch **refit `f_low` mỗi 2 batch (`4` low evals)** cho `v5c`, tổng thời gian Pilot Base (`76 * E_high`) giảm còn **~10 phút** (và ~20–24 phút cho mức mở rộng `150 * E_high`).

---

### Trục (d): Định nghĩa Chỉ số Công bằng & Power Thống kê

#### 1. Công thức Chính xác cho Các Chỉ số Đánh giá
Cho chuỗi sự kiện đánh giá theo thứ tự `{(b_i, h_i, f_i, val_obs_i)}` với ngân sách tích lũy `b_i in (0, B_total]` (`b_0 = 0`, `b_{K+1} = B_total`), độ trung thực `f_i in {'low', 'high'}`:
1. **`final_true_val` (Primary):** Chọn $h^* = \arg\max_{h \in \text{High-Archive}} \bar{v}_{\text{obs,high}}(h)$ (trung bình các lần quan sát ở `E_high`; hòa thì ưu tiên kiến trúc vào `High-Archive` sớm hơn, rồi đến thứ tự hash; fallback `Low-Archive` chỉ khi `High-Archive` rỗng). Báo cáo `val_true_high(h*)`. Tuyệt đối không dùng oracle `val_true` khi chọn.
2. **`auac` (Primary) & `confirmed_high_auac` (Sensitivity):** Tích phân bậc thang chính xác trên `[0, B_total]`:
   $$\text{AUAC} = \frac{1}{B_{\text{total}}} \sum_{k=0}^{K} y_k \cdot (b_{k+1} - b_k), \quad y_0 = 0.0$$
   - Trong `auac` chính: khi `High-Archive(b_k)` khác rỗng, $\text{incumbent}(b_k) = \arg\max_{h \in \text{High-Archive}(b_k)} \bar{v}_{\text{obs,high}}(h)$; khi `High-Archive(b_k)` còn rỗng (Pha 1 của `random_mf`, `v5b_2stage`), $\text{incumbent}(b_k) = \arg\max_{h \in \text{Low-Archive}(b_k)} v_{\text{obs,low}}(h)$. Giá trị $y_k = \text{val\_true\_high}(\text{incumbent}(b_k))$.
   - Trong `confirmed_high_auac` (kiểm tra độ nhạy): giữ $y_k = 0.0$ cho tới khi `High-Archive(b_k)` khác rỗng, cô lập phần lợi thế chưa xác nhận ở Pha 1.
3. **`speedup_to_target` (Bắt buộc dùng `confirmed_high`):**
   - Mốc mục tiêu từng task từ Pilot `D1` (20 seed): `tau_med = median(D1 final_true_val)`, `tau_q25 = q25(D1)`, `tau_99pct = 0.99 * tau_med` (giá trị `tau` khóa cứng trước khi chạy Confirmatory Stage 3).
   - `b_hit(s, algo, tau)`: ngân sách `b_k <= B_total` sớm nhất mà **incumbent đã xác nhận ở `E_high`** đạt `val_true_high >= tau` (không tính incumbent chỉ mới đo `E_low` để tránh thưởng sớm cho 2-Stage MF trước khi chạy `E_high`).
   - Kiểm duyệt phải (Right-censoring): nếu không đạt trước `B_total`, đặt `hit = False` và `b_hit = B_total`. Luôn báo cáo `hit_rate` đi kèm `speedup_median = median(b_hit(D1)) / median(b_hit(algo))` (ghi rõ cận dưới `>=` hoặc `N/A` nếu trung vị bị kiểm duyệt) và `speedup_censored_mean = mean(b_hit(D1)) / mean(b_hit(algo))`.
4. **Chẩn đoán Cơ chế & Trục Thời gian Thực (Wall-Clock):** `unique_low`, `unique_high`, `online_pool_spearman` (tại `n = 20, 40, 80, 150`), `promotion_recall@10pct` và `@20pct` (tỉ lệ top-10%/20% `val_true_high` trong `Low-Archive` được nâng cấp lên `High-Archive`), `cpu_sec_per_seed`, và đường cong **Equal Simulated Wall-Clock Time** (`sim_time_sec` tới trần `B_time_total = median(D1 76-call time)` trên NB101 trong Pilot và cả NB201 ở Confirmatory).
5. **Suy diễn Thống kê & `test_accuracy` Report-Only:** Bootstrap ghép cặp 95% CI (`2.000` lần Pilot / `20.000` lần Confirmatory, `seed=0`), Wilcoxon signed-rank 2 phía (`zero_method="wilcox"`), hiệu chỉnh Holm-Bonferroni cho họ 2×2 (`m = 4`: `V5-A - D1`, `V5-B - D1`, `V5-C - V5-B`, `V5-C - V5-A`). Nhãn `test_true` chỉ được gắn ở bước xuất bảng tổng hợp cuối cùng.

#### 2. Ước lượng Power Thống kê (`n = 20` Pilot vs `n = 100 / 150 / 180` Confirmatory)
Dựa trên mô phỏng Monte Carlo trên archive sạch (`unpaired_diff_sd = 0,01124` NB201 C100; `0,00930` NB201 Img16; `0,00364` NB101) và độ lệch chuẩn ghép cặp thực đo V4.3 (`sd_paired ~ 0,0031`, `mde80 = 0,000641` tại `n = 180`), tính power kiểm định Wilcoxon (`ARE = 3/pi`) dưới hiệu chỉnh Holm-Bonferroni `m = 4` (`alpha_eff = alpha / 4`):

| Benchmark & Kịch bản | `sd_paired` | `n = 20` (Pilot, `a=0,05` / `0,01`) | `n = 100` (`a=0,05` / `0,01`) | `n = 150` (`a=0,05` / `0,01`) | `n = 180` (`a=0,05` / `0,01`) | `MDE80` (`n=20` → `n=180`, `a=0,05`) |
|---|---:|---:|---:|---:|---:|---:|
| **NB201 GO (`+0,0050`)** | `0,0080` | `0,592` / `0,385` | `1,000` / `0,999` | `1,000` / `1,000` | `1,000` / `1,000` | `0,00611` → `0,00204` |
| **NB201 GO (`+0,0050`)** | `0,0100` | `0,377` / `0,201` | `0,992` / `0,969` | `1,000` / `0,998` | `1,000` / `1,000` | `0,00764` → `0,00255` |
| **NB201 MF Lớn (`+0,0080`)** | `0,0100` | `0,841` / `0,682` | `1,000` / `1,000` | `1,000` / `1,000` | `1,000` / `1,000` | `0,00764` → `0,00255` |
| **NB101 GO (`+0,0010`)** | `0,0025` | `0,227` / `0,101` | `0,921` / `0,812` | `0,989` / `0,961` | `0,997` / `0,987` | `0,00191` → `0,00064` |
| **NB101 GO (`+0,0010`, V4.3 SD)** | `0,0031` | `0,138` / `0,053` | `0,744` / `0,551` | `0,914` / `0,799` | **`0,958` / `0,886`** | `0,00237` → **`0,00079`** |

**Kết luận Power:** Pilot `n = 20` **chỉ mang tính thăm dò** (chỉ đạt `5–23%` power cho `+0,0010` trên NB101). Để đạt power `>= 88,6%` cho ngưỡng GO mạnh `p_holm < 0,01` trên cả NB201 lẫn NB101 ở pha xác nhận, Stage 4 **bắt buộc dùng `n = 180` seed mới** (`20265001..20265180`).

---

### Trục (e): Ma trận Rủi ro & Biện pháp Chặn (Risk Register)

| # | Rủi ro | Tác động | Biện pháp giảm thiểu & Chốt kiểm toán |
|---|---|---|---|
| **R1** | **NB201 `InferCell` `BatchNorm2d` bias khi gộp D1** | Khử trùng theo `active_pruned_arch_string` gộp nhầm kiến trúc chênh tới `+0,0403..+0,0747`. | Dùng `struct_active` cho surrogate nhưng **giữ `arch_string` chuẩn (`15.625` khóa)** cho D1 `dedup_keys`. |
| **R2** | **Bất đối xứng 1-trial `12e` vs 3-trial `200e` & Winner's Curse** | `200e` có `trial_sd ~ 0,005`; chọn max dễ dính nhiễu dương làm lệch nhãn residual `delta`. | Chọn final bằng `mean(val_obs_high)`, `min_samples_leaf >= 2`, ghi log `val_obs - val_true`. |
| **R3** | **Tín hiệu `val_low` NB101 quá mạnh át Cross-Fidelity `n` nhỏ** | Trên NB101 top-30%, `val_low` đạt `0,755` Spearman trong khi ET residual tụt còn `0,49–0,64`. | Dùng `RF residual` + **cổng 5-fold OOF Spearman online** (fallback về `val_low` nếu OOF CF không vượt `val_low`). |
| **R4** | **Thiếu chọn lọc ở NB101 `36e→108e` nếu dùng `r_low = 0,30`** | Tỉ lệ rẻ `3x` khiến `r_low = 0,30` nâng cấp tới `77,9%`, mất tác dụng lọc. | Khóa `r_low = 0,50` trên NB101 (`114→38`, nâng cấp `33,3%–33,9%`), giữ `0,30` trên NB201. |
| **R5** | **Đảo ngược thứ hạng (Rank Reversal) trong Multi-Fidelity** | Mạng nhiều `skip_connect` lên nhanh ở `12e` nhưng bão hòa sớm ở `200e`. | Giữ tỉ lệ nâng cấp `>= 14%`, theo dõi `promotion_recall@10%/20%`, kiểm tra `V5-C` residual. |
| **R6** | **Thiên lệch AUAC / Speedup giữa 2-Stage MF và Interleaved/SF** | 2-Stage có thể ăn gian Speedup nếu tính điểm từ `Low-Archive` trước lần `E_high` đầu tiên. | Báo cáo cả `auac` & `confirmed_high_auac`; **bắt buộc dùng `confirmed_high` cho `Speedup-to-Target`**. |
| **R7** | **Sai lệch Equal-Epoch vs Equal Simulated Wall-Clock Time** | Mạng nhiều `conv3x3` chậm hơn/epoch so với mạng `skip_connect`. | Đo cả hai trục trên NB101 ngay ở Pilot (`tfrecord`) và bổ sung `nb201_train_times` ở Stage 3. |
| **R8** | **Chọn lọc quá khớp trên Pilot `n = 20` hoặc rò rỉ `test_accuracy`** | Pilot thiếu power (`14–59%`) dễ chọn nhầm nhánh theo nhiễu; rò rỉ test làm hỏng kết quả. | Dán nhãn `EXPLORATORY`, khóa `n = 180` seed mới ở Stage 3; kiểm toán tĩnh/động `test_accuracy` 0% tiếp xúc search. |
| **R9** | **Tràn RAM 16 GB / Chậm `NpzFile` / `n_jobs=-1` / `global random` NB101** | `torch.load` `.pth` (5 GB) gây OOM; `selfmade.nb101` phá tính tất định giữa các nhánh. | Cấm `torch.load`, nạp `.npz` 1 lần, `n_jobs=1`, bọc `random.getstate/setstate`, CRN băm tất định. |

---

### Trục (f): Xếp hạng Khả thi (`GO / Conditional GO / DEFER`)

| Hướng | Xếp hạng | Luận cứ ngắn gọn |
|---|---|---|
| **V5-B** (`Multi-Fidelity D1`) | **GO** | Đơn giản nhất, lợi thế toán học ngân sách 3×–16,7× rõ ràng, chạy `0,31s/seed`, rủi ro cài đặt gần bằng 0. |
| **V5-A** (`Online struct Surrogate + D1`) | **GO** | `struct_active` đạt `0,71–0,90` Spearman trên NB201 và `9d` đạt `0,50–0,77` trên NB101 (0 external prior), kiểm định nhân quả sạch vs `V5-A(raw)`. |
| **V5-C** (`MF + Cross-Fidelity RF Residual`) | **Conditional GO** | Khả thi và vượt trội trên NB201 (`12e→200e`), **với điều kiện bắt buộc** có cổng OOF Spearman bảo vệ NB101 và refit `f_low` mỗi 2 batch; tại Gate 1 chỉ giữ lên Confirmatory nếu vượt rõ cả `V5-A` và `V5-B`. |

---

## 3. Phân quyền File, Hợp đồng Dữ liệu & Sơ đồ Điều phối

### 3.1. Phân quyền Sở hữu File (Zero-Conflict Ownership)
- **`data-eng`:** `v5/__init__.py`, `v5/src/__init__.py`, `v5/tools/__init__.py`, `v5/tests/__init__.py`, `v5/src/data.py`, `v5/src/features_v5.py`, `v5/tests/test_data.py`, `v5_runs/cache/*`.
- **`algo-dev`:** `v5/src/budget.py`, `v5/src/operators.py`, `v5/src/surrogate.py`, `v5/src/algorithms.py`, `v5/tests/test_algorithms.py`.
- **`stats-runner`:** `v5/src/stats.py`, `v5/tools/run_pilot.py`, `v5/tests/test_stats.py`, `v5_runs/pilot_exploratory/*` (trừ `gate1_audit_report.json`), `docs/V5_FEASIBILITY_AND_ORCHESTRATION.md`, `docs/V5_PILOT_EXPLORATORY_REPORT.md`.
- **`auditor` (Read-only trên code sản xuất):** `v5/tests/test_audit_guards.py`, `v5_runs/pilot_exploratory/gate1_audit_report.json`.
- **Cách ly V1–V4:** Tuyệt đối 0 chỉnh sửa đối với `selfmade/`, `addons/`, `v4/`, `v4_runs/`, `eda_results/`, `datas/`.

### 3.2. Hợp đồng Dữ liệu Chính thức (Interface Contracts)
1. **`SearchSpaceData` (`v5/src/data.py`, frozen dataclass, KHÔNG chứa thuộc tính/hàm test):**
   - Trường bắt buộc: `task_id`, `benchmark` (`'nb201'|'nb101'`), `e_low`, `e_high`, `n_archs`, `hashes` (`(N,) <U128`), `hash_to_idx`, `dedup_keys` (`arch_string` cho NB201; `hashes` cho NB101), `raw`, `struct` (`19d struct_active` NB201; `9d invariant` NB101), `val_true_low`, `val_true_high`, `val_trials_low`, `val_trials_high`, `train_time_low`, `train_time_high` (`None` cho NB201 Pilot; có dữ liệu cho NB101 từ `nb101_train_times.npz`).
   - Phương thức CRN tất định: `observe(idx: int, fidelity: str, seed: int, visit_idx: int = 0) -> Tuple[float, Optional[float]]` dùng `k = sha256_u32(f"{seed}|{hashes[idx]}|{fidelity}|{visit_idx}") % n_valid_trials` để rút `(val_obs, train_time_obs)` từ cùng một trial mà không chạm RNG tìm kiếm.
2. **`load_report_only_test(task_id: str) -> ReportOnlyTestData` (`v5/src/data.py`):**
   - Chỉ được gọi bởi `v5/src/stats.py` / `v5/tools/run_pilot.py` sau khi search kết thúc; test tĩnh AST của `auditor` cấm `operators.py`, `surrogate.py`, `algorithms.py`, `budget.py` import hoặc tham chiếu tên hàm/cột test.
3. **`RunResult` (`v5/src/algorithms.py` → `v5/src/stats.py`):**
   - `seed`, `task_id`, `branch`, `budget_epochs_cap`, `budget_epochs_used`, `budget_time_used`, `init_hashes`, `events` (danh sách theo thứ tự thời gian: `step`, `hash`, `dedup_key`, `fidelity`, `epochs_cost`, `cum_epochs`, `time_cost`, `cum_time`, `val_obs`, `val_true_high`, `is_new_unique`), `pool_diagnostics` (`n_archive`, `pool_hashes`, `pred_mu`, `pred_std`, `pred_ucb`, `cf_used`), `selected_hash`, `cpu_search_sec`, `cpu_surrogate_sec`.

### 3.3. Sơ đồ Luồng Công việc (Mermaid Task DAG: Stage 0 → Stage 5)

```mermaid
flowchart TD
    S0A["Stage 0: data-eng (Archives, TFRecord 51s, .pth Probe, struct_active)"] --> S0X["Stage 0 Cross-Review (auditor + coordinator Synthesis)"]
    S0B["Stage 0: algo-dev (ET/RF Latency, CF Residual, Cache, Budget Math)"] --> S0X
    S0C["Stage 0: stats-runner (Fair Metrics, Power Holm-4, Risk Register, DAG)"] --> S0X
    S0D["Stage 0: auditor (V4/Gate01 Baseline Tests, Git Check, Checklist)"] --> S0X

    S0X --> S1A["Stage 1: data-eng (data.py, features_v5.py, nb101 cache, test_data.py)"]
    S0X --> S1B["Stage 1: algo-dev (budget, operators, surrogate, algorithms, test_algorithms.py)"]
    S0X --> S1C["Stage 1: stats-runner (stats.py, run_pilot.py, test_stats.py)"]
    S0X --> S1D["Stage 1: auditor (test_audit_guards.py: AST test isolation + V1-V4 clean)"]

    S1A --> S1G["Stage 1 Integration & Regression Gate (100% PASS in venv37)"]
    S1B --> S1G
    S1C --> S1G
    S1D --> S1G

    S1G --> S2["Stage 2: Exploratory Pilot (20 seeds: 50001..50020, 8 branches x 3 tasks)"]
    S2 --> S2A["Stage 2 Audit: Bit-exact Replay 2 Seeds + Budget Cap + Report Match"]
    S2A --> S2R["Output: docs/V5_PILOT_EXPLORATORY_REPORT.md + gate1_audit_report.json"]
    S2R --> DG1{"Decision Gate 1: MANDATORY STOP (User Approval)"}

    DG1 -- "Stop / Revise" --> END1["Closeout / Pivot Design"]
    DG1 -- "Approved" --> S3["Stage 3: Preregistration Lock (Frozen Code/Config Hashes, n=180 Seeds, tau, NB201 train_times)"]

    S3 --> S4["Stage 4: Confirmatory Run (180 Disjoint Seeds: 20265001..20265180)"]
    S4 --> S4A["Stage 4 Audit: Paired Wilcoxon + Holm-Bonferroni + Report-Only Test"]
    S4A --> DG2{"Decision Gate 2: GO / NO-GO Criteria"}
    DG2 --> S5["Stage 5: Final V5 Report & Closeout Bundle"]
```

---

## 4. Kế hoạch Chuyển tiếp sang Stage 1 & Tiêu chí Chốt

1. Sau khi `auditor` xác nhận `Stage 0 PASS` cho tài liệu này, Coordinator mở song song **Stage 1** cho cả 4 worker theo đúng danh sách sở hữu file ở Mục 3.1.
2. Mọi unit test trong `v5/tests/` và bộ hồi quy `v4/tests/test_gate01_*.py`, `v4/tests/test_v45_nb201_features.py` phải **PASS 100%** trong `.\venv37\Scripts\python.exe` trước khi mở Stage 2.
3. Kết thúc Stage 2 (`20` seed `50001..50020`) và hậu kiểm `gate1_audit_report.json` PASS → **DỪNG BẮT BUỘC tại Decision Gate 1** để người dùng xem xét số liệu Pilot và quyết định cấu hình khóa cho Stage 3.
