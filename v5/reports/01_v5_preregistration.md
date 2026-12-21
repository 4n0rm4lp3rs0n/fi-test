# 01 – Preregistration V5: Structure-Aware & Multi-Fidelity Genetic Algorithm trong NAS (FROZEN)

**Trạng thái:** **FROZEN TRƯỚC KHI CHẠY STAGE 4 CONFIRMATORY (2026-12-17)**  
**Chứng thực khóa:** [preregistration_lock.json](file:///f:/vinh/vscs/fi/v5/configs/preregistration_lock.json) (`SHA-256 = 564a9c4204e49f2a8979352b52128f911420f5d467aa1fa5ca08469de96490d1`, `21/21` file PASS)  
**Cấu hình đóng băng:** [confirmatory_v5.json](file:///f:/vinh/vscs/fi/v5/configs/confirmatory_v5.json) (`SHA-256 = 2be9e7450c45cd5dc20a4805f46c51d668fc7d5a6232a5020809bb0d22230eb5`)  
**Tình trạng mù (Blindness Guarantee):** **0 seed trong dải Confirmatory (`20265001..20265180`) đã được chạy.** Toàn bộ smoke test chỉ dùng seed nháp `99001, 99002` trong thư mục tạm đã tự hủy.

---

## 1. Câu hỏi Nghiên cứu & Giả thuyết Preregistered

1. **Câu hỏi chính (Ma trận Ablation 2×2 trên cả 3 task sạch):** Dưới cùng tổng ngân sách **Equal Total Epochs** (`76 × E_high`) và kiểm chứng lại theo **Equal Simulated Wall-Clock Time**, việc bổ sung:
   - **Online Structure-Aware Surrogate (`V5-A struct`)** (không external prior, tự học trực tuyến trên `19d struct_active` của NB201 hoặc `9d invariant struct` của NB101),
   - **Interleaved Multi-Fidelity (`V5-B interleaved`)**,
   - **Multi-Fidelity Structure-Aware GA kết hợp Cross-Fidelity Residual Surrogate (`V5-C`)**,
   có cải thiện rõ rệt **Final True Validation** và/hoặc **Speedup-to-Target** so với baseline mạnh nhất từ V4 (**`D1`**) hay không?
2. **Câu hỏi phân rã cơ chế (Mechanism Decomposition):** Đóng góp của `V5-C` đến từ tầng lọc `E_low` bằng `f_low(struct)` (**`V5-B + struct_low`**, tắt Cross-Fidelity `f_high`) hay thực sự cần thêm tầng nâng cấp Cross-Fidelity Residual `f_high` (`(struct, val_obs_low) -> delta`) kèm cổng OOF?

---

## 2. Seed Độc lập, Tiêu chuẩn Ngân sách & Thời gian Huấn luyện Thật

- **Bộ seed Confirmatory (`n = 180`):** `20265001..20265180` (tách rời 100% khỏi Exploratory Pilot `50001..50020`, `0` giao nhau). Mỗi seed khởi tạo đúng cùng `init_common(space, seed, n_init=10)` cho cả 8 nhánh và dùng CRN băm tất định `sha256_u32(f"{seed}|{dedup_keys[idx]}|{fidelity}|{visit_idx}") % n_valid_trials`.
- **3 Task chuẩn & Hai trục ngân sách bắt buộc (`require_train_times = True`):**
  1. **`nb201_cifar100`** (`12e → 200e`): `B_total = 15.200 epochs` (`76 × 200e`). Dữ liệu thời gian GPU thật từ `v5_runs/cache/nb201_train_times.npz` (`12e`: min `65,07s`, median `218,05s`, max `415,30s`; `200e`: min `1.084,46s`, median `3.591,51s`, max `6.921,66s`; `max_abs_val_err <= 2,98e-8`).
  2. **`nb201_imagenet16_120`** (`12e → 200e`): `B_total = 15.200 epochs` (`76 × 200e`). `nb201_train_times.npz` (`12e`: min `197,42s`, median `661,58s`, max `1.260,02s`; `200e`: min `3.290,26s`, median `10.896,65s`, max `21.000,33s`; `max_abs_val_err <= 1,49e-8`).
  3. **`nb101_cifar10`** (`36e → 108e`): `B_total = 8.208 epochs` (`76 × 108e`). `nb101_train_times.npz` từ `datas/nasbench_full.tfrecord` (`36e`: min `97,96s`, median `536,24s`, max `1.851,98s`; `108e`: min `284,50s`, median `1.560,52s`, max `5.521,80s`; `max_abs_val_err = 2,98e-8`).
- **Trục Equal Simulated Wall-Clock Time:** Trên mỗi task, lấy ngưỡng `B_time_total = median_s(budget_time_used(D1))` trên 180 seed Confirmatory, rồi chấm lại `final_true_val_time`, `auac_time`, `confirmed_high_auac_time`, và `speedup_to_target_time` cho mọi nhánh khi bị cắt đúng tại `B_time_total`.

---

## 3. Tám Nhánh Thực nghiệm & Siêu tham số Đóng băng

| # | Tên nhánh | Mô tả chính xác | Ngân sách & Lịch trình |
|---|---|---|---|
| 1 | `vanilla` | Baseline GA gốc ở `E_high` (không khử trùng D1) | `76 × E_high` |
| 2 | `d1` | Baseline V4 mạnh nhất: GA + khử trùng D1 ở `E_high` | `76 × E_high` |
| 3 | `random_mf` | Lấy mẫu ngẫu nhiên ở `E_low` rồi nâng cấp top theo `val_obs_low` | NB201 `380L+53H`; NB101 `114L+38H` |
| 4 | `v5a_raw` | `V5-A` dùng `ExtraTrees` online trên đặc trưng `raw` (`30d` / `26d`) | `76 × E_high` |
| 5 | `v5a_struct` | `V5-A` dùng `ExtraTrees` online trên `struct` (`19d struct_active` / `9d inv`) | `76 × E_high` |
| 6 | `v5b_interleaved` | Multi-Fidelity D1 xen kẽ (nâng cấp theo `val_obs_low`) | NB201 `360L+54H`; NB101 `112L+38H` |
| 7 | `v5b_struct_low` | `V5-B interleaved` + tầng 0 `f_low(struct)` (`use_cf=False`) | NB201 `360L+54H`; NB101 `112L+38H` |
| 8 | `v5c` | `V5-B interleaved` + `f_low(struct)` + tầng 2 `RF residual` + cổng OOF | NB201 `360L+54H`; NB101 `112L+38H` |

- **Siêu tham số đóng băng (`AlgorithmConfig`):** `n_init=10`, `pop_size=10` (Aging/FIFO), `tournament_size=3`, `mutation_rate=0.05`, `batch_size=2`, `pool_size=24`, `n_estimators=100`, `min_samples_leaf=2`, `n_jobs=1`, `n_warmup=16`, `beta=0.5`, `v5a_model_type="et"`, `v5c_low_model_type="et"`, `v5c_high_model_type="rf"`, `v5c_low_refit_batches=2`, `n_min_cf=16`, `oof_folds=5`, `r_low_nb201=0.30`, `r_low_nb101=0.50`, `k_init=2`, `l_low_nb201=14`, `l_low_nb101=6`, `k_prom=2`.
- **NB201 D1 `dedup_keys`:** Giữ chuẩn `arch_string` (`15.625` khóa); đặc trưng surrogate dùng `struct_active` (`19d`). NB101 `struct`: dùng `9d` bất biến đẳng cấu.

---

## 4. Ngưỡng Target Khóa từ Pilot, Họ Giả thuyết & Tiêu chí Quyết định

### 4.1. Ngưỡng `Speedup-to-Target` Đã Khóa (`locked_targets` từ Pilot `D1`)
*(Tính bằng `confirmed_high` `b_hit` trên cả hai trục Equal-Epoch và Equal-Time, có xử lý right-censoring tại `B_total` / `B_time_total` và báo cáo kèm `hit_rate`.)*

| Task | `tau_med` | `tau_q25` | `tau_99pct` |
|---|---:|---:|---:|
| `nb201_cifar100` | `0.7302333414554596` | `0.7218250036239624` | `0.722931008040905` |
| `nb201_imagenet16_120` | `0.46025000512599945` | `0.45395833253860474` | `0.45564750507473945` |
| `nb101_cifar10` | `0.9439603388309479` | `0.941089078783989` | `0.9345207354426384` |

### 4.2. Kiểm định Thống kê & Hai Họ Holm-Bonferroni (`m = 4` riêng biệt)
- **Thống kê ghép cặp:** `n_boot = 20.000` (`boot_seed = 0`, percentile 95% CI), Wilcoxon signed-rank 2 phía (`zero_method="wilcox"`).
- **Họ 1 — Primary 2×2 Family (`m = 4`, hiệu chỉnh Holm trên endpoint chính `final_true_val` & kiểm chứng `final_true_val_time`):**
  1. `v5a_struct - d1`
  2. `v5b_interleaved - d1`
  3. `v5c - v5b_interleaved`
  4. `v5c - v5a_struct`
- **Họ 2 — Mechanism Decomposition Family (`m = 4`, hiệu chỉnh Holm riêng):**
  1. `v5b_struct_low - v5b_interleaved` (đóng góp thuần của `f_low(struct)`)
  2. `v5c - v5b_struct_low` (đóng góp tăng thêm thuần của tầng Cross-Fidelity `f_high` + cổng OOF)
  3. `v5a_struct - v5a_raw` (đóng góp của `struct` vs `raw` ở cỡ mẫu online)
  4. `v5b_interleaved - random_mf` (đóng góp của tiến hóa ở `E_low` vs lấy mẫu ngẫu nhiên)
- **Endpoints phụ khác:** `auac`, `confirmed_high_auac`, `auac_time`, `confirmed_high_auac_time`, `unique_low`, `unique_high`, `online_pool_spearman`, `promotion_recall@10%/20%`, `cf_active_frac`, `cpu_sec_per_seed`.

### 4.3. Tiêu chí GO / NO-GO & Quy tắc Tối giản (Parsimony Rule)
- **NB201 (`CIFAR-100`, `ImageNet16-120`):**
  - **Strong GO:** Tăng trung bình ghép cặp `>= +0,0050` với 95% CI hoàn toàn dương và `holm_p < 0,01` **HOẶC** `Speedup-to-Target >= 1,5×` mà không làm giảm `final_true_val` (đạt trên cả Equal-Epoch lẫn Equal-Time).
  - **NO-GO:** Lợi ích `< +0,0020` và `Speedup < 1,2×`.
- **NB101 (`CIFAR-10`):**
  - **Strong GO:** `Speedup-to-Target >= 1,5×` (trên `tau_med` hoặc `tau_q25` ở cả Equal-Epoch & Equal-Time) **VÀ** tăng `final_true_val >= +0,0010` với 95% CI hoàn toàn dương và `holm_p < 0,01`.
  - **NO-GO:** Không đạt cải thiện rõ cả về tốc độ hội tụ lẫn `final_true_val`.
- **Parsimony Rule (Chống phức tạp hóa vô ích):** Chỉ chọn `v5c` là kiến trúc khuyến nghị cuối nếu `v5c` chứng minh được lợi ích tăng thêm rõ ràng trước các thành phần đơn giản hơn (`v5b_interleaved` và `v5b_struct_low`); ngược lại ưu tiên phương án đơn giản nhất (`v5b_interleaved` hoặc `v5b_struct_low`).

---

## 5. Kỷ luật Bảo mật `test_accuracy` & Bảng Khóa SHA-256

- **Tường lửa `test_accuracy`:** Mọi module tìm kiếm (`data.py::SearchSpaceData`, `features_v5.py`, `budget.py`, `operators.py`, `surrogate.py`, `algorithms.py`) và tệp cache (`nb201_train_times.npz`, `nb101_train_times.npz`) đều bị kiểm toán tĩnh AST + runtime cấm hoàn toàn tiếp xúc nhãn test (`ori-test`, `x-test`, `test_accuracy`). Nhãn test chỉ được nạp post-hoc bởi `stats.py::attach_report_only_test` sau khi mọi hạt giống đã chạy xong.
- **Môi trường & Git Baseline Khóa:** `git_head = 493a73024ff5f86862cc99c757a80a454ef46a13`, Python `3.7.9`, numpy `1.21.6`, pandas `1.3.5`, scipy `1.7.3`, sklearn `1.0.2`, tensorflow `1.15.0`.

| Nhóm / File Đã Khóa | SHA-256 |
|---|---|
| `v5/configs/confirmatory_v5.json` | `2be9e7450c45cd5dc20a4805f46c51d668fc7d5a6232a5020809bb0d22230eb5` |
| `v5/src/algorithms.py` | `eea34c67327f58581d36cd0d7f9e2e09a7425663073f5155b60b2a84b93d539b` |
| `v5/src/budget.py` | `d2c2e7cbe0f47491cf9e1bdf792d3628e316d2bc626163f5e654274dc758b379` |
| `v5/src/data.py` | `b9cac4254e50c9d6292c32972d0a84e5fc996bb00157a00afb5822f72d08ad51` |
| `v5/src/features_v5.py` | `59d58d1758676cc7787857d330c187fdbaa34fcb96a5e56c2ead6694b8cf9a65` |
| `v5/src/operators.py` | `af0b884c5c686ac89beae6c5ad8fbf4b1d27dfee3bdeb99898a9ee75057c7cd4` |
| `v5/src/stats.py` | `f3ac1e656aa2fefb90a9c5d8f5cc9d6c0a023ed69c809cc649f5dc7490b3ef24` |
| `v5/src/surrogate.py` | `02f7b828fc7b11a7d29da36219c13e118cd9d7b12c08577632a9fa76551d6558` |
| `v5/tools/extract_nb201_train_times.py` | `8f9b9835fc16417dc7b9a5010bdf3205ab0807c1b49511718272d51bddd5f0ff` |
| `v5/tools/run_confirmatory.py` | `b76c9637653c6cfe5282fc08bcd4e1c51e62a529652c8bef17b66e81b7513d23` |
| `v5_runs/cache/nb201_train_times.npz` | `c38e0eb83fde7cb9efb3e6f44df5e0133e7d9425a8e28f929c622f47c82ac924` |
| `v5_runs/cache/nb101_train_times.npz` | `fcc89a42786fd8dd86f45a2f9ebde75e5e999e757b3e93a1d9c4f5a1ffe70c18` |
| `v5_runs/cache/nb101_report_only_test.npz` | `8e6b52b4582e28382247cc1235a068058a331ab5ea0600c1d04f13fa869c15ec` |
| `v5_runs/pilot_exploratory/pilot_summary.json` | `c540ec65612d8addd335ec2dadc47d814402b6907b8f1fd7dda0438e8ed08b26` |
| `eda_results/nb201_full_accuracy_by_arch.csv` | `81a76a843edf7405d04003ef4812767505fbe47b4775da02d2f9f81ee791b143` |
| `v4_runs/gate01/nb201_cifar100_12/features.npz` | `af3bdebc575ae6d88558706b6f17ecbcfc729a0f6a0351393a3a44ea2b5a6993` |
| `v4_runs/gate01/nb201_cifar100_200/features.npz` | `ab27dc9747ab51761410c51f13292e6ec9e3346e59f9c638756672939bdddbab` |
| `v4_runs/gate01/nb201_imagenet16_120_12/features.npz` | `e4ad32ab1c890b961cbbee36c4058fbda2ded712bda4f2d3615699b256cfba0e` |
| `v4_runs/gate01/nb201_imagenet16_120_200/features.npz` | `76027ca620584c8c5751a95334655f7deefb2f4eb4c475e7ca41fd7109a84b7c` |
| `v4_runs/gate01/nb101_cifar10_36/features.npz` | `c42e0aa2afd8af6e7338211ae5e15b76b5c4f150990fdba03ab96f6204805c97` |
| `v4_runs/gate01/nb101_cifar10_108/features.npz` | `31bc445db57cdd8d3fa32712d46ddbded58acc23fbfc76f122cecbec76a89555` |

---

## 6. Lệnh Thực thi Stage 4 & Dự toán Thời gian Chạy

- **Kiểm tra khóa trước khi chạy:**
  ```powershell
  .\venv37\Scripts\python.exe v5/tools/run_confirmatory.py --verify-lock-only
  ```
- **Chạy Stage 4 Confirmatory (có hỗ trợ resume từng seed):**
  ```powershell
  .\venv37\Scripts\python.exe -u v5/tools/run_confirmatory.py
  ```
- **Dự toán thời gian chạy (`180` seeds × `8` branches × `3` tasks = `4.320` runs):**
  Dựa trên tốc độ đo thực tế của `v5b_struct_low` (`4,94s/seed` trên `nb201_cifar100`, `4,37s/seed` trên `nb201_imagenet16_120`, `1,81s/seed` trên `nb101_cifar10`) cộng với Pilot `7` nhánh còn lại:
  - `nb201_cifar100`: `~17,5s/seed` × `180` ≈ **`52,5 phút`**
  - `nb201_imagenet16_120`: `~16,5s/seed` × `180` ≈ **`49,5 phút`**
  - `nb101_cifar10`: `~13,2s/seed` × `180` ≈ **`39,6 phút`**
  - **Tổng thời gian dự kiến Stage 4 (single-process, checkpoint per-seed):** **`~140–150 phút` (~2,3–2,5 giờ)**.
