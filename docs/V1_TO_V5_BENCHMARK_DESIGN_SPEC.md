# THIẾT KẾ THỰC NGHIỆM THỐNG NHẤT V1 → V5 (UNIFIED BENCHMARK SPEC)

**Phiên bản thiết kế:** `v1.0-spec` (Đã thống nhất qua quy trình thẩm định `/grill-me`, chưa thực thi)  
**Ngày lập:** 2026-12-25  
**Nguồn yêu cầu gốc:** [output-reqs](../output-reqs)  
**Nguyên tắc bảo toàn:** Cách ly **100%** khỏi mã nguồn & dữ liệu đóng băng của V1–V5 (`selfmade/`, `addons/`, `v4/`, `v5/`, `v4_runs/`, `v5_runs/`). Khóa `v5/configs/preregistration_lock.json` (`21/21` file SHA-256) giữ nguyên bất biến.

---

## 1. Mục tiêu & Phạm vi Thực nghiệm

Thực hiện một bộ thực nghiệm đối chứng công bằng, trọn vẹn và tái lập 100% cho **toàn bộ tiến trình 5 phiên bản nghiên cứu (`Vanilla` + `V1 → V5`)** trên cùng một khung giao thức, cùng một ngân sách và trên một bộ **302 hạt giống (seed) ngẫu nhiên mới hoàn toàn**:

1. **Phần "Bề ngoài" (Demo trực quan `1` seed độc lập — NB201 `CIFAR-100` & `ImageNet16-120`):**
   - Trình bày rõ kiến trúc thắng cuộc, độ chính xác (kèm **giá trị từng trial thật**, trung bình validation và test report-only), thời điểm tìm ra (epoch tích lũy & thứ tự lần đánh giá), và toàn bộ tài nguyên hao tổn (CPU thật, GPU mô phỏng, số epoch, số kiến trúc duy nhất).
2. **Phần "Bên trong" (`1` seed độc lập riêng + `300` seed thống kê độc lập — NB101 `CIFAR-10` & NB201 `CIFAR-100`, `ImageNet16-120`):**
   - Đánh giá sâu toàn bộ các độ đo phân tích và kiểm định thống kê ghép cặp (Spearman, Wilcoxon, Bootstrap 95% CI, Holm-Bonferroni, AUAC, Speedup-to-Target, Unique/Duplicate Rate, Regret/Percentile, Equal-Epoch & Equal Simulated Wall-Clock Time), **bắt buộc đi kèm bảng chú thích giải thích rõ từng độ đo dùng để đo cái gì và thể hiện điều gì**.

---

## 2. Sáu Nhánh Thuật toán & Khung So sánh Công bằng

### 2.1. Khung chuẩn chung cho cả 6 nhánh (100% công bằng)
Để loại bỏ mọi sai lệch do khác kích thước quần thể hay điểm xuất phát giữa các thời kỳ lịch sử, cả 6 nhánh đều chạy trên **đúng cùng 1 khung đánh giá**:
- **Quần thể & khởi tạo chung:** `pop_size = 10` (Aging FIFO), `n_init = 10` (dùng đúng cùng tập `init_common(space, seed, n_init=10)` cho mọi nhánh trong cùng một seed), `tournament_size = 3`, `mutation_rate = 0,05`.
- **CRN tất định (Common Random Numbers):** Mọi lần đánh giá quan sát `(val_obs, train_time_obs)` rút từ `v5.src.data.SearchSpaceData.observe(idx, fidelity, seed, visit_idx)` bằng hàm băm tất định `sha256_u32(...) % n_valid_trials` — không bị nhiễu chéo bởi thứ tự gọi RNG.
- **Cùng trần ngân sách (`76 × E_high`):**
  - NB201 `CIFAR-100` (`12e → 200e`): `B_total = 15.200 epochs` + cắt trục **Equal Simulated Wall-Clock Time** tại `B_time_total = median_s(budget_time_used(V3/D1))` *(và đối chiếu thêm với `Vanilla`)*.
  - NB201 `ImageNet16-120` (`12e → 200e`): `B_total = 15.200 epochs` + trục **Equal Simulated Wall-Clock Time**.
  - NB101 `CIFAR-10` (`36e → 108e`): `B_total = 8.208 epochs` + trục **Equal Simulated Wall-Clock Time**.
- **Tường lửa `test_accuracy` Report-Only:** Cấm tuyệt đối mọi module tìm kiếm/surrogate nhập hoặc đọc nhãn `test` (`ori-test`, `x-test`, NB101 `test_accuracy`). Nhãn test chỉ được gắn hậu kiểm sau khi toàn bộ lượt chạy kết thúc.

### 2.2. Đại diện tốt nhất của từng phiên bản (6 nhánh)

| # | Mã nhánh | Đại diện chính thức | Cơ chế cốt lõi & Ghi chú cài đặt sạch (trong `benchmark_v1_v5/`) |
|---|---|---|---|
| **0** | `vanilla` | **Baseline gốc** | GA chuẩn ở `E_high` (`76` calls), không khử trùng D1, không FI/Surrogate. |
| **1** | `v1_guided` | **V1 (Guided gốc)** | Chạy nguyên cơ chế `FeatureImportance` + `Guidance` + `guided_crossover/mutation` của `selfmade/nb101.py` & `selfmade/nb201.py` (kích hoạt sau warmup `n = 16`), bọc evaluator nhẹ đọc trực tiếp từ `SearchSpaceData` (tuyệt đối không dùng `torch.load` mở `.pth` 5 GB). Ghi chú trung thực nếu nhánh NB101 giữ hành vi gốc của `selfmade/nb101.py`. |
| **2** | `v2_screen` | **V2 (`v2_screen_adapt`)** | Chạy cơ chế Empirical-Bayes shrinkage + RF screening `v2_screen_adapt` (NB101 dùng logic `addons/guided_v2.py`; NB201 xây **adapter sạch tương đương trên không gian 6 cạnh categorical** bên trong `benchmark_v1_v5/` mà không sửa `addons/`). |
| **3** | `v3_d1` | **V3 (`D1`)** | GA + khử trùng đẳng cấu (`k = 1, m = 6`) theo `Canonical Hash` (NB101) / `arch_string` (NB201) ở `E_high` (`76` calls). |
| **4** | `v4_verif` | **V4 (`V4.2 B_requery`)** | `68` search calls D1 + `8` verification calls kiểm chứng lại top 4 finalist (mỗi finalist đo thêm 2 lần bằng CRN thực tế `visit_idx` tăng dần, chọn kiến trúc thắng cuộc theo `mean(val_obs_high)`) = tổng đúng `76` calls (`76 × E_high`). |
| **5** | `v5_struct_low` | **V5 (`v5b_struct_low`)** | Nhà vô địch tối giản của V5: Interleaved Multi-Fidelity D1 + Online `ExtraTrees(struct)` + `UCB (beta = 0,5)` + `1 Explore` ở tầng `E_low` (`NB201: 360L + 54H = 15.120e`; `NB101: 112L + 38H = 8.136e`; `19d struct_active` NB201 / `9d invariant` NB101). |

---

## 3. Chiến lược Sinh & Khóa `302` Seed Ngẫu nhiên Thật

- **Nguồn sinh ngẫu nhiên thật:** Sử dụng OS entropy (`secrets.randbelow(2**31 - 1)` trong Python chuẩn) để sinh **302 số nguyên dương 32-bit ngẫu nhiên thật, đôi một khác nhau**.
- **Kiểm tra tách rời tuyệt đối (`0` trùng lặp):** Tự động kiểm tra giao bằng rỗng với toàn bộ tập seed đã từng dùng trong dự án:
  - Seed V1–V4 lịch sử (`0..1000`, seed V3 `primary/confirm`, seed V4.1–V4.3 `SeedSequence(20261210)`),
  - V5 Exploratory Pilot (`50001..50020`),
  - V5 Confirmatory (`20265001..20265180`),
  - V5 Walkthrough Demo & Smoke tests (`99001..99999`).
- **Phân bổ `302` seed tách biệt hoàn toàn (khóa cứng vào `benchmark_v1_v5/configs/seed_manifest.json` trước khi chạy):**
  1. **`seed_external` (`1` seed — chỉ số `0`):** Dùng **riêng cho Phần "Bề ngoài"** trên NB201 (`CIFAR-100` & `ImageNet16-120`) → `1 × 6 × 2 = 12 runs`.
  2. **`seed_internal_single` (`1` seed — chỉ số `1`):** Dùng **riêng cho Phần "Bên trong — 1 Seed"** trên cả 3 bài toán (`NB101 CIFAR-10`, `NB201 CIFAR-100`, `NB201 ImageNet16-120`) → `1 × 6 × 3 = 18 runs`.
  3. **`seeds_internal_300` (`300` seeds — chỉ số `2..301`):** Dùng **riêng cho Phần "Bên trong — 300 Seeds"** trên cả 3 bài toán → `300 × 6 × 3 = 5.400 runs`.
- **Tổng quy mô thực nghiệm chính thức:** `12 + 18 + 5.400 = 5.430 runs` (không giao nhau giữa 3 nhóm seed!).

---

## 4. Đặc tả Chi tiết Đầu ra Bắt buộc

### 4.1. Phần "Bề ngoài" (`seed_external` — `1` seed độc lập, NB201 `CIFAR-100` & `ImageNet16-120`)
Cho mỗi dataset NB201 (`CIFAR-100` và `ImageNet16-120`) và mỗi nhánh trong 6 nhánh (`vanilla`, `v1_guided`, `v2_screen`, `v3_d1`, `v4_verif`, `v5_struct_low`), xuất bảng chi tiết gồm đầy đủ các cột sau:

| Nhóm thông tin | Cột xuất cụ thể | Cách tính / Định nghĩa chính xác |
|---|---|---|
| **Kiến trúc tốt nhất** | `selected_idx`, `selected_hash` (mã genome) | Kiến trúc có `mean(val_obs_high)` cao nhất mà thuật toán chọn (không dùng oracle lúc search). |
| **Validation từng trial & trung bình** | `val_obs_200e`, **`val_trials_200e` (danh sách từng trial thật)**, `n_trials`, `val_true_200e` (mean), `trial_sd` | Ví dụ: `val_trials_200e = [0.7274, 0.7346, 0.7306]` (`n = 3`), đánh dấu rõ trial được quan sát (`val_obs`), `mean = 0.73087`, `sd = 0.00361` — cho thấy minh bạch biến thiên giữa các lần train và *winner's curse*. |
| **Test (Report-Only)** | `test_ori_200e`, `test_x_200e`, **Cross-Dataset `ori-test` (`CIFAR-10`, `CIFAR-100`, `ImageNet16-120`)** | Gắn hậu kiểm từ `eda_results/nb201_full_accuracy_by_arch.csv`; kèm kiểm tra năng lực tổng quát hóa sang 2 dataset còn lại của NB201 (gồm cả `CIFAR-10`). |
| **Vị trí toàn cục** | `regret` (`global_max − val_true`), `rank / 15.625` (`top_pct`) | Chỉ số bất biến thang đo giúp nhìn tổng thể cả 2 dataset NB201. |
| **Thời điểm tìm được** | **`found_at_cum_epochs`**, `found_at_eval_step`, `found_at_high_idx` | **Tổng ngân sách epoch tích lũy (`cum_epochs`)** tại lần đánh giá `E_high` đầu tiên phát hiện ra kiến trúc thắng cuộc (công bằng tuyệt đối giữa Single-Fidelity và Multi-Fidelity), kèm bước thứ mấy (`step`) và lần `E_high` thứ mấy. |
| **Tài nguyên hao tổn** | `total_epochs_used`, `unique_low / unique_high`, **`cpu_search_sec`** (thời gian tra + chạy + fit surrogate), **`gpu_sim_sec` & `gpu_sim_hours`** (`budget_time_used` thật từ benchmark) | Tách bạch rõ chi phí chạy trên CPU của máy và chi phí huấn luyện GPU mô phỏng thực tế. |

### 4.2. Phần "Bên trong" (`seed_internal_single` [1 seed] & `seeds_internal_300` [300 seeds] — NB101 `CIFAR-10` + NB201 `CIFAR-100`, `ImageNet16-120`)

#### A. Bảng Chú thích Giải thích Độ đo Bắt buộc (đặt ngay đầu báo cáo)
Mọi độ đo xuất hiện trong bảng kết quả đều đi kèm chú thích 2 phần: **(1) Dùng để đo cái gì?** và **(2) Thể hiện điều gì (cao/thấp tốt hay xấu)?**

| Độ đo | Dùng để đo cái gì? | Thể hiện điều gì? |
|---|---|---|
| **`Final Observed Val` (`val_obs`)** | Điểm validation 1 trial (hoặc trung bình số lần đo của thuật toán) tại mạng thắng cuộc. | Con số duy nhất thuật toán *nhìn thấy* để ra quyết định. |
| **`Val Trials` & `Final True Val` (`val_true`)** | Danh sách toàn bộ trials thật (`1–3` trials) và trung bình validation thật của mạng thắng cuộc trong benchmark. | Chất lượng thật đã khử nhiễu ngẫu nhiên; **càng cao càng tốt** (chỉ số chính đánh giá chất lượng). |
| **`Winner's Curse Gap` (`val_obs − val_true`)** | Độ chênh giữa điểm quan sát và điểm thật của mạng thắng cuộc. | Đo mức độ "ăn may nhiễu dương" khi chọn cực đại; **càng gần `0` càng tin cậy** (kỳ vọng `V4.2` giảm được độ lệch này). |
| **`Test Accuracy (Report-Only)`** | Độ chính xác thật trên tập kiểm thử độc lập (`ori-test`, `x-test`, NB101 `test_accuracy`). | Kiểm chứng kiến trúc tìm được có tổng quát hóa thật không (không bị overfit tập validation). |
| **`Regret` & `Top Percentile`** | `global_max − val_true` và thứ hạng phần trăm trong toàn không gian (`15.625` hoặc `423.624` mạng). | Cho biết mạng tìm được còn cách đỉnh tuyệt đối bao xa; **càng nhỏ càng tốt** (so sánh xuyên dataset). |
| **`AUAC` & `Confirmed-High AUAC`** | Diện tích dưới đường cong chất lượng theo ngân sách `[0, B_total]` (bản `Confirmed-High` chỉ tính khi đã xác nhận ở `E_high`). | Đo chất lượng **toàn hành trình** (thưởng cho thuật toán tìm ra mạng tốt sớm, không chỉ ở bước cuối); **càng cao càng tốt**. |
| **`Speedup-to-Target` (`tau_med / tau_q25 / tau_99pct`) + `Hit%`** | Tỉ số ngân sách mà Baseline cần chia cho ngân sách nhánh xét cần để đạt cùng mốc `val_true` (tính bằng `confirmed_high`, có right-censoring tại `B_total`). | Cho biết nhánh đó **nhanh hơn bao nhiêu lần** (tiết kiệm bao nhiêu % thời gian GPU); `> 1,0×` là nhanh hơn, kèm `% seed` chạm đích. |
| **`Unique Explored (L / H)` & `Duplicate Rate`** | Số mạng duy nhất đã đánh giá ở `E_low` / `E_high` và tỷ lệ đánh giá trùng lặp. | Giải thích *tại sao* V1/V2 kém (trùng lặp cao) còn V3–V5 mạnh (mở rộng vùng khám phá). |
| **`Online Surrogate Spearman (ρ)`** | Tương quan xếp hạng giữa điểm dự đoán của surrogate online và `val_true` trên chính pool ứng viên. | Đo năng lực xếp hạng của mô hình dự đoán nội bộ (`-1` đến `+1`, **càng cao càng tốt**). *Chỉ áp dụng cho nhánh có surrogate (`V1`, `V2`, `V5`); `Vanilla`, `V3`, `V4` ghi rõ `N/A — không dùng surrogate`.* |
| **`Paired Bootstrap 95% CI` (`20.000` resamples)** | Khoảng tin cậy 95% không tham số cho chênh lệch trung bình ghép cặp `Δ = Method − Baseline` trên 300 seed. | Nếu toàn bộ khoảng `[lo, hi] > 0`, lợi thế có ý nghĩa ổn định chứ không phải do vài seed ngoại lệ. |
| **`Wilcoxon Signed-Rank p-value`** | Kiểm định phi tham số ghép cặp hai phía trên 300 hiệu số `Δ_s`. | Xác suất xảy ra mức chênh lệch lớn như quan sát nếu hai thuật toán thực chất ngang nhau; **`p < 0,05` / `< 0,01`** bác bỏ giả thuyết ngang nhau. |
| **`Holm-Bonferroni Adjusted p` (`holm_p`)** | p-value sau khi hiệu chỉnh kiểm định đồng thời nhiều cặp so sánh trong cùng một họ. | Chặn rủi ro dương tính giả (*multiple testing / p-hacking*); là mốc khẳng định cuối cùng cho mỗi cặp đối chứng. |
| **`Equal-Epoch` vs `Equal Simulated Wall-Clock Time`** | Cắt ngân sách theo tổng số epoch vs cắt theo tổng giây GPU mô phỏng (`B_time_total`). | Đảm bảo thắng lợi không bị đánh đổi bởi việc chọn toàn mạng nặng tốn nhiều giờ GPU hơn. |

#### B. Các cặp kiểm định thống kê trên `300` seeds (đủ trên cả `Equal-Epoch` và `Equal-Time`)
1. **Họ 1 — Tiến trình so với Baseline gốc (`m = 5`, Holm-Bonferroni):** `v1_guided − vanilla`, `v2_screen − vanilla`, `v3_d1 − vanilla`, `v4_verif − vanilla`, `v5_struct_low − vanilla`.
2. **Họ 2 — Bước nhảy của V5 so với các mốc mạnh nhất tiền nhiệm (`m = 3`, Holm-Bonferroni):** `v5_struct_low − v3_d1`, `v5_struct_low − v4_verif`, `v4_verif − v3_d1`.
3. **Bảng 1 seed độc lập (`seed_internal_single`):** In đủ mọi cột chi tiết (gồm cả `val_trials_high` từng trial) trên cả 3 bài toán `NB101 CIFAR-10`, `NB201 CIFAR-100`, `NB201 ImageNet16-120`.

---

## 5. Cấu trúc Thư mục, Dự toán Thời gian & Lộ trình 2 Cổng An toàn

### 5.1. Cấu trúc file dự kiến (cách ly hoàn toàn)
```text
benchmark_v1_v5/
  configs/
    benchmark_config.json         # Cấu hình 6 nhánh, 3 task, ngân sách 76*E_high
    seed_manifest.json            # Khóa 302 seed OS entropy (1 ext + 1 int_single + 300 int)
  src/
    v1_adapter.py                 # Wrapper V1 gốc (selfmade/nb101 & nb201) dùng SearchSpaceData
    v2_adapter.py                 # V2 NB101 (addons/guided_v2) + V2 adapter sạch 6 cạnh NB201
    v3_v4_v5_runners.py           # Vanilla, V3 (D1), V4.2 (B_requery), V5 (v5b_struct_low) chung khung
    unified_stats.py              # Tính toàn bộ độ đo + từng trial + 2 họ Holm + từ điển chú thích
  tools/
    generate_seeds.py             # Sinh & kiểm tra 0 trùng 302 seed bằng secrets.randbelow
    run_benchmark.py              # Runner hỗ trợ chạy song song theo task + checkpoint từng seed
    build_report_and_plots.py     # Xuất Markdown report, PNG plots & HTML dashboard
  tests/
    test_benchmark_guards.py      # Kiểm tra tường lửa test, ngân sách, bit-exact, 0 đụng v4/v5
benchmark_v1_v5_runs/             # (Thêm vào .gitignore) raw_runs/, CSV, JSON, audit
docs/
  V1_TO_V5_BENCHMARK_DESIGN_SPEC.md       # Tài liệu thiết kế này
  V1_TO_V5_UNIFIED_BENCHMARK_REPORT.md    # Báo cáo tổng hợp cuối cùng (kèm chú thích độ đo)
  htmls/v1_v5_benchmark_dashboard.html    # Dashboard trực quan + biểu đồ PNG
```

### 5.2. Dự toán tài nguyên & Lộ trình 2 Cổng thực thi
- **Ước lượng tài nguyên trên máy Windows 16 GB RAM (`.\venv37\Scripts\python.exe`):**
  - RAM đỉnh khi chạy song song 3 task: **~1,2–1,5 GB** (an toàn tuyệt đối, 0 `torch.load`).
  - Thời gian chạy full `302` seeds (`5.430` runs): **~50–70 phút** khi chạy song song 3 tiến trình theo 3 task (lưu checkpoint nguyên tử theo từng seed — mất điện hay tắt máy vẫn tự resume tiếp).
- **🛑 CỔNG 1 (Xây dựng + Kiểm thử + Dry-run `2` seed nháp):**
  - Viết toàn bộ mã nguồn `benchmark_v1_v5/`, thêm `benchmark_v1_v5_runs/` vào `.gitignore`, sinh khóa `seed_manifest.json` (`302` seed — chưa chạy vào 302 seed này).
  - Chạy toàn bộ unit tests (xác nhận `v5/tools/run_confirmatory.py --verify-lock-only` vẫn `21/21 PASS`, 0 đụng file V1–V5) + chạy **dry-run 2 seed nháp** (`888001, 888002`) để kiểm tra mẫu bảng Bề ngoài (có đủ từng trial), mẫu bảng Bên trong (có chú thích độ đo) và tốc độ thực tế.
  - **DỪNG CHỜ NGƯỜI DÙNG DUYỆT** trước khi mở Cổng 2.
- **🛑 CỔNG 2 (Chạy Full `302` Seeds & Xuất Trọn bộ Báo cáo + Biểu đồ):**
  - Chỉ chạy sau khi người dùng phê duyệt Cổng 1. Chạy song song 3 task đến đủ `5.430 / 5.430` runs, kiểm toán độc lập (replay bit-exact mẫu ngẫu nhiên, `0` vượt ngân sách, `0` rò rỉ test), và xuất trọn bộ Markdown + CSV/JSON + PNG/HTML dashboard.
