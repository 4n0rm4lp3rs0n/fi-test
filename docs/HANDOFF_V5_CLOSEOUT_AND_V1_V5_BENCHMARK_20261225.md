# HANDOFF DỰ ÁN — ĐÓNG HỒ SƠ V4/V5 HOÀN CHỈNH & CHUẨN BỊ BENCHMARK THỐNG NHẤT V1 → V5

**Ngày lập:** 2026-12-25  
**Git HEAD hiện tại:** `fe3085a` (`understanding v5`) trên nhánh `main`  
**Môi trường chuẩn:** Windows, PowerShell 5.1, `.\venv37\Scripts\python.exe` (Python `3.7.9`, `numpy 1.21.6`, `pandas 1.3.5`, `scikit-learn 1.0.2`, `scipy 1.7.3`, `tensorflow 1.15.0`, `torch 1.13.1+cpu` — máy **16 GB RAM, Intel UHD Graphics 730, KHÔNG có GPU NVIDIA rời**).  
**Nguyên tắc bất biến:** Không chỉnh sửa mã nguồn/dữ liệu đóng băng của V1–V5 (`selfmade/`, `addons/`, `v4/`, `v5/`, `v4_runs/`, `v5_runs/`); `test_accuracy` tuyệt đối **report-only**; cấm tuyệt đối `torch.load` / `NASBench201API(...)` nạp trực tiếp file `.pth` 4,66 GB trên máy 16 GB RAM.

---

## 1. Mục tiêu cần đạt được

1. **Hoàn tất trọn vẹn chuỗi kiểm toán, sửa lỗi & đóng hồ sơ V4 / Gate01 (đã hoàn thành):**
   - Khôi phục dữ liệu lịch sử toàn dự án (23 cuộc hội thoại ChatGPT/Claude), kiểm toán độc lập gói `GATE01_R0_BUNDLE_20261216.zip`, sửa triệt để lỗi đổi đơn vị `<= 1,0%` trên 4 task NB201, chạy lại sạch 9/9 task Gate01 và đóng gói hoàn chỉnh V4.
2. **Thiết kế, thực thi & xác nhận Confirmatory V5 đạt cải thiện hiệu năng rõ rệt và đơn giản hơn (đã hoàn thành):**
   - Tìm hướng đi đơn giản nhưng tạo bước nhảy rõ rệt trên cả NB101 lẫn NB201 (khắc phục trần bão hòa và độ phức tạp vô ích của V1–V4), chạy đủ Pilot (`n = 20`) → Preregistration khóa SHA-256 (`21/21` file) → Confirmatory (`n = 180` seeds = `4.320` runs) trên cả **Equal-Epoch** lẫn **Equal Simulated Wall-Clock Time** → đóng gói V5 + xây tài liệu tổng hợp & notebook/HTML trực quan.
3. **Mục tiêu kế tiếp (đã chốt thiết kế 100%, CHƯA viết code/chạy):**
   - Thực hiện **bộ thực nghiệm đối chứng thống nhất trọn vẹn V1 → V5** theo yêu cầu tại `output-reqs` và bản thiết kế đã chốt `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md`: so sánh công bằng **6 nhánh (`Vanilla` + `V1..V5`)** trên cùng khung (`pop=10`, `n_init=10`, CRN, `76 × E_high`), trên **3 bài toán** (`NB101 CIFAR-10`, `NB201 CIFAR-100`, `NB201 ImageNet16-120`), với **302 seed ngẫu nhiên thật từ OS entropy** tách biệt 3 nhóm (`1` seed Bề ngoài + `1` seed Bên trong + `300` seeds thống kê Bên trong), hiển thị **từng trial thật (`val_trials_high`)** và **giải thích rõ mục đích/ý nghĩa cho mọi độ đo**.

---

## 2. Tình trạng hiện tại

### 2.1. Các mốc đã HOÀN TẤT 100% & ĐÓNG GÓI SẠCH
- **V4 & Gate01 (Commit `493a730`):**
  - Đã sửa sạch 4 archive NB201 bị lỗi đổi đơn vị `<= 1,0%` (khớp `eda_results/nb201_full_accuracy_by_arch.csv` đến `≤ 2,98×10⁻⁸`, `0` finalist đứt kết nối), tái tạo pool tất định & chấm lại sạch 9/9 task (kết luận **NO-GO** vững chắc: `recoverable` `0,5%–2,5%` `/68`, Raw RF > SAFI trên 9/9 task).
  - Unit tests V4/Gate01: **8/8 PASS**; 48/48 artifact đóng hồ sơ Gate 0 nguyên vẹn nội dung (`0` content diff).
  - Gói đóng hồ sơ sạch: `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip` (`257,62 MB`, `1.117/1.117` file khớp SHA-256).
- **V5 Confirmatory & Closeout (Commit `28b0e43`):**
  - **Khóa Preregistration (`21/21` file):** `LOCK VERIFY PASS` (`lock_sha256 = 564a9c42…`), `40/40` unit & regression tests PASS (gồm AST & dynamic guard cấm rò rỉ `test_accuracy`).
  - **Kết quả Confirmatory `n = 180` seeds (`20265001..20265180`, `4.320` runs) — `STRONG GO` trên 3/3 benchmark × 2/2 trục ngân sách:**
    - Nhà vô địch theo **Parsimony Rule** là **`v5b_struct_low`** (*Interleaved Multi-Fidelity D1 + Online `ExtraTrees(struct)` + `UCB (beta=0,5)` + `1 Explore` ở tầng `E_low`*; loại bỏ tầng Cross-Fidelity `v5c` vì hòa `169–180 / 180` seed nhưng tốn gấp đôi CPU):
      - **NB201 `CIFAR-100` (`15.200e`):** `0,73246` (**Top `0,013%`**, cách max `0,00247`), **`+0,01020`** vs `D1` (`p = 1,20e-24`), Equal-Time **`+0,01062`**, Speedup `>= 3,87×` (`tau_med`) / `5,02×` (`tau_q25`), `Test ori-test = 0,73186` (`+0,00968`).
      - **NB201 `ImageNet16-120` (`15.200e`):** `0,46346` (**Top `0,083%`**, cách max `0,00387`), **`+0,00589`** vs `D1` (`p = 6,70e-19`), Equal-Time **`+0,00616`**, Speedup `>= 4,81×`, `Test ori-test = 0,46380` (`+0,00671`).
      - **NB101 `CIFAR-10` (`8.208e`):** `0,94399` (**Top `0,091%`**), **`+0,00171`** vs `D1` (`p = 5,42e-11`), Equal-Time **`+0,00156`**, Speedup `>= 1,68×` / `1,83×`, `Test = 0,93749` (`+0,00168`).
  - Gói đóng hồ sơ sạch: `zips/V5_FINAL_CLOSEOUT_20261218.zip` (`236,32 MB`, `583/583` file khớp SHA-256).
- **Trực quan hóa & Tài liệu học hiểu V5 (Commit `fe3085a`):**
  - Đã tạo và xác minh bit-exact bộ tài liệu `docs/V5_MASTER_SUMMARY.md` (gồm cả lịch sử giải thích đơn giản V1–V4), `notebooks/v5_walkthrough.ipynb` (14 ô, 5 biểu đồ nhúng sẵn), 2 trang HTML tương tác `docs/htmls/v5_pipeline_1seed.html` & `docs/htmls/v5_example_1seed.html`, `v5sum.txt`, và `docs/HANDOFF_V5_UNDERSTANDING_AND_VISUALS.md`.
- **Dữ liệu cache trên máy PC hiện tại:** Cả `v5_runs/cache/nb201_train_times.npz`, `v5_runs/cache/nb101_train_times.npz`, `v5_runs/cache/nb101_report_only_test.npz`, và `eda_results/nb201_full_accuracy_by_arch.csv` đều **tồn tại đầy đủ và sạch** trên máy này.

### 2.2. Phần ĐANG CHỜ TRIỂN KHAI (Chưa code, chưa chạy)
- **Bộ thực nghiệm thống nhất V1 → V5 (`302` seeds = `5.430` runs):** Đã hoàn tất phỏng vấn thiết kế `/grill-me` và khóa đặc tả tại `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md`. Đang chờ phê duyệt để bắt đầu **Cổng 1** (xây `benchmark_v1_v5/` + unit tests + dry-run `2` seed nháp).
- **Trạng thái Git hiện tại (`git status -s`):** Chỉ có 2 file mới untracked là `output-reqs` và `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md` (cộng file handoff này); `0` file cũ bị chỉnh sửa.

---

## 3. Những file liên quan

### 3.1. Bộ thiết kế cho pha kế tiếp (Unified Benchmark V1 → V5)
- `output-reqs` — Yêu cầu gốc của người dùng (đầu ra Bề ngoài 1 seed & Bên trong 1 + 300 seeds).
- `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md` — **Tài liệu thiết kế chốt cuối cùng** (6 nhánh, 302 seeds OS entropy, in từng trial `val_trials_high`, bảng chú thích độ đo, lộ trình 2 Cổng an toàn).
- `docs/HANDOFF_V5_CLOSEOUT_AND_V1_V5_BENCHMARK_20261225.md` — File handoff hiện tại.

### 3.2. Hồ sơ V5 hoàn chỉnh & Trực quan hóa (Read-Only — KHÔNG chỉnh sửa `v5/`)
- **Báo cáo & Tổng hợp:** `docs/V5_MASTER_SUMMARY.md` (tổng hợp 1 cửa toàn bộ V1–V5), `docs/FINAL_V5_REPORT.md` (kết quả Confirmatory `n=180`), `docs/V5_PROPOSAL_3_DIRECTIONS.md`, `docs/V5_FEASIBILITY_AND_ORCHESTRATION.md`, `docs/V5_PILOT_EXPLORATORY_REPORT.md`, `docs/V5_ORCHESTRATOR_PROMPT.md`, `docs/HANDOFF_V5_UNDERSTANDING_AND_VISUALS.md`.
- **Trực quan & Ghi chú:** `notebooks/v5_walkthrough.ipynb`, `docs/htmls/v5_pipeline_1seed.html`, `docs/htmls/v5_example_1seed.html`, `v5sum.txt`.
- **Mã nguồn, khóa & kết quả V5:** `v5/src/{data,features_v5,budget,operators,surrogate,algorithms,stats}.py`, `v5/configs/{confirmatory_v5,preregistration_lock}.json`, `v5/reports/01_v5_preregistration.md`, `v5/tools/{extract_nb201_train_times,run_pilot,run_confirmatory,package_v5_closeout}.py`, `v5/tests/test_*.py`, `v5_runs/confirmatory/*`, `v5_runs/cache/*`.

### 3.3. Mã nguồn V1–V4 & Hồ sơ đóng V4/Gate01 (Read-Only tham chiếu để bọc adapter trong `benchmark_v1_v5/`)
- **V1:** `selfmade/nbcore.py`, `selfmade/nb101.py`, `selfmade/nb201.py`, `selfmade/abstract.py`.
- **V2 & V3:** `addons/guided_v2.py` *(chỉ viết cho NB101, cần adapter sạch cho NB201 trong `benchmark_v1_v5/`)*, `addons/v3_ops.py`, `addons/v3_struct.py`.
- **V4 & Gate01:** `docs/FINAL_V4_REPORT.md`, `docs/GATE01_RESULTS_FINAL.md`, `docs/HANDOFF_GATE01_R0.md`, `v4/tools/gate01_*.py`, `v4_runs/gate01/*/features.npz`.
- **Gói lưu trữ chính thức (`zips/`):** `V4_GATE01_FINAL_CLOSEOUT_20261217.zip` và `V5_FINAL_CLOSEOUT_20261218.zip` (kèm `.manifest.json` và `.sha256.txt`).

---

## 4. Những gì đã sửa / thay đổi

1. **Sửa triệt để Gate01 & đóng gói V4 (`493a730`):**
   - Sửa `v4/tools/gate01_prepare_features.py` thành chia vô điều kiện `/ 100.0` (`_nb201_pct_to_frac`), khôi phục chính xác từng trial cho 4 file `features.npz` NB201, sửa `gate01_generate_pools.py` (`randint(1,5)`, `random.seed(seed)` NB101, cache `raw_arr`), sửa `gate01_run_all.py`, bổ sung `recoverable_call_share_in_cohort` trong `gate01_compare.py`, sửa/thêm unit tests (`8/8 PASS`), chạy lại sạch 9/9 task, cập nhật toàn bộ `docs/GATE01_*`, cập nhật `.gitignore` (thêm `v5_runs/`), và đóng gói `V4_GATE01_FINAL_CLOSEOUT_20261217.zip`.
2. **Xây dựng, chạy Confirmatory & đóng gói hoàn chỉnh V5 (`28b0e43`):**
   - Triển khai trọn bộ `v5/` cách ly hoàn toàn khỏi V1–V4; chạy Pilot `n=20`; thêm nhánh tối giản `v5b_struct_low` tại Gate 1; trích streaming ít RAM `nb201_train_times.npz` (`16` phút, đỉnh `189,8 MB`); khóa Preregistration `21/21` file SHA-256; chạy đủ `180` seeds (`4.320` runs, tự resume sạch `6` seed cuối sau lần tắt máy ở mốc `534/540`); hậu kiểm độc lập Stage 5 (`40/40` tests, `48/48` bit-exact replay) và đóng gói `V5_FINAL_CLOSEOUT_20261218.zip`.
   - Tạo tài liệu tổng hợp `docs/V5_MASTER_SUMMARY.md` (đã bổ sung đầy đủ lịch sử giải thích đơn giản V1–V4) và notebook chạy sẵn `v5_walkthrough.ipynb` (sau đó người dùng chuyển vào `notebooks/v5_walkthrough.ipynb`).
3. **Bổ sung trực quan hóa HTML & kiểm toán chéo (`fe3085a`):**
   - Người dùng và phiên làm việc trước tạo `docs/htmls/v5_pipeline_1seed.html`, `docs/htmls/v5_example_1seed.html`, `v5sum.txt`, `docs/HANDOFF_V5_UNDERSTANDING_AND_VISUALS.md` — đã được kiểm toán độc lập khớp 100% với mã nguồn V5 và `SEED = 99901`.
4. **Chốt đặc tả bộ benchmark thống nhất V1 → V5 (chưa commit):**
   - Tạo `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md` từ `output-reqs` sau 3 vòng `/grill-me` (chưa đụng bất kỳ file code nào).

---

## 5. Những lỗi / sai, và lý do

### 5.1. Lỗi kỹ thuật đã phát hiện & đã xử lý dứt điểm
1. **Lỗi nghiêm trọng đổi đơn vị `<= 1,0%` NB201 trong bản Gate01 cũ:** `if float(value) > 1` khiến `341–347` kiến trúc đứt kết nối (`1,0%` CIFAR-100 / `0,8333%` ImageNet16-120) biến thành siêu-elite giả `1,0000` / `0,8333` và chiếm `17,8%–22,2%` finalist. → **Đã sửa triệt để**, khôi phục từng trial khớp CSV gốc (`≤ 2,98×10⁻⁸`) và chạy lại sạch 9/9 task.
2. **Nút thắt hiệu năng Windows / Python 3.7 đã rút kinh nghiệm:**
   - Truy cập `z['raw']` trực tiếp trên `NpzFile` trong vòng lặp gây giải nén lặp cực chậm → luôn nạp toàn bộ mảng vào RAM 1 lần.
   - `n_jobs=-1` khi fit RF/ET nhỏ trên Windows Py3.7 gây overhead nặng → luôn cố định `n_jobs=1` và song song hóa ở mức task/process.
   - `torch.load` mở file `.pth` 5 GB gây tràn RAM 16 GB → luôn đọc từ `v4_runs/gate01/*/features.npz` + `v5_runs/cache/*` (RSS < 1 GB).
   - PowerShell 5.1 cắt chuỗi khi truyền `\"` trong `python -c` → dùng script file hoặc tránh dấu ngoặc lồng.
3. **Shutdown máy giữa chừng ở Stage 4 V5:** Làm dừng 3 tiến trình song song tại mốc `534 / 540` seeds (`0` file `.tmp` hỏng) → nhờ cơ chế checkpoint nguyên tử theo từng seed, chỉ cần gom về `v5_runs/confirmatory/raw_runs/` và resume nốt `6` seed còn thiếu (~1,5 phút) là hoàn tất nguyên vẹn.

### 5.2. Sai lầm phương pháp / ý tưởng đã phản biện & loại bỏ kịp thời
1. **Ý tưởng "đưa `v5b_struct_low` lên GPU để đua tốc độ với Zero-Cost Proxies":** Bị bác bỏ vì 3 lý do: (a) `ExtraTrees` chỉ tốn `3–5s` CPU (không tăng tốc bằng GPU), cái tốn GPU là train `12e/36e` (`~218s`/mạng) không thể nhanh hơn 1 minibatch (`~0,1–1s`) của Zero-Cost; (b) máy hiện tại chỉ có Intel UHD 730 (không có GPU NVIDIA); (c) nếu muốn đụng tới Zero-Cost, hướng đúng là so chất lượng/kết hợp trên `NAS-Bench-Suite-Zero` không cần GPU.
2. **Định kiến "V5-C phức tạp hơn sẽ tốt hơn `v5b_struct_low`":** Thực nghiệm Confirmatory `n=180` chứng minh `v5c − v5b_struct_low` hòa `169–180/180` seed nhưng tốn gấp đôi CPU → loại bỏ tầng Cross-Fidelity theo Parsimony Rule.
3. **Lỗi thiết kế tiềm ẩn khi lập benchmark V1 → V5 (đã chặn trước trong Spec):**
   - `addons/guided_v2.py` hard-code cho NB101 (21-bit), chưa hỗ trợ NB201 → chốt viết adapter sạch trong `benchmark_v1_v5/` mà không đụng `addons/`.
   - `selfmade/nb201.py::NASBench201Evaluator` gọi `NASBench201API` nạp 5 GB `.pth` → chốt bọc evaluator nhẹ đọc từ `SearchSpaceData`.
   - `NB201 CIFAR-10/200` không có `x-valid` độc lập → chốt chạy chuẩn trên `CIFAR-100` & `ImageNet16-120` (và tra thêm `CIFAR-10 ori-test` ở phần Cross-Dataset report-only).
   - Tránh sinh seed tuần tự (`20270001..`) và tránh dùng chung seed Bề ngoài với Bên trong → chốt sinh **302 seed ngẫu nhiên thật từ OS entropy (`secrets.randbelow`)**, tách hẳn `1` seed Bề ngoài + `1` seed Bên trong + `300` seeds thống kê Bên trong, và xuất đầy đủ danh sách **`val_trials_high` từng trial thật**.
   - Lưu ý cột **Online Spearman** chỉ tồn tại ở nhánh có surrogate (`V1`, `V2`, `V5`); `Vanilla`, `V3`, `V4` phải ghi rõ `N/A — không dùng surrogate`.

---

## 6. Bước tiếp theo cần làm

### Lộ trình thực thi ngay (Bộ Benchmark Thống nhất V1 → V5 theo `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md`)

1. **Bước 1 — Mở Cổng 1 (Code + Unit Tests + Dry-run `2` seed nháp, ~15–20 phút):**
   - Thêm `benchmark_v1_v5_runs/` vào `.gitignore`.
   - Tạo thư mục cách ly `benchmark_v1_v5/` với đầy đủ module:
     - `tools/generate_seeds.py` → sinh & khóa `benchmark_v1_v5/configs/seed_manifest.json` (`302` seed OS entropy, kiểm tra `0` trùng mọi seed lịch sử V1–V5).
     - `src/v1_adapter.py` (wrapper V1 gốc `selfmade/nb101` & `nb201` đọc từ `SearchSpaceData`), `src/v2_adapter.py` (V2 NB101 + adapter sạch V2 6 cạnh NB201), `src/v3_v4_v5_runners.py` (`vanilla`, `v3_d1`, `v4_verif` `B_requery`, `v5_struct_low` cùng khung `pop=10`, `n_init=10`, `76 × E_high`), `src/unified_stats.py` (đủ `val_trials_high` từng trial, `found_at_cum_epochs`, CPU & GPU time, 2 họ Holm-Bonferroni, bảng chú thích độ đo).
     - `tools/run_benchmark.py` (hỗ trợ chạy song song 3 task + checkpoint nguyên tử từng seed) & `tools/build_report_and_plots.py`.
     - `tests/test_benchmark_guards.py` (xác minh tường lửa `test_accuracy`, `0` vượt ngân sách, bit-exact, `preregistration_lock.json` `21/21 PASS`).
   - Chạy **dry-run 2 seed nháp (`888001, 888002`)** (tuyệt đối chưa chạy vào `302` seed thật) → **🛑 DỪNG TẠI CỔNG 1** trình mẫu bảng Bề ngoài, bảng Bên trong và ước lượng tốc độ thực tế để người dùng duyệt.

2. **Bước 2 — Mở Cổng 2 (Chạy Full `302` Seeds = `5.430` Runs & Xuất Báo cáo, ~50–70 phút):**
   - Sau khi người dùng duyệt Cổng 1, chạy song song 3 task (`NB101 CIFAR-10`, `NB201 CIFAR-100`, `NB201 ImageNet16-120`) với checkpoint từng seed.
   - Chạy kiểm toán độc lập toàn bộ `5.430` runs (`0` vượt ngân sách, `0` lệch `init_hashes`, replay bit-exact mẫu ngẫu nhiên, khớp 100% số liệu báo cáo với CSV/JSON thô).
   - Xuất trọn bộ đầu ra: `docs/V1_TO_V5_UNIFIED_BENCHMARK_REPORT.md` (có bảng chú thích đầy đủ mọi độ đo), `benchmark_v1_v5_runs/{per_seed_metrics.csv, single_seed_summary.json, benchmark_300_summary.json, audit_report.json}`, và `docs/htmls/v1_v5_benchmark_dashboard.html` + bộ ảnh PNG.

3. **Bước 3 — Hoàn thiện Lưu trữ & Luận văn (Tùy chọn sau Bước 2):**
   - Commit sạch toàn bộ code `benchmark_v1_v5/` và tài liệu mới lên Git (giữ `benchmark_v1_v5_runs/` trong `.gitignore` và đóng gói ZIP riêng nếu cần lưu trữ raw logs 302 seeds).
   - *(Mở rộng tương lai nếu còn thời gian sau luận văn):* Xem xét mở rộng `v5b_struct_low` sang không gian DARTS `10¹⁸` qua `NAS-Bench-x11` (chạy thuần CPU) hoặc đối chứng/ghép Zero-Cost Proxies qua `NAS-Bench-Suite-Zero`.
