# Prompt cho Orchestrator / Swarm / Teamwork — Kiểm tra Tính Khả thi & Thực thi V5 đến hết Pha 0 Pilot

**Mục đích:** Cung cấp sẵn **2 chế độ prompt** tương ứng cho [V5_PROPOSAL_3_DIRECTIONS.md](V5_PROPOSAL_3_DIRECTIONS.md):
- **PHẦN A (Khuyến nghị cho `/swarm` hoặc `/teamwork` — Chế độ Verify + Auto-Execute tới hết Pha 0 Pilot 20 seed, DỪNG BẮT BUỘC tại Decision Gate 1):** Dùng khi bạn muốn đội ngũ agent song song vừa kiểm tra tính khả thi, vừa cài đặt + viết unit test, vừa chạy luôn Pha 0 Exploratory Pilot (`20` seed) để bạn thấy số thật trước khi quyết định mở Confirmatory.
- **PHẦN B (Chế độ Read-Only thuần túy):** Dùng nếu bạn chỉ muốn 1 agent thẩm định kế hoạch trên giấy trước, chưa tạo bất kỳ file code nào.

---

## PHẦN A — PROMPT CHẾ ĐỘ SWARM / TEAMWORK (VERIFY + THỰC THI TỚI HẾT PHA 0 PILOT, DỪNG TẠI GATE 1)

> **Cách dùng nhanh:** Mở phiên chat mới (hoặc chạy `/compact`), gõ `/swarm` **hoặc** `/teamwork` (chọn 1 trong 2), rồi dán khối prompt bên dưới — hoặc chỉ cần nhắn ngắn:  
> `/swarm Đọc và thực thi đúng toàn bộ PHẦN A trong docs/V5_ORCHESTRATOR_PROMPT.md`

````markdown
# NHIỆM VỤ COORDINATOR (SWARM / TEAMWORK): VERIFY KHẢ THI & THỰC THI V5 TỚI HẾT PHA 0 PILOT (DỪNG TẠI DECISION GATE 1)

## 1. Mục tiêu và Giới hạn dừng bắt buộc
Bạn là **Coordinator / Orchestrator** điều phối đội ngũ worker thực hiện **Pha khởi động V5** cho dự án *Structure-Aware Genetic Algorithm for NAS* tại workspace `f:\vinh\vscs\fi`, bám sát đề xuất `docs/V5_PROPOSAL_3_DIRECTIONS.md`.

**Phạm vi được phép tự động thực thi trong phiên này:**
1. **Stage 0 — Thẩm định Khả thi & Xác minh Hạ tầng (song song):** Kiểm tra dữ liệu, tốc độ, RAM, thiết kế chi tiết cho 3 hướng (`V5-A`, `V5-B`, `V5-C`) và xuất báo cáo `docs/V5_FEASIBILITY_AND_ORCHESTRATION.md`. Nếu phát hiện blocker nghiêm trọng (lỗi dữ liệu, thiếu nguồn không khắc phục được, rủi ro OOM không tránh được) → **DỪNG NGAY** và báo cáo người dùng.
2. **Stage 1 — Cài đặt Modular & Unit Tests (song song theo file ownership):** Nếu Stage 0 PASS không có blocker, triển khai bộ khung `v5/` sạch, đầy đủ unit tests + verifier độc lập (tất cả tests phải PASS 100% trong `.\venv37\Scripts\python.exe`).
3. **Stage 2 — Chạy Pha 0 Exploratory Pilot (`20` seed riêng `50001..50020`):** Chạy ma trận ablation 2×2 + baselines trên các task ưu tiên, xuất raw artifacts dán nhãn rõ `exploratory` tại `v5_runs/pilot_exploratory/` và báo cáo phân tích đầy đủ tại `docs/V5_PILOT_EXPLORATORY_REPORT.md`.
4. **🛑 DỪNG BẮT BUỘC TẠI DECISION GATE 1:** Ngay sau khi hoàn tất Stage 2 và hậu kiểm độc lập PASS, **DỪNG TOÀN BỘ WORKER** và trình bày báo cáo cho người dùng. **TUYỆT ĐỐI KHÔNG** tự ý chuyển sang Stage 3 (khóa Preregistration) hay Stage 4 (chạy Confirmatory 100–180 seed) khi chưa có lệnh phê duyệt rõ ràng của người dùng!

---

## 2. Nguồn sự thật & Hạ tầng workspace (bắt buộc đọc trước)
- **Tài liệu V5 & V4/Gate01 sạch:**
  - `docs/V5_PROPOSAL_3_DIRECTIONS.md` (3 hướng `V5-A`, `V5-B`, `V5-C`, thuật ngữ, ablation 2×2, thước đo, GO/NO-GO).
  - `docs/FINAL_V4_REPORT.md`, `docs/HANDOFF_GATE01_R0.md`, `docs/GATE01_RESULTS_FINAL.md`, `v4_runs/gate01/gate01_postcheck_audit.json`, `v4_runs/gate01/nb201_feature_repair_audit.json`.
- **Môi trường chạy bắt buộc:**
  - Windows, PowerShell 5.1 (KHÔNG dùng `&&`, `||` hay lệnh POSIX trong PowerShell 5.1; dùng `;` và kiểm `$LASTEXITCODE`).
  - Python dự án: `.\venv37\Scripts\python.exe` (Python 3.7.9, `numpy 1.21.6`, `pandas 1.3.5`, `scikit-learn 1.0.2`, `scipy 1.7.3`, `tensorflow 1.15`, `PyYAML`, `joblib`).
  - **Giới hạn RAM: 16 GB (~4–6 GB trống). CẤM TUYỆT ĐỐI dùng `torch.load` / `NASBench201API(...)` mở `datas/NAS-Bench-201-v1_1-096897.pth` (4,66 GB).**
- **Dữ liệu sạch sẵn có trên máy:**
  - Archive validation sạch đã hậu kiểm (9 task): `v4_runs/gate01/nb101_cifar10_{4,12,36,108}/features.npz` và `v4_runs/gate01/nb201_{cifar10_valid_12,cifar100_12,cifar100_200,imagenet16_120_12,imagenet16_120_200}/features.npz` (keys: `hashes, raw, structural, target, target_trials, bucket, raw_names, structural_names`).
  - Ground-truth test & validation NB201 sẵn có (0 cần RAM lớn): `eda_results/nb201_full_accuracy_by_arch.csv` (281.250 dòng = 15.625 archs × 18 splits, có sẵn `x-valid`, `x-test`, `ori-test`).
  - Mẫu parser streaming ít RAM nếu cần trích `train_times` NB201: `eda_results/_extract_nb201_full_accuracy.py`.
  - Nguồn NB101: `datas/nasbench_full.tfrecord` (1,94 GB, đọc streaming protobuf ít RAM để lấy `training_time` và `final_test_accuracy` report-only).
- **Code tham khảo (CHỈ ĐỌC, không sửa):** `v4/src/v4_5/nb201_features.py`, `addons/v3_struct.py`, `addons/v3_ops.py`, `v4/tools/gate01_generate_pools.py`, `selfmade/nb101.py`.

---

## 3. Sáu ràng buộc bất biến (Hard Guardrails)
1. **Cách ly tuyệt đối với V1–V4 / Gate 0 / Gate01:** CẤM sửa bất kỳ file nào trong `selfmade/`, `addons/`, `v4/`, `v4_runs/`. Toàn bộ code mới chỉ nằm trong `v5/`, kết quả chạy nằm trong `v5_runs/`, tài liệu mới nằm trong `docs/V5_*.md`.
2. **Kỷ luật `test_accuracy` report-only:** CẤM nạp/đọc nhãn test (`x-test`, `ori-test`, NB101 `test_accuracy`) bên trong engine tìm kiếm, surrogate hay bộ chọn siêu tham số. Nhãn test chỉ được tra cứu ở bước tổng hợp báo cáo cuối cùng sau khi search đã kết thúc hoàn toàn.
3. **Seed tách rời & Tất định 100%:** Pha 0 Exploratory Pilot chỉ dùng **20 seed riêng `50001..50020`** (độc lập tuyệt đối với bộ Confirmatory dự kiến `20265001..20265180`). Mọi nhánh trong cùng 1 seed phải xuất phát từ **đúng cùng tập kiến trúc khởi tạo `init_common(seed)`** và tái lập bit-exact khi chạy lại.
4. **Công bằng ngân sách nghiêm ngặt:** Mọi nhánh (`Vanilla`, `D1`, `Random-MF`, `V5-A(raw)`, `V5-A(struct)`, `V5-B`, `V5-C`) phải chịu đúng cùng trần ngân sách $B_{\text{total}}$ theo **Equal Total Epochs** trong Pilot (và báo cáo thêm **Equal Simulated Wall-Clock Time** trên NB101, cũng như NB201 nếu trích `train_times` kịp bằng streaming ít RAM).
   - Ngân sách gợi ý cho Pilot (Coordinator xác minh và chốt ở Stage 0):
     - NB201 `CIFAR-100 (12e→200e)` & `ImageNet16-120 (12e→200e)`: `B_total = 15.200 epochs` (= 76 lần train `200e`), có thể kiểm tra thêm mốc `30.000 epochs` (= 150 lần `200e`) nếu chạy nhanh (< 2 phút).
     - NB101 `CIFAR-10 (36e→108e)`: `B_total = 8.208 epochs` (= 76 lần train `108e`), có thể kiểm tra thêm mốc `16.200 epochs` (= 150 lần `108e`).
5. **Tránh các lỗi hiệu năng đã từng gặp:** Luôn nạp toàn bộ mảng từ `.npz` vào RAM một lần (`z['raw']`, `z['structural']` — tuyệt đối không index `NpzFile` trong vòng lặp); dùng `n_jobs=1` cho mỗi lần fit RF/ExtraTrees nhỏ trên Windows Python 3.7 (song song hóa ở mức task/seed nếu cần); cache `(code, ops) → canonical_hash` trên NB101; luôn seed cả `random.Random(seed)` lẫn global `random.seed(seed)` ở nhánh NB101.
6. **Trung thực khoa học:** Không giấu nhánh thua, không bịa số, không gộp Pilot thành kết quả Confirmatory. Nếu `V5-C` không vượt rõ cả `V5-A` và `V5-B` trong bảng 2×2 thì kết luận thẳng thắn nên loại bớt độ phức tạp.

---

## 4. Phân công Đội ngũ Worker & Ranh giới Sở hữu File (Chạy Song song Không Xung đột)

Coordinator khởi tạo **3–4 worker chuyên trách** (dùng `workspace: "inherit"` cho reader/auditor và phân chia file rạch ròi cho author để không xung đột — hoặc `workspace: "share"` rồi merge sạch):

1. **`data-eng` (Data & Benchmark Engineer):**
   - *Sở hữu:* `v5/src/data.py`, `v5/src/features_v5.py`, `v5/tests/test_data.py`, `v5_runs/cache/` (nếu tạo bảng phụ trợ `training_time`/`test_report_only`).
   - *Nhiệm vụ:*
     - Stage 0: Kiểm kê dữ liệu NB201 sạch + NB101 (`36e`, `108e`), đo thời gian streaming `nasbench_full.tfrecord` để lấy `training_time` & `test_accuracy` report-only, đánh giá nhanh liệu trích `train_times` NB201 bằng streaming có khả thi trong vài phút không (nếu quá lâu, chốt dùng Equal-Epoch cho Pilot và ghi rõ kế hoạch trích `train_times` ở Stage 3).
     - Stage 1: Xây loader thống nhất (`load_search_space(task)` chỉ trả về `val_obs_sampler`, `val_true`, `raw`, `struct`, `struct_active`, `epoch_cost`, `time_cost` — **không chứa cột test**) và hàm tách biệt `load_report_only_test(task)`. Viết unit test khẳng định khớp 100% nhãn sạch, không lệch đơn vị `<=1%`, không có cột test trong đối tượng search space.
2. **`algo-dev` (V5 Search & Surrogate Developer):**
   - *Sở hữu:* `v5/src/budget.py`, `v5/src/operators.py`, `v5/src/surrogate.py`, `v5/src/algorithms.py`, `v5/tests/test_algorithms.py`.
   - *Nhiệm vụ:*
     - Stage 0: Xác minh tốc độ fit/predict `ExtraTreesRegressor` vs `RandomForestRegressor` (`n_jobs=1`) ở `n=20..150` trên `venv37`, tốc độ `arch_key` có cache trên NB101, và đề xuất thông số tối gọn cho Pilot (`pop_size`, `pool_size M`, `n_warmup`, `beta` UCB, tỉ lệ Low/High của V5-B/V5-C).
     - Stage 1: Cài đặt sạch, cùng chung `BudgetAccountant` + `AnytimeLogger` + `init_common(seed)` cho đủ các nhánh:
       - `vanilla` (baseline gốc),
       - `d1` (baseline V4 mạnh nhất ở `E_high`),
       - `random_mf` (random ở `E_low` → promote top lên `E_high`),
       - `v5a_raw` & `v5a_struct` (Online Surrogate Pool-Ranking + UCB + `1 explore` + D1),
       - `v5b_2stage` và/hoặc `v5b_interleaved` (Multi-Fidelity D1),
       - `v5c` (Multi-Fidelity Structure-Aware GA với Cross-Fidelity Residual Surrogate `(struct, val_low) → Δ`).
     - Viết unit test kiểm tra: tất định bit-exact theo seed, **tổng epoch tiêu thụ không bao giờ vượt `B_total`**, D1 không đánh giá trùng hash khi còn ứng viên mới, và tốc độ chạy 1 seed nằm trong dự toán.
3. **`stats-runner` (Evaluation, Pilot Runner & Statistics Engineer):**
   - *Sở hữu:* `v5/src/stats.py`, `v5/tools/run_pilot.py`, `v5/tests/test_stats.py`, `v5_runs/pilot_exploratory/`.
   - *Nhiệm vụ:*
     - Stage 0: Kiểm toán cấu trúc thống kê, power ước tính, cách định nghĩa `AUAC` và `Speedup-to-Target` sao cho công bằng giữa 2-Stage vs Interleaved vs Single-Fidelity.
     - Stage 1–2: Cài đặt bộ tính `Final True Val`, `Anytime AUAC`, `Speedup-to-Target`, `Paired Bootstrap 95% CI` (2.000 lần), `Wilcoxon signed-rank`, `Holm-Bonferroni`, chẩn đoán cơ chế (`unique_low`, `unique_high`, online surrogate Spearman, promotion recall, wall-clock CPU/seed), và gắn bảng `Report-Only Test` ở bước tổng hợp cuối cùng. Chạy Pha 0 Pilot (`20` seed `50001..50020`) trên NB201 (`cifar100`, `imagenet16_120`) và NB101 (`36e→108e`).
4. **`auditor` (Independent Auditor & Verifier — Read-Only trên code sản xuất):**
   - *Sở hữu:* `v5/tests/test_audit_guards.py` (chỉ test kiểm toán) và báo cáo kiểm toán đóng Gate 1.
   - *Nhiệm vụ:*
     - Cuối Stage 0: Phản biện chéo báo cáo khả thi (bắt giả định yếu, kiểm tra RAM/thời gian).
     - Cuối Stage 1: Chạy toàn bộ unit tests (`v4/tests/test_gate01_*.py`, `v4/tests/test_v45_*.py`, `v5/tests/test_*.py`), xác nhận `git diff` **KHÔNG chạm bất kỳ file nào của V1–V4 / Gate 0 / Gate01**, và xác nhận tĩnh + động rằng code tìm kiếm **không bao giờ nhập hay đọc `test_accuracy`**.
     - Cuối Stage 2: Tái chạy độc lập 2 seed ngẫu nhiên của Pilot để xác minh bit-exact, kiểm tra không có seed nào vượt trần `B_total`, kiểm tra mọi con số trong `docs/V5_PILOT_EXPLORATORY_REPORT.md` khớp 100% với raw logs trong `v5_runs/pilot_exploratory/`.

---

## 5. Đầu ra bắt buộc trước khi DỪNG tại Decision Gate 1

Trước khi kết thúc phiên, Coordinator phải đảm bảo có đủ 3 sản phẩm đã được `auditor` xác nhận PASS:
1. **`docs/V5_FEASIBILITY_AND_ORCHESTRATION.md`:** Báo cáo thẩm định khả thi 6 trục (dữ liệu, thuật toán, CPU/RAM, power thống kê, risk register, xếp hạng `V5-A/B/C`) + kế hoạch phân chia & sơ đồ Mermaid Task DAG đầy đủ từ Stage 0 đến Stage 5.
2. **Mã nguồn & bộ test `v5/` sạch:** Tất cả unit tests (`v5/tests/` và `v4/tests/test_gate01_*`, `test_v45_*`) PASS 100% trong `venv37`; 0 file V1–V4 bị sửa đổi.
3. **`docs/V5_PILOT_EXPLORATORY_REPORT.md` (dán nhãn rõ `EXPLORATORY — 20 SEEDS`):**
   - Bảng so sánh ghép cặp đầy đủ ma trận 2×2 (`Vanilla`, `D1`, `Random-MF`, `V5-A(raw)`, `V5-A(struct)`, `V5-B`, `V5-C`) trên từng task: `Final True Val`, `Δ vs D1 [95% CI]`, `Anytime AUAC`, `Speedup-to-Target`, `Unique explored`, `Online Spearman`, `Runtime`, và cột cuối tách riêng `Test True (Report-Only)`.
   - Phân tích thẳng thắn: hướng nào tạo bước nhảy rõ rệt nhất? `V5-C` có thật sự vượt `V5-A`/`V5-B` hay nên chọn hướng đơn giản hơn?
   - **Đề xuất chốt phương án cho Stage 3 (Preregistration) kèm 3–5 câu hỏi cụ thể để người dùng duyệt trước khi chạy Confirmatory.**

**🛑 NHẮC LẠI QUY TẮC DỪNG:** Hoàn thành 3 đầu ra trên → DỪNG NGAY tại Decision Gate 1, không khóa Preregistration và không chạy Confirmatory khi chưa có sự đồng ý của người dùng.
````

---

## PHẦN B — PROMPT CHẾ ĐỘ READ-ONLY THUẦN TÚY (CHỈ THẨM ĐỊNH & LẬP KẾ HOẠCH, CHƯA CODE)

> **Cách dùng:** Dùng khối này nếu bạn chỉ muốn **1 agent** đọc, đánh giá khả thi và trình bày kế hoạch điều phối trước khi viết bất kỳ dòng code nào.

````markdown
# NHIỆM VỤ ORCHESTRATOR (READ-ONLY): KIỂM TRA TÍNH KHẢ THI & LẬP KẾ HOẠCH ĐIỀU PHỐI NGHIÊN CỨU V5

## 1. Vai trò và Chế độ Read-Only
Bạn là **Orchestrator (Điều phối viên kỹ thuật & phương pháp nghiên cứu)** cho pha **V5** tại workspace `f:\vinh\vscs\fi`.
- **CHỈ LẬP KẾ HOẠCH & THẨM ĐỊNH:** KHÔNG sửa mã nguồn sản xuất, KHÔNG tạo code `v5/`, KHÔNG chạy Pilot. Chỉ đọc tài liệu/code và chạy tối đa lệnh kiểm tra metadata siêu nhẹ (< 15 giây, chỉ đọc).

## 2. Tài liệu & Ngữ cảnh bắt buộc đọc
- `docs/V5_PROPOSAL_3_DIRECTIONS.md`, `docs/FINAL_V4_REPORT.md`, `docs/HANDOFF_GATE01_R0.md`, `docs/GATE01_RESULTS_FINAL.md`, `v4_runs/gate01/gate01_postcheck_audit.json`.
- Môi trường: Windows, PowerShell 5.1, `.\venv37\Scripts\python.exe` (Python 3.7.9, sklearn 1.0.2, TF 1.15), **16 GB RAM** (cấm `torch.load` `.pth` 4,66 GB).
- Dữ liệu sẵn có: `v4_runs/gate01/*/features.npz` (sạch, validation-only), `eda_results/nb201_full_accuracy_by_arch.csv` (có `x-test`/`ori-test`), `eda_results/_extract_nb201_full_accuracy.py` (mẫu streaming ít RAM), `datas/nasbench_full.tfrecord`.

## 3. Ràng buộc bất biến
1. Không sửa bất kỳ file nào của V1–V4 / Gate 0 / Gate01 (`v5/` và `v5_runs/` cách ly hoàn toàn).
2. `test_accuracy` tuyệt đối là report-only.
3. Tách rời seed Pilot (`50001..50020`) và Confirmatory (`20265001..20265180`).
4. Công bằng ngân sách nghiêm ngặt (Equal Total Epochs & Equal Simulated Wall-Clock Time) và bắt buộc có ma trận Ablation 2×2.

## 4. Đầu ra bắt buộc (Tiếng Việt, 7 mục)
1. **Tóm tắt điều hành** (kết luận khả thi + 3 rủi ro/nút thắt lớn nhất).
2. **Đánh giá khả thi theo 6 trục:** (a) Dữ liệu & công bằng ngân sách; (b) Chi tiết thuật toán `V5-A / V5-B / V5-C` (`struct_active`, `ET` vs `RF`, `2-Stage` vs `Interleaved`, bất đối xứng 1 trial vs 3 trials ở NB201, residual surrogate `n` nhỏ); (c) Thời gian chạy & RAM trên Windows 16 GB `venv37`; (d) Power thống kê & Holm-Bonferroni; (e) Risk Register (≥ 6 rủi ro); (f) Xếp hạng `GO / GO có điều kiện / DEFER`.
3. **Ma trận Rủi ro & Biện pháp chặn**.
4. **Cơ cấu Vai trò, Phân quyền File & Hợp đồng Dữ liệu giữa các Agent**.
5. **Kế hoạch Điều phối Stage 0 → Stage 5 & Sơ đồ Mermaid Task DAG** (chỉ rõ song song/tuần tự và 2 Decision Gate bắt buộc dừng chờ duyệt).
6. **Cây thư mục dự kiến `v5/` – `v5_runs/` & Checklist Definition of Done từng Stage**.
7. **3–6 câu hỏi/quyết định cụ thể cần người dùng chốt** (kèm phương án khuyến nghị mặc định) trước khi mở Stage 0.
````
