# HANDOFF — Giải Phẫu Cơ Chế V5 (`v5b_struct_low`), Trực Quan Hóa HTML & Rà Soát Kiến Thức

**Ngày lập:** 2026-12-24  
**Phạm vi:** Phiên làm việc giải phẫu biểu diễn đặc trưng NB101/NB201, phân tích luồng thực thi 1 seed của thuật toán V5 (`v5b_struct_low`), xây dựng bộ trực quan hóa HTML 2 trang tương tác và chuẩn hóa ghi chú cá nhân `v5sum.txt`.  
**Nguyên tắc bảo toàn:** **0 chỉnh sửa** đối với mã nguồn/cấu hình đã đóng băng của V1–V5 (`selfmade/`, `addons/`, `v4/`, `v5/` — giữ nguyên khóa SHA-256 `preregistration_lock.json`).

---

## 1. Mục Tiêu Cần Đạt Được

1. **Làm rõ bản chất trích xuất đặc trưng trên NB101 và NB201:**
   - Giải thích chính xác chuyển đổi `26 raw → 19 struct → 9 invariant` trên NB101 (minh họa trực tiếp trên kiến trúc Inception trong `example.py`).
   - Giải thích sự khác biệt giữa **khử trùng đẳng cấu D1 (`Canonical Hash`)** và **nén đặc trưng bất biến cho Online Surrogate**, cũng như lý do NB201 giữ `19d struct_active` (giảm từ `30 raw one-hot`) và không gộp khóa D1.
2. **Nắm chắc 100% luồng chạy 1 seed của nhánh V5 tối ưu (`v5b_struct_low`):**
   - Tách bạch rõ `Input`, `Params`, `Output`, nguồn lấy `val_obs` / `val_true` / `test_accuracy`, 3 kho dữ liệu (`pop`, `Low/High-Archive`, `seen_dedup` D1), cơ chế `ExtraTrees` + `UCB` + `1 Explore`, và lịch `refit mỗi 2 batch`.
3. **Xây dựng bộ trực quan hóa HTML động (2 trang liên kết nhau):**
   - **Trang 1:** Sơ đồ Pipeline SVG động cho 1 seed V5 tuân thủ đúng template Dark Mode glassmorphism.
   - **Trang 2:** Trang ví dụ thực tế chạy bit-exact trên 1 seed (`DEMO_SEED = 99901`, `nb201_cifar100`) hiển thị `Input → Xử lý → Output` và bàn giao dữ liệu giữa từng bước.
4. **Rà soát và chuẩn hóa bản ghi chú cá nhân `v5sum.txt`** khớp hoàn toàn với mã nguồn đóng băng trong `v5/src/`.

---

## 2. Tình Trạng Hiện Tại

- **Kiến thức kỹ thuật & kiểm chứng thực nghiệm:** **HOÀN TẤT 100%.**
  - Đã kiểm chứng bằng Python trên `example.py` (`NB101`):
    - `26 raw`: `[1,1,0,1,0,0,0,0,0,1,1,0,0,0,0,0,1,1,0,1,1, 0,1,1,1,2]`
    - `19 struct` (`addons/v3_struct.py`): `[1,1,1,1,1, 0,1,1,1,2, 5,9,3,0,4,4,3,1,1]`
    - `9 invariant` (`v5/src/features_v5.py`): `[5,9,3,0,4,4,3,1,1]`
  - Đã kiểm chứng thực nghiệm trên `nb201_cifar100_200` (`ExtraTrees`, 10 seeds): `ops6` (`0,218 → 0,485`) và `raw30` (`0,238 → 0,403`) thua xa `19d struct_active` (`0,592 → 0,850`, `533` vector duy nhất); thử nghiệm thêm `compact_7d` (`321` vector) đạt Spearman tương đương (`0,618 / 0,709 / 0,850`).
  - Đã chạy trace bit-exact `run_algorithm(space, "v5b_struct_low", seed=99901)` trên `nb201_cifar100` (trùng khớp từng số với `notebooks/v5_walkthrough.ipynb`): `15.120 / 15.200` epochs (`360L + 54H`), mạng thắng `idx = 2053`, 3 trials thật `[0.7274, 0.7346, 0.7306]`, `val_obs_200e = 0.7346`, `val_true_200e = 0.73087`, `AUAC = 0.71952`, `Confirmed-High AUAC = 0.70587`.
- **Bộ trực quan HTML 2 trang:** **HOÀN TẤT & ĐÃ CẬP NHẬT SẠCH** tại `docs/htmls/v5_pipeline_1seed.html` và `docs/htmls/v5_example_1seed.html`, có liên kết chuyển trang 2 chiều và đã tích hợp mục **4 Điểm Dễ Nhầm (Q&A)**.
- **Bản ghi chú `v5sum.txt`:** Người dùng đã sửa lại qua nhiều vòng đối chiếu; hiện **khớp ~100%** với mã nguồn `v5b_struct_low`.
- **Tình trạng dữ liệu máy local:**
  - `v4_runs/gate01/nb201_cifar100_{12,200}/features.npz` tồn tại và chạy bình thường.
  - 2 file phụ trợ `v5_runs/cache/nb201_train_times.npz` và `eda_results/nb201_full_accuracy_by_arch.csv` hiện **không có sẵn** trên bản checkout local này (tuy nhiên các giá trị `ori-test = 0.72643` và `GPU time = 365.984,3s` của `SEED = 99901` vẫn đọc được từ cell output đã lưu trong `notebooks/v5_walkthrough.ipynb`, và số liệu Confirmatory `n = 180` đầy đủ nằm trong `docs/FINAL_V5_REPORT.md`).

---

## 3. Những File Liên Quan

### 3.1. File sản phẩm mới & file ghi chú của phiên làm việc
| File | Vai trò |
|---|---|
| `docs/htmls/v5_pipeline_1seed.html` | **Trang 1:** Sơ đồ Pipeline HTML + SVG động (5 tầng, 10 node, 11 luồng gồm 2 vòng lặp phản hồi) mô tả toàn bộ 1 seed `v5b_struct_low`. |
| `docs/htmls/v5_example_1seed.html` | **Trang 2:** Ví dụ thực tế bit-exact `DEMO_SEED = 99901` (`Input`, `Params`, `Output`, mục Q&A 4 điểm dễ nhầm, và chuỗi bàn giao `B0 → B6`). |
| `docs/HANDOFF_V5_UNDERSTANDING_AND_VISUALS.md` | Tài liệu handoff hiện tại. |
| `v5sum.txt` | Ghi chú tóm tắt quy trình V5 bằng ngôn ngữ cá nhân của người dùng (đã hiệu đính khớp code). |

### 3.2. Mã nguồn & tài liệu tham chiếu (Read-Only — KHÔNG chỉnh sửa)
| Nhóm | File |
|---|---|
| **Lõi thuật toán V5** | `v5/src/algorithms.py`, `v5/src/surrogate.py`, `v5/src/operators.py`, `v5/src/features_v5.py`, `v5/src/data.py`, `v5/src/budget.py`, `v5/src/stats.py` |
| **Đặc trưng V3/V4 & ví dụ** | `addons/v3_struct.py`, `v4/src/v4_4/features.py`, `v4/src/v4_5/nb201_features.py`, `selfmade/nb101.py`, `example.py` |
| **Báo cáo & Preregistration** | `docs/FINAL_V5_REPORT.md`, `docs/V5_MASTER_SUMMARY.md`, `docs/V5_FEASIBILITY_AND_ORCHESTRATION.md`, `docs/V5_PROPOSAL_3_DIRECTIONS.md`, `docs/GATE01_RESULTS_FINAL.md`, `v5/reports/01_v5_preregistration.md`, `v4/reports/v4_4_report.md` |
| **Notebook minh họa** | `notebooks/v5_walkthrough.ipynb` (được người dùng di chuyển từ thư mục gốc sang `notebooks/` cùng các file `.ipynb` khác) |

---

## 4. Những Gì Đã Sửa / Thay Đổi

1. **Tạo mới Trang 1 (`docs/htmls/v5_pipeline_1seed.html`):**
   - Áp dụng nguyên vẹn khung HTML/CSS/Tailwind/SVG engine theo prompt người dùng cung cấp, chỉ điền `PIPELINE_DATA` với 5 tầng (`Khởi Tạo & CRN`, `Quần Thể & D1`, `Surrogate Tầng 0`, `Multi-Fidelity`, `Chốt Đỉnh & Test`), bố trí lưới `5×2` chống cắt cạnh khi vẽ 2 vòng lặp phản hồi dưới đáy (`Refit mỗi 2 batch`, `Aging FIFO • Vòng mới`).
   - Thêm nút điều hướng `Trang 2 • Ví dụ thực tế 1 Seed →` trên thanh công cụ.
   - *(Lưu ý: ban đầu tạo ở `docs/v5_pipeline_1seed.html`, sau đó người dùng di chuyển sang `docs/htmls/`.)*
2. **Tạo mới Trang 2 (`docs/htmls/v5_example_1seed.html`):**
   - Dùng dữ liệu chạy thật từ `v5/src/algorithms.py` (`SEED = 99901`, `nb201_cifar100`) để trình bày:
     - **Phần 1:** 3 thẻ tổng quan `INPUT` (`SearchSpaceData`), `PARAMS` (`AlgorithmConfig`), `OUTPUT` (`RunResult` + `stats.py`).
     - **Phần 2:** 7 bước (`B0 → B6`) theo khung 3 cột `📥 Input nhận vào → ⚙️ Xử lý bên trong → 📤 Output xuất ra`, kèm bảng thật (10 mạng khởi tạo, bảng chấm `μ/σ/UCB` trên pool 24 con tại `step 18`, 2 mạng nâng cấp Chu kỳ 1, và các mốc phá kỷ lục `High #1 → #54`).
3. **Cập nhật hiệu đính sâu vào cả 2 file HTML (`docs/htmls/`):**
   - Cập nhật mô tả, `config`, `notes` trong drawer 6 node trọng yếu của `v5_pipeline_1seed.html` (`crn_init_high`, `aging_pop`, `et_ucb_select`, `promotion_gate`, `tail_fill_select`, `report_only_eval`).
   - Bổ sung **Phần 1B (`#concepts`) • 4 Điểm Quan Trọng Dễ Nhầm (Q&A)** vào `v5_example_1seed.html` (phân biệt 3 kho dữ liệu, 3 trials thật `[0.7274, 0.7346, 0.7306]` của `idx=2053`, lý do dùng ExtraTrees & Explore `1/23`, lịch refit `7 batch/cycle`) và chỉnh chính xác mô tả từng bước `B0–B6`.
4. **Rà soát `v5sum.txt`:** Người dùng tự chỉnh sửa file `v5sum.txt` qua 3 lượt góp ý cho đến khi chuẩn xác hoàn toàn.
5. **Không sửa code sản xuất:** Mọi file `.py` trong `v5/`, `v4/`, `addons/`, `selfmade/` giữ nguyên trạng thái ban đầu.

---

## 5. Những Lỗi / Sai Đã Gặp & Lý Do

### 5.1. Các lỗi hiểu nhầm về thuật toán V5 đã phát hiện & đính chính
| # | Điểm hiểu sai ban đầu | Bản chất đúng trong code | Lý do dễ nhầm |
|---|---|---|---|
| 1 | Chỉ đưa 3 mạng val thấp nhất khởi tạo vào `Low-Arc` | **Tất cả 10 mạng khởi tạo** đều vào `Low-Arc` + `pop`; top 2 đo thêm `200e` vào `High-Arc` nhưng vẫn ở trong `Low-Arc`. | Nhầm với quy trình tách tập rời nhau; thực tế `High-Arc ⊂ Low-Arc`. |
| 2 | Cha mẹ TCMD1 lấy từ `Low-Arc`; xóa mạng cũ khỏi `pop` vì "đã có điểm rồi" | Cha mẹ lấy từ **`pop` (hàng đợi FIFO 10 slot)**; xóa mạng già nhất để tránh 1 mạng ăn may nhiễu dương thống trị mãi (vẫn giữ nguyên trong `Low-Arc`). | Gộp chung vai trò của 3 cấu trúc dữ liệu riêng: `pop` (bể cha mẹ), `Archive` (kho lưu dài hạn), `seen_dedup` (bộ lọc D1). |
| 3 | Suất Explore random trong `16 + 24 - 1` mạng | Chỉ bốc ngẫu nhiên **1 trong `23` con còn lại của `Pool D1` (`24 - 1`)**, tuyệt đối không bốc từ `Low-Arc`. | Trộn tập train `.fit()` (`Low-Arc`) với tập ứng viên `.predict()` (`Pool D1`). |
| 4 | Hiểu `min_samples_leaf = 2` là "2 layer / 2 tầng cây" | Nghĩa là **mỗi nút lá phải chứa tối thiểu 2 mẫu dữ liệu** (`max_depth = None`, cây mọc tự do). | Dễ nhầm số `2` với độ sâu cây `max_depth`. |
| 5 | Hiểu nhầm `ExtraTrees` chỉ cập nhật 1 lần/cycle hoặc dùng `24` con mới để `.fit()` | `1 cycle` NB201 gồm **`7` batch**; `ExtraTrees` **đập đi xây lại từ đầu** trên toàn bộ `Low-Arc` ở các batch chẵn (`batch_idx % 2 == 0` → 3–4 lần/cycle), còn `Pool D1` luôn là 24 con mới để `.predict()` ở mọi batch. | Nhầm giữa số lượng batch trong 1 cycle (`7` batch) với vòng lặp ngoài của cycle (`25` cycle). |
| 6 | Hiểu `val_obs_200e` đến từ ExtraTrees và cuối seed "chạy thật để lấy GT 200e" | `ExtraTrees` chỉ dự đoán `12e`; **`val_obs_200e` đã là điểm đo thật 1 trial qua CRN** ở Promotion Gate; cuối seed không train lại mà hậu kiểm mở khóa `val_true_200e` (TB 2–3 trials) và `test_accuracy` (từ file CSV riêng, không nằm trong `v4_runs/gate01/*.npz`). | Nhầm lẫn giữa chế độ mô phỏng 1 trial có nhiễu (`val_obs`) với nhãn trung bình ẩn (`val_true`) và tường lửa `Report-Only`. |
| 7 | Tưởng NB201 "tăng từ 6 lên 19 đặc trưng" còn NB101 giảm còn 9 | NB201 thực chất giảm **`30 one-hot → 19 struct_active`** (không bị nhiễu hoán vị nút như NB101); NB101 bắt buộc cắt `19 → 9` vì 10 cột tọa độ nút gây nhiễu đẳng cấu. | Biểu diễn khái niệm NB201 có 6 cạnh, nhưng biểu diễn `raw` cho cây là 30 bit one-hot. |

### 5.2. Lỗi kỹ thuật nhỏ trong quá trình chạy lệnh kiểm tra trên máy local
1. **Lỗi escape dấu ngoặc kép trên Windows PowerShell 5.1:** Chạy `python -c "..."` có `\"` bên trong bị PowerShell cắt chuỗi gây `SyntaxError` → khắc phục bằng ghi script ngắn ra thư mục scratch và chạy bằng `.\venv37\Scripts\python.exe <script.py>`.
2. **`FileNotFoundError` cho `nb201_train_times.npz` và `nb201_full_accuracy_by_arch.csv`:** Hai file cache/CSV lớn này không tồn tại sẵn trong thư mục checkout hiện tại → khắc phục bằng truyền `require_train_times=False` khi chạy trace trên `v4_runs/gate01/nb201_cifar100_{12,200}/features.npz`, và đối chiếu số liệu `ori-test` / `GPU time` từ output đã lưu trong `notebooks/v5_walkthrough.ipynb` & `docs/FINAL_V5_REPORT.md`.

---

## 6. Bước Tiếp Theo Cần Làm

1. **Bổ sung hoàn thiện Trang 2 (`docs/htmls/v5_example_1seed.html`) *(tùy chọn)*:**
   - Thêm số liệu `ori-test = 0.72643` và `GPU mô phỏng = 365.984,3s` của `SEED = 99901` (từ `notebooks/v5_walkthrough.ipynb` Cell 9) cùng bảng tóm tắt `Test Report-Only` (`n = 180` seeds) để trang ví dụ có đủ cả trục `Equal-Time` lẫn đối chứng `Test Accuracy`.
2. **Tạo thêm Ví dụ 1 Seed cho NB101 *(tùy chọn nếu cần đưa vào luận văn/slide)*:**
   - Dựng thêm 1 trang hoặc tab chuyển đổi sang `nb101_cifar10` (`36e → 108e`, `9d invariant`, `l_low = 6`, `17` chu kỳ → `112L + 38H = 8.136e`) để minh họa song song cả 2 benchmark.
3. **Khôi phục file cache/CSV nếu cần chạy lại đầy đủ `notebooks/v5_walkthrough.ipynb` trên máy local:**
   - Lấy lại `v5_runs/cache/nb201_train_times.npz` và `eda_results/nb201_full_accuracy_by_arch.csv` (từ gói closeout `V5_FINAL_CLOSEOUT_20261218.zip` hoặc chạy lại `v5/tools/extract_nb201_train_times.py` nếu có file `.pth`).
4. **Dọn dẹp & quản lý Git working tree:**
   - Rà soát lại việc di chuyển các file `.ipynb` vào `notebooks/`, quyết định commit hay ignore `v5sum.txt`, và commit `docs/htmls/*.html` cùng file handoff này (đảm bảo không chạm vào các file khóa trong `v5/`).
5. **Chuyển sang soạn thảo luận văn / slide bảo vệ:**
   - Dùng trực tiếp bộ 4 tài liệu đã đồng bộ 100%: `docs/V5_MASTER_SUMMARY.md`, `docs/FINAL_V5_REPORT.md`, `docs/htmls/v5_pipeline_1seed.html`, `docs/htmls/v5_example_1seed.html` (và `v5sum.txt` làm dàn ý nói ngắn gọn khi thuyết trình).
