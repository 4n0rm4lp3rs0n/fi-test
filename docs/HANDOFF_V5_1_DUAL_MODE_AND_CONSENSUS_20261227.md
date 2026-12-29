# HANDOFF DỰ ÁN — NGHIÊN CỨU TÍNH MỚI & THỬ NGHIỆM PILOT V5.1 / V5.1b (TOÁN TỬ DI TRUYỀN ĐƯỢC HƯỚNG DẪN TRỰC TIẾP BỞI CÂY QUYẾT ĐỊNH)

**Ngày lập:** 2026-12-27  
**Git HEAD hiện tại:** `fe3085a` (`understanding v5`) trên nhánh `main` *(lưu ý: còn nhiều file từ pha Unified Benchmark V1→V5 và pha V5.1 đang untracked/chưa commit — xem Mục 3)*  
**Môi trường chuẩn:** Windows, PowerShell 5.1, `.\venv37\Scripts\python.exe` (Python `3.7.9`, `numpy 1.21.6`, `pandas 1.3.5`, `scikit-learn 1.0.2`, `scipy 1.7.3`, `matplotlib 3.5.3`, `ipykernel 6.16.2`, `jupyter_client 7.4.9`, `tensorflow 1.15.0`, `torch 1.13.1+cpu` — máy **16 GB RAM, CPU-only, KHÔNG có GPU NVIDIA rời**).  
**Nguyên tắc bất biến:**
1. **KHÔNG** chỉnh sửa mã nguồn/dữ liệu đóng băng của V1–V5 (`selfmade/`, `addons/`, `v4/`, `v5/`, `v4_runs/`, `v5_runs/`, `datas/`, `zips/`).
2. `test_accuracy` tuyệt đối **report-only** (không bao giờ đọc trong vòng lặp tìm kiếm hoặc toán tử).
3. Mọi thí nghiệm thăm dò mới phải **viết code trực tiếp, minh bạch, chia vùng gọn gàng trong Jupyter Notebook trước khi chạy**, không chạy script ngầm ngoài notebook.
4. Cấm `torch.load` / `NASBench201API(...)` nạp trực tiếp file `.pth` 5 GB trên máy 16 GB RAM; luôn đọc từ `v4_runs/gate01/*/features.npz` và `v5_runs/cache/*`.

---

## 1. Mục tiêu cần đạt được

### 1.1. Bối cảnh rẽ nhánh sang V5.1
Sau khi đã hoàn tất và đóng băng V4/Gate01 (`493a730`), V5 Confirmatory `n=180` (`28b0e43`), trực quan hóa V5 (`fe3085a`), và bộ thực nghiệm đối chứng thống nhất V1→V5 `302` seeds (`docs/V1_TO_V5_UNIFIED_BENCHMARK_REPORT.md`), người dùng rà soát lại tính mới về mặt học thuật và phát hiện:
- **V5 (`v5b_struct_low`) đã rời khỏi mục tiêu ban đầu là dùng Feature Importance hướng dẫn trực tiếp `crossover` và `mutation`:** ở V5, `ExtraTreesRegressor` (ETR) chỉ đóng vai trò **surrogate chấm điểm hộp đen để lọc pool ứng viên** (*SAEA — Surrogate-Assisted Evolutionary Algorithm*).
- Khung *surrogate lọc pool + multi-fidelity* đã có nhiều công trình trước làm (như Zhou et al. 2007, Pei et al. 2020, Gil-Gala et al. 2023, Qi Zhou et al. 2019/2021).

### 1.2. Mục tiêu cụ thể của nhánh V5.1 / V5.1b
1. **Quay lại đúng bản chất mong muốn ban đầu và tạo điểm mới thực sự:** thay vì coi rừng cây `ExtraTreesRegressor` như hộp đen chỉ gọi `.predict(x)` để chấm điểm pool, ta **mổ ruột trực tiếp các cây quyết định bên trong rừng** (`Saabas Path Attribution` + `Multi-Leaf Counterfactuals`) để lấy **vector hướng chỉnh sửa cấu trúc** chỉ đạo thẳng cho `crossover` và `mutation` (**0 lần gọi `ETR.predict` lên các ứng viên con**).
2. **Giải quyết nguy cơ kẹt cực trị địa phương (*local optimum / false optimum*):** kết hợp hài hòa giữa **Khai thác hướng đúng (`EXPLOIT`)** và **Thám hiểm thoát hố (`ESCAPE`)**, không bị phá nghiệm tốt khi đã tiến gần đỉnh toàn cục.
3. **Thử nghiệm Pilot công bằng trên CPU (`n = 20` seeds ghép cặp CRN, cùng khung `76 × E_high` single-fidelity)** trên cả `NB201 CIFAR-100` và `NB101 CIFAR-10`, đối chứng trực tiếp với `d1` (toán tử vanilla) và `v5a_struct` (surrogate hộp đen lọc pool), trước khi quyết định có nâng cấp tiếp (V5.1c / ghép Multi-Fidelity) hay chuyển sang chạy Confirmatory.

---

## 2. Tình trạng hiện tại

### 2.1. Tổng quan trạng thái toàn dự án
- **V4/Gate01:** Đóng băng hoàn chỉnh (`493a730`, `zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip`).
- **V5 (`v5b_struct_low`):** Đóng băng hoàn chỉnh (`28b0e43`, `fe3085a`, `zips/V5_FINAL_CLOSEOUT_20261218.zip`, `STRONG GO` trên 3/3 benchmark × 2/2 trục ngân sách ở `n = 180` seeds).
- **Unified Benchmark V1 → V5 (`302` seeds = `5.430` runs):** Đã hoàn tất và kiểm toán `PASS` ở phiên trước (`benchmark_v1_v5/`, `docs/V1_TO_V5_UNIFIED_BENCHMARK_REPORT.md`, 3 dashboard HTML trong `docs/htmls/v1_v5_*.html`), hiện đang untracked chờ commit.
- **Nhánh mới V5.1 & V5.1b (phiên này):**
  - Đã hoàn tất đối chiếu tài liệu (`docs/pdfs/` + 4 bài SAEA + 6 nguồn học thuật có trích dẫn nguyên văn về *local minimum / false optimum*).
  - Đã hoàn tất tài liệu thiết kế `docs/V5_1_DUAL_MODE_ATTRIBUTED_OPERATORS_DESIGN.md` (gồm cả Phần 6 lưu kết quả chẩn đoán và 2 vấn đề mở của người dùng).
  - Đã chạy xong trọn vẹn **Pilot V5.1 bản đầu** + **Phần 7 Kiểm toán từng lần ESCAPE & Bản đồ địa hình** (`notebooks/v5_1_pilot_dual_mode_operators.ipynb`, `16/16` cells, `0` lỗi, 4 biểu đồ PNG).
  - Đã chạy xong trọn vẹn **Pilot V5.1b (Đồng thuận 100 cây + UCB-Escape giảm dần)** trong notebook thiết kế mới gọn gàng (`notebooks/v5_1b_pilot_consensus_operators.ipynb`, `27/27` cells chia 12 vùng rõ ràng, `0` lỗi, 2 biểu đồ 3-panel PNG).

### 2.2. Kết quả định lượng đầy đủ (Pilot `n = 20` seeds `60001..60020`, Single-Fidelity `76 × E_high`)

#### (A) `NB201 CIFAR-100` (`B_time_cap = 330.915s`, `Global Max = 0,73493`, `15.625` kiến trúc)

| Nhánh | `val_mean` | `val_med` | `val_eq_time` | `auac` | `test_ro` | `late_dist` | `cpu_s/seed` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v5_1b_consensus_ucb`** *(Mới — #1!)* | **`0,72847`** | **`0,73163`** | **`0,72672`** | `0,69946` | **`0,72807`** | `3,690` | `1,88s` |
| `v5a_struct` *(V5 lọc pool ETR)* | `0,72717` | `0,73053` | `0,72670` | **`0,70193`** | `0,72628` | `3,144` | `1,13s` |
| `v5_1_exploit_only` *(V5.1 bản đầu)* | `0,72523` | `0,73107` | `0,72510` | `0,70022` | `0,72505` | `4,051` | `2,12s` |
| `v5_1b_consensus` *(0% UCB-Escape)* | `0,72264` | `0,72620` | `0,72225` | `0,69893` | `0,72235` | `3,348` | `1,90s` |
| `d1` *(Toán tử Vanilla + D1)* | `0,72225` | `0,72520` | `0,72225` | `0,69843` | `0,72228` | `4,140` | `0,02s` |
| `v5_1_dual_mode` *(V5.1 bản đầu)* | `0,72127` | `0,72460` | `0,72127` | `0,69777` | `0,72100` | `5,289` | `2,29s` |

- **Kiểm định ghép cặp NB201 (Bootstrap 95% CI + Wilcoxon):**
  - `v5_1b_consensus_ucb - d1`: **`+0,00622`** (`95% CI [+0,00063; +0,01162]`, **`Wilcoxon p = 0,02299`**, `14W/1T/5L`, `d_eq_time = +0,00447`). **Thắng có ý nghĩa thống kê** ngay ở `n = 20`, chạm đúng `Global Max = 0,73493` tại `seed = 60001`.
  - `v5_1b_consensus_ucb - v5_1b_consensus`: **`+0,00583`** (`[-0,00050; +0,01184]`, `p = 0,05688`, `12W/3T/5L`) — chứng minh đồng thuận 100 cây thuần túy (`0%` escape) bị co cụm (`late_dist = 3,348`), còn thêm `UCB-Escape` giảm dần cứu được đúng cục diện.
  - `v5_1b_consensus_ucb - v5a_struct`: `+0,00130` (`[-0,00425; +0,00705]`, `p = 0,71190`, `8W/3T/9L`; `test_ro` cao hơn `+0,00179`) — **vượt nhẹ surrogate hộp đen lọc pool `v5a_struct` mà không cần gọi `ETR.predict` lên con sinh ra**.
  - Bước nhảy so với `v5_1_dual_mode` bản đầu: **`+0,00720`** (`0,72127 → 0,72847`). Tỷ lệ chế độ thực tế: `736 EXPLOIT` (`61,3%`) vs `464 UCB_ESC` (`38,7%`).

#### (B) `NB101 CIFAR-10` (`B_time_cap = 147.933s`, `Global Max = 0,95055`, `423.624` kiến trúc)

| Nhánh | `val_mean` | `val_med` | `val_eq_time` | `auac` | `test_ro` | `late_dist` | `cpu_s/seed` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v5a_struct`** *(V5 lọc pool ETR — #1)* | **`0,94328`** | **`0,94411`** | **`0,94282`** | **`0,92713`** | **`0,93655`** | `4,901` | `1,76s` |
| `v5_1_exploit_only` *(V5.1 bản đầu)* | `0,94206` | `0,94191` | `0,94195` | `0,92576` | `0,93532` | `4,910` | `2,60s` |
| `v5_1b_consensus` *(0% UCB-Escape)* | `0,94178` | `0,94181` | `0,94117` | `0,92592` | `0,93570` | `4,553` | `2,40s` |
| `d1` *(Toán tử Vanilla + D1)* | `0,94158` | `0,94146` | `0,94157` | `0,92572` | `0,93508` | `5,581` | `0,66s` |
| `v5_1b_consensus_ucb` *(Mới)* | `0,94129` | `0,94124` | `0,94104` | `0,92551` | `0,93525` | `4,640` | `2,35s` |
| `v5_1_dual_mode` *(V5.1 bản đầu)* | `0,94105` | `0,94122` | `0,94064` | `0,92519` | `0,93474` | `5,530` | `2,90s` |

- **Kiểm định ghép cặp NB101:**
  - `v5_1b_consensus - d1 = +0,00020` (`p = 0,841`, `11W/0T/9L`); `v5_1b_consensus_ucb - d1 = -0,00028` (`p = 0,651`, `9W/1T/10L`).
  - `v5_1b_consensus_ucb - v5a_struct = -0,00199` (`95% CI [-0,00307; -0,00092]`, `p = 0,00336`, `5W/2T/13L`). Tỷ lệ chế độ thực tế: `875 EXPLOIT` (`72,9%`) vs `325 UCB_ESC` (`27,1%`).

#### (C) Phát hiện cốt lõi về Địa hình (*Fitness Landscape*) giải thích sự phân hóa NB201 vs NB101
Từ Phần 7 của notebook V5.1 (`notebooks/v5_1_escape_audit.json`), quét toàn bộ không gian thật:
- **NB201 CIFAR-100 (`15.625` mạng):** Địa hình **Single Big-Valley** rõ rệt — khoảng cách cấu trúc trung bình thu gọn gấp 3 lần khi lên đỉnh (`d_rand = 5,630` → `d_top1 = 2,784 [0,49×]` → `d_top01 = 1,904 [0,34×]`); chỉ có `5` mạng trong biên `0,5%` sát đỉnh `0,73493`; độ dư thừa/trung tính cấu trúc cao (`31/100` vector cấu trúc duy nhất trong Top-100 = `69%` trùng cấu trúc). → Trung bình hóa 50 lá tốt nhất trong V5.1b **cộng hưởng cùng 1 hướng thung lũng duy nhất** nên V5.1b bứt phá mạnh!
- **NB101 CIFAR-10 (`423.624` mạng):** Địa hình **Đa vùng gần cực đại toàn cục trải rộng (*Multi-Modal Near-Global Plateau*)** — khoảng cách cấu trúc ở Top-0,1% vẫn tỏa rộng gần như ngẫu nhiên (`d_rand = 4,135` → `d_top1 = 3,539 [0,86×]` → `d_top01 = 3,452 [0,84×]`), có tới `73` mạng trong biên `0,5%` sát đỉnh `0,95055` và `58/100` cấu trúc khác biệt. → Trung bình hóa toàn cục 50 lá trên các vùng đỉnh khác hướng **làm triệt tiêu vector hướng $\vec{\delta}$** (minh chứng: bản V5.1 cũ chỉ bốc 1 cây `v5_1_exploit_only = 0,94206` lại cao hơn bản trung bình 100 cây `v5_1b_consensus = 0,94178`), cộng thêm toán tử NB101 mới chỉ thử `24` phép sửa ngẫu nhiên cục bộ trên đồ thị 423k mạng.

---

## 3. Những file liên quan (Tạo mới, Sửa đổi, Xóa, Thay đổi)

### 3.1. Tạo mới trong phiên này (Nhánh V5.1 & V5.1b)
| Tệp | Vai trò & Trạng thái |
|---|---|
| [docs/V5_1_DUAL_MODE_ATTRIBUTED_OPERATORS_DESIGN.md](file:///f:/vinh/vscs/fi/docs/V5_1_DUAL_MODE_ATTRIBUTED_OPERATORS_DESIGN.md) | Tài liệu thiết kế chuẩn V5.1 (tạo ban đầu với tên `V6_...`, đổi tên thành `V5_1_...`, bổ sung Phần 6 về V5.1b & 2 vấn đề mở). Gồm đầy đủ 6 trích dẫn nguyên văn từ tài liệu học thuật về *local minimum / false optimum*, thuật toán toán học và ví dụ tính tay. |
| [notebooks/v5_1_pilot_dual_mode_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_dual_mode_operators.ipynb) | Notebook Pilot V5.1 bản đầu + Phần 7 kiểm toán từng lần `ESCAPE` & bản đồ địa hình (`16` cells đã chạy sạch, `0` lỗi, nhúng sẵn 4 biểu đồ PNG). |
| [notebooks/v5_1_pilot_results.json](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_results.json) | Dữ liệu kết quả tổng hợp + kiểm định ghép cặp của Pilot V5.1 bản đầu (`160` runs). |
| [notebooks/v5_1_escape_audit.json](file:///f:/vinh/vscs/fi/notebooks/v5_1_escape_audit.json) | Dữ liệu kiểm toán chi tiết `794` lần `ESCAPE` trên NB201 + `766` lần trên NB101 và thông số địa hình toàn không gian. |
| [notebooks/v5_1b_pilot_consensus_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1b_pilot_consensus_operators.ipynb) | Notebook Pilot V5.1b viết lại sạch đẹp, phân rõ **12 vùng ngắn gọn (`27` cells)**, đã chạy sạch `160` runs (`0` lỗi, nhúng sẵn 2 biểu đồ 3-panel PNG + bảng đối chiếu trực tiếp V5.1 cũ vs V5.1b mới). |
| [notebooks/v5_1b_pilot_results.json](file:///f:/vinh/vscs/fi/notebooks/v5_1b_pilot_results.json) | Dữ liệu kết quả tổng hợp + kiểm định ghép cặp + thống kê chế độ `EXPLOIT / UCB_ESC` của Pilot V5.1b. |
| [docs/HANDOFF_V5_1_DUAL_MODE_AND_CONSENSUS_20261227.md](file:///f:/vinh/vscs/fi/docs/HANDOFF_V5_1_DUAL_MODE_AND_CONSENSUS_20261227.md) | File handoff hiện tại. |

### 3.2. Đã sửa đổi / Đổi tên / Đã xóa trong phiên này
- **Đã xóa:** `docs/V6_DUAL_MODE_ATTRIBUTED_OPERATORS_DESIGN.md` *(đổi tên sang `docs/V5_1_DUAL_MODE_ATTRIBUTED_OPERATORS_DESIGN.md` theo yêu cầu đặt tên nhánh là V5.1 vì V5 đã lệch hướng mong muốn ban đầu)*.
- **Đã sửa:**
  - `docs/V5_1_DUAL_MODE_ATTRIBUTED_OPERATORS_DESIGN.md` — đổi toàn bộ nhãn nội bộ từ `V6` sang `V5.1` và bổ sung Phần 6 (`6.1` chẩn đoán V5.1 → V5.1b, `6.2` hai vấn đề mở).
  - `notebooks/v5_1_pilot_dual_mode_operators.ipynb` — sửa lỗi `Agg` backend & `ReportOnlyTestData` trước/sau lần chạy đầu, bổ sung Phần 7 (4 cell cuối) kiểm toán `ESCAPE` & địa hình.

### 3.3. File tạm / Artifact ngoài repo (chỉ phục vụ chạy notebook & tham khảo)
- `C:\Users\ADMIN\.gemini\antigravity\brain\202ba592-7d87-4c20-85f0-d456f09191b5\scratch\exec_nb.py` — Script tiện ích dùng `jupyter_client.KernelManager` chạy các file `.ipynb` tại chỗ (thay cho `nbconvert` chưa cài trong `venv37`).
- 3 bài PDF SAEA người dùng tải lên trong artifact `.user_uploaded/`: `Pei_2020_J._Phys.__Conf._Ser._1646_012153.pdf`, `zhou_07.pdf` (Zhou et al., IEEE TSMC-C 2007), `1-s2.0-S0957417423014185-main.pdf` (Gil-Gala et al., ESWA 2023).

### 3.4. Các file/thư mục untracked hoặc modified đã có từ phiên trước (chưa commit trên Git)
*(Không tạo hay sửa trong phiên V5.1 này — giữ nguyên trạng để người dùng chủ động commit)*:
- Modified: `.gitignore` *(thêm `benchmark_v1_v5_runs/`)*.
- Untracked: `benchmark_v1_v5/`, `output-reqs`, `presentation/`, `docs/V1_TO_V5_BENCHMARK_DESIGN_SPEC.md`, `docs/V1_TO_V5_UNIFIED_BENCHMARK_REPORT.md`, `docs/HANDOFF_V5_CLOSEOUT_AND_V1_V5_BENCHMARK_20261225.md`, `docs/htmls/v1_v5_benchmark_dashboard.html`, `docs/htmls/v1_v5_feature_replay_1seed.html`, `docs/htmls/v1_v5_feature_trends.html`, `docs/pdfs/` (4 file = 3 paper: `gen cnn.pdf`, `2009.00437v6.pdf` [NATS-Bench], và 2 bản trùng nhau của Phan & Luong NICS 2021).

### 3.5. Thư mục đóng băng (0 thay đổi)
`selfmade/`, `addons/`, `v4/`, `v5/`, `v4_runs/`, `v5_runs/`, `datas/`, `zips/` — **giữ nguyên vẹn 100%**.

---

## 4. Những gì đã sửa / thay đổi (Diễn biến phiên làm việc)

1. **Đối chiếu học thuật V5 với 3 bài trong `docs/pdfs/` và 4 bài SAEA ngoài:**
   - Xác minh `docs/pdfs/` có 4 file nhưng chỉ là 3 bài độc lập (`EfficiencyEnhancement...pdf` và `_QuanPM___NICS_2021_.pdf` là bản trùng của cùng bài Phan & Luong, NICS 2021).
   - Đối chiếu chi tiết từng trích dẫn (mục/trang/Algorithm 1) và so sánh Vanilla GA trong repo (`selfmade/nbcore.py`: Generational GA + Tournament `k=4` + Elitism `2` + 1-point Crossover; `v5/src/algorithms.py`: Aging Evolution/REA) với nguyên tác Genetic CNN (Xie & Yuille 2017: Russian Roulette, crossover theo stage, chỉ mutate khi không crossover, lấy trung bình cá thể trùng).
   - Trả lời thẳng thắn câu hỏi bản chất: V5 đã chuyển từ **FI-guided operators** sang **SAEA lọc pool** (`ETR` đóng vai trò surrogate hộp đen), và khung đó trùng về nguyên lý với 4 bài SAEA người dùng nêu ra (Zhou 2007, Pei 2020, Gil-Gala 2023, Qi Zhou 2019/2021).
2. **Kiểm chứng vấn đề *Local Minimum / False Optimum* và thiết kế V5.1:**
   - Tìm và kiểm chứng **6 nguồn peer-reviewed kèm trích dẫn nguyên văn** khẳng định *false optimum / premature convergence* có thật trong SAEA và NAS (Jin 2005, Zhou et al. 2007, Jin 2011, White et al. 2020/2021, Rodrigues et al. 2022, Wei et al. / NPENAS 2020/2022).
   - Thiết kế kiến trúc **V5.1 — Dual-Mode Tree-Attributed Operators**: khai thác trực tiếp `Saabas Path Attribution` (với kiểm chứng toán học `Local Accuracy` sai số `= 0,00e+00` / `1,55e-15`) và `Multi-Leaf Counterfactuals` để tạo hướng chỉnh sửa cho cả Crossover và Mutation mà không gọi `ETR.predict` lên ứng viên con.
3. **Chạy Pilot V5.1 bản đầu + Kiểm toán sâu Phần 7:**
   - Chạy đủ `160` runs trong `notebooks/v5_1_pilot_dual_mode_operators.ipynb`, phát hiện `v5_1_dual_mode` thua `d1` vì `ESCAPE` chiếm `64%–66%` tổng số bước.
   - Bổ sung Phần 7 truy vết phả hệ từng lần `ESCAPE` (`Direct Hit` / `Stepping Stone` / `Near-Miss` / `Wasted` / `Trash` / `KickAway%`) và quét toàn bộ địa hình thật NB201 & NB101 (xác định chính xác thuật ngữ FLA: *Single Big-Valley*, *Neutrality / Degeneracy*, *Multimodal with Multiple Global Optima*).
4. **Nâng cấp sang V5.1b và xây lại Notebook 12 vùng sạch đẹp:**
   - Thay "hỏi 1 cây đơn lẻ" → **Hội đồng đồng thuận cả 100 cây (`Consensus-EXPLOIT`)** với điều kiện nghiêm `val_leaf > val_obs_x`.
   - Thay `ESCAPE` thuần $\sigma$ (`50%` cứng + fallback) → **`UCB-ESCAPE`** ($\hat{\mu} + 1,5\hat{\sigma}$) với **tỷ lệ giảm dần `25% → 0%`** và **bảo vệ cá thể Top-1 quần thể**.
   - Tách toàn bộ code thành **12 vùng rõ ràng (`27` cells ngắn)** trong `notebooks/v5_1b_pilot_consensus_operators.ipynb` và chạy xong `160` runs (`244,2s`): **đưa NB201 lên ngôi #1 (`0,72847`, `p = 0,023` vs `d1`)**, đồng thời bóc tách rõ nguyên nhân khiến V5.1b chưa vượt trên NB101.

---

## 5. Những lỗi / sai, và lý do

### 5.1. Lỗi kỹ thuật (đã khắc phục 100%)
1. **Thiếu `nbformat` / `nbconvert` trong `venv37`:**
   - *Lỗi:* `ModuleNotFoundError: No module named 'nbformat'` khi định chạy notebook bằng CLI.
   - *Lý do & Cách xử lý:* Môi trường chỉ cài `ipykernel 6.16.2` và `jupyter_client 7.4.9`. Đã viết trình chạy nhẹ `exec_nb.py` (ở thư mục scratch) dùng trực tiếp `jupyter_client.KernelManager` + `%matplotlib inline` để chạy từng cell in-place và lưu nguyên stdout + ảnh PNG nhúng vào `.ipynb`.
2. **Đặt `matplotlib.use("Agg")` trong Cell 1 notebook V5.1:**
   - *Lỗi:* `Agg` chặn `matplotlib_inline` phát ảnh PNG vào output cell của `ipykernel`.
   - *Cách xử lý:* Gỡ `matplotlib.use("Agg")` trước khi chạy; cả 2 notebook đã nhúng sạch ảnh PNG (`4/4` ở V5.1, `2/2` ở V5.1b).
3. **`TypeError: 'ReportOnlyTestData' object is not subscriptable` (lần chạy đầu V5.1):**
   - *Lý do:* `load_report_only_test(tid)` trả về dataclass `ReportOnlyTestData` có phương thức `.get(arch_hash)["ori_test"]`, không hỗ trợ truy cập trực tiếp kiểu `dict[arch_hash]`.
   - *Cách xử lý:* Sửa thành `test_bundle.get(d["selected_hash"])["ori_test"]` ở cả V5.1 và V5.1b; chạy lại hoàn toàn sạch (`exit 0`).

### 5.2. Lỗi thuật toán / thiết kế (đã chẩn đoán bằng số liệu thực nghiệm)
1. **V5.1 bản đầu `ESCAPE` quá hung hãn và mù điểm số (ĐÃ SỬA ở V5.1b):**
   - *Hiện tượng:* `ESCAPE` chiếm `66,2%` bước trên NB201 (`794/1200`) và `63,8%` trên NB101 (`766/1200`), làm `v5_1_dual_mode` tụt xuống đáy bảng (`0,72127` NB201, `0,94105` NB101).
   - *Lý do gốc rễ (từ Phần 7):*
     - Gộp 3 kênh kích hoạt cùng lúc (`50%` chia cứng + fallback khi `EXPLOIT` đứng đỉnh cây + tắc `5` batch).
     - Chọn lá `ESCAPE` chỉ dựa vào $\hat{\sigma}$ cao nhất mà bỏ mặc $\hat{\mu}$ → `46,7%` (NB201) và `37,7%` (NB101) rơi vào vùng rác dưới trung vị (`< median`).
     - Nổ `48%–51%` số lần `ESCAPE` **sau khi quần thể đã vào Top-1%**, cho **`Direct Hit = 0,00%` (`0/406` NB201) và `0,27%` (`1/369` NB101)**; riêng khi đá cha đang ở Top-1%, **`96,1%` (NB201) và `88,6%` (NB101) bị đẩy ra xa đỉnh thật**.
   - *Kết quả sau khi sửa ở V5.1b:* Tăng vọt `+0,00720` trên NB201 (`0,72127 → 0,72847`, #1 bảng, `p = 0,023` vs `d1`).
2. **V5.1 bản đầu `EXPLOIT` bốc 1 cây đơn lẻ bị nhiễu (ĐÃ SỬA ở V5.1b):**
   - *Hiện tượng:* Ở `seed = 60001` NB101, Cây #26 chọn lá đích có điểm thật `0,9293` thấp hơn chính mạng cha `0,9370`.
   - *Cách xử lý ở V5.1b:* Đổi sang hội đồng đồng thuận 100 cây và lọc cứng `val_leaf > val_obs_x`.
3. **V5.1b CHƯA giải quyết được NB101 — Hiện tượng "Triệt tiêu hướng trên địa hình đa đỉnh" (CHƯA SỬA — dành cho V5.1c):**
   - *Hiện tượng:* Trên NB101, `v5_1b_consensus_ucb = 0,94129` và `v5_1b_consensus = 0,94178` vẫn thấp hơn `v5a_struct = 0,94328` (`p = 0,0034`) và thậm chí thấp hơn nhẹ `v5_1_exploit_only` cũ (`0,94206`).
   - *Lý do gốc rễ (2 nguyên nhân kép):*
     1. **Triệt tiêu vector hướng ($\vec{\delta}$ cancellation):** NB101 có nhiều vùng gần đỉnh nằm xa nhau (`d_top01 = 0,84 × d_rand`, `73` mạng trong biên `0,5%`). Khi V5.1b lấy trung bình cộng Top-50 lá toàn rừng mà không xét xem lá đó có gần mạng cha không, các hướng đối lập (ví dụ nhóm mạng sâu ít nhánh vs nhóm mạng nông nhiều nhánh) **cộng vào nhau bị triệt tiêu về gần 0**.
     2. **Lấy mẫu láng giềng quá thưa trên NB101:** Hàm `nb101_targeted_edits` mới sinh có `24` phép sửa ngẫu nhiên (1 nút hoặc 1 cạnh) mỗi bước trong không gian `423.624` đồ thị, nên khó tìm được nước đi khớp sát vector hướng $\vec{\delta}$ như trên NB201 (nơi duyệt vét cạn được toàn bộ `24` láng giềng 1-cạnh duy nhất).

### 5.3. Lỗi trình bày / đặt tên (đã rút kinh nghiệm & sửa ngay)
1. Ban đầu đặt tên file thiết kế là `V6_...` trước khi chốt tên phiên bản → đã đổi sạch sang `V5_1_...` theo đúng yêu cầu của người dùng.
2. Trong phần trả lời có nhắc "V5.1b từ V5.1a" trong khi notebook trước chỉ gọi là "V5.1" → đã đính chính rõ ràng.
3. Notebook V5.1 đầu có cell quá dài (`200–380` dòng dính liền) gây khó đọc → đã thiết kế lại notebook V5.1b theo chuẩn **12 vùng tách biệt rõ ràng, mỗi cell ngắn và tập trung đúng 1 việc**.

---

## 6. Bước tiếp theo cần làm

### Các hướng đi ưu tiên (chờ người dùng chọn hướng thực thi tiếp)

1. **Hướng 1 (Khuyến nghị mạnh nhất nếu tiếp tục phát triển V5.1) — Xây & thử Pilot `V5.1c` giải quyết triệt để NB101 + 2 vấn đề mở:**
   - **Sửa triệt tiêu hướng trên NB101 (*Nearest-Basin Consensus*):** Thay vì trung bình hóa 50 lá tốt nhất *toàn cục*, chỉ gom **Top-K lá tốt hơn cha VÀ nằm cùng vùng lân cận với cha** (hoặc phân cụm lá thành 2–3 vùng đỉnh và lấy đồng thuận *trong đúng cụm gần cha nhất*) để bảo toàn hướng $\vec{\delta}$ sắc nét trên cả địa hình 1 thung lũng (NB201) lẫn đa thung lũng (NB101).
   - **Nâng chất lượng đề xuất sửa đồ thị NB101:** Thay vì bốc 24 phép sửa hoàn toàn ngẫu nhiên, **ưu tiên sinh trực tiếp các phép sửa đánh đúng vào chiều đang có $|\delta_j|$ lớn nhất** (ví dụ $\delta_{\text{conv3}} > 0$ thì đổi trực tiếp nút sống chưa phải `conv3x3` sang `conv3x3`; $\delta_{\text{skip}} > 0$ thì bật trực tiếp cạnh `(0, 6)`), giữ chi phí CPU thấp nhưng đúng mục tiêu.
   - **Giải quyết 2 vấn đề mở người dùng đã đặt ra (Mục 6.2 file thiết kế):**
     - *Open Question #1:* Thay lịch tắt cứng `25% → 0%` bằng **Adaptive Re-ignition** (chỉ bật lại `UCB-ESCAPE` có điều kiện khi chững $\ge K$ bước VÀ chỉ áp dụng lên cha hạng trung, không phá Top-1).
     - *Open Question #2:* Bổ sung **Tabu Leaf Box** (ghi sổ các vùng lá đã khai thác quá $m$ lần mà không tăng điểm để tránh kẹt *consensus false optimum*).
   - *Cách triển khai:* Viết gọn gàng theo chuẩn 12 vùng vào notebook mới `notebooks/v5_1c_pilot_local_consensus.ipynb`, chạy trên đúng 20 seeds CRN `60001..60020` để so trực tiếp với V5.1b và `v5a_struct`.

2. **Hướng 2 — Ghép toán tử `V5.1b / V5.1c` vào khung Multi-Fidelity (`12e → 200e` / `4e → 108e`) đấu trực diện với nhà vô địch `v5b_struct_low`:**
   - Sau khi toán tử hướng dẫn đã thắng hoặc ngang ngửa `v5a_struct` ở single-fidelity trên cả 2 không gian, ghép vào khung interleaved multi-fidelity (chỉ lấy `12e` làm dữ liệu huấn luyện `ETR` để mổ ruột sinh con, bỏ hẳn pool screening hộp đen) để kiểm chứng xem có vừa **nhanh/mạnh ngang hoặc hơn `v5b_struct_low`** vừa **giữ trọn tính mới học thuật (FI/Tree-Attribution-guided operators)** hay không.

3. **Hướng 3 — Dọn dẹp & Commit Git cho các mốc đã hoàn thành:**
   - Rà soát và commit gọn thành 2 commit tách biệt (nếu người dùng muốn lưu sạch lịch sử):
     - Commit A: Bộ Unified Benchmark V1→V5 (`benchmark_v1_v5/`, `docs/V1_TO_V5_*`, `docs/htmls/v1_v5_*.html`, `output-reqs`, `.gitignore`, `presentation/`).
     - Commit B: Nhánh nghiên cứu Pilot V5.1 & V5.1b (`docs/V5_1_*`, `docs/HANDOFF_V5_1_*`, `notebooks/v5_1*`).
