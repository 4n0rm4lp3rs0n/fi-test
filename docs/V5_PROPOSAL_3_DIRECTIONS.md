# ĐỀ XUẤT NGHIÊN CỨU V5: BA HƯỚNG CẢI THIỆN HIỆU NĂNG ĐƠN GIẢN — KHẢ QUAN CHO STRUCTURE-AWARE GENETIC ALGORITHM TRONG NAS

**Phiên bản:** V5 Proposal v1.0 (Giai đoạn thiết kế trước Pilot & Preregistration)  
**Ngày lập:** 2026-12-17  
**Kế thừa trực tiếp từ:** Chuỗi V1 → V2 → V3 (D1) → V4.1–V4.4 → Gate 0 → Gate01 (đã đóng hồ sơ hoàn chỉnh).  
**Nguyên tắc khoa học bất biến:** Mọi đánh giá chính dùng **validation**; **`test_accuracy` tuyệt đối là report-only** (không bao giờ dùng để tìm kiếm, huấn luyện surrogate, chọn ngưỡng hay chọn hướng); tách bạch rõ **Exploratory Pilot** và **Confirmatory Preregistered**.

---

## 1. Bối cảnh từ V4 sang V5: Vì sao phải đổi cách làm?

### 1.1. Tóm tắt ngắn bài học rút ra sau khi đóng V4 & Gate01
Toàn bộ chuỗi V1–V4 và Gate 0/Gate01 đã chứng minh chặt chẽ 4 sự thật:
1. **D1 (khử trùng kiến trúc theo canonical hash) là đòn bẩy thật mạnh nhất ở ngân sách nhỏ:** Vanilla GA lãng phí ~73% ngân sách vào các kiến trúc đẳng cấu lặp lại; D1 nâng số kiến trúc duy nhất từ ~18,5 lên ~66,8 trong 76 call, mang lại lợi thế `+0,00347` observed val (`≈ +0,0023` true val) trên cùng 76 call.
2. **NB101 `only108` (`pop=5`, 76 calls) đã bão hòa quá sát trần:** D1 một mình đạt `0,9429–0,9431` true val — tức **top 0,26%** trong 423.624 kiến trúc (max toàn không gian là `0,95055`). Dư địa còn lại chỉ `~0,0075` trong khi nhiễu một lần đánh giá đã là `SD = 0,0025` và tương quan val–test trong top-100 chỉ còn `0,28`. Do đó mọi cơ chế đơn-fidelity phức tạp chồng thêm vào đúng bài toán này đều bị nhiễu nuốt chửng.
3. **Các nỗ lực phức tạp trước đây đều sai điểm tựa:**
   - **V1/V2 (FI biên 1 chiều):** 96,4% genome NB101 có gene chết bị cắt tỉa và hiệu ứng từng bit đảo dấu theo phép toán đi kèm (`R²` tuyến tính trong vùng tốt chỉ `0,07`), khiến các công thức điều chỉnh xác suất lai ghép/đột biến theo từng bit bị nhiễu nặng.
   - **Gate 0 / Gate01 (SAFI hard-veto theo global q30):** Ngưỡng phân vị 30% của toàn benchmark quá thấp so với quần thể đã tiến hóa của GA nên chỉ chạm rất ít call và đạt kết luận **NO-GO**.
4. **Đánh giá V4.4 ở `n = 100.000` đã che khuất lợi thế thật sự của đặc trưng cấu trúc:** Khi train Random Forest ngoại tuyến trên `100.000` kiến trúc, đặc trưng `raw` thắng `struct` nhờ đủ dữ liệu để học thuộc lòng bảng tra cạnh/phép toán. **Nhưng một thuật toán GA chạy online ngoài đời thực không bao giờ có 100.000 mẫu — nó chỉ có `n = 20..150` mẫu!**

### 1.2. Hai bằng chứng thực nghiệm mới làm nền tảng cho V5
Các phép đo kiểm trực tiếp trên dữ liệu sạch tại chỗ (cả NB101 full và NB201 đã sửa sạch lỗi đơn vị phần trăm) cho thấy **hai nguồn tín hiệu rất mạnh nhưng chưa từng được khai thác đúng cách**:

#### Bằng chứng 1 — Ở cỡ mẫu online thật (`n = 20..150`), đặc trưng cấu trúc (`struct`) ÁP ĐẢO hoàn toàn `raw` (0 external prior!)
Spearman dự đoán true validation khi huấn luyện Random Forest mặc định từ một tập mẫu ngẫu nhiên cỡ `n` (trung bình 10 lần lặp độc lập):

| Benchmark (dữ liệu sạch) | Dải accuracy (median → max) | `n = 20` (`struct` vs `raw`) | `n = 40` (`struct` vs `raw`) | `n = 80` (`struct` vs `raw`) | `n = 150` (`struct` / `both` vs `raw`) |
|---|---|---:|---:|---:|---:|
| **NB101 `CIFAR-10 / 108e`** | `0,913 → 0,951` | **0,615** vs 0,365 (**+0,250**) | **0,701** vs 0,429 (**+0,272**) | **0,695** vs 0,446 (**+0,249**) | **0,772** / **0,781** vs 0,563 |
| **NB201 `CIFAR-100 / 200e`** | `0,652 → 0,735` *(rộng ~10× NB101)* | **0,663** vs 0,388 (**+0,275**) | **0,749** vs 0,511 (**+0,238**) | **0,794** vs 0,626 (**+0,168**) | **0,817** / **0,834** vs 0,711 |
| **NB201 `ImageNet16-120 / 200e`** | `0,366 → 0,467` *(rộng ~10× NB101)* | **0,661** vs 0,423 (**+0,238**) | **0,784** vs 0,561 (**+0,223**) | **0,800** vs 0,662 (**+0,138**) | **0,821** / **0,843** vs 0,738 |

> **Ý nghĩa cốt lõi:** Ngay cả trong **top 30% kiến trúc tốt nhất** ở `n = 150`, mô hình tự học online từ `struct + raw` đã đạt tương quan xếp hạng **0,530** (`CIFAR-100`) và **0,560** (`ImageNet16-120`) mà **không cần bất kỳ external prior nào**.

#### Bằng chứng 2 — Đòn bẩy Multi-Fidelity (đánh giá ngắn ở epoch thấp để lọc trước khi huấn luyện đầy đủ) rẻ hơn 3× đến 16,7× nhưng giữ lại 91%–100% kiến trúc top-1%

| Cặp độ trung thực (Low → High) | Tỉ lệ rẻ hơn mỗi lần đo | Spearman toàn không gian (`rho_all`) | Spearman vùng top | Tỉ lệ giữ lại kiến trúc Top-1% khi chọn Top-20% ở Low (`recall@20%`) |
|---|---:|---:|---:|---:|
| **NB101 `36e → 108e`** | **3,0×** | **0,9053** | **0,6570** *(vùng `≥ 0,93`)* | **100,0%** |
| **NB201 `CIFAR-100 12e → 200e`** | **16,7×** | **0,8227** | **0,4080** *(top 20%)* | **90,6%** |
| **NB201 `ImageNet16-120 12e → 200e`** | **16,7×** | **0,8240** | **0,4579** *(top 20%)* | **94,3%** |

### 1.3. Bảng tổng quan 3 hướng đề xuất trong V5

| Hướng | Tên gọi ngắn | Cơ chế cốt lõi (siêu gọn) | Đòn bẩy chính | Mức độ phức tạp | Benchmark ưu tiên |
|---|---|---|---|---|---|
| **V5-A** | **Online Structure-Aware Surrogate Pool-Ranking + D1** | Giữ nguyên GA + D1, sinh pool lớn hơn (`20–30` con mới), dùng **1 RF/ExtraTrees học online trên 19 đặc trưng `struct`** để xếp hạng pool và chọn bằng `UCB` / `exploit + explore`. | Khai thác lợi thế **+0,24 Spearman** của `struct` ở cỡ mẫu nhỏ `n = 20..150` (**100% online**, 0 external prior). | **Rất đơn giản** (~40–60 dòng code) | NB201 (`CIFAR-100/200`, `ImageNet16-120/200`), NB101 (`108e`) |
| **V5-B** | **Multi-Fidelity D1 (`36e→108e` / `12e→200e`)** | Trên **cùng tổng ngân sách epoch / thời gian huấn luyện**, tiến hóa D1 ở epoch thấp (`36e` / `12e`) để lọc diện rộng, chỉ nâng cấp top ứng viên sang `108e` / `200e`. | Chi phí sàng lọc rẻ hơn **3× đến 16,7×**, khám phá nhiều gấp nhiều lần kiến trúc duy nhất trên cùng ngân sách thật. | **Rất đơn giản** (~50 dòng code) | NB101 (`36e→108e`), NB201 (`12e→200e` trên `CIFAR-100`, `ImageNet16-120`) |
| **V5-C** | **Multi-Fidelity Structure-Aware GA (V5-A + V5-B)** | Tầng 0 (0 epoch): online `struct` lọc pool trước khi đo `12e/36e` → Tầng 1: đo `12e/36e` → Tầng 2: **Cross-Fidelity Surrogate `(struct + val_low) → val_high`** chọn ứng viên nâng cấp lên `200e/108e`. | Cộng hưởng cả tốc độ sàng lọc của Multi-Fidelity lẫn trí thông minh cấu trúc của `struct`. | **Vừa phải** (~100 dòng code, gồm đủ ablation 2×2) | Cả NB201 (`12e→200e`) và NB101 (`36e→108e`) |

---

## 2. Giải thích toàn bộ thuật ngữ & khái niệm cốt lõi (kèm ví dụ)

Để mọi thành viên đọc tài liệu hoặc phản biện luận văn đều hiểu thống nhất 100%, dưới đây là giải thích ngắn gọn kèm ví dụ cho từng thuật ngữ xuất hiện trong V5:

### 2.1. Canonical Hash & Khử trùng D1 (Isomorphism Deduplication)
- **Định nghĩa:** Trong mạng nơ-ron dạng đồ thị (DAG), hai chuỗi gen khác nhau có thể biểu diễn **cùng một mạng nơ-ron hệt nhau** (do đổi thứ tự đánh số nút hoặc có nút/cạnh chết không nối tới đầu ra nên bị cắt tỉa). **Canonical Hash** là mã băm duy nhất tính sau khi đã cắt bỏ nút chết và chuẩn hóa thứ tự nút. **D1** là quy tắc lọc trước khi đánh giá: trong một nhóm ứng viên con được sinh ra, chỉ ưu tiên chọn những ứng viên có *canonical hash chưa từng được đánh giá*.
- **Ví dụ:** Trong NAS-Bench-101, Kiến trúc 1 có nút 3 là `conv3x3` nhưng không có cạnh nào nối từ nút 3 ra `output`; Kiến trúc 2 có nút 3 là `maxpool3x3` và cũng không nối ra `output`. Mã chuỗi khác nhau nhưng sau khi cắt tỉa nút 3 vô dụng, hai mạng giống hệt nhau → **cùng 1 Canonical Hash** → D1 nhận ra ngay và không tốn tiền huấn luyện lại mạng thứ 2.

### 2.2. Đặc trưng Raw (`raw`) vs Đặc trưng Cấu trúc (`struct` / Structure-Aware)
- **Định nghĩa:**
  - **`raw` (đặc trưng thô theo vị trí gen):** Mã hóa trực tiếp từng cạnh/nút ở đúng vị trí cố định trong chuỗi gen (ví dụ trên NB201 có 6 cạnh × 5 phép toán = vector one-hot **30 chiều**). Mô hình chỉ thấy *"cạnh số 2 có phải `conv3x3` không?"* chứ không biết cạnh đó có nằm trên đường nối từ đầu vào đến đầu ra hay không.
  - **`struct` (đặc trưng cấu trúc đồ thị):** Các tóm tắt có ý nghĩa hình học và chức năng của mạng nơ-ron (trên NB201 và NB101 đều là **19 chiều**): tổng số phép toán từng loại (`conv3x3`, `conv1x1`, `skip_connect`, `avg_pool`, `none`), số nút hoạt động (`active_nodes`), số đường đi nối từ đầu vào đến đầu ra (`input_output_path_count`), độ dài đường đi dài nhất (`longest_path_edges`), bậc vào/bậc ra hiệu dụng của từng nút, số đường đi đi qua từng nút.
- **Ví dụ cụ thể (trên NAS-Bench-201):**
  - Xét kiến trúc `A`: cạnh `0→1: conv3x3`, `0→2: none`, `1→2: conv3x3`, `0→3: skip`, `1→3: none`, `2→3: conv1x1`.
  - `raw(A)` là vector 30 số `0/1` rời rạc: `[0,0,0,1,0 | 1,0,0,0,0 | 0,0,0,1,0 | 0,1,0,0,0 | 1,0,0,0,0 | 0,0,1,0,0]`. Nếu mới chỉ thấy 20 mạng trong lịch sử, rất nhiều trong 30 cột đó hầu như chưa xuất hiện đủ tổ hợp → mô hình đoán mò.
  - `struct(A)` tóm gọn thành các con số giàu nghĩa ngay lập tức: `op_conv3_count = 2`, `op_conv1_count = 1`, `op_skip_count = 1`, `op_none_count = 2`, `input_output_path_count = 2` (gồm đường tắt `0→3` và đường sâu `0→1→2→3`), `longest_path_edges = 3`, cả 3 nút trung gian đều hoạt động. Chỉ cần 20–40 mạng mẫu, cây quyết định học được ngay quy luật mạnh như *"có `≥ 2` cạnh `conv3x3` + có đường `skip` + có ít nhất 2 đường nối đầu-cuối → độ chính xác cao"*.

### 2.3. External Prior (Offline) vs Online Surrogate (Tự học trực tuyến)
- **Định nghĩa:**
  - **External Prior (như V4.4 / Gate 0 / Gate01):** Mô hình dự đoán được huấn luyện *trước* trên hàng chục nghìn kiến trúc có sẵn nhãn của benchmark rồi mới đem vào hỗ trợ GA. Trong thực tế NAS (khi chưa có bảng benchmark), ta không có sẵn 100.000 mạng đã huấn luyện để làm điều này.
  - **Online Surrogate (V5-A và V5-C):** Mô hình dự đoán được khởi tạo **trống hoàn toàn** lúc bắt đầu chạy GA. Sau mỗi thế hệ, khi GA huấn luyện thật thêm vài kiến trúc, ta đem đúng các cặp `(struct(arch), observed_val)` vừa thu được trong chính lần chạy đó để huấn luyện lại surrogate. Không hề mượn bất kỳ dữ liệu bên ngoài nào!
- **Ví dụ:** Ở bước khởi tạo, GA chạy ngẫu nhiên `10` kiến trúc thật → có 10 mẫu. Đến thế hệ thứ 5, GA đã đánh giá `30` kiến trúc → Online Surrogate học từ đúng 30 kiến trúc đó để dự đoán xem trong 25 con sinh ra ở thế hệ thứ 6, con nào hứa hẹn nhất.

### 2.4. Surrogate dạng Ensemble Tree (Random Forest / ExtraTrees) & Độ bất định (`std`)
- **Định nghĩa:** Một **Random Forest (RF)** hoặc **ExtraTrees (ET) Regressor** gồm `T` cây quyết định độc lập (ví dụ `T = 100` cây), mỗi cây được huấn luyện trên một phiên bản lấy mẫu khác nhau của lịch sử `n` kiến trúc. Khi đưa một kiến trúc ứng viên `x` vào, `T` cây sẽ cho `T` con số dự đoán $p_1(x), p_2(x), \dots, p_T(x)$:
  - **Giá trị kỳ vọng (Mean prediction):** $\mu(x) = \frac{1}{T}\sum_{t=1}^T p_t(x)$ — ước lượng độ chính xác dự đoán.
  - **Độ bất định (Uncertainty / Standard Deviation):** $\sigma(x) = \text{std}(p_1(x), \dots, p_T(x))$ — mức độ **bất đồng ý kiến** giữa các cây. Nếu kiến trúc `x` nằm ở vùng đã từng thử nhiều, các cây dự đoán rất giống nhau ($\sigma$ nhỏ). Nếu `x` nằm ở vùng cấu trúc mới lạ chưa từng khám phá, các cây dự đoán rất lệch nhau ($\sigma$ lớn).
- **Ví dụ:** Giả sử có `T = 5` cây dự đoán độ chính xác CIFAR-100 cho 2 ứng viên:
  - Ứng viên `A`: 5 cây đoán `[0.680, 0.682, 0.679, 0.681, 0.678]` → $\mu(A) = 0.680$, $\sigma(A) = 0.0014$ (rất chắc chắn khoảng 68%).
  - Ứng viên `B`: 5 cây đoán `[0.610, 0.660, 0.680, 0.710, 0.740]` → $\mu(B) = 0.680$, $\sigma(B) = 0.0443$ (có thể lên tới 74% vì vùng này chưa thăm dò kỹ!).

### 2.5. Acquisition Function: UCB (`mean + β·std`) và Cơ chế Khai thác – Khám phá (`Exploit + Explore`)
- **Định nghĩa:** Nếu luôn chọn ứng viên có $\mu(x)$ lớn nhất (*greedy argmax*, như sai lầm ở V2), thuật toán sẽ chỉ quẩn quanh những kiến trúc na ná cái đã tốt sẵn và **sụp đổ đa dạng**. **Acquisition Function (Hàm thu nhận)** là quy tắc chấm điểm cân bằng giữa **Khai thác (Exploitation — chọn cái có $\mu$ cao)** và **Khám phá (Exploration — chọn cái có $\sigma$ cao)**.
  - **UCB (Upper Confidence Bound — Cận trên tin cậy):** $\text{UCB}(x) = \mu(x) + \beta \cdot \sigma(x)$, trong đó $\beta \ge 0$ (thường chọn $\beta \in [0.25, 1.0]$) là hệ số khuyến khích khám phá.
  - **Kèm cơ chế Hybrid `Exploit + Explore` (hoặc `ε-greedy`):** Trong mỗi lô cần chọn `B` ứng viên (ví dụ `B = 2` hoặc `B = 4`), ta chọn `B - 1` ứng viên theo UCB cao nhất và luôn dành **1 suất** chọn ngẫu nhiên (hoặc theo $\sigma$ lớn nhất) trong pool các ứng viên D1 mới.
- **Ví dụ (tiếp ví dụ `A` và `B` ở mục 2.4 với $\beta = 0.5$):**
  - $\text{UCB}(A) = 0.680 + 0.5 \times 0.0014 = 0.6807$.
  - $\text{UCB}(B) = 0.680 + 0.5 \times 0.0443 = \mathbf{0.7022}$.
  - Dù cùng trung bình `0.680`, UCB chọn `B` để kiểm chứng xem vùng mới lạ kia có thật sự đạt 74% hay không — nếu đúng, GA nhảy lên đỉnh mới; nếu sai, surrogate cập nhật lại và không mất nhiều call!

### 2.6. Multi-Fidelity (Đa độ trung thực) & Ngân sách công bằng (Equal Epoch / Equal Train-Time)
- **Định nghĩa:** **Fidelity (độ trung thực)** là mức độ đầu tư tính toán khi đánh giá 1 kiến trúc (ở đây là số epoch huấn luyện: thấp `12e`/`36e` vs cao `200e`/`108e`). **Multi-Fidelity NAS** dùng các lần đánh giá rẻ (độ trung thực thấp) để loại nhanh đa số kiến trúc yếu, rồi chỉ dồn chi phí cao cho các kiến trúc xuất sắc nhất.
- **Nguyên tắc công bằng ngân sách (BẮT BUỘC):** Không bao giờ so "100 kiến trúc 12e + 50 kiến trúc 200e" với "50 kiến trúc 200e" rồi gọi là công bằng! Mọi thuật toán phải có **cùng tổng ngân sách $B_{\text{total}}$**, đo theo 2 trục:
  1. **Tổng số epoch huấn luyện (Total Epochs):** $\sum (\text{số lần đo low} \times E_{\text{low}}) + (\text{số lần đo high} \times E_{\text{high}}) \le B_{\text{epochs}}$.
  2. **Tổng thời gian huấn luyện mô phỏng (Simulated Wall-Clock Train Time):** Cộng đúng `train-all-time` (NB201) hoặc `training_time` (NB101) của từng kiến trúc theo đúng epoch đã đo!
- **Ví dụ cụ thể (NB201 `CIFAR-100`, ngân sách tương đương 76 lần train full 200e = `15.200` epochs):**
  - **Baseline D1 (Single-Fidelity 200e):** Chỉ đánh giá được đúng `76` kiến trúc ở `200e` (`76 × 200 = 15.200` epochs).
  - **V5-B (Multi-Fidelity `12e → 200e`):** Dùng `30%` ngân sách (`4.560` epochs) để đánh giá tới **`380` kiến trúc duy nhất ở `12e`** (`380 × 12 = 4.560` epochs), rồi dùng `70%` ngân sách còn lại (`10.640` epochs) để nâng cấp **`53` kiến trúc tốt nhất lên `200e`** (`53 × 200 = 10.600` epochs; tổng `15.160 ≤ 15.200` epochs!). Thay vì chỉ nhìn thấy 76 mạng, thuật toán đã sàng lọc qua **380 mạng** trên cùng tổng chi phí!

### 2.7. Successive Halving & 2-Stage Promotion (Sàng lọc phân tầng & Cổng nâng cấp)
- **Định nghĩa:**
  - **2-Stage Promotion (2 tầng liên tục trong GA):** Mỗi thế hệ, GA sinh và đánh giá một lô nhỏ `M_low` kiến trúc ở epoch thấp (ví dụ 8 mạng ở `12e`), sau đó **Promotion Gate** chỉ chọn top `k_prom` mạng (ví dụ top 2 mạng, tức 25%) nâng cấp lên đánh giá ở `200e`.
  - **Successive Halving (Cắt đôi liên tiếp theo đợt):** Thuật toán chạy một đợt dài đánh giá `N_low` mạng ở `12e`, giữ lại top $1/\eta$ (ví dụ top 20%, $\eta = 5$) để đưa lên `200e`.
- **Ví dụ:** Giống tuyển chọn vận động viên chạy marathon: thay vì cho 100 người chạy đủ 42 km ngay từ đầu (rất tốn thời gian), ta cho 100 người chạy kiểm tra 5 km trước (`12e`), lấy đúng 20 người nhanh nhất vào chạy đủ 42 km (`200e`). Với `recall@20% = 90,6%–100%`, gần như chắc chắn nhà vô địch thật sự nằm trong nhóm 20 người được nâng cấp!

### 2.8. Observed Validation, True Validation, Report-Only Test & Winner's Curse
- **Định nghĩa:** Mỗi kiến trúc trong NB101/NB201 được huấn luyện độc lập 2–3 lần (trials) với seed trọng số khác nhau nên mỗi lần đo có nhiễu ngẫu nhiên:
  - **Observed Validation (`val_obs`):** Kết quả 1 lần đo ngẫu nhiên mà GA thực sự nhìn thấy trong lúc tìm kiếm.
  - **True Validation (`val_true`):** Trung bình validation trên toàn bộ các trials của kiến trúc đó trong benchmark — dùng làm **chỉ số mục tiêu đánh giá chất lượng thật** của kiến trúc mà thuật toán trả về (không bao giờ lộ cho thuật toán lúc search!).
  - **Winner's Curse (Lời nguyền người thắng cuộc):** Khi chọn max trong nhiều kiến trúc bị nhiễu, kiến trúc được chọn thường là kiến trúc có nhiễu dương bất thường (`val_obs > val_true`).
  - **Report-Only Test (`test_true`):** Trung bình độ chính xác trên tập test độc lập (`ori-test`/`x-test` ở NB201, `test_accuracy` ở NB101). **Tuyệt đối chỉ in ở bảng kết quả cuối**, không bao giờ dùng để chọn siêu tham số hay dừng thuật toán.
- **Ví dụ:** Kiến trúc X có 3 lần đo validation trên NB201 CIFAR-100/200 là `[0.695, 0.701, 0.715]`:
  - Lúc GA đánh giá X, hệ thống bốc ngẫu nhiên 1 trial → giả sử ra `val_obs = 0.715` (GA thấy số này).
  - Khi chấm điểm chất lượng thật cuối cuộc chạy, ta lấy `val_true = mean(0.695, 0.701, 0.715) = 0.7037` (chênh lệch `+0.0113` chính là winner's curse).
  - Cuối cùng in kèm `test_true = 0.7042` để kiểm chứng không bị overfit tập validation.

### 2.9. Anytime Curve, Speedup-to-Target & AUAC
- **Định nghĩa:**
  - **Anytime Curve (Đường cong chất lượng theo thời gian):** Đồ thị vẽ **True Validation tốt nhất đã tìm thấy tính đến ngân sách `b`** theo trục hoành là ngân sách đã tiêu (`b` từ 0 đến $B_{\text{total}}$).
  - **AUAC (Area Under Anytime Curve):** Diện tích (hay trung bình) của đường cong Anytime trên toàn bộ khoảng ngân sách — thưởng cao cho thuật toán tìm ra kiến trúc tốt **sớm** thay vì chỉ nhỉnh hơn ở bước cuối cùng.
  - **Speedup-to-Target (Tăng tốc đạt mục tiêu):** Tỉ số ngân sách mà Baseline (D1) cần chia cho ngân sách mà phương pháp V5 cần để đạt cùng một mốc chất lượng mục tiêu $\tau$ (ví dụ mốc `99%` của đỉnh trung vị D1).
- **Ví dụ:** Giả sử trên NB201 `CIFAR-100/200`, D1 cần `12.000` epochs để chạm mốc `true val = 0,715`, còn V5-C chỉ cần `3.600` epochs để chạm đúng mốc `0,715` → **Speedup-to-Target = `12.000 / 3.600 = 3,33×`** (tiết kiệm 70% thời gian GPU!).

### 2.10. Spearman Rank Correlation ($\rho$) & Top-1% Recall (`recall@20%`)
- **Định nghĩa:**
  - **Spearman $\rho \in [-1, +1]$:** Đo mức độ **giữ đúng thứ tự xếp hạng** giữa điểm dự đoán (hoặc `val_low`) và `val_true_high`. Trong NAS ta không cần mô hình đoán trúng tuyệt đối `0.713` vs `0.714`, ta chỉ cần nó xếp mạng giỏi đứng trên mạng dở — vì thế Spearman quan trọng hơn MSE/RMSE.
  - **`recall@20%` cho nhóm Top-1%:** Nếu ta lấy top 20% kiến trúc đứng đầu theo tín hiệu rẻ (`12e/36e`), thì bao nhiêu phần trăm trong số **top 1% kiến trúc xuất sắc nhất thật sự ở `200e/108e`** được giữ lại (không bị loại nhầm)?
- **Ví dụ:** Có 5 mạng với `val_true_200e` thật là `[0.72, 0.70, 0.68, 0.65, 0.60]` (thứ tự 1→5). Surrogate đoán `[0.55, 0.52, 0.49, 0.44, 0.40]` — dù con số tuyệt đối lệch tới 0,17 nhưng **thứ hạng 1→5 khớp 100%** nên **Spearman $\rho = +1,00$**! Còn `recall@20% = 94,3%` trên 15.625 kiến trúc NB201 nghĩa là trong `156` kiến trúc đỉnh cao nhất (top 1%) ở 200e, chỉ cần giữ lại top 20% theo điểm 12e ta đã giữ trúng tới **`147 / 156` kiến trúc đỉnh cao nhất**!

### 2.11. Tournament Selection, Crossover, Mutation & Regularized Evolution (Aging)
- **Định nghĩa:** Đây là 4 toán tử cơ bản của thuật toán di truyền tiến hóa kiến trúc:
  - **Tournament Selection (Chọn lọc đấu loại, cỡ $k = 3$):** Bốc ngẫu nhiên 3 cá thể từ quần thể, chọn cá thể có `val_obs` cao nhất làm cha/mẹ.
  - **Crossover (Lai ghép 1 điểm):** Cắt chuỗi gen của cha và mẹ ở một điểm cắt ngẫu nhiên rồi ghép đầu của cha với đuôi của mẹ để tạo con.
  - **Mutation (Đột biến):** Với xác suất nhỏ `p` (ví dụ 5%–15% mỗi cạnh), đổi ngẫu nhiên phép toán trên cạnh đó sang một phép toán khác.
  - **Regularized Evolution (Tiến hóa có lão hóa / Aging):** Khi quần thể đầy, loại bỏ **cá thể già nhất** (vào quần thể lâu nhất) thay vì luôn giữ cá thể cũ mãi mãi — giúp quần thể tránh bị một kiến trúc ăn may nhiễu dương chiếm chỗ vĩnh viễn.
- **Ví dụ (trên NB201 6 cạnh):** Cha = `(3, 3, 1, 2, 0, 3)`, Mẹ = `(2, 1, 3, 3, 2, 1)`. Cắt tại vị trí `3` tạo con = `(3, 3, 1 | 3, 2, 1)`; đột biến cạnh số 5 (`2 → 3`) ra con cuối `(3, 3, 1, 3, 2, 3)`.

### 2.12. Rank Reversal & Residual Learning ($\Delta = \text{val\_high} - \text{val\_low}$)
- **Định nghĩa:**
  - **Rank Reversal (Đảo ngược thứ hạng):** Hiện tượng mạng nông/nhiều skip-connection học rất nhanh ở vài epoch đầu (`val_12e` cao) nhưng thiếu năng lực biểu diễn nên về sau bị mạng sâu nhiều tích chập vượt mặt ở `200e`.
  - **Residual Learning (Học phần dư tăng thêm):** Thay vì bắt mô hình dự đoán trực tiếp `val_high` từ con số 0, ta cho mô hình học **mức tăng thêm** $\Delta = \text{val\_high} - \text{val\_low}$ rồi tính $\widehat{\text{val\_high}} = \text{val\_low} + \hat{\Delta}(\text{struct}, \text{val\_low})$.
- **Ví dụ:** Mạng `X` (nhiều `skip_connect`) có `val_12e = 0.54`, đến `200e` chỉ tăng thêm $\Delta_X = +0.11 \rightarrow 0.65$. Mạng `Y` (3 cạnh `conv3x3`) cũng có `val_12e = 0.54`, nhưng đến `200e` tăng thêm $\Delta_Y = +0.18 \rightarrow 0.72$. Học trực tiếp phần dư $\hat{\Delta}$ dựa vào `struct` giúp surrogate phân biệt ngay `Y` có tiềm năng bứt tốc lớn hơn `X` dù điểm 12e bằng nhau!

### 2.13. Ablation Study (Thí nghiệm bóc tách thành phần)
- **Định nghĩa:** Chạy thêm các phiên bản *tắt đi từng thành phần một* trên đúng cùng bộ seed và ngân sách để kiểm chứng thành phần nào thực sự tạo ra mức tăng hiệu năng, tránh trường hợp một hệ thống phức tạp thắng chỉ nhờ 1 mảnh ghép đơn giản bên trong.
- **Ví dụ:** Nếu `V5-C` (Online `struct` + Multi-Fidelity) đạt `0.720` còn `D1` đạt `0.705`, ta phải so thêm với `V5-B` (chỉ Multi-Fidelity, tắt `struct`) và `V5-A` (chỉ `struct`, tắt Multi-Fidelity). Nếu `V5-B` đã đạt `0.719`, ta biết trung thực rằng gần như toàn bộ lợi ích đến từ Multi-Fidelity và không cần gánh thêm độ phức tạp của `V5-C`!

### 2.14. Exploratory Pilot vs Preregistered Confirmatory, Paired Bootstrap & Holm Correction
- **Định nghĩa:**
  - **Exploratory Pilot (Thí nghiệm thăm dò):** Chạy nhỏ (ví dụ `20` seed riêng) để kiểm chứng bug, chọn giữa 2–3 thiết kế ứng viên và ước lượng độ lớn hiệu ứng. **Không dùng để tuyên bố khẳng định thống kê.**
  - **Preregistered Confirmatory (Thí nghiệm xác nhận khóa trước):** Sau khi chốt duy nhất cấu hình từ Pilot, ta **đóng băng code + config + bộ seed hoàn toàn mới** (ví dụ `100–180` seed không trùng seed Pilot) và khóa giả thuyết/ngưỡng trước khi chạy.
  - **Paired Comparison (So sánh ghép cặp):** Tại mỗi seed `s`, Baseline và V5 xuất phát từ **đúng cùng một tập kiến trúc khởi tạo `init_common(s)`**, rồi tính hiệu $\Delta_s = \text{V5}_s - \text{Baseline}_s$. Cách này triệt tiêu phương sai do hên xui lúc khởi tạo.
  - **Bootstrap 95% CI & Wilcoxon Signed-Rank + Holm-Bonferroni:** Bootstrap tái lấy mẫu 2.000 lần trên các $\Delta_s$ để cho khoảng tin cậy 95% không giả định phân phối chuẩn; Wilcoxon kiểm định trung vị ghép cặp; hiệu chỉnh **Holm** điều chỉnh p-value khi kiểm định đồng thời nhiều cặp so sánh để tránh kết quả dương tính giả.

---

## 3. Hướng V5-A: Online Structure-Aware Surrogate Pool-Ranking + D1

### 3.1. Ý tưởng cốt lõi
Thay vì cố gắng nhồi nhét Feature Importance vào công thức lai ghép/đột biến từng bit (đã chứng minh thất bại ở V1/V2) hay dùng mô hình offline để veto theo ngưỡng toàn cục (đã NO-GO ở Gate 0/Gate01), **V5-A** giải bài toán theo cách **đơn giản và đúng bản chất nhất**:
- Giữ nguyên bộ sinh ứng viên chuẩn (Tournament + Crossover + Mutation) kết hợp **D1 khử trùng đẳng cấu**.
- Nhưng thay vì chỉ sinh vài con rồi lấy bừa con đầu tiên chưa gặp (như D1 thuần), ở mỗi vòng lặp ta sinh một **pool lớn hơn** gồm $M \in [20, 30]$ ứng viên con hợp lệ và **chưa từng đánh giá** (chi phí sinh & trích xuất đặc trưng cấu trúc trên CPU chỉ mất vài mili-giây — hoàn toàn miễn phí so với huấn luyện mạng!).
- Dùng **một mô hình Online Surrogate duy nhất** (Random Forest hoặc ExtraTrees Regressor) huấn luyện trên **19 đặc trưng cấu trúc `struct`** từ chính các kiến trúc mà GA đã đánh giá tính đến thời điểm hiện tại.
- Xếp hạng toàn bộ pool $M$ ứng viên bằng điểm **UCB ($\mu + \beta\sigma$)**, chọn ra `k_exploit` ứng viên đứng đầu **cộng thêm `k_explore` ứng viên ngẫu nhiên** trong pool để đưa vào đánh giá thật (bảo đảm đa dạng, tuyệt đối không lặp lại lỗi sụp đa dạng của V2).

> **Tại sao V5-A có cơ hội tạo đột phá rõ rệt?**  
> Bằng chứng 1 cho thấy ở `n = 20..150`, `RF(struct)` đạt Spearman **`0,66 → 0,82`** trên NB201 sạch (`CIFAR-100/200` và `ImageNet16-120/200`, dải accuracy rộng gấp ~10× NB101), vượt `RF(raw)` tới **+0,24 đến +0,27**! Hơn nữa toàn bộ quá trình là **100% online NAS hợp lệ** (0 nhãn ngoài) và tạo thành câu chuyện học thuật cực chặt nối tiếp V4.4: *"Ở `n = 100k` offline, `raw` thắng nhờ học thuộc; nhưng ở chế độ online ít mẫu thực sự `n = 20..150`, `struct` áp đảo và trực tiếp cải thiện GA."*

### 3.2. Sơ đồ & các bước xử lý từng vòng lặp

```mermaid
flowchart TD
    A["Khoi tao chung (n_init = 10-16 kien truc duy nhat)"] --> B["Danh gia that -> Luu vao Archive (hash, struct, val_obs)"]
    B --> C{"Con ngan sach call?"}
    C -- "Het" --> Z["Tra ve kien truc tot nhat (bao cao val_true & test_true)"]
    C -- "Con" --> D["Sinh pool M=24 ung vien con hop le & chua co trong Archive (D1)"]
    D --> E{"So mau trong Archive >= n_warmup (vd: 16)?"}
    E -- "Chua du" --> F["Chon ngau nhien B ung vien tu pool (nhu D1 thuan)"]
    E -- "Da du" --> G["Huan luyen Online Surrogate (ET/RF) tren Archive: X=struct, y=val_obs"]
    G --> H["Tinh diem UCB = mean + beta*std cho ca M ung vien trong pool"]
    H --> I["Chon (B-1) ung vien UCB cao nhat + 1 ung vien kham pha (random/max-std)"]
    F --> J["Danh gia that B ung vien -> Cap nhat Archive & Quan the (pop=10-15)"]
    I --> J
    J --> C
```

**Lưu ý quan trọng về kích thước quần thể (`pop_size`):** Khác với V1–V4 bị bó cứng ở `pop = 5` (quá nhỏ, dễ hội tụ sớm), trên V5 ta dùng quần thể hợp lý hơn một chút (ví dụ `pop = 10`, lô đánh giá `B = 2` mỗi vòng, tổng ngân sách thử ở các mốc chuẩn `100` và `150` unique calls) và luôn so sánh trên **cùng `pop_size` và cùng khởi tạo** giữa Vanilla, D1, `V5-A(raw)` và `V5-A(struct)`.

### 3.3. Giải thích từng Module trong V5-A (kèm ví dụ đầu vào → đầu ra)

| # | Tên Module | Chức năng cụ thể | Ví dụ đầu vào → đầu ra |
|---|---|---|---|
| **M1** | **Canonical D1 Pool Generator** | Lấy cha mẹ bằng Tournament Selection, áp dụng Crossover + Mutation để sinh liên tiếp các con hợp lệ, tính `canonical_hash`, loại bỏ ngay con trùng trong pool hoặc đã có trong `Archive` cho tới khi đủ $M = 24$ ứng viên mới tinh. | Đầu vào: quần thể 10 mạng, `Archive` có 40 hash. Đầu ra: đúng 24 mã kiến trúc hợp lệ chưa từng xuất hiện trong 40 hash cũ. |
| **M2** | **Structure-Aware Feature Extractor (`struct`)** | Chuyển từng ứng viên trong pool thành vector **19 đặc trưng cấu trúc** (NB201: `v4_5/nb201_features.py` — nâng cấp bản sạch chỉ đếm op trên cạnh active để loại luôn nhiễu cạnh bị prune; NB101: `addons/v3_struct.py`). | Đầu vào: chuỗi cell NB201 `\|nor_conv_3x3~0\|+...`. Đầu ra: vector 19 số thực `[op_counts(5), active_nodes(3), paths(1), longest(1), indeg(3), outdeg(3), through(3)]`. |
| **M3** | **Online Ensemble Surrogate (`ET/RF Regressor`)** | Khi `len(Archive) >= n_warmup`, huấn luyện 1 mô hình hồi quy `ExtraTreesRegressor` hoặc `RandomForestRegressor` (`n_estimators=100`, `min_samples_leaf=2`, cố định seed) trên ma trận `X_archive (n × 19)` và nhãn `y_archive (n)` là `val_obs` (nếu 1 hash được đo lại nhiều lần thì lấy trung bình `val_obs`). | Đầu vào: `n = 40` kiến trúc đã đánh giá (`40 × 19`). Đầu ra: mô hình đã fit (mất ~25 ms CPU), dự đoán được mảng `100 × 24` của từng cây cho 24 ứng viên. |
| **M4** | **UCB + Diversity Selector** | Từ dự đoán của 100 cây, tính $\mu_i, \sigma_i$ và $\text{UCB}_i = \mu_i + \beta\sigma_i$ cho 24 ứng viên. Chọn ứng viên top-1 theo UCB (`exploit/UCB`) và ứng viên thứ 2 ngẫu nhiên (hoặc top-1 theo $\sigma_i$ trong nửa trên của pool) để đảm bảo không sụp đa dạng. | Đầu vào: 24 cặp $(\mu_i, \sigma_i)$, `B = 2`, $\beta = 0.5$. Đầu ra: 2 ứng viên `[cand_best_ucb, cand_explore]` đưa đi huấn luyện thật. |
| **M5** | **Population & Archive Updater** | Đánh giá thật 2 ứng viên (lấy 1 trial ngẫu nhiên `val_obs`), ghi vào `Archive`, và cập nhật quần thể theo **Regularized Evolution (Aging)** hoặc **(μ + λ) Elitism nhẹ** (giữ tập cha mẹ mạnh nhưng không để 1 cá thể thống trị vĩnh viễn). | Đầu vào: 2 kết quả `val_obs = [0.704, 0.668]`. Đầu ra: `Archive` tăng từ 40 → 42 mẫu, quần thể được cập nhật cho vòng lặp tiếp theo. |

### 3.4. Đo bằng gì & Ablation bắt buộc cho V5-A
Để khẳng định *chính đặc trưng cấu trúc* (chứ không phải chỉ nhờ D1 hay nhờ pool lớn) tạo ra lợi ích, V5-A phải chạy **bộ 5 nhánh ghép cặp cùng seed**:
1. `Vanilla GA` (baseline gốc, không D1).
2. `D1` (khử trùng chuẩn, chọn ngẫu nhiên từ pool — baseline trực tiếp mạnh nhất từ V4).
3. `V5-A (raw)` (đúng hệt V5-A nhưng thay `struct` bằng `raw` one-hot 30 chiều / 26 chiều).
4. `V5-A (struct)` (đề xuất chính: 19 đặc trưng cấu trúc).
5. `V5-A (struct + raw)` *(nhánh kiểm tra xem ghép thêm `raw` khi `n ≥ 80` có tốt hơn `struct` thuần không)*.

**Thước đo chính:** `True Validation` cuối cùng (ở ngân sách `80` và `150` calls), **AUAC** (chất lượng trung bình toàn hành trình), **Speedup-to-Target**, kèm **Online Surrogate Spearman** đo trực tiếp trên từng pool và **`Test Accuracy` (report-only)**.

---

## 4. Hướng V5-B: Multi-Fidelity D1 (`36e→108e` NB101 & `12e→200e` NB201)

### 4.1. Ý tưởng cốt lõi
Nếu V5-A tối ưu *chất lượng từng lần chọn trên cùng số lần đánh giá full-epoch*, thì **V5-B** tấn công thẳng vào nút thắt lớn nhất của NAS thực tế: **tại sao phải huấn luyện đủ `200` epoch (hay `108` epoch) cho cả những mạng yếu rõ rệt ngay từ epoch 12 (hay 36)?**
- Dựa trên Bằng chứng 2: trên NB101, chạy `36e` rẻ hơn **3×** nhưng giữ được **100%** kiến trúc top-1% trong nhóm top-20%; trên NB201, chạy `12e` rẻ hơn **16,7×** nhưng giữ được **90,6%–94,3%** kiến trúc top-1% trong nhóm top-20%.
- **V5-B** dùng cơ chế **2 tầng siêu gọn (2-Stage Multi-Fidelity D1)**:
  - **Tầng 1 (Sàng lọc rẻ ở `E_low`):** GA + D1 tiến hóa trực tiếp trên độ chính xác ở epoch thấp (`12e` trên NB201, `36e` trên NB101) — nhờ chi phí rất rẻ nên chỉ cần 25%–35% tổng ngân sách đã duyệt qua được **hàng trăm kiến trúc duy nhất**!
  - **Tầng 2 (Nâng cấp xác nhận ở `E_high`):** Sau mỗi đợt (hoặc theo cổng nâng cấp tích lũy), lấy những kiến trúc duy nhất xuất sắc nhất theo `val_low` đưa lên huấn luyện đầy đủ `200e`/`108e` cho tới khi hết đúng tổng ngân sách $B_{\text{total}}$.

> **Tại sao V5-B gần như chắc chắn tạo bước nhảy hiệu năng rõ rệt?**  
> Đây là lợi thế **toán học về ngân sách**: thay vì mù mờ chọn 76 mạng trên không gian 15.625 mạng (NB201) hay 423.624 mạng (NB101), V5-B nhìn thấy trước **200–400 mạng** ở `12e/36e` rồi mới tiêu 70% ngân sách vào nhóm top 15%–20% sáng giá nhất! Và code cực kỳ đơn giản — không cần bất kỳ mô hình học máy phức tạp nào.

### 4.2. Sơ đồ & các bước xử lý

```mermaid
flowchart TD
    A["Khoa tong ngan sach B_total (theo tong epoch & wall-clock time)"] --> B["Chia pha/lo: vd 30% ngan sach cho Low-Fidelity (E_low), 70% cho High-Fidelity (E_high)"]
    B --> C["Tang 1 — Low-Fidelity D1 GA: tien hoa & danh gia kien truc duy nhat o E_low (12e/36e)"]
    C --> D["Ghi nhan tat ca (hash, val_low) vao Low-Archive; tru chi phi E_low vao B_total"]
    D --> E{"Da dung du ngan sach Tang 1 (hoac du 1 dot K_low mang)?"}
    E -- "Chua" --> C
    E -- "Du" --> F["Cong nang cap (Promotion Gate): xep hang Low-Archive theo val_low, chon top ung vien chua do E_high"]
    F --> G["Tang 2 — High-Fidelity Evaluation: danh gia that o E_high (200e/108e) cho den het B_total"]
    G --> H["Chon kien truc tot nhat trong High-Archive (bao cao val_true_high & test_true_high)"]
```

*(Biến thể mở rộng tinh tế hơn nhưng vẫn rất gọn: **Interleaved Multi-Fidelity D1** — thay vì chờ xong hẳn Tầng 1 mới chạy Tầng 2, cứ mỗi lô `L = 10` kiến trúc đánh giá xong ở `12e`, ta lập tức nâng cấp `2` kiến trúc tốt nhất trong lô đó lên `200e` và dùng cả phản hồi `200e` để giữ cá thể elite trong quần thể. Biến thể này giúp **Anytime Curve** tăng vọt rất sớm ngay từ đầu cuộc chạy!)*

### 4.3. Giải thích từng Module trong V5-B (kèm ví dụ cụ thể)

| # | Tên Module | Chức năng cụ thể | Ví dụ đầu vào → đầu ra |
|---|---|---|---|
| **M1** | **Budget Accountant (Bộ kế toán ngân sách)** | Theo dõi chính xác chi phí tích lũy theo cả **Tổng Epoch** và **Tổng Thời gian huấn luyện (`train_time` giây)** từ dữ liệu benchmark thật; chặn tuyệt đối không để vượt trần $B_{\text{total}}$. | Ví dụ trên NB201 `CIFAR-100`: `B_total = 15.200 epochs` (tương đương 76 lần train `200e`). Đã đo `380` mạng × `12e` = `4.560` epochs → ngân sách còn lại đúng `10.640` epochs = tối đa `53` mạng ở `200e`. |
| **M2** | **Low-Fidelity D1 GA Engine** | Chạy GA + D1 chuẩn (khử trùng canonical hash), nhưng truy vấn hàm mục tiêu ở `E_low` (`12e` NB201 / `36e` NB101). | Đầu vào: quần thể `pop = 10`, ngân sách Tầng 1 `4.560` epochs. Đầu ra: `Low-Archive` chứa 380 kiến trúc duy nhất kèm `val_obs_12e`. |
| **M3** | **Promotion Gate (Cổng nâng cấp)** | Sắp xếp `Low-Archive` giảm dần theo `val_obs_low`, loại những kiến trúc đã từng đo ở `E_high`, và phát danh sách top ứng viên (tương ứng top `15%–20%`) để nâng cấp. | Đầu vào: 380 kiến trúc kèm `val_obs_12e` (từ `0.18` đến `0.60`). Đầu ra: danh sách 53 kiến trúc đứng đầu (`val_obs_12e ≥ 0.525`) chuyển sang Tầng 2. |
| **M4** | **High-Fidelity Evaluator** | Đánh giá từng kiến trúc được nâng cấp ở `E_high` (`200e`/`108e`), ghi `val_obs_high` vào `High-Archive` và trừ đúng chi phí vào `Budget Accountant`. | Đầu vào: 53 kiến trúc top từ Tầng 1. Đầu ra: 53 giá trị `val_obs_200e` thật (tổng chi phí tích lũy `15.160 ≤ 15.200` epochs). |
| **M5** | **Final Selector & Anytime Logger** | Tại mọi thời điểm ngân sách $b \in [0, B_{\text{total}}]$, ghi nhận kiến trúc tốt nhất đã xác nhận ở `E_high` (và kiểm tra cả biến thể có/không có Finalist Verification kiểu V4.2). | Đầu vào: `High-Archive` gồm 53 kiến trúc. Đầu ra: kiến trúc thắng cuộc kèm `val_true_200e`, `test_true_200e`, và đường cong Anytime theo từng mốc `1.000` epochs. |

### 4.4. Đo bằng gì & Lưu ý công bằng bắt buộc cho V5-B
- **Baseline so sánh bắt buộc (cùng đúng $B_{\text{total}}$):**
  1. `Vanilla GA (E_high only)` — 100% ngân sách chạy ở `200e`/`108e`.
  2. `D1 (E_high only)` — 100% ngân sách chạy D1 ở `200e`/`108e` (baseline V4 mạnh nhất).
  3. `Random Multi-Fidelity` — lấy mẫu ngẫu nhiên ở `E_low` rồi nâng cấp top lên `E_high` (để chứng minh **GA tiến hóa ở `E_low`** thực sự mạnh hơn chỉ lấy mẫu ngẫu nhiên ở `E_low`!).
  4. `V5-B (2-Stage Multi-Fidelity D1)` và `V5-B (Interleaved Multi-Fidelity D1)`.
- **Hai trục ngân sách báo cáo song song:** Luôn kiểm tra cả **Equal Total Epochs** lẫn **Equal Simulated Wall-Clock Time** (vì các mạng lớn nhiều `conv3x3` chạy chậm hơn mạng nhiều `skip_connect` — báo cáo cả hai trục giúp kết quả đứng vững trước mọi câu hỏi phản biện!).
- **Rủi ro cần kiểm soát:** *Rank reversal* (kiến trúc học nhanh ở `12e` như nhiều `skip_connect` đôi khi lại bão hòa sớm ở `200e`). Cách chặn trong V5-B là giữ tỷ lệ nâng cấp đủ rộng (`~15–20%`, không quá hẹp kiểu top-2%); và **V5-C** bên dưới sẽ giải quyết tận gốc chính vấn đề rank reversal này!

---

## 5. Hướng V5-C: Multi-Fidelity Structure-Aware GA (Kết hợp gọn V5-A + V5-B)

### 5.1. Ý tưởng cốt lõi
**V5-C** kết hợp hai phát hiện mạnh nhất của V5 thành **một đường ống 3 tầng siêu gọn**, trong đó mỗi tầng giải quyết đúng điểm yếu của tầng kia:
1. **Tầng 0 — Miễn phí (`0` epoch, từ V5-A):** Dùng Online Surrogate học trên `struct` để xếp hạng pool `M = 24` con mới, chọn ra ứng viên sáng giá nhất đưa vào đo ở `E_low` → giúp ngay cả ngân sách `12e/36e` cũng không bị lãng phí vào các kiến trúc cấu trúc yếu!
2. **Tầng 1 — Rẻ (`E_low = 12e / 36e`, từ V5-B):** Đánh giá nhanh validation ở epoch thấp (`val_low`).
3. **Tầng 2 — Chính xác (`E_high = 200e / 108e`) với Cross-Fidelity Surrogate (điểm sáng tạo của V5-C):** Thay vì nâng cấp thuần theo `val_low` (dễ mắc bẫy *rank reversal* của mạng học nhanh nhưng sớm bão hòa), ta dùng **1 mô hình hồi quy nhỏ học ánh xạ `f(struct, val_low) → val_high`** từ chính các cặp kiến trúc đã từng đo cả hai mức `(E_low, E_high)` trong lịch sử chạy!

> **Ví dụ minh họa sức mạnh của Cross-Fidelity Surrogate `f(struct, val_low) → val_high`:**  
> Giả sử trên NB201 `CIFAR-100`, có 2 kiến trúc đều đạt cùng mức **`val_12e = 0.54`** ở epoch 12:
> - Kiến trúc `X` có cấu trúc nông, nhiều `skip_connect` và `avg_pool` (`op_conv3 = 0, op_skip = 3, longest_path = 1`) → học rất nhanh ở 12 epoch đầu nhưng ít tham số nên đến 200 epoch chỉ đạt khoảng `0.65`.
> - Kiến trúc `Y` có cấu trúc giàu năng lực biểu diễn (`op_conv3 = 3, op_skip = 1, longest_path = 3`) → ở epoch 12 mới đang khởi động ở `0.54`, nhưng đến 200 epoch bứt tốc lên `0.72`!
> - Một bộ lọc chỉ nhìn `val_12e` sẽ coi `X` và `Y` ngang nhau (`0.54 == 0.54`). Ngược lại, **Cross-Fidelity Surrogate `(struct, val_low)`** nhận ra sự khác biệt cấu trúc giữa `X` và `Y` ngay từ sau ~15 cặp mẫu đã nâng cấp, chấm điểm `Y` cao hơn hẳn `X` và ưu tiên nâng cấp `Y` lên `200e`!

### 5.2. Sơ đồ & các bước xử lý từng vòng lặp

```mermaid
flowchart TD
    A["Khoi tao chung: danh gia n_init mang o E_low -> nang cap top k_init len E_high"] --> B{"Con ngan sach B_total?"}
    B -- "Het" --> Z["Tra ve kien truc tot nhat trong High-Archive (val_true_high & test_true_high)"]
    B -- "Con" --> C["Tang 0 (0 epoch): Sinh pool M=24 con D1 moi -> Online Surrogate f_low(struct) -> UCB chon B_low con"]
    C --> D["Tang 1 (E_low): Danh gia B_low con o 12e/36e -> Cap nhat Low-Archive"]
    D --> E{"Da du mot dot L con E_low (vd: 8-10 con)?"}
    E -- "Chua" --> C
    E -- "Du" --> F{"So cap da do ca (E_low, E_high) >= 12?"}
    F -- "Chua du" --> G["Chon top k_prom tu Low-Archive theo val_low (nhu V5-B)"]
    F -- "Da du" --> H["Tang 2 (Cross-Fidelity): Fit f_high(struct, val_low) -> UCB du doan val_high -> chon top k_prom nang cap"]
    G --> I["Danh gia that o E_high (200e/108e) -> Cap nhat High-Archive & Quan the"]
    H --> I
    I --> B
```

### 5.3. Giải thích Module mới duy nhất của V5-C

Toàn bộ các module M1–M4 của V5-C tái sử dụng trực tiếp từ V5-A và V5-B; V5-C chỉ bổ sung **1 module mới gọn nhẹ (~25 dòng code)**:

- **Module CF — Cross-Fidelity Promotion Surrogate (`f_high`):**
  - **Đầu vào huấn luyện:** Mọi kiến trúc $i$ đã có cả hai nhãn `(val_low_i, val_high_i)` trong `High-Archive` (mỗi mẫu gồm vector 20 chiều = `19` đặc trưng `struct` + `1` cột `val_low`, nhãn là `val_high` hoặc phần dư tăng thêm $\Delta_i = \text{val\_high}_i - \text{val\_low}_i$).
  - **Mẹo kỹ thuật gọn (Residual Learning):** Dự đoán **phần tăng thêm $\Delta = \text{val\_high} - \text{val\_low}$** rồi cộng ngược lại $\widehat{\text{val\_high}} = \text{val\_low} + \hat{\Delta}(\text{struct}, \text{val\_low})$ giúp mô hình ổn định vượt trội ngay cả khi chỉ có `12–20` mẫu đã nâng cấp!
  - **Đầu ra:** Điểm dự đoán $\mu_{\text{high}} + \beta_{\text{high}}\sigma_{\text{high}}$ cho mọi ứng viên đang nằm trong `Low-Archive` chưa được nâng cấp, giúp chọn đúng `k_prom` kiến trúc xứng đáng nhất cho `200e`/`108e`.

### 5.4. Ma trận Ablation 2×2 bắt buộc (Chống bẫy "phức tạp hóa vô ích")

Để không bao giờ lặp lại vết xe đổ của V1–V3 (làm phức tạp thêm nhưng không hơn thành phần đơn lẻ), V5-C **chỉ được công nhận thắng** nếu vượt qua **cả hai thành phần đơn lẻ** trong bảng 2×2 sau trên cùng ngân sách $B_{\text{total}}$:

| | Không dùng Online `struct` Surrogate | Có dùng Online `struct` Surrogate |
|---|---|---|
| **Single-Fidelity (`E_high` only)** | **`D1`** *(Baseline V4 mạnh nhất)* | **`V5-A`** *(Online Structure-Aware Pool-Ranking)* |
| **Multi-Fidelity (`E_low → E_high`)** | **`V5-B`** *(Multi-Fidelity D1 thuần)* | **`V5-C`** *(Multi-Fidelity Structure-Aware GA)* |

Bảng 2×2 này cho phép tách bạch rạch ròi đóng góp nhân quả của:
- Hiệu ứng riêng của **Structure-Aware Online Surrogate** (`V5-A − D1`).
- Hiệu ứng riêng của **Multi-Fidelity** (`V5-B − D1`).
- Hiệu ứng cộng hưởng của **Cross-Fidelity `(struct + val_low)`** (`V5-C − V5-B` và `V5-C − V5-A`).

---

## 6. Hệ thống đo lường, kiểm định thống kê & Lộ trình triển khai V5

### 6.1. Toàn bộ các chỉ số đo lường (Đo bằng gì?)

| Nhóm chỉ số | Tên chỉ số | Cách tính & Ý nghĩa | Quyền sử dụng |
|---|---|---|---|
| **Primary (Chính — quyết định thắng/thua)** | **1. Final True Validation Accuracy** | Trung bình ghép cặp `val_true_high` của kiến trúc tốt nhất mà thuật toán chọn khi chạm ngân sách $B_{\text{total}}$. | Dùng trong kiểm định giả thuyết chính (Holm-adjusted). |
| **Primary (Chính — tốc độ hội tụ)** | **2. Anytime AUAC & Speedup-to-Target** | Diện tích dưới đường cong `val_true_high(b)` theo ngân sách $b \in [0, B_{\text{total}}]$; và tỉ số ngân sách `D1 / V5` để chạm mốc mục tiêu (ví dụ mốc median của `D1` ở 100% ngân sách). | Đánh giá trực tiếp độ hiệu quả thực tế (đặc biệt trên NB101 nơi trần accuracy sát). |
| **Secondary (Chẩn đoán cơ chế)** | **3. Unique Architectures Explored** | Tổng số kiến trúc duy nhất đã khám phá (tách riêng `E_low` và `E_high`). | Giải thích *tại sao* V5 thắng (do mở rộng vùng khám phá hay do chọn lọc chuẩn hơn). |
| **Secondary (Chẩn đoán surrogate)** | **4. Online Within-Pool Spearman & Promotion Recall** | Spearman của surrogate trên chính pool thật theo từng giai đoạn `n = 20, 40, 80, 150`; tỷ lệ kiến trúc top-5% được nâng cấp đúng. | Chứng minh surrogate online thực sự có tín hiệu thật (không phải ăn may). |
| **Secondary (Chi phí thực)** | **5. Equal Wall-Clock Time & CPU Overhead** | So sánh lại đường cong Anytime theo tổng `train-all-time` (giây GPU thật trong benchmark) + ghi nhận thời gian CPU fit surrogate/seed. | Đảm bảo ưu thế không bị đánh đổi bởi mạng quá nặng hoặc chi phí tính toán ẩn. |
| **Report-Only (Tuyệt đối kín)** | **6. Final True Test Accuracy** | Trung bình `ori-test`/`x-test` (NB201) và `test_accuracy` (NB101) của kiến trúc thắng cuộc. | **Chỉ in ở bảng cuối**, cấm tuyệt đối dùng trong search, tuning, hay chọn hướng! |

### 6.2. Tiêu chí GO / NO-GO định lượng cho V5

Khác với V4.2 (hiệu ứng `+0,0005` rất nhỏ trên NB101 bão hòa), mục tiêu của V5 là **cải thiện hiệu năng rõ rệt, nhìn thấy ngay được về mặt thực tiễn**:
- **Trên NB201 (`CIFAR-100/200` & `ImageNet16-120/200`, nơi dải accuracy rộng ~10× NB101):**
  - **GO mạnh:** Tăng trung bình ghép cặp `val_true` **$\ge +0,0050$ (+0,50 điểm %)** so với `D1` ở cùng ngân sách (CI 95% hoàn toàn dương, Holm `p < 0,01`) **HOẶC** đạt **Speedup-to-Target $\ge 1,5\times$** mà không giảm `val_true` cuối.
  - **NO-GO:** Lợi ích `< +0,0020` và Speedup `< 1,2×`.
- **Trên NB101 (`36e → 108e`, nơi accuracy gần trần):**
  - **GO mạnh:** Đạt **Speedup-to-Target $\ge 1,5\times$** trên cùng tổng epoch/thời gian **VÀ** cải thiện `val_true` cuối $\ge +0,0010$ (CI 95% hoàn toàn dương, Holm `p < 0,01`).
  - **NO-GO:** Không đạt cải thiện rõ cả về tốc độ hội tụ lẫn `val_true`.

### 6.3. Lộ trình thực thi V5 theo kỷ luật khoa học 2 pha (An toàn, không tốn công vô ích)

1. **Pha 0 — Exploratory Pilot nhanh (`20` seed riêng, ví dụ seed `50001..50020`, chạy ~1–2 phút):**
   - Triển khai gọn cả 4 ô của ma trận 2×2 (`D1`, `V5-A(struct)` + `V5-A(raw)`, `V5-B`, `V5-C`) trên dữ liệu sạch của NB201 (`CIFAR-100`, `ImageNet16-120`) và NB101 (`36e→108e`).
   - Toàn bộ đầu ra dán nhãn rõ `exploratory_pilot` (không trích dẫn như kết quả xác nhận).
   - Mục tiêu: kiểm chứng tận mắt xem **V5-A**, **V5-B**, hay **V5-C** mang lại bước nhảy hiệu năng rõ rệt nhất và chọn ra thiết kế **đơn giản nhất đạt hiệu quả mạnh nhất** (tránh ôm đồm nếu một mảnh ghép không cộng thêm giá trị).
2. **Pha 1 — Khóa Preregistration V5 (`v5/reports/01_v5_preregistration.md` + khóa hash code/config):**
   - Chốt cấu hình duy nhất (không chỉnh siêu tham số thêm), khóa bộ seed xác nhận hoàn toàn mới (`100–180` seed, ví dụ `20265001..20265180`, không giao với Pilot).
   - Khóa trước toàn bộ công thức thống kê (paired bootstrap 2.000 lần, Wilcoxon signed-rank, Holm-Bonferroni, kiểm tra `test_accuracy` report-only) và unit test độc lập.
3. **Pha 2 — Chạy Confirmatory, Kiểm toán & Đóng gói V5:**
   - Chạy toàn bộ ma trận 2×2 trên bộ seed đã khóa, kiểm tra tính tái lập bit-exact, vẽ đồ thị Anytime + bảng kết quả đầy đủ (Validation + Test report-only), và đóng gói hồ sơ V5 sạch tương tự chuẩn đóng gói V4.
