# TỔNG HỢP TOÀN DIỆN DỰ ÁN (LỊCH SỬ V1–V4 & HOÀN TẤT V5) — STRUCTURE-AWARE & MULTI-FIDELITY GENETIC ALGORITHM CHO NAS

**Trạng thái:** **HOÀN TẤT 100% TOÀN BỘ CHUỖI V1 → V4 → V5 — ĐÃ XÁC NHẬN CONFIRMATORY V5 (`n = 180` SEEDS, `4.320` LƯỢT CHẠY) & ĐÓNG GÓI SẠCH**  
**Ngày hoàn tất:** 2026-12-18 (cập nhật bổ sung lịch sử chi tiết V1–V4: 2026-12-19)  
**Phạm vi tài liệu:** Bản tổng hợp một cửa đầy đủ toàn bộ quá trình nghiên cứu từ **V1 → V2 → V3 → V4 → Gate 0 → Gate01 → V5** (giải thích đơn giản kèm ví dụ từng phiên bản, độ đo sử dụng, setup chạy từng Stage 0–5 của V5, kết quả chính thức, kết luận tổng thể và hướng đi tương lai), phục vụ trực tiếp cho viết luận văn, báo cáo và bảo vệ trước hội đồng.

---

## 1. Lịch sử Tiến hóa từ V1 đến V4 (Giải thích Đơn giản & Lý do ra đời V5)

Để dễ hình dung xuyên suốt cả 5 phiên bản, hãy giữ nguyên một ví dụ đời thường: **tìm công thức chế tạo chiếc xe đua (hoặc tuyển vận động viên marathon) tốt nhất** với ngân sách thử nghiệm có hạn (chỉ đủ tiền chạy thử đúng **76 lần** trên đường đua chính thức).

### 1.1. V1 (06–09/2026) — *"Chấm điểm từng linh kiện riêng lẻ để ép GA chọn theo"*
- **Ý tưởng đơn giản:** Xây dựng khung mã hóa GenCNN → ma trận kề **NAS-Bench-101** (`423.624` kiến trúc), rồi dùng Random Forest trích xuất **Feature Importance (FI)** kiểu truyền thống (Gini & Permutation Importance) để chấm điểm từng bit cạnh và từng phép toán tầng **một cách độc lập** — giống như chấm riêng *"bánh to quan trọng 30%, cánh gió 20%"* rồi viết 4 công thức ép khởi tạo, lai ghép, đột biến của GA nghiêng về các bit/tầng có điểm cao đó.
- **Kết quả thực tế:** Gần như **vô tác dụng** (`Δ vs Vanilla ≈ 0`; ở `23/30` seed nhánh hướng dẫn trùng y hệt nhánh tắt hướng dẫn `kappa = 0`).
- **Vì sao thất bại:**
  1. Dính loạt lỗi cài đặt C1–C12 (`alpha/beta` chỉ chạy lúc khởi tạo, so sánh nhầm kiểu `str == np.int64` làm bias lai ghép cạnh luôn `False`, hệ số tin cậy `kappa = clip(R², 0, 1)` tính trên ~2 điểm test thường bằng 0, `G` tính nhầm Spearman giữa Gini và Permutation).
  2. Quan trọng hơn: dù có sửa lỗi code, việc đánh giá từng bit rời rạc trên đồ thị mạng nơ-ron vốn đã sai về mặt bản chất (xem phát hiện ở V2).

### 1.2. V2 (`guided_v2`, 10/2026) — *"Sửa sạch lỗi kỹ thuật V1 + Thêm Surrogate Screening chọn điểm cao nhất"*
- **Ý tưởng đơn giản:** Giữ nguyên Baseline V1 làm mốc, viết lại toàn bộ hệ thống hướng dẫn thật chặt chẽ (khắc phục hết C1–C12): thêm co rút thống kê Empirical-Bayes (không vội tin khi ít mẫu), lấy mẫu cạnh đúng giới hạn `edge_limit` bằng quy hoạch động, chặn bước lệch xác suất `±ln 3`, và thêm **bộ lọc Surrogate (screening)** kiểu *"sinh nhiều bản vẽ xe mới rồi nhờ AI chấm điểm, chọn đúng bản vẽ có điểm dự đoán cao nhất (`greedy argmax`) đem chạy thử"*.
- **Kết quả thực tế:** Trên tập thử nhỏ `dev_b` (`30` seed) có vẻ dương nhẹ (`+0,00117`), nhưng khi đem kiểm tra lại trên `primary` (`-0,00021`) và `diag1` (`-0,00061`) thì **đảo dấu và không vượt Vanilla**; riêng đột biến có hướng (`v2_mut`) còn **gây hại rõ rệt** (`-0,00156`).
- **Ba phát hiện chẩn đoán bước ngoặt (nhờ thêm `diag_runner.py` ghi log ứng viên):**
  1. **Lãng phí trùng lặp khổng lồ (`73%–92%`):** Bản thân Vanilla GA đã phí ~73% ngân sách để chấm lại các mạng giống hệt nhau về cấu trúc. Khi bật bộ lọc `argmax` ở V2, Surrogate RF **học thuộc các mạng tốt đã thấy** rồi cứ chọn đi chọn lại đúng mạng cũ → đẩy tỷ lệ đánh giá trùng lên **87%–92%** (sụp đổ đa dạng)!
  2. **`96,4%` genome NB101 có "gene chết":** Rất nhiều nút/cạnh trong chuỗi gen không hề nối ra đầu ra nên bị cắt tỉa (trung bình chỉ `2,4 / 5` nút thực sự hoạt động). Vì gene chết vẫn đổi qua lại, độ đa dạng đo trên mã thô bị thổi phồng giả tới `~2,1×`, che giấu sự sụp đổ thật bên trong.
  3. **Tương tác bậc cao làm đảo dấu FI từng bit:** Một bit cạnh có thể **tăng `+0,0251`** khi đi với `conv3x3` nhưng lại **giảm `-0,0107`** khi đi với `conv1x1`. Trong vùng kiến trúc tốt (`≥ 0,93`), mô hình cộng tuyến tính theo từng bit chỉ giải thích được `R² = 0,07` (so với `0,66` có tương tác). → **Bác bỏ hướng FI 1 chiều.**

### 1.3. V3 (10–11/2026) — *"Đột phá D1 (Kiểm tra vân tay đồ thị chống chấm trùng) & Thử các mở rộng"*
- **Ý tưởng đơn giản:** Từ bài học V2, thay vì cố đoán từng bit tốt/xấu, ta làm việc đơn giản nhưng đánh trúng gốc rễ: **cắt bỏ mọi nút/cạnh chết và chuẩn hóa đồ thị về 1 mã vân tay duy nhất (`Canonical Hash`)**. Mỗi vòng lặp, GA sinh một nhóm nhỏ ứng viên (`m = 6` cặp) và áp dụng quy tắc **`D1` (`k = 1`)**: *chọn ứng viên đầu tiên có mã vân tay chưa từng xuất hiện trong sổ lịch sử* — giống như quẹt thẻ căn cước trước khi cho chạy thử để không chấm lặp cùng một chiếc xe sơn lại màu khác!
- **Các mở rộng đã thử thêm trong V3:** Thử siết thêm điều kiện đa dạng/lọc (`D2`, `D3`), xử lý nhiễu đánh giá (`N1`, `N2`), và thử dùng Surrogate trên 19 đặc trưng sau cắt tỉa (`Direction A: A1/A2`) ngay trong quần thể nhỏ `pop = 5`.
- **Kết quả thực tế (Confirmatory `75` seed `primary_v3` + `75` seed `confirm`):**
  - **`D1` thắng rõ rệt và tái lập bit-exact:** Hơn Vanilla **`+0,00174`** (`[+0,00112; +0,00237]`), hơn V1 `+0,00125`, hơn V2 `+0,00129..+0,00225` (Holm `p ≤ 0,002`), kéo số mạng duy nhất được khám phá từ `~18,5` lên `~66,8` trong 76 call, `test` thật tăng `+0,0010..+0,0016`.
  - Toàn bộ các mở rộng rườm rà (`D2, D3, N1, N2, A1, A2`) đều có lợi ích **xấp xỉ `0`** — càng thêm công thức lại càng không hơn `D1` thuần.

### 1.4. V4 (11–12/2026) — *"Bốn thí nghiệm Kiểm định Khoa học Chuẩn mực (Preregistered, Đóng băng Hash, Test Report-Only)"*
Để bảo đảm tiêu chuẩn khoa học cao nhất (khóa trước giả thuyết & mã nguồn bằng SHA-256, tách rạch ròi `dev` vs `confirmatory`, tuyệt đối không dùng `test` để tối ưu), V4 kiểm định độc lập 4 câu hỏi lớn trên **NB101 `only108`**:

| Pha | Câu hỏi (giải thích đơn giản) | Kết quả Confirmatory | Kết luận rút ra |
|---|---|---|---|
| **V4.1** *(75 seed paired)* | *D1 thật sự tìm giỏi hơn, hay chỉ nhờ không bị tính tiền call trùng?* So `D1` với `Cached Vanilla` (Vanilla nhưng được miễn phí nếu gặp lại mạng cũ). | Ở cùng **76 mạng duy nhất**: `D1 − Cached = -0,00004` (tương đương trong biên `±0,001`, nhưng D1 chỉ cần **22,6 thế hệ** thay vì **219,4 thế hệ**!). Ở cùng **76 call thật**: `D1` thắng áp đảo **`+0,00347`** (`p = 3,7×10⁻¹¹`, gồm `≈ +0,0023` true val). | **Vững chắc:** `D1` là baseline đơn-fidelity chuẩn mới. |
| **V4.2** *(75 seed paired)* | *Đo lại nhóm ứng viên cuối có giảm ăn may (Winner's Curse) không?* Dành `≤ 8 / 76` suất cuối cho 4 finalist thi lại lấy trung bình (`B_distinct`, `B_requery`). | `B_distinct − C = +0,000887` (`p = 1,18×10⁻⁵`), `B_requery − C = +0,000556` (`p = 0,0054`). Tuy nhiên, so với mẹo miễn phí lấy trung bình lịch sử (`C_mean`), phần tăng thêm của `B_requery` chỉ là `+0,000399` (`p = 0,068`, chưa đủ khẳng định). | **Hiệu ứng nhỏ**, sát biên thực tiễn trên NB101. |
| **V4.3** *(180 seed paired)* | *Cắt bỏ hẳn gene chết rồi mới đột biến (`canonical_mut`) có tốt hơn không?* | Hiệu suất sinh mạng mới giảm **`-19,4%`** (`-0,02828`, `p = 1,75×10⁻¹²`); chất lượng hơi kém hơn (`-0,000339`, không đạt non-inferiority). | **Thất bại cho gói operator đã thử:** bỏ gene chết mà thiếu toán tử chèn nút làm mất *neutral drift* (trôi dạt trung tính giúp thoát cực trị cục bộ). |
| **V4.4** *(423.624 mạng)* | *Mô hình AI ngoại tuyến học trên **19 đặc trưng cấu trúc (`SAFI`)** có dự đoán được mạng giỏi (top-10%) trên toàn NB101 không?* | `SAFI` qua cổng toàn cục rất cao (**AUC = `0,9652`**, false-veto **`0 / 4.290`**). **Nhưng `raw RF` vẫn thắng `SAFI` trên cả 4 chỉ số** (`AUC 0,9827`, `Spearman 0,9288` vs `0,8869`). | **Đạt cổng toàn cục nhưng là external prior offline** (`100.000` nhãn); ở `n = 100k`, `raw` thắng nhờ học thuộc bảng tra! |

### 1.5. Gate 0 (P1–P7) & Gate01 (9 Tasks NB101 + NB201, 12/2026) — *"Cổng gác an ninh SAFI Hard-Veto có cứu được ngân sách cho GA không?"*
- **Ý tưởng đơn giản:** Dùng mô hình `SAFI` đã học sẵn ở V4.4 làm **"cổng gác an ninh" (`hard-veto`)** phát lại ngoại tuyến trên lịch sử pool của `D1`: hễ mạng nào bị AI chấm dưới ngưỡng phân vị 30% của toàn không gian (`global q30`) thì loại ngay không cho chạy thử. Tiêu chí: phải cứu được `≥ 15%` số call mới **GO**; dưới `10%` là **NO-GO**.
- **Kết quả thực tế:**
  - **Gate 0 (`255` luồng V4.1/V4.3 = `17.340` calls + hậu kiểm P1–P7):** Dù hậu kiểm call-level cho thấy vẫn còn `~30%` call trong GA thực chất yếu (`< 0,93`), nhưng vì quần thể GA đã tiến hóa lên cao hơn nhiều so với mặt bằng toàn benchmark, ngưỡng `global q30` quá lỏng nên **chỉ bắt và cứu được `0,261%` call** (`<< 10%`) → **NO-GO dứt khoát!**
  - **Gate01 (mở rộng ra 9 task: 4 mức epoch NB101 + 5 task NB201):** Kiểm toán độc lập ngày 16–17/12 phát hiện và sửa triệt để **lỗi đổi đơn vị `<= 1,0%`** trong `gate01_prepare_features.py` (từng khiến `341–347` mạng đứt kết nối trên 4 task NB201 biến thành 100%/83,3% giả), chạy lại sạch 9/9 task và đóng gói [V4_GATE01_FINAL_CLOSEOUT_20261217.zip](file:///f:/vinh/vscs/fi/zips/V4_GATE01_FINAL_CLOSEOUT_20261217.zip) (`1.117/1.117` file khớp SHA-256). Kết quả sạch trên cả 9/9 task: `recoverable_call_share` chỉ đạt **`0,5%–2,5%`** (mẫu số `68`) hay **`0,8%–3,5%`** (mẫu số call cohort) — đều thấp hơn xa `10%`, và `Raw RF` thắng `SAFI` trên cả 9/9 task → **NO-GO hoàn toàn cho hướng offline hard-veto `q30`.**

### 1.6. Hai phát hiện thực nghiệm mở đường từ V4 sang V5
Sau khi khép lại V4, đo kiểm trực tiếp trên dữ liệu sạch NB101 và NB201 hé lộ **vì sao V1–V4 đụng trần** (NB101 `only108` ở 76 call đơn-fidelity đã đạt top `0,26%` sát trần, nhiễu đo `SD = 0,0025` nuốt hết cải tiến nhỏ; còn V4.4/Gate01 dùng sai chế độ offline `n=100k` + hard-veto) và tìm ra **2 đòn bẩy thực sự lớn cho V5**:
1. **Đảo ngược hoàn toàn so với V4.4 ở cỡ mẫu online nhỏ (`n = 20..150`):** Ở V4.4 (`n = 100.000` mẫu offline), `raw` thắng `struct` nhờ học thuộc. Nhưng trong một cuộc chạy GA online thật chỉ có `n = 20..150` mạng đã đánh giá, **đặc trưng cấu trúc `struct` áp đảo `raw` từ `+0,21` đến `+0,27` Spearman** trên cả NB101 lẫn NB201 — **100% tự học online, không cần bất kỳ nhãn ngoài nào!**
2. **Đòn bẩy Multi-Fidelity (Sàng lọc ở epoch thấp) rẻ hơn `3×` đến `16,7×`:**
   - Trên **NB101 (`36e → 108e`, rẻ `3×`)**: tương quan toàn không gian `0,905`, vùng elite `0,657`, giữ lại **100%** kiến trúc top-1% trong nhóm top-20%.
   - Trên **NB201 (`12e → 200e`, rẻ `16,7×`)**: tương quan toàn không gian `0,823–0,824`, giữ lại **90,6%–94,3%** kiến trúc top-1% trong nhóm top-20%.

---

## 2. Đề xuất V5 & Giải thích Đơn giản (Dễ hiểu cho mọi người đọc)

### 2.1. Ba hướng đề xuất ban đầu (`V5-A`, `V5-B`, `V5-C`) và nhánh tối giản bước ngoặt (`v5b_struct_low`)

Hãy tưởng tượng bài toán tìm mạng nơ-ron tốt nhất giống như **tuyển chọn vận động viên chạy marathon vô địch** với tổng thời gian chấm thi có hạn (ví dụ chỉ đủ sức cho **76 người** chạy trọn vẹn 42 km):

- **Baseline cũ — `Vanilla GA` và `D1` (V4):**
  - Cho từng người chạy luôn đủ **42 km** (`200` epoch trên NB201 hoặc `108` epoch trên NB101).
  - `Vanilla` hay chấm lại cùng 1 người nhiều lần (lãng phí ngân sách). `D1` ghi sổ để không chấm trùng ai — đây là đối thủ mạnh nhất kế thừa từ V4.
- **Hướng 1 — `V5-A` (Online Structure-Aware Surrogate Pool-Ranking + D1):**
  - *Ý tưởng đơn giản:* Vẫn cho chạy đủ 42 km, nhưng thay vì chọn bừa ứng viên tiếp theo để thi, ta sinh ra một danh sách **24 ứng viên mới chưa từng thi**, rồi dùng **một "huấn luyện viên AI" học trực tuyến** từ chính các vận động viên đã thi trước đó (dựa trên **chỉ số hình thể/cấu trúc `struct`** như số lớp `conv3x3`, số đường nối input→output, độ sâu đồ thị) để đoán ai có tiềm năng nhất.
  - Để không bị chọn mãi một kiểu giống nhau (tránh lỗi sụp đa dạng của V2), mỗi lượt 2 suất thi ta lấy **1 người có điểm tiềm năng cao nhất (`UCB = trung bình + 0,5 × độ bất định`) + 1 người ngẫu nhiên để khám phá**.
  - *Điểm mạnh:* 100% online (không cần dữ liệu ngoài), cực đơn giản.
- **Hướng 2 — `V5-B` (Multi-Fidelity D1 — Sàng lọc 2 tầng `12e→200e` / `36e→108e`):**
  - *Ý tưởng đơn giản:* Thay vì bắt tất cả chạy ngay 42 km, ta mở **vòng loại chạy ngắn 5 km** (`12` epoch trên NB201 — rẻ hơn `16,7×`, hoặc `36` epoch trên NB101 — rẻ hơn `3×`) để lọc nhanh **hàng trăm ứng viên** (`360–380` mạng trên NB201; `112–114` mạng trên NB101), rồi chỉ đưa nhóm xuất sắc nhất (`53–54` mạng NB201; `38` mạng NB101) lên chạy đủ 42 km sao cho **tổng số km tiêu thụ hoàn toàn bằng đúng 76 người chạy 42 km!**
  - Có 2 cách tổ chức: `v5b_2stage` (chạy xong hết vòng loại mới lên chung kết) và **`v5b_interleaved`** (xen kẽ: cứ chấm xong một lô ngắn ở vòng loại là lập tức đôn top 2 người lên chạy chung kết ngay → giúp có ứng viên vô địch được xác nhận rất sớm!).
- **Hướng 3 — `V5-C` (Kết hợp đầy đủ `V5-A + V5-B` + Cross-Fidelity):**
  - *Ý tưởng đơn giản:* Ghép **2 bộ não AI** vào khung Multi-Fidelity xen kẽ:
    - **Bộ não 1 — `f_low(struct)` (Tầng 0, 0 epoch):** Dùng cấu trúc `struct` để chọn ứng viên khôn hơn ngay từ trước khi cho vào vòng loại ngắn `12e`/`36e`.
    - **Bộ não 2 — `Cross-Fidelity f_high` (Tầng 2):** Dùng mô hình Random Forest học mức tăng điểm $\Delta = \text{val\_high} - \text{val\_low}$ từ `(struct, val_low)` kèm cổng kiểm tra chéo 5-fold OOF Spearman (chỉ tự bật khi chứng minh được nó đoán tốt hơn điểm vòng loại thuần `val_low`).
- **Nhánh tối giản bước ngoặt — `v5b_struct_low` (được thêm tại Decision Gate 1):**
  - *Ý tưởng đơn giản:* Chính là `V5-C` nhưng **tắt hẳn Bộ não 2 (`Cross-Fidelity`)**, chỉ giữ lại **Interleaved Multi-Fidelity D1 + Bộ não 1 (`f_low(struct)`)** ở vòng loại rẻ! Mục đích là kiểm chứng trung thực xem Bộ não 2 phức tạp có thực sự cần thiết không.

### 2.2. Bảng tóm tắt 8 nhánh chạy Confirmatory

| # | Tên nhánh | Bản chất ngắn gọn | Vai trò trong thực nghiệm |
|---|---|---|---|
| 1 | `vanilla` | GA gốc ở `E_high`, không khử trùng D1 | Baseline nguyên thủy (V1) |
| 2 | `d1` | GA + khử trùng D1 ở `E_high` | **Baseline đối chứng chính** (mạnh nhất từ V4) |
| 3 | `random_mf` | Bốc ngẫu nhiên ở `E_low`, đôn top lên `E_high` | Chứng minh **GA tiến hóa ở `E_low`** mạnh hơn lấy mẫu ngẫu nhiên |
| 4 | `v5a_raw` | `V5-A` nhưng dùng đặc trưng thô `raw` (`30d`/`26d`) | Đối chứng để chứng minh giá trị của đặc trưng `struct` vs `raw` |
| 5 | `v5a_struct` | **Hướng V5-A:** Online `ExtraTrees(struct)` + UCB + D1 ở `E_high` | Góc `(Single-Fidelity, Có struct)` trong ma trận 2×2 |
| 6 | `v5b_interleaved` | **Hướng V5-B:** Interleaved Multi-Fidelity D1 thuần | Góc `(Multi-Fidelity, Không struct)` trong ma trận 2×2 |
| 7 | **`v5b_struct_low`** | **V5 tối giản:** `v5b_interleaved` + Tầng 0 `f_low(struct)` | Tách riêng đóng góp của `f_low(struct)` khỏi tầng `Cross-Fidelity` |
| 8 | `v5c` | **Hướng V5-C:** `v5b_struct_low` + Tầng 2 `RF residual` + cổng OOF | Góc `(Multi-Fidelity, Đầy đủ)` — kiểm tra xem tầng 2 có đáng giữ không |

### 2.3. Chi tiết kỹ thuật quan trọng về Biểu diễn Đặc trưng (`struct`) trong V5
Qua thẩm định chéo ở Stage 0, V5 đã tinh chỉnh 2 chi tiết kỹ thuật rất sắc sảo so với V4:
- **Trên NB201 (`19d struct_active` + khóa D1 chuẩn):** Đặc trưng surrogate chỉ đếm phép toán trên các **cạnh hoạt động** (nằm trên đường đi input→output), giúp nâng Spearman thêm `+0,07..+0,11` (lên `0,89–0,90` ở `n = 150`). Tuy nhiên, khóa khử trùng D1 vẫn giữ nguyên `arch_string` chuẩn (`15.625` khóa) chứ không gộp cạnh chết, vì audit phát hiện lớp `BatchNorm2d` trong `InferCell` có bias khác 0 làm 2 mạng cùng cạnh active vẫn chênh tới `0,040–0,075` accuracy!
- **Trên NB101 (`9d invariant struct`):** Dùng đúng 9 đặc trưng **bất biến với hoán vị đánh số nút** (`n_live, n_edges, depth, skip, n_into_out, n_from_in, n_conv3, n_conv1, n_pool`), bỏ 10 cột phụ thuộc thứ tự nút, giúp giảm nhiễu và tăng tín hiệu cỡ mẫu nhỏ (`+0,017..+0,063` tại `n = 20..40`).

---

## 3. Hệ thống Độ đo, Công bằng Ngân sách & Kiểm định Thống kê

### 3.1. Các độ đo sử dụng (Đo bằng gì & ý nghĩa)
1. **`Final True Validation` (Độ đo chính — Primary):** Thuật toán tự chọn kiến trúc thắng cuộc $h^*$ hoàn toàn dựa trên điểm quan sát được `mean(val_obs_high)` (tuyệt đối không nhìn lén oracle). Sau đó hệ thống tra **`val_true_high(h*)`** (trung bình validation trên toàn bộ trials của benchmark) để chấm chất lượng thật, loại bỏ nhiễu *winner's curse*.
2. **`Anytime AUAC` & `Confirmed-High AUAC` (Độ đo tiến trình):** Diện tích bậc thang chuẩn hóa dưới đường cong chất lượng theo ngân sách `[0, B_total]`. Bản `Confirmed-High AUAC` giữ điểm bằng `0` cho đến khi có kiến trúc đầu tiên được **xác nhận ở `E_high`**, ngăn không cho Multi-Fidelity ăn điểm sớm từ vòng loại rẻ.
3. **`Speedup-to-Target` (Tốc độ hội tụ — Primary):** Luôn tính nghiêm ngặt trên **incumbent đã xác nhận ở `E_high` (`confirmed_high`)** so với 3 ngưỡng mục tiêu khóa trước từ Pilot `D1`:
   - `tau_med`: trung vị `Final True Val` của Pilot `D1`.
   - `tau_q25`: phân vị 25% của Pilot `D1`.
   - `tau_99pct`: `0,99 × tau_med`.
   - Nếu một seed không chạm mốc trước khi hết ngân sách, đánh dấu kiểm duyệt phải (*right-censored*) tại `B_total` và luôn báo cáo kèm `hit_rate` (% số seed chạm đích).
4. **Hai trục Công bằng Ngân sách bắt buộc:**
   - **Trục 1 — Equal Total Epochs (`B_total = 76 × E_high`):** `15.200` epochs trên NB201 (`CIFAR-100`, `ImageNet16-120`) và `8.208` epochs trên NB101 (`CIFAR-10`).
   - **Trục 2 — Equal Simulated Wall-Clock Time (`B_time_total = median_s(budget_time_used(D1))`):** Cộng đúng thời gian huấn luyện GPU thật (giây) của từng mạng trong benchmark (`336.414s` C100, `1.006.356s` Img16, `156.729s` NB101) rồi cắt công bằng mọi nhánh tại đúng trần `B_time_total` của `D1` — chống hoàn toàn phản biện *"mạng nặng hơn nên tốn giờ GPU hơn"*.
5. **Độ đo chẩn đoán cơ chế (Secondary):** `unique_low`, `unique_high`, `online_pool_spearman` (theo các mốc `n = 20, 40, 80, 150`), `promotion_recall@10%/20%`, `cf_active_frac`, `winners_curse_gap`, `cpu_sec_per_seed`, và `budget_time_used`.
6. **`Report-Only Test Accuracy` (Tuyệt đối kín):** `ori-test` / `x-test` (NB201) và `test_accuracy` (NB101) bị chặn bằng **tường lửa kiểm toán AST tĩnh + kiểm thử động** khỏi mọi module search/surrogate, chỉ được gắn sau khi toàn bộ 4.320 lượt chạy đã kết thúc để xác minh không overfit tập validation.

### 3.2. Kiểm định thống kê & Quy tắc ra quyết định đã khóa trước
- **Ghép cặp chuẩn (CRN):** Cùng một seed `s`, cả 8 nhánh xuất phát từ đúng 10 kiến trúc `init_common(s)` và rút trial quan sát qua hàm băm tất định `sha256_u32(seed|key|fidelity|visit_idx) % n_trials` (không phụ thuộc thứ tự gọi RNG).
- **Suy diễn:** Paired Bootstrap 95% CI (`20.000` lần, `boot_seed = 0`), Wilcoxon signed-rank 2 phía (`zero_method="wilcox"`), hiệu chỉnh đa kiểm định **Holm-Bonferroni** tách làm **2 họ độc lập (`m = 4` mỗi họ)**:
  - *Họ 1 (Primary 2×2):* `v5a_struct − d1`, `v5b_interleaved − d1`, `v5c − v5b_interleaved`, `v5c − v5a_struct`.
  - *Họ 2 (Mechanism Decomposition):* `v5b_struct_low − v5b_interleaved`, `v5c − v5b_struct_low`, `v5a_struct − v5a_raw`, `v5b_interleaved − random_mf`.
- **Tiêu chí Strong GO:**
  - *NB201:* `Δval_true ≥ +0,0050` (CI dương, `holm_p < 0,01`) **HOẶC** `Speedup ≥ 1,5×` không giảm `val_true`, đạt trên cả Equal-Epoch & Equal-Time.
  - *NB101:* `Speedup ≥ 1,5×` **VÀ** `Δval_true ≥ +0,0010` (CI dương, `holm_p < 0,01`) trên cả Equal-Epoch & Equal-Time.
- **Parsimony Rule (Quy tắc Tối giản):** Chỉ chọn `v5c` nếu chứng minh được lợi ích tăng thêm rõ ràng trước các nhánh đơn giản hơn (`v5b_interleaved`, `v5b_struct_low`); ngược lại chọn phương án đơn giản nhất.

---

## 4. Setup & Quá trình Thực thi Chi tiết Từng Phần (Stage 0 → Stage 5)

### 4.1. Sơ đồ quy trình điều phối toàn bộ V5

```mermaid
flowchart LR
    S0["Stage 0: Thẩm định 6 trục & Benchmark RAM/CPU"] --> S1["Stage 1: Code v5/ Modular + 31 Tests PASS"]
    S1 --> S2["Stage 2: Exploratory Pilot (20 seeds: 50001..50020)"]
    S2 --> G1{"Decision Gate 1 (Người dùng duyệt)"}
    G1 --> S3["Stage 3: Thêm v5b_struct_low + Trích nb201_train_times + Khóa 21 SHA-256"]
    S3 --> G2{"Decision Gate 2 (Người dùng duyệt)"}
    G2 --> S4["Stage 4: Confirmatory 180 seeds (20265001..20265180, 4.320 runs)"]
    S4 --> S5["Stage 5: Kiểm toán độc lập + FINAL_V5_REPORT + ZIP 583/583 SHA"]
```

### 4.2. Chi tiết Setup kỹ thuật & Kiểm toán từng Stage

| Giai đoạn | Setup & Công việc thực hiện | Kết quả kỹ thuật / Kiểm toán |
|---|---|---|
| **Hạ tầng chung** | Windows, PowerShell 5.1, `.\venv37\Scripts\python.exe` (Python `3.7.9`, numpy `1.21.6`, pandas `1.3.5`, scipy `1.7.3`, sklearn `1.0.2`, TF `1.15.0`), máy **16 GB RAM** (cấm `torch.load` `.pth` 5 GB). Cách ly hoàn toàn khỏi `selfmade/`, `addons/`, `v4/`, `v4_runs/`. | Đỉnh RAM nạp 6 archive `~794 MB`; `n_jobs=1` trong mỗi fit surrogate tránh overhead đa luồng; bọc `random.getstate/setstate` + LRU cache `arch_key` NB101. |
| **Stage 0 (Feasibility)** | 4 worker (`data-eng`, `algo-dev`, `stats-runner`, `auditor`) kiểm tra đồng thời 6 archive sạch, streaming `nasbench_full.tfrecord` (`51,4s`), đo tốc độ `ET` vs `RF`, mô phỏng power thống kê (`n=180` đạt power `≥ 88,6%` cho NB101 và `100%` cho NB201). | Chốt 5 quyết định kỹ thuật (`struct_active` + giữ `arch_string` D1; NB101 `9d invariant`; `r_low=0,30` NB201 / `0,50` NB101; cổng OOF CF; CRN băm). Xuất [V5_FEASIBILITY_AND_ORCHESTRATION.md](V5_FEASIBILITY_AND_ORCHESTRATION.md). |
| **Stage 1 (Build & Tests)** | Cài đặt modular 7 module trong `v5/src/` + 2 runner + 4 bộ test (gồm test AST cấm token `test`, test dynamic đảo ngược `val_true_high` xác minh search trace bất biến 100%). | **31/31 unit & regression tests PASS** (`8` V4/Gate01 + `23` V5); `0` file V1–V4 bị sửa. |
| **Stage 2 (Pilot `n=20`)** | Chạy `20` seed `50001..50020` × `8` nhánh × `3` task = `480` runs (`754,2s` ≈ 12,6 phút) ở mức cơ sở `76 × E_high`. | `v5b_interleaved` & `v5c` vượt trội trên NB201 (`+0,0055..+0,0069`); `v5c` lật ngược thế cờ trên NB101 (`+0,00158` vs `v5b`). Phát hiện `cf_active_frac` chỉ `16%–29%` → đề xuất thêm nhánh `v5b_struct_low`. Gate 1 audit PASS (`48/48` replay bit-exact). |
| **Stage 3 (Preregistration & Lock)** | Thực hiện đúng phê duyệt Gate 1: (1) thêm `v5b_struct_low` thay `v5b_2stage`; (2) chạy tool streaming opcode thuần [extract_nb201_train_times.py](file:///f:/vinh/vscs/fi/v5/tools/extract_nb201_train_times.py) trích thời gian GPU thật từ `.pth` (`961,3s` ≈ 16 phút, đỉnh RAM chỉ **`189,8 MB`**, `max_abs_val_err ≤ 2,98e-8`, `0` cột test); (3) khóa [confirmatory_v5.json](file:///f:/vinh/vscs/fi/v5/configs/confirmatory_v5.json), [preregistration_lock.json](file:///f:/vinh/vscs/fi/v5/configs/preregistration_lock.json), và [01_v5_preregistration.md](file:///f:/vinh/vscs/fi/v5/reports/01_v5_preregistration.md). | **40/40 unit tests PASS**; khóa SHA-256 **21/21 file PASS**; `0` seed Confirmatory đã chạy (blindness đảm bảo 100%). |
| **Stage 4 (Confirmatory `n=180`)** | Chạy song song 3 task (`180` seeds `20265001..20265180` × `8` nhánh = **`4.320` runs**) với checkpoint nguyên tử theo từng seed (`seed_*.jsonl.tmp` → `os.replace`). Nhờ checkpoint nguyên tử, khi máy tắt đột ngột ở mốc `534/540` seed (98,9%), hệ thống gom về `v5_runs/confirmatory/raw_runs/` và resume nốt đúng 6 seed còn thiếu rồi tổng hợp chính thức. | **`540/540` cell (`4.320` runs) hoàn tất**, `0` vi phạm ngân sách, `0` lệch `init_hashes`, `0` file `.tmp` sót lại. |
| **Stage 5 (Audit & Closeout)** | Kiểm toán độc lập toàn bộ `4.320` runs, tái chạy bit-exact `48/48` runs (2 seed `20265037`, `20265142`), kiểm tra đối khớp 100% số liệu [FINAL_V5_REPORT.md](FINAL_V5_REPORT.md) với JSON thô, đóng gói [V5_FINAL_CLOSEOUT_20261218.zip](file:///f:/vinh/vscs/fi/zips/V5_FINAL_CLOSEOUT_20261218.zip). | **PASS 100%:** `40/40` tests, `21/21` lock SHA, `48/48` bit-exact replay (`0` diff), **`583/583` file trong ZIP khớp SHA-256 tuyệt đối** với manifest và workspace. |

### 4.3. Siêu tham số cố định đã khóa (`AlgorithmConfig`)
- **GA chung:** `n_init = 10` (`init_common`), `pop_size = 10` (Aging/FIFO), `tournament_size = 3`, `mutation_rate = 0,05`, `batch_size = 2`, `pool_size M = 24`.
- **Online Surrogate:** `n_estimators = 100`, `min_samples_leaf = 2`, `n_jobs = 1`, `n_warmup = 16`, `beta = 0,5`, lô lai `(1 argmax UCB + 1 random explore)`, `v5a_model_type = "et"`, `v5c_low_model_type = "et"` (refit mỗi `2` batch = `4` low evals), `v5c_high_model_type = "rf"`, `n_min_cf = 16`, `oof_folds = 5`.
- **Lịch Multi-Fidelity (`76 × E_high`):**
  - *NB201 (`15.200e`):* `r_low = 0,30`; Interleaved `(n_init=10, k_init=2, L_low=14, k_prom=2)` → **`360` low (`12e`) + `54` high (`200e`)** (`15.120e ≤ 15.200e`, tỉ lệ nâng cấp `15,0%`).
  - *NB101 (`8.208e`):* `r_low = 0,50`; Interleaved `(n_init=10, k_init=2, L_low=6, k_prom=2)` → **`112` low (`36e`) + `38` high (`108e`)** (`8.136e ≤ 8.208e`, tỉ lệ nâng cấp `33,9%`).

---

## 5. Tổng hợp Kết quả Confirmatory (`n = 180` Seeds = `4.320` Runs)

### 5.1. Bảng kết quả toàn cảnh trên cả 3 Benchmark (Equal-Epoch, Equal-Time & Report-Only Test)

| Task & Ngân sách | Nhánh | Final True Val *(Epoch)* | Δ vs D1 *(Epoch)* [95% CI] | Final True Val *(Time)* | Δ vs D1 *(Time)* [95% CI] | Speedup `tau_med` / `tau_q25` *(Epoch → Time)* | Test Report-Only *(ori-test)* |
|---|---|---:|---:|---:|---:|---|---:|
| **NB201 `CIFAR-100`** | `vanilla` | `0,71244` | `-0,00982 [-0,01182, -0,00783]` | `0,71212` | `-0,00972` | `N/A` / `N/A` | `0,71240` |
| `15.200e` \| `336.414s` | `d1` *(Ref)* | `0,72226` | `0,00000` *(Ref)* | `0,72184` | `0,00000` | `1,00×` / `1,00×` (`21,7%` / `61,7%`) | `0,72218` |
| *(Max toàn cục: `0,73493`)* | `random_mf` | `0,72178` | `-0,00048 [-0,00211, +0,00119]` | `0,72178` | `-0,00006` | `N/A` / `2,62×` → `N/A` / `2,89×` | `0,72161` |
| | `v5a_raw` | `0,72692` | `+0,00466 [+0,00295, +0,00641]` | `0,72611` | `+0,00427` | `>=1,01×` / `1,30×` → `N/A` / `1,26×` | `0,72657` |
| | `v5a_struct` | `0,72624` | `+0,00398 [+0,00210, +0,00587]` | `0,72478` | `+0,00294` | `N/A` / `1,21×` → `N/A` / `1,11×` | `0,72579` |
| | `v5b_interleaved` | `0,73178` | `+0,00952 [+0,00803, +0,01103]` | `0,73178` | `+0,00994` | `>=2,31×` / `4,11×` → `>=2,33×` / `4,54×` | `0,73131` |
| | **`v5b_struct_low`** | **`0,73246`** | **`+0,01020 [+0,00879, +0,01166]`** | **`0,73246`** | **`+0,01062`** | **`>=3,87×` / `5,02×` → `>=3,90×` / `4,75×`** (`91,1%` / `100%`) | **`0,73186`** |
| | `v5c` | `0,73246` | `+0,01020 [+0,00879, +0,01166]` | `0,73246` | `+0,01062` | `>=3,87×` / `5,02×` → `>=3,90×` / `4,75×` | `0,73186` |
| **NB201 `ImageNet16-120`** | `vanilla` | `0,45094` | `-0,00663 [-0,00853, -0,00477]` | `0,45078` | `-0,00667` | `N/A` / `N/A` | `0,45088` |
| `15.200e` \| `1.006.356s` | `d1` *(Ref)* | `0,45757` | `0,00000` *(Ref)* | `0,45745` | `0,00000` | `1,00×` / `1,00×` (`47,8%` / `75,0%`) | `0,45709` |
| *(Max toàn cục: `0,46733`)* | `random_mf` | `0,45702` | `-0,00055 [-0,00190, +0,00081]` | `0,45702` | `-0,00043` | `N/A` / `1,73×` → `N/A` / `1,92×` | `0,45713` |
| | `v5a_raw` | `0,46012` | `+0,00255 [+0,00136, +0,00377]` | `0,45987` | `+0,00243` | `>=1,55×` / `1,30×` → `>=1,52×` / `1,24×` | `0,46003` |
| | `v5a_struct` | `0,46073` | `+0,00316 [+0,00187, +0,00444]` | `0,46017` | `+0,00273` | `>=1,63×` / `1,39×` → `>=1,66×` / `1,30×` | `0,46018` |
| | `v5b_interleaved` | `0,46352` | `+0,00595 [+0,00487, +0,00705]` | `0,46360` | `+0,00616` | `>=4,08×` / `3,32×` → `>=4,28×` / `3,65×` | `0,46375` |
| | **`v5b_struct_low`** | **`0,46346`** | **`+0,00589 [+0,00485, +0,00696]`** | **`0,46360`** | **`+0,00616`** | **`>=4,81×` / `4,25×` → `>=4,84×` / `4,30×`** (`99,4%` / `100%`) | `0,46380` |
| | `v5c` | `0,46346` | `+0,00589 [+0,00486, +0,00696]` | `0,46355` | `+0,00611` | `>=4,81×` / `4,25×` → `>=4,84×` / `4,30×` | **`0,46385`** |
| **NB101 `CIFAR-10`** | `vanilla` | `0,94149` | `-0,00079 [-0,00124, -0,00034]` | `0,94124` | `-0,00087` | `N/A` / `0,79×` → `N/A` / `0,80×` | `0,93526` |
| `8.208e` \| `156.729s` | `d1` *(Ref)* | `0,94228` | `0,00000` *(Ref)* | `0,94211` | `0,00000` | `1,00×` / `1,00×` (`42,2%` / `81,7%`) | `0,93581` |
| *(Max toàn cục: `0,95055`)* | `random_mf` | `0,94088` | `-0,00140 [-0,00186, -0,00095]` | `0,94088` | `-0,00123` | `N/A` / `0,80×` → `N/A` / `0,76×` | `0,93459` |
| | `v5a_raw` | `0,94269` | `+0,00040 [-0,00004, +0,00086]` | `0,94241` | `+0,00030` | `N/A` / `1,05×` → `N/A` / `1,09×` | `0,93625` |
| | `v5a_struct` | `0,94382` | `+0,00153 [+0,00110, +0,00197]` | `0,94348` | `+0,00136` | `>=1,43×` / `1,34×` → `>=1,36×` / `1,43×` | `0,93734` |
| | `v5b_interleaved` | `0,94245` | `+0,00016 [-0,00033, +0,00065]` | `0,94221` | `+0,00010` | `N/A` / `1,21×` → `N/A` / `1,32×` | `0,93595` |
| | **`v5b_struct_low`** | **`0,94399`** | **`+0,00171 [+0,00126, +0,00216]`** | **`0,94367`** | **`+0,00156`** | **`>=1,68×` / `1,83×` → `>=1,67×` / `1,72×`** (`76,1%` / `98,3%`) | `0,93749` |
| | `v5c` | `0,94394` | `+0,00166 [+0,00122, +0,00210]` | `0,94365` | `+0,00153` | `>=1,68×` / `1,83×` → `>=1,64×` / `1,72×` | **`0,93751`** |

### 5.2. Bảng Phân rã Cơ chế (Ai thực sự tạo ra chiến thắng? — Holm-Bonferroni `m = 4`)

| Câu hỏi cơ chế | Cặp so sánh | NB201 `CIFAR-100` | NB201 `ImageNet16-120` | NB101 `CIFAR-10` | Ý nghĩa rút ra |
|---|---|---|---|---|---|
| **Tiến hóa ở `E_low` có hơn lấy mẫu ngẫu nhiên?** | `v5b_interleaved − random_mf` | **`+0,01000`** (`holm=2,48e-27`, `162/7/11`) | **`+0,00650`** (`holm=2,73e-23`, `146/6/28`) | **`+0,00156`** (`holm=8,46e-10`, `129/3/48`) | **CÓ, áp đảo cả 3/3 task** — GA ở epoch thấp tạo ra sức mạnh thật, không phải chỉ nhờ lọc nhiều mạng ngẫu nhiên. |
| **Online `struct` có hơn `raw` ở cỡ mẫu nhỏ?** | `v5a_struct − v5a_raw` | `-0,00068` (`holm=1,00`) | `+0,00061` (`holm=1,00`) | **`+0,00113`** (`holm=2,03e-06`, `115/8/57`) | **Áp đảo trên không gian phức tạp có gene chết/đẳng cấu (NB101)**; tương đương trên không gian 6 cạnh nhỏ NB201 ở 76 call. |
| **Tầng 0 `f_low(struct)` đóng góp bao nhiêu?** | `v5b_struct_low − v5b_interleaved` | `+0,00069` (`holm=0,37`), **Speedup `2,31×→3,87×`** | `-0,00006` (`holm=1,00`), **Speedup `4,08×→4,81×`** | **`+0,00154`** (`holm=8,06e-10`, `126/10/44`) | **Chìa khóa quyết định:** cứu sống Multi-Fidelity trên NB101 và đẩy tốc độ hội tụ vượt trội trên NB201! |
| **Tầng 2 Cross-Fidelity `f_high` có ích không?** | `v5c − v5b_struct_low` | **`+0,00000`** (`180/180` hòa!) | **`+0,00000`** (`174/180` hòa!) | **`-0,00005`** (`169/180` hòa, `holm=0,24`) | **KHÔNG CẦN THIẾT:** tăng gấp đôi thời gian CPU (`5,8–10,6s` vs `2,9–5,1s`) mà không cộng thêm hiệu năng → **loại bỏ theo Parsimony Rule!** |

---

## 6. Kết luận Khoa học & Toàn cảnh Hành trình V1 → V5

### 6.1. Năm kết luận vững chắc sẵn sàng đưa thẳng vào luận văn
1. **Cả 3/3 benchmark đều đạt `STRONG GO` khẳng định ở `n = 180` trên cả Equal-Epoch lẫn Equal Simulated Wall-Clock Time**, và ưu thế giữ nguyên trên **`test_accuracy` (report-only)** (`+0,00968` C100, `+0,00671` Img16, `+0,00168` NB101, mọi `p ≤ 1,37×10⁻⁹`).
2. **Phương pháp V5 tối ưu & tối giản nhất là `v5b_struct_low` (*Interleaved Multi-Fidelity D1 + Online Structure-Aware Pool-Ranking ở tầng `E_low`*):** chỉ dùng **1 mô hình ExtraTrees online trên đặc trưng cấu trúc** để lọc pool 24 ứng viên trước khi đánh giá ở epoch thấp, rồi đôn ứng viên mạnh lên epoch cao theo nhịp xen kẽ — **100% online, không cần bất kỳ dữ liệu huấn luyện ngoài nào**.
3. **Parsimony Rule phát huy trọn vẹn:** Tầng Cross-Fidelity phức tạp trong `v5c` hòa `169–180 / 180` seed với `v5b_struct_low` nhưng tốn gấp đôi CPU, chứng minh rõ rằng **đơn giản hóa đúng chỗ (đặt surrogate cấu trúc ở tầng rẻ `E_low`) mạnh ngang và gọn hơn gấp đôi so với kiến trúc phức tạp**.
4. **Cộng hưởng giữa hai đòn bẩy mang tính bổ trợ hoàn hảo theo cấu trúc bài toán:**
   - Khi tỉ lệ Multi-Fidelity rất lớn (`16,7×`, NB201): `Multi-Fidelity D1` kéo chất lượng lên sát trần toàn cục, còn `f_low(struct)` đẩy tốc độ đạt đỉnh lên **`3,87×–4,84×`**.
   - Khi tỉ lệ Multi-Fidelity khiêm tốn (`3×`) và không gian rộng có nhiều gene chết (NB101): Multi-Fidelity thuần thất bại (`+0,00016`, `p = 0,72`), nhưng chính **`f_low(struct)`** định hướng chính xác các đánh giá `36e` để bứt phá lên **`+0,00171`** (`p = 5,42×10⁻¹¹`) và Speedup **`1,68×–1,83×`**.
5. **Toàn bộ chuỗi V1 → V5 tạo thành một câu chuyện nghiên cứu liền mạch, trung thực và chặt chẽ hiếm có:**

| Giai đoạn | Giả thuyết thử nghiệm | Kết quả khẳng định | Bài học chuyển tiếp |
|---|---|---|---|
| **V1–V2** | Ép Feature Importance 1D vào lai ghép/đột biến + greedy surrogate | **Thất bại** (gene chết 96,4%, sụp đa dạng 87–92% trùng) | Phải khử trùng đẳng cấu trước, bỏ FI biên 1 chiều |
| **V3–V4.1** | Khử trùng đẳng cấu **D1** (canonical hash) | **Thành công** (`+0,00347` obs val / `≈+0,0023` true val trên 76 call) | D1 trở thành baseline vững chắc mới |
| **V4.2–V4.3** | Finalist verification (V4.2) & Canonical mutation (V4.3) | V4.2 hiệu ứng nhỏ (`+0,00056..+0,00089`); V4.3 **thua** (`-19,4%` efficiency) | NB101 single-fidelity `76` calls đã sát trần; bỏ gene chết làm mất neutral drift |
| **V4.4 → Gate 0 → Gate01** | External prior offline SAFI + global `q30` hard-veto (9 tasks) | **NO-GO dứt khoát** (`recoverable` chỉ `0,5%–2,5% < 10%`; Raw RF > SAFI ở `n` lớn) | Phải chuyển từ *offline veto* sang *online pool-ranking* ở cỡ mẫu nhỏ + đòn bẩy ngân sách |
| **V5 (`n = 180`)** | **Online `struct` Pool-Ranking + Interleaved Multi-Fidelity D1 (`v5b_struct_low`)** | **`STRONG GO` toàn diện trên 3/3 benchmark × 2/2 trục ngân sách** (`+0,0102` C100, `+0,0059` Img16, `+0,0017` NB101; Speedup `1,7×–5,0×`) | **Chốt thành công V5 & đóng hồ sơ hoàn chỉnh!** |

### 6.2. Hạn chế cần chủ động trình bày trung thực
- Đánh giá trên 2 không gian tabular cell-based (`NAS-Bench-101`, `NAS-Bench-201`) tại ngân sách cơ sở `76 × E_high` và dùng thời gian huấn luyện mô phỏng tra bảng benchmark (chưa train trực tiếp lại trên GPU ngoài thực tế).
- Trên NB201 `12e`, benchmark chỉ lưu `1` trial/kiến trúc nên không đo tách được phương sai nhiễu giữa trials ở `12e`.
- Chi phí CPU fit surrogate của `v5b_struct_low` là `2,9–5,1s/seed` (cao hơn `v5b_interleaved` `0,15s/seed`), tuy nhiên nhỏ hơn `< 0,003%` so với tổng thời gian huấn luyện GPU thật (`156.000–1.006.000s`).
- Phán quyết loại tầng Cross-Fidelity `v5c` áp dụng cho mô hình `RF residual + cổng OOF` ở ngân sách `76×` (`38–54` cặp nâng cấp); chưa loại trừ khả năng ở ngân sách lớn hơn nhiều thì dữ liệu cặp đủ lớn để Cross-Fidelity phát huy thêm.

---

## 7. Hướng đi Tiếp theo (Future Work) & Bản đồ Toàn bộ Hồ sơ V5

### 7.1. Không cần chạy thêm cho mốc V5 — Các hướng mở rộng cho tương lai (sau luận văn / bài báo)
1. **Kiểm tra khả năng mở rộng ở ngân sách cao (`150×`, `300× E_high`) & không gian lớn hơn:** Áp dụng `v5b_struct_low` sang không gian tìm kiếm lớn/liên tục không có bảng tra đầy đủ (ví dụ **NAS-Bench-301 / DARTS**, **MobileNet / Once-for-All**) với huấn luyện thực hoặc surrogate benchmark quy mô lớn.
2. **Tối ưu Đa mục tiêu (Multi-Objective NAS: Accuracy vs Latency/FLOPs):** Vì kết quả V5 cho thấy `struct` hơi nghiêng về mạng nhiều `conv3x3` nặng hơn (`+0,4–5,5%` thời gian GPU), bổ sung hàm thu nhận đa mục tiêu (ví dụ **EHVI** hoặc `UCB_acc - λ·time_cost`) sẽ cho đường biên Pareto độ chính xác – tốc độ suy luận tốt hơn.
3. **Ghép gọn Finalist Verification (từ V4.2) vào cuối `v5b_struct_low`:** Dành `4–6` call cuối để kiểm chứng lại top finalist `E_high` khi triển khai ở môi trường nhiễu cao nhằm triệt tiêu nốt phần *winner's curse*.
4. **Thay thế bộ sinh đặc trưng đồ thị bằng biểu diễn bất biến tổng quát (GNN/WL-kernel nhẹ hoặc Active-Path Histogram):** Mở rộng ý tưởng `struct_active` / `9d invariant` cho các kiến trúc macro-NAS có số tầng và kết nối thay đổi tự do.
5. **Cơ chế phân bổ `r_low` thích ứng (Adaptive Multi-Fidelity):** Thay vì khóa cứng `r_low = 0,30` (NB201) hay `0,50` (NB101), tự điều chỉnh tỉ lệ nâng cấp dựa trên tương quan rank online giữa `val_low` và `val_high` trong chính quá trình chạy.

### 7.2. Bản đồ đầy đủ các File & Gói Lưu trữ của V5

- **Tài liệu báo cáo & điều phối (`docs/`):**
  - Đề xuất 3 hướng & từ điển thuật ngữ: [V5_PROPOSAL_3_DIRECTIONS.md](V5_PROPOSAL_3_DIRECTIONS.md)
  - Prompt điều phối Orchestrator/Swarm: [V5_ORCHESTRATOR_PROMPT.md](V5_ORCHESTRATOR_PROMPT.md)
  - Thẩm định khả thi & sơ đồ DAG Stage 0–5: [V5_FEASIBILITY_AND_ORCHESTRATION.md](V5_FEASIBILITY_AND_ORCHESTRATION.md)
  - Báo cáo chạy thử Exploratory Pilot (`n=20`): [V5_PILOT_EXPLORATORY_REPORT.md](V5_PILOT_EXPLORATORY_REPORT.md)
  - Báo cáo chính thức Confirmatory (`n=180`): [FINAL_V5_REPORT.md](FINAL_V5_REPORT.md)
  - Tài liệu tổng hợp toàn diện này: [V5_MASTER_SUMMARY.md](V5_MASTER_SUMMARY.md)
- **Mã nguồn, cấu hình, khóa & kiểm thử (`v5/` — 22 file):**
  - Preregistration & khóa: `v5/reports/01_v5_preregistration.md`, `v5/configs/confirmatory_v5.json`, `v5/configs/preregistration_lock.json` (`21/21` PASS)
  - Lõi thuật toán & thống kê: `v5/src/{data,features_v5,budget,operators,surrogate,algorithms,stats}.py`
  - Công cụ chạy & đóng gói: `v5/tools/{extract_nb201_train_times,run_pilot,run_confirmatory,package_v5_closeout}.py`
  - Kiểm thử tự động (`40/40` PASS cùng V4/Gate01): `v5/tests/{test_data,test_algorithms,test_stats,test_audit_guards}.py`
- **Dữ liệu chạy, kiểm toán & gói đóng hồ sơ sạch (`v5_runs/` & `zips/`):**
  - Cache thời gian GPU & test cách ly: `v5_runs/cache/{nb201_train_times.npz,nb101_train_times.npz,nb101_report_only_test.npz,nb201_train_times_audit.json}`
  - Kết quả Pilot & audit Gate 1/2: `v5_runs/pilot_exploratory/*`, `v5_runs/preregistration_audit_gate2.json`
  - Kết quả Confirmatory (`540` seed files = `4.320` runs) & audit Stage 5: `v5_runs/confirmatory/{confirmatory_summary.json,confirmatory_manifest.json,per_seed_metrics.csv,confirmatory_audit_stage5.json,closeout_bundle_audit.json,raw_runs/}`
  - **Gói đóng hồ sơ chính thức (`583/583` SHA-256 PASS):** `zips/V5_FINAL_CLOSEOUT_20261218.zip` (`236,32 MB`) kèm `.manifest.json` và `.sha256.txt` (`47c3c04c1f0e60ab8a9d614a2fe6efda498780d3a005499e59154d2902dd8d51`).
