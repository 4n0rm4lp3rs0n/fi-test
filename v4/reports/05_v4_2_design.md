# 05 – V4.2 Noise-aware Finalist Selection: thiết kế (DRAFT, chờ quyết định)

Trạng thái: bản thiết kế; các quyết định D1-D6 đã được chốt ngày 2026-11-27, kết quả ghi trong `06_v4_2_preregistration.md` (draft). Cần người dùng chốt các quyết định ở mục 9 trước khi viết config/code và đóng băng. Ngày: 2026-11-27.

## 1. Câu hỏi và giả thuyết
- **RQ2**: dùng một phần ngân sách để đánh giá lại các finalist có giảm sai số chọn lựa do nhiễu validation không?
- Động lực (V3): winner's curse ≈ +0,0027 và selection loss ≈ 0,0014 (số của V3, chưa kiểm chứng ở đây). V4.1 oracle cho selection bias ≈ +0,0035 (D1, 76 calls), đo lại được từ dữ liệu của chính V4.1.
- H0: E[Δ] = 0 với Δ = chất lượng thật của kiến trúc được chọn bởi B − bởi C (cùng tổng ngân sách).
- Phương pháp tìm kiếm cố định là **D1 (`k=1, m=6`)**, nhánh được V4.1 ủng hộ ở ngân sách 76 calls. V4.2 không đổi gì khác ngoài giai đoạn chọn kiến trúc cuối.

## 2. Định nghĩa "call" (bắt buộc theo protocol)
Một call = **một lần huấn luyện (một repetition) của một kiến trúc**, tức một giá trị validation. Không dùng "một query" làm đơn vị. Tổng ngân sách giai đoạn nhánh T = 76 calls (như V3/V4.1); giai đoạn chung (9 calls) giống mọi nhánh.

## 3. Các nhánh (đề xuất; xem quyết định D2)
| Nhánh | Search | Verification | Tổng | Cách chọn kiến trúc cuối |
|---|---|---|---|---|
| A search-only (ngắn) | 68 calls (17 generation) | 0 | 68 | argmax validation quan sát |
| **B search + verification** | 68 calls | ≤ V = 8 calls | ≤ 76 | finalist: top 4 theo ước lượng ban đầu; chọn theo trung bình các repetition đã quan sát |
| **C search-only (đối chứng cùng ngân sách)** | 76 calls (19 generation) | 0 | 76 | argmax validation quan sát |
- Cả A, B, C là **tiền tố tất định của cùng một lần chạy D1** theo seed (như Condition 2 của V4.1): A = 17 generation đầu, C = 19 generation đầu, B dùng 17 generation đầu rồi verification. Không có RNG mới trong verification (xem mục 5).
- **So sánh chính: B − C** (cùng tổng ngân sách). B − A chỉ mô tả vì B nhận thêm calls so với A.
- "Ước lượng ban đầu" của một kiến trúc = trung bình các lần quan sát validation của nó (kể cả lần fallback của D1), tính cả giai đoạn chung. Finalist = 4 kiến trúc unique có ước lượng cao nhất trong giai đoạn search của B.

## 4. A18: "repetition độc lập" (cần quyết định D1)
Dữ liệu benchmark (đã xác minh trên `nasbench_only108`): 423 624 kiến trúc × **đúng 3 repetition** ở 108 epoch. `query()` bốc ngẫu nhiên có hoàn lại một trong 3 và không trả chỉ số repetition.

| | Phương án B (đề xuất) | Phương án A |
|---|---|---|
| Cách verification | Mỗi call lấy một repetition **chưa quan sát** của finalist (không hoàn lại) | Gọi lại `query()` (bốc có hoàn lại) |
| Độc lập? | Có: mỗi call là một lần huấn luyện khác | Không đảm bảo: có thể trúng lại đúng repetition cũ |
| Thông tin tối đa mỗi finalist | 3 repetition (= chất lượng thật theo định nghĩa benchmark) | không giới hạn nhưng nhiễu hơn |
| Truy cập benchmark | Cần đọc các repetition còn lại của kiến trúc được verify (module riêng) | Chỉ dùng `query()` như V3 |
| V = 8 | 4 finalist × 2 repetition còn lại = đủ thông tin | 2 lần query/finalist |
Dev-stage (mục 6): phương án B cho B − C = +0,0009 [+0,0003; +0,0014] (chất lượng validation thật), phương án A chỉ +0,0003 [−0,0004; +0,0010]. Phương án B cũng khớp đúng ngữ cảnh protocol ("independent training repetitions available"; 6–10 calls = 4 × 2 + dự phòng).
Hệ quả của B cần nói rõ: với V = 8, verification biến ước lượng của finalist thành **trung bình 3 repetition đầy đủ**, tức nó tương đương "biết chính xác chất lượng benchmark của 4 finalist". Đây là cận trên của lợi ích có thể thu được từ verification trong NAS-Bench-101, không phải ước lượng cho benchmark có nhiều hơn 3 repetition.

## 5. Quy trình verification (phương án B)
1. Từ log của giai đoạn search (hash, validation) + giai đoạn chung, lập danh sách finalist (4) theo ước lượng ban đầu.
2. Với mỗi finalist, xác định các repetition đã quan sát bằng cách khớp giá trị validation với 3 repetition của benchmark (sau chạy; không đổi code search). Hai repetition có thể trùng giá trị (dev-stage: ~1/3 số seed có ít nhất một trường hợp); điều này vô hại vì các giá trị bằng nhau hoán đổi được, nên chỉ ghi số lần, không coi là lỗi.
3. Phân bổ V = 8 calls theo vòng: mỗi vòng cấp 1 repetition mới cho mỗi finalist còn repetition chưa biết, theo thứ tự trung bình hiện tại giảm dần; repetition nào được tiết lộ chọn ngẫu nhiên bằng RNG riêng sinh từ (seed, hash, V) nên tái lập được, không đụng RNG của GA.
4. Calls không dùng hết (finalist đã có ≥ 2 repetition từ search) **không được tái phân bổ** (bảo thủ đối với B). Dev-stage: trung bình dùng 7,4 / 8 calls.
5. Chọn kiến trúc có trung bình các repetition đã biết cao nhất; hòa → finalist xếp trước theo ước lượng ban đầu.
6. Cách ly ground truth: chỉ một module mới (`v4_2/verify.py`) được đọc repetition còn lại của benchmark; nó chỉ trả **validation** của đúng repetition được cấp, không trả test; selection không bao giờ thấy test. Test thật chỉ được tra sau khi mọi lựa chọn đã cố định (như `oracle.py`). Test kiểm tra tĩnh sẽ cấm các module khác truy cập `computed_statistics`.

## 5b. Outcome
- **Primary**: trung bình thật (3 repetition) của **validation** của kiến trúc được chọn, Δ = B − C. Lưu ý vòng lặp: với B, tiêu chí chọn chính là validation của các repetition này, nên đây là "chất lượng thật theo thước đo của benchmark", không phải thước đo độc lập.
- **Key secondary (báo cáo sau chọn)**: trung bình thật của **test** của kiến trúc được chọn, thước đo độc lập với việc chọn (selection chỉ dùng validation).
- Khác: selection bias (validation quan sát − trung bình thật) của kiến trúc được chọn; số finalist đổi thứ hạng sau verification; tần suất kiến trúc cuối khác kiến trúc argmax quan sát; chi phí verification / tổng ngân sách; B − A, C − A (mô tả).
- Không dùng test để chọn V, k hay bất kỳ tham số nào.

## 6. Kết quả dev-stage (sơ bộ, KHÔNG phải kết quả xác nhận)
Bản mô phỏng trong sandbox (Python 3.12 + bộ đọc tfrecord không cần TF, dùng đúng code runner V4.1) tái lập từng bit 3 seed V3 và các số của lần regress của người dùng. 40 seed phát triển mới `ss:20261125:40` (không trùng 820 seed V3/dành sẵn, 75 seed V4.1, 5 seed pilot). Mã thăm dò là nguyên mẫu, **chưa** là code chính thức; người dùng sẽ chạy lại dev-stage bằng code V4.2 chính thức trước khi đóng băng.

| Chất lượng thật trung bình (40 seed) | Validation | Test |
|---|---|---|
| A (68 calls) | 0,94244 | 0,93544 |
| C (76 calls) | 0,94276 | 0,93557 |
| B, V=4 | 0,94337 | 0,93702 |
| B, V=6 | 0,94357 | 0,93661 |
| B, V=8 | 0,94363 | 0,93657 |

| B − C | Validation thật | Test thật | calls verification dùng |
|---|---|---|---|
| V=4 | +0,00062 [+0,00007; +0,00118] | +0,00145 [+0,00074; +0,00220] | 4,0 |
| V=6 | +0,00082 [+0,00029; +0,00135] | +0,00105 [+0,00038; +0,00172] | 5,85 |
| V=8 | +0,00087 [+0,00034; +0,00140] (SD 0,00173; 20/18/2) | +0,00100 [+0,00039; +0,00165] (SD 0,00209) | 7,42 |
- 8 calls dùng thêm cho search (C so với A) chỉ cải thiện +0,0003 validation thật; dùng cho verification cải thiện nhiều hơn. Selection bias trung bình của kiến trúc được chọn khi chỉ search: 0,0035.
- Khác biệt giữa V = 4, 6, 8 nhỏ so với SD; dev-stage không phân biệt được chúng một cách đáng tin. Gợi ý V = 8 vì đơn giản (đủ thông tin cho 4 finalist) và nằm trong khoảng 6–10 của protocol.
- Ước lượng này mang tính phát triển (40 seed, winner's curse của chính việc chọn V trên dev). Hiệu ứng thật có thể nhỏ hơn.

## 7. Thống kê (đề xuất)
- Cỡ mẫu n = 75 seed xác nhận `ss:20261126:75` (không trùng seed nào đã dùng). Với SD(Δ) ≈ 0,0017–0,0021 từ dev, MDE80 = 2,8·SD/√75 ≈ 0,00057–0,00068; đủ cho hiệu ứng dev (+0,0009) và cho hiệu ứng nhỏ hơn khoảng 0,0006.
- Δ ghép cặp theo seed; bootstrap 20000, Wilcoxon hai phía (bỏ cặp Δ = 0; dev-stage có ~45% cặp bằng nhau do cùng kiến trúc được chọn), d_z. Một giả thuyết chính nên không cần hiệu chỉnh đa so sánh; các so sánh còn lại là exploratory (Holm riêng).
- Phân loại (biên thực tiễn 0,0005 vì thang hiệu ứng nhỏ hơn V4.1): *B better* nếu p < 0,05, CI loại 0 và mean ≥ +0,0005; *C better* ngược lại; *equivalent* nếu CI nằm trong ±0,0005; còn lại *inconclusive*.
- Điều kiện chấp nhận (protocol): verification chỉ được coi là có lợi nếu cải thiện chất lượng kiến trúc được chọn **dưới cùng tổng ngân sách** (B so với C), không phải so với A.

## 8. Rủi ro / giới hạn đã biết
- NAS-Bench-101 chỉ có 3 repetition: lợi ích của verification bị chặn bởi thông tin sẵn có và có thể khác ở benchmark/ngân sách khác.
- "Chất lượng thật" = trung bình 3 repetition, vẫn là ước lượng; test thật cũng vậy.
- Khớp repetition bằng giá trị có thể mơ hồ khi hai repetition trùng giá trị; vô hại (giá trị bằng nhau hoán đổi được), được đếm và báo cáo.
- V, k = 4 và quy tắc phân bổ được chọn trên dev; không điều chỉnh sau khi thấy seed xác nhận.
- Phụ thuộc vào kết luận V4.1 về D1; nếu dùng nhánh tìm kiếm khác, phải làm lại.

## 9. Quyết định cần người dùng chốt
1. **D1 (A18)**: phương án B (repetition không hoàn lại, đề xuất) hay A (re-query có hoàn lại)?
2. **D2 (nhánh)**: chấp nhận cách hiểu A = search 68 calls, B = 68 + ≤8, C = 76; so sánh chính B − C?
3. **D3 (phân bổ)**: k = 4 finalist, V = 8, quy tắc vòng như mục 5, calls dư bị bỏ?
4. **D4 (outcome)**: primary = validation thật; test thật là key secondary?
5. **D5 (thống kê)**: n = 75 (`ss:20261126:75`), biên thực tiễn 0,0005?
6. **D6**: ghi `A18` thành RESOLVED trong preregistration V4.2 theo lựa chọn trên.

## 10. Kế hoạch sau khi chốt
1. Viết `06_v4_2_preregistration.md`, `configs/v4_2.yaml` (draft).
2. Viết `v4_2/verify.py` (cách ly), runner/analyze V4.2, test, dev-stage runner; người dùng chạy dev-stage `ss:20261125:40` bằng code chính thức; điều chỉnh V (nếu cần) **trước** đóng băng.
3. Đóng băng (hash như V4.1), chạy xác nhận, phân tích, báo cáo. Đầu ra ghi ngoài `v4/` (`v4_runs/`).
