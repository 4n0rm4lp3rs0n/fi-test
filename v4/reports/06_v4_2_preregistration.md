# 06 – Preregistration V4.2: Noise-aware finalist selection (FROZEN)

Trạng thái: **FROZEN ngày 2026-12-08**. Dev-stage 15 seed chạy trên máy người dùng bằng code chính thức và khớp số tham chiếu tại mục 9. Protocol và config đã khóa trước confirmatory; không sửa file này nữa, mọi thay đổi ghi vào `AMENDMENTS.md`. Thiết kế chi tiết và lý do: `05_v4_2_design.md`.

## 1. Quyết định của người dùng đã ghi nhận (2026-11-27)
- D1 (A18): thử **cả hai** cách verification (B_distinct và B_requery), bắt đầu bằng mẫu nhỏ (~20% cỡ xác nhận = 15 seed phát triển).
- D2: so sánh chính là B − C. D3: 4 finalist, 8 calls verification, phân bổ theo vòng, calls dư bị bỏ.
- D4: endpoint chính chỉ trên **validation**; test chỉ là phụ (báo cáo, không quyết định gì).
- D5: 75 seed xác nhận mới hoàn toàn; biên thực tiễn 0,0005 (giải thích ở mục 6). D6: A18 được ghi là RESOLVED theo mục 2.

## 2. Thiết kế
- **Đơn vị ngân sách**: 1 call = 1 lần huấn luyện (repetition) = 1 giá trị validation. Tổng ngân sách nhánh T = 76 calls; giai đoạn chung (9 calls) giống mọi nhánh.
- **Tìm kiếm**: D1 (`k=1, m=6`) nguyên trạng V4.1, **một lần chạy mỗi seed**; các nhánh là tiền tố tất định của lần chạy đó.
- **Nhánh** (kiến trúc cuối được chọn):
  - A: 68 calls tìm kiếm, argmax validation quan sát (tham chiếu, mô tả).
  - **C**: 76 calls tìm kiếm, argmax validation quan sát (đối chứng cùng tổng ngân sách).
  - **B_distinct**: 68 calls + ≤ 8 calls verification, mỗi call lấy một repetition **chưa quan sát** (không hoàn lại) của 4 finalist.
  - **B_requery**: 68 calls + 8 calls, mỗi call bốc một repetition **có hoàn lại** (tương đương gọi lại `query()`); ước lượng = trung bình mọi lần bốc.
- Finalist = 4 kiến trúc unique có ước lượng ban đầu cao nhất (trung bình các lần quan sát, gồm giai đoạn chung) trong pool 68 calls. Vòng phân bổ: mỗi vòng cấp 1 repetition cho mỗi finalist còn repetition chưa biết, thứ tự theo trung bình hiện tại giảm dần (hòa: theo xếp hạng ban đầu). Calls không dùng hết bị bỏ (không tái phân bổ). Kiến trúc cuối = ước lượng cuối cao nhất (hòa: finalist xếp trước).
- Repetition nào được tiết lộ/bốc chọn bằng hàm băm tất định của `(seed, biến thể, số thứ tự call, kiến trúc)`; không dùng RNG của GA, không phụ thuộc phiên bản Python.
- **Xác định repetition đã quan sát**: khớp giá trị validation với 3 repetition lưu trong benchmark. Hai repetition có thể trùng giá trị (xảy ra ở khoảng 1/3 seed); điều này **vô hại** vì các giá trị bằng nhau hoán đổi được (tập giá trị còn lại để tiết lộ không đổi). Số lần được ghi lại, không coi là lỗi toàn vẹn.
- **Cách ly ground truth**: chỉ `verify.py` (trả duy nhất validation của repetition) và `outcomes.py` (post-hoc, sau khi mọi lựa chọn cố định) đọc repetition của benchmark. Test kiểm tra tĩnh cấm các module khác.
- Seed phát triển `ss:20261125:15`; seed xác nhận `ss:20261126:75`. Cả hai không trùng 900 seed đã dùng (V3 thực dùng 520, dành sẵn 300, V4.1 xác nhận 75, pilot 5) và không trùng nhau.

## 3. Endpoint
- **Chính**: trung bình thật (3 repetition) của **validation** của kiến trúc được chọn. Lưu ý: với B_distinct, đây chính là tiêu chí B chọn theo (verification biến ước lượng của finalist thành trung bình 3 repetition), nên không độc lập với quy tắc chọn; đây là "chất lượng thật theo thước đo benchmark".
- **Phụ (báo cáo, không quyết định)**: trung bình thật của test; ước lượng − thật (selection bias); số finalist đổi thứ hạng; tần suất kiến trúc cuối khác kiến trúc argmax quan sát; calls verification dùng; B − A, C − A, B_distinct − B_requery.
- Test không bao giờ được dùng để chọn V, k, biên, biến thể hay dừng.

## 4. Thống kê
- Δ ghép cặp theo seed. Họ xác nhận = {B_distinct − C, B_requery − C} trên endpoint chính; **Holm** trên hai p của Wilcoxon (hai phía, bỏ cặp Δ = 0), α = 0,05; CI 95% bootstrap (20000, rng 0); d_z; MDE80 = 2,8·SD/√n.
- Mọi so sánh khác là exploratory/report-only, Holm riêng, gắn nhãn rõ.
- Cỡ mẫu n = 75, cố định, không dừng tùy chọn, không thêm hay bớt seed.

## 5. Tiêu chí diễn giải (cho mỗi trong hai so sánh)
- *B_better*: p Holm < 0,05, CI loại 0 và mean ≥ +0,0005. *C_better*: ngược lại. *equivalent*: toàn bộ CI nằm trong [−0,0005; +0,0005]. Còn lại: *inconclusive*.
- Verification chỉ được coi là có lợi nếu cải thiện chất lượng kiến trúc được chọn **dưới cùng tổng ngân sách** (so với C), không phải so với A.
- Không kết luận phương pháp tốt hơn chỉ vì nó nhận thêm calls; B dùng ≤ 76 calls như C.

## 6. Biên thực tiễn (giải thích cho người dùng)
Biên thực tiễn là mức chênh lệch nhỏ nhất mà ta **quyết định trước** là đáng quan tâm. Nếu hai phương pháp khác nhau ít hơn mức đó (ở đây 0,0005 độ chính xác, tức 0,05 điểm phần trăm), ta coi là "tương đương về thực tế" dù một kiểm định thống kê có thể phát hiện chênh lệch rất nhỏ. Chọn trước khi thấy dữ liệu để không chỉnh biên cho đúng ý. 0,0005 xấp xỉ mức nhỏ nhất mà n = 75 phát hiện được (MDE80 ≈ 0,0006–0,0008).

## 7. Giai đoạn
1. **Dev-stage** (15 seed phát triển, cả hai biến thể): kiểm tra code trên máy thật, kết quả mô tả; **không chỉnh** V, k, biên, n hay biến thể dựa trên đó (đã cố định ở đây). Lỗi code thì sửa trước khi đóng băng.
2. Đóng băng (hash như V4.1, `FROZEN_HASHES_V4_2.txt`).
3. Chạy xác nhận 75 seed, phân tích, báo cáo. Đầu ra ghi vào `v4_runs/` ngoài `v4/`.

## 8. Hạn chế đã biết
- NAS-Bench-101 chỉ có 3 repetition: với V = 8, B_distinct biết chính xác chất lượng benchmark của 4 finalist; lợi ích đo được là cận trên cho tình huống này.
- "Thật" = trung bình 3 repetition, vẫn là ước lượng. Một benchmark, quần thể 5, D1 cố định.
- Mẫu dev-stage nhỏ (15) và các ước lượng thăm dò trước đó (40 seed, nguyên mẫu) chỉ mang tính tham chiếu; ước lượng hiệu ứng từ dev có thể bị thiên lệch lạc quan.

## 9. Số tham chiếu của dev-stage (đã tái lập trên máy người dùng)
Dev-stage 15 seed `ss:20261125:15`, config draft trước khi đóng băng, chạy trên máy người dùng ngày 2026-12-08 sau khi sửa runtime compatibility cho `set_seed` và độ bền runner/analyzer. Kết quả khớp số tham chiếu sandbox: trung bình chất lượng validation thật A 0,94211; C 0,94265; B_distinct 0,94325; B_requery 0,94226. Calls verification trung bình: B_distinct 7,33; B_requery 8. B_distinct chọn kiến trúc khác C ở 9/15 seed. Mô tả (không kết luận): B_distinct − C = +0,00061 [−0,00051; +0,00162], B_requery − C = −0,00039 [−0,00162; +0,00069]. Chi tiết xác nhận: `v4_runs/v4_2/dev15_recheck_20261208_results/`.

## Amendments
(chưa có; ghi ở `AMENDMENTS.md`)
