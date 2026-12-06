# V4.1 – Cached Vanilla vs D1 (báo cáo xác nhận)

Trạng thái: kết quả xác nhận theo `03_preregistration.md` (đóng băng 2026-11-19). Số liệu lấy từ `decision.json`, `paired_stats.csv`, `summary_by_arm.csv`, `per_seed.csv` và 4 hình do `analyze.py` sinh ra từ `v4/experiments/v4_1/confirmatory`. Phân tích oracle (chất lượng thật của kiến trúc được chọn) đã chạy sau đó, ở mục 10; mục này là post-hoc và chỉ để báo cáo.

## 1. Tóm tắt
- **H-C1 (cùng 76 kiến trúc unique mới): D1 tương đương Cached Vanilla.** Δ = −0,00004, CI 95% [−0,00057; +0,00049], toàn bộ CI nằm trong biên ±0,001; p Holm = 0,94.
- **H-C2 (cùng 76 evaluation calls): D1 tốt hơn Cached Vanilla.** Δ = +0,00347, CI 95% [+0,00282; +0,00409]; p Holm = 3,7×10⁻¹¹; D1 thắng 63, hòa 4, thua 8 trên 75 seed.
- Hai kết quả nhất quán: trong 76 calls D1 thu được ~66,8 kiến trúc unique, Cached Vanilla chỉ ~18,5. D1 hơn khi ngân sách tính theo calls vì mỗi call cho nhiều kiến trúc khác nhau hơn; khi đồng bộ số kiến trúc unique thì không thấy lợi thế riêng của cơ chế chọn ứng viên của D1.
- Giới hạn chính: Condition 1 không đồng bộ số generation/proposal (Cached Vanilla dùng ~219 generation, D1 ~23).
- Phân tích oracle (post-hoc, mục 10): ở 76 calls, lợi thế quan sát +0,0035 của D1 so với Cached gồm khoảng +0,0023 chất lượng validation thật và +0,0012 winner's curse lớn hơn; ở cùng 76 unique thì chất lượng thật cũng không khác. Chênh lệch Cached − Original (−0,0020) gồm khoảng −0,0010 do mất bốc-lại-nhiễu và −0,0010 chất lượng thật chưa kết luận được.

## 2. Thiết kế và tuân thủ
- Nhánh: Original Vanilla (code V3), Cached Vanilla (cùng operators, evaluator có cache theo canonical hash, trả draw đầu tiên), D1 (`k=1, m=6`, nguyên trạng V3). Genome 21 bit + 5 op, population 5, elite 1, tournament 3, 20 generation (1 chung + 19 nhánh).
- Condition 1: dừng ở cuối generation đầu tiên có ≥ 76 unique mới, phân tích cắt đúng tại kiến trúc unique thứ 76. Condition 2: 76 calls đầu (tiền tố của cùng một lần chạy). Cache hit tính là 1 call, không tính là benchmark call.
- Endpoint chính: best-so-far validation quan sát được (draw mà GA thấy), gồm giai đoạn chung. Test chỉ để báo cáo.
- 75 seed `ss:20261116:75`, không trùng 820 seed V3 và dành sẵn. Benchmark: NAS-Bench-101 `nasbench_only108.tfrecord` (sha256 `4c39c393…5f4fd1`).
- Thống kê: Δ = D1 − Cached Vanilla ghép cặp theo seed; bootstrap 20000; Wilcoxon hai phía; Holm trên {H-C1, H-C2}; biên thực tiễn 0,001.
- Độ lệch so với protocol đã đóng băng: **không có**.

## 3. Toàn vẹn dữ liệu
- 225/225 cell hoàn tất (75 seed × 3 nhánh); không cell lỗi; `integrity_problems` rỗng; không `integrity_flags`.
- Cached Vanilla: 41–872 generation (trung vị 173), 164–3488 calls; trần 3000 generation / 12000 proposal **không bị chạm**, nên không có dữ liệu bị cắt cụt. D1: 19–40 generation. Mọi cell của Cached Vanilla và D1 đạt mục tiêu unique.
- `manifest.json` của lần chạy xác nhận đã đối chiếu: `config_sha256` = `ef92ea2e…aeb4d` (đúng bảng đóng băng), `config_version = 1.0-frozen`, 75 seed trùng từng giá trị với config, trần 3000/12000/100/76 đúng config, `records_sha256` = `4c39c393…5f4fd1` (đúng tfrecord đã chọn), môi trường Python 3.7.9, numpy 1.21.6, pandas 1.3.5, scikit-learn 1.0.2, scipy 1.7.3, TensorFlow 1.15.0, PyYAML 6.0.1. `verify_frozen.py` báo 14/14 file đóng băng nguyên vẹn.
- **Lần chạy xác nhận đã được thực thi lại một lần** (xem `AMENDMENTS.md`): thư mục kết quả bị xóa khi thay cả thư mục `v4/` bằng bản mới. Chạy lại bằng đúng config và code đóng băng. Các kết quả trong báo cáo này là của lần chạy lại; `decision.json` và `paired_stats.csv` của lần chạy lại trùng từng byte (sha256) với lần chạy đầu (xem `AMENDMENTS.md`, A-1).

## 4. Kết quả xác nhận
| | Δ (D1 − Cached) | CI 95% | Thắng/hòa/thua | p Holm | Phân loại |
|---|---|---|---|---|---|
| H-C1, 76 unique | −0,00004 | [−0,00057; +0,00049] | 39/7/29 | 0,94 | equivalent |
| H-C2, 76 calls | +0,00347 | [+0,00282; +0,00409] | 63/4/8 | 3,7×10⁻¹¹ | D1_better |

SD của Δ: 0,00234 (H-C1), 0,00282 (H-C2). Hiệu ứng chuẩn hóa d_z = −0,02 và +1,23. MDE80 = 0,00076 và 0,00091, đủ nhỏ hơn biên 0,001 nên kết luận "tương đương" của H-C1 đạt được với n = 75.

## 5. Mô tả theo nhánh (trung bình trên 75 seed)
| | Original | Cached | D1 |
|---|---|---|---|
| Generation nhánh | 19 | 219,4 | 22,6 |
| Calls | 76 | 877,6 | 90,5 |
| Benchmark calls | 76 | 76,2 | 90,5 |
| Unique mới (toàn run) | 20,1 | 76,2 | 77,3 |
| Best @76 unique (SD) | – | 0,94651 (0,00166) | 0,94647 (0,00177) |
| Best @76 calls (SD) | 0,94484 (0,00281) | 0,94284 (0,00280) | 0,94631 (0,00195) |
| Unique trong 76 calls | 20,1 | 18,5 | 66,8 |
| Tỉ lệ trùng trong 76 calls | 0,74 | 0,76 | 0,12 |
D1 gọi nhánh fallback trung bình 9,9 lần/run (0–53). Thời gian wall-clock không có ý nghĩa vì benchmark là tra bảng.

## 6. Hình
- `best_vs_calls.png`: từ khoảng call thứ 5 D1 cao hơn cả hai nhánh còn lại, khoảng cách rộng dần; tại 76 calls: D1 ≈ 0,9463, Original ≈ 0,9448, Cached ≈ 0,9428.
- `best_vs_unique.png`: hai đường gần như trùng nhau; D1 nhỉnh hơn nhẹ ở khoảng 20–55 unique (bằng mắt, ≲ 0,001; không kiểm định) và hội tụ ở 76.
- `paired_differences.png`: Δ của H-C1 phân tán đối xứng quanh 0 (khoảng ±0,006); Δ của H-C2 lệch dương rõ, vài seed âm.
- `unique_vs_calls.png`: D1 tăng gần tuyến tính (~0,88 unique/call); Original và Cached ~0,25 unique/call.

## 7. Phân tích exploratory (Holm trong danh sách exploratory, không phải confirmatory)
| So sánh (76 calls) | Δ | CI 95% | p Holm |
|---|---|---|---|
| D1 − Original, best val | +0,00147 | [+0,00079; +0,00215] | 0,001 |
| Cached − Original, best val | −0,00200 | [−0,00269; −0,00132] | 2,4×10⁻⁶ |
| D1 − Cached, unique mới | +48,2 | [+46,5; +50,0] | 7×10⁻¹³ |
| D1 − Cached, observed test của kiến trúc chọn | +0,00293 | [+0,00210; +0,00375] | 3,4×10⁻⁷ |
| Cached − Original, observed test | −0,00140 | [−0,00233; −0,00048] | 0,015 |
| D1 − Cached, observed test @76 unique | +0,00019 | [−0,00063; +0,00099] | 1,0 |
- D1 − Original cùng chiều với V3 nhưng nhỏ hơn: V3 (tính từ `results.zip`) cho +0,0017 đến +0,0024 trên các tập 40–100 seed; giá trị V3 confirm (+0,00174) nằm trong CI này.
- Cached Vanilla kém Original Vanilla cả về validation lẫn observed test. Giả thuyết chưa kiểm chứng: Original được bốc lại nhiễu cho kiến trúc trùng nên best-so-far quan sát cao hơn (winner's curse có lợi); cache bỏ hiệu ứng đó. Phân tích oracle (mục 10) cho thấy khoảng một nửa chênh lệch là do mất bốc-lại-nhiễu.
- Hàng "D1 − Cached, unique mới @76 unique" luôn bằng 0 theo thiết kế (cắt đúng tại 76), không mang thông tin.

## 8. Diễn giải và trả lời RQ1
- **D1 có vượt Cached Vanilla không?** Tùy ngân sách. Ở 76 calls có (+0,0035, chắc chắn). Ở cùng số kiến trúc unique thì không (tương đương, CI hẹp hơn biên).
- **Lợi ích đến từ đâu?** Bằng chứng ủng hộ việc D1 lấy được nhiều kiến trúc khác nhau hơn trong cùng số calls (loại duplicate). Không có bằng chứng về chất lượng trên mỗi kiến trúc unique cao hơn từ cơ chế chọn ứng viên. Phù hợp với Case B của protocol cho H-C1.
- Cần đọc kèm A20: để có 76 unique, Cached Vanilla dùng nhiều hơn khoảng 10 lần số generation và proposal. "Tương đương" nói về ngân sách benchmark, không nói về chi phí tìm kiếm.

## 9. Giới hạn và mối đe dọa tính hợp lệ
- Endpoint xác nhận là validation quan sát được từ một lần bốc nhiễu; best-so-far chứa winner's curse và nhánh Original hưởng lợi từ bốc lại (mục 10 định lượng điều này). "Chất lượng thật" trong mục 10 là trung bình 3 repeat, vẫn là ước lượng.
- Một benchmark, population 5, 20 generation, D1 chỉ ở `k=1, m=6`; không suy ra cho cấu hình khác.
- "Equivalent" chỉ trong biên ±0,001 (lấy từ `min_effect` của V3) cho điểm validation quan sát được tại 76 unique.
- "Paired" nghĩa là cùng quần thể chung và cùng branch seed, không cùng quỹ đạo RNG.
- Wilcoxon bỏ các cặp Δ = 0 (7 cặp ở H-C1, 4 cặp ở H-C2).
- V3 chạy trên `nasbench_full`, V4 xác nhận trên `only108`; cổng hồi quy bit-identical với cả hai file trên 3 seed.

## 10. Phân tích oracle (post-hoc, report-only, KHÔNG preregister)
`oracle.py` tra trung bình thật của 3 repeat (108 epoch) cho kiến trúc mỗi nhánh đã chọn (theo validation quan sát). `selection_bias` = validation quan sát của draw được chọn − trung bình thật; do đó Δ(best-so-far quan sát) = Δ(chất lượng validation thật) + Δ(selection_bias). Holm tính trong danh sách 17 so sánh của script này.

Trung bình theo nhánh:
| Điều kiện / nhánh | Val quan sát | Val thật | Selection bias | Test thật |
|---|---|---|---|---|
| 76 unique, Cached | 0,94651 | 0,94304 | 0,00347 | 0,93601 |
| 76 unique, D1 | 0,94647 | 0,94291 | 0,00355 | 0,93603 |
| 76 calls, Original | 0,94484 | 0,94161 | 0,00323 | 0,93492 |
| 76 calls, Cached | 0,94284 | 0,94062 | 0,00222 | 0,93438 |
| 76 calls, D1 | 0,94631 | 0,94288 | 0,00343 | 0,93597 |

Sai khác ghép cặp (n = 75; CI 95%; p Holm):
| So sánh | Val thật | Test thật | Selection bias |
|---|---|---|---|
| 76 unique: D1 − Cached | −0,00013 [−0,00082; +0,00060], 1,0 | +0,00002 [−0,00089; +0,00096], 1,0 | +0,00009 [−0,00050; +0,00065], 1,0 |
| 76 calls: D1 − Cached | +0,00226 [+0,00151; +0,00300], 1×10⁻⁵ | +0,00159 [+0,00084; +0,00232], 0,003 | +0,00121 [+0,00060; +0,00180], 0,002 |
| 76 calls: D1 − Original | +0,00127 [+0,00053; +0,00201], 0,019 | +0,00105 [+0,00024; +0,00186], 0,12 | +0,00020 [−0,00028; +0,00066], 1,0 |
| 76 calls: Cached − Original | −0,00099 [−0,00175; −0,00025], 0,078 | −0,00054 [−0,00132; +0,00021], 1,0 | −0,00101 [−0,00159; −0,00044], 0,013 |
Thêm (76 unique, D1 − Cached): best true val trong các kiến trúc đã duyệt −0,00016 [−0,00062; +0,00030]; AUC của best-so-far quan sát theo số unique +0,00027 [−0,00018; +0,00070], p Holm 0,86 (post-hoc).

Đọc kết quả:
- **Cùng 76 unique**: chất lượng thật của D1 và Cached Vanilla cũng không khác (CI nằm trong ±0,001), selection bias bằng nhau; AUC không cho thấy D1 nhanh hơn. Điều này củng cố kết luận H-C1, và ấn tượng bằng mắt ở `best_vs_unique.png` không được số liệu ủng hộ.
- **Cùng 76 calls**: lợi thế quan sát +0,0035 của D1 so với Cached = chất lượng validation thật +0,0023 (khoảng 2/3) + selection bias lớn hơn +0,0012 (khoảng 1/3). Phần thật cũng thể hiện ở test thật (+0,0016). D1 duyệt nhiều kiến trúc hơn nên cũng chịu winner's curse nhiều hơn.
- **D1 − Original**: gần như toàn bộ +0,0015 quan sát là chất lượng thật (val thật +0,0013; bias +0,0002).
- **Cached − Original** (−0,0020 quan sát): khoảng −0,0010 là selection bias thấp hơn (cache bỏ bốc-lại-nhiễu; Holm 0,013), −0,0010 còn lại là chất lượng thật thấp hơn nhưng chưa vững (Holm 0,078; test thật không khác). Giả thuyết bốc-lại-nhiễu được ủng hộ một phần; phần còn lại chưa kết luận.
- `n_visited_branch` đếm cả kiến trúc của giai đoạn chung được gặp lại trong nhánh, nên lớn hơn số unique mới đôi chút.

## 11. Việc tiếp theo
1. (Xong) Đối chiếu lần chạy lại với lần chạy đầu: khớp từng byte.
2. Thiết kế V4.2 (cần giải quyết A18 trước), dùng D1 làm nhánh tìm kiếm; sau đó V4.3, V4.4.
