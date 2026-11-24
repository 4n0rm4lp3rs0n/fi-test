# 04 – Protocol Ambiguities và Assumptions (V4.1)

Mức: **BLOCK** = phải giải quyết trước khi đóng băng; **NOTE** = đã chọn theo V3, ghi lại; **SHAPE** = có thể thay đổi bản chất so sánh, đã chốt theo gợi ý và cần người dùng xác nhận lại nếu không đồng ý.

| ID | Mức | Vấn đề | Lựa chọn trong prereg | Căn cứ |
|---|---|---|---|---|
| A1 | NOTE | "6 crossover candidates, pool 12 children" | m=6 lần crossover/slot × 2 con = 12 con sau mutation; ít hơn nếu crossover trả `None` | `evolve_with`, `make_dedup_screen` |
| A2 | SHAPE | Cache hit có là evaluation call? | Có (1 call, không là benchmark call) | Giữ accounting V3 cho Condition 2 |
| A3 | SHAPE | "Matched unique budget" là gì | 76 unique **mới** (ngoài 9 calls chung), cắt phân tích tại kiến trúc unique thứ 76 theo thứ tự evaluation; D1 có thể chạy >19 generation | D1 có fallback nên không đảm bảo 76 unique trong 19 generation |
| A4 | NOTE | Cache khởi tạo | Draw đầu tiên của mỗi hash trong giai đoạn chung. Thành viên chung có thể mang draw khác với giá trị trong cache nếu hash đó bị evaluate hai lần ở giai đoạn chung | Giai đoạn chung dùng chung cho mọi nhánh, không sửa |
| A5 | SHAPE | Primary metric | Validation draw GA quan sát (không phải mean 3 repeats) | Chỉ dùng thông tin GA thấy; oracle để báo cáo |
| A6 | NOTE | Cached Vanilla kẹt | Trần 4000 proposal, 100 generation; ghi `termination_reason`, đánh dấu incomplete | Cần điều kiện dừng; giá trị 4000 là ước lượng, chưa có dữ liệu để hiệu chỉnh |
| A7 | NOTE | D1 không đủ 2 ứng viên | Giữ nguyên fallback V3 (re-evaluate con ít được evaluate nhất), log `fallback`; không có điều kiện dừng mới | Không đổi semantics của D1 |
| A8 | NOTE | Overshoot khi dừng cuối generation | Tối đa 3 evaluation thừa, bị bỏ khỏi phân tích, vẫn được log | Generation là đơn vị chạy |
| A9 | NOTE | Pairing | Cùng quần thể chung + branch seed; không cùng quỹ đạo RNG | `query` dùng RNG toàn cục, cache hit không tiêu thụ RNG. Không đổi evaluator RNG để giữ A/C bit-identical với V3 |
| A10 | BLOCK | Đủ lực thống kê? | **Đã có dữ liệu V3**: SD(D1 − vanilla) = 0.00277 (confirm, n=75), 0.00274 (primary_v3, n=75), 0.00303 (kstudy, n=100), 0.00287 (dev3, n=40). Với SD ≈ 0.0029: n=30 ⇒ nửa độ rộng CI ≈ 0.0010, MDE80 ≈ 0.0015 ⇒ **không đạt kết luận "tương đương" ±0.001** (biên đúng bằng độ rộng CI); n=75 ⇒ nửa độ rộng ≈ 0.00066, MDE80 ≈ 0.00094. **Đã chốt n=75** | SD là của D1−vanilla, không phải D1−Cached Vanilla; SD của Δ cần bằng pilot/ước lượng sau, không bịa |
| A11 | NOTE | Nguồn biên thực tiễn 0.001 | Lấy từ `min_effect` của V3 (`v3_decide`) | Chưa xác minh được tài liệu prereg V3 gốc (không có trong context) |
| A12 | RESOLVED | Seed `ss:` V3 | Đối chiếu với **520 seed thực dùng trong mọi `manifest.json` của results.zip** và các set dành sẵn `ss:20261104/05/07/08:75`: **không trùng**. Seed sinh ra được xác nhận tái lập giữa numpy 2.5 (sandbox) và numpy 1.21.6 (manifest V3: `confirm`, `primary_v3` khớp từng giá trị) | `results/*/manifest.json`, báo cáo V3 mục bảng seed |
| A13 | NOTE | tfrecord | V4 dùng `nasbench_only108.tfrecord` (sha256 trong yaml). V3 kết luận chạy trên `nasbench_full`; báo cáo V3 ghi hai file trùng ở 108 epoch và sandbox (file lite) đã tái lập từng bit `diag1` của người dùng (file full) ⇒ thứ tự repeat nhất quán. Ghi vào manifest V4; cổng hồi quy §9.2 sẽ kiểm tra lại trên máy thật | báo cáo V3 mục tái lập |
| A14 | NOTE | "Training repetition ID" | Không quan sát được: `query` không trả chỉ số repeat. Log trường này là `null`; chỉ log số lần query | `api.py::query` |
| A15 | NOTE | Mốc "wall-clock efficiency" | Chỉ phản ánh overhead tính toán (hash, pool), vì query là tra bảng, không phải thời gian train thật. Kết luận wall-clock tách khỏi search quality và không ngoại suy sang chi phí train | `NASBench` đọc sẵn tfrecord |
| A16 | NOTE | Giai đoạn chung có duplicate | Giữ nguyên, không sửa; ảnh hưởng đồng đều cho mọi nhánh | `build_common` |
| A17 | NOTE | Hash `hash_spec` ngoài ≤7 đỉnh | Không áp dụng; search space tối đa 7 đỉnh | `generate_graphs.py`, `test_counterexample_bipartite` |
| A19 | RESOLVED | Trần của Cached Vanilla | Pilot `ss:20261115:5` (trên `nasbench_full`, trần rộng 3000 gen / 12000 proposal): cả 5/5 seed đạt 76 unique mới; cần **156–327 generation (624–1308 calls)**, trung vị 231 gen / 924 calls. D1: 21–23 gen (84–92 calls), 76–79 unique, fallback 4–13 lần/seed. Original Vanilla: 10–32 unique trong 76 calls. Chốt trần = 3000 gen và 12000 proposal (đã chạy thử, ~9× mức lớn nhất quan sát được; mỗi cell < 1 s) | log pilot của người dùng. Pilot chỉ dùng hiệu chỉnh trần, không dùng cho kết luận |
| A20 | NOTE | **Condition 1 không cân bằng số generation/proposal** | Cùng 76 unique mới nhưng Cached Vanilla dùng ~230 generation và ~920 calls, D1 chỉ ~22 generation và ~84 calls. Matched-unique kiểm soát số kiến trúc được đánh giá chứ không kiểm soát số bước chọn lọc hay số proposal. Báo cáo phải nêu điều này khi diễn giải H-C1; Condition 2 là so sánh theo calls | Pilot |
| A21 | RESOLVED | tfrecord của lần chạy xác nhận | Cổng hồi quy (3 seed, A và C bit-identical với V3) PASS với **cả** `nasbench_full` và `nasbench_only108` (log người dùng 2026-11-18/19). Chốt `nasbench_only108.tfrecord`, sha256 `4c39c393…4fd1` (ghi trong config). Runner tự băm file khi config frozen và TỪ CHỐI chạy nếu lệch; với config draft chỉ cảnh báo | Log người dùng; `runner.py::execute` |
| A18 | DEFER | V4.2: "independent training repetitions" | Hoãn. Re-query là bốc có hoàn lại từ 3 repeats, không đảm bảo độc lập; lấy repeat riêng cần `get_metrics_from_spec` (đường ground truth bị cấm trong search ở V3). Cần thiết kế riêng và preregister trước V4.2 | `api.py::query`, `test_v3` |

## Ảnh hưởng đến kết luận
- A2, A3, A5 là những lựa chọn có thể đổi định nghĩa phép so sánh. Báo cáo cuối phải nêu rõ.
- Nếu A21 bị phát hiện lệch (sha khác) thì không đóng băng, không chạy confirmatory.
