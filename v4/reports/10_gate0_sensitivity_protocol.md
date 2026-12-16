# Gate 0 — protocol bổ sung cho sensitivity overlap (post-hoc)

Date: 2026-12-13  
Status: bản đặc tả ban đầu được hash trước lần chạy P1 đầy đủ. P1 phát hiện score-file row duplication và cohort-definition issues; các sửa đổi implementation được ghi trong `v4_runs/gate0/audit/P1_IMPLEMENTATION_AMENDMENT.md`. Bản hiện tại chốt định nghĩa P1 đã sửa và toàn bộ sensitivity P2 trước khi xem P2 metrics. Đây **không phải preregistration trước kết quả Gate 0**: Gate 0 gốc, kết luận NO-GO, selected-overlap counts và các bảng overlap P1 đã xem. Tài liệu này không đổi Gate 0 preregistered metrics, thresholds hay quyết định; kết quả mới là audit/sensitivity hậu kiểm.

## 1. Câu hỏi và split

Kiểm tra mức độ ảnh hưởng của việc ứng viên lịch sử trùng tập RF fit hoặc tune đến các metric xếp hạng/recoverability. Theo V4.4 prereg: bucket 0–7 là train, bucket 8 là tune, bucket 9 là holdout; train fit là tối đa 100.000 hash được chọn có phân tầng theo target decile trong tập bucket 0–7. Dùng bốn nhóm rời nhau:

- **F:** đúng hash có trong `train_fit_hashes.txt`.
- **T:** bucket 8 (đã dùng chọn model).
- **N:** bucket 0–7 nhưng không thuộc F (label không dùng fit model; model selection trên T vẫn độc lập với N).
- **H:** bucket 9 (holdout, độc lập fit và tune).

Không gọi N là “holdout” trong báo cáo; N và H chỉ được gọi chung là `N ∪ H` (không dùng trực tiếp trong fit/tune) khi nói về sensitivity sạch.

## 2. P1 overlap: đơn vị và nền so sánh

Báo cáo ba cấp: (a) mọi pool-candidate rows trong các pool thuộc 68-call budget; (b) unique hashes trong pool, tách eligible/selected; (c) unique finalist/selected architecture. Tách V4.1/V4.3. `proposal_scores.jsonl` có thêm một selected-call audit row cho mỗi call, nên 121.380 file rows = 104.040 pool-candidate rows + 17.340 audit rows; không tính audit row hai lần như proposal. Row-level rates chỉ mô tả theo call; interval hypergeometric chỉ tính trên unique hashes.

Không dùng 100.000/423.624 làm xác suất nền đồng nhất. Train fit được lấy mẫu target-decile-stratified trong bucket 0–7. Tái tạo `_split_train` đúng (`mergesort`, 10 rank bins trên train bucket 0–7) và lấy `N_d` train rows, `n_d` fit rows theo từng decile. Với từng unique-hash cohort, `M_d` là số candidate hashes trong decile d; expected fit overlap là tổng `M_d*n_d/N_d`. Variance/95% predictive interval dùng tổng các hypergeometric theo decile, 10.000 draws seed 0. Buckets 8/9 có fit probability bằng 0. Có thể báo row-level expected counts theo cùng stratum làm mô tả, không diễn giải rows là độc lập. Đây kiểm tra enrichment so với sampling design, không phải kiểm định GA có bias.

Kiểm tra: nhóm F/T/N/H rời nhau và phủ đủ hashes; F khớp tuyệt đối 100k file; score file có đúng 121.380 rows gồm 104.040 pool-candidate rows và 17.340 selected-call audit rows; đối chiếu candidate rows theo pool_id/position và log. Mọi hash feature join duy nhất. Nếu sai thì dừng P1/P2 và sửa mapping trước khi xem thêm kết quả.

## 3. P2 sensitivity: ba tầng đóng trước

Chạy đủ ba tầng và không thay thế kết quả gốc:

1. **H — headline nghiêm nhất về holdout:** chỉ bucket 9.
2. **N ∪ H — sensitivity không fit/tune:** bỏ F và T; giữ các candidate không dùng trực tiếp cho fit/model selection.
3. **F ∪ T ∪ N ∪ H — toàn bộ lịch sử:** tái hiện Gate 0 đã báo cáo; dùng đối chiếu, không gọi là out-of-sample.

Tầng N ∪ H được trình bày đầu tiên như sensitivity có coverage rộng và loại mọi hash trực tiếp thuộc fit/tune; H đứng kế tiếp như kiểm tra hoàn toàn độc lập. Thứ tự này không thay đổi Gate 0 frozen primary.

Với từng tầng/stream, tính cho **cả structural và raw RF**: D1-eligible within-pool Spearman (pool có ≥4 unique eligible theo prereg 09), conditional Spearman khi true mean ≥0,93 nếu đủ mẫu, và within-pool AUC chỉ khi đủ hai lớp (elite threshold `0.933259904384613`). Tổng hợp equal-weight pool rồi seed.

Các metric dùng ngưỡng chỉ được tính cho **structural RF**, vì cutoff `0.0028620205218006767` được đóng băng cho model này; không áp cutoff structural sang raw RF. Báo structural below-cutoff share, recoverable-call share, và finalist false-veto. Với tầng sạch, call chỉ vào conditional denominator nếu selected hash thuộc tầng; replacement phải unused, D1-eligible và cùng tầng. Báo recoverable calls/68-call budget và numerator/denominator finalist. V4.1 selected-only được báo riêng, không gọi finalist.

Raw − structural comparison dùng paired bootstrap theo seed, 2.000 resamples, seed 0, cho Spearman/conditional Spearman/AUC trên cùng pools/candidates; descriptive, không có gate riêng. Không tạo raw-model veto threshold hậu kiểm.

Coverage luôn ghi số seeds, calls, pools, eligible candidates, finalists, và số pool đủ điều kiện từng metric.

Bootstrap interval cho các summary theo seed dùng cùng cách Gate 0 gốc: 2.000 resamples, seed 0. Không đặt ngưỡng coverage mới và không tính AUC nếu thiếu lớp. Điểm OOF cho F (P2c) không thuộc phân tích chính vì fold models có thể khác thang điểm và cutoff; chỉ được xem trong nghiên cứu riêng với kiểm tra calibration/prereg mới.

## 4. Diễn giải được phép

- Metric toàn bộ lịch sử giữ nguyên là Gate 0 theo prereg gốc, nhưng ranking/call-recovery chịu ảnh hưởng overlap, không gọi là OOS.
- N ∪ H là sensitivity loại fit/tune; H là strict holdout. Cả hai là post-hoc và không được biến thành GO hoặc xác nhận hiệu quả nhân quả.
- Recoverable-call share được xác định bởi chính score/cutoff, nên overlap **có thể ảnh hưởng cả** số call dưới cutoff và replacement; không mặc định nó chỉ ảnh hưởng Spearman.
- Không chạy G0.3, không đổi cutoff, không tích hợp hard-veto, không mở soft-ranking từ các sensitivity.
- Ước lượng lợi ích `0,00001` trong tài liệu kết luận là heuristic ngoài prereg, không dùng làm bằng chứng chính.

## 5. Artifacts và dấu vết

Viết kết quả ở `v4_runs/gate0/audit/`, không ghi đè `v4_runs/gate0/`. Các checksum protocol ban đầu và amendments được giữ trong audit; SHA hiện hành ở `supplemental_protocol.sha256` được ghi trước P2. Ghi hashes input, code, output, Python/package versions; thêm verifier riêng cho bucket partition, sampling design, prediction artifact hashes và coverage. Mọi khác biệt phải được mô tả, không đổi frozen Gate 0 conclusion.
