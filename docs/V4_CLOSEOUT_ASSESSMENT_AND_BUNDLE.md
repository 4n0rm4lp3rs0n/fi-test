# Đánh giá review bundle V4 và cập nhật xử lý

Ngày cập nhật: 2026-12-15
Tài liệu này tổng hợp việc đối chiếu và thực hiện V4_BUNDLE_REVIEW_AND_FINDINGS.md. Hướng dẫn trong file được xem là checklist review; kết luận dưới đây được đối chiếu với artifact trong workspace.

## Kết luận

Các sửa báo cáo và kiểm tra có thể thực hiện từ artifact đã lưu, không cần NAS-Bench call mới hay refit. Đã sửa cách diễn giải P5, bổ sung chẩn đoán call-level hậu kiểm cho Gate 0, tái tạo các file bị lỗi UTF-8, chạy đủ 64 test V4 theo từng module và đóng gói lại. NO-GO vẫn nguyên vẹn đối với hard-veto và cutoff đã preregister.

## P5: biến hậu prefix ở arm raw

Runner gắn cờ khi best-so-far ở generation 20 của nhánh D1 dài hơn khác best-so-far từ 68 event đầu. V4.3 chọn finalist/outcome từ đúng 68 event đầu; cờ chỉ xuất hiện ở raw_d1 và phụ thuộc diễn tiến sau prefix trong nhánh dài. Vì thế P5 điều kiện hóa trên biến hậu prefix chỉ đo ở một arm. Đây không phải sensitivity trung tính.

Đã đọc đủ 180 cặp cell: 16 có cờ và 164 không cờ. Ở 16 seed có cờ, true validation mean là 0,942122 cho raw_d1 và 0,943186 cho canonical_mut; contrast ghép cặp +0,001064. Ở 164 seed không cờ, mean lần lượt là 0,943163 và 0,942688; contrast −0,000476. Contrast 180 seed là −0,000339. Đây là mô tả chọn mẫu hậu kiểm. P5 p Holm=0,0459 không phải bằng chứng canonical_mut có hại; kết luận chính chỉ dựa trên 180 cặp đăng ký trước và không bị ảnh hưởng bởi lọc P5.

Đã xác nhận 180 raw cell có đúng 16 cờ và predicate trong runner so generation-20 best với best của prefix 68. Cell V4.3 và raw event log đã lưu không chứa history/evaluation sau call 68 theo từng seed; không thể dựng lại độc lập các event sau prefix nếu không chạy lại nhánh dài.

## Gate 0: NO-GO giữ nguyên, diễn giải bổ sung

Tái tính từ 17.340 call rows: 30,7% có true validation <0,93; 27,5% <0,9286; 38,3% thấp hơn elite threshold 0,9332599. Cutoff structural đóng băng bắt 55/17.340 call (0,317%); không call nào trong số đó là elite và true validation lớn nhất là 0,92555. AUC pooled của score structural thấp để nhận diện validation <0,9286 là 0,927 (V4.1: 0,921; V4.3: 0,929).

Trong 1.734 call có score thấp nhất (đúng 10% theo xếp hạng), 87,9% có true validation <0,9286; 109/10.691 elite call (1,02%) nằm trong nhóm đó. Call dưới 0,9286 chiếm 41,1% ở calls 1–8, 30,2% ở calls 9–20, 25,3% ở calls 21–40, 23,9% ở calls 41–68. Trên V4.4 holdout, 12.586/42.274 kiến trúc dưới cutoff đóng băng có max true validation 0,92855; trong nhóm validation ≥0,94 (n=624), RF regression Spearman khoảng 0,28 cho raw và structural.

Đây là chẩn đoán hậu kiểm, có quan sát phụ thuộc theo seed/pool và một phần hash thuộc fit; không chứng minh mô hình cải thiện trajectory GA. NO-GO vẫn đúng cho hard-veto đã đóng băng, vì recoverable-call share V4.3 là 0,261%, dưới ranh giới NO-GO 10%. Không tune cutoff từ cùng các dữ liệu này.

## UTF-8 và hồ sơ

Các file P2, P5, báo cáo tổng hợp và đánh giá cũ có dấu hỏi thay ký tự tiếng Việt. Đã sinh lại bằng UTF-8; A-7 được sửa, A-8 bổ sung diễn giải sau review. Bundle cũ có 95 tệp và phản ánh snapshot trước; index closeout hiện ghi 48 artifact và được xác minh PASS.

## Test và verifier

- Bộ test V4: 64/64 PASS khi chạy discovery riêng từng module qua 9 file test. Chạy tất cả module trong một interpreter gặp xung đột tên module analyze.py dùng chung giữa V4.1 và V4.4; không sửa test đã freeze.
- verify_frozen.py: PASS.
- verify_v42_run.py: PASS.
- verify_v43_run.py: PASS trên 180 seed và ba arm; đúng 16 cờ.
- verify_frozen_v44.py: PASS.
- verify_gate0.py và verify_gate0_closeout.py: PASS.
- verify_frozen_v43.py: hash AMENDMENTS.md ban đầu không khớp ledger vì file đã được bổ sung amendment hậu kiểm sau lúc freeze. Hash cũ và hash mới được ghi minh bạch trong amendment; V4.3 config/seed/data/run verifier vẫn PASS. Không thay đổi protocol, code thực nghiệm, seed, cutoff hay kết quả.

## R0 và gói bàn giao

R0 không chạy. Đây là giả thuyết/phân tích mới, dù dùng log đã có và không cần benchmark call. Nếu làm, cần prereg riêng đóng băng trước khi chấm. NO-GO Gate 0 không được đổi từ R0.

Bundle mới gồm các báo cáo đã sửa, P2/P5, 180 raw_d1 và 180 canonical_mut cells, log 64 test/verifier, diagnostics JSON, kết quả V4.2/V4.4 và closeout index. Không gồm proposal_scores/predictions, feature archive, train-fit hashes hay raw pool logs phục vụ R0. SHA-256 archive ở sidecar.
