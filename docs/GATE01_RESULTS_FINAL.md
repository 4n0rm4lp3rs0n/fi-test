# Gate01 SAFI + D1 — kết quả chấm cuối

Ngày chốt: 2026-12-16  
Trạng thái: đã chấm lại 9 task theo quy tắc F/N/H đã khóa. Pool D1 và feature archive được tạo ở lượt trước và được tái sử dụng; do kết quả exploratory trước đó đã được xem, đây không phải preregistration mù hoàn toàn.

## Phạm vi và quan hệ với V4/R0

Đây là đánh giá offline theo prior SAFI trên pool D1, không phải can thiệp SAFI trực tiếp vào GA. Nó liên quan về câu hỏi external-prior với tùy chọn R0 trong review V4, nhưng **không phải thiết kế R0 nguyên bản**: R0 trong review yêu cầu tune trên pool V4.1 rồi đánh giá trên pool V4.3, với xếp hạng/veto theo quantile trong từng pool. Gate01 này dùng pool D1 riêng theo task, RF SAFI riêng từng task và split hash F/N/H. Không gộp hai thiết kế thành cùng một thử nghiệm.

## Protocol và khác biệt so với Gate 0

- Mỗi task có structural RF SAFI riêng và raw-feature RF làm baseline; chỉ dùng nhãn validation. Có 180 seed, tối đa 68 D1 call/seed.
- F là mẫu tất định 25% trong hash buckets 0–7: `SHA256("gate01_fit_v2|" + canonical_hash)[:8] mod 4 == 0`. Phần còn lại của buckets 0–7 là N; bucket 8 là tune; bucket 9 là H.
- Cohort headline là N∪H; H-only là sensitivity holdout; ALL chỉ mô tả. Mức coverage tối thiểu là 100 pool đủ ít nhất 4 ứng viên D1 hợp lệ.
- Cách chia này khác Gate 0 và draft/lượt exploratory Gate01 trước: dành phần lớn buckets 0–7 làm N ngoài fit để có coverage pool; các ước lượng không phải bản sao trực tiếp của split Gate 0.
- Ngưỡng tham chiếu Gate 0 được giữ nguyên theo task: recoverable GO ≥15%, NO-GO <10%; Spearman GO ≥0.30, NO-GO <0.15; finalist false-veto GO ≤2%, NO-GO >2%.

## Kết quả chính: N∪H

| Task | Pool hợp lệ | Recoverable share (95% CI) | SAFI Spearman (95% CI) | Raw RF Spearman | SAFI AUC | Finalist false-veto | Diễn giải |
|---|---:|---:|---:|---:|---:|---:|---|
| nb101_cifar10_4 | 2802 | 0.009 [0.007, 0.011] | 0.457 [0.435, 0.481] | 0.612 | 0.789 | 0/515 | recoverable NO-GO; rho đạt mốc GO |
| nb101_cifar10_12 | 2391 | 0.009 [0.007, 0.011] | 0.574 [0.548, 0.598] | 0.621 | 0.839 | 0/417 | recoverable NO-GO; rho đạt mốc GO |
| nb101_cifar10_36 | 2333 | 0.006 [0.005, 0.008] | 0.616 [0.595, 0.635] | 0.654 | 0.912 | 0/520 | recoverable NO-GO; rho đạt mốc GO |
| nb101_cifar10_108 | 2302 | 0.005 [0.004, 0.006] | 0.637 [0.619, 0.656] | 0.669 | 0.916 | 0/498 | recoverable NO-GO; rho đạt mốc GO |
| nb201_cifar10_valid_12 | 1077 | 0.025 [0.021, 0.030] | 0.466 [0.433, 0.496] | 0.665 | 0.858 | 0/570 | recoverable NO-GO; rho đạt mốc GO |
| nb201_cifar100_12 | 999 | 0.037 [0.031, 0.043] | 0.474 [0.433, 0.512] | 0.614 | 0.866 | 0/582 | recoverable NO-GO; rho đạt mốc GO |
| nb201_imagenet16_120_12 | 986 | 0.033 [0.027, 0.038] | 0.465 [0.422, 0.505] | 0.615 | 0.860 | 0/562 | recoverable NO-GO; rho đạt mốc GO |
| nb201_cifar100_200 | 1039 | 0.022 [0.018, 0.027] | 0.623 [0.592, 0.651] | 0.665 | 0.874 | 0/612 | recoverable NO-GO; rho đạt mốc GO |
| nb201_imagenet16_120_200 | 967 | 0.024 [0.019, 0.029] | 0.632 [0.601, 0.662] | 0.643 | 0.880 | 0/527 | recoverable NO-GO; rho đạt mốc GO |

Recoverable-call share dưới mốc NO-GO 10% ở cả 9 task; Spearman vượt mốc 0.30 ở cả 9. Raw RF Spearman cao hơn structural SAFI ở cả 9 task. Không quan sát finalist false-veto trong mẫu, nhưng 0 quan sát không chứng minh rủi ro tổng thể bằng 0.

## Holdout và độ phủ

H-only đủ pool ở các task theo thứ tự bảng trên là 17, 9, 4, 8, 1, 4, 2, 0, 3; cả 9 đều dưới ngưỡng 100 nên chỉ mô tả. ALL có coverage nhưng chứa overlap với fit/tune, cũng chỉ mô tả.

## Kết luận và giới hạn

**NO-GO cho việc áp dụng SAFI screen đã thử cùng D1 theo tiêu chí recoverable-call utility.** Tín hiệu xếp hạng có tương quan nhưng không tạo đủ call hữu ích để qua ngưỡng và không tốt hơn baseline raw RF theo Spearman. Kết quả này không thay đổi kết luận Gate 0; cũng không kiểm tra quỹ đạo GA khi SAFI được bật online và không chứng minh tác động nhân quả.

NB201 CIFAR-100/12 và ImageNet16-120/12 có một validation trial mỗi kiến trúc nên không ước lượng được biến thiên giữa trial. Không có benchmark API call mới cho lượt chấm này; dùng lại feature/pool archive hiện có. Tái trích xuất từ file `.pth` gốc cần runtime RAM lớn, nhưng không cần để tái tạo scoring từ bundle.

## Artifacts

Protocol: `docs/GATE01_PROTOCOL_LOCK.md`; cấu hình: `v4/configs/gate01.yaml`; code: `v4/tools/gate01_*.py`; toàn bộ input/output task: `v4_runs/gate01/<task>/`. Mỗi task có ba cohort và summary/CSV/JSON/model files. Xem `docs/GATE01_R0_CLOSEOUT.md` và `docs/HANDOFF_GATE01_R0.md` để biết cách đóng hồ sơ và bước tiếp theo.
