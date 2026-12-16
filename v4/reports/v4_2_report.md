# V4.2 – Noise-aware finalist selection (confirmatory report)

Trạng thái: hoàn tất confirmatory theo preregistration V4.2 frozen ngày 2026-12-08. Báo cáo lấy trực tiếp từ `v4_runs/v4_2/confirmatory_results/` và run data tại `v4_runs/v4_2/confirmatory/`.

## 1. Câu hỏi và thiết kế

V4.2 kiểm tra liệu dùng một phần ngân sách để xác minh lại finalist có cải thiện chất lượng kiến trúc được chọn so với tìm kiếm thuần với cùng tổng ngân sách không. Cả hai biến thể verification được so với C:

- **B_distinct:** verification chọn repetition chưa quan sát, không hoàn lại.
- **B_requery:** gọi query có hoàn lại.
- **C:** tìm kiếm thuần với 76 calls.
- **A:** tham chiếu mô tả với 68 calls.

Mỗi call là một repetition benchmark. Mỗi seed chạy một lần D1; các nhánh lấy tiền tố xác định của cùng run. Có 4 finalist và tối đa 8 verification calls. Endpoint chính là mean validation thật (trung bình 3 repetition) của kiến trúc cuối được chọn. Kiểm định Wilcoxon hai phía ghép cặp theo seed, Holm cho hai so sánh chính, bootstrap CI 95% (20.000 lần, RNG seed 0), α=0,05 và biên thực tiễn 0,0005. Test là report-only và không ảnh hưởng chọn kiến trúc, kết luận hay dừng.

## 2. Tính toàn vẹn và tái lập

- Config `1.0-frozen`; preregistration và mã V4.2 có SHA-256 trong `checkpoints/FROZEN_HASHES_V4_2.txt`.
- 75/75 seed confirmatory hoàn tất, không có error cell hoặc integrity flag.
- Đã đối chiếu manifest với config và file dữ liệu: `config_sha256=fa676d5ae8aca9ced5f1bdb46893093b1e2bf05447edd9aeec9446401c0856ae`; `records_sha256=4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1`; stage/version là `confirmatory`/`1.0-frozen`; manifest có đủ đúng 75 seed đã khóa.
- V4 tests: 60/60 pass; 14 file V4.1 frozen giữ nguyên nội dung, chỉ có khác biệt line endings CRLF đã được verifier chấp nhận.
- Test `test_v42.py` được cập nhật sau freeze theo Amendment A-3 để gate test dùng config draft riêng; đây chỉ là sửa test harness, không đổi mã phân tích hay protocol.
- Có một confirmatory runner tạm bị kích hoạt nhầm từ test gate và dừng tại 51/75 trong thư mục tạm, không phân tích/không dùng số liệu; ghi đầy đủ ở Amendment A-3. Kết quả báo cáo này chỉ dùng run chính thức hoàn tất 75/75 trong thư mục `confirmatory/`.

## 3. Endpoint chính

| So sánh | Δ true validation (B−C) | CI 95% | p Holm | Thắng/hòa/thua | d_z | Quyết định preregister |
|---|---:|---:|---:|---:|---:|---|
| B_distinct − C | +0,00089 | [+0,00054; +0,00124] | 0,0000118 | 38/28/9 | 0,564 | **B_better** |
| B_requery − C | +0,00056 | [+0,00018; +0,00094] | 0,00538 | 26/32/17 | 0,330 | **B_better** |

Cả hai so sánh đạt ba điều kiện đã định trước: p Holm < 0,05, CI không chứa 0, và mean improvement ít nhất 0,0005. Số cặp khác 0 dùng trong Wilcoxon là 47 cho B_distinct−C (75−28 ties) và 43 cho B_requery−C (75−32 ties). Vì vậy, trên NAS-Bench-101 only108, population/budget và giao thức đã đăng ký, dành tối đa 8 calls cho verification cải thiện endpoint validation so với dùng cả 76 calls cho search thuần.

B_requery chỉ vượt biên thực tiễn 0,0005 khoảng 0,000056; CI có cận dưới +0,00018, tức hiệu ứng vẫn có thể nhỏ hơn biên dù CI loại 0. B_distinct có cận dưới +0,00054, chỉ nhỉnh hơn biên khoảng 0,00004. Do chỉ có ba repetition/kiến trúc, B_distinct với tối đa 8 calls gần như biết đầy đủ mean validation của finalist; đây là mức lợi ích gần cận trên cho benchmark này, không nên xem là kỳ vọng cho benchmark có nhiều repetition. B_distinct có ước lượng lớn hơn B_requery, nhưng so sánh trực tiếp giữa hai biến thể là exploratory.

## 4. Kết quả mô tả theo arm

| Arm | True validation mean (SD) | True test mean (report-only) | Calls trung bình | Verification calls trung bình |
|---|---:|---:|---:|---:|
| A | 0,94261 (0,00253) | 0,93588 | 68,00 | 0,00 |
| C | 0,94276 (0,00239) | 0,93597 | 76,00 | 0,00 |
| B_distinct | 0,94364 (0,00200) | 0,93696 | 75,08 | 7,08 |
| B_requery | 0,94331 (0,00209) | 0,93674 | 76,00 | 8,00 |

Trong 75 seed, B_distinct chọn kiến trúc khác A ở 54,7% seed; B_requery khác A ở 46,7%. B_distinct dùng ít verification hơn 8 trung bình do một số finalist đã có repetition quan sát đủ hoặc dư calls bị forfeited theo protocol.

## 5. Kết quả phụ và giới hạn diễn giải

- True test mean của B_distinct−C là +0,00098 (CI 95% [+0,00048;+0,00150]); B_requery−C là +0,00077 (CI [+0,00027;+0,00127]). Đây là kết quả report-only, không thay đổi quyết định endpoint chính.
- Selection estimate bias so với true mean validation trung bình là 0,00335 cho C, 0,00000 cho B_distinct và 0,00123 cho B_requery. B_distinct gần như quan sát đủ ba repetition cho kiến trúc được chọn; endpoint chính vì thế là benchmark mean của chính finalist được xác minh, không phải một phép đo độc lập với quy tắc chọn.
- Kết quả chỉ áp dụng cho NAS-Bench-101, dữ liệu only108 với ba repetition, population 5, D1 `k=1,m=6`, finalist 4 và tổng ngân sách tối đa 76 calls. Không suy rộng trực tiếp sang benchmark có nhiều repetition hoặc ngân sách khác.
- V4.2 không kiểm tra feature importance hay SAFI. Nó giải quyết câu hỏi noise-aware finalist selection trong chuỗi V4.

### 5.1 Đối chứng hậu kiểm C_mean (exploratory)

Để tách rule chọn theo max một draw khỏi việc xác minh finalist, tính thêm C_mean: chọn kiến trúc có mean validation quan sát cao nhất trong cùng pool 76 calls, không verification. Raw V4.2 eval logs không chứa shared warm-up; vì vậy đã replay shared phase từng seed và chỉ giữ kết quả sau khi cả **75/75 common_hash** khớp với cell confirmatory, đồng thời replay lại chính xác lựa chọn/điểm C.

| So sánh exploratory | Δ true validation | CI 95% | p Wilcoxon | p Holm trong 3 so sánh |
|---|---:|---:|---:|---:|
| C_mean − C | +0,000156 | [−0,000116; +0,000451] | 0,32998 | 0,32998 |
| B_distinct − C_mean | +0,000731 | [+0,000403; +0,001069] | 0,000030 | 0,000091 |
| B_requery − C_mean | +0,000399 | [+0,000048; +0,000767] | 0,033904 | 0,067808 |

C_mean chọn kiến trúc khác C ở 20/75 seed (26,7%); mean true validation của C_mean là 0,94291. Không có bằng chứng thống kê về khác biệt C_mean−C trong phân tích này, nhưng đây **không phải** kiểm định tương đương. So sánh B−C_mean là exploratory/post-hoc và không thay đổi giả thuyết hay quyết định confirmatory B−C. Test mean của C_mean là 0,93632, chỉ báo cáo tham khảo.

Verifier read-only mới xác nhận manifest/config/data hashes, stage/version, seed list, đủ 75 cell và không có error/flag; chi tiết tại `v4_runs/v4_2/posthoc/cmean_20261209/` và lệnh `v4/tools/verify_v42_run.py`.

## 6. Artifact nguồn

- Raw cells/evaluations/proposals: `v4_runs/v4_2/confirmatory/`
- Bảng arm, paired statistics, quyết định và hình: `v4_runs/v4_2/confirmatory_results/`
- C_mean exploratory, paired stats và common replay hashes: `v4_runs/v4_2/posthoc/cmean_20261209/`
- Verifier run frozen: `v4/tools/verify_v42_run.py`
- Protocol: `reports/06_v4_2_preregistration.md`
- Hashes: `checkpoints/FROZEN_HASHES_V4_2.txt`
- Amendment log: `reports/AMENDMENTS.md`

