# V4: kiểm tra bundle v2, đánh giá kết quả và hướng đi tiếp theo

Ngày: 2026-12-15
Nguồn: `v4_review_bundle_v2.zip` (435 file), cùng các bundle và báo cáo đã đọc ở các lượt trước.

**Cách làm:** kiểm tra đủ file, kiểm hash, tự tính lại các số liên quan (cờ prefix, chẩn đoán call-level), đối chiếu các sửa chữa với danh sách tôi đưa ở lượt trước. Tôi **không** chạy lại test hay verifier của bạn; tôi chỉ đọc log chúng.

---

## 1. Kết luận

1. **Bundle đủ**, không thiếu file nào trong danh sách tôi yêu cầu. Nên tôi tiến hành đánh giá.
2. **Hồ sơ V4 có thể đóng.** Các điểm tôi nêu ở lượt trước (S1–S5, S7) đều đã được xử lý đúng; không có vấn đề chặn nào mới.
3. **Phần diễn giải P5 và Gate 0 đã đúng.** Hai chỗ tôi cho là sai hướng/thiếu đã được sửa trong A-8, FINAL, báo cáo tổng hợp và `gate0_report.md`.
4. Còn **bốn điểm nhỏ** (mục 4), không điểm nào làm thay đổi kết luận.
5. **Hướng đi:** mặc định nên **dừng ở V4 và viết kết quả**. R0 (xếp hạng/veto theo pool) chỉ nên làm nếu bạn muốn một kết quả "cận trên của prior ngoài"; ước lượng thô cho thấy lợi ích lên endpoint nhiều khả năng dưới ngưỡng phát hiện (mục 6).

---

## 2. Kiểm tra bundle

| Tôi yêu cầu (lượt trước) | Có trong bundle? |
|---|---|
| Báo cáo tổng hợp, FINAL, AMENDMENTS, gate0_report, P2/P5 summary, `V4_CLOSEOUT_ASSESSMENT_AND_BUNDLE.md` đã sửa | Có, cả sáu |
| Toàn bộ cell V4.3 | Có: 360 cell (180 `raw_d1` + 180 `canonical_mut`). Không có 180 cell `raw_vanilla`, nhưng không cần cho việc kiểm tra cờ. |
| Log test đầy đủ | Có: `N1_full_test_log.txt` |
| Artifact index, closeout verification | Có (nay 48 artifact) |
| Mức 3 cho R0 (điểm theo candidate, bảng nhãn, log pool) | Không gửi, đúng thỏa thuận |

Ngoài ra bundle có thêm: `prefix_flag_audit_all180.json`, `call_level_posthoc_diagnostics.json`, `V4_3_FROZEN_DOC_HASH_AMENDMENT.md`, `P7_CLOSEOUT.md`, kết quả re-audit Gate 0 (`gate0_reaudit_20261213/`), code `gate0*.py` và các tool verify.

**Toàn vẹn (tôi tự kiểm):**
- 434/434 file khớp SHA-256 trong `BUNDLE_MANIFEST.json`.
- Closeout verification: 55/55 check đạt; 48/48 artifact khớp hash với file trong bundle.
- Lỗi mất dấu tiếng Việt đã được sửa: không còn "??" trong các file md/txt; các file P2, P5, báo cáo tổng hợp và assessment đều có lại tiếng Việt có dấu.

---

## 3. Đối chiếu các điểm tôi nêu ở lượt trước

| # | Điểm | Trạng thái |
|---|---|---|
| S1 | Sửa diễn giải P5 | **Đã sửa.** A-8, FINAL và báo cáo tổng hợp nêu rõ: cờ được tạo từ nhánh raw D1 chạy dài sau prefix 68 call, P5 điều kiện hóa trên biến đó nên chỉ mang tính mô tả; p = 0,0459 không phải bằng chứng canonical có hại; kết quả 180 cặp vẫn là chính. |
| S2 | Sửa giải thích Gate 0 | **Đã sửa.** `gate0_report.md` và FINAL ghi: cutoff đóng băng chỉ chạm 0,317% call dù 30,7% call có true validation < 0,93; AUC call-level 0,927; "không đổi NO-GO, không phải bằng chứng cho chính sách mới". |
| S3 | Sinh lại file mất dấu | **Đã sửa** (xem mục 2). |
| S4 | Log test đầy đủ | **Có:** 64/64 test đạt, trong 9 module (xem lưu ý M3). Các verifier đều PASS: `verify_frozen` (14 file, chỉ khác CRLF), `verify_frozen_v43` (23 file), `verify_frozen_v44` (13 file), `verify_v42_run` (75/75 seed, 0 cell lỗi, 0 cờ), `verify_v43_run`, `verify_gate0`. |
| S5 | Kiểm tra cờ ở 180 seed | **Đã làm** (`prefix_flag_audit_all180.json`). Tôi tự tính lại và khớp đến chữ số cuối (mục 3.1). |
| S6 | Thống nhất số artifact | Đạt: 48, nhất quán giữa index và verifier. |
| S7 | Ghi chú A-4 về tương quan | Đạt: FINAL ghi cờ "correlate with outcomes but do not alter the 68-call selection rule". |

### 3.1 Phân tích cờ prefix trên đủ 180 seed (tôi tự tính lại)

| | Có cờ (n=16) | Không cờ (n=164) | Chênh | p (hoán vị) |
|---|---:|---:|---:|---:|
| Raw D1, true validation | 0,94212 | 0,94316 | −0,00104 | 0,039 |
| Canonical, true validation | 0,94319 | 0,94269 | +0,00050 | 0,39 |
| Contrast canonical − raw | +0,00106 | −0,00048 | +0,00154 | 0,036 |

(Welch p cho raw: 0,092; Mann-Whitney: 0,158.)

- Số của bạn (`flagged_raw_mean` 0,94212, `unflagged_raw_mean` 0,94316, v.v.) **khớp** các số tôi tính.
- Kết quả **ủng hộ vừa phải** cơ chế "cờ bật khi raw cải thiện sau call 68, nên các seed có cờ là các seed mà prefix của raw tương đối kém". Sự khác biệt nằm ở raw chứ không ở canonical, đúng như cơ chế dự đoán. Nhưng p ≈ 0,04 với n = 16 và cơ chế được nêu sau khi thấy số, nên chỉ là **gợi ý**, không phải kiểm chứng.
- Audit của bạn tự nêu giới hạn đúng: log raw của V4.3 dừng ở call 68, không dựng lại được sự kiện sau prefix cho từng seed. Muốn kiểm trực tiếp phải chạy lại nhánh dài (là thao tác mới, ngoài phạm vi đã đóng). Không cần cho việc kết luận, vì kết luận chính không phụ thuộc vào P5.

### 3.2 Chẩn đoán call-level Gate 0
`call_level_posthoc_diagnostics.json` **trùng khớp** các số tôi tự tính: 27,5% call < 0,9286; 30,7% < 0,93; xấu theo giai đoạn call 1–8 / 9–20 / 21–40 / 41–68 là 41% / 30% / 25% / 24%; 55 call dưới cutoff với 0 elite; AUC 0,927; 10% thấp nhất theo điểm bắt 87,9% call xấu và chạm 109/10.691 call elite (1,02%). Ghi chú: các số này mô tả, không phải chính sách, đúng như tài liệu nói.

---

## 4. Các điểm còn lại (nhỏ)

**M1. Cách xử lý sổ cái frozen của `AMENDMENTS.md` (V4.3).** Để verifier qua sau khi sửa A-7/A-8, hash của `AMENDMENTS.md` trong ledger V4.3 được nâng lên (và `V4_3_FROZEN_DOC_HASH_AMENDMENT.md` ghi hash cũ, hash trung gian, hash mới). Việc này minh bạch và nội dung thí nghiệm không đổi. Nhưng cách làm "đổi hash trong ledger" làm yếu ý nghĩa của freeze đối với một file vốn là append-only. Đề xuất: thêm vào verifier một kiểm tra **tiền tố**: nội dung đã freeze phải là tiền tố byte của file hiện tại (trừ ngoại lệ sửa mã hóa đã ghi). Khi đó lần sau chỉ cần thêm amendment, không phải sửa ledger. Mức: thấp.

**M2. Chưa commit/tag.** Hồ sơ nêu rõ lý do (workspace có thay đổi ngoài phạm vi). Bản bundle có manifest và hash đóng vai trò bản lưu. Đề xuất: ghi **SHA-256 của chính file `v4_review_bundle_v2.zip`** vào `PROGRESS.md`; và khi có thể, commit riêng các đường dẫn V4/Gate 0 (`git add` từng đường dẫn) rồi tag. Mức: thấp.

**M3. Bộ test chỉ xanh khi chạy từng module trong tiến trình riêng.** `PROGRESS.md` ghi "64/64 pass khi mỗi trong 9 module được chạy trong một process riêng". Điều đó gợi ý một lệnh `unittest discover` duy nhất trên toàn thư mục có thể gặp xung đột (tôi đoán là về import/monkeypatch, chưa xác nhận). Nên ghi nguyên nhân hoặc cung cấp một script chạy chuẩn (ví dụ `run_all_tests.ps1`) để người đọc sau tái tạo được. Ngoài ra, các script Gate 0 (`gate0.py`, overlap, tiered, bootstrap, prefix sensitivity) chưa có unit test; chúng được kiểm bằng verifier chỉ đọc. Đủ để đóng, nhưng **nếu làm R0 thì mã mới phải có test cô lập ground truth** (nhãn chỉ nối sau khi điểm đã cố định). Mức: thấp, trừ khi làm R0.

**M4. Provenance của scorer ban đầu** (SHA `1c7b70c7…` không còn): đã được nêu thẳng thắn; bản chạy lại bằng mã hiện tại khớp trong 3,34e-16 và tái tạo hết số tổng hợp. Không cần làm thêm; chỉ giữ nguyên câu "không khẳng định giống byte".

---

## 5. Đánh giá V4 tổng thể (những gì viết được trong báo cáo/luận văn)

| Phát biểu | Mức bằng chứng |
|---|---|
| D1 (khử trùng theo hash đã prune) chọn kiến trúc tốt hơn Cached ở cùng 76 call (+0,0035 true validation) và tương đương ở cùng 76 kiến trúc unique | **Mạnh** (confirmatory, 75 seed) |
| Dành ≤ 8 call để verify finalist cải thiện kiến trúc cuối cùng (+0,0006 đến +0,0009) | **Vừa, hiệu ứng nhỏ.** B_distinct chắc nhưng là cận trên (3 repetition); B_requery sát biên; khoảng 28% hiệu ứng B_requery có thể đến từ quy tắc chọn theo trung bình; phần verification riêng chưa đủ bằng chứng (Holm p = 0,068). |
| Gói canonical mutation tạo ít kiến trúc mới hơn ~19% | **Mạnh** |
| Chất lượng của gói đó kém/không kém hơn raw D1 | **Không kết luận** (cả hai chiều) |
| Đặc trưng cấu trúc đã prune dự đoán chất lượng rất tốt ở quy mô toàn benchmark (AUC 0,965) | **Mạnh**, nhưng raw tốt hơn ở phân loại; hồi quy lẫn lộn |
| SAFI hard-veto với cutoff đóng băng không có ích trong GA (0,26% call thu hồi được) | **Mạnh** cho thiết kế đã đăng ký |
| SAFI (hay prior nào) giúp GA tốt hơn | **Chưa được kiểm tra** |

**Giới hạn phải nêu:** only108, 3 repetition, population 5, ≤ 76 call; kết quả V4.4 dùng nhãn offline không có sẵn cho GA thật.

---

## 6. Hướng đi tiếp theo

### 6.1 Điều Gate 0 call-level thực sự cho thấy
GA tiêu khoảng 27–31% số call cho kiến trúc thấp, tập trung ở call đầu (41–45%), và điểm SAFI phân biệt chúng khá tốt (AUC 0,927). Vậy "không có gì để veto" **không đúng**; "cutoff đóng băng không nhắm tới nhóm này" mới đúng.

### 6.2 Ước lượng thô lợi ích lên endpoint
Dùng độ nhạy ≈ 0,00275 cho mỗi đơn vị ln số kiến trúc unique, tính từ V4.1 (D1 so với Cached: +0,00347 khi unique tăng từ ~19 lên ~67). Đây là ngoại suy lạc quan và thô.

| Kịch bản | Lợi ích ước tính lên true validation cuối |
|---|---:|
| Veto thực tế: tránh ~10% call (88% trong số đó là call xấu) | ≈ **+0,0003** |
| Veto hoàn hảo: tránh toàn bộ ~27% call xấu | ≈ **+0,0009** (trần) |

So với biên thực tiễn 0,0005 và khả năng phát hiện: hiệu +0,0003 cần ≈ 220 seed nếu sd như V4.2 (0,0016, thiết kế lồng nhau) hoặc ≈ 680 seed nếu sd như V4.3 (0,0028, không lồng nhau). Hai arm kiểu SAFI so với D1 không lồng nhau sau điểm rẽ, nên sd thực tế gần 0,0028. Cảnh báo: ước lượng bỏ qua hai chiều ngược nhau: call "xấu" có thể không bao giờ được chọn làm kết quả cuối (làm lợi ích nhỏ đi); còn ứng viên thay thế trong pool có thể tốt hơn trung bình (làm lợi ích lớn lên).

### 6.3 Về một phiên bản hợp lệ cho NAS (học online)
Call xấu tập trung ở 8 call đầu, khi bộ nhớ của GA mới có khoảng 9 kiến trúc đã đánh giá (population 5 + 4 con của thế hệ warm-up) cộng thêm tối đa 8. Một mô hình học online chỉ từ các quan sát đó không đủ dữ liệu đúng ở nơi lãng phí nhiều nhất (đây là suy luận của tôi; V3 từng cần tối thiểu ~20 quan sát để bật surrogate). Nghĩa là phiên bản online ít có khả năng hưởng lợi từ chính chỗ tín hiệu lớn nhất; còn phiên bản dùng prior ngoài chỉ chứng minh giá trị của prior.

### 6.4 Các lựa chọn

| Lựa chọn | Đánh giá | Khuyến nghị |
|---|---|---|
| **A. Dừng ở V4, viết kết quả** | Hồ sơ đã đủ và trung thực. Các phát biểu ở mục 5 đều có chỗ dựa. | **Mặc định** |
| **B. R0 offline (xếp hạng/veto theo quantile trong pool)** | Rẻ (không query mới), cho biết số call xấu tránh được và độ tương quan với D1. Nhưng lợi ích endpoint dự kiến < ngưỡng phát hiện, và là prior ngoài. | Tùy chọn. Chỉ làm nếu muốn một "cận trên của prior" |
| **C. Nghiên cứu GA có SAFI (confirmatory)** | Cần ≥ 200–700 seed cho hiệu ứng ≈ +0,0003, và kết quả không chứng minh một thuật toán NAS. | **Không khuyến nghị** |
| **D. NAS-Bench-201** (khái quát hóa D1, verification) | Có giá trị khoa học nhất để mở rộng phạm vi kết luận; công sức lớn (evaluator `nb201` dang dở, khái niệm prune khác). | Tùy chọn, dự án riêng |
| **E. Tìm hiểu vì sao canonical kém hiệu quả** (thêm chèn node, so kích thước bước) | Thú vị về cơ chế; D1 đã gần trần unique/call nên kỳ vọng thấp. | Ưu tiên thấp |

### 6.5 Nếu chọn B, điều kiện bắt buộc
1. Prereg mới, đóng băng **trước** khi chấm; không phải phần của Gate 0; không dùng cutoff của Gate 0.
2. Tham số (nếu có) chọn trên **V4.1** (75 seed), đánh giá trên **V4.3** (180 seed): hai tập rời nhau.
3. Quy tắc theo quantile **trong pool** (không có ngưỡng tuyệt đối).
4. Metric ở cấp call/pool: tỉ lệ call xấu tránh được, tỉ lệ elite bị loại, recoverable share, true validation của 2 con được chọn so với D1 (kèm cận trên oracle và kỳ vọng ngẫu nhiên), theo giai đoạn; tầng N ∪ H làm headline.
5. Ghi sẵn trong prereg: kết quả là **cận trên của một prior ngoài**, một bước (không mô phỏng quỹ đạo GA), và mức lợi ích endpoint dự kiến ở §6.2 để người đọc thấy việc chuyển từ call sang endpoint chưa được kiểm.
6. Ngưỡng tiếp tục/dừng do bạn chốt trước khi nhìn dữ liệu.
7. Mã mới có test cô lập ground truth (M3).

---

## 7. Việc cần làm ngắn gọn

**Để đóng V4 (tất cả tùy chọn, không chặn):**
1. Thêm kiểm tra tiền tố append-only cho ledger của `AMENDMENTS.md` (M1).
2. Ghi SHA-256 của `v4_review_bundle_v2.zip` vào `PROGRESS.md`; commit riêng các đường dẫn V4/Gate 0 và tag khi có thể (M2).
3. Ghi nguyên nhân của việc phải chạy test theo từng module, hoặc thêm script chạy chuẩn (M3).
4. Có thể thêm vào A-8 hai dòng thống kê ở mục 3.1 (hoán vị p ≈ 0,04), gắn nhãn mô tả.

**Hướng tiếp:** quyết định A (dừng, viết) hay B (R0). Nếu chọn B, tôi cần các file mức 3: `proposal_scores.jsonl` và `predictions.jsonl` (121.380 dòng), bảng nhãn theo hash (file đặc trưng/nhãn V4.4 kèm bucket; `train_fit_hashes.txt` đã có trong bundle này), log pool D1 của V4.1 và V4.3 (gửi mẫu 10–20 seed trước), cùng `v4_1/runner.py` (đã có) và đoạn mã định nghĩa pool eligible trong `v4_3/`.
