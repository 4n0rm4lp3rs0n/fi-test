# Kế hoạch sau Gate 0 — kiểm chứng, hoàn tất và đóng hồ sơ V4

Ngày lập/cập nhật: 2026-12-13  
Đối chiếu: `GATE0_CONCLUSION_AND_NEXT_STEPS.md`, `v4/reports/09_gate0_preregistration.md`, `v4/reports/gate0_report.md`, artifact trong `v4_runs/gate0/` và báo cáo V4.1–V4.4.

## 1. Kết luận và đối chiếu

Kết luận vận hành trong tài liệu đính kèm khớp với hướng đã thống nhất: **không tích hợp SAFI hard-veto; không chạy G0.3 online-only sau khi preregistered stopping condition đã xảy ra; không tune cutoff hoặc mở soft-ranking theo kết quả Gate 0.** Giữ V4.4 là phân tích offline. Các mục A1–A4, B1–B2 và C là các việc đóng hồ sơ hợp lý. NAS-Bench-201 là lựa chọn nghiên cứu riêng, không phải điều kiện để hoàn tất V4.

Cần thêm hai kiểm tra trước khi coi metric dự đoán Gate 0 là out-of-sample:

- **Overlap trực tiếp với RF fit:** trên artifact hiện có, 930/3.932 hash duy nhất được D1 chọn ở V4.3 (23,65%) nằm trong đúng 100.000 hash fit RF; V4.1 là 462/2.088 (22,13%). Điểm của các hash đó là in-sample, có thể làm ranking/veto lạc quan.
- **Overlap với tune:** bucket 8 tham gia chọn model nên cũng không phải holdout độc lập. Chỉ bucket 9 độc lập với cả fit và tune/model selection.

Vì thế giữ NO-GO theo thủ tục đã preregister làm quyết định vận hành; đồng thời đánh dấu metric dự đoán toàn pool là bị giới hạn cho đến khi chạy sensitivity trên split độc lập. Không đổi ngưỡng, cũng không biến sensitivity hậu kiểm thành GO.

Ước lượng lợi ích cỡ `0,00001` trong tài liệu đính kèm là ngoại suy thô từ V4.1, không phải kết quả preregister hay ước lượng nhân quả; không dùng nó làm bằng chứng chính trong final conclusion.

Tài liệu đính kèm nói người viết không có code/log; workspace hiện có `gate0.py`, prereg 09, raw logs và score artifacts. NPZ V4.4 đã lưu predictions của đủ 5 model × 2 feature sets × 2 tasks; CI có thể tính trực tiếp, không cần fit lại. Spearman nhất quán là 0,678 theo `gate0_results.json`.

## 2. Quy tắc

1. Giữ nguyên kết quả/prereg frozen V4.1–V4.4 và Gate 0; phân tích mới gắn nhãn audit/sensitivity, exploratory hoặc post-hoc.
2. Không gọi NAS-Bench thêm. Không chạy G0.3, confirmatory SAFI-GA, soft-ranking hoặc thay cutoff trong nhánh này.
3. Nếu split sạch không đủ coverage, báo “không ước lượng được” kèm mẫu số; không đặt ngưỡng coverage mới sau khi xem kết quả.

## 3. Các bước thực hiện

### P0 — Khóa đặc tả sensitivity hậu kiểm (bản đầu trước P1; bản sửa hiện tại trước P2)

**Cần:** Gate 0 prereg/report, V4.4 split protocol, hash fit và kết quả Gate 0 đã biết.

**Làm:** cố định định nghĩa F (fit 100k), T (bucket 8 tune), N (bucket 0–7 ngoài fit) và H (bucket 9 holdout), tầng báo cáo, metrics, pool minimum ≥4 từ prereg 09, bootstrap 2.000 seed 0, mẫu số recoverability và cách so raw−structural. Đây là protocol bổ sung post-hoc, không phải prereg trước Gate 0: kết luận gốc và overlap selected 930/3.932, 462/2.088 đã được thấy. Không đổi thresholds/kết luận Gate 0.

**Đầu ra/kiểm tra:** `v4/reports/10_gate0_sensitivity_protocol.md`; checksum ban đầu, các sửa đổi và SHA hiện hành được lưu trong `v4_runs/gate0/audit/`. P1 đã phát hiện/correct score-row composition và selected cohort definitions; toàn bộ amendments được giữ lại. SHA hiện hành được ghi trước khi bắt đầu P2.

### P1 — Phân loại overlap theo hash (HOÀN TẤT 2026-12-13)

**Cần:** Gate0 proposal scores/predictions/manifest; V4.4 features, bucket assignment, train-fit hashes; V4.1/V4.3 proposal/eval/cell logs.

**Làm:** tính ba cấp: mọi candidate rows trong 68-call budget, unique pool hashes (tách D1 eligible/selected), unique finalists. Chia F/T/N/H, riêng V4.1/V4.3. Vì train sample được stratify theo target decile trong bucket 0–7, so overlap với xác suất nền có điều kiện theo decile; không dùng thẳng 100k/423.624 làm baseline duy nhất. Dùng đúng `_split_train` rank/bin và sample counts; nếu mô phỏng hypergeometric thì 10.000 draws, seed 0.

**Đầu ra:** `v4_runs/gate0/audit/train_overlap.json` và CSV.

**Kiểm tra/cải thiện:** nhóm rời nhau/phủ hết hashes; F khớp đúng train-fit file; row/hash denominators khớp logs. Lệch thì dừng và sửa mapping trước metrics.

**Kết quả P1:** 121.380 rows trong score file gồm 104.040 candidate rows + 17.340 selected-call audit rows, 8.670 pools; F/T/N/H membership khớp, fit deciles 10.000 mỗi nhóm. Với V4.3 selected-unique, F=930/3.932 so expected 934,2 (95% predictive interval 885–984); V4.1 F=462/2.088 so expected 489,4 (453–525). Toàn bộ unique pool: V4.3 F=1.622/6.657 so expected 1.588,2 (1.524–1.653). Không thấy enrichment rõ so với sampling design, nhưng các hash F vẫn có prediction in-sample; điều này không xóa khả năng score lạc quan. Output chuẩn: `v4_runs/gate0/audit/train_overlap.json/.csv`; các output P1 ban đầu sai đơn vị được giữ riêng và ghi ở `P1_IMPLEMENTATION_AMENDMENT.md`.

### P2 — Sensitivity Gate 0 theo ba tầng

**Cần:** mapping P1 và score arrays đã lưu; không refit model.

**Làm:** chạy đủ (1) H-only strict holdout, (2) N∪H loại cả fit và tune — headline sensitivity có coverage rộng hơn, (3) toàn bộ — tham chiếu Gate 0 cũ. Với structural và raw RF: tính within-pool Spearman (pool ≥4 eligible unique theo prereg), AUC khi đủ 2 lớp, conditional Spearman vùng ≥0,93. Chỉ với structural RF mới tính below-cutoff/recoverability/finalist false-veto bằng cutoff gốc; không áp cutoff structural lên raw RF vì raw-model veto threshold chưa được đăng ký. So raw−structural bằng paired seed bootstrap cho các rank/AUC metrics, không có gate riêng.

**Mẫu số:** recoverability conditional chỉ tính selected calls có hash thuộc tầng và unused replacement cũng thuộc tầng; recoverability/finalist-veto chỉ dùng structural RF. Báo thêm recoverable count / ngân sách 68 call/seed để coverage giảm không che mẫu số. Finalist chỉ tính finalist trong tầng; V4.1 selected-only báo riêng. Bootstrap CI theo seed; nếu thiếu coverage/lớp thì ghi không ước lượng được, không thêm ngưỡng.

**Đầu ra:** `v4_runs/gate0/audit/holdout_only_results.json` (chứa cả ba tầng), coverage tables, phần sensitivity trong gate0 report.

**Kiểm tra/cải thiện:** P2 không thay Gate0 frozen NO-GO, không biến thành GO. Không trộn điểm OOF của F vào headline: fold models có thể khác calibration/cutoff; OOF chỉ nghiên cứu riêng sau prereg.

### P3 — Provenance, tái lập và luồng nhãn Gate 0

**Cần:** `score_manifest.json`, prereg 09, `v4/src/v4_4/gate0.py`, logs và score artifacts. Manifest ghi scoring-code SHA `1c7b70c7…`, trong khi file hiện tại khớp `analysis_source_sha256=865acfdc…`; snapshot source cũ chưa tìm thấy.

**Làm:** trước hết tìm scorer snapshot qua Git history/reflog/stash (score SHA `1c7b70c7…`; hiện file SHA là analysis SHA `865acfdc…`). Tách scoring/analysis source hashes, kiểm chuỗi thời gian score-hash trước label join, rồi tạo verifier chỉ đọc kiểm SHA prereg/data/log/prediction/proposal-score/records, cutoff, model reproduction, 255 stream, D1 choices và coverage. Nếu không tìm được snapshot, chạy `score` code hiện tại vào `v4_runs/gate0_reaudit_20261212/`, không ghi đè bản gốc; so predictions/proposal scores. Kiểm thử giả lập đổi target ngoài fit sample không đổi scores; nhãn trong 100k fit rows được phép cho external prior.

**Đầu ra:** `v4/tools/verify_gate0.py`, `v4_runs/gate0/audit/verification.json`, re-audit manifest và kết quả so khớp.

**Kiểm tra/cải thiện:** không tuyên bố đã xác minh source SHA cũ nếu thiếu snapshot. Nếu replay lệch, giữ cả hai artifacts và giải thích bằng amendment. Verifier chỉ đọc, không sửa kết quả.

### P4 - V4.4 supplementary CIs (COMPLETED 2026-12-13)

**Inputs:** frozen `holdout_predictions.npz`, `analysis.json`, and preregistered V4.4 split.

**Work:** computed all 5 models x 2 feature sets x 2 tasks; architecture bootstrap B=2,000, seed 0. Paired raw-minus-structural intervals reuse the same sampled architecture indices. One-class classification replicates are omitted.

**Outputs:** `v4_runs/v4_4/results/supplementary_bootstrap_ci.json`, `supplementary_bootstrap_ci_summary.md`, script `v4/src/v4_4/supplementary_bootstrap_ci.py`.

**Checks/results:** 20 metric groups and 10 paired groups; n=42,274. All point estimates match `analysis.json` within 1e-10, all CIs finite, and every metric has 2,000 valid replicates. No split, model selection, or gate changed.

### P5 - V4.3 sensitivity excluding 16 prefix-flag seeds (COMPLETED 2026-12-13)

**Inputs:** confirmatory180 seed-level cells and the `raw_d1` prefix-flag list.

**Work:** removed the same 16 flagged seeds from both `raw_d1` and `canonical_mut`; recomputed paired endpoints on the remaining 164 pairs. Paired bootstrap CI: 20,000 resamples, seed 0; two-sided Wilcoxon and Holm over the two endpoints.

**Outputs:** `v4_runs/v4_3/prefix_flag_sensitivity/prefix_flag_sensitivity.json`, `P5_PREFIX_FLAG_SENSITIVITY_SUMMARY.md`, script `v4/src/v4_3/prefix_flag_sensitivity.py`.

**Results/checks:** efficiency canonical_mut minus raw_d1 = -0.02908 [-0.03597, -0.02239], Holm p=9.97e-12; quality = -0.000476 [-0.000892, -0.000049], Holm p=0.0459. Efficiency does not improve and quality non-inferiority at -0.0005 is not established. This post-hoc sensitivity does not replace the registered 180-seed result.

### P6 - Report and handoff synchronization (COMPLETED 2026-12-13)

**Inputs:** P1-P5 results, final V4 report, Gate 0 report, handoff, progress log, and amendment file.

**Work completed:** replaced the obsolete pre-Gate-0 next-step recommendation with the current NO-GO disposition; added P1-P5 results and limits to the final report; updated Gate 0, V4.3, and V4.4 report addenda; added append-only Amendment A-6; synchronized the handoff and progress log.

**Outputs:** `docs/FINAL_V4_REPORT.md`, `docs/HANDOFF_NEXT_STEPS_PLAN.md`, `v4/reports/gate0_report.md`, updated V4.3/V4.4 reports, `v4/reports/AMENDMENTS.md`, and `v4/checkpoints/PROGRESS.md`.

**Checks/results:** current decision, denominators, CIs, post-hoc labels, lack of online-only replay, and scorer-source limitation are consistent. No remaining recommendation instructs the user to run Gate 0 under the current stopping rule.

### P7 - V4 dossier closeout (COMPLETED 2026-12-13)

**Inputs:** completed P1-P6 results, final reports, Gate 0 source-provenance audit, and workspace Git status.

**Work:** generated a SHA-256 index for the relevant V4/Gate 0 protocols, reports, source scripts, and result artifacts; added a read-only closeout verifier. Recorded the known legacy V3 baseline-hash exception and the missing historical scorer snapshot. Reviewed Git status; because the workspace also contains unrelated modified, deleted, and untracked items, no files were staged and no commit/tag was created.

**Outputs:** `v4_runs/gate0/audit/final_artifact_index.json`, `P7_CLOSEOUT.md`, `closeout_verification.json`, and `v4/tools/verify_gate0_closeout.py`.

**Checks/results:** closeout verifier PASS for every indexed artifact, P1 row composition, P4 group/CI counts, P5 paired sample counts, and frozen Gate 0 NO-GO evidence. The historical scorer source SHA remains a documented byte-level provenance limitation. No NAS-Bench calls, model refit, or cutoff changes occurred.

## 4. Ngoài phạm vi và điều kiện hoàn tất

- NAS-Bench-201 là hướng khái quát hóa tùy chọn, prereg riêng; không chặn đóng V4.
- Hoàn tất khi overlap + holdout sensitivity được báo cáo (hoặc nêu rõ thiếu coverage), provenance/label-flow được audit, CI V4.4 và sensitivity V4.3 có output, báo cáo/handoff/progress/amendments nhất quán.
- Không chạy thí nghiệm mới nếu chưa có câu hỏi nghiên cứu và preregistration riêng.



