# AMENDMENTS (chỉ thêm, không sửa mục cũ)
Ghi chú thủ tục: `03_preregistration.md` quy định ghi Amendments trong chính file đó, nhưng file này nằm trong danh sách đóng băng (hash). Để không phá hash, mọi amendment ghi ở file riêng này.

## A-2. Hoàn tất dev-stage và đóng băng V4.2
- Ngày: 2026-12-08.
- Dev-stage chính thức `ss:20261125:15` chạy trên máy người dùng sau khi xác nhận `set_seed` đã chuyển sang `nbcore`; V4.2 bổ sung alias runtime cho runner V4.1 frozen, không sửa V3 hay file V4.1 frozen.
- Sửa độ bền vận hành: analyzer dừng rõ khi không có/thiếu seed cell; runner trả mã lỗi khác 0 khi seed lỗi/mất; stale `.error.json` bị dọn khi đã có cell thành công. Thêm tests tương ứng.
- V4 test suite: 60/60 pass. `verify_frozen.py`: 14/14 V4.1 frozen nguyên nội dung (CRLF khác biệt được xác nhận là chỉ line ending).
- Dev-stage hoàn tất 15/15; kết quả khớp tham chiếu: true validation mean A/C/B_distinct/B_requery = 0.94211/0.94265/0.94325/0.94226; B_distinct−C = +0.00061 [−0.00051,+0.00162], B_requery−C = −0.00039 [−0.00162,+0.00069]; verification 7.33/8.00. Artifacts ở `v4_runs/v4_2/dev15_recheck_20261208/` và `_results/`.
- Config chuyển `1.0-draft` → `1.0-frozen`; confirmatory 75 seed dùng protocol đã chốt, không điều chỉnh dựa trên kết quả xác nhận.

## A-3. Sửa test gate sau khi đóng băng và ghi nhận run tạm bị ngắt
- Ngày: 2026-12-08.
- Khi chạy V4 tests sau khi config đã chuyển sang frozen, test `test_confirmatory_refused_on_draft_config` vẫn dùng config chính. Do đó test đã khởi chạy nhầm một confirmatory runner trong thư mục tạm; lần chạy bị ngắt ở seed 51/75. Thư mục tạm được test dọn; không phân tích hoặc sử dụng kết quả run đó.
- Sửa test để tạo config draft tạm riêng trước khi kiểm tra gate. Không thay đổi thuật toán, protocol, seed, endpoint hoặc config frozen. Cập nhật hash test trong `FROZEN_HASHES_V4_2.txt`.
- Run confirmatory chính thức sẽ bắt đầu lại từ đầu trong `v4_runs/v4_2/confirmatory/`; đây là bộ kết quả duy nhất được dùng. Sự cố test harness được ghi nhận để minh bạch; không thay đổi tham số dựa trên run tạm.

## A-1. Chạy lại lần chạy xác nhận V4.1 (thao tác, không phải thay đổi thiết kế)
- Ngày: trước 2026-11-23 (ngày chính xác do người dùng bổ sung).
- Nguyên nhân: khi thay thư mục `v4/` bằng bản mới, thư mục `v4/experiments/` và `v4/results/` bị xóa. Runner xác nhận và `analyze.py` được chạy lại một lần.
- Điều kiện: config `1.0-frozen` (sha256 `ef92ea2e…aeb4d`), 14 file đóng băng nguyên vẹn (`verify_frozen.py`: ALL IDENTICAL), cùng tfrecord (sha256 `4c39c393…5f4fd1`), cùng 75 seed, cùng môi trường (manifest).
- Tác động dự kiến: không có (kết quả là hàm tất định của seed, config và dữ liệu). CẦN KIỂM CHỨNG: so lần chạy lại với lần chạy đầu. Lần chạy đầu: `decision.json` sha256 `dc44a353a95705dfcc256ba1e954cd705de91a0411983421b8a9572afb7048f4`, `paired_stats.csv` sha256 `0cd5fcd4d8edb71f28dac6a69dd47cb900d5bde6aa7c47b8c7bcf02a2a816516`.
- Trạng thái kiểm chứng: **HOÀN TẤT (đã khớp)**. Sau khi chạy lại, người dùng đối chiếu bằng `Get-FileHash`: `decision.json` và `aggregated/paired_stats.csv` của lần chạy lại **trùng từng byte** với hai hash của lần chạy đầu ở trên. Bằng chứng bổ sung: các trung bình quan sát của oracle (`obs_selected_val`: 0,94651 / 0,94647 / 0,94284 / 0,94631 / 0,94484) trùng với `summary_by_arm.csv` của lần chạy đầu.
- Quy tắc từ nay: không thay cả thư mục `v4/`; ghi kết quả chạy ra ngoài thư mục chứa code hoặc sao lưu trước mỗi lần cập nhật.

## A-4. Diễn giải cờ prefix V4.3 dev
- Ngày: 2026-12-09.
- Runner `v4_1.run_branch` gắn cờ `best_gen20_differs_from_event_log` khi D1 chạy tiếp qua prefix 68 call: history generation 20 phản ánh nhánh dài hơn, còn V4.3 chọn và phân tích đúng 68 event đầu. Cờ xuất hiện ở 7/30 seed raw_d1.
- Verifier V4.3 chỉ chấp nhận đúng cờ này ở raw_d1, đồng thời kiểm tra riêng log 68 event, proposal-prefix count, common hash, budget verification và các hash trong manifest. Mọi cờ khác vẫn làm run fail. Cờ không tham gia quy tắc lựa chọn outcome, vốn dùng đúng prefix 68 event; tuy nhiên cờ được xác định từ trạng thái nhánh raw chạy dài và có thể tương quan với outcome prefix. P5 điều kiện hóa trên biến hậu prefix này nên chỉ là mô tả hậu kiểm, không phải sensitivity trung tính.
- Không đổi endpoint, budget, seed, operator hay dữ liệu; ghi nhận để minh bạch và không sửa V4.1 frozen runner.

## A-5. Tăng V4.3 confirmatory n theo feasibility dev
- Ngày: 2026-12-09; áp dụng trước freeze/confirmatory.
- Dev30: paired quality difference canonical_mut − raw_d1 = +0.000294, SD paired = 0.003456. Với non-inferiority margin −0.0005, one-sided 95% lower-bound rule, xấp xỉ normal và power 80%, cần n≈149; n=75 chỉ cho power≈0.512. Chọn n=180 để có đệm (power≈0.869 theo cùng xấp xỉ).
- Giữ nguyên comparator, operators, 68 search calls + 8 B_requery, endpoint, Holm family, CI, quality margin, config seed entropy 20261210. Chỉ tăng confirmatory sample size; seed set `ss:20261210:180` được đối chiếu với dev30 và registry V3/V4.1/V4.2, không trùng.
- Đổi config thành `1.1-draft`; phải chạy lại review/hash gate rồi mới freeze. Dev không được gộp vào confirmatory.


## A-6. Gate 0 post-hoc audits and dossier closeout
- Date: 2026-12-13.
- P1 corrected and verified the proposal-score row composition: 121,380 rows consist of 104,040 candidate rows plus 17,340 selected-call audit rows across 8,670 scored pools. Earlier incorrect P1 row-unit outputs are retained with an implementation note; canonical corrected outputs are `train_overlap.json/.csv`.
- P2 added post-hoc H-only, N union H, and ALL sensitivity tiers using the fixed scores and structural-only frozen cutoff. ALL reproduces Gate 0. H-only ranking coverage was inadequate; no GO rule or cutoff was changed.
- P3 read-only verification passed for artifact hashes and registered integrity checks. The scorer SHA recorded by the original manifest was not recovered from Git or stash. A replay using the current scorer completed all 255 streams; all D1 choices and proposal structure matched, score differences were at most 3.34e-16, and Gate 0 summaries/CIs matched exactly. Historical byte-level source provenance remains unverified.
- P4 computed supplementary architecture-bootstrap intervals for all 5 models x 2 feature sets x 2 tasks (B=2,000, seed 0), plus paired raw-minus-structural intervals using shared resamples. Point estimates match the frozen analysis within 1e-10; all intervals are finite. Outputs are in `v4_runs/v4_4/results/supplementary_bootstrap_ci*`.
- P5 excluded the same 16 prefix-flag seeds from `raw_d1` and `canonical_mut`, leaving 164 paired seeds. The sensitivity is post-hoc and does not replace the registered 180-seed result. Efficiency was -0.02908 [-0.03597, -0.02239] (Holm p=9.97e-12); quality was -0.000476 [-0.000892, -0.000049] (Holm p=0.0459), so efficiency improvement and quality non-inferiority were not established in this subset.
- No NAS-Bench queries were consumed; no model was refit; no cutoff, seed, or confirmatory result was changed. Gate 0 NO-GO remains.


## A-7 — Corrections and closeout bundle (2026-12-13)

- Clarified V4.2 effect sizes and the exploratory C_mean/C point-estimate ratio; the ~28% ratio is descriptive, not a causal decomposition.
- P5 reports both n=180 and n=164 contrasts. Because exclusion conditions on a raw-arm event after the 68-call prefix, the 164-pair p=0.0459 is descriptive and is not evidence that canonical_mut is harmful. The registered 180-pair analysis is unchanged.
- Clarified that D1 deduplicates by canonical hash before SAFI veto; SAFI is a predictor. Gate 0 recoverable-call share is after D1 selection/dedup. The 0.88 unique/call figure applies to the specific V4.1 D1 76-call condition only.
- Corrected V4.4 model comparison: raw wins classification AUC/AP for all five model families; regression is mixed; RF raw wins all four metrics.
- Qualified N union H vs ALL Spearman differences as descriptive across different cohorts/eligible pools, not a causal estimate of in-sample optimism.
- R0 remains optional and requires a separately frozen protocol before analysis. No new NAS-Bench calls or model refit were made.


## A-8 — Bundle review correction (2026-12-15)

- Supersedes the P5 interpretation in the earlier A-7 wording: the prefix flag is defined from the longer raw D1 branch by comparing generation-20 best-so-far with the 68-call prefix best. It is a post-prefix variable observed only in raw_d1. P5 conditions on this variable and is not a neutral sensitivity. The registered 180-pair analysis remains primary; p=0.0459 in the selected 164-pair subset is not evidence canonical_mut is harmful.
- Added a full 180-pair cell audit. Persisted V4.3 raw logs end at call 68, so post-prefix events are not independently reconstructible per seed without rerunning the longer branch.
- Added descriptive call-level Gate 0 diagnostics. These do not revise the frozen cutoff or NO-GO and are not evidence of causal GA improvement. A new pool-relative veto/ranking study requires separate preregistration.
- Recreated Vietnamese report files as UTF-8 and reran the V4 unit-test modules. No benchmark query, model refit, or confirmatory result change was made.
