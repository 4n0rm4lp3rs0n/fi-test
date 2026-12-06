# PROGRESS (cập nhật 2026-11-20)

## Trạng thái
| Phase | Trạng thái |
|---|---|
| 0 Audit V3 | XONG (`reports/01`, `02`) |
| 1 Preregistration V4.1 | **FROZEN 2026-11-19** (`reports/03`, `04`, `configs/v4_1.yaml`) |
| 2 V4.1 chạy xác nhận | **XONG**: 225/225 cell (75 seed x 3 nhánh), 0 lỗi, 0 integrity flag |
| 2 V4.1 báo cáo | `reports/v4_1_report.md` (viết từ decision.json, paired_stats.csv, summary_by_arm.csv, per_seed.csv, 4 hình) |
| V4.1 oracle (report-only) | XONG 2026-11-23 (375 cell); tóm tắt ở `v4_1_report.md` mục 10 |
| V4.2 | Quyết định D1-D6 đã chốt; `06_v4_2_preregistration.md` + `configs/v4_2.yaml` (DRAFT); code `src/v4_2/{runner,analyze,verify,outcomes}.py`, `src/common/selection.py`, tests: 56 test pass (có repo); dev-stage 15 seed chạy trong sandbox; CHỜ người dùng chạy dev-stage trên máy thật và so với số tham chiếu (06, mục 9) rồi mới đóng băng |
| V4.3 / V4.4 | chưa bắt đầu |

## Kết quả chính V4.1 (xác nhận, n=75)
- H-C1 (76 unique): D1 - Cached = -0.00004, CI [-0.00057, +0.00049], Holm p 0.94 -> equivalent (biên +/-0.001).
- H-C2 (76 calls): D1 - Cached = +0.00347, CI [+0.00282, +0.00409], Holm p 3.7e-11 -> D1_better.
- Lưu ý A20: Condition 1 không đồng bộ số generation/proposal (Cached ~219 gen, D1 ~23).

## Nguồn gốc
- Manifest xác nhận đã đối chiếu: config_sha256 = hash đóng băng, 75 seed, trần, records_sha256, môi trường khớp. 14 file đóng băng nguyên vẹn.
- Lần chạy xác nhận đã chạy lại 1 lần (xóa nhầm thư mục kết quả); xem `reports/AMENDMENTS.md` A-1. Đã đối chiếu: `decision.json` và `paired_stats.csv` của lần 2 trùng từng byte với lần 1.

## Đóng băng V4.1 (2026-11-19)
Config: `version: 1.0-frozen`, n = 75 (`ss:20261116:75`), trần cached_vanilla 3000 generation / 12000 proposal, D1 100 generation, mục tiêu 76 unique mới, tfrecord `nasbench_only108` sha256 `4c39c393...5f4fd1`.
Các file dưới đây KHÔNG được sửa. Bản gốc của bảng này nằm ở `checkpoints/FROZEN_HASHES.txt`; kiểm tra bằng `python v4/tools/verify_frozen.py`.

| File | sha256 |
|---|---|
| `configs/v4_1.yaml` | `ef92ea2e85773b1c8d21b010cf28db9b814d40bec07d7ada6d64ce319a2aeb4d` |
| `reports/03_preregistration.md` | `27352e2767dc7ce4b97d44aef339e27e568b624f51614dde7e496492579b582b` |
| `reports/04_protocol_ambiguities.md` | `5d2a80d0cd931f1eee49c5ce11b5f22133d5d2941d4e4c173e69f53bf7f2e29b` |
| `reports/01_v3_audit.md` | `2c34f373eda68b767de5dc9a222ba346b492613be794aa42b7e28761076f626e` |
| `reports/02_codebase_map.md` | `f4e3861d3c5646f32ad4a0a2ebba349c0d5c300cffd883e463328c7e361b9143` |
| `src/v4_1/runner.py` | `9c8a2127f358a49c6c9ac4a0351649f17c3e284fe199c5792385d1174dc1f2a8` |
| `src/v4_1/analyze.py` | `377b5d216ea7408176a75ca299bf065e4c9f631e51f2b79f04cf591622ef6cdd` |
| `src/common/canon.py` | `9ad413dd1189465b658e4bfd3a6bd4b08c0c368710e752a0adccbf1830b33771` |
| `src/common/jsonl.py` | `ce010163a8e05cd088e124f00fc8208a96848adb9bb42dfe6c2b8877ddbae390` |
| `src/common/metrics.py` | `5878e8a02e8e69ff47f326c9cc7da405caedcae8d44a42bd4cab6015601681e9` |
| `src/common/proposals.py` | `603dad34f6aa719e56ac98cacd64b5a741fffe2c509aa324768b4c230b75d21f` |
| `src/common/protocol.py` | `e69cd7df6b2f2dab688e446257845ec2e3d3addfbb5fb598fee6fed1369b2227` |
| `src/common/stats.py` | `c510d7c83a4730c31dca9c7cddef94dd520548515dee6fa2d55a8bea4476babc` |
| `src/common/tracking.py` | `5b9a048886025f56d4da46fe5dd274ed52d310f3ee2281ac01a5391167d743d9` |

## Quy tắc
- Không sửa file đóng băng; không thêm/bớt seed; lỗi hạ tầng chỉ chạy lại một lần cùng cấu hình; mọi bất thường ghi vào Amendments (03).
- File mới của V4 chỉ được THÊM; giao hàng mới không được ghi đè file đóng băng (xem `CHANGES.md`).
