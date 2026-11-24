# -*- coding: utf-8 -*-
"""Append complete NASBench-201 accuracy EDA to existing notebook; do not discard old cells."""
from pathlib import Path
import json,textwrap
root=Path(__file__).resolve().parent.parent
path=root/'eda.ipynb'
n=json.loads(path.read_text(encoding='utf-8'))
tag='NASBENCH201_FULL_EDA_20261123'
if n['metadata'].get('nb201_full_accuracy_extension')==tag:
 print('NB201 full EDA extension already appended')
 raise SystemExit(0)
def md(s):
 s=textwrap.dedent(s).strip()
 return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def cd(s):
 s=textwrap.dedent(s).strip()
 return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)}

# Historical sample section now carries a pointer to the full result.
for c in n['cells']:
    if c.get('cell_type')!='markdown':continue
    s=''.join(c.get('source',[]))
    if '## 15. Đọc NASBench-201' in s and 'HISTORICAL SAMPLE' not in s:
        s+='\\n\\nHISTORICAL SAMPLE: the first-100-architecture inspection below remains for reproducibility; the full-population analysis is now available in section 18.\\n'
        c['source']=s.splitlines(True)
    if '## 17. Nhận xét' in s and 'HISTORICAL STATUS' not in s:
        s+='\\n\\nHISTORICAL STATUS: full accuracy metrics have now been extracted and validated for all 15,625 architectures; see section 18.\\n'
        c['source']=s.splitlines(True)
for c in n['cells']:
    if c.get('cell_type')!='code':continue
    s=''.join(c.get('source',[]))
    if "'Mean Test Accuracy':'Chưa đo toàn bộ PTH; mẫu 100 đầu file'" in s:
        s=s.replace("'Mean Test Accuracy':'Chưa đo toàn bộ PTH; mẫu 100 đầu file'",
                    "'Mean Test Accuracy':'Nhiều dataset/split; xem bảng EDA full NASBench-201'")
        c['source']=s.splitlines(True)

n['cells'].extend([
 md("""
# 18. NASBench-201: EDA Accuracy toàn bộ 15.625 kiến trúc — NASBENCH201_FULL_EDA_20261123

Nguồn: checkpoint NAS-Bench-201-v1_1-096897.pth ở thư mục datas. Các metric cuối cùng của cấu hình huấn luyện HP12/HP200 đã được trích xuất bằng streaming pickle opcode, không cần torch.load toàn bộ checkpoint ~5 GB.

**Kiểm toán:** 15.625 kiến trúc, mỗi kiến trúc có 18 tổ hợp HP/dataset/split, tổng cộng 281.250 hàng; mỗi hàng là trung bình từ 1–3 trials có sẵn. Bản trích xuất đầy đủ được lưu tại eda_results/nb201_full_accuracy_by_arch.csv.

**Lưu ý giao thức:** HP=12 và HP=200 sử dụng cấu hình huấn luyện khác nhau; đừng diễn giải đây là hai checkpoint của cùng một quá trình training.
 """),
 cd("""
 from pathlib import Path
 import json
 import pandas as pd
 import numpy as np
 import runpy
 FULL_OUT=Path("eda_results")
 source=FULL_OUT/"nb201_full_accuracy_by_arch.csv"
 assert source.exists(), "Thiếu CSV full; cần chạy script _extract_nb201_full_accuracy.py trước"
 nb201_all=pd.read_csv(source,dtype={"hp":str})
 assert nb201_all.shape[0]==281250
 assert nb201_all.architecture_index.nunique()==15625
 assert (nb201_all.groupby('architecture_index').size()==18).all()
 assert not nb201_all.duplicated(['architecture_index','hp','dataset','split']).any()
 print('CHECK PASSED: 15,625 architectures x 18 combinations = 281,250 rows')
 print('Trial counts distribution:')
 print(nb201_all.n_trials.value_counts().sort_index().to_string())
 """),
 md("""
## 18.1. Full accuracy statistics theo dataset, budget, split

Phân bố accuracy được tính trên tất cả kiến trúc (mỗi kiến trúc có trọng số bằng nhau, dù số trials khác nhau). Chọn mô hình theo validation, không dùng test trong quá trình lựa chọn.

Các biểu đồ cho ba dataset hiển thị histogram Validation Accuracy ở HP12/HP200, scatter so sánh HP12/HP200 và độ biến thiên giữa trials. Các báo cáo, biểu đồ sẽ được lưu vào eda_results.
 """),
 cd("""
 # Chạy EDA hoàn chỉnh trên bảng CSV đã trích xuất. Không load lại checkpoint 5 GB.
 runpy.run_path(str(FULL_OUT/"_analyze_nb201_full.py"),run_name="__main__")
 """),
 md("""
## 18.2. Tóm tắt kết quả và thuật toán tìm kiếm

- CIFAR-10 validation: protocol cifar10-valid/x-valid; test cùng protocol = cifar10-valid/ori-test.
- CIFAR-100 & ImageNet16-120: validation = x-valid, test = x-test.
- Correlation giữa 12/200 chỉ cho biết độ nhất quán thứ hạng giữa hai giao thức; không có nghĩa huấn luyện 12 epoch rồi tiếp tục đến 200 trong cùng một run.
- Trial std chỉ có nghĩa khi n_trials >= 2. Các kiến trúc có một trial không thể ước tính độ lệch chuẩn giữa các seed.
- Các kiến trúc gần mức ngẫu nhiên (CIFAR-10 10%, CIFAR-100 1%, ImageNet16-120 ~0,83%) có thể làm phân bố accuracy lệch trái; không kết luận mọi kiến trúc này là lỗi training.
 """),
 cd("""
 summary201=pd.read_csv(FULL_OUT/"nb201_full_eda_summary.csv",dtype={'hp':str})
 corr201=pd.read_csv(FULL_OUT/"nb201_full_rank_correlations.csv")
 best201=pd.read_csv(FULL_OUT/"nb201_full_best_architectures.csv")
 keep_splits=((summary201.dataset=='cifar10-valid')&(summary201.split=='x-valid'))|\
             ((summary201.dataset=='cifar100')&(summary201.split=='x-valid'))|\
             ((summary201.dataset=='ImageNet16-120')&(summary201.split=='x-valid'))
 print('FULL VALIDATION accuracy summary (%), across 15,625 architectures:')
 print(summary201[keep_splits][['dataset','hp','mean','median','std','p05','p95','min','max']].round(3).to_string(index=False))
 print('\\nHP12 vs HP200 rank correlations:')
 print(corr201.round(4).to_string(index=False))
 print('\\nTop architecture by validation (HP200):')
 print(best201.groupby('dataset').head(1)[['dataset','architecture_index',
       'validation_accuracy_percent','test_accuracy_percent','n_trials']].round(3).to_string(index=False))
 """),
 md("""
## 18.3. Các file EDA đã xuất

- eda_results/nb201_full_accuracy_by_arch.csv — toàn bộ metric theo kiến trúc và trials được tổng hợp
- eda_results/nb201_full_eda_summary.csv — distribution full theo dataset/budget/split
- eda_results/nb201_full_rank_correlations.csv — Spearman / Pearson HP12 vs HP200
- eda_results/nb201_full_best_architectures.csv — top kiến trúc chọn theo validation
- eda_results/nb201_full_generalization.csv — validation-test gap cùng protocol
- eda_results/nb201_full_trials_distribution.csv — phân bố số trials
- eda_results/nb201_full_trial_variability.csv — độ ổn định giữa trials
- eda_results/nb201_full_chance_level.csv — tỷ lệ accuracy gần mức ngẫu nhiên
- eda_results/nb201_full_cross_dataset_spearman.csv — tương quan giữa các dataset
- eda_results/nb201_full_eda_report.md — báo cáo có bảng kết quả, lưu ý diễn giải
- eda_results/figures/nb201_*.png — biểu đồ histogram, scatter, trial variability

To run only the full NASBench-201 accuracy EDA from the project root after extraction, use the provided _analyze_nb201_full.py script with your project Python environment.
 """)
])
n['metadata']['nb201_full_accuracy_extension']=tag
path.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('Updated EDA notebook:',len(n['cells']),'cells')
