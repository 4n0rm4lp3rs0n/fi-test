# -*- coding: utf-8 -*-
"""Add NASBench-101 TFRecord and NASBench-201 checkpoint analyses to eda.ipynb."""
import json,textwrap
from pathlib import Path
root=Path(__file__).resolve().parent.parent
notebook_path=root/'eda.ipynb'
nb=json.loads(notebook_path.read_text(encoding='utf-8'))
if nb['metadata'].get('benchmark_extension')=='2026-11-23':
 print('Already extended'); raise SystemExit(0)
def md(t):
 s=textwrap.dedent(t).strip()
 return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def cd(t):
 s=textwrap.dedent(t).strip()
 return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)}
cells=[
md("""
# Bổ sung: so sánh NASBench-101 CSV, TFRecord only108 và NASBench-201

Phân biệt hai họ benchmark: CSV và only108 thuộc **NASBench-101**, còn file NASBench-201 định dạng **PyTorch .pth**, không phải TFRecord. Mọi kết quả đo được đều lấy từ các file tại thư mục datas. Đọc .pth theo phương pháp metadata và 100 kiến trúc đầu nhằm tránh nạp cả checkpoint 5 GB. Thống kê 100 kiến trúc đầu **không đại diện** cho cả tập.
"""),
cd("""
from pathlib import Path
import struct, json, base64, runpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path.cwd()
DATA=ROOT/'datas'
OUT=ROOT/'eda_results'
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
TF108=DATA/'nasbench_only108.tfrecord'
TFULL=DATA/'nasbench_full.tfrecord'
PTH201=DATA/'NAS-Bench-201-v1_1-096897.pth'
CSV101=ROOT/'nasbench101_flat_dataset.csv'
for p in (CSV101,TF108,TFULL,PTH201):
    assert p.is_file(), 'Missing file: {}'.format(p)
    print(p.name, '{:.1f} MiB'.format(p.stat().st_size/1024**2))
"""),
md("""
## 13. Đọc thử TFRecord của NASBench-101 (only108 và full)

Một bản ghi chứa JSON list gồm hash, epoch, adjacency, operations và một protobuf ModelMetrics ở dạng base64. Trình đọc bên dưới không cần khởi chạy TensorFlow. CRC trong TFRecord chưa được kiểm tra.
"""),
cd("""
from nasbench.lib import model_metrics_pb2
def peek_nas101_tfrecord(path):
    with Path(path).open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        f.read(4)
        value=f.read(n)
        f.read(4)
    hash_id,epoch,adj,ops,encoded=json.loads(value.decode('utf-8'))
    metrics=model_metrics_pb2.ModelMetrics.FromString(base64.b64decode(encoded))
    final=metrics.evaluation_data[-1]
    return dict(hash=hash_id,epochs=epoch,n_nodes=len(ops.split(',')),edges=adj.count('1'),
                operations=ops,parameters=metrics.trainable_parameters,
                validation_accuracy=final.validation_accuracy,test_accuracy=final.test_accuracy,
                training_seconds=final.training_time)
for p in (TF108,TFULL):
    print('\\n',p.name)
    print(pd.Series(peek_nas101_tfrecord(p)).to_string())
"""),
md("""
## 14. Phân tích toàn bộ file only108

Kết quả lấy từ toàn bộ các bản ghi và được lưu JSON; script sẽ chạy lại khi cache chưa tồn tại.
"""),
cd("""
def cached(filename,script):
    target=OUT/filename
    if not target.exists():
        runpy.run_path(str(OUT/script),run_name='__main__')
    return json.loads(target.read_text(encoding='utf-8'))
only108=cached('only108_inspection.json','_inspect_only108.py')
assert TF108.stat().st_size==only108['source_bytes']
print('Records:',only108['total_tfrecord_records'])
print('Unique architectures:',only108['unique_architectures'])
print('Epochs:',only108['epoch_counts'])
print('Trials/architecture:',only108['trial_counts_per_architecture'])
print('Full-file metrics:')
print(pd.DataFrame(only108['stats_full']).T[['count','mean','std','min','max']].round(5))
assert np.isclose(only108['stats_full']['test_accuracy']['mean'],
                   float(epoch_summary.loc[108,('test_accuracy','mean')]),atol=1e-10)
print('PASS: only108 Mean Test Accuracy matches CSV epoch 108 exactly')
"""),
cd("""
for name,figure_name,title in [
    ('node_counts_architectures','16_nb101_only108_nodes.png','NASBench-101: nodes / architecture'),
    ('edge_counts_architectures','17_nb101_only108_edges.png','NASBench-101: edges / architecture')
]:
    values=pd.Series({int(k):int(v) for k,v in only108[name].items()}).sort_index()
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(values.index.astype(str),values.values)
    ax.set(xlabel=name,ylabel='Number of architectures',title=title)
    plt.tight_layout()
    plt.savefig(FIG/figure_name,dpi=140,bbox_inches='tight')
    plt.show()
"""),
md("""
## 15. Đọc NASBench-201 trực tiếp từ file .pth

Thao tác trích xuất danh sách 15.625 kiến trúc và tần suất operation dùng pickle opcode, không gọi torch.load. Script khác giải mã scalar accuracy ở **100 kiến trúc đầu theo thứ tự file** cho nhiều dataset, budgets 12/200, split và epoch. Mẫu này không ngẫu nhiên và chỉ lấy một giá trị scalar cho mỗi tổ hợp; không được dùng để ước lượng độ chính xác trung bình của toàn bộ search space.
"""),
cd("""
nb201=cached('nb201_inspection.json','_probe_nb201_archs.py')
nb201_sample=cached('nb201_metric_sample.json','_sample_nb201_metrics.py')
assert PTH201.stat().st_size==nb201['file_bytes']
print('Architecture count (full metadata):',nb201['architecture_count'])
print('Unique architectures:',nb201['unique_architectures'])
print('Example architecture:',nb201['sample_architectures'][0])
print('Edge-operation frequencies:',nb201['operation_counts'])
sample201=pd.DataFrame(nb201_sample['records'])
print('Sample: first',nb201_sample['sample_unique_architectures'],'architectures,',len(sample201),'metrics')
print(sample201[['hp','dataset','split','epoch','accuracy_percent']].head(12).to_string(index=False))
"""),
cd("""
last201=sample201[((sample201.hp=='12')&(sample201.epoch==12))|
                   ((sample201.hp=='200')&(sample201.epoch==200))]
last201_summary=last201.groupby(['hp','dataset','split','epoch']).accuracy_percent.agg(
    ['count','mean','std','min','max']).round(3).reset_index()
print('Accuracy of first 100 NASBench-201 architectures (NOT representative):')
print(last201_summary.to_string(index=False))
last201_summary.to_csv(OUT/'nb201_first100_accuracy_sample.csv',index=False)
ops201=pd.Series(nb201['operation_counts']).sort_values(ascending=False)
fig,ax=plt.subplots(figsize=(8,4))
ax.bar(ops201.index,ops201.values)
ax.set(title='NASBench-201: operation frequency across all 15,625 cells',
       ylabel='Operations on edges',xlabel='Operation')
ax.tick_params(axis='x',labelrotation=18)
plt.tight_layout()
plt.savefig(FIG/'18_nb201_ops.png',dpi=140,bbox_inches='tight')
plt.show()
"""),
md("""
### Tùy chọn sử dụng API NASBench-201 đầy đủ

Chỉ đặt RUN_NB201_FULL_API=True nếu máy có đủ RAM để torch.load checkpoint khoảng 5 GB. Phần EDA mặc định vẫn chạy hoàn chỉnh nhờ việc đọc metadata và metric scalar trực tiếp từ pickle mà không tạo tensor.
"""),
cd("""
RUN_NB201_FULL_API=False
if RUN_NB201_FULL_API:
    from nb201.nas_201_api import NASBench201API
    api201=NASBench201API(str(PTH201),verbose=False)
    print('Loaded',len(api201),'architectures')
    for budget in ('12','200'):
        print(budget,api201.get_more_info(0,'cifar10-valid',hp=budget,is_random=False))
else:
    print('Skipped full torch.load; read all architecture strings and first 100 metric samples.')
"""),
md("""
## 16. So sánh 3 file dữ liệu

Cần nhớ **NASBench-101 CSV và TFRecord only108 là hai phiên bản dữ liệu của cùng một họ benchmark**. NASBench-201 là một benchmark khác với ba bộ ảnh, cách mã hóa đồ thị và số epoch khác. Không so sánh trực tiếp mean Test Accuracy từ các giao thức khác nhau.
"""),
cd("""
raw=pd.read_csv(OUT/'summary_full.csv')
csv_stats=dict(zip(raw.metric,raw.value))
comp=pd.DataFrame([
 {'Nguồn':CSV101.name,'Benchmark':'NASBench-101','Định dạng':'CSV',
  'Kiến trúc':int(csv_stats['full_unique_architectures']),
  'Bản ghi':str(int(csv_stats['full_records'])),'Epoch':'4 / 12 / 36 / 108',
  'Tập ảnh':'CIFAR-10','Search space':'<=7 node, <=9 cạnh, 3 ops',
  'Mean Test Accuracy':'{:.2f}% (gộp 4 mức epoch)'.format(100*csv_stats['full_mean_test_accuracy']),
  'Kích thước MiB':round(CSV101.stat().st_size/1024**2,1)},
 {'Nguồn':TF108.name,'Benchmark':'NASBench-101','Định dạng':'TFRecord + JSON + protobuf',
  'Kiến trúc':only108['unique_architectures'],
  'Bản ghi':str(only108['total_tfrecord_records']),'Epoch':'108',
  'Tập ảnh':'CIFAR-10','Search space':'<=7 node, <=9 cạnh, 3 ops',
  'Mean Test Accuracy':'{:.2f}% (108 epoch)'.format(100*only108['stats_full']['test_accuracy']['mean']),
  'Kích thước MiB':round(TF108.stat().st_size/1024**2,1)},
 {'Nguồn':PTH201.name,'Benchmark':'NASBench-201','Định dạng':'PyTorch legacy pickle .pth',
  'Kiến trúc':nb201['architecture_count'],'Bản ghi':'Không phải CSV row',
  'Epoch':'12 / 200','Tập ảnh':'CIFAR-10 / CIFAR-100 / ImageNet16-120',
  'Search space':'4 node, 6 cạnh, 5 ops',
  'Mean Test Accuracy':'Chưa đo toàn bộ PTH; mẫu 100 đầu file',
  'Kích thước MiB':round(PTH201.stat().st_size/1024**2,1)}
])
print(comp.to_string(index=False))
comp.to_csv(OUT/'benchmark_comparison.csv',index=False,encoding='utf-8-sig')
def to_markdown_table(frame):
    entries=[list(frame.columns)]+frame.astype(str).values.tolist()
    return '\\n'.join(['| '+' | '.join(entries[0])+' |',
                      '| '+' | '.join(['---']*len(entries[0]))+' |']+
                     ['| '+' | '.join(row)+' |' for row in entries[1:]])
report=('# So sánh ba file NASBench\\n\\n'+to_markdown_table(comp)+
 '\\n\\n## Đọc dữ liệu thực tế\\n\\n'
 '- NASBench-101 full CSV: tất cả bốn budget 4/12/36/108 epoch.\\n'
 '- NASBench-101 only108: 423.624 kiến trúc, đúng 3 trials/kiến trúc, mean Test Accuracy 89,68%. Cross-check với epoch108 CSV đã PASS.\\n'
 '- NASBench-201 PTH: có đủ 15.625 kiến trúc khác nhau, mỗi cell có 6 cạnh chọn từ 5 ops; 100 kiến trúc đầu file được trích xuất metric dưới dạng scalar.\\n'
 '- Mẫu accuracy 100 kiến trúc đầu file KHÔNG đại diện cho toàn bộ NASBench-201.\\n'
 '- Không xếp hạng trực tiếp NASBench-101 vs NASBench-201 theo mean accuracy vì khác search space/dataset/budget.\\n\\n'
 '## NASBench-201: mẫu accuracy 100 kiến trúc đầu file\\n\\n'+
 to_markdown_table(last201_summary)+'\\n')
(OUT/'benchmark_comparison.md').write_text(report,encoding='utf-8')
print('Saved',OUT/'benchmark_comparison.csv')
print('Saved',OUT/'benchmark_comparison.md')
"""),
md("""
## 17. Nhận xét

- **CSV NASBench-101** đầy đủ cả 4 budget, thích hợp rank-correlation và early stopping; kết quả gộp tất cả epoch không dùng để so kiến trúc.
- **only108 TFRecord** có cùng 423.624 kiến trúc với CSV nhưng chỉ giữ epoch 108, có adjacency thật và 3 trials; thích hợp đánh giá NAS tại ngân sách cuối, không đủ để phân tích tương quan thứ hạng giữa nhiều epoch.
- **NASBench-201** có không gian 5^6 = 15.625 cấu hình, đều trên 6 cạnh/5 phép toán (gồm none và skip_connect); hỗ trợ đánh giá multi-dataset và hai budget 12/200. Checkpoint có thể chứa thông tin chi tiết hơn, nhưng EDA accuracy toàn tập còn cần API/load dữ liệu đầy đủ.
- Các chỉ số budget của hai NAS benchmark khác nhau; nên so sánh phương pháp NAS trong từng benchmark theo regret, chi phí tìm kiếm, correlation và khả năng chuyển giao giữa dataset, không so test accuracy gộp trực tiếp.
""")
]
nb['cells'].extend(cells)
nb['metadata']['benchmark_extension']='2026-11-23'
notebook_path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print('Appended',len(cells),'cells; total',len(nb['cells']))
