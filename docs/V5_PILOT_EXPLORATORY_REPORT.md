# Báo cáo Pha 0 Exploratory Pilot V5 (`n = 20` Seeds)

> **⚠️ NHÃN KHOA HỌC BẮT BUỘC: `EXPLORATORY — 20 SEEDS (50001..50020)`**  
> Tài liệu này chỉ dùng để kiểm chứng đường ống, ước lượng độ lớn hiệu ứng và chọn cấu hình khóa cho Pha Preregistration (Stage 3). **Tuyệt đối không trích dẫn các số p-value hoặc xếp hạng ở đây như kết quả Confirmatory.**  
> **Phạm vi ngân sách Pilot:** Do tổng thời gian chạy thực tế ở ngân sách cơ sở `76 × E_high` là **`754,18 giây` (~12,6 phút > 2 phút)**, Pilot chỉ chạy mức cơ sở (`15.200e` trên NB201; `8.208e` trên NB101) và không chạy mức mở rộng `150 × E_high` (`30.000e` / `16.200e`) theo đúng hướng dẫn Stage 2.  
> **Nguồn dữ liệu thô:** [pilot_summary.json](file:///f:/vinh/vscs/fi/v5_runs/pilot_exploratory/pilot_summary.json), [pilot_manifest.json](file:///f:/vinh/vscs/fi/v5_runs/pilot_exploratory/pilot_manifest.json), [per_seed_metrics.csv](file:///f:/vinh/vscs/fi/v5_runs/pilot_exploratory/per_seed_metrics.csv).

---

## 1. Tóm tắt Kết quả Chính & Phán quyết Thẳng thắn tại Gate 1

1. **Multi-Fidelity tiến hóa (`V5-B` & `V5-C`) tạo bước nhảy rất mạnh trên cả 2 task NB201 (`12e → 200e`):**
   - Trên **`nb201_cifar100`** (`15.200e`), `v5b_interleaved` đạt `0,73217` (`+0,00662` vs `D1`, CI 95% `[+0,00178, +0,01175]`, `p = 0,0269`, Speedup `>= 2,73×` trên `tau_med` và `3,13×` trên `tau_q25/99%`), vượt `random_mf` tới `+0,00892` (`p = 0,00034`, Holm `p = 0,0010`). `v5c` đạt `0,73249` (`+0,00694` vs `D1`, `p = 0,0092`, Speedup `>= 4,05×`).
   - Trên **`nb201_imagenet16_120`** (`15.200e`), `v5b_interleaved` đạt `0,46328` (`+0,00554` vs `D1`, CI `[+0,00254, +0,00899]`, `p = 0,0040`, Holm `p = 0,0160`, Speedup `3,41×`), vượt `random_mf` `+0,00701` (`p = 0,00097`). `v5c` đạt `0,46319` (`+0,00545` vs `D1`, `p = 0,0011`, Speedup `3,83×`).
2. **Tách bạch đóng góp trong ma trận 2×2 — Phán quyết thẳng thắn về `V5-C`:**
   - **Trên NB201, `V5-C` KHÔNG vượt `V5-B` về `Final True Val`:** `v5c − v5b_interleaved` chỉ là `+0,00032` (`p = 1,0`, Holm `1,0`) trên `CIFAR-100` và `-0,00009` (`p = 0,978`, Holm `0,978`) trên `ImageNet16-120`, trong khi CPU tăng ~70× (`9,4–9,8s/seed` vs `0,13s/seed`). Lợi ích thêm duy nhất của `V5-C` trên NB201 là **tốc độ chạm mốc sớm** (`Speedup 3,83×–4,05×` vs `2,73×–3,41×` nhờ `f_low(struct)`).
   - **Nhưng trên NB101 (`36e → 108e`, `8.208e`), `V5-B` thuần THUA `D1`, còn `V5-C` LẬT NGƯỢC THẾ CỜ:** `v5b_interleaved` (`0,94184`) và `v5b_2stage` (`0,94180`) tụt `-0,00105..-0,00108` dưới `D1` (`0,94289`). Ngược lại, **`v5c` đạt `0,94342`** (`+0,00053` vs `D1`, thắng `13/20` seed; **`+0,00158` vs `v5b_interleaved`**, CI `[+0,00053, +0,00261]`, `p = 0,0082`, Holm `p = 0,0329`, thắng `15/20` seed!), `Test = 0,93708` (`+0,00090` vs `D1`), `Speedup 2,13×` trên `tau_q25` (`100%` hit vs `80%` `D1`) và `2,07×` theo **Equal Simulated Wall-Clock Time**.
3. **Về `V5-A` (`Online Surrogate` đơn độ trung thực):** `v5a_struct` vượt `D1` trên cả 2 task NB201 (`+0,00596` C100, `+0,00407` Img16) với `Online Pool Spearman` `0,515–0,554` (cao hơn hẳn `v5a_raw` `0,310–0,390`), nhưng chênh lệch `Final True Val` giữa `v5a_struct` và `v5a_raw` ở 76 call trên 20 seed chưa tách biệt (`+0,00097` C100, `-0,00072` Img16, `+0,00083` NB101).

---

## 2. Bảng Kết quả Ghép cặp Đầy đủ theo Từng Task (`n = 20`, Base Budget `76 × E_high`)

> Ghi chú cột cuối: **`Test True (Report-Only)`** (`ori-test` ở NB201/NB101; `x-test` của NB201 ghi chú ngay dưới bảng) chỉ được gắn hậu kiểm sau khi kết thúc hoàn toàn việc tìm kiếm. **`Speedup-to-Target`** tính nghiêm ngặt theo **incumbent đã xác nhận ở `E_high` (`confirmed_high`)** trên 3 mốc của `D1` (`tau_med`, `tau_q25`, `tau_99pct`).

### 2.1. Task 1: NB201 `CIFAR-100` (`12e → 200e`, `B_total = 15.200 epochs`)
*Mốc mục tiêu từ Pilot D1:* `tau_med = 0,73023`, `tau_q25 = 0,72183`, `tau_99pct = 0,72293`.

| Nhánh | Final True Val (Mean ± SD) | Δ vs D1 [95% CI] | Wilcoxon p | Anytime AUAC | Confirmed-High AUAC | Speedup `tau_med` (Hit%) | Speedup `tau_q25` (Hit%) | Unique (`L / H`) | Online Spearman (All / n20 / n40 / n80) | Prom Recall (`@10% / @20%`) | CPU / seed | Test True (Report-Only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `vanilla` | `0,71642 ± 0,01071` | `-0,00912 [-0,01442, -0,00359]` | `0,0032` | `0,69677` | `0,69677` | `N/A` (`10%`) | `N/A` (`40%`) | `0 / 31,5` | `—` | `—` | `0,002s` | `0,71577` |
| `d1` *(Baseline)* | `0,72555 ± 0,01024` | `0,00000` *(Ref)* | `—` | `0,70301` | `0,70301` | `1,00×` (`50%`) | `1,00×` (`75%`) | `0 / 76,0` | `—` | `—` | `0,019s` | `0,72534` |
| `random_mf` | `0,72321 ± 0,00660` | `-0,00234 [-0,00671, +0,00216]` | `0,3488` | `0,71926` | `0,49666` | `N/A` (`10%`) | `1,89×` (`65%`) | `380 / 53` | `—` | `0,565 / 0,418` | `0,008s` | `0,72362` |
| `v5a_raw` | `0,73054 ± 0,00698` | `+0,00499 [-0,00054, +0,01042]` | `0,1089` | `0,70479` | `0,70479` | `>=1,20×` (`70%`) | `1,22×` (`90%`) | `0 / 76,0` | `0,390` (`0,340/0,395/0,426`) | `—` | `1,183s` | `0,73054` |
| `v5a_struct` | `0,73151 ± 0,00548` | `+0,00596 [+0,00106, +0,01095]` | `0,0304` | `0,70662` | `0,70662` | `>=1,61×` (`75%`) | `1,14×` (`95%`) | `0 / 76,0` | `0,515` (`0,592/0,489/0,496`) | `—` | `1,120s` | `0,73044` |
| `v5b_2stage` | `0,73213 ± 0,00398` | `+0,00658 [+0,00163, +0,01181]` | `0,0483` | **`0,72913`** | `0,50273` | `>=3,04×` (`90%`) | `1,89×` (`100%`) | `380 / 53` | `—` | **`0,814 / 0,596`** | `0,121s` | **`0,73151`** |
| `v5b_interleaved` | `0,73217 ± 0,00339` | `+0,00662 [+0,00178, +0,01175]` | `0,0269` | `0,72461` | `0,71074` | `>=2,73×` (`90%`) | `3,13×` (`100%`) | `360 / 54` | `—` | `0,780 / 0,571` | `0,135s` | `0,73115` |
| `v5c` | **`0,73249 ± 0,00272`** | **`+0,00694 [+0,00241, +0,01148]`** | **`0,0092`** | `0,72605` | **`0,71219`** | **`>=4,05×`** (`90%`) | **`3,90×`** (`100%`) | `360 / 54` | `0,523` (`0,605/0,584/0,479/0,495`) | `0,807 / 0,578` | `9,776s` | `0,73124` |

*(Bổ sung NB201 `CIFAR-100`: `x-test` theo thứ tự bảng trên: `0,71511`, `0,72512`, `0,72403`, `0,73054`, `0,72937`, `0,73089`, `0,73013`, `0,72999`. Speedup `tau_99pct`: `v5b_2stage 1,89×`, `v5b_interleaved 3,13×`, `v5c 3,47×`. Tỉ lệ kích hoạt cổng CF ở `v5c`: `cf_active_frac = 0,290`.)*

### 2.2. Task 2: NB201 `ImageNet16-120` (`12e → 200e`, `B_total = 15.200 epochs`)
*Mốc mục tiêu từ Pilot D1:* `tau_med = 0,46025`, `tau_q25 = 0,45396`, `tau_99pct = 0,45565`.

| Nhánh | Final True Val (Mean ± SD) | Δ vs D1 [95% CI] | Wilcoxon p | Anytime AUAC | Confirmed-High AUAC | Speedup `tau_med` (Hit%) | Speedup `tau_q25` (Hit%) | Unique (`L / H`) | Online Spearman (All / n20 / n40 / n80) | Prom Recall (`@10% / @20%`) | CPU / seed | Test True (Report-Only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `vanilla` | `0,45008 ± 0,01460` | `-0,00766 [-0,01312, -0,00297]` | `0,0032` | `0,43683` | `0,43683` | `N/A` (`30%`) | `N/A` (`50%`) | `0 / 30,4` | `—` | `—` | `0,002s` | `0,45033` |
| `d1` *(Baseline)* | `0,45774 ± 0,00788` | `0,00000` *(Ref)* | `—` | `0,44061` | `0,44061` | `1,00×` (`60%`) | `1,00×` (`80%`) | `0 / 76,0` | `—` | `—` | `0,018s` | `0,45757` |
| `random_mf` | `0,45610 ± 0,00714` | `-0,00164 [-0,00617, +0,00322]` | `0,7012` | `0,45330` | `0,31345` | `N/A` (`45%`) | `1,51×` (`70%`) | `380 / 53` | `—` | `0,570 / 0,455` | `0,009s` | `0,45708` |
| `v5a_raw` | `0,46253 ± 0,00278` | `+0,00479 [+0,00131, +0,00858]` | `0,0296` | `0,44353` | `0,44353` | `1,32×` (`90%`) | `1,12×` (`100%`) | `0 / 76,0` | `0,374` (`0,327/0,366/0,431`) | `—` | `1,164s` | **`0,46394`** |
| `v5a_struct` | `0,46181 ± 0,00395` | `+0,00407 [+0,00073, +0,00805]` | `0,0441` | `0,44404` | `0,44404` | `1,48×` (`85%`) | `1,33×` (`95%`) | `0 / 76,0` | `0,554` (`0,591/0,538/0,551`) | `—` | `1,102s` | `0,46260` |
| `v5b_2stage` | `0,46311 ± 0,00197` | `+0,00537 [+0,00235, +0,00884]` | `0,0053` | **`0,46053`** | `0,31836` | `2,54×` (`95%`) | `1,51×` (`100%`) | `380 / 53` | `—` | **`0,744 / 0,570`** | `0,117s` | `0,46341` |
| `v5b_interleaved` | **`0,46328 ± 0,00217`** | **`+0,00554 [+0,00254, +0,00899]`** | `0,0040` | `0,45664` | `0,44823` | `3,41×` (`95%`) | `3,56×` (`100%`) | `360 / 54` | `—` | `0,694 / 0,534` | `0,133s` | `0,46297` |
| `v5c` | `0,46319 ± 0,00272` | `+0,00545 [+0,00261, +0,00883]` | **`0,0011`** | `0,45778` | **`0,44936`** | **`3,83×`** (`100%`) | **`3,91×`** (`100%`) | `360 / 54` | `0,523` (`0,598/0,568/0,482/0,499`) | `0,625 / 0,492` | `9,415s` | `0,46351` |

*(Bổ sung NB201 `ImageNet16-120`: `x-test` theo thứ tự bảng trên: `0,45059`, `0,45741`, `0,45806`, `0,46534`, `0,46339`, `0,46371`, `0,46267`, `0,46384`. Speedup `tau_99pct`: `v5b_2stage 1,53×`, `v5b_interleaved 3,61×`, `v5c 3,44×`. `cf_active_frac = 0,158`.)*

### 2.3. Task 3: NB101 `CIFAR-10` (`36e → 108e`, `B_total = 8.208 epochs`)
*Mốc mục tiêu từ Pilot D1:* `tau_med = 0,94396`, `tau_q25 = 0,94109`, `tau_99pct = 0,93452`.

| Nhánh | Final True Val (Mean ± SD) | Δ vs D1 [95% CI] | Wilcoxon p | Anytime AUAC | Confirmed-High AUAC | Speedup `tau_med` (Hit%) | Speedup `tau_q25` (Hit%) | Unique (`L / H`) | Online Spearman (All / n20 / n40 / n80) | Prom Recall (`@10% / @20%`) | CPU / seed | Test True (Report-Only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `vanilla` | `0,94067 ± 0,00257` | `-0,00221 [-0,00385, -0,00064]` | `0,0240` | `0,92486` | `0,92486` | `N/A` (`20%`) | `0,74×` (`60%`) | `0 / 42,0` | `—` | `—` | `0,106s` | `0,93466` |
| `d1` *(Baseline)* | `0,94289 ± 0,00185` | `0,00000` *(Ref)* | `—` | `0,92518` | `0,92518` | `1,00×` (`50%`) | `1,00×` (`80%`) | `0 / 76,0` | `—` | `—` | `0,936s` | `0,93618` |
| `random_mf` | `0,94070 ± 0,00270` | `-0,00218 [-0,00368, -0,00065]` | `0,0107` | `0,93441` | `0,45789` | `N/A` (`20%`) | `N/A` (`45%`) | `114 / 38` | `—` | `0,983 / 0,952` | `0,004s` | `0,93464` |
| `v5a_raw` | `0,94236 ± 0,00204` | `-0,00052 [-0,00177, +0,00065]` | `0,6226` | `0,92535` | `0,92535` | `N/A` (`40%`) | `1,03×` (`90%`) | `0 / 76,0` | `0,310` (`0,272/0,322/0,319`) | `—` | `2,082s` | `0,93614` |
| `v5a_struct` | `0,94319 ± 0,00249` | `+0,00030 [-0,00107, +0,00172]` | `0,8288` | `0,92610` | `0,92610` | **`>=1,23×`** (`70%`) | `1,47×` (`80%`) | `0 / 76,0` | `0,542` (`0,491/0,547/0,578`) | `—` | `1,978s` | `0,93608` |
| `v5b_2stage` | `0,94180 ± 0,00216` | `-0,00108 [-0,00243, +0,00022]` | `0,1232` | `0,93545` | `0,45846` | `N/A` (`25%`) | `0,95×` (`70%`) | `114 / 38` | `—` | `0,816 / 0,779` | `1,208s` | `0,93547` |
| `v5b_interleaved` | `0,94184 ± 0,00214` | `-0,00105 [-0,00242, +0,00024]` | `0,1336` | `0,93489` | `0,88625` | `N/A` (`25%`) | `1,92×` (`70%`) | `112 / 38` | `—` | `0,790 / 0,737` | `1,197s` | `0,93543` |
| `v5c` | **`0,94342 ± 0,00143`** | **`+0,00053 [-0,00055, +0,00161]`** | `0,2611` | **`0,93622`** | `0,88758` | `N/A` (`50%`, `1,15× mean`) | **`2,13×`** (`100%`) | `112 / 38` | `0,617` (`0,662/0,568/0,556`) | `0,633 / 0,596` | `4,859s` | **`0,93708`** |

*(Ghi chú NB101: Speedup `tau_99pct`: `v5b_interleaved 1,44×`, `v5c 1,44×`, `v5b_2stage 0,31×` do đợi Stage 2. `cf_active_frac = 0,194`.)*

---

## 3. Phân rã Ma trận Ablation 2×2 & So sánh Equal Simulated Wall-Clock Time

### 3.1. Ma trận Ablation 2×2 (Họ Holm-Bonferroni `m = 4`, Interleaved) & Ablation Phụ

| Task | `V5-A(struct) − D1` | `V5-B(interl.) − D1` | `V5-C − V5-B(interl.)` | `V5-C − V5-A(struct)` | `V5-A(struct) − V5-A(raw)` | `V5-B(2Stage) − Random-MF` |
|---|---|---|---|---|---|---|
| `nb201_cifar100` | `+0,00596` (`p=0,030`, `holm=0,107`) | **`+0,00662`** (`p=0,027`, `holm=0,107`) | `+0,00032` (`p=1,0`, `holm=1,0`) | `+0,00098` (`p=0,970`, `holm=1,0`) | `+0,00097` (`p=0,715`) | **`+0,00892`** (`p=0,0003`, `holm=0,001`) |
| `nb201_imagenet16_120` | `+0,00407` (`p=0,044`, `holm=0,132`) | **`+0,00554`** (`p=0,004`, `holm=0,016`) | `-0,00009` (`p=0,978`, `holm=0,978`) | `+0,00138` (`p=0,284`, `holm=0,568`) | `-0,00072` (`p=0,832`) | **`+0,00701`** (`p=0,001`, `holm=0,003`) |
| `nb101_cifar10` | `+0,00030` (`p=0,829`, `holm=1,0`) | `-0,00105` (`p=0,134`, `holm=0,401`) | **`+0,00158`** (`p=0,008`, **`holm=0,033`**) | `+0,00023` (`p=0,651`, `holm=1,0`) | `+0,00083` (`p=0,396`) | `+0,00110` (`p=0,133`) |

### 3.2. Equal Simulated Wall-Clock Time trên NB101 (`B_time_total = 149.156,6 giây` = Trung vị D1 76 calls)

| Nhánh (NB101 Wall-Clock) | Final True Val (Time) | AUAC (Time) | Confirmed-High AUAC (Time) | Speedup `tau_med` (Hit%) | Speedup `tau_q25` (Hit%) | Speedup `tau_99pct` |
|---|---:|---:|---:|---:|---:|---:|
| `d1` *(Baseline)* | `0,94270` | `0,92565` | `0,92565` | `1,00×` (`50%`) | `1,00×` (`75%`) | `1,00×` |
| `v5a_struct` | `0,94299` | `0,92633` | `0,92633` | **`1,02×`** (`55%`) | `1,54×` (`75%`) | `1,00×` |
| `v5b_interleaved` | `0,94184` | `0,93484` | `0,88532` | `N/A` (`20%`) | `1,69×` (`70%`) | `1,34×` |
| `v5c` | **`0,94315`** | **`0,93612`** | `0,88660` | `N/A` (`45%`, `1,10× mean`) | **`2,07×`** (`100%`) | `1,34×` |

- Kết quả theo trục thời gian GPU thật (`training_time` từ `nasbench_full.tfrecord`) **khớp hoàn toàn** với trục Equal-Epoch: `v5c` vẫn giữ ngôi đầu (`0,94315`) và đạt Speedup `2,07×` ở mốc `tau_q25` với `100%` seed chạm đích.

---

## 4. Phân tích Cơ chế & Đề xuất Stage 3 Preregistration

1. **Vì sao `V5-B` thắng lớn trên NB201 nhưng thua nhẹ trên NB101, và vì sao `V5-C` bù được đúng điểm yếu đó?**
   - Ở NB201 (`16,7×` rẻ hơn), `30%` ngân sách cho `360–380` mẫu `12e` + `53–54` mẫu `200e`: đủ rộng để `V5-B` tìm thấy vùng `0,732+` / `0,463+` sát trần toàn không gian (`0,7349` / `0,4673`). Do trần rất gần, `V5-C` không còn nhiều dư địa tăng thêm `Final True Val` so với `V5-B`, nhưng **`f_low(struct)` giúp đẩy tốc độ chạm đỉnh sớm hơn rõ rệt (`3,83×–4,05×`)**.
   - Ở NB101 (`3×` rẻ hơn), `50%` ngân sách chỉ đổi được `112` mẫu `36e` và giảm `108e` từ `76` xuống `38` mẫu. Khi chỉ tiến hóa thuần bằng `val_36e` (`v5b`), tỉ lệ bỏ sót hoặc nhiễu ở `36e` (`trial_sd = 0,0190`) làm tụt `-0,00105` so với `76` call `108e` của `D1`. Khi thêm **`f_low(struct)` + `CF`** trong `v5c`, surrogate cấu trúc định hướng `112` lần thử `36e` hiệu quả hơn hẳn (`online_pool_spearman = 0,617`) và giúp `v5c` vượt `v5b_interleaved` **`+0,00158` (Holm `p = 0,0329`)**, đạt `0,94342`.
2. **Đề xuất Khóa Stage 3 (Preregistration, `n = 180` seeds mới `20265001..20265180`):**
   - Tách rời hoàn toàn seed Confirmatory `20265001..20265180` (0 trùng với Pilot `50001..50020`).
   - Khóa trước 3 giá trị `tau` cho mỗi task đúng bằng kết quả Pilot `D1` ở Mục 2, khóa mã nguồn & hash cấu hình, và trích xuất checkpointed `nb201_train_times` từ `.pth` (~22 phút, 1 lần duy nhất) để báo cáo **Equal Simulated Wall-Clock Time** cho **cả NB201 lẫn NB101** trong Confirmatory.
   - Ước tính thời gian chạy Confirmatory `n = 180` (cấu hình 8 nhánh đầy đủ): `~180 / 20 × 12,6 phút ≈ 113 phút` (hoặc rút còn **~45–60 phút** nếu tỉa bớt nhánh thừa sau khi chốt tại Gate 1).

---

## 5. Câu hỏi Quyết định cho Người dùng tại Decision Gate 1 🛑

**Trạng thái hiện tại: ĐÃ DỪNG TẠI DECISION GATE 1.** Trước khi mở Stage 3 (Preregistration) và Stage 4 (`n = 180` Confirmatory), xin người dùng chốt 4 quyết định sau:

1. **Chốt cấu hình nhánh cho Confirmatory (Ma trận 2×2 đầy đủ vs Tỉa gọn):**
   - *Phương án A (Khuyến nghị):* Giữ nguyên ma trận 2×2 (`d1`, `v5a_struct`, `v5b_interleaved`, `v5c`) — có thể bỏ `v5b_2stage` (vì `v5b_interleaved` ngang bằng chất lượng cuối và vượt hẳn trên `confirmed_high_auac` + `Speedup`) và giữ `v5a_raw` / `random_mf` làm đối chứng cơ chế (~6 nhánh, ~70 phút cho 180 seed).
   - *Phương án B:* Chỉ chọn 1 nhánh đơn giản theo từng họ benchmark (`v5b_interleaved` cho NB201; `v5a_struct` + `v5c` cho NB101).
2. **Có bổ sung thử nghiệm nhánh đơn giản `v5b_struct_low` (chỉ dùng `f_low(struct)` trên `v5b_interleaved`, tắt tầng Cross-Fidelity `f_high`) không?**
   - Trong Pilot, `cf_active_frac` của `v5c` chỉ bật ở `15,8%–29,0%` số bước nâng cấp, gợi ý phần lớn lợi ích của `v5c` (cả Speedup trên NB201 lẫn phục hồi chất lượng trên NB101) có thể đến chủ yếu từ `f_low(struct)`. Thêm nhánh này vào Stage 3 giúp tách rõ `f_low(struct)` vs `CF f_high`? *(Mặc định khuyến nghị: Có, thay thế `v5b_2stage` nếu muốn giữ nguyên số nhánh.)*
3. **Ngân sách Confirmatory trên `n = 180`:**
   - Giữ mức cơ sở `76 × E_high` (`15.200e` NB201, `8.208e` NB101) hay chạy thêm mức mở rộng `150 × E_high` trên ít nhất 1 task? *(Mặc định khuyến nghị: Khóa `76 × E_high` làm primary confirmatory để giữ tổng thời gian ~60–75 phút; cân nhắc `150 × E_high` như secondary nếu cần.)*
4. **Trích xuất `nb201_train_times` từ `.pth` (~22 phút streaming) ở Stage 3:**
   - Đồng ý chạy 1 lần trong Stage 3 để Confirmatory có đủ cả Equal-Epoch lẫn Equal Simulated Wall-Clock Time cho cả NB201 và NB101? *(Mặc định khuyến nghị: Đồng ý.)*
