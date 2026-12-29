# BÁO CÁO TỔNG HỢP THỰC NGHIỆM ĐỐI CHỨNG THỐNG NHẤT V1 → V5 (302 SEEDS)

> **Khung công bằng thống nhất:** `pop_size = 10` (Aging FIFO), `n_init = 10` (chung `init_common` trên mọi nhánh), `tournament_size = 3`, `mutation_rate = 0,05`, CRN tất định theo `sha256`, ngân sách `76 × E_high` (`NB201: 15.200e`; `NB101: 8.208e`) + cắt trục **Equal Simulated Wall-Clock Time**. `test_accuracy` tuyệt đối **report-only**.
> **Trạng thái kiểm toán độc lập:** `PASS` (`5430` runs, `0` vượt ngân sách = `0`, `0` lệch `init_hashes` = `0`, Bit-exact replay = `True`, Khóa Preregistration V5 = `PASS` `21/21` file).

## 1. Bảng Chú thích Giải thích Đầy đủ Mọi Độ đo

| Độ đo | Dùng để đo cái gì? | Thể hiện điều gì? |
|---|---|---|
| Final Observed Val (`val_obs`) | Điểm chính xác mà thuật toán nhìn thấy ở lần chạy thử của mạng được chọn làm nhà vô địch. | Con số duy nhất thuật toán biết lúc tìm kiếm; đôi khi hơi 'ảo' nếu gặp may ở 1 lần train. |
| Val Trials (`val_trials_high`) & Final True Val (`val_true`) | Điểm của tất cả các lần train lặp lại (1–3 lần) và điểm trung bình thật của mạng thắng cuộc trong dữ liệu gốc. | Thước đo chất lượng thật công bằng nhất (đã gạt bỏ may rủi) — **càng cao càng tốt**. |
| Winner's Curse Gap (`val_obs - val_true`) | Độ chênh giữa điểm thuật toán tưởng là cao (`val_obs`) trừ đi điểm thật (`val_true`). | Số dương lớn nghĩa là thuật toán bị đánh lừa bởi nhiễu may mắn; **càng gần 0 càng đáng tin** (V4 giúp giảm độ ảo này). |
| Test Accuracy (Report-Only: `ori-test`, `x-test`, Cross-Dataset) | Điểm thi thật trên tập kiểm thử giấu kín hoàn toàn lúc tìm kiếm (kèm thử chéo sang cả 3 bộ ảnh CIFAR-10 / CIFAR-100 / ImageNet16-120 trên NB201). | Kiểm tra xem mạng tìm được có giỏi thật khi ra thực tế và có đa năng xuyên bộ dữ liệu không — **càng cao càng tốt**. |
| Regret (`global_max - val_true`) & Top Percentile (`rank / N`) | Mạng thắng cuộc còn thua mạng giỏi nhất toàn vũ trụ bao nhiêu điểm và đứng trong Top mấy %. | Giúp nhìn nhanh xem mạng tìm được đã sát đỉnh tuyệt đối đến đâu — **càng nhỏ càng tốt** (`Regret = 0` là trúng mạng số 1). |
| Found At (`found_at_cum_epochs`, `step`, `high#`) | Tổng số epoch đã tiêu tốn (và bước thứ mấy) cho đến lúc bắt gặp mạng thắng cuộc lần đầu tiên. | Đo độ nhanh nhạy khi tìm lời giải tốt nhất — **càng nhỏ nghĩa là tìm ra càng sớm**. |
| AUAC & Confirmed-High AUAC | Điểm chất lượng trung bình suốt cả quá trình tìm kiếm từ đầu đến cuối (bản Confirmed-High chỉ tính sau khi mạng đã được kiểm chứng ở mức epoch đầy đủ). | Thưởng cho thuật toán tìm ra mạng giỏi từ sớm chứ không chỉ ăn may ở bước cuối — **càng cao càng tốt**. |
| Speedup-to-Target (`tau_med / tau_q25 / tau_99pct`) + `Hit%` | Nhanh gấp mấy lần so với Baseline để chạm tới cùng một mức điểm mục tiêu (kèm `% Hit`: tỷ lệ số lượt chạy chạm được đích). | **Lớn hơn 1,0× là nhanh hơn** (ví dụ `3×` nghĩa là chỉ tốn 1/3 ngân sách để đạt cùng chất lượng). |
| Unique Explored (`U_L / U_H`) & Duplicate Rate (`Dup%`) | Số mạng khác nhau đã thử ở mức ngắn / đầy đủ và tỷ lệ thử lặp lại mạng cũ. | `Dup%` cao (Vanilla, V1, V2) là lãng phí ngân sách vì thử lặp lại mạng cũ; `Dup% = 0%` (V3, V5) nghĩa là mỗi lần thử đều khám phá mạng mới. |
| Online Surrogate Spearman (`rho`) | Độ khớp về thứ hạng (từ -1 đến +1) giữa điểm mà mô hình dự đoán nội bộ chấm cho các ứng viên so với điểm thật của chúng. | **Càng gần +1 thì mô hình dự đoán càng tinh mắt** (biết ưu tiên mạng giỏi). Các nhánh không dùng mô hình dự đoán (`Vanilla`, `V3`, `V4`) ghi `N/A — không dùng surrogate`. |
| Paired Bootstrap 95% CI (`20.000` resamples) | Khoảng ước lượng 95% cho mức hơn/thua trung bình (`A - B`) khi so 2 thuật toán trên đúng cùng các lượt chạy. | Nếu **cả hai đầu khoảng `[thấp, cao]` đều > 0**, A chắc chắn hơn B một cách ổn định chứ không do ăn may vài lượt. |
| Wilcoxon Signed-Rank p-value | Phép kiểm tra xem mức hơn/thua giữa A và B có phải chỉ do ngẫu nhiên tình cờ hay không. | **p càng nhỏ càng chắc chắn** (`p < 0,05` là có ý nghĩa; `p < 0,01` là rất vững chắc). |
| Holm-Bonferroni Adjusted p (`holm_p`) | Giá trị `p` sau khi siết chặt tiêu chuẩn hơn vì ta so sánh nhiều cặp cùng lúc (Họ 1: 5 cặp vs Vanilla; Họ 2: 3 cặp V3/V4/V5). | Cửa ải thống kê khắt khe cuối cùng để tránh kết luận nhầm do so quá nhiều cặp — **`holm_p < 0,05` / `< 0,01`** mới chốt thắng thuyết phục. |
| Equal-Epoch vs Equal Simulated Wall-Clock Time (`CPU s` & `GPU h`) | So sánh khi dừng ở cùng số epoch vs dừng ở cùng số giờ chạy GPU, đồng thời tách riêng thời gian chạy code trên máy (`CPU s`) và giờ huấn luyện (`GPU h`). | Đảm bảo thuật toán thắng thật sự tiết kiệm giờ GPU chứ không chọn toàn mạng nặng chạy lâu. |

## 2. Phần "Bề ngoài" — 1 Seed Độc lập (`seed_external = 418700296`, NB201)

*Ghi chú:* Trong cột `Val Trials (200e)`, giá trị đánh dấu **in đậm có dấu `★`** là trial mà thuật toán thực tế quan sát được (`val_obs`). Cột `Cross-Dataset ori-test` gắn hậu kiểm report-only để kiểm tra độ tổng quát sang cả `CIFAR-10`, `CIFAR-100` và `ImageNet16-120`.

### 2.1. NAS-Bench-201 CIFAR-100 (12e → 200e, 15.200e) (Global Max = `0.73493`, `n_archs = 15625`)

| Nhánh | `idx` & Mã Genome thắng cuộc | `val_obs` | `val_trials_200e` (`n`, `sd`) | `val_true` (Mean) | `test ori` / `x-test` | Cross-Dataset `ori-test` (C10 / C100 / IN16) | Regret & Rank (Top%) | Tìm thấy tại (`cum_epochs`, `step`, `high#`) | Tài nguyên (`epochs`, `U_L/U_H`, `CPU s`, `GPU h`) |
|---|---|---:|---|---:|---|---|---|---|---|
| **Vanilla (Baseline)** | `#2700` `\|nor_conv_1x1~0\|+\|avg_pool_3x3~0\|nor_conv_3x3~1\|+\|nor_conv_3x3~0\|skip_connect~1\|nor_conv_3x3~2\|` | 0.71000 | [0.70060, 0.68700, **0.71000★**] (`n=3`, `sd=0.01156`) | **0.69920** | 0.69957 / 0.69993 | 0.9306 / 0.6996 / 0.4463 | `0.03573` (`#805`, Top `5.152%`) | `14200e` (step `71`, high `#71`) | `15200e` · `U=0/35` · `CPU 0.00s` · `GPU 85.90h` |
| **V1 (Guided gốc)** | `#6676` `\|nor_conv_3x3~0\|+\|nor_conv_1x1~0\|nor_conv_3x3~1\|+\|nor_conv_1x1~0\|avg_pool_3x3~1\|nor_conv_3x3~2\|` | 0.70960 | [**0.70960★**, 0.70060, 0.69440] (`n=3`, `sd=0.00764`) | **0.70153** | 0.70503 / 0.70853 | 0.9358 / 0.7050 / 0.4566 | `0.03340` (`#607`, Top `3.885%`) | `15000e` (step `75`, high `#75`) | `15200e` · `U=0/37` · `CPU 4.26s` · `GPU 94.54h` |
| **V2 (v2_screen_adapt)** | `#10460` `\|nor_conv_3x3~0\|+\|nor_conv_3x3~0\|nor_conv_1x1~1\|+\|nor_conv_1x1~0\|skip_connect~1\|avg_pool_3x3~2\|` | 0.69640 | [**0.69640★**] (`n=1`, `sd=0.00000`) | **0.69640** | 0.69390 / 0.69140 | 0.9295 / 0.6939 / 0.4320 | `0.03853` (`#1109`, Top `7.098%`) | `1800e` (step `9`, high `#9`) | `15200e` · `U=0/30` · `CPU 5.03s` · `GPU 81.96h` |
| **V3 (D1 Dedup)** | `#2053` `\|nor_conv_3x3~0\|+\|nor_conv_3x3~0\|none~1\|+\|skip_connect~0\|nor_conv_1x1~1\|nor_conv_3x3~2\|` | 0.73460 | [0.72740, **0.73460★**, 0.73060] (`n=3`, `sd=0.00361`) | **0.73087** | 0.72643 / 0.72200 | 0.9421 / 0.7264 / 0.4531 | `0.00407` (`#4`, Top `0.026%`) | `12400e` (step `62`, high `#62`) | `15200e` · `U=0/76` · `CPU 0.02s` · `GPU 96.32h` |
| **V4 (V4.2 B_requery)** | `#2053` `\|nor_conv_3x3~0\|+\|nor_conv_3x3~0\|none~1\|+\|skip_connect~0\|nor_conv_1x1~1\|nor_conv_3x3~2\|` | 0.73327 | [0.72740, **0.73460★**, **0.73060★**] (`n=3`, `sd=0.00361`) | **0.73087** | 0.72643 / 0.72200 | 0.9421 / 0.7264 / 0.4531 | `0.00407` (`#4`, Top `0.026%`) | `12400e` (step `62`, high `#62`) | `15200e` · `U=0/68` · `CPU 0.02s` · `GPU 96.97h` |
| **V5 (v5b_struct_low)** | `#2053` `\|nor_conv_3x3~0\|+\|nor_conv_3x3~0\|none~1\|+\|skip_connect~0\|nor_conv_1x1~1\|nor_conv_3x3~2\|` | 0.73460 | [0.72740, **0.73460★**, 0.73060] (`n=3`, `sd=0.00361`) | **0.73087** | 0.72643 / 0.72200 | 0.9421 / 0.7264 / 0.4531 | `0.00407` (`#4`, Top `0.026%`) | `11880e` (step `332`, high `#42`) | `15120e` · `U=360/54` · `CPU 4.60s` · `GPU 91.35h` |

### 2.2. NAS-Bench-201 ImageNet16-120 (12e → 200e, 15.200e) (Global Max = `0.46733`, `n_archs = 15625`)

| Nhánh | `idx` & Mã Genome thắng cuộc | `val_obs` | `val_trials_200e` (`n`, `sd`) | `val_true` (Mean) | `test ori` / `x-test` | Cross-Dataset `ori-test` (C10 / C100 / IN16) | Regret & Rank (Top%) | Tìm thấy tại (`cum_epochs`, `step`, `high#`) | Tài nguyên (`epochs`, `U_L/U_H`, `CPU s`, `GPU h`) |
|---|---|---:|---|---:|---|---|---|---|---|
| **Vanilla (Baseline)** | `#11195` `\|nor_conv_3x3~0\|+\|skip_connect~0\|nor_conv_1x1~1\|+\|nor_conv_3x3~0\|skip_connect~1\|nor_conv_1x1~2\|` | 0.44467 | [**0.44467★**] (`n=1`, `sd=0.00000`) | **0.44467** | 0.44683 / 0.44900 | 0.9312 / 0.6871 / 0.4468 | `0.02267` (`#392`, Top `2.509%`) | `3400e` (step `17`, high `#17`) | `15200e` · `U=0/31` · `CPU 0.00s` · `GPU 271.84h` |
| **V1 (Guided gốc)** | `#14313` `\|nor_conv_1x1~0\|+\|nor_conv_3x3~0\|nor_conv_1x1~1\|+\|nor_conv_1x1~0\|avg_pool_3x3~1\|nor_conv_1x1~2\|` | 0.45267 | [**0.45267★**] (`n=1`, `sd=0.00000`) | **0.45267** | 0.44867 / 0.44467 | 0.9259 / 0.6961 / 0.4487 | `0.01467` (`#124`, Top `0.794%`) | `5000e` (step `25`, high `#25`) | `15200e` · `U=0/40` · `CPU 4.30s` · `GPU 307.33h` |
| **V2 (v2_screen_adapt)** | `#11195` `\|nor_conv_3x3~0\|+\|skip_connect~0\|nor_conv_1x1~1\|+\|nor_conv_3x3~0\|skip_connect~1\|nor_conv_1x1~2\|` | 0.44467 | [**0.44467★**] (`n=1`, `sd=0.00000`) | **0.44467** | 0.44683 / 0.44900 | 0.9312 / 0.6871 / 0.4468 | `0.02267` (`#392`, Top `2.509%`) | `3400e` (step `17`, high `#17`) | `15200e` · `U=0/29` · `CPU 5.01s` · `GPU 271.82h` |
| **V3 (D1 Dedup)** | `#12384` `\|nor_conv_3x3~0\|+\|nor_conv_3x3~0\|nor_conv_3x3~1\|+\|skip_connect~0\|skip_connect~1\|nor_conv_1x1~2\|` | 0.46600 | [**0.46600★**, 0.44200] (`n=2`, `sd=0.01697`) | **0.45400** | 0.45775 / 0.46150 | 0.9389 / 0.7185 / 0.4577 | `0.01333` (`#96`, Top `0.614%`) | `10400e` (step `52`, high `#52`) | `15200e` · `U=0/76` · `CPU 0.02s` · `GPU 291.60h` |
| **V4 (V4.2 B_requery)** | `#2581` `\|nor_conv_3x3~0\|+\|nor_conv_1x1~0\|nor_conv_3x3~1\|+\|skip_connect~0\|nor_conv_3x3~1\|nor_conv_3x3~2\|` | 0.46311 | [**0.46267★**, 0.46300, **0.46400★**] (`n=3`, `sd=0.00069`) | **0.46322** | 0.46400 / 0.46478 | 0.9422 / 0.7315 / 0.4640 | `0.00411` (`#14`, Top `0.090%`) | `11000e` (step `55`, high `#55`) | `15200e` · `U=0/68` · `CPU 0.02s` · `GPU 295.45h` |
| **V5 (v5b_struct_low)** | `#4237` `\|nor_conv_3x3~0\|+\|nor_conv_3x3~0\|nor_conv_3x3~1\|+\|skip_connect~0\|nor_conv_1x1~1\|nor_conv_1x1~2\|` | 0.47200 | [0.45700, **0.47200★**, 0.45767] (`n=3`, `sd=0.00847`) | **0.46222** | 0.46228 / 0.46233 | 0.9422 / 0.7301 / 0.4623 | `0.00511` (`#18`, Top `0.115%`) | `10744e` (step `300`, high `#38`) | `15120e` · `U=360/54` · `CPU 4.53s` · `GPU 282.74h` |

## 3. Phần "Bên trong" — 1 Seed Độc lập Riêng (`seed_internal_single = 1337768785`, 3 Bài toán)

### 3.1. NAS-Bench-101 CIFAR-10 (36e → 108e, 8.208e)

| Nhánh | `val_obs` | `val_trials_high` (`n`) | `val_true` | Winner's Curse | `test_ori` (Report) | Regret (Top%) | `AUAC` / `Conf-AUAC` | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | `Found @ ep` | `CPU s` / `GPU h` |
|---|---:|---|---:|---:|---:|---|---|---|---|---:|---|
| **Vanilla (Baseline)** | 0.94091 | [0.93640, 0.93680, **0.94091★**] (`n=3`) | **0.93803** | +0.00287 | 0.93189 | `0.01252` (Top `3.254%`) | 0.92297 / 0.92297 | `0/42` (`44.7%`) | N/A — không dùng surrogate | `4320` | `1.76s` / `38.31h` |
| **V1 (Guided gốc)** | 0.94071 | [0.94241, **0.94071★**, 0.94271] (`n=3`) | **0.94194** | -0.00124 | 0.93687 | `0.00861` (Top `0.460%`) | 0.92340 / 0.92340 | `0/51` (`32.9%`) | -0.0581 | `4968` | `10.55s` / `36.41h` |
| **V2 (v2_screen_adapt)** | 0.93940 | [**0.93810★**, **0.93840★**, **0.94101★**] (`n=3`) | **0.93917** | +0.00023 | 0.93299 | `0.01138` (Top `2.113%`) | 0.92306 / 0.92306 | `0/32` (`57.9%`) | 0.3022 | `4320` | `5.88s` / `33.80h` |
| **V3 (D1 Dedup)** | 0.94692 | [0.93139, **0.94692★**, 0.94081] (`n=3`) | **0.93970** | +0.00721 | 0.93309 | `0.01085` (Top `1.671%`) | 0.92300 / 0.92300 | `0/76` (`0.0%`) | N/A — không dùng surrogate | `6804` | `0.45s` / `38.32h` |
| **V4 (V4.2 B_requery)** | 0.94692 | [0.93139, **0.94692★**, 0.94081] (`n=3`) | **0.93970** | +0.00721 | 0.93309 | `0.01085` (Top `1.671%`) | 0.92300 / 0.92300 | `0/68` (`10.5%`) | N/A — không dùng surrogate | `6804` | `0.41s` / `39.64h` |
| **V5 (v5b_struct_low)** | 0.94732 | [0.94121, 0.94341, **0.94732★**] (`n=3`) | **0.94398** | +0.00334 | 0.93687 | `0.00658` (Top `0.092%`) | 0.93734 / 0.88881 | `112/38` (`0.0%`) | 0.5811 | `3168` | `1.44s` / `36.59h` |

### 3.2. NAS-Bench-201 CIFAR-100 (12e → 200e, 15.200e)

| Nhánh | `val_obs` | `val_trials_high` (`n`) | `val_true` | Winner's Curse | `test_ori` (Report) | Regret (Top%) | `AUAC` / `Conf-AUAC` | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | `Found @ ep` | `CPU s` / `GPU h` |
|---|---:|---|---:|---:|---:|---|---|---|---|---:|---|
| **Vanilla (Baseline)** | 0.72087 | [**0.72320★**, **0.71720★**] (`n=2`) | **0.72020** | +0.00067 | 0.72130 | `0.01473` (Top `0.269%`) | 0.70209 / 0.70209 | `0/26` (`65.8%`) | N/A — không dùng surrogate | `9400` | `0.00s` / `99.82h` |
| **V1 (Guided gốc)** | 0.69842 | [**0.69740★**, **0.69900★**] (`n=2`) | **0.69820** | +0.00022 | 0.70200 | `0.03673` (Top `5.811%`) | 0.68651 / 0.68651 | `0/21` (`72.4%`) | 0.1460 | `800` | `2.39s` / `98.23h` |
| **V2 (v2_screen_adapt)** | 0.72055 | [**0.72320★**, **0.71720★**] (`n=2`) | **0.72020** | +0.00035 | 0.72130 | `0.01473` (Top `0.269%`) | 0.70316 / 0.70316 | `0/25` (`67.1%`) | 0.5472 | `7200` | `4.77s` / `97.29h` |
| **V3 (D1 Dedup)** | 0.72180 | [**0.72180★**, 0.71260] (`n=2`) | **0.71720** | +0.00460 | 0.71855 | `0.01773` (Top `0.435%`) | 0.70457 / 0.70457 | `0/76` (`0.0%`) | N/A — không dùng surrogate | `13000` | `0.02s` / `100.18h` |
| **V4 (V4.2 B_requery)** | 0.72180 | [**0.72180★**, 0.71260] (`n=2`) | **0.71720** | +0.00460 | 0.71855 | `0.01773` (Top `0.435%`) | 0.70457 / 0.70457 | `0/68` (`10.5%`) | N/A — không dùng surrogate | `13000` | `0.02s` / `102.21h` |
| **V5 (v5b_struct_low)** | 0.73580 | [0.73520, 0.73380, **0.73580★**] (`n=3`) | **0.73493** | +0.00087 | 0.73503 | `0.00000` (Top `0.006%`) | 0.72608 / 0.71200 | `360/54` (`0.0%`) | 0.4949 | `4296` | `4.52s` / `87.79h` |

### 3.3. NAS-Bench-201 ImageNet16-120 (12e → 200e, 15.200e)

| Nhánh | `val_obs` | `val_trials_high` (`n`) | `val_true` | Winner's Curse | `test_ori` (Report) | Regret (Top%) | `AUAC` / `Conf-AUAC` | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | `Found @ ep` | `CPU s` / `GPU h` |
|---|---:|---|---:|---:|---:|---|---|---|---|---:|---|
| **Vanilla (Baseline)** | 0.44933 | [**0.45333★**, **0.44533★**] (`n=2`) | **0.44933** | +0.00000 | 0.45000 | `0.01800` (Top `1.312%`) | 0.44120 / 0.44120 | `0/33` (`56.6%`) | N/A — không dùng surrogate | `800` | `0.00s` / `258.79h` |
| **V1 (Guided gốc)** | 0.44910 | [**0.45333★**, **0.44533★**] (`n=2`) | **0.44933** | -0.00024 | 0.45000 | `0.01800` (Top `1.312%`) | 0.44120 / 0.44120 | `0/23` (`69.7%`) | -0.0482 | `800` | `2.41s` / `296.91h` |
| **V2 (v2_screen_adapt)** | 0.44975 | [**0.44933★**, **0.45033★**] (`n=2`) | **0.44983** | -0.00008 | 0.44825 | `0.01750` (Top `1.229%`) | 0.44156 / 0.44156 | `0/27` (`64.5%`) | 0.9086 | `4200` | `4.75s` / `279.23h` |
| **V3 (D1 Dedup)** | 0.45467 | [0.44200, 0.45900, **0.45467★**] (`n=3`) | **0.45189** | +0.00278 | 0.45017 | `0.01544` (Top `0.934%`) | 0.44050 / 0.44050 | `0/76` (`0.0%`) | N/A — không dùng surrogate | `11600` | `0.02s` / `277.02h` |
| **V4 (V4.2 B_requery)** | 0.45611 | [0.44200, **0.45900★**, **0.45467★**] (`n=3`) | **0.45189** | +0.00422 | 0.45017 | `0.01544` (Top `0.934%`) | 0.44050 / 0.44050 | `0/68` (`10.5%`) | N/A — không dùng surrogate | `11600` | `0.02s` / `285.20h` |
| **V5 (v5b_struct_low)** | 0.47400 | [0.46000, 0.44767, **0.47400★**] (`n=3`) | **0.46056** | +0.01344 | 0.46167 | `0.00678` (Top `0.166%`) | 0.45652 / 0.44770 | `360/54` (`0.0%`) | 0.5153 | `14720` | `4.53s` / `291.36h` |

## 4. Phần "Bên trong" — Thống kê Ghép cặp (`n = 300` Seeds, 3 Bài toán)

### 4.1. NAS-Bench-101 CIFAR-10 (36e → 108e, 8.208e)

- **Global Max `val_true`:** `0.95055` (`n_archs = 423624`) | **Ngân sách Epoch:** `8208e` | **Cắt Equal-Time (`median V3/D1`):** `153280.2s` (`42.58h`) | **Tham chiếu `median Vanilla`:** `142212.5s` (`39.50h`)

#### A. Bảng Tổng hợp 6 Nhánh

| Nhánh | `val_true` (Mean ± SD) | `val_true` Equal-Time | Winner's Curse | `test_ori` (Report) | Regret (Top% Med) | `Conf-AUAC` (Ep / Time) | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | Speedup vs V3 (`tau_med` / `tau_q25`) | `CPU s` / `GPU h` |
|---|---|---|---|---|---|---|---|---|---|---|
| **Vanilla (Baseline)** | **0.94134** ± 0.00248 | 0.94100 | +0.00157 | 0.93509 | `0.00922` (Top `0.646%`) | 0.92526 / 0.92512 | `0.0 / 44.3` (`41.7%`) | N/A — không dùng surrogate | censored (Hit 21%) / 0.83× (Hit 65%) | `0.24s` / `42.19h` |
| **V1 (Guided gốc)** | **0.94066** ± 0.00271 | 0.94041 | +0.00186 | 0.93449 | `0.00989` (Top `0.807%`) | 0.92501 / 0.92484 | `0.0 / 49.7` (`34.6%`) | 0.2101 | censored (Hit 13%) / 0.67× (Hit 55%) | `35.73s` / `43.66h` |
| **V2 (v2_screen_adapt)** | **0.94099** ± 0.00288 | 0.94072 | +0.00128 | 0.93478 | `0.00957` (Top `0.742%`) | 0.92517 / 0.92491 | `0.0 / 33.8` (`55.5%`) | 0.4744 | censored (Hit 20%) / 0.83× (Hit 62%) | `6.16s` / `44.97h` |
| **V3 (D1 Dedup)** | **0.94208** ± 0.00238 | 0.94195 | +0.00292 | 0.93568 | `0.00847` (Top `0.325%`) | 0.92589 / 0.92574 | `0.0 / 76.0` (`0.0%`) | N/A — không dùng surrogate | censored (Hit 38%) / 1.00× (Hit 80%) | `1.19s` / `43.30h` |
| **V4 (V4.2 B_requery)** | **0.94239** ± 0.00225 | 0.94205 | +0.00118 | 0.93597 | `0.00816` (Top `0.248%`) | 0.92591 / 0.92576 | `0.0 / 68.0` (`10.5%`) | N/A — không dùng surrogate | censored (Hit 39%) / 1.00× (Hit 81%) | `1.15s` / `44.29h` |
| **V5 (v5b_struct_low)** | **0.94381** ± 0.00191 | 0.94349 | +0.00284 | 0.93737 | `0.00674` (Top `0.080%`) | 0.88760 / 0.88694 | `112.0 / 38.0` (`0.0%`) | 0.5219 | ≥ 1.54× (Hit 71%) / 1.85× (Hit 98%) | `2.32s` / `46.69h` |

#### B. Kiểm định Ghép cặp — Họ 1: So với `Vanilla` (`m = 5`, Holm-Bonferroni)

| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |
|---|---|---|---|---|---|---|---|
| `v1_guided - vanilla` | **-0.00067** [-0.00106, -0.00029] | 0.0019 | **0.0037** | 113/22/165 | -0.00059 [-0.00099, -0.00019] | **0.0150** | -0.00060 |
| `v2_screen - vanilla` | **-0.00035** [-0.00074, +0.00004] | 0.0510 | **0.0510** | 118/33/149 | -0.00028 [-0.00067, +0.00010] | **0.1931** | -0.00030 |
| `v3_d1 - vanilla` | **+0.00074** [+0.00039, +0.00109] | 2.83e-05 | **8.49e-05** | 179/14/107 | +0.00094 [+0.00059, +0.00130] | **1.87e-06** | +0.00059 |
| `v4_verif - vanilla` | **+0.00105** [+0.00070, +0.00140] | 2.41e-08 | **9.63e-08** | 187/16/97 | +0.00105 [+0.00069, +0.00140] | **4.16e-07** | +0.00089 |
| `v5_struct_low - vanilla` | **+0.00248** [+0.00213, +0.00282] | 1.92e-29 | **9.60e-29** | 234/6/60 | +0.00249 [+0.00214, +0.00283] | **6.44e-29** | +0.00229 |

#### C. Kiểm định Ghép cặp — Họ 2: Bước nhảy `V3 → V4 → V5` (`m = 3`, Holm-Bonferroni)

| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |
|---|---|---|---|---|---|---|---|
| `v5_struct_low - v3_d1` | **+0.00173** [+0.00139, +0.00208] | 1.68e-19 | **5.05e-19** | 220/12/68 | +0.00155 [+0.00121, +0.00188] | **1.69e-16** | +0.00169 |
| `v5_struct_low - v4_verif` | **+0.00142** [+0.00110, +0.00176] | 5.27e-15 | **1.05e-14** | 202/10/88 | +0.00144 [+0.00112, +0.00177] | **3.07e-15** | +0.00140 |
| `v4_verif - v3_d1` | **+0.00031** [+0.00011, +0.00051] | 0.0021 | **0.0021** | 95/142/63 | +0.00010 [-0.00006, +0.00027] | **0.1732** | +0.00029 |

### 4.2. NAS-Bench-201 CIFAR-100 (12e → 200e, 15.200e)

- **Global Max `val_true`:** `0.73493` (`n_archs = 15625`) | **Ngân sách Epoch:** `15200e` | **Cắt Equal-Time (`median V3/D1`):** `343761.5s` (`95.49h`) | **Tham chiếu `median Vanilla`:** `354711.4s` (`98.53h`)

#### A. Bảng Tổng hợp 6 Nhánh

| Nhánh | `val_true` (Mean ± SD) | `val_true` Equal-Time | Winner's Curse | `test_ori` (Report) | Regret (Top% Med) | `Conf-AUAC` (Ep / Time) | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | Speedup vs V3 (`tau_med` / `tau_q25`) | `CPU s` / `GPU h` |
|---|---|---|---|---|---|---|---|---|---|---|
| **Vanilla (Baseline)** | **0.71485** ± 0.01118 | 0.71421 | +0.00087 | 0.71470 | `0.02008` (Top `0.634%`) | 0.69538 / 0.69800 | `0.0 / 32.4` (`57.4%`) | N/A — không dùng surrogate | censored (Hit 7%) / censored (Hit 33%) | `0.00s` / `97.94h` |
| **V1 (Guided gốc)** | **0.71339** ± 0.01166 | 0.71282 | +0.00089 | 0.71330 | `0.02154` (Top `0.819%`) | 0.69470 / 0.69719 | `0.0 / 30.5` (`59.8%`) | 0.2918 | censored (Hit 7%) / censored (Hit 29%) | `2.38s` / `99.39h` |
| **V2 (v2_screen_adapt)** | **0.71223** ± 0.01115 | 0.71171 | +0.00084 | 0.71225 | `0.02270` (Top `0.979%`) | 0.69403 / 0.69654 | `0.0 / 25.4` (`66.5%`) | 0.5468 | censored (Hit 6%) / censored (Hit 24%) | `4.76s` / `99.75h` |
| **V3 (D1 Dedup)** | **0.72287** ± 0.00945 | 0.72247 | +0.00266 | 0.72236 | `0.01206` (Top `0.154%`) | 0.69952 / 0.70243 | `0.0 / 76.0` (`0.0%`) | N/A — không dùng surrogate | censored (Hit 30%) / 1.00× (Hit 60%) | `0.02s` / `95.16h` |
| **V4 (V4.2 B_requery)** | **0.72182** ± 0.00978 | 0.72174 | +0.00112 | 0.72134 | `0.01311` (Top `0.176%`) | 0.69949 / 0.70239 | `0.0 / 68.0` (`10.5%`) | N/A — không dùng surrogate | censored (Hit 25%) / 1.00× (Hit 54%) | `0.02s` / `96.49h` |
| **V5 (v5b_struct_low)** | **0.73256** ± 0.00299 | 0.73256 | +0.00225 | 0.73184 | `0.00238` (Top `0.013%`) | 0.71046 / 0.71339 | `360.0 / 54.0` (`0.0%`) | 0.4780 | ≥ 3.38× (Hit 90%) / 4.86× (Hit 99%) | `4.43s` / `93.03h` |

#### B. Kiểm định Ghép cặp — Họ 1: So với `Vanilla` (`m = 5`, Holm-Bonferroni)

| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |
|---|---|---|---|---|---|---|---|
| `v1_guided - vanilla` | **-0.00145** [-0.00276, -0.00017] | 0.0542 | **0.0542** | 120/38/142 | -0.00139 [-0.00268, -0.00013] | **0.0505** | -0.00140 |
| `v2_screen - vanilla` | **-0.00261** [-0.00395, -0.00129] | 0.0004 | **0.0008** | 115/38/147 | -0.00250 [-0.00382, -0.00120] | **0.0010** | -0.00245 |
| `v3_d1 - vanilla` | **+0.00802** [+0.00646, +0.00961] | 4.78e-19 | **1.91e-18** | 218/9/73 | +0.00826 [+0.00674, +0.00983] | **1.71e-19** | +0.00766 |
| `v4_verif - vanilla` | **+0.00697** [+0.00544, +0.00855] | 2.49e-15 | **7.48e-15** | 211/9/80 | +0.00753 [+0.00599, +0.00909] | **5.88e-17** | +0.00664 |
| `v5_struct_low - vanilla` | **+0.01771** [+0.01643, +0.01899] | 5.35e-49 | **2.67e-48** | 285/7/8 | +0.01835 [+0.01709, +0.01962] | **1.23e-48** | +0.01714 |

#### C. Kiểm định Ghép cặp — Họ 2: Bước nhảy `V3 → V4 → V5` (`m = 3`, Holm-Bonferroni)

| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |
|---|---|---|---|---|---|---|---|
| `v5_struct_low - v3_d1` | **+0.00969** [+0.00857, +0.01081] | 3.01e-37 | **6.03e-37** | 233/35/32 | +0.01008 [+0.00895, +0.01122] | **2.51e-37** | +0.00948 |
| `v5_struct_low - v4_verif` | **+0.01074** [+0.00961, +0.01188] | 7.54e-39 | **2.26e-38** | 247/27/26 | +0.01082 [+0.00968, +0.01197] | **2.15e-38** | +0.01050 |
| `v4_verif - v3_d1` | **-0.00105** [-0.00168, -0.00046] | 0.0371 | **0.0371** | 68/161/71 | -0.00073 [-0.00131, -0.00021] | **0.1670** | -0.00102 |

### 4.3. NAS-Bench-201 ImageNet16-120 (12e → 200e, 15.200e)

- **Global Max `val_true`:** `0.46733` (`n_archs = 15625`) | **Ngân sách Epoch:** `15200e` | **Cắt Equal-Time (`median V3/D1`):** `1023464.6s` (`284.30h`) | **Tham chiếu `median Vanilla`:** `1061366.8s` (`294.82h`)

#### A. Bảng Tổng hợp 6 Nhánh

| Nhánh | `val_true` (Mean ± SD) | `val_true` Equal-Time | Winner's Curse | `test_ori` (Report) | Regret (Top% Med) | `Conf-AUAC` (Ep / Time) | `U_L / U_H` (`Dup%`) | `Online Spearman (ρ)` | Speedup vs V3 (`tau_med` / `tau_q25`) | `CPU s` / `GPU h` |
|---|---|---|---|---|---|---|---|---|---|---|
| **Vanilla (Baseline)** | **0.45195** ± 0.01002 | 0.45162 | +0.00121 | 0.45158 | `0.01538` (Top `0.707%`) | 0.43509 / 0.43713 | `0.0 / 32.1` (`57.8%`) | N/A — không dùng surrogate | censored (Hit 24%) / censored (Hit 50%) | `0.00s` / `293.92h` |
| **V1 (Guided gốc)** | **0.45153** ± 0.01069 | 0.45112 | +0.00119 | 0.45137 | `0.01580` (Top `0.694%`) | 0.43483 / 0.43680 | `0.0 / 30.3` (`60.1%`) | 0.3363 | censored (Hit 25%) / 0.55× (Hit 51%) | `2.38s` / `296.98h` |
| **V2 (v2_screen_adapt)** | **0.45046** ± 0.01032 | 0.45019 | +0.00100 | 0.45036 | `0.01688` (Top `0.902%`) | 0.43395 / 0.43593 | `0.0 / 25.3` (`66.7%`) | 0.5697 | censored (Hit 17%) / censored (Hit 45%) | `4.75s` / `300.03h` |
| **V3 (D1 Dedup)** | **0.45769** ± 0.00719 | 0.45763 | +0.00405 | 0.45758 | `0.00964` (Top `0.218%`) | 0.43897 / 0.44132 | `0.0 / 76.0` (`0.0%`) | N/A — không dùng surrogate | 1.00× (Hit 51%) / 1.00× (Hit 81%) | `0.02s` / `282.25h` |
| **V4 (V4.2 B_requery)** | **0.45829** ± 0.00734 | 0.45817 | +0.00146 | 0.45791 | `0.00904` (Top `0.182%`) | 0.43903 / 0.44134 | `0.0 / 68.0` (`10.5%`) | N/A — không dùng surrogate | 1.02× (Hit 52%) / 1.00× (Hit 80%) | `0.02s` / `286.22h` |
| **V5 (v5b_struct_low)** | **0.46324** ± 0.00300 | 0.46338 | +0.00644 | 0.46335 | `0.00410` (Top `0.070%`) | 0.44892 / 0.45043 | `360.0 / 54.0` (`0.0%`) | 0.4894 | 4.62× (Hit 96%) / 4.05× (Hit 99%) | `4.39s` / `290.73h` |

#### B. Kiểm định Ghép cặp — Họ 1: So với `Vanilla` (`m = 5`, Holm-Bonferroni)

| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |
|---|---|---|---|---|---|---|---|
| `v1_guided - vanilla` | **-0.00042** [-0.00168, +0.00081] | 0.6420 | **0.6420** | 131/30/139 | -0.00050 [-0.00177, +0.00075] | **0.4990** | -0.00021 |
| `v2_screen - vanilla` | **-0.00150** [-0.00272, -0.00030] | 0.0132 | **0.0264** | 110/38/152 | -0.00143 [-0.00264, -0.00023] | **0.0321** | -0.00122 |
| `v3_d1 - vanilla` | **+0.00573** [+0.00441, +0.00706] | 1.26e-14 | **3.78e-14** | 200/12/88 | +0.00601 [+0.00465, +0.00735] | **7.01e-15** | +0.00599 |
| `v4_verif - vanilla` | **+0.00634** [+0.00501, +0.00763] | 7.88e-18 | **3.15e-17** | 208/9/83 | +0.00656 [+0.00521, +0.00787] | **7.13e-18** | +0.00632 |
| `v5_struct_low - vanilla` | **+0.01128** [+0.01015, +0.01244] | 3.29e-43 | **1.64e-42** | 264/3/33 | +0.01176 [+0.01062, +0.01294] | **5.66e-44** | +0.01177 |

#### C. Kiểm định Ghép cặp — Họ 2: Bước nhảy `V3 → V4 → V5` (`m = 3`, Holm-Bonferroni)

| Cặp so sánh (`A - B`) | Trục Equal-Epoch: `Δ Mean` [95% CI] | `Wilcoxon p` | **`Holm p`** | W/T/L | Trục Equal-Time: `Δ Mean` [95% CI] | **`Holm p` (Time)** | `Δ Test ori` (Report) |
|---|---|---|---|---|---|---|---|
| `v5_struct_low - v3_d1` | **+0.00555** [+0.00469, +0.00645] | 8.76e-27 | **2.63e-26** | 220/12/68 | +0.00575 [+0.00490, +0.00664] | **5.84e-28** | +0.00578 |
| `v5_struct_low - v4_verif` | **+0.00495** [+0.00409, +0.00584] | 1.22e-23 | **2.44e-23** | 217/7/76 | +0.00520 [+0.00435, +0.00610] | **4.45e-25** | +0.00544 |
| `v4_verif - v3_d1` | **+0.00060** [+0.00015, +0.00104] | 0.0005 | **0.0005** | 96/157/47 | +0.00055 [+0.00011, +0.00097] | **0.0007** | +0.00033 |

## 5. Ghi chú Phương pháp & Tính Trung thực Cài đặt

- **Nhánh `v1_guided` (NB101 & NB201):** Bọc nguyên gốc `selfmade.nbcore.FeatureImportance` + `Guidance` và `guided_crossover` / `guided_mutation` từ `selfmade/nb101.py` & `selfmade/nb201.py` trên cùng khung công bằng (`pop=10`, `n_init=10`, `76 × E_high`). Trên NB101 giữ nguyên hành vi gốc của `selfmade/nb101.py` (không sửa mã đóng băng `selfmade/`). Online Surrogate Spearman của V1 được đo bằng mô hình RF toàn archive trên pool chẩn đoán thụ động tách RNG riêng (không ảnh hưởng quỹ đạo tìm kiếm).
- **Nhánh `v2_screen` (NB101 & NB201):** Đại diện tốt nhất của V2 (`v2_screen_adapt@gini`, `screen_m=6`, `adaptive=True`). NB101 dùng trực tiếp `addons/guided_v2.py`; NB201 chạy adapter tương đương sạch trên 6 cạnh categorical (30-dim one-hot) trong `benchmark_v1_v5/` mà không đụng `addons/`.
- **Nhánh `vanilla`, `v3_d1`, `v4_verif`:** Không sử dụng surrogate, nên cột `Online Spearman (ρ)` được ghi rõ `N/A — không dùng surrogate`.

