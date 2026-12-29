# Nội dung bài thuyết trình: Tiến hóa thuật toán di truyền có dẫn hướng cho bài toán NAS (Vanilla → V5)

- **Định dạng đích:** Nội dung chuẩn bị sẵn để tự dựng bằng LaTeX Beamer (16:9).
- **Đối tượng nghe:** Giảng viên hướng dẫn / Hội đồng đồ án.
- **Quy mô:** 22 slide | **Thời lượng mục tiêu:** 38 phút (nằm giữa khung 30–45 phút).
- **Tốc độ nói tham chiếu:** 110 từ/phút (chậm, nhấn nhá; hệ số dừng chuyển slide 0,92 ⇒ thực tế **3.721 từ**, ước tính **36 phút 46 giây**, sai lệch **-3,24%** so với mục tiêu 38 phút).
- **Nguồn dữ liệu:** Toàn bộ số liệu, công thức và đường dẫn hình ảnh lấy trực tiếp từ mã nguồn, log và báo cáo trong workspace.

## Phân bổ thời lượng theo phần

| Phần | Slide | Nội dung chính | Thời lượng |
| :--- | :---: | :--- | :---: |
| Mở đầu | 1 | Tên đề tài, mục tiêu và lộ trình trình bày | 01:00 |
| Phần 1 | 2–4 | Giới thiệu NAS, GA, bài báo nền tảng và câu hỏi nghiên cứu | 04:45 |
| Phần 2 | 5–7 | Vanilla GA và V1: cơ chế, cách đo ở thời điểm V1, kết quả và nguyên nhân lỗi | 05:30 |
| Phần 3 | 8–17 | Chuỗi cải tiến V2 (8–9), V3 (10–11), V4 (12–14), V5 (15–17) | 18:00 |
| Phần 4 | 18–20 | Lượt chạy đối chứng thống nhất Vanilla → V5 (302 seed) | 05:30 |
| Phần 5 | 21–22 | Kết luận dự án, hạn chế và hướng đi tiếp theo | 03:15 |
| **Tổng** | **22** | | **38:00** |

## Hình ảnh có sẵn trong workspace để chèn trực tiếp (`\includegraphics`)

- Slide 12: `v4/results/v4_1/figures/best_vs_calls.png` và `v4/results/v4_1/figures/best_vs_unique.png`
- Slide 14: `eda_results/figures/nb201_scatter_cifar100.png`
- Slide 19: `benchmark_v1_v5_runs/plots/v1_v5_final_comparison.png` và `benchmark_v1_v5_runs/plots/v1_v5_anytime_epochs.png` *(phụ lục nếu cần: `v1_v5_anytime_time.png`)*
- Slide 20: `benchmark_v1_v5_runs/feature_trends/plots/nb201_cifar100_fingerprint.png` *(phụ lục nếu cần: `nb101_cifar10_drift.png`, `nb201_imagenet16_120_fingerprint.png`)*

---

## Slide 1: Tiến hóa thuật toán di truyền có dẫn hướng cho bài toán NAS

- **Phần:** Mở đầu | **Thời lượng dự kiến:** 01:00 (~100 từ) | **Bố cục Beamer:** Trang bìa tối giản + thanh lộ trình 5 phần ở cạnh dưới.

### Nội dung trên slide

**Tiêu đề chính:**
Tiến hóa thuật toán di truyền có dẫn hướng cho bài toán tìm kiếm kiến trúc mạng nơ-ron (NAS)

**Phụ đề:**
Từ Feature Importance một chiều (V1) đến Multi-Fidelity xếp hạng cấu trúc trực tuyến (V5)

**Thông tin trang bìa:**
- Người trình bày: `[Điền họ tên]`
- Giảng viên hướng dẫn: `[Điền tên GVHD]`
- Bộ chuẩn thực nghiệm: NAS-Bench-101 và NAS-Bench-201

**Thanh lộ trình 5 phần (vẽ ngang bằng TikZ):**
```text
[1. NAS & GA] → [2. Vanilla & V1] → [3. Chuỗi V2 → V5] → [4. Benchmark 302 seed] → [5. Kết luận]
```

### Ghi chú trình bày
- **Thao tác:** `[Đứng ở slide bìa, chào hội đồng, chỉ nhanh thanh lộ trình 5 phần ở cạnh dưới]`

**Lời thoại:**
Kính chào quý thầy cô trong hội đồng và giảng viên hướng dẫn. Hôm nay em báo cáo tổng kết dự án thuật toán di truyền có dẫn hướng cho bài toán tìm kiếm kiến trúc mạng nơ-ron (NAS). Bài trình bày gồm năm phần: bối cảnh NAS, thuật toán di truyền và các bài báo nền; bản vanilla và V1; bốn vòng cải tiến V2 đến V5 với đúng cách đo ở từng giai đoạn; lượt đối chứng thống nhất 300 seed cho cả sáu phiên bản; cuối cùng là kết luận và hướng phát triển.

---

## Slide 2: Bài toán NAS và hai bộ chuẩn NAS-Bench-101, NAS-Bench-201

- **Phần:** 1. Giới thiệu NAS & GA | **Thời lượng dự kiến:** 01:30 (~150 từ) | **Bố cục Beamer:** Trên là sơ đồ 3 khối NAS (TikZ), dưới là bảng so sánh 2 bộ chuẩn.

### Nội dung trên slide

**Sơ đồ 3 thành phần của NAS (vẽ 3 khối nối vòng bằng TikZ):**
```text
[Không gian tìm kiếm] ──► [Chiến lược tìm kiếm (GA)] ──► [Ước lượng hiệu năng]
         ▲                                                          │
         └────────────────── phản hồi validation_acc ───────────────┘
```

- **Mục tiêu NAS:** tự động tìm kiến trúc cell mạng có độ chính xác cao trong ngân sách huấn luyện hữu hạn.
- **Lý do dùng bộ chuẩn dạng bảng:** tra cứu kết quả huấn luyện thật (`val`, `test`, thời gian GPU) trong vài mili-giây để chạy hàng trăm seed và kiểm định thống kê.

| Thuộc tính | NAS-Bench-101 (NB101) | NAS-Bench-201 / NATS-Bench (NB201) |
| :--- | :--- | :--- |
| Kích thước không gian | 423.624 kiến trúc duy nhất | 15.625 kiến trúc ($5^6$) |
| Cấu trúc cell (DAG) | 7 nút (5 nút nội bộ), tối đa 9 cạnh | 4 nút, 6 cạnh cố định |
| Tập toán tử | `conv1x1`, `conv3x3`, `maxpool3x3` | `none`, `skip`, `conv1x1`, `conv3x3`, `avgpool3x3` |
| Dữ liệu & mốc epoch | CIFAR-10 (`4, 12, 36, 108` epoch) | CIFAR-10, CIFAR-100, ImageNet16-120 (`12, 200` epoch) |
| Đỉnh thật (`val_true` max) | `0,95055` (108e) | `0,73493` (C100, 200e) · `0,46733` (IN16, 200e) |

### Ghi chú trình bày
- **Thao tác:** `[Chỉ sơ đồ 3 khối ở nửa trên, sau đó đối chiếu hai cột NB101 và NB201 trong bảng]`

**Lời thoại:**
Trước hết, em tóm tắt nhanh bài toán NAS. Thay vì thiết kế thủ công từng lớp tích chập hay nhánh tắt, NAS đặt các kiến trúc vào một không gian tìm kiếm xác định, dùng chiến lược tìm kiếm để sinh ứng viên mới, rồi lấy điểm trên tập kiểm định làm phản hồi cho vòng sau. Vì huấn luyện thật hàng nghìn mạng trên GPU tốn rất nhiều chi phí, các nghiên cứu thường đánh giá trên bộ chuẩn dạng bảng để chạy được nhiều seed và kiểm định thống kê. Dự án dùng hai bộ chuẩn chính. NAS-Bench-101 có hơn 423 nghìn mạng trên CIFAR-10, cho phép thay đổi cả kết nối lẫn toán tử tại năm nút nội bộ, nên nảy sinh hiện tượng nút chết và đẳng cấu đồ thị. NAS-Bench-201 nhỏ hơn với 15.625 mạng trên sáu cạnh cố định, nhưng gồm ba bộ dữ liệu với dải độ chính xác rộng hơn nhiều.

---

## Slide 3: Thuật toán di truyền cho NAS và hai bài báo nền tảng

- **Phần:** 1. Giới thiệu NAS & GA | **Thời lượng dự kiến:** 01:30 (~150 từ) | **Bố cục Beamer:** 2 cột (Trái: vòng lặp GA + mã hóa 21 bit; Phải: phần kế thừa từ 2 bài báo gốc).

### Nội dung trên slide

**Cột trái: Vòng lặp GA và mã hóa DAG 21 bit (TikZ)**
```text
Khởi tạo quần thể ──► Đánh giá (val_acc) ──► Giữ tinh hoa (Elitism)
        ▲                                             │
        │                                             ▼
   Quần thể mới ◄── Đột biến (0,05) ◄── Lai ghép ◄── Đấu loại (Tournament)
```

Mã hóa 21 bit theo *Genetic CNN* (7 nút, 6 đoạn nối dấu `-`):
`0-10-100-1010-10011-100001` $\;\longrightarrow\;$ ma trận kề tam giác trên $7 \times 7$.

**Cột phải: Hai bài báo làm gốc cho dự án**
- **Genetic CNN** *(Xie & Yuille, ICCV 2017)*:
  - Mã hóa cạnh DAG bằng chuỗi nhị phân nối dấu `-` dài $\frac{1}{2}K(K-1)$ (21 bit cho 7 nút).
  - Xác suất đột biến bit $q_M = 0,05$ trên CIFAR-10.
- **Training-Free Warmup ENAS** *(Phan & Luong, NICS 2021)*:
  - Khung GA trên NB101 và NB201 với chọn lọc đấu loại (tournament), tối ưu `val` và giữ `test` riêng để báo cáo.
  - Hạn chế để mở: khởi tạo bằng SynFlow chỉ giúp ở các thế hệ đầu rồi mờ dần vì lai ghép và đột biến vẫn ngẫu nhiên.

### Ghi chú trình bày
- **Thao tác:** `[Chỉ chuỗi 21 bit bên trái, rồi nhấn vào điểm để mở của bài báo NICS 2021 bên phải]`

**Lời thoại:**
Thuật toán di truyền chạy theo chu trình quen thuộc: khởi tạo quần thể hợp lệ, đo độ chính xác kiểm định, giữ cá thể tốt nhất, rồi chọn cha mẹ bằng đấu loại, lai ghép và đột biến để sinh thế hệ mới. Mã hóa và khung thí nghiệm ban đầu bám theo hai bài báo. Từ Genetic CNN năm 2017, em lấy cách mã hóa đồ thị thành chuỗi 21 bit nối bằng dấu gạch ngang và tỷ lệ đột biến 5%. Từ bài báo của Phan Minh Quân và Lương Ngọc Hoàng năm 2021, em lấy chuẩn thực nghiệm trên NB101 và NB201, tách validation khi tìm kiếm với test chỉ để báo cáo. Bài báo này cũng nêu rõ một hạn chế: khởi tạo bằng SynFlow chỉ tạo lợi thế ở đầu cuộc chạy vì lai ghép và đột biến sau đó vẫn ngẫu nhiên.

---

## Slide 4: Câu hỏi nghiên cứu và lộ trình 5 phiên bản

- **Phần:** 1. Giới thiệu NAS & GA | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Hộp câu hỏi ở trên, bảng timeline 6 mốc (`Vanilla → V5`) ở dưới.

### Nội dung trên slide

**Câu hỏi nghiên cứu xuất phát:**
*Có thể tính độ quan trọng đặc trưng (Feature Importance) ngay từ lịch sử quần thể đang chạy để dẫn hướng trực tiếp quá trình sinh con của GA hay không?*

**Lộ trình tiến hóa qua 5 vòng thực nghiệm (vẽ timeline ngang TikZ hoặc bảng gọn):**

| Mốc | Ý tưởng trung tâm | Kết quả kiểm chứng tại thời điểm đó |
| :--- | :--- | :--- |
| **Vanilla** | GA chuẩn kế thừa *Genetic CNN* & *Phan & Luong* | Đường cơ sở trên NB101 (`108e`) |
| **V1** | Dùng RF Feature Importance chỉnh khởi tạo, lai ghép, đột biến | Chưa thắng Vanilla (`0/4` cấu hình thắng trên 30 seed) |
| **V2** | Sửa lỗi V1 bằng log-odds, co rút nhiễu và RF sàng lọc pool | Gãy ở tập độc lập; `diag1` lộ trùng lặp tới 88% |
| **V3** | Khử trùng đẳng cấu theo đồ thị chuẩn hóa (**D1**), bỏ surrogate | Thắng cả 4 đối thủ ở 2 lượt kiểm định (`n = 75`) |
| **V4** | Tách Cached Vanilla, xác minh top cuối, kiểm tra **SAFI hard-veto** | V4.1–V4.2 xác nhận cơ chế; Gate 0/01 bác bỏ hard-veto (NO-GO) |
| **V5** | **Multi-Fidelity xen kẽ D1** + xếp hạng pool cấu trúc trực tuyến | Đạt **Strong GO trên 3/3 bài toán** và cả 2 trục epoch / giờ GPU |

### Ghi chú trình bày
- **Thao tác:** `[Đọc câu hỏi ở trên, rồi đi nhanh từ dòng Vanilla xuống dòng V5 để hội đồng nắm mạch tổng thể]`

**Lời thoại:**
Từ khoảng trống của bài báo năm 2021, câu hỏi ban đầu em đặt ra là có thể dùng Feature Importance từ lịch sử quần thể đang chạy để dẫn hướng thẳng cho lai ghép và đột biến hay không. Bảng này tóm tắt cả năm vòng thực nghiệm. Hai vòng đầu V1 và V2 gắn Feature Importance lên bộ gen thô và thử sàng lọc bằng Random Forest, nhưng đều không thắng vanilla trên tập độc lập. Bước chẩn đoán ở V2 lại chỉ ra nguyên nhân chính là trùng lặp đẳng cấu quá cao. Sang V3, khử trùng D1 tạo bước nhảy đầu tiên khi thắng cả bốn đối thủ. Sang V4, em kiểm toán V3, thử xác minh top cuối và kiểm tra lọc cứng SAFI. Hướng lọc cứng bị bác bỏ trên cả chín bài toán, nhưng các phép đo ở V4 mở ra hai hướng về cỡ mẫu trực tuyến nhỏ và đa độ trung thực, dẫn tới V5 đạt Strong GO trên cả ba bài toán.

---

## Slide 5: Xây dựng Vanilla GA và cơ chế dẫn hướng của V1

- **Phần:** 2. Vanilla GA & V1 | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** 2 cột (Trái: cài đặt Vanilla GA; Phải: sơ đồ 4 bước và công thức của V1).

### Nội dung trên slide

**Cột trái: Bản Vanilla GA (`selfmade/nb101.py`, `nbcore.py`)**
- Bộ gen NB101: chuỗi `code` 21 bit cạnh + 5 toán tử nội bộ (`conv1x1`, `conv3x3`, `maxpool3x3`).
- Kiểm tra hợp lệ trên ma trận thô $7 \times 7$ (tổng cạnh $\le 9$, đầu ra nối được từ đầu vào).
- Toán tử chuẩn: đấu loại (tournament), lai ghép 1 điểm riêng cho 21 bit và 5 toán tử (thử lại tối đa 1.000 lần), đột biến $0,05$, giữ tinh hoa (elitism).
- Đánh giá bằng `nasbench.query()` ở 108 epoch, lấy `validation_accuracy` làm fitness (`test_accuracy` chỉ ghi log).

**Cột phải: Cơ chế V1 (Feature-Importance-Guided GA)**
```text
Lịch sử quần thể ──► Random Forest (chia 80/20) ──► Gini / Perm FI + R²
                                                            │
        Toán tử dẫn hướng ◄── Độ tin cậy G, κ + Chiều biên ◄┘
```
- Chiều tác động biên: với bit nhị phân là $\text{direction}_i = \bar{y}_1 - \bar{y}_0$; với toán tử là độ lệch tần suất ở top 20% (`tendency`).
- Độ tin cậy: $\kappa = \text{clip}(R^2, 0, 1)$ và $G = \text{clip}\!\left(\frac{R^2 |\rho_{\text{Gini,Perm}}|(1 - p)}{1 + \text{MAE}}, 0, 1\right)$.
- Dẫn hướng 3 chỗ:
  1. *Khởi tạo (V1a):* dịch logit xác suất lấy mẫu bit/toán tử theo $\alpha G, \beta G$.
  2. *Lai ghép:* đổi sang uniform crossover, xác suất nhận gen từ cha 1 là $\frac{f_1}{f_1 + f_2} + w_i \cdot \text{bias}$.
  3. *Đột biến:* giảm xác suất đột biến ở vị trí quan trọng theo $p^{\text{mut}}_i = \mu\big((1-\kappa) + \kappa(1 - s_i)\big)$.

### Ghi chú trình bày
- **Thao tác:** `[Trình bày cột trái cho Vanilla, rồi chỉ theo sơ đồ 4 bước và 3 toán tử dẫn hướng bên phải]`

**Lời thoại:**
Từ hai bài báo gốc, em dựng bản vanilla GA cho NB101 với 21 bit cạnh và năm toán tử nội bộ. Mỗi vòng chọn hai cha mẹ bằng đấu loại, lai ghép một điểm độc lập cho phần cạnh và toán tử, rồi đột biến 5%. Hàm query của NB101 bốc ngẫu nhiên một trong ba lần huấn luyện ở 108 epoch và trả về điểm validation làm fitness. Trên nền đó, V1 huấn luyện Random Forest trên bảng lịch sử quần thể để lấy độ quan trọng Gini hoặc Permutation, cùng chiều tác động của từng bit và tần suất toán tử ở nhóm top 20%. Hệ số tin cậy G và kappa tính từ R bình phương được đưa vào ba chỗ: ưu tiên lấy mẫu lúc khởi tạo, đổi sang lai ghép đồng đều có trọng số ở từng gen, và hạ tỷ lệ đột biến ở vị trí quan trọng để giữ cấu trúc tốt.

---

## Slide 6: Cách đo và kết quả tại thời điểm làm V1: chưa vượt Vanilla

- **Phần:** 2. Vanilla GA & V1 | **Thời lượng dự kiến:** 02:00 (~200 từ) | **Bố cục Beamer:** Trên là 2 cách đo đúng thời điểm V1 (V1a và V1b), dưới là bảng kết quả V1b 30 seed.

### Nội dung trên slide

**Cách đo ở thời điểm làm V1 (chỉ trên NB101, 108 epoch):**
- **V1a (`records*`, quần thể lớn):** `pop = 1.000` hoặc `10.000`, `10–30` thế hệ, chạy nối tiếp `vanilla → gui001..005`, ghi CSV (`val`, `test`, `R²`), chưa kiểm định thống kê.
  - *Kết quả V1a:* khởi tạo dẫn hướng kéo trung bình Gen 0 lên rõ (`0,898 → 0,925–0,928`), nhưng đỉnh cuối không vượt Vanilla (`records_g`: `0,95010` vs `records_v`: `0,95062`) và số mạng riêng giảm mạnh (`12k–15k` vs `20,2k` ở `records/`).
- **V1b (`test2_gini.ipynb`, `test2_perm.ipynb`, ngân sách nhỏ ghép cặp):** `pop = 5`, `20` thế hệ, `warmup = 1`, `elite = 1`, `tournament = 3`, $\alpha = \beta = 8$, **30 seed ghép cặp** trên 4 cấu hình (`Gini/Perm × Adaptive/Single`). Đo bằng đường cong `best_so_far` val, `best_test`, `val_test_gap`, **Wilcoxon 2 phía và 95% bootstrap CI**.

**Kết quả V1b trên 30 seed ghép cặp (NB101, 108e):**

| Cấu hình V1b (30 seed) | Vanilla Val | Guided Val | $\Delta$ Val (G − V) | 95% Bootstrap CI | W / T / L | Wilcoxon $p$ | $\Delta$ Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gini Adaptive | `0,94365` | `0,94432` | `+0,00067` | `[-0,00031, +0,00170]` | 15 / 4 / 11 | `0,354` | `+0,00079` |
| Gini Single | `0,94353` | `0,94307` | `-0,00046` | `[-0,00152, +0,00060]` | 11 / 5 / 14 | `0,458` | `-0,00055` |
| Perm Adaptive | `0,94402` | `0,94326` | `-0,00077` | `[-0,00192, +0,00035]` | 11 / 3 / 16 | `0,244` | `-0,00069` |
| **Perm Single** | `0,94488` | `0,94363` | **`-0,00124`** | **`[-0,00238, -0,00011]`** | 7 / 4 / 19 | **`0,0462`** | `-0,00132` |

*Lưu ý ở thời điểm V1:* Thử đơn lẻ ở `seed = 42` từng tưởng thắng (`0,9455–0,9471` vs Vanilla `0,9444`), nhưng sang 30 seed thì **0/4 cấu hình thắng có ý nghĩa** (`Perm Single` thua có ý nghĩa).

### Ghi chú trình bày
- **Thao tác:** `[Nêu nhanh kết quả V1a ở trên, sau đó chỉ vào cột hiệu Val và p-value trong bảng 30 seed]`

**Lời thoại:**
Ở thời điểm làm V1, toàn bộ thí nghiệm mới chạy trên NB101 mốc 108 epoch và chia làm hai giai đoạn đo. Ở V1a, em chạy quần thể lớn từ một nghìn đến mười nghìn cá thể, nối tiếp nhau từ vanilla sang các lượt dẫn hướng và đọc nhật ký CSV. Kết quả là khởi tạo có dẫn hướng kéo điểm trung bình thế hệ không tăng gần 3 điểm phần trăm, nhưng đỉnh cuối không vượt vanilla trong khi số kiến trúc duy nhất giảm mạnh vì hội tụ sớm. Sang V1b, em đưa về ngân sách nhỏ 5 cá thể trong 20 thế hệ, chạy 30 seed ghép cặp và kiểm định bằng Wilcoxon cùng khoảng tin cậy bootstrap. Một chi tiết đáng chú ý là lúc chạy thử đơn lẻ ở seed 42, cả bốn cấu hình dẫn hướng đều cao hơn vanilla, rất dễ tạo cảm giác thành công. Nhưng sang đủ 30 seed như trên bảng, không cấu hình nào thắng có ý nghĩa thống kê: ba cấu hình cho hiệu âm, riêng Permutation fit một lần còn thua vanilla có ý nghĩa với p bằng 0,046.

---

## Slide 7: Nguyên nhân khiến V1 không hoạt động như kỳ vọng

- **Phần:** 2. Vanilla GA & V1 | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** 3 cột nguyên nhân (Dữ liệu & tin cậy | Cài đặt & toán tử | Thiết kế cơ chế) dẫn xuống thanh mục tiêu V2.

### Nội dung trên slide

**1. Rò rỉ dữ liệu và sụp hệ số tin cậy $\kappa$:**
- Elites bị ghi lặp vào lịch sử sau mỗi thế hệ; chia 80/20 không gom nhóm gây rò rỉ ở quần thể lớn ($R^2$ ảo `0,95–0,97`).
- Ở `pop = 5, warmup = 1` (9 mạng riêng), tập test 20% chỉ còn **2 mẫu** ⇒ $R^2 \le 0 \Rightarrow \kappa = 0$ ở đa số seed (**25/30** seed tập `primary`, **10/10** ở `pilot2`).

**2. Lỗi cài đặt và đánh tráo toán tử:**
- Bug kiểu dữ liệu trong `guided_crossover` (`nb101.py`): so sánh ký tự `'0'/'1'` với số nguyên `0/1` luôn trả về `False`, làm bias FI ở 21 bit **luôn bằng 0**.
- Ngay cả khi $\kappa = 0$, V1 vẫn đổi lai ghép 1 điểm sang uniform crossover từng bit, phá mạch kết nối và kéo tỷ lệ mạng hợp lệ từ **`76,1%` xuống `70,0%`**.

**3. Thiết kế toán tử dễ nhiễu và giảm đa dạng:**
- Hiệu ứng biên không co rút ở cỡ mẫu nhỏ; chia chuẩn hóa theo `max` để một đặc trưng nổi trội đè bẹp các vị trí còn lại.
- Giảm đột biến đối xứng $p^{\text{mut}} \in [0, \mu]$ khóa cứng cả những gen đang xấu.
- Lấy mẫu 21 bit độc lập rồi lọc theo trần $\le 9$ cạnh gây tỷ lệ loại bỏ cao.

**Mục tiêu chuyển sang V2:** sửa sạch rò rỉ và lỗi cài đặt, bảo đảm khi mất tín hiệu thuật toán hồi về đúng Vanilla từng bit.

### Ghi chú trình bày
- **Thao tác:** `[Đi theo 3 nhóm lỗi từ trái sang phải, dừng rõ ở con số 2 mẫu test, 25/30 seed kappa = 0 và bug so sánh kiểu dữ liệu]`

**Lời thoại:**
Rà lại mã nguồn và nhật ký V1, thất bại đến từ ba nhóm nguyên nhân. Thứ nhất là rò rỉ dữ liệu: elites được ghi lặp qua từng thế hệ mà hàm chia 80/20 không gom nhóm theo kiến trúc, nên quần thể lớn cho R bình phương ảo cao; còn ở ngân sách nhỏ sau một thế hệ khởi động, tập test chỉ còn hai mẫu khiến R bình phương âm và kappa bằng 0 ở 25 trên 30 seed. Thứ hai là lỗi cài đặt: hàm lai ghép bit so sánh ký tự với số nguyên nên trọng số phần cạnh luôn bằng 0, và kể cả khi kappa bằng 0, V1 vẫn đổi lai ghép một điểm sang lai ghép đồng đều làm tỷ lệ mạng hợp lệ tụt từ 76% xuống 70%. Thứ ba, chuẩn hóa theo giá trị lớn nhất, không co rút nhiễu và giảm đột biến đối xứng làm khóa cứng cả các gen xấu. V2 được viết để sửa dứt điểm ba nhóm lỗi này.

---

## Slide 8: V2: Dịch chuyển log-odds có kiểm soát và sàng lọc toàn mạng

- **Phần:** 3. Chuỗi cải tiến (V2) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Sơ đồ luồng + công thức log-odds ở trên, 2 cột ở dưới (Cơ chế sửa V1 | Cách đo ở thời điểm V2).

### Nội dung trên slide

**Quy trình V2 (`addons/guided_v2.py`, giữ nguyên mã V1 làm đối chứng):**
```text
Archive không lặp ──► GroupKFold CV Spearman (c_t) + EB Shrinkage (θ) + Mean-norm (m)
                                          │
                                          ▼
      Log-odds bị chặn:  ℓ = clip(gain · a_t · c_t · m · θ,  -ln 3,  +ln 3)
                                          │
      ┌───────────────┬───────────────────┼───────────────────┐
      ▼               ▼                   ▼                   ▼
  imm (DP ≤9)   mut [0.5μ, 2μ]      adapt (Hamming)     screen (RF pool ≤12)
```

**Cột trái: Cách giải quyết lỗi của V1**
- Mọi toán tử chuyển thành dịch chuyển log-odds quanh Vanilla; khi $\ell = 0$ khớp Vanilla từng bit (tỉ số odds tối đa 3:1).
- Gộp archive không lặp, tính độ tin cậy bằng `GroupKFold` CV Spearman $c_t = \max(0, \rho_{\text{CV}})\frac{n}{n+20}$, co rút Empirical-Bayes (`eb_shrink`), chuẩn hóa độ quan trọng theo trung bình nhóm.
- Thêm 4 cơ chế: nhập cư lấy mẫu DP đúng ràng buộc $\le 9$ cạnh (`imm`), đột biến bất đối xứng `[0,5μ, 2,0μ]` (`mut`), giảm dần theo độ đa dạng Hamming (`adapt`), và **sàng lọc toàn mạng bằng RF** trên pool tối đa 12 con (`screen`).

**Cột phải: Cách đo tại thời điểm làm V2**
- NB101 (`108e`), `pop = 5`, `20` gen = **9 calls chung + 76 calls nhánh**.
- Tập seed tách rời hoàn toàn: `check0` (n=10 kiểm tra khớp Vanilla), `pilot1/2` (n=10), `dev1`, `dev2`, `dev_b`, `primary` và `diag1` (mỗi tập n=30 seed riêng).
- Đo `final_best_so_far_val`, `AUC`, `selected_test` (chỉ báo cáo), độ đa dạng, thời gian chạy, Wilcoxon + **Holm-Bonferroni** + 20.000 bootstrap; thêm log chi tiết từng ứng viên và pool ở `diag1`.

### Ghi chú trình bày
- **Thao tác:** `[Chỉ công thức log-odds ở trên, điểm nhanh 4 biến thể và nhấn vào bước tách tập seed ở cột phải]`

**Lời thoại:**
Sang V2, em giữ nguyên mã gốc làm đối chứng và thiết kế lại các toán tử theo dạng dịch chuyển log-odds quanh bản vanilla. Cách làm này bảo đảm khi độ tin cậy bằng không thì thuật toán khớp vanilla từng bit, còn biên độ dịch chuyển bị chặn ở log 3 để tránh mất đa dạng. Thay cho kiểu chia 80/20 bị rò rỉ, V2 khử lặp bảng lịch sử, tính độ tin cậy bằng Spearman kiểm chứng chéo theo nhóm, co rút nhiễu bằng Empirical-Bayes và chuẩn hóa theo trung bình. Ở tầng sinh con, em bổ sung lấy mẫu nhập cư bằng quy hoạch động để đúng trần chín cạnh, đột biến bất đối xứng, giảm dẫn hướng khi quần thể bớt đa dạng, và thử sàng lọc toàn mạng bằng Random Forest chọn hai con từ nhóm 12 ứng viên. Cách đo ở thời điểm V2 cũng chặt hơn hẳn: vẫn trên NB101 với 76 lần đánh giá nhánh, nhưng em tách rạch ròi các tập seed thăm dò, phát triển và kiểm chứng độc lập 30 seed, kèm hiệu chỉnh Holm-Bonferroni.

---

## Slide 9: Kết quả V2 và chẩn đoán `diag1`: trùng lặp lên tới 88%

- **Phần:** 3. Chuỗi cải tiến (V2) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** 2 cột (Trái: kết quả V2 qua các tập seed; Phải: bảng tỷ lệ trùng lặp `diag1` để tự vẽ biểu đồ cột + 4 phát hiện).

### Nội dung trên slide

**Cột trái: Kết quả V2 so với Vanilla (NB101, 76 calls nhánh)**

| Tập chạy (n) | Nhánh đại diện V2 | $\Delta$ Val vs Vanilla | Holm $p$ | Thời gian/lượt |
| :--- | :--- | :---: | :---: | :---: |
| `check0` (10) | `v2_imm_mut` ($\alpha=\beta=0$) | `0,00000` (10/10 hòa) | `1,000` | `0,03s` |
| `dev1` (30) | `v2_imm_mut@gini` | `+0,00036` | `1,000` | `5,63s` |
| `dev_b` (30) | `v2_screen_adapt@gini` | `+0,00117` *(tín hiệu dev)* | `0,050` | `6,69s` |
| **`primary` (30)** | **`v2_screen_adapt@gini`** | **`-0,00021` *(gãy ở test độc lập)*** | **`1,000`** | **`6,91s`** |
| **`diag1` (30)** | **`v2_screen@gini`** | **`-0,00358` *(thua rõ)*** | **`0,00038`** | **`6,36s`** |

*(Vanilla mất `0,03–0,05s`/lượt; V2 tốn hơn ~200× thời gian CPU nhưng không thắng được trên tập độc lập.)*

**Cột phải: Chẩn đoán mức ứng viên và pool (`diag1`, n = 30)**

| Nhánh trong `diag1` | Trùng đẳng cấu | Số mạng riêng | Lặp tối đa 1 mạng |
| :--- | :---: | :---: | :---: |
| `vanilla` | **72,8%** | 23,1 | 29,8 lần |
| `v2_imm_mut@gini` | **58,2%** | 34,5 | 23,1 lần |
| `v2_screen_adapt@gini` | **81,9%** | 16,0 | 40,9 lần |
| `v2_screen@gini` | **88,3%** | 10,9 | 50,4 lần |

1. **Lãng phí trùng lặp đẳng cấu:** ở Vanilla, chuỗi thô chỉ trùng `42,5%`, thêm **`30,3` điểm %** trùng do đẳng cấu và cắt nút chết.
2. **RF sàng lọc khuếch đại trùng lặp:** pool có `73,2%` ứng viên trùng nhưng RF chọn mạng cũ tới **`89,9%`** số lần.
3. **Gen chết phá đặc trưng thô:** **`97,5%`** genome có nút chết (trung bình chỉ còn **`2,49 / 5`** nút sống).
4. **Winner's Curse:** điểm 1 lần đo cao hơn điểm thật trung bình 3 lần tới `+0,0025..+0,0031`.

### Ghi chú trình bày
- **Thao tác:** `[So hai dòng dev_b và primary ở bảng trái, rồi chỉ bảng tỷ lệ trùng lặp bên phải và nhấn vào 72,8% và 88,3%]`

**Lời thoại:**
Kết quả V2 cho thấy rõ giá trị của việc tách tập seed kiểm chứng. Ở check0, khi tắt trọng số, V2 khớp vanilla tròn 10 trên 10 seed. Trên tập dev_b, nhánh sàng lọc có thích nghi nhỉnh hơn vanilla hơn 0,1 điểm phần trăm, nhưng sang tập độc lập primary 30 seed lại quay đầu âm và chậm hơn vanilla khoảng 200 lần. Em chạy lượt chẩn đoán diag1 để tìm nguyên nhân. Bảng bên phải cho thấy trong 76 lần đánh giá, ngay bản vanilla đã trùng đẳng cấu tới 72,8%, chỉ khám phá khoảng 23 mạng riêng, và gần một phần ba số trùng đến từ đẳng cấu và cắt nút chết. Khi thêm Random Forest sàng lọc mà chưa khử trùng, mô hình chấm điểm cao cho chính các mạng cũ trong archive, đẩy tỷ lệ trùng lên 88,3%. Ngoài ra, 97,5% bộ gen có nút chết khiến đặc trưng thô trên 21 bit nhiễu nặng.

---

## Slide 10: V3: Khử trùng đẳng cấu D1 và các nhánh mở rộng

- **Phần:** 3. Chuỗi cải tiến (V3) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Sơ đồ luồng D1 ở trên (TikZ), 2 cột ở dưới (4 nhóm mở rộng thử trên D1 | Cách đo ở thời điểm V3).

### Nội dung trên slide

**Cơ chế cốt lõi V3: Khử trùng đẳng cấu D1 (`v3_dedup: k=1, m=6`, không dùng surrogate)**
```text
Cha mẹ (Vanilla) ──► Lai ghép & đột biến m=6 lần (pool 12 con)
                                    │
                                    ▼
             ModelSpec (cắt nút chết) ──► WL Canonical Hash
                                    │
                                    ▼
       Chọn 2 con đầu tiên chưa từng đánh giá (count < k=1) ──► Đánh giá val
             (nếu thiếu <2 con mới: fallback chọn con ít bị đánh giá nhất)
```

**Cột trái: Các nhánh mở rộng ghép thêm lên D1 để kiểm định**
- Quét ngưỡng lặp `kstudy`: thử $k \in \{1, 2, 3, 5, \infty\}$ ($k = \infty$ là đối chứng sinh pool 12 con nhưng không lọc trùng).
- Ghép FI & đa dạng (`dev3`): `D2` (FI V2 + D1) và `D3` (suất 1 theo D1, suất 2 loại 30% thấp nhất theo RF rồi chọn xa nhất trên 7 đặc trưng cấu trúc).
- Tìm láng giềng (`dev_nb`): `N1, N2` (suất 2 chọn láng giềng 1-edit chưa thấy của mạng tốt nhất).
- RF cấu trúc 19 chiều (`dev_A`): tạo 19 đặc trưng sau cắt tỉa (`v3_struct`), fit RF 200 cây online (chỉ bật khi OOF Spearman $\ge 0,30$): `A1` loại 50% cuối, `A2` lấy top 2.

**Cột phải: Cách đo tại thời điểm làm V3**
- NB101 (`108e`), vẫn `pop = 5`, `9` calls chung + `76` calls nhánh.
- Nâng mạnh cỡ mẫu trên các tập seed tách rời: `kstudy` (n=100), `dev3` & `dev_nb` (n=40), `dev_A` (n=60), **`primary_v3` (n=75)** và **`confirm_v3` (n=75)**.
- Quy tắc quyết định khóa trước (`v3_decide.py`): thắng khi $\Delta \text{obs\_val} \ge +0,001$, 95% CI $> 0$, Holm $p < 0,05$; chỉ `ADVANCE` khi thắng **4/4 đối thủ**. Biến thể trên D1 phải qua `Claim A` (hơn $\ge +0,001$ ở 76 calls) hoặc `Claim B` (60 calls không kém 76 calls).
- Bổ sung hậu kiểm **Oracle 3-repeat** (`v3_report.py`, có unit test cấm đưa vào tìm kiếm).

### Ghi chú trình bày
- **Thao tác:** `[Lần theo sơ đồ D1 ở nửa trên, nêu nhanh 4 nhóm mở rộng bên trái rồi chốt quy tắc quyết định bên phải]`

**Lời thoại:**
Từ chẩn đoán ở V2, sang V3 em bỏ mô hình dự đoán và xử lý thẳng bài toán trùng lặp bằng cơ chế D1. Với mỗi cặp cha mẹ, thuật toán dùng đúng lai ghép và đột biến của vanilla sinh nhóm 12 con, chuyển qua ModelSpec để cắt nút chết rồi băm bằng mã đẳng cấu Weisfeiler-Lehman. D1 duyệt theo thứ tự và lấy hai ứng viên đầu tiên chưa từng đánh giá. Tiếp theo, em thử ghép bốn hướng mở rộng lên D1: Feature Importance kiểu V2, sàng lọc đa dạng, tìm láng giềng 1-edit, và Random Forest học trên 19 đặc trưng cấu trúc sau cắt tỉa. Ở thời điểm V3, cỡ mẫu tăng lên 60 đến 100 seed tách rời, có kịch bản quyết định khóa trước với biên thắng 0,001, và bổ sung hậu kiểm bằng điểm trung bình ba lần huấn luyện tách khỏi vòng tìm kiếm.

---

## Slide 11: Kết quả V3: D1 thắng cả 4 đối thủ nhưng kiểm toán lộ 3 vấn đề

- **Phần:** 3. Chuỗi cải tiến (V3) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Trên là bảng `primary_v3` và `confirm_v3`, dưới là 2 ý kết luận V3 và 3 điểm hở từ audit.

### Nội dung trên slide

**Đối đầu D1 (`v3_dedup: k=1, m=6`) với 4 đối thủ (`primary_v3` & `confirm_v3`, mỗi lượt n = 75):**

| Đối thủ (D1 − Đối thủ) | `primary_v3` $\Delta$ Obs Val | Holm $p$ | Oracle $\Delta$ True Val | `confirm_v3` $\Delta$ Obs Val | Holm $p$ | Oracle $\Delta$ True Val |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| vs `vanilla` | **`+0,00229`** | `1,4e-08` | `+0,00174` | **`+0,00174`** | `7,2e-06` | `+0,00167` |
| vs `V1 (existing_single)` | **`+0,00277`** | `5,7e-10` | `+0,00214` | **`+0,00125`** | `0,0019` | `+0,00120` |
| vs `v2_imm_mut@gini` | **`+0,00199`** | `1,4e-08` | `+0,00133` | **`+0,00129`** | `0,0006` | `+0,00125` |
| vs `v2_screen_adapt@gini` | **`+0,00267`** | `6,4e-10` | `+0,00205` | **`+0,00225`** | `8,2e-07` | `+0,00195` |

- `kstudy` (n=100): `k = 1` dẫn đầu (`+0,00212` obs val, `+0,00184` oracle val; trùng lặp giảm `72,8% → 12,5%`, `67,3` mạng riêng); đối chứng `k = ∞` hòa Vanilla (`+0,00014`, `p = 0,708`).
- Mọi nhánh ghép thêm đều trượt cả Claim A và Claim B: `D2` (`-0,00010`), `D3` (`+0,00035`), `N1/N2` (`+0,00008 / +0,00033`), `A1/A2` (`+0,00011 / +0,00009`, dù RF cấu trúc đạt OOF Spearman `0,673–0,683`). ⇒ **Chốt V3 = D1** (`~0,2s`/lượt so với `6–7s` của V2).

**Ba vấn đề phát hiện khi kiểm toán V3 (`01_v3_audit.md` → mở sang V4):**
1. **Thiếu đối chứng `Cached Vanilla`:** Vanilla ở V3 không lưu cache kết quả cũ, nên chưa tách được lợi ích của việc né trùng với hiệu ứng lấy mẫu lại nhiễu.
2. **Winner's Curse tăng trên D1:** chọn max trong ~75 lần đo 1-trial làm độ ảo lên `+0,0032..+0,0035` và `selection_loss ~0,0013–0,0014`.
3. **Đề xuất thừa & câu hỏi về đặc trưng cấu trúc:** bộ gen 21 bit vẫn sinh nhiều bản sao sau cắt tỉa; chưa rõ vì sao RF cấu trúc đạt Spearman `0,68` nhưng gắn lên D1 vẫn không tăng điểm.

### Ghi chú trình bày
- **Thao tác:** `[Chỉ 4 hàng thắng ở cả primary_v3 và confirm_v3, điểm nhanh các nhánh mở rộng đều trượt, rồi nhấn 3 điểm hở ở cuối slide]`

**Lời thoại:**
Kết quả V3 tạo bước tiến rõ đầu tiên. Ở lượt quét ngưỡng lặp trên 100 seed, mức k bằng 1 hạ tỷ lệ trùng từ 72,8% xuống 12,5% và vượt vanilla rõ rệt, trong khi k bằng vô cùng hòa vanilla, chứng tỏ lợi ích đến từ chính bước lọc trùng. Trên cả hai lượt đối đầu độc lập primary V3 và confirm V3 (mỗi lượt 75 seed), D1 vượt cả bốn đối thủ trên điểm quan sát lẫn điểm hậu kiểm trung bình ba lần, chỉ mất 0,2 giây mỗi lượt. Ngược lại, mọi nhánh ghép thêm lên D1 đều trượt tiêu chí khóa trước nên V3 chốt ở nguyên bản D1. Tuy vậy, kiểm toán V3 để lộ ba điểm hở: vanilla chưa có cache nên chưa tách sạch bản chất của D1; D1 có Winner's Curse khoảng 0,33 điểm phần trăm; và chưa rõ vì sao RF cấu trúc đạt Spearman 0,68 nhưng chưa cải thiện được D1.

---

## Slide 12: V4.1–V4.3: Tách bản chất D1, xác minh cuối và đột biến chuẩn hóa

- **Phần:** 3. Chuỗi cải tiến (V4) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Trên là 2 hình V4.1 cạnh nhau (`best_vs_calls.png` | `best_vs_unique.png`), dưới là bảng tóm tắt V4.1–V4.3.

### Nội dung trên slide

**Kỷ luật đo ở thời điểm V4:** Preregistration khóa SHA-256 trước khi chạy; tách 3 tầng bằng chứng (Confirmatory / Exploratory / Post-hoc); tiêu chí chính là **`true 3-repeat val`** (hậu kiểm); 20.000 bootstrap + Holm-Bonferroni; biên tương đương $\pm 0,001$ (V4.1) và $\pm 0,0005$ (V4.2, V4.3).

**Hình ảnh có sẵn (xếp 2 hình cạnh nhau ở nửa trên):**
- Trái: `\includegraphics{v4/results/v4_1/figures/best_vs_calls.png}` *(D1 vs Cached Vanilla theo số calls)*
- Phải: `\includegraphics{v4/results/v4_1/figures/best_vs_unique.png}` *(D1 vs Cached Vanilla theo số mạng riêng)*

| Pha (n seed) | Câu hỏi kiểm định | Kết quả chính (95% CI, Holm $p$) | Kết luận pha |
| :--- | :--- | :--- | :--- |
| **V4.1** (75) | D1 vs `Cached Vanilla` ở **76 calls** và **76 mạng riêng** | 76 calls: **`+0,00347`** (`3,7e-11`, true `+0,00226`)<br>76 unique: **`-0,00004`** (`[-0,00057,+0,00049]`, `0,94`) | D1 thắng nhờ khám phá nhiều mạng riêng trong cùng số calls; Cached phải chạy ~10× số thế hệ (`219` vs `23` gen) |
| **V4.2** (75) | Trích `8/76` calls xác minh top 4 cuối (`B_distinct`, `B_requery` vs `C`) | `B_distinct`: **`+0,00089`** (`1,2e-5`, WC `0,00335→0`)<br>`B_requery`: **`+0,00056`** (`0,0054`, WC `→0,00123`) | Cắt mạnh Winner's Curse và vượt `C`, nhưng mức tăng thực tế nhỏ (`B_requery` vs `C_mean`: `p=0,068`) |
| **V4.3** (180) | Đột biến trực tiếp trên đồ thị đã cắt tỉa (`canonical_mut` vs `raw_d1`) | Hiệu suất mạng mới/đề xuất: **`-19,4%`** (`1,8e-12`)<br>True val: `-0,000339` (`[-0,000745, +0,000062]`) | **THẤT BẠI:** mất *neutral drift* của gen ẩn nên đề xuất kém đa dạng và trượt chuẩn không-kém-hơn |

### Ghi chú trình bày
- **Thao tác:** `[So hai biểu đồ V4.1 ở nửa trên, sau đó tóm gọn V4.2 và V4.3 trong bảng dưới]`

**Lời thoại:**
Pha V4 áp dụng preregistration khóa mã băm trước khi chạy và lấy điểm validation trung bình ba lần làm tiêu chí chính. Ở V4.1, hai đồ thị phía trên tách bạch bản chất D1 so với vanilla có lưu cache. Trên cùng 76 lần gọi ở hình trái, D1 vượt bản có cache rõ rệt; còn khi ép cả hai đánh giá đủ 76 mạng riêng ở hình phải, hai đường gần như trùng nhau nhưng bản có cache phải chạy gần 220 thế hệ so với 23 thế hệ của D1. Sang V4.2, trích 8 trên 76 lần gọi để đo lặp bốn ứng viên dẫn đầu giúp cắt mạnh Winner's Curse và vượt bản tìm kiếm thuần, nhưng mức tăng chỉ khoảng nửa phần nghìn. Đến V4.3 trên 180 seed, đột biến trực tiếp trên đồ thị chuẩn hóa làm hiệu suất sinh mạng mới giảm 19,4% và trượt chuẩn tương đương, vì bỏ gen ẩn làm mất độ trôi trung tính giúp quần thể thoát vùng kẹt.

---

## Slide 13: V4.4 & Gate 0/01: Hard-veto SAFI bị bác bỏ ở 9/9 bài toán

- **Phần:** 3. Chuỗi cải tiến (V4) | **Thời lượng dự kiến:** 02:00 (~200 từ) | **Bố cục Beamer:** Trên là quy trình 2 bước V4.4 → Gate 0/01 và ngưỡng GO/NO-GO, dưới là bảng kết quả 9 bài toán.

### Nội dung trên slide

**Quy trình kiểm định SAFI (Structure-Aware Feature Importance) trước khi chạy online:**
- **V4.4 (Ngoại tuyến 423.624 mạng NB101, 100k fit / 42k tune / 42k holdout):** RF 19 đặc trưng cấu trúc đạt holdout **AUC `0,9652`**, **false-veto `0/4.290`** tại ngưỡng OOF `q30` (qua cổng ngoại tuyến), nhưng `Raw RF` thắng ở cả 4 chỉ số (`AUC 0,9827`, `Spearman 0,9288` vs `0,8869`).
- **Gate 0 & Gate 01 (Phát lại không tốn query mới trên các pool D1):**
  - Ngưỡng khóa trước: `Recoverable-call share` $\ge 15\%$ là **GO**, $< 10\%$ là **NO-GO**; `Spearman trong pool` $\ge 0,30$; `elite false-veto` $\le 2\%$.
  - Sửa lỗi dữ liệu NB201 ở Gate 01: phát hiện và sửa bug chia 100 khiến 341–347 mạng đứt mạch ($\le 1\%$) từng thành "tinh hoa giả", rồi chạy lại sạch cả 9 bài toán (180 seed/bài toán, nhóm `N ∪ H`).

**Kết quả phát lại Gate 0 và Gate 01 (`N ∪ H`, 180 seed/bài toán):**

| Tập / Bài toán | Recoverable / 68 calls | SAFI Spearman | Raw RF Spearman | Elite False-Veto | Phán quyết |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gate 0:** NB101 V4.3 (180 seed) | **`0,261%`** | `0,678` | `0,752` | `0 / 720` | **NO-GO** |
| **Gate 01:** NB101 `4e / 12e / 36e / 108e` | **`0,5% – 1,0%`** | `0,456 – 0,615` | `0,617 – 0,672` | `0 / 1.912` | **NO-GO (4/4)** |
| **Gate 01:** NB201 `12e` (C10 / C100 / IN16) | **`1,9% – 2,5%`** | `0,391 – 0,455` | `0,677 – 0,708` | `0 / 1.729` | **NO-GO (3/3)** |
| **Gate 01:** NB201 `200e` (C100 / IN16) | **`1,0% – 1,5%`** | `0,607 – 0,618` | `0,692 – 0,711` | `0 / 1.149` | **NO-GO (2/2)** |

*Chẩn đoán mức lời gọi (Gate 0):* có **`27,5%`** lời gọi dưới `0,9286` (call-level AUC **`0,927`**), nhưng ngưỡng loại cứng toàn cục `q30` quá thấp so với quần thể GA đã tiến hóa nên chỉ kích hoạt `0,317%` số lần gọi.

### Ghi chú trình bày
- **Thao tác:** `[Tóm tắt V4.4 ở phần trên, sau đó đối chiếu cột Recoverable dưới 2,5% với cột SAFI Spearman 0,39–0,68 trong bảng]`

**Lời thoại:**
Ở V4.4 cùng Gate 0 và Gate 01, em kiểm tra khả năng dùng mô hình cấu trúc SAFI để loại cứng ứng viên kém trước khi đánh giá. Ngoại tuyến trên NB101, RF học từ 19 đặc trưng cấu trúc đạt AUC 0,965 và không loại nhầm ứng viên xuất sắc nào, dù kém đặc trưng thô khi huấn luyện trên 100 nghìn mẫu. Thay vì chạy online ngay, em phát lại không tốn query trên 255 luồng D1 ở Gate 0 rồi mở rộng ra chín bài toán ở Gate 01 sau khi phát hiện và sửa lỗi chia đơn vị phần trăm ở NB201. Kết quả trên bảng hoàn toàn dứt khoát: tỷ lệ lời gọi xấu cứu được chỉ từ 0,26% đến 2,5%, thua xa ngưỡng 10% nên cả chín bài toán đều NO-GO. Mô hình vẫn xếp hạng tốt trong pool với Spearman 0,39 đến 0,68 và AUC nhận diện ca yếu 0,927, nhưng ngưỡng loại cứng toàn cục q30 quá thấp so với quần thể GA đã chọn lọc.

---

## Slide 14: Ba phát hiện từ V4 mở hướng thiết kế V5

- **Phần:** 3. Chuỗi cải tiến (V4 → V5) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** 2 cột (Trái: ý bão hòa trần + bảng `struct vs raw` ở `n = 20..150`; Phải: hình có sẵn `nb201_scatter_cifar100.png` + bảng Multi-Fidelity).

### Nội dung trên slide

**Cột trái: Bão hòa trần NB101 và nghịch đảo cỡ mẫu trực tuyến**
- **1. NB101 (`108e`) đã sát trần:** riêng D1 đạt `0,943` (**Top `0,26%`** trong 423k mạng; đỉnh `0,95055`), dư địa `~0,0075` gần bằng nhiễu 1 lần đo (`SD = 0,0025`) ⇒ cần thêm NB201 (dải điểm rộng ~10×) và đo tốc độ hội tụ.
- **2. Nghịch đảo ở cỡ mẫu online (`n = 20..150`, không dùng prior ngoài):**
  *(Spearman trung bình 10 lần lặp; có thể vẽ biểu đồ đường từ bảng này)*

| Bài toán (dữ liệu sạch) | `n = 20` (`struct` vs `raw`) | `n = 40` | `n = 80` | `n = 150` |
| :--- | :---: | :---: | :---: | :---: |
| NB101 `CIFAR-10 / 108e` | **`0,615`** vs `0,365` (`+0,250`) | **`0,701`** vs `0,429` | **`0,695`** vs `0,446` | **`0,772`** vs `0,563` |
| NB201 `CIFAR-100 / 200e` | **`0,663`** vs `0,388` (`+0,275`) | **`0,749`** vs `0,511` | **`0,794`** vs `0,626` | **`0,817`** vs `0,711` |
| NB201 `IN16-120 / 200e` | **`0,661`** vs `0,423` (`+0,238`) | **`0,784`** vs `0,561` | **`0,800`** vs `0,662` | **`0,821`** vs `0,738` |

**Cột phải: Đòn bẩy Multi-Fidelity từ kho dữ liệu Gate 01**
- Hình có sẵn: `\includegraphics{eda_results/figures/nb201_scatter_cifar100.png}` *(12e vs 200e, $\rho = 0,823$)*

| Cặp độ trung thực (`Low → High`) | Rẻ hơn | $\rho$ toàn cục | Top-1% `recall@20%` |
| :--- | :---: | :---: | :---: |
| NB101 `36e → 108e` | **3,0×** | `0,905` | **`100,0%`** |
| NB201 `C100 12e → 200e` | **16,7×** | `0,823` | **`90,6%`** |
| NB201 `IN16 12e → 200e` | **16,7×** | `0,824` | **`94,3%`** |

### Ghi chú trình bày
- **Thao tác:** `[Chỉ bảng nghịch đảo n=20..150 bên trái, rồi chỉ đồ thị scatter 12e vs 200e và cột recall@20% bên phải]`

**Lời thoại:**
Từ dữ liệu V4, ba phát hiện thực nghiệm dẫn thẳng sang thiết kế V5. Thứ nhất, NB101 ở 108 epoch đã sát trần vì riêng D1 chạm nhóm 0,26% đứng đầu, dư địa còn lại gần bằng nhiễu đo; sang NB201 dải điểm rộng gấp mười lần nên dễ phân tách thuật toán hơn. Thứ hai, đặc trưng thô thắng ở V4.4 chỉ vì được học ngoại tuyến trên 100 nghìn mẫu đủ để thuộc bảng tra. Khi đo lại ở cỡ mẫu trực tuyến thật của GA từ 20 đến 150 mạng, thế trận đảo ngược: đặc trưng cấu trúc vượt đặc trưng thô từ 0,14 đến 0,28 điểm Spearman trên cả ba bài toán. Thứ ba, kho đa epoch sạch từ Gate 01 cho thấy đo ngắn ở 12 hoặc 36 epoch rẻ hơn 3 đến 16,7 lần, nhưng giữ top 20% ở mức ngắn đã giữ trúng 91% đến 100% nhóm 1% mạng giỏi nhất.

---

## Slide 15: V5: Multi-Fidelity xen kẽ D1 và xếp hạng pool trực tuyến

- **Phần:** 3. Chuỗi cải tiến (V5) | **Thời lượng dự kiến:** 02:00 (~200 từ) | **Bố cục Beamer:** Sơ đồ chu trình `v5b_struct_low` ở trên (TikZ), 2 cột ở dưới (2 đòn bẩy 100% online | Quy trình 2 pha & 8 nhánh).

### Nội dung trên slide

**Chu trình hoạt động của `v5b_struct_low` (100% trực tuyến, trần cố định $76 \times E_{\text{high}}$):**
```text
[Init chung 10 mạng] ──► Đo E_low ──► Thăng hạng top 2 ──► [High-Archive]
        │                                                       ▲
        ▼                                                       │ (cuối mỗi cycle:
[Pop 10 Aging FIFO] ──► TCMD1 sinh pool 24 mạng mới             │  thăng hạng top 2
        ▲                      │                                │  chưa đo E_high)
        │                      ▼                                │
   Đo E_low (2 mạng) ◄── ExtraTrees(struct) trên Low-Archive ───┤
        │                chọn: 1 argmax UCB (μ+0,5σ) + 1 random │
        └────────────────────► [Low-Archive] ───────────────────┘
```

**Cột trái: Cách V5 giải quyết vấn đề của V4**
- Bỏ hẳn dữ liệu ngoại tuyến và hard-veto: `ExtraTrees` (100 cây) chỉ học online từ `Low-Archive` (refit mỗi 2 batch).
- Tinh gọn đặc trưng cấu trúc bất biến: `19d struct_active` cho NB201 (chỉ đếm cạnh hoạt động, vẫn giữ full string cho D1 do hiệu ứng `BatchNorm2d`); `9d invariant` cho NB101 (bỏ 10 cột phụ thuộc đánh số nút).
- Chống sụp đa dạng (bài học V2): pool D1 lớn ($M = 24$), quần thể Aging FIFO (`pop = 10`), chọn lai **`1 argmax UCB + 1 ngẫu nhiên`**.
- Quy mô sàng lọc trong cùng $76 \times E_{\text{high}}$: NB201 **`360L + 54H`** (`15.120e ≤ 15.200e`); NB101 **`112L + 38H`** (`8.136e ≤ 8.208e`).

**Cột phải: Quy trình 2 pha khóa chặt ở thời điểm V5**
- **Pilot (`n = 20`, 480 lượt):** chọn lịch xen kẽ (`interleaved`) thay cho 2-stage, thêm nhánh `v5b_struct_low` để tách rõ tầng 0 với tầng 2 Cross-Fidelity (`v5c`).
- **Khóa Preregistration (`21/21` file SHA-256) → Confirmatory (`n = 180` seed mới × 8 nhánh × 3 bài toán = `4.320` lượt):** `vanilla`, `d1`, `random_mf`, `v5a_raw`, `v5a_struct`, `v5b_interleaved`, `v5b_struct_low`, `v5c`.

### Ghi chú trình bày
- **Thao tác:** `[Lần theo vòng mũi tên từ Init 10 → pool 24 → ExtraTrees UCB + 1 random → Promote top 2, rồi chốt quy mô 4.320 lượt ở cột phải]`

**Lời thoại:**
V5 bỏ hoàn toàn dữ liệu ngoại tuyến và lọc cứng, ghép hai cơ chế 100% trực tuyến trên nền D1 và quần thể Aging FIFO 10 cá thể. Theo sơ đồ trên, đầu tiên thuật toán đo 10 mạng khởi tạo chung ở epoch thấp và thăng hạng hai mạng tốt nhất lên mức cao. Trong mỗi chu kỳ, GA sinh 24 ứng viên mới qua bộ lọc D1. Mô hình ExtraTrees 100 cây tự học trực tuyến từ lịch sử mức thấp trên các đặc trưng bất biến tinh gọn (9 đặc trưng cho NB101, 19 đặc trưng cạnh hoạt động cho NB201) rồi chấm UCB bằng trung bình cộng 0,5 độ lệch chuẩn. Để giữ đa dạng, mỗi lô hai ứng viên luôn lấy một con UCB cao nhất và một con ngẫu nhiên trong 23 con còn lại. Hết mỗi chu kỳ đo rẻ, hai mạng đứng đầu chưa đo mức cao được thăng hạng. Trên cùng trần 76 lần đo đầy đủ, V5 sàng lọc được 360 mạng NB201 và 112 mạng NB101. Thí nghiệm chạy hai pha: 20 seed thăm dò, rồi khóa 21 tệp preregistration để chạy xác nhận 180 seed trên tám nhánh, tổng 4.320 lượt.

---

## Slide 16: Kết quả V5 (Confirmatory n = 180): Đạt Strong GO trên 3/3 bài toán

- **Phần:** 3. Chuỗi cải tiến (V5) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Trên là chuẩn đo 2 trục ngân sách ở V5, dưới là bảng kết quả Confirmatory `n = 180`.

### Nội dung trên slide

**Cách đo và ngưỡng khóa trước tại thời điểm V5:**
- **Hai trục công bằng bắt buộc:** `Equal Total Epochs` (`15.200e` / `8.208e`) **và** `Equal Simulated Wall-Clock Time` (cắt tại trung vị giờ GPU thật của `D1`: `336.414s` C100, `1.006.356s` IN16, `156.729s` NB101).
- Độ đo & kiểm định: `Final True Val`, `Confirmed-High AUAC`, `Speedup-to-Target` (`tau_med`, `tau_q25` khóa từ Pilot `D1`), 2 họ Holm-Bonferroni (`m = 4`), `test_accuracy` tuyệt đối report-only.
- Ngưỡng `Strong GO` (cả 2 trục, Holm $p < 0,01$): NB201 ($\Delta \ge +0,0050$ hoặc Speedup $\ge 1,5\times$); NB101 ($\Delta \ge +0,0010$ và Speedup $\ge 1,5\times$).

**Kết quả Confirmatory V5 (`n = 180` seed, các nhánh trọng tâm so với `D1`):**

| Bài toán | Nhánh | True Val (Epoch) | $\Delta$ vs D1 (Epoch) | $\Delta$ vs D1 (Time) | Speedup `tau_med` / `tau_q25` | Test `ori-test` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NB201 C100** | `d1` *(Ref)* | `0,72226` | `0,00000` | `0,00000` | `1,00×` (`22%`) / `1,00×` (`62%`) | `0,72218` |
| *(Max `0,73493`)* | `v5a_struct` | `0,72624` | `+0,00398` | `+0,00294` | `N/A` / `1,21×` | `0,72579` |
| | `v5b_interleaved` | `0,73178` | `+0,00952` | `+0,00994` | `>=2,31×` / `4,11×` | `0,73131` |
| | **`v5b_struct_low`** | **`0,73246`** | **`+0,01020`** (`1,2e-24`) | **`+0,01062`** (`3,0e-25`) | **`>=3,87×` (`91%`) / `5,02×` (`100%`)** | **`0,73186`** |
| **NB201 IN16** | `d1` *(Ref)* | `0,45757` | `0,00000` | `0,00000` | `1,00×` (`48%`) / `1,00×` (`75%`) | `0,45709` |
| *(Max `0,46733`)* | `v5b_interleaved` | `0,46352` | `+0,00595` | `+0,00616` | `>=4,08×` / `3,32×` | `0,46375` |
| | **`v5b_struct_low`** | **`0,46346`** | **`+0,00589`** (`6,7e-19`) | **`+0,00616`** (`1,4e-19`) | **`>=4,81×` (`99%`) / `4,25×` (`100%`)** | **`0,46380`** |
| **NB101 C10** | `d1` *(Ref)* | `0,94228` | `0,00000` | `0,00000` | `1,00×` (`42%`) / `1,00×` (`82%`) | `0,93581` |
| *(Max `0,95055`)* | `v5a_struct` | `0,94382` | `+0,00153` | `+0,00136` | `>=1,43×` / `1,34×` | `0,93734` |
| | `v5b_interleaved` | `0,94245` | `+0,00016` *(n.s.)* | `+0,00010` *(n.s.)* | `N/A` / `1,21×` | `0,93595` |
| | **`v5b_struct_low`** | **`0,94399`** | **`+0,00171`** (`5,4e-11`) | **`+0,00156`** (`1,5e-09`) | **`>=1,68×` (`76%`) / `1,83×` (`98%`)** | **`0,93749`** |

### Ghi chú trình bày
- **Thao tác:** `[Chỉ rõ cột Epoch và cột Time tăng đồng nhất ở cả 3 bài toán, sau đó chỉ cột Speedup và Test report-only]`

**Lời thoại:**
Ở V5, ngoài trục tổng số epoch, em rút thêm thời gian huấn luyện GPU thực tế của từng kiến trúc để kiểm định trên trục thời gian chạy mô phỏng bằng nhau, tránh thiên lệch nếu thuật toán chọn toàn mạng nặng. Bảng dưới là kết quả xác nhận trên 180 seed độc lập với đối chứng D1. Cả ba bài toán đều vượt xa ngưỡng Strong GO trên cả hai trục. Trên CIFAR-100 của NB201, v5b_struct_low tăng hơn 1 điểm phần trăm độ chính xác thật và đạt tốc độ nhanh gấp 3,9 đến 5 lần D1. Trên ImageNet16-120, mức tăng gần 0,6 điểm phần trăm và nhanh hơn 4,3 đến 4,8 lần. Trên bài toán khó nhất là NB101 vốn bão hòa ở V4, Multi-Fidelity thuần không vượt được D1, nhưng khi ghép tầng xếp hạng cấu trúc thì v5b_struct_low tăng 0,17 điểm phần trăm và nhanh hơn 1,7 đến 1,8 lần. Điểm test hậu kiểm tăng đồng pha ở cả ba bài toán, cho thấy kết quả không bị quá khớp tập kiểm định.

---

## Slide 17: Phân rã cơ chế V5 và quy tắc tối giản: vì sao chốt `v5b_struct_low`

- **Phần:** 3. Chuỗi cải tiến (V5) | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Trên là bảng phân rã 4 cơ chế (có thể vẽ biểu đồ cột), dưới là 2 hộp kết luận (Vai trò bổ trợ | Loại `v5c`).

### Nội dung trên slide

**Phân rã 4 cơ chế độc lập (Họ kiểm định 2, n = 180, Equal-Epoch, Holm $m = 4$):**

| Cặp kiểm định (Tách riêng từng cơ chế) | NB201 C100 ($\Delta$, Holm $p$) | NB201 IN16 ($\Delta$, Holm $p$) | NB101 C10 ($\Delta$, Holm $p$) |
| :--- | :---: | :---: | :---: |
| **1. GA ở `E_low` vs Ngẫu nhiên** (`v5b_interleaved − random_mf`) | **`+0,01000`** (`2,5e-27`) | **`+0,00650`** (`2,7e-23`) | **`+0,00156`** (`8,5e-10`) |
| **2. Online `struct` vs `raw`** (`v5a_struct − v5a_raw`) | `-0,00068` (`1,00`) | `+0,00061` (`1,00`) | **`+0,00113`** (`2,0e-06`) |
| **3. Tầng 0 `f_low(struct)`** (`v5b_struct_low − v5b_interleaved`) | `+0,00069` (`0,37`) *(Speedup `2,3×→3,9×`)* | `-0,00006` (`1,00`) *(Speedup `4,1×→4,8×`)* | **`+0,00154`** (`8,1e-10`) |
| **4. Tầng 2 Cross-Fidelity `f_high`** (`v5c − v5b_struct_low`) | **`0,00000`** (`1,00`, **180/180 hòa**) | **`0,00000`** (`1,00`, **174/180 hòa**) | **`-0,00005`** (`0,24`, **169/180 hòa**) |

**Cột trái: Hai đòn bẩy bổ trợ theo đặc thù không gian**
- Trên **NB201** (rẻ `16,7×`, không gian gọn): Multi-Fidelity kéo điểm sát đỉnh toàn cục; tầng 0 `f_low(struct)` đẩy tốc độ hội tụ (`2,31× → 3,87×` C100; `4,08× → 4,81×` IN16).
- Trên **NB101** (rẻ `3×`, 423k mạng có gen chết): Multi-Fidelity thuần thất bại (`+0,00016`), chính `f_low(struct)` tạo mức tăng `+0,00154` và `v5a_struct` vượt `v5a_raw` `+0,00113`.

**Cột phải: Quy tắc tối giản (Parsimony Rule) loại bỏ `v5c`**
- Tầng 2 Cross-Fidelity `v5c` (cổng OOF chỉ bật `9,4%–28,9%` bước nâng cấp) **không cộng thêm chất lượng** (`169–180/180` seed hòa), nhưng tốn **gấp đôi CPU** (`5,8–10,6s` vs `2,9–5,1s`/seed).
- Chốt **`v5b_struct_low`** làm phương pháp V5 thống nhất (và `v5b_interleaved` nhẹ `0,15s`/seed khi chỉ chạy không gian rẻ `16,7×` như NB201).

### Ghi chú trình bày
- **Thao tác:** `[Đi từ hàng 1 xuống hàng 4 trong bảng phân rã, nhấn rõ hàng 3 và hàng 4 để giải thích quyết định loại v5c]`

**Lời thoại:**
Ở V5, em dùng riêng một họ kiểm định để bóc tách đóng góp của từng cơ chế. Hàng một cho thấy tiến hóa GA ở mức epoch thấp vượt xa lấy mẫu ngẫu nhiên đa độ trung thực trên cả ba bài toán. Hàng hai xác nhận đặc trưng cấu trúc trực tuyến vượt rõ đặc trưng thô trên NB101 nơi có nhiều nút chết. Ở hàng ba, hai cơ chế bổ trợ rõ rệt theo đặc thù không gian: trên NB201 có tỷ lệ rẻ 16,7 lần, đa độ trung thực kéo chất lượng lên sát đỉnh còn tầng cấu trúc đẩy nhanh tốc độ chạm đích; ngược lại trên NB101 chỉ rẻ gấp 3 lần, đa độ trung thực thuần không đủ và chính tầng cấu trúc tạo ra bước tăng quyết định. Cuối cùng ở hàng bốn, nhánh v5c có thêm mô hình phần dư giữa hai mức epoch hòa tới 180 trên 180 seed ở CIFAR-100 nhưng tốn gấp đôi CPU. Theo quy tắc tối giản đã khóa trước, em bỏ tầng Cross-Fidelity và chốt v5b_struct_low làm bản V5 chuẩn.

---

## Slide 18: Khung đối chứng thống nhất Vanilla → V5 (302 seed = 5.430 lượt chạy)

- **Phần:** 4. Lượt chạy đối chứng thống nhất | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** 2 cột (Trái: thông số chung & 6 đại diện; Phải: hệ 3 nhóm độ đo hiệu năng / tin cậy / chi phí).

### Nội dung trên slide

**Lý do chạy lượt đối chứng tổng thể (`benchmark_v1_v5`):**
Các bản V1–V4 trước chạy ở `pop = 5` trên NB101, còn V5 chạy ở `pop = 10` trên 3 bài toán ⇒ đưa đại diện tốt nhất của cả 6 mốc về **cùng một khung duy nhất**.

**Cột trái: Thông số chung & 6 nhánh đại diện (`benchmark_config.json`)**
- Khung cố định: `pop_size = 10` (Aging FIFO), `n_init = 10` chung `init_common`, `tournament = 3`, `mutation = 0,05`, CRN tất định theo `sha256`, ngân sách **$76 \times E_{\text{high}}$** (`15.200e` NB201 · `8.208e` NB101) + cắt **Equal Simulated Wall-Clock Time**.
- Bộ seed CSPRNG hoàn toàn mới (`0` trùng với `3.168` seed lịch sử): `300` seed ghép cặp × 6 nhánh × 3 bài toán (`5.400` lượt) + `2` seed soi sâu (`418700296`, `1337768785`, `30` lượt) = **`5.430` lượt** (Audit độc lập: **`PASS`**, `0` vi phạm, bit-exact replay).
- 6 nhánh: `vanilla` · `v1_guided` (bọc nguyên `selfmade`) · `v2_screen` (`v2_screen_adapt@gini`, kèm adapter 6 cạnh NB201) · `v3_d1` · `v4_verif` (V4.2 `B_requery`: 68 tìm kiếm + 8 xác minh) · `v5_struct_low`.

**Cột phải: Ba nhóm độ đo áp dụng đồng bộ**
- **Hiệu năng:** `Final True Val` (Epoch & Time), `Test ori-test` (report-only), `Regret & Top%`, `Confirmed-High AUAC`, `Speedup-to-Target`.
- **Độ tin cậy:** `Winner's Curse Gap` ($\text{val\_obs} - \text{val\_true}$), `Online Surrogate Spearman` ($\rho$), 20.000 bootstrap + Wilcoxon + Holm-Bonferroni.
- **Chi phí:** số mạng riêng `U_L / U_H`, tỷ lệ trùng `Dup%`, thời gian CPU (`s`) và giờ GPU mô phỏng (`h`).

### Ghi chú trình bày
- **Thao tác:** `[Nêu nhanh lý do cần gom về cùng khung, rồi điểm qua thông số bên trái và 3 nhóm độ đo bên phải]`

**Lời thoại:**
Vì các bản cũ chạy ở cỡ quần thể 5 trên NB101 còn V5 chạy ở cỡ 10 trên ba bài toán, em dựng thêm một lượt benchmark thống nhất đặt đại diện tốt nhất của cả sáu mốc từ vanilla đến V5 vào cùng một khung. Mọi nhánh đều dùng chung quần thể 10 cá thể Aging FIFO, chung 10 mạng khởi tạo ở mỗi seed, đột biến 5% và cùng trần 76 lần đánh giá đầy đủ, kèm trục thời gian chạy GPU mô phỏng bằng nhau. Bộ thực nghiệm dùng 300 seed mật mã hoàn toàn mới không trùng lịch sử, cộng thêm hai seed soi sâu kiến trúc thắng cuộc, tổng cộng 5.430 lượt chạy đã qua kiểm toán độc lập không lỗi. Toàn bộ sáu nhánh được chấm đồng thời trên ba nhóm chỉ số: hiệu năng gồm điểm thật, điểm test hậu kiểm, độ hối tiếc và tốc độ hội tụ; độ tin cậy gồm độ ảo Winner's Curse và tương quan surrogate trực tuyến; cùng chi phí gồm tỷ lệ trùng lặp, thời gian CPU và giờ GPU mô phỏng.

---

## Slide 19: Kết quả hiệu năng 300 seed: V5 dẫn đầu ở cả 3 bài toán

- **Phần:** 4. Lượt chạy đối chứng thống nhất | **Thời lượng dự kiến:** 02:00 (~200 từ) | **Bố cục Beamer:** Trên là 2 hình có sẵn (`v1_v5_final_comparison.png` và `v1_v5_anytime_epochs.png`), dưới là bảng tổng hợp.

### Nội dung trên slide

**Hình ảnh có sẵn từ lượt chạy 300 seed:**
- Trên: `\includegraphics{benchmark_v1_v5_runs/plots/v1_v5_final_comparison.png}` *(So sánh `val_true` cuối của 6 nhánh)*
- Dưới: `\includegraphics{benchmark_v1_v5_runs/plots/v1_v5_anytime_epochs.png}` *(Đường cong Anytime theo Epoch; trục Time `v1_v5_anytime_time.png` giữ nguyên thứ hạng)*

**Tổng hợp hiệu năng trên 300 seed ghép cặp (Equal-Epoch; Equal-Time đồng nhất):**

| Nhánh | NB101 C10 `val_true` (Top%) | NB201 C100 `val_true` (Top%) | NB201 IN16 `val_true` (Top%) | Speedup vs Vanilla (`NB101 / C100 / IN16`) |
| :--- | :---: | :---: | :---: | :---: |
| `vanilla` | `0,94134` (`0,646%`) | `0,71485` (`0,634%`) | `0,45195` (`0,707%`) | `1,00×` / `1,00×` / `1,00×` |
| `v1_guided` | `0,94066` (`0,807%`) | `0,71339` (`0,819%`) | `0,45153` (`0,694%`) | chậm hơn / hòa |
| `v2_screen` | `0,94099` (`0,742%`) | `0,71223` (`0,979%`) | `0,45046` (`0,902%`) | `0,91×` / kém hơn |
| `v3_d1` | `0,94208` (`0,325%`) | `0,72287` (`0,154%`) | `0,45769` (`0,218%`) | `1,34×` / `1,73×` / `1,74×` |
| `v4_verif` | `0,94239` (`0,248%`) | `0,72182` (`0,176%`) | `0,45829` (`0,182%`) | `1,34×` / `1,73×` / `1,74×` |
| **`v5_struct_low`** | **`0,94381` (`0,080%`)** | **`0,73256` (`0,013%`)** | **`0,46324` (`0,070%`)** | **`2,43×` / `7,51×` / `6,72×`** |

- Kiểm định Holm-Bonferroni (`n = 300`): V5 vượt mọi bản trước với $p \le 1,05 \times 10^{-14}$ trên cả 3 bài toán × 2 trục (vs Vanilla: `+0,00248` NB101, `+0,01771` C100, `+0,01128` IN16; `test_ori` tăng tương ứng `+0,00229`, `+0,01714`, `+0,01177`).
- V4 nhỉnh hơn V3 trên NB101 (`+0,00031`) và IN16 (`+0,00060`) nhưng thua nhẹ trên C100 (`-0,00105`, `Holm 0,037`) do mất 8 lượt khám phá mới cho xác minh.

### Ghi chú trình bày
- **Thao tác:** `[Chỉ 3 bậc tách biệt trên biểu đồ: (Vanilla, V1, V2) → (V3, V4) → V5 tách hẳn ở trên, rồi đọc các mốc Top% và Speedup]`

**Lời thoại:**
Kết quả 300 seed cho thấy sáu phiên bản tách rõ thành ba bậc. Ở bậc đáy, V1 và V2 đều hòa hoặc kém bản vanilla trên cả ba bài toán, lặp lại đúng kết luận ở các giai đoạn trước. Ở bậc giữa, V3 dùng khử trùng D1 tạo bước nhảy đầu tiên trên cả ba bộ dữ liệu. Khi chạy chung khung, V4 với bước xác minh ứng viên cuối nhỉnh nhẹ hơn V3 trên NB101 và ImageNet16-120, nhưng giảm khoảng 0,1 điểm phần trăm trên CIFAR-100 vì trích mất 8 lần khám phá mạng mới. Ở bậc cao nhất, đường màu xanh của V5 tách hẳn lên trên từ rất sớm ở cả ba biểu đồ anytime và giữ khoảng cách đến cuối cuộc chạy. Trên cả ba bài toán và hai trục ngân sách, V5 vượt mọi bản trước với p sau hiệu chỉnh đều nhỏ hơn 10 mũ trừ 14. Trung bình trên 300 seed, V5 tìm được mạng thuộc nhóm 0,013% đứng đầu ở CIFAR-100, rất sát đỉnh toàn cục, và hội tụ nhanh hơn vanilla từ 2,4 đến 7,5 lần.

---

## Slide 20: Chi phí, độ tin cậy và cấu trúc V5 tự học được

- **Phần:** 4. Lượt chạy đối chứng thống nhất | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** Trên là bảng chi phí & độ tin cậy 300 seed, dưới là hình có sẵn `nb201_cifar100_fingerprint.png`.

### Nội dung trên slide

**Chi phí tính toán và độ tin cậy (300 seed, tóm tắt 3 bài toán):**

| Nhánh | Tỷ lệ trùng `Dup%` | Winner's Curse (`NB101 / C100 / IN16`) | CPU / seed | GPU mô phỏng (`NB101 / C100 / IN16`) |
| :--- | :---: | :---: | :---: | :---: |
| `vanilla` | `41,7% – 57,8%` | `+0,0016` / `+0,0009` / `+0,0012` | `0,00 – 0,24s` | `42,2h` / `97,9h` / `293,9h` |
| `v1_guided` | `34,6% – 60,1%` | `+0,0019` / `+0,0009` / `+0,0012` | `2,38 – 35,7s` | `43,7h` / `99,4h` / `297,0h` |
| `v2_screen` | `55,5% – 66,7%` | `+0,0013` / `+0,0008` / `+0,0010` | `4,75 – 6,16s` | `45,0h` / `99,8h` / `300,0h` |
| `v3_d1` | **`0,0%`** | `+0,0029` / `+0,0027` / `+0,0041` | `0,02 – 1,19s` | `43,3h` / `95,2h` / `282,3h` |
| `v4_verif` | `10,5%` *(xác minh)* | **`+0,0012` / `+0,0011` / `+0,0015`** | `0,02 – 1,15s` | `44,3h` / `96,5h` / `286,2h` |
| **`v5_struct_low`** | **`0,0%`** | `+0,0028` / `+0,0023` / **`+0,0064`** | `2,32 – 4,43s` | `46,7h` / **`93,0h`** / `290,7h` |

**Hình ảnh có sẵn (nửa dưới):**
`\includegraphics{benchmark_v1_v5_runs/feature_trends/plots/nb201_cifar100_fingerprint.png}` *(Bản đồ nhiệt 6 cạnh × 5 toán tử trên NB201 C100)*

- Chi phí CPU của V5 chỉ `2,3–4,4s`/seed (`< 0,003%` giờ GPU); trên C100, V5 dùng **ít giờ GPU hơn cả Vanilla** (`93,0h` vs `97,9h`).
- V5 tự hội tụ về cấu trúc Top 0,1%: khóa cạnh `0→3 = Skip` ở **`99,7%`** (C100) và **`98,7%`** (IN16), tăng `Conv 3×3`, bỏ gần sạch `AvgPool` (`0,01`) và `None` (`0,12`). Ba đặc trưng đầu của ExtraTrees ổn định `84%–98%` qua 100 seed.
- Điểm đánh đổi còn lại: Winner's Curse của V5 cao ở IN16 (`+0,0064`) vì mỗi mạng thăng hạng chỉ đo 1 lần ở `E_high`.

### Ghi chú trình bày
- **Thao tác:** `[Chỉ 3 mốc trong bảng trên: Dup% 0%, CPU 2–4s, GPU C100 thấp hơn Vanilla; sau đó đối chiếu cột V5 với cột Top 0,1% trên bản đồ nhiệt]`

**Lời thoại:**
Xét về chi phí, bảng trên cho thấy mức tăng của V5 gần như không phải trả giá về tài nguyên. Tỷ lệ trùng lặp giảm từ 35% đến 67% ở ba bản đầu xuống tròn 0% ở V3 và V5. Chi phí CPU của ExtraTrees ở V5 chỉ 2 đến 4 giây mỗi seed, không đáng kể so với hàng chục đến gần 300 giờ huấn luyện GPU; riêng trên CIFAR-100, V5 còn dùng ít giờ GPU hơn cả bản vanilla. Ở bản đồ nhiệt bên dưới, ta thấy rõ V5 tự học ra đúng công thức cấu trúc của nhóm Top 0,1%: khóa kết nối tắt ở cạnh 0 đến 3 tới 99,7% số seed, tăng tích chập 3×3 và loại gần sạch nhánh pooling hay ngắt mạch. Hạn chế duy nhất còn thấy trên bảng là Winner's Curse của V5 ở ImageNet16-120 vẫn ở mức 0,64 điểm phần trăm, cao hơn V4 do chưa có bước xác minh cuối.

---

## Slide 21: Bốn bài học cốt lõi từ hành trình V1 → V5

- **Phần:** 5. Kết luận & hướng đi tiếp theo | **Thời lượng dự kiến:** 01:45 (~175 từ) | **Bố cục Beamer:** 4 thẻ lưới 2×2, mỗi thẻ gắn rõ bài học với các phiên bản tương ứng.

### Nội dung trên slide

**1. Đặt Feature Importance đúng chỗ (V1, V2 → V5):**
- Ép trọng số biên 1 chiều vào lai ghép và đột biến trên bộ gen nhiều gen chết làm GA kém đi.
- Dùng đặc trưng cấu trúc bất biến để **xếp hạng pool đa ứng viên trực tuyến** (UCB + 1 ngẫu nhiên) mới tận dụng được tín hiệu ở cỡ mẫu nhỏ `n = 20..150`.

**2. Khử trùng đẳng cấu D1 là nền tảng bắt buộc (V2 `diag1` → V3, V4.1):**
- Loại bỏ `42%–73%` lãng phí đánh giá trùng với chi phí CPU gần bằng 0 (`0,02–1,2s`).
- Giữ bộ gen thô (bảo toàn *neutral drift* như V4.3 chỉ ra) và chỉ chuẩn hóa khi lọc trùng giúp vừa giữ đa dạng vừa không tốn ngân sách.

**3. Cộng hưởng Multi-Fidelity và Surrogate cấu trúc (V4 → V5):**
- Multi-Fidelity mở rộng diện khám phá `3×–16,7×` trong cùng ngân sách.
- Tầng cấu trúc trực tuyến giữ hướng tìm kiếm khi tỷ lệ rẻ thấp (NB101 `3×`) và đẩy tốc độ hội tụ ở không gian rẻ cao (NB201 `16,7×`).

**4. Kỷ luật thực nghiệm tránh kết luận ảo (V1–V5):**
- Tách tập seed (tránh bẫy `seed = 42` ở V1 hay `dev_b` ở V2), khóa preregistration, đo thêm trục Equal-Time, giữ `test` chỉ để báo cáo và dùng quy tắc tối giản giúp loại sớm các hướng không hiệu quả (`V4.3`, `SAFI hard-veto`, `v5c`).

### Ghi chú trình bày
- **Thao tác:** `[Đi lần lượt qua 4 thẻ theo thứ tự 1 → 4, mỗi thẻ tóm đúng một bài học gắn với bằng chứng vừa báo cáo]`

**Lời thoại:**
Nhìn lại chuỗi V1 đến V5, em rút ra bốn bài học chính. Thứ nhất, Feature Importance chỉ có ích khi đặt đúng chỗ: ép trọng số một chiều lên bit thô có nhiều gen chết làm GA yếu đi, còn dùng đặc trưng cấu trúc bất biến để xếp hạng pool trực tuyến kèm khám phá ngẫu nhiên mới phát huy hiệu quả ở cỡ mẫu nhỏ. Thứ hai, khử trùng D1 gần như không tốn chi phí nhưng giải quyết phần lãng phí lớn nhất; kết hợp bài học V4.3, nên giữ bộ gen thô để bảo toàn độ trôi trung tính rồi mới chuẩn hóa lúc lọc trùng. Thứ ba, Multi-Fidelity và surrogate cấu trúc bổ trợ tốt cho nhau: sàng lọc ngắn mở rộng diện tìm kiếm, còn mô hình cấu trúc giữ hướng ở không gian rộng hoặc tỷ lệ rẻ thấp. Cuối cùng, kỷ luật thực nghiệm như tách seed, đo giờ GPU, giữ tập test chỉ để báo cáo và sẵn sàng loại v5c giúp tránh nhiều kết luận ảo.

---

## Slide 22: Hạn chế hiện tại và 4 hướng mở rộng tiếp theo

- **Phần:** 5. Kết luận & hướng đi tiếp theo | **Thời lượng dự kiến:** 01:30 (~150 từ) | **Bố cục Beamer:** 2 cột (Trái: Hạn chế hiện tại | Phải: 4 hướng phát triển tiếp theo), dòng cảm ơn ở chân slide.

### Nội dung trên slide

**Cột trái: Hạn chế của nghiên cứu hiện tại**
- Phạm vi kiểm chứng mới dừng ở 2 không gian cell dạng bảng (**NB101**, **NB201**) tại ngân sách $76 \times E_{\text{high}}$.
- Thời gian GPU lấy theo bảng chuẩn mô phỏng, chưa huấn luyện đầu-cuối trên cụm GPU thật.
- Mốc `12e` trên NB201 chỉ lưu 1 trial/kiến trúc nên chưa tách riêng nhiễu đo ở tầng thấp.
- V5 còn Winner's Curse ở tác vụ nhiễu cao (`+0,0064` trên IN16) và có thiên hướng nhẹ chọn mạng nhiều `conv3×3`.

**Cột phải: Bốn hướng phát triển tiếp theo**
1. **Ghép V5 + V4.2 (Finalist Verification):** trích `4–6` lượt `E_high` cuối xác minh top ứng viên để cắt Winner's Curse.
2. **Mở rộng không gian lớn & liên tục:** thử trên `NAS-Bench-301 / x11` (DARTS $10^{18}$), MobileNet/OFA với bộ mã hóa đồ thị tổng quát (**GNN nhẹ** hoặc **WL-kernel**).
3. **Tối ưu đa mục tiêu (Accuracy vs Latency/FLOPs):** đưa chi phí suy luận vào hàm thu nhận (`UCB − λ·cost` hoặc EHVI).
4. **Adaptive Multi-Fidelity & Zero-Cost Proxies:** tự chỉnh tỷ lệ $r_{\text{low}}$ theo tương quan trực tuyến `(val_low, val_high)` và đối chiếu hoặc kết hợp Zero-Cost Proxies trên `NAS-Bench-Suite-Zero`.

**Chân slide:** *Cảm ơn quý thầy cô đã lắng nghe. Em xin nhận câu hỏi và góp ý từ hội đồng.*

### Ghi chú trình bày
- **Thao tác:** `[Trình bày thẳng thắn 4 hạn chế bên trái, nối sang 4 hướng mở rộng tương ứng bên phải, kết thúc và mời hội đồng đặt câu hỏi]`

**Lời thoại:**
Nghiên cứu hiện còn bốn giới hạn: phạm vi kiểm chứng mới nằm ở hai không gian cell dạng bảng với ngân sách 76 lần đánh giá đầy đủ và thời gian GPU tra bảng; mốc 12 epoch của NB201 chỉ có một lần chạy nên chưa tách được nhiễu tầng thấp; và V5 còn Winner's Curse ở ImageNet16-120 kèm thiên hướng nhẹ chọn mạng nhiều tích chập 3×3. Từ đó, em đề xuất bốn hướng tiếp theo: ghép bước xác minh cuối của V4.2 vào 4 đến 6 lượt cuối của V5 để giảm độ ảo; mở rộng sang DARTS trên NAS-Bench-301 hoặc MobileNet bằng GNN nhẹ; thêm độ trễ vào hàm UCB cho bài toán đa mục tiêu; và tự chỉnh tỷ lệ ngân sách thấp trực tuyến kết hợp Zero-Cost Proxy. Em xin dừng phần trình bày tại đây. Cảm ơn quý thầy cô đã lắng nghe và mong nhận được câu hỏi từ hội đồng.
