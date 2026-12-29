# THIẾT KẾ ĐỀ XUẤT V5.1: TOÁN TỬ LAI GHÉP & ĐỘT BIẾN ĐỊNH HƯỚNG HAI CHẾ ĐỘ (*DUAL-MODE ATTRIBUTION & MULTI-LEAF COUNTERFACTUAL*) CHO EA-NAS

**Trạng thái:** **ĐANG CHẠY THÍ NGHIỆM THĂM DÒ PILOT (`n = 20` SEEDS) TRONG NOTEBOOK** ([v5_1_pilot_dual_mode_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_dual_mode_operators.ipynb))  
**Ngày lập:** 2026-12-27  
**Lý do đánh phiên bản V5.1:** V5 (`v5b_struct_low`) đạt hiệu năng tốt nhưng đi theo hướng *SAEA lọc pool* (để `crossover`/`mutation` vanilla đẻ mù rồi lọc bằng `ETR.predict`), hơi lệch so với mong muốn ban đầu là **hướng dẫn trực tiếp `crossover` và `mutation`**. Bản **V5.1** quay lại đúng mục tiêu gốc đó bằng cách **mở ruột rừng cây `ExtraTrees`** (Attribution cục bộ + Đích phản thực đa lá 2 chế độ) để dẫn đường trực tiếp cho phép sửa đồ thị và ghép cặp.

**Mục tiêu tài liệu:**
1. Kiểm chứng bằng **nguồn học thuật bên ngoài (kèm trích dẫn nguyên văn)** xem hiện tượng kẹt *local minimum / false optimum* có thật sự xảy ra trong Surrogate-Assisted GA và NAS hay không, và xảy ra trong điều kiện nào.
2. Trình bày **công thức toán học gọn, dễ hiểu** cho cơ chế **Dual-Mode Attribution + Multi-Leaf Counterfactual Crossover & Mutation** trên cả **NAS-Bench-201 (NB201)** và **NAS-Bench-101 (NB101)**.
3. Trả lời rõ ràng 5 câu hỏi cho từng thành phần: **Sử dụng cái gì — Ở đâu — Có thử nghiệm nào chưa — Tại sao sử dụng — Ví dụ đơn giản tính tay được**.

---

## PHẦN 1. KIỂM CHỨNG NGUỒN NGOÀI: LOCAL MINIMUM CÓ THẬT SỰ XẢY RA TRONG SURROGATE GA & NAS KHÔNG?

Câu hỏi của bạn rất thực tế: *"Mình chưa thấy trường hợp kẹt rõ rệt, nhưng ở các tập phức tạp hơn thì có xảy ra thật không?"*

Khi đối chiếu **6 nguồn học thuật đã kiểm duyệt** bên dưới, câu trả lời rất rõ ràng và **giải thích chính xác cảm giác của bạn**: cần tách rạch ròi **2 loại bẫy cực trị địa phương khác nhau**:
1. **Local minima của chính không gian kiến trúc NAS (True Landscape):** Trên các không gian nhỏ, ít nhiễu (như NB201 bản trung bình nhiều trial), địa hình thật tương đối trơn, ít hố sâu khó thoát — **đó là lý do bạn chưa thấy kẹt nặng khi chạy trên NB201**. Nhưng khi **nhiễu huấn luyện tăng** (chấm 1 trial lẻ, hoặc dùng epoch thấp) hay **không gian lớn hơn**, số lượng local minima tăng lên đáng kể.
2. **False optima (Cực trị giả do chính Surrogate tự tạo ra):** Ngay cả khi địa hình thật khá trơn, một mô hình surrogate học từ ít dữ liệu (như 16–50 mạng ở đầu GA) **vẫn tự tạo ra các đỉnh/hố giả không hề có thật**. Nếu thuật toán chỉ khai thác tham lam theo dự đoán trung bình $\mu$, quần thể sẽ bị kéo kẹt vào cực trị giả đó — đây chính là hiện tượng sụp đa dạng `87%–92%` lặp lại mà bạn từng chứng kiến ở **V2**!

### Bảng tổng hợp 6 nguồn học thuật kèm trích dẫn nguyên văn

#### Nguồn 1 — Zhou, Z., Ong, Y. S., Nair, P. B., Keane, A. J., & Lum, K. Y. (2007)
- **Bài báo:** *Combining Global and Local Surrogate Models to Accelerate Evolutionary Optimization*
- **Nơi đăng:** *IEEE Transactions on Systems, Man, and Cybernetics—Part C: Applications and Reviews*, Vol. 37, No. 1, pp. 66–76.
- **DOI:** `https://doi.org/10.1109/TSMCC.2005.855506` *(chính là 1 trong 3 file PDF bạn đã đính kèm)*.
- **Trích dẫn nguyên văn (trang 68, cột phải):**
  > *"This may help to prevent premature convergence to a false global optimum, especially on multimodal and high dimensional problems."*
- **Trích dẫn nguyên văn (trang 69, cột phải):**
  > *"An obvious and common preselection criterion is to use the mean prediction for exploiting the knowledge of the GP model to find the promising individuals. However, this may lead to premature convergence in many cases due to the inevitable limitations on the accuracy of a global surrogate model constructed using a few data points. Hence, there is also a need to explore new areas of search space for a more thorough global search."*
- **Ý nghĩa:** Cảnh báo trực tiếp rằng nếu chỉ dựa vào dự đoán trung bình $\mu$ của surrogate được xây từ **ít mẫu dữ liệu** thì **rất dễ hội tụ sớm vào cực trị giả (premature convergence to a false global optimum)**, đặc biệt ở bài toán đa cực trị và nhiều chiều → bắt buộc phải có cơ chế khám phá vùng chưa biết.

#### Nguồn 2 — Jin, Y. (2005) *(Bài tổng quan kinh điển nhất về Surrogate-Assisted EA)*
- **Bài báo:** *A comprehensive survey of fitness approximation in evolutionary computation*
- **Nơi đăng:** *Soft Computing*, Vol. 9, Issue 1, pp. 3–12.
- **DOI:** `https://doi.org/10.1007/s00500-003-0328-5`
- **Trích dẫn nguyên văn (định nghĩa *false optimum*):**
  > *"A false optimum is an optimum of the approximate model, which is not one of the original fitness function."*
- **Trích dẫn nguyên văn (tác hại của *false optima*):**
  > *"Especially the existence of false optima introduced by the surrogate may throw the optimization off track and hinder convergence. It is therefore important to include a strategy for model management and controlled evolution which mainly includes the regular inclusion of the original fitness function to avoid the convergence towards a false optimum."*
- **Ý nghĩa:** Khẳng định bản thân surrogate tự tạo ra **cực trị giả (*false optima*)** làm chệch hướng tiến hóa nếu không có cơ chế kiểm soát và đánh giá thật xen kẽ.

#### Nguồn 3 — Jin, Y. (2011)
- **Bài báo:** *Surrogate-assisted evolutionary computation: Recent advances and future challenges*
- **Nơi đăng:** *Swarm and Evolutionary Computation*, Vol. 1, Issue 2, pp. 61–70.
- **DOI:** `https://doi.org/10.1016/j.swevo.2011.05.001`
- **Trích dẫn nguyên văn:**
  > *"In the review paper [12], the importance of managing surrogates was emphasized for the first time to prevent the evolutionary algorithms from being misled to a false optimum that can be introduced in a surrogate."*
- **Ý nghĩa:** Tiếp tục xác nhận việc bị dẫn lạc vào cực trị giả do surrogate tạo ra là thách thức cốt lõi của toàn ngành SAEA.

#### Nguồn 4 — White, C., Nolen, S., & Savani, Y. (2020/2021) *(Nghiên cứu trực tiếp trên NB101, NB201, DARTS/NB301)*
- **Bài báo:** *Exploring the Loss Landscape in Neural Architecture Search*
- **Link:** `https://arxiv.org/abs/2005.02960`
- **Trích dẫn nguyên văn (Abstract):**
  > *"We further back up this observation by showing that the number of local minima is substantially reduced as the noise decreases, and by giving a theoretical characterization of the performance of local search in NAS."*
- **Ý nghĩa:** Giải thích **chính xác** vì sao trên benchmark ít nhiễu (hoặc lấy trung bình nhiều trial) bạn ít thấy kẹt, nhưng trong thực tế chạy NAS (đánh giá 1 trial nhiều nhiễu ngẫu nhiên từ khởi tạo trọng số) thì **nhiễu tạo ra rất nhiều local minima giả** làm bẫy các thuật toán leo dốc 1 hướng!

#### Nguồn 5 — Rodrigues, N. M., Malan, K. M., Ochoa, G., Vanneschi, L., & Silva, S. (2022) *(Phân tích địa hình Fitness Landscape cho CNN NAS)*
- **Bài báo:** *Fitness landscape analysis of convolutional neural network architectures for image classification*
- **Nơi đăng:** *Information Sciences*, Vol. 609, pp. 711–726.
- **DOI:** `https://doi.org/10.1016/j.ins.2022.07.040`
- **Trích dẫn nguyên văn (Abstract):**
  > *"Our analysis on six image classification datasets reveals that the landscapes are multi-modal, but with relatively few local optima from which it is not hard to escape with a simple perturbation operator."*
- **Ý nghĩa cân bằng:** Cho thấy địa hình CNN NAS **đúng là đa cực trị (*multi-modal*, có nhiều đỉnh địa phương)** chứ không đơn điệu, nhưng số lượng local optima thật trên các không gian cỡ vừa là không quá dày đặc và **có thể thoát được nếu toán tử có khả năng tạo nhiễu/bước nhảy thoát hố**.

#### Nguồn 6 — Wei, C., Niu, C., Tang, Y., Wang, Y., Hu, H., & Liang, J. (2020/2022) *(NPENAS — Surrogate-Guided EA cho NAS)*
- **Bài báo:** *NPENAS: Neural Predictor Guided Evolution for Neural Architecture Search*
- **Link:** `https://arxiv.org/abs/2003.12857`
- **Trích dẫn nguyên văn (Abstract):**
  > *"Bayesian optimization and evolutionary algorithms are two commonly used search strategies, but they suffer from computationally expensive, challenge to implement or inefficient exploration ability. In this paper, we propose a neural predictor guided evolutionary algorithm to enhance the exploration ability of EA for NAS (NPENAS) and design two kinds of neural predictors."*
- **Ý nghĩa:** Ngay cả trong EA-NAS có surrogate hiện đại, bài toán cốt lõi vẫn là **nâng cao khả năng khám phá (*exploration ability*)** chứ không chỉ khai thác cục bộ.

---

## PHẦN 2. TỔNG QUAN THIẾT KẾ V5.1 — DÙNG CÁI GÌ, Ở ĐÂU, ĐÃ THỬ CHƯA, TẠI SAO?

### 2.1. Vị trí khác biệt của V5.1 so với V1–V2 và V5

```text
[V1–V2 (FI cũ)]:       RF ──► Global 1D FI (1 bảng điểm tĩnh) ──► Ép xác suất từng bit trong Crossover/Mutation
                              (Thất bại vì gene chết + tương tác bậc cao + sụp đa dạng)

[V5 (SAEA lọc pool)]:  Crossover/Mutation VANILLA (đẻ mù 24 con) ──► ETR hộp đen chấm 1 con số UCB ──► Lọc lấy 2 con
                              (Hiệu quả, nhưng ý tưởng SAEA lọc pool đã có nhiều người làm)

[V5.1 (Đề xuất mới)]:  Mở ruột ETR ──► (1) Attribution cục bộ φ(x) + (2) Đích phản thực đa lá δ*(x) theo 2 chế độ:
                                         • EXPLOIT (sửa đúng chỗ đau tiến tới 1 lá tốt của 1 cây bốc ngẫu nhiên)
                                         • ESCAPE  (nhảy có chủ đích tới lá có độ bất định σ cao nhất giữa 100 cây)
                                   ──► Dẫn đường TRỰC TIẾP cho phép sửa đồ thị (Mutation) & ghép cặp (Crossover) + D1
```

### 2.2. Bảng tóm tắt 5 câu hỏi cho từng mô-đun của V5.1

| Mô-đun | (1) Sử dụng cái gì? | (2) Đặt ở đâu? | (3) Đã có thử nghiệm nào chưa? | (4) Tại sao lại sử dụng? |
|---|---|---|---|---|
| **M1. Biểu diễn `struct`** | NB201: `19d struct_active`; NB101: `9d invariant` (từ [features_v5.py](file:///f:/vinh/vscs/fi/v5/src/features_v5.py)) | Đầu vào của ETR và không gian tính hướng sửa | **ĐÃ THỬ (V5, `n=180` seeds):** vượt `raw` `+0,21..+0,27` Spearman ở `n=20..150` | Loại bỏ gene chết (`96,4%` NB101) và bất biến với hoán vị đánh số nút |
| **M2. Rừng cây trực tuyến (`ETR`)** | `ExtraTreesRegressor` (`T=100` cây, `min_samples_leaf=2`), refit online từ `obs_archive` khi $N \ge 16$ | Nền tảng mô hình tạo cây quyết định để mở ruột | **ĐÃ THỬ (V5):** nhanh trên CPU (`~20ms`/fit), tương quan cao ở mẫu nhỏ | Không cần GPU; cho đồng thời trung bình $\mu$, độ bất định $\sigma$ và cấu trúc cây minh bạch |
| **M3. Attribution cục bộ theo đường đi cây (*Saabas Path Attribution*)** | Đóng góp cục bộ $\phi_k(x)$ cho **riêng từng mạng cha $x$**, tính trực tiếp từ `est.tree_` (không cần cài `shap`) | Ngay **trước** bước `Mutation` và `Crossover` để "chẩn đoán" cha mẹ $A, B$ | **Thử nghiệm Pilot V5.1** trong [v5_1_pilot_dual_mode_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_dual_mode_operators.ipynb) | Giải quyết tử huyệt V1–V2: biết đúng đặc trưng nào đang kéo tụt điểm của **riêng mạng $x$** trong đúng ngữ cảnh tương tác hiện tại |
| **M4. Đích phản thực đa lá 2 chế độ (*Dual-Mode Multi-Leaf Counterfactual*)** | 2 chế độ đối lập: **`EXPLOIT`** (bốc ngẫu nhiên 1 cây $t$ → tìm lá gần nhất có $\hat{y}$ cao hơn) & **`ESCAPE`** (tìm lá có độ bất định rừng $\hat{\sigma}_{\text{forest}}$ cao nhất) | Ngay **trước** `Mutation` / `Crossover` để xuất vector hướng đích $\vec{\delta}^*(x)$ | **Thử nghiệm Pilot V5.1** trong [v5_1_pilot_dual_mode_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_dual_mode_operators.ipynb) | Chống kẹt *false optimum* (Nguồn 1–3) và *local minima* (Nguồn 4–5): không đi 1 hướng duy nhất, biết chủ động nhảy sang vùng 100 cây đang "cãi nhau" nhất |
| **M5. Toán tử Đồ thị có Đích + Khử trùng `D1`** | Hàm độ khớp hướng $S_{\text{dir}}$ (tính trên `struct`, 0 gọi `ETR.predict`) + Softmax chọn phép sửa/phép lai hợp lệ chưa có trong `seen_dedup` | **Thay thế trực tiếp** `vanilla_mutation` và `vanilla_crossover` | **D1 ĐÃ THỬ (V3–V5)**; **Toán tử $S_{\text{dir}}$ thử nghiệm trong Pilot V5.1** | Không phá vỡ ràng buộc hợp lệ NB101 (`edge <= 9`), giữ *neutral drift* (bài học V4.3), và triệt tiêu đánh giá lặp |

---

## PHẦN 3. CÔNG THỨC TOÁN HỌC CHI TIẾT (GỌN & TỰ CÀI ĐƯỢC BẰNG NUMPY)

Giả sử đến thời điểm hiện tại, thuật toán đã đánh giá thật $N \ge N_{\text{warmup}} = 16$ kiến trúc và huấn luyện được rừng `ExtraTreesRegressor` gồm $T = 100$ cây $\{f_1, \dots, f_T\}$ trên dữ liệu $\mathcal{D} = \{(s(x_i), y_i)\}_{i=1}^{N}$, trong đó $s(x) \in \mathbb{R}^d$ ($d=19$ với NB201, $d=9$ với NB101).

### Bước 1 — Tính Attribution cục bộ $\vec{\phi}(x) \in \mathbb{R}^d$ cho riêng cha $x$

Khi đưa vector $s(x)$ đi qua cây $t$ từ nút gốc $v_0$ đến nút lá $v_{L_t}$ theo đường đi $v_0 \to v_1 \to \dots \to v_{L_t}$:
- Tại mỗi nút trong $v_r$, cây rẽ nhánh dựa trên đặc trưng $j = \text{feat}(v_r)$, làm giá trị dự đoán thay đổi từ $\bar{y}_t(v_r)$ sang $\bar{y}_t(v_{r+1})$ (đọc trực tiếp từ `est.tree_.value`).
- Đóng góp cục bộ của đặc trưng $k$ đối với **riêng kiến trúc $x$** là trung bình thay đổi trên toàn bộ $T$ cây:

$$\phi_k(x) = \frac{1}{T} \sum_{t=1}^{T} \sum_{\substack{r=0 \\ \text{feat}(v_r)=k}}^{L_t - 1} \Big(\bar{y}_t(v_{r+1}) - \bar{y}_t(v_r)\Big)$$

**Tính chất đẹp (Cộng chính xác — *Local Accuracy*):**
$$\hat{\mu}(x) = \bar{y}_{\text{base}} + \sum_{k=1}^{d} \phi_k(x)$$
- $\phi_k(x) > 0$: Đặc trưng $k$ đang **gánh điểm** cho riêng mạng $x$.
- $\phi_k(x) < 0$: Đặc trưng $k$ đang **kéo tụt điểm** của riêng mạng $x$.

---

### Bước 2 — Xác định Vector Hướng Đích Phản Thực $\vec{\delta}^*(x)$ theo 2 Chế độ (*Dual-Mode*)

Mỗi chiếc lá $\ell$ của một cây $t$ định nghĩa một **hộp điều kiện cấu trúc** thu được bằng cách gom tất cả ngưỡng rẽ nhánh từ gốc tới lá $\ell$:
$$B_{t,\ell} = \prod_{k=1}^{d} [l_{t,\ell,k},\; u_{t,\ell,k}]$$
(nếu đường đi không cắt theo chiều $k$ thì $l_k = -\infty$ hoặc $u_k = +\infty$). Gọi $c_{t,\ell} \in \mathbb{R}^d$ là tâm đại diện của lá $\ell$ (trung bình các điểm đã rơi vào lá $\ell$), $n_{t,\ell}$ là số mẫu trong lá, và $\hat{y}_{t,\ell}$ là giá trị dự đoán của lá đó.

Với mỗi đặc trưng $k$, gọi $\text{scale}_k = \max(\text{std}_{\mathcal{D}}(s_k),\, 10^{-6})$ là thang chuẩn hóa. Khoảng cách từ mạng hiện tại $s(x)$ tới hộp $B_{t,\ell}$ là:
$$\text{dist}(s(x), B_{t,\ell}) = \sum_{k=1}^{d} \frac{\max\big(0,\; l_{t,\ell,k} - s_k(x),\; s_k(x) - u_{t,\ell,k}\big)}{\text{scale}_k}$$

Trong mỗi lô `batch_size = 2` đứa con được sinh ra, **con thứ 1 chạy chế độ `EXPLOIT`**, **con thứ 2 chạy chế độ `ESCAPE`** *(và nếu điểm tốt nhất không tăng trong $K_{\text{stag}} = 5$ bước liên tiếp, tạm thời đẩy cả 2 con sang `ESCAPE` trong 1 nhịp để thoát hố)*:

1. **Chế độ `EXPLOIT` (*Thompson Multi-Leaf Counterfactual* — Khai thác đa hướng):**
   - Bốc **ngẫu nhiên 1 cây đơn** $t \sim \text{Uniform}\{1, \dots, T\}$.
   - Chọn lá đích $\ell^*$ tốt hơn lá hiện tại của $x$ trên cây $t$ với tỷ số *tăng điểm / khoảng cách sửa* lớn nhất:
     $$\ell^* = \arg\max_{\ell:\, \hat{y}_{t,\ell} > f_t(s(x))} \frac{\hat{y}_{t,\ell} - f_t(s(x))}{\text{dist}\big(s(x), B_{t,\ell}\big) + 0,5}$$

2. **Chế độ `ESCAPE` (*Uncertainty-Driven Counterfactual* — Thoát local minimum có chủ đích):**
   - Lấy ngẫu nhiên $M_{\text{leaf}} = 30$ lá khác lá hiện tại từ các cây trong rừng, tính **độ bất định của cả rừng** tại tâm mỗi lá:
     $$\hat{\sigma}_{\text{forest}}(c_\ell) = \text{std}_{t'=1..T}\big(f_{t'}(c_\ell)\big)$$
   - Chọn lá đích $\ell^*$ nơi **100 cây đang bất đồng dữ dội nhất và ít mẫu nhất**:
     $$\ell^* = \arg\max_{\ell} \left[\frac{\hat{\sigma}_{\text{forest}}(c_\ell)}{\text{scale}_\sigma} + 0,25 \cdot \frac{1}{\sqrt{n_\ell + 1}}\right]$$

3. **Rút ra Vector Hướng Đích $\vec{\delta}^*(x) \in \mathbb{R}^d$ từ lá đích $B_{\ell^*} = \prod_k [l_k^*, u_k^*]$:**
   $$\delta_k^*(x) = \begin{cases} l_k^* - s_k(x) & \text{nếu } s_k(x) < l_k^* \quad (\text{cần TĂNG đặc trưng } k) \\ u_k^* - s_k(x) & \text{nếu } s_k(x) > u_k^* \quad (\text{cần GIẢM đặc trưng } k) \\ 0 & \text{nếu } l_k^* \le s_k(x) \le u_k^* \quad (\text{đã thỏa, giữ nguyên}) \end{cases}$$

---

### Bước 3 — Hàm Độ Khớp Hướng $S_{\text{dir}}$ (Chấm phép sửa/lai bằng vector `struct`, 0 gọi `ETR.predict`)

$$S_{\text{dir}}(x' \mid x, \vec{\phi}, \vec{\delta}^*, m) = \sum_{k:\, \delta_k^* \ne 0} w_k^{(m)} \cdot \text{clip}\!\left(\frac{s_k(x') - s_k(x)}{\delta_k^*},\; -1,\; 1\right) \;-\; \lambda_{\text{prot}}^{(m)} \sum_{k:\, \delta_k^* = 0,\, \phi_k(x) > 0} \tilde{\phi}_k(x) \cdot \frac{|s_k(x') - s_k(x)|}{\text{scale}_k}$$

Trong đó:
- $\tilde{\phi}_k(x) = \frac{|\phi_k(x)|}{\sum_j |\phi_j(x)| + 10^{-9}} \in [0, 1]$.
- Khi **$m = \text{EXPLOIT}$:** $w_k^{(\text{EXPLOIT})} = 1 + 2 \cdot \mathbb{I}[\phi_k(x) < 0] \cdot \tilde{\phi}_k(x)$ và $\lambda_{\text{prot}}^{(\text{EXPLOIT})} = 0,5$.
- Khi **$m = \text{ESCAPE}$:** $w_k^{(\text{ESCAPE})} = 1$ và $\lambda_{\text{prot}}^{(\text{ESCAPE})} = 0$.

---

### Bước 4 — Toán tử `Mutation` & `Crossover` cụ thể trên NB201 và NB101

#### A. Trên NAS-Bench-201 (6 cạnh cố định $e_1, \dots, e_6$, mỗi cạnh thuộc 5 phép toán)
1. **Dual-Mode Guided Mutation (`mutate_nb201`):**
   - `EXPLOIT`: xét 24 láng giềng 1-edit đã lọc D1; `ESCAPE`: lấy 24 láng giềng **2-edit** (đổi 2 cạnh cùng lúc để nhảy khỏi cụm local minimum) đã lọc D1.
   - Chấm $S_{\text{dir}}(x')$ và rút mẫu 1 con theo Softmax nhiệt độ $\tau = 0,25$.
2. **Dual-Mode Guided Crossover (`crossover_nb201`):**
   - Xét tối đa $2^6 - 2 = 62$ tổ hợp lai uniform giữa cha $A$ và mẹ $B$ (lọc D1), chấm bằng:
     $$S_{\text{cross}}(c \mid A, B) = S_{\text{dir}}(c \mid A, \vec{\phi}(A), \vec{\delta}^*(A), m) + 0,3 \sum_{k:\, \phi_k(B) > 0} \tilde{\phi}_k(B) \cdot \exp\!\left(-\frac{|s_k(c) - s_k(B)|}{\text{scale}_k}\right)$$
   - Rút mẫu 1 con theo Softmax $P(c) \propto \exp(S_{\text{cross}}(c)/\tau)$.

#### B. Trên NAS-Bench-101 (Ma trận kề $7\times 7$ tối đa 9 cạnh + 5 phép toán nút giữa)
1. **Dual-Mode Guided Mutation (`mutate_nb101`):**
   - **Không cắt bỏ nút chết khỏi bộ gen cha** (giữ *neutral drift*, tránh lỗi V4.3).
   - Đọc dấu $\vec{\delta}^*(x)$ trên `9d invariant` để sinh tập phép sửa hợp lệ trên phần sống (`live_nodes`/`live_edges`): đổi op nút sống theo `n_conv3/n_conv1/n_pool`, bật/tắt cạnh `(0, 6)` theo `skip`, thêm/xóa cạnh hợp lệ theo `n_edges/depth/n_from_in/n_into_out` (thỏa `edge_limit <= 9` và `valid_architecture`).
   - `ESCAPE` dùng **2 bước sửa liên tiếp**. Lọc D1 bằng `Canonical Hash`, chấm $S_{\text{dir}}$ và rút mẫu Softmax.
2. **Dual-Mode Guided Crossover (`crossover_nb101`):**
   - Sinh tối đa `16` con hợp lệ khác nhau bằng 1-point crossover giữa $A$ và $B$ (đã lọc D1 `Canonical Hash`), chấm $S_{\text{cross}}(c \mid A, B)$ trên `9d invariant`, rút mẫu Softmax.

---

## PHẦN 4. VÍ DỤ ĐƠN GIẢN (TÍNH TAY TỪNG BƯỚC)

### Ví dụ 1 — Minh họa trên NAS-Bench-201 (6 cạnh)

**Mạng cha $A$:** $A = (\texttt{conv3x3},\; \texttt{avg\_pool},\; \texttt{skip},\; \texttt{none},\; \texttt{avg\_pool},\; \texttt{conv1x1})$  
(`op_conv3_count = 1`, `op_pool_count = 2`, `longest_path_edges = 3`, $\hat{\mu}(A) = 0,682$, nền $\bar{y}_{\text{base}} = 0,650$).

- **Con #1 (`EXPLOIT` — Sửa đúng chỗ đau):**
  1. Attribution cục bộ: `longest_path_edges = 3` ($\phi = +0,022$), `op_conv3 = 1` ($\phi = +0,018$), `op_skip = 1` ($\phi = +0,012$), **`op_pool = 2` ($\phi = -0,020$ — kéo tụt mạnh nhất)**.
  2. Bốc Cây #42 → lá đích tốt hơn gần nhất yêu cầu `op_pool <= 0.5 AND op_conv3 >= 2.5 AND longest_path >= 2.5`.
  3. Hướng đích $\vec{\delta}^*$ đòi giảm `op_pool` (vừa có $\phi < 0$ → thưởng gấp đôi), tăng `op_conv3`, giữ nguyên `longest_path` ($\phi > 0$ → phạt nếu phá vỡ).
  4. Láng giềng đổi cạnh `0→2` từ `avg_pool → conv3x3` đạt $S_{\text{dir}}$ cao nhất và được chọn!
- **Con #2 (`ESCAPE` — Thoát local minimum có chủ đích):**
  1. Trong 30 lá mẫu, lá có độ bất định $\hat{\sigma}_{\text{forest}} = 0,035$ cao nhất ($n_\ell = 2$) yêu cầu `op_conv1 >= 2.5 AND input_output_path_count >= 3.5`.
  2. Gỡ chốt bảo vệ ($\lambda_{\text{prot}} = 0$), áp dụng **2-edit** nhảy thẳng sang vùng ít mẫu đó để mở rộng bản đồ của 100 cây.

### Ví dụ 2 — Minh họa trên NAS-Bench-101 (Đồ thị 7 nút, tối đa 9 cạnh)

**Mạng cha $A$:** 4 nút sống (2 `maxpool3x3`, 1 `conv1x1`, 1 `conv3x3`), 6 cạnh sống, `skip = 0`, `depth = 3`.
- Attribution cục bộ: `n_pool = 2` ($\phi = -0,006$), `n_conv3 = 1` ($\phi = -0,003$), `depth = 3` ($\phi = +0,004$).
- Lá phản thực Cây #17 đòi `n_conv3 >= 2.5, n_pool <= 1.5, skip >= 0.5`.
- Toán tử NB101 lập tức sinh phép sửa 1 (đổi 1 nút sống `maxpool → conv3x3`: một mũi tên trúng cả 2 đích `n_pool` & `n_conv3`) và phép sửa 2 (bật cạnh `(0, 6)` tăng `skip: 0→1`), chấm $S_{\text{dir}}$ trên 9 chiều bất biến (không bị ảnh hưởng bởi thứ tự đánh số nút) và lọc trùng D1.

---

## PHẦN 5. KẾ HOẠCH THÍ NGHIỆM THĂM DÒ PILOT V5.1 (CHẠY TRONG NOTEBOOK)

Toàn bộ mã nguồn thực thi được viết **trực tiếp, minh bạch trong notebook** [v5_1_pilot_dual_mode_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_dual_mode_operators.ipynb) (tách biệt hoàn toàn khỏi `selfmade/`, `v4/`, `v5/`, `v5_runs/`):
- **Quy mô:** `20` seeds ghép cặp CRN (`60001..60020`), ngân sách `76 × E_high` (single-fidelity để đo thuần sức mạnh toán tử), trên **2 benchmark**: `NB201 CIFAR-100` và `NB101 CIFAR-10`.
- **4 nhánh đối đầu trực tiếp (cùng `init_common`, `pop = 10` Aging FIFO, cùng `D1`):**
  1. `d1_vanilla`: Crossover + Mutation vanilla (mốc chuẩn từ V5).
  2. `v5_1_exploit_only`: Chỉ bật chế độ `EXPLOIT` (kiểm chứng trực tiếp giả thuyết kẹt *false optimum / local minimum*).
  3. `v5_1_dual_mode`: Bật đầy đủ **Dual-Mode (`EXPLOIT` + `ESCAPE`)** cho cả Crossover & Mutation.
  4. `v5a_struct`: Mốc đối chứng SAEA lọc pool hộp đen (`ETR.predict` + UCB) ở cùng single-fidelity.
- **Độ đo kiểm chứng:** `Final True Val` (Equal-Epoch & Equal-Time), `Anytime AUAC`, **Độ đa dạng cấu trúc (`Unique Struct`, `Late-Stage Mean Pairwise Struct Distance`)**, thời gian CPU/seed, và `Report-Only Test` (gắn hậu kiểm cuối notebook).

---

## PHẦN 6. GHI NHẬN TỪ PILOT V5.1 BẢN ĐẦU, CHỈNH SỬA V5.1b & CÁC VẤN ĐỀ MỞ CẦN LƯU LẠI

### 6.1. Chẩn đoán từ Pilot V5.1 bản đầu ([v5_1_pilot_dual_mode_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1_pilot_dual_mode_operators.ipynb))
- `v5_1_dual_mode` (bản đầu) đẩy tới `64%–66%` số bước sang `ESCAPE` thuần $\sigma$ → `48%–51%` lần `ESCAPE` nổ ra sau khi đã vào Top-1%, làm `Direct Hit = 0,00%–0,27%` và đá văng cha giỏi khỏi thung lũng (`96,1%` trên NB201, `88,6%` trên NB101).
- `v5_1_exploit_only` vượt nhẹ `d1` (`+0,00299` NB201, `+0,00049` NB101) nhưng còn nhiễu do chỉ hỏi **1 cây đơn lẻ** trong rừng 100 cây.
- **Chỉnh sửa V5.1b** (chạy kiểm chứng trong [v5_1b_pilot_consensus_operators.ipynb](file:///f:/vinh/vscs/fi/notebooks/v5_1b_pilot_consensus_operators.ipynb)):
  1. Thay "hỏi 1 cây đơn lẻ" bằng **Hội đồng đồng thuận cả 100 cây (`Consensus-EXPLOIT`)**.
  2. Chuyển `ESCAPE` sang **Thám hiểm có chọn lọc (`UCB-ESCAPE`, chọn lá có $\hat{\mu} + 1,5\hat{\sigma}$ cao)** với **tỷ lệ giảm dần (`25% → 0%`)** và **bảo vệ cá thể đang đứng Top-1 quần thể**.

### 6.2. Hai vấn đề mở quan trọng cần lưu lại để xử lý ở các bước sau (nếu tiếp tục phát triển V5.1)
1. **Vấn đề mở #1 — Cuối cuộc tìm kiếm nếu đã tắt `ESCAPE` mà vẫn không tìm được nghiệm tốt hơn thì xử lý thế nào?**
   - *Rủi ro:* Lịch giảm dần cứng (`25% → 0%`) có thể hoạt động tốt trên không gian *Big-Valley* như NB201, nhưng ở không gian rộng hơn, nếu nửa đầu thuật toán chưa lọt vào đúng thung lũng tốt nhất mà nửa sau đã tắt `ESCAPE` về `0%`, thuật toán có nguy cơ chững lại.
   - *Hướng dự phòng đã ghi nhận:* Thay lịch tắt cứng bằng cơ chế **tự kích hoạt lại có điều kiện (*Adaptive Re-ignition*)** — chỉ bật lại 1 nhịp `UCB-ESCAPE` khi quần thể thực sự đứng yên $\ge K$ bước **VÀ chỉ nhảy từ cá thể hạng trung (không phá cá thể Top-1)**.
2. **Vấn đề mở #2 — Nếu đã dùng đồng thuận cả 100 cây nhưng vẫn bị kẹt trong *local optimum* (nhất là trên tập phức tạp, nhiều đảo đỉnh tách biệt hơn NB101/NB201) thì làm gì?**
   - *Rủi ro:* Khi toàn bộ 100 cây mới chỉ học trên dữ liệu nằm gọn trong 1 hố địa phương, cả 100 cây có thể cùng đồng thuận trỏ vào đúng hố đó (*consensus false optimum*).
   - *Hướng dự phòng đã ghi nhận:* Cơ chế **Tabu Leaf Box** (đánh dấu các hộp lá đã khai thác quá $m$ lần mà không tăng điểm để loại khỏi tập đích), kết hợp **đa quần thể / khởi động lại cục bộ (*Island Restart*)** hoặc **Multi-Fidelity** để bơm thêm mẫu rẻ vào sửa bản đồ cho rừng cây.

