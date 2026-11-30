---
category: "dl"
date: { "vi": "30/11/2026", "en": "Nov 30, 2026" }
title: { "vi": "RNN và LSTM: khi thứ tự quan trọng", "en": "RNNs and LSTMs: when order matters" }
description: { "vi": "Mạng hồi quy đọc dữ liệu chuỗi từng bước: trạng thái ẩn, BPTT, gradient biến mất và bùng nổ, LSTM, GRU, seq2seq và con đường dẫn tới attention. Có ví dụ tính tay và code numpy.", "en": "Recurrent networks read sequences one step at a time: hidden states, BPTT, vanishing and exploding gradients, LSTM, GRU, seq2seq and the road to attention. With hand calculations and numpy code." }
tags: { "vi": ["Học sâu", "RNN", "LSTM", "Dữ liệu chuỗi"], "en": ["Deep learning", "RNN", "LSTM", "Sequence data"] }
views: 2
---

## I. Khi thứ tự mang ý nghĩa

Bài này viết về mạng nơ-ron cho dữ liệu mà thứ tự mang ý nghĩa, như văn bản, chuỗi thời gian và âm thanh. Mình đi từ RNN và cách huấn luyện nó bằng BPTT, qua vấn đề gradient biến mất và bùng nổ, đến LSTM, GRU, mô hình encoder–decoder và con đường dẫn tới attention, có ví dụ tính tay và code numpy.

Trước hết, thử đọc hai câu:

> "Lan cho Minh mượn sách."
> "Minh cho Lan mượn sách."

Cùng năm từ, nhưng người cho mượn và người được mượn đổi chỗ. Nếu chỉ đếm từ (túi từ, bag of words), hai câu giống hệt nhau. Thông tin nằm ở **thứ tự**.

Dữ liệu mà thứ tự mang ý nghĩa gọi là **dữ liệu chuỗi** (sequence data):

- Văn bản: chuỗi từ, ký tự hoặc token.
- Chuỗi thời gian: điện tiêu thụ theo giờ, nhiệt độ kho lạnh theo phút. "Giá tăng rồi giảm" và "giá giảm rồi tăng" là hai câu chuyện khác nhau dù đi qua cùng các mức giá.
- Âm thanh: một giây giọng nói thu ở 16 kHz là 16.000 mẫu số nối tiếp nhau.

Các mạng ở những bài trước gặp khó với loại dữ liệu này:

- **Độ dài thay đổi.** MLP cần đầu vào cố định, nhưng bình luận có thể dài 4 từ hoặc 400 từ. Cắt hay đệm cho đủ độ dài đều là thỏa hiệp.
- **Không chia sẻ kiến thức theo vị trí.** Ghép cả câu thành một vector rồi đưa vào MLP thì mỗi vị trí có trọng số riêng. Học được chữ "không" ở vị trí 2 đảo nghĩa câu không giúp gì khi "không" nằm ở vị trí 9.
- **Tầm nhìn cục bộ.** CNN 1D chia sẻ được trọng số, nhưng mỗi bộ lọc chỉ nhìn vài bước liền kề. Muốn nối hai từ cách nhau 30 vị trí phải chồng nhiều lớp.

*Xem thêm:* bộ lọc trượt và vùng nhìn của tích chập, trong bài [CNN: dạy máy tính nhìn ảnh](#post-cnn)

Con người đọc khác: đọc từng từ, vừa đọc vừa cập nhật một bản tóm tắt trong đầu. Mạng nơ-ron hồi quy (Recurrent Neural Network, RNN) làm đúng như thế.

---

## II. RNN: một vòng lặp có trí nhớ

### 1. Công thức trạng thái ẩn

Ở bước \(t\), RNN nhận đầu vào \(x_t\) và **trạng thái ẩn** \(h_{t-1}\) từ bước trước, một vector đóng vai trò trí nhớ:

$$
h_t = \tanh\left(W_h h_{t-1} + W_x x_t + b\right)
$$

Trong đó \(W_h\) (kích thước \(H \times H\)) biến trí nhớ cũ thành phần đóng góp cho trí nhớ mới, \(W_x\) (\(H \times D\)) đọc đầu vào \(D\) chiều, \(b\) là bias, và thường \(h_0 = 0\). Cần đầu ra ở mỗi bước thì thêm \(y_t = W_y h_t + b_y\) (rồi softmax nếu phân loại).

Đây chính là một layer quen thuộc: nhân ma trận, cộng bias, qua hàm kích hoạt. Điểm mới duy nhất là đầu vào có thêm đầu ra của chính layer đó ở bước trước.

### 2. Trải vòng lặp ra theo thời gian

Cách nhìn dễ hiểu hơn là **trải vòng lặp ra** (unroll): với chuỗi dài 4, vẽ 4 bản sao của cùng một ô, nối với nhau qua trạng thái ẩn.

![RNN cuộn và RNN trải ra theo thời gian](assets/img/posts/rnn-lstm/rnn-unrolled.svg "Hình 1. Bên trái: RNN với vòng lặp. Bên phải: cùng mạng đó trải ra qua 4 bước, mọi bước dùng chung W_h, W_x và b")

Trải ra, RNN giống một mạng sâu 4 lớp, nhưng **cả 4 "lớp" dùng chung một bộ trọng số**. Nhờ vậy chuỗi dài bao nhiêu thì số tham số vẫn thế, và điều học được ở vị trí này dùng được ở mọi vị trí khác. Đây là chia sẻ trọng số theo thời gian, giống CNN chia sẻ bộ lọc theo không gian.

### 3. Tính tay ba bước

Chọn một RNN rất nhỏ: trạng thái ẩn 2 chiều, đầu vào là một số.

$$
W_h = \begin{bmatrix} 0.5 & -0.4 \\ 0.3 & 0.6 \end{bmatrix}, \quad W_x = \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix}, \quad b = \begin{bmatrix} 0 \\ 0.1 \end{bmatrix}, \quad h_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

Cho RNN đọc chuỗi A \(= (1, 0, -1)\).

**Bước 1** (\(x_1 = 1\)), phần nhớ bằng 0:

$$
z_1 = W_x \cdot 1 + b = \begin{bmatrix} 1.0 \\ -0.4 \end{bmatrix}, \quad h_1 = \tanh(z_1) = \begin{bmatrix} 0.762 \\ -0.380 \end{bmatrix}
$$

**Bước 2** (\(x_2 = 0\)), chỉ còn trí nhớ và bias:

$$
W_h h_1 = \begin{bmatrix} 0.5 \cdot 0.762 + (-0.4)(-0.380) \\ 0.3 \cdot 0.762 + 0.6 \cdot (-0.380) \end{bmatrix} = \begin{bmatrix} 0.533 \\ 0.001 \end{bmatrix}, \quad h_2 = \tanh\left(\begin{bmatrix} 0.533 \\ 0.101 \end{bmatrix}\right) = \begin{bmatrix} 0.488 \\ 0.100 \end{bmatrix}
$$

Không có đầu vào mới, nhưng \(h_2\) vẫn khác 0: mạng còn "nhớ" số 1 vừa đọc.

**Bước 3** (\(x_3 = -1\)):

$$
z_3 = W_h h_2 + W_x \cdot (-1) + b = \begin{bmatrix} 0.204 - 1.0 + 0 \\ 0.206 + 0.5 + 0.1 \end{bmatrix} = \begin{bmatrix} -0.796 \\ 0.806 \end{bmatrix}, \quad h_3 = \begin{bmatrix} -0.662 \\ 0.668 \end{bmatrix}
$$

Giờ đảo thứ tự thành chuỗi B \(= (-1, 0, 1)\) và chạy lại (mình kiểm tra bằng numpy):

| Chuỗi | Các giá trị | \(h_3\) |
| --- | --- | --- |
| A | 1, 0, −1 | (−0.662, 0.668) |
| B | −1, 0, 1 | (0.576, −0.418) |

Cùng "túi giá trị" nhưng hai trạng thái cuối gần như trái dấu. Một lớp phân loại đặt trên \(h_3\) tách được "tăng rồi giảm" với "giảm rồi tăng", điều mà MLP trên túi từ không làm được.

---

## III. Các dạng bài toán chuỗi

Ví dụ trên chỉ đọc trạng thái cuối để phân loại, và đó mới là một cách dùng RNN. Tùy cách lấy đầu vào và đọc đầu ra, cùng một ô RNN giải được bốn dạng bài toán:

| Dạng | Đầu vào → đầu ra | Ví dụ ứng dụng |
| --- | --- | --- |
| Một – nhiều | Một đầu vào → một chuỗi | Sinh chú thích cho ảnh; sinh giai điệu từ một nốt mồi |
| Nhiều – một | Một chuỗi → một nhãn | Cảm xúc của bình luận sản phẩm; phát hiện máy hỏng từ chuỗi cảm biến rung |
| Nhiều – nhiều, cùng độ dài | Mỗi bước vào có một đầu ra | Gán nhãn thực thể (tên người, địa danh) cho từng từ; gán nhãn hành động cho từng khung hình |
| Nhiều – nhiều, khác độ dài | Đọc hết chuỗi vào rồi mới sinh chuỗi ra | Dịch máy; tóm tắt văn bản; giọng nói thành chữ |

![Bốn dạng bài toán chuỗi](assets/img/posts/rnn-lstm/sequence-tasks.svg "Hình 2. Ô xanh nhạt là đầu vào, ô viền là bước RNN, ô vàng là đầu ra. Dạng cuối dùng hai RNN: encoder đọc, decoder sinh")

Với **nhiều – một**, ta thường chỉ dùng trạng thái cuối \(h_T\) để dự đoán, nên mạng phải tự học dồn thông tin cần thiết vào đó. Dạng cuối gọi là **encoder–decoder** hay **seq2seq**: một RNN đọc và nén chuỗi vào, một RNN khác sinh chuỗi ra, nên câu nguồn 6 từ có thể dịch thành câu đích 8 từ.

---

## IV. Mô hình ngôn ngữ mức ký tự

Một ứng dụng trực quan của dạng nhiều – nhiều là **mô hình ngôn ngữ mức ký tự**: cho RNN đọc văn bản từng ký tự và ở mỗi bước đoán **ký tự tiếp theo**. Với "xin chào", các cặp (đầu vào → nhãn) là:

```
x → i,   i → n,   n → " ",   " " → c,   c → h,   h → à,   à → o
```

Đầu ra mỗi bước qua softmax, loss là cross-entropy với ký tự đúng. Chính văn bản là nhãn, không cần ai gán. Với kho văn bản đủ lớn, mạng tự học chính tả, dấu câu, cả việc mở ngoặc thì phải đóng.

Sau khi huấn luyện, ta cho mạng tự viết: đưa đoạn mồi, lấy phân phối ký tự kế tiếp, **lấy mẫu** một ký tự, đưa ký tự đó làm đầu vào bước sau, lặp lại. Lấy mẫu thay vì luôn chọn ký tự xác suất cao nhất để tránh kẹt vào vòng lặp kiểu "và và và".

Độ "liều" khi lấy mẫu được chỉnh bằng **temperature** \(T\), chia logit trước softmax:

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

Giả sử sau mồi "xin ch", mạng cho logit của bốn ứng viên như sau (số tự chọn, tính lại bằng numpy):

| Ký tự kế tiếp | Logit | T = 0.5 | T = 1 | T = 2 |
| --- | --- | --- | --- | --- |
| "à" (xin chào) | 2.0 | 0.828 | 0.575 | 0.406 |
| "o" (xin cho…) | 1.0 | 0.112 | 0.211 | 0.246 |
| "ú" (xin chú ý) | 0.5 | 0.041 | 0.128 | 0.192 |
| "ờ" (xin chờ) | 0.1 | 0.019 | 0.086 | 0.157 |

\(T\) nhỏ làm phân phối nhọn: văn bản an toàn nhưng lặp. \(T\) lớn làm phân phối phẳng: sáng tạo hơn nhưng dễ ra chữ vô nghĩa. Vòng lặp "đoán phần tiếp theo rồi lấy mẫu" này cũng chính là cách các mô hình ngôn ngữ lớn sinh văn bản, chỉ khác kiến trúc bên trong và quy mô.

*Xem thêm:* softmax, cross-entropy và gradient \(p - y\), trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

---

## V. Huấn luyện RNN: Backpropagation Through Time

### 1. Lan truyền ngược qua mạng đã trải ra

Các ví dụ ở trên chạy RNN với trọng số chọn sẵn, còn trong thực tế mạng phải tự học chúng. RNN trải ra là một mạng nhiều lớp, nên huấn luyện vẫn bằng backpropagation (chain rule từ loss ngược về tham số). Tên riêng **Backpropagation Through Time (BPTT)** chỉ nhấn mạnh việc đi ngược theo thời gian, từ bước \(T\) về bước 1. Có hai điểm cần để ý:

- \(h_t\) ảnh hưởng tới loss qua đầu ra ở chính bước \(t\) **và** qua mọi bước sau, nên gradient tại \(h_t\) là tổng của hai đường.
- \(W_h\) dùng chung ở mọi bước, nên gradient của nó là **tổng** đóng góp từ tất cả các bước:

$$
\frac{\partial L}{\partial W_h} = \sum_{t=1}^{T} \frac{\partial L}{\partial h_t} \, \frac{\partial h_t}{\partial W_h}\Big|_{h_{t-1} \text{ fixed}}
$$

*Xem thêm:* chain rule và backpropagation qua từng layer, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 2. Truncated BPTT

BPTT đầy đủ phải giữ mọi \(h_t\) của cả chuỗi trong bộ nhớ. Với nhật ký cảm biến ghi mỗi phút trong một năm, tức 525.600 bước, điều đó là không thể.

**Truncated BPTT** cắt chuỗi thành đoạn, ví dụ 200 bước (chuỗi trên thành 2.628 đoạn). Mỗi đoạn chạy xuôi từ trạng thái cuối của đoạn trước, lan truyền ngược chỉ trong 200 bước đó, rồi chuyển trạng thái sang đoạn sau nhưng **cắt đường gradient** (trong PyTorch là `h = h.detach()`). Trạng thái vẫn mang thông tin đi xa hơn 200 bước, nhưng mạng không được dạy trực tiếp các phụ thuộc dài hơn độ dài đoạn.

---

## VI. Gradient biến mất và bùng nổ

### 1. Tích của các Jacobian

Đi ngược qua nhiều bước như vậy có một cái giá. Gradient của loss ở bước \(T\) theo một trạng thái xa \(h_k\) phải nhân qua mọi bước ở giữa:

$$
\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T} \prod_{t=k+1}^{T} \frac{\partial h_t}{\partial h_{t-1}}, \qquad \frac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}\left(1 - h_t^2\right) W_h
$$

Tức là gradient bị nhân với \(W_h\) đúng \(T - k\) lần, xen với đạo hàm tanh \(1 - h_t^2 \in (0, 1]\). Thay ma trận bằng một con số cho dễ hình dung:

$$
0.9^{50} \approx 0.0052, \qquad 1.1^{50} \approx 117.4
$$

Hai con số chỉ chênh nhau 0.2 mỗi bước, nhưng sau 50 bước hai kết quả cách nhau hơn bốn bậc độ lớn. Với ma trận, vai trò "con số" này thuộc về các giá trị kỳ dị của \(W_h\).

- **Gradient biến mất** (vanishing): tín hiệu từ bước xa gần bằng 0 khi về tới nơi. Mạng không học được rằng chữ "nhưng" ở đầu câu thứ hai đảo ý cả bình luận. Nguy hiểm ở chỗ nó **im lặng**: loss vẫn giảm nhờ các quan hệ gần.
- **Gradient bùng nổ** (exploding): một bước cập nhật hất trọng số đi rất xa, loss nhảy vọt hoặc thành `NaN`. Lỗi này ồn ào nhưng dễ phát hiện.

### 2. Mô phỏng bằng numpy

Mô phỏng một RNN 32 chiều có tanh. \(W_h\) bằng \(\gamma\) nhân một ma trận trực giao, nên mọi giá trị kỳ dị của nó bằng \(\gamma\). Chạy xuôi 50 bước, nhân dồn các Jacobian và đo chuẩn của \(\partial h_t / \partial h_0\):

```
import numpy as np

def jacobian_norms(gamma, T=50, n=32, seed=0):
    """Chuẩn của dh_t/dh_0 sau t bước, với W_h = gamma * (ma trận trực giao)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    W_h = gamma * Q                      # mọi giá trị kỳ dị của W_h bằng gamma
    W_x = rng.normal(scale=0.1, size=(n, 1))
    xs = rng.normal(size=(T, 1))
    h, J, norms = np.zeros(n), np.eye(n), []
    for t in range(T):
        h = np.tanh(W_h @ h + W_x @ xs[t])
        J = np.diag(1 - h**2) @ W_h @ J  # nhân thêm một Jacobian mỗi bước
        norms.append(np.linalg.norm(J, 2))
    return np.array(norms)

for gamma in (0.8, 1.0, 1.5):
    r = jacobian_norms(gamma)
    print(f"gamma={gamma}: " + "  ".join(f"t={t}: {r[t-1]:.2e}" for t in (1, 10, 25, 50)))
```

Kết quả:

```
gamma=0.8: t=1: 8.00e-01  t=10: 8.97e-02  t=25: 2.30e-03  t=50: 5.09e-06
gamma=1.0: t=1: 1.00e+00  t=10: 7.21e-01  t=25: 2.97e-01  t=50: 6.18e-02
gamma=1.5: t=1: 1.50e+00  t=10: 1.70e+01  t=25: 3.47e+01  t=50: 3.31e+02
```

![Chuẩn gradient theo số bước đi ngược](assets/img/posts/rnn-lstm/gradient-norm.svg "Hình 3. Chuẩn của ∂h_t/∂h_0 theo số bước, trục tung thang log. Số liệu từ đoạn mô phỏng numpy ở trên")

Với \(\gamma = 0.8\), sau 50 bước gradient chỉ còn khoảng \(5 \times 10^{-6}\). Ngay cả \(\gamma = 1\) "vừa khít", gradient vẫn còn khoảng 6%, vì đạo hàm tanh không bao giờ vượt 1. Với \(\gamma = 1.5\), gradient tăng hàng trăm lần; không đúng \(1.5^t\) vì tanh bão hòa kìm bớt, nhưng đủ phá hỏng một bước cập nhật.

### 3. Gradient clipping

Bùng nổ có cách chữa đơn giản: **gradient clipping**. Gọi \(g\) là toàn bộ gradient của mô hình và \(\tau\) là ngưỡng; nếu chuẩn vượt ngưỡng thì thu nhỏ nhưng giữ hướng:

$$
g \leftarrow g \cdot \min\left(1, \frac{\tau}{\lVert g \rVert}\right)
$$

Ví dụ \(g = (3, 4)\) có chuẩn 5, với \(\tau = 1\) thành \((0.6, 0.8)\): cùng hướng, bước ngắn lại. Trong PyTorch là `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, đặt giữa `loss.backward()` và `optimizer.step()`.

*Xem thêm:* gradient clipping và các kỹ thuật ổn định huấn luyện khác, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

Biến mất thì khó hơn: không thể phóng to tín hiệu gần bằng 0 mà không phóng to cả nhiễu. Cần một đường đi mà gradient **không bị nhân với \(W_h\) và tanh ở mỗi bước**. Đó là việc của LSTM.

---

## VII. LSTM và GRU: trí nhớ có cửa

### 1. Cell state và ba cổng

**Long Short-Term Memory** (LSTM, Hochreiter và Schmidhuber, 1997) thêm một vector thứ hai, **cell state** \(c_t\), như một băng chuyền chạy dọc thời gian. Thông tin trên băng chuyền chỉ bị **nhân** với một hệ số (để xóa bớt) và **cộng** thêm thông tin mới. Không có phép nhân ma trận hay tanh nào chắn ngang đường chính.

Việc chỉnh sửa do ba **cổng** (gate) quyết định. Mỗi cổng là một lớp sigmoid cho ra số trong \((0, 1)\), giống một cái van cho từng thành phần. Với \(\odot\) là nhân từng phần tử, \(W\) là ma trận cho đầu vào và \(U\) cho trạng thái ẩn:

$$
\begin{aligned}
f_t &= \sigma\left(W_f x_t + U_f h_{t-1} + b_f\right) \\
i_t &= \sigma\left(W_i x_t + U_i h_{t-1} + b_i\right) \\
o_t &= \sigma\left(W_o x_t + U_o h_{t-1} + b_o\right) \\
\tilde{c}_t &= \tanh\left(W_c x_t + U_c h_{t-1} + b_c\right) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

\(f_t\) là **cổng quên**, \(i_t\) là **cổng vào**, \(o_t\) là **cổng ra**, \(\tilde{c}_t\) là nội dung ứng viên (giống hệt công thức RNN thường). Dòng quan trọng nhất là dòng \(c_t\): lấy trí nhớ cũ, giữ lại một phần theo cổng quên, rồi **cộng** nội dung mới đã qua cổng vào. Cổng ra chọn phần nào của trí nhớ lộ ra thành \(h_t\), thứ dùng để dự đoán và chuyển sang bước sau.

![Sơ đồ một tế bào LSTM](assets/img/posts/rnn-lstm/lstm-cell.svg "Hình 4. Tế bào LSTM: cell state chạy dọc phía trên, chỉ bị nhân (cổng quên) và cộng (cổng vào × nội dung ứng viên). Cổng ra chọn phần nào thành h_t")

### 2. Mỗi cổng trả lời câu hỏi gì?

Hình dung LSTM đọc bình luận: *"Lúc đầu mình khá thất vọng vì giao hàng chậm, nhưng dùng một tuần thì thấy pin rất trâu."*

| Cổng | Câu hỏi nó trả lời | Ví dụ khi đọc bình luận trên |
| --- | --- | --- |
| Cổng quên \(f_t\) | Phần nào của trí nhớ cũ không còn đáng giữ? | Gặp "nhưng": giảm mạnh phần trí nhớ "khách đang thất vọng" |
| Cổng vào \(i_t\) | Thông tin mới nào đáng ghi, ghi mạnh tới đâu? | Gặp "pin rất trâu": ghi mạnh tín hiệu tích cực; gặp "mình", "thì": gần như không ghi |
| Cổng ra \(o_t\) | Phần nào của trí nhớ cần dùng ngay bây giờ? | Sau "pin rất", để đoán từ kế tiếp chỉ cần lộ ra "đang nói về pin"; chuyện giao hàng vẫn giữ nhưng không đưa ra |

Đây chỉ là cách diễn giải cho dễ hình dung. Thực tế các cổng là vector nhiều chiều, mạng tự học cách dùng từng chiều.

### 3. Vì sao đường cell state giúp gradient đi xa?

Xét riêng đường đi thẳng dọc băng chuyền:

$$
\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t)
$$

So với RNN thường, Jacobian này **không có \(W_h\)** và **không có đạo hàm tanh**. Đi ngược 50 bước, gradient chỉ bị nhân với 50 vector cổng quên, mà giá trị cổng do mạng **tự học** theo dữ liệu. Cần nhớ lâu thì mạng giữ \(f_t\) gần 1: với \(f_t \approx 0.97\), sau 50 bước còn \(0.97^{50} \approx 0.22\), so với khoảng \(5 \times 10^{-6}\) của RNN \(\gamma = 0.8\) ở trên. Khi thông tin cũ hết giá trị, mạng hạ \(f_t\) về gần 0 để xóa.

Đây là cùng ý tưởng "đường cao tốc cho gradient" với residual connection trong ResNet: phép **cộng** cho gradient một lối đi thẳng, chỉ là theo thời gian thay vì theo chiều sâu.

Mẹo thực tế: khởi tạo **bias cổng quên bằng 1** để \(f_t \approx \sigma(1) \approx 0.73\) ngay từ đầu. Nhưng \(0.73^{50} \approx 1.6 \times 10^{-7}\), nên mẹo này chỉ giúp khởi động; nhớ thật xa thì mạng vẫn phải học đẩy \(f_t\) lên gần 1.

### 4. GRU: phiên bản gọn hơn

**Gated Recurrent Unit** (GRU, Cho và cộng sự, 2014) bỏ cell state riêng, chỉ dùng hai cổng:

$$
\begin{aligned}
z_t &= \sigma\left(W_z x_t + U_z h_{t-1} + b_z\right) \\
r_t &= \sigma\left(W_r x_t + U_r h_{t-1} + b_r\right) \\
\tilde{h}_t &= \tanh\left(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\right) \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
\end{aligned}
$$

**Cổng cập nhật** \(z_t\) gộp vai trò quên và vào: gần 0 thì giữ trí nhớ cũ, gần 1 thì thay bằng nội dung mới. **Cổng reset** \(r_t\) quyết định khi tính nội dung mới thì nhìn trí nhớ cũ bao nhiêu. Dòng cuối vẫn là phép pha trộn **cộng**, nên GRU cũng có đường cao tốc cho gradient. (Một số thư viện, kể cả PyTorch, đổi vai \(z_t\) và \(1 - z_t\); bản chất không đổi.)

Mỗi khối tuyến tính có \(H(H + D + 1)\) tham số; RNN có 1 khối, GRU 3, LSTM 4. Với \(D = 50\), \(H = 128\):

| Tiêu chí | RNN thường | LSTM | GRU |
| --- | --- | --- | --- |
| Số cổng | 0 | 3 | 2 |
| Trạng thái mang theo | \(h_t\) | \(h_t\) và \(c_t\) | \(h_t\) |
| Số tham số (D = 50, H = 128) | 22.912 | 91.648 (4×) | 68.736 (3×) |
| Nhớ quan hệ xa | Kém | Tốt | Tốt |

(PyTorch dùng hai vector bias mỗi khối nên số thực tế nhỉnh hơn chút, tỉ lệ vẫn vậy.) Trên nhiều bài toán, LSTM và GRU cho kết quả ngang nhau; GRU nhẹ hơn khoảng một phần tư. Cách thực tế nhất là thử cả hai trên tập validation.

---

## VIII. Biến thể: hai chiều, chồng lớp và seq2seq

### 1. Bidirectional và stacked

Các ô RNN, LSTM hay GRU còn có thể được ghép theo nhiều cách. RNN thường chỉ đọc trái sang phải, nên \(h_t\) chỉ biết quá khứ. Nhưng trong "Bạn ấy đá bóng rất giỏi" và "Hòn đá này rất nặng", muốn biết "đá" là động từ hay danh từ thì phải nhìn các từ phía sau. **Bidirectional RNN** chạy một RNN xuôi và một RNN ngược, rồi ghép hai trạng thái tại mỗi vị trí:

$$
h_t = \left[\overrightarrow{h}_t \,;\, \overleftarrow{h}_t\right]
$$

Cái giá: phải có **toàn bộ chuỗi** trước khi tính. Nó hợp với bài toán offline (gán nhãn từ, phân loại văn bản), **không** dùng được cho dự báo hay streaming, vì "phía sau" chưa xảy ra.

**Stacked RNN** chồng nhiều lớp: chuỗi trạng thái ẩn của lớp dưới là chuỗi đầu vào của lớp trên. Lớp dưới học mẫu cục bộ, lớp trên học mẫu trừu tượng hơn. Thường dùng 2 đến 4 lớp, kèm dropout giữa các lớp.

*Xem thêm:* dropout và các cách chống overfitting, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

### 2. Seq2seq và nút thắt vector ngữ cảnh

Kiến trúc **seq2seq** (Sutskever và cộng sự, 2014) dùng một LSTM encoder đọc hết câu nguồn, lấy trạng thái cuối làm **vector ngữ cảnh** \(c\), rồi một LSTM decoder khởi đầu từ \(c\) sinh câu đích từng token, token vừa sinh làm đầu vào bước sau.

![Seq2seq với nút thắt vector ngữ cảnh](assets/img/posts/rnn-lstm/seq2seq-bottleneck.svg "Hình 5. Encoder nén cả chuỗi vào một vector c có kích thước cố định, decoder phải sinh toàn bộ đầu ra chỉ từ c")

Vấn đề nằm ngay giữa hình: câu nguồn 5 từ hay 50 từ thì mọi thông tin cũng phải chui qua **một vector cố định**. Đây là **nút thắt** (bottleneck). Câu càng dài, chi tiết đầu câu càng dễ bị lấn át, và chất lượng dịch của seq2seq thuần tụt rõ.

Cách sửa (Bahdanau và cộng sự, 2014): giữ lại **mọi** trạng thái encoder \(h_1, \dots, h_T\), và ở mỗi bước sinh, để decoder tự tính trọng số xem nên "nhìn" vào vị trí nào của câu nguồn nhiều nhất. Đó là **attention**. Năm 2017, Transformer đi thêm một bước: bỏ hẳn vòng lặp hồi quy, chỉ giữ attention, và xử lý cả câu song song.

---

## IX. Thử tay: một LSTM bằng numpy

Để thấy các cổng phản ứng với dữ liệu ra sao, đoạn code dưới cài đặt đúng sáu dòng công thức LSTM và cho một LSTM chưa huấn luyện (đầu vào 2 chiều, trạng thái 3 chiều) đọc 4 ngày dữ liệu thời tiết đã chuẩn hóa. Trọng số bốn khối được gộp vào một ma trận \(4H\) hàng, như các thư viện thật làm.

```
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def lstm_step(x, h_prev, c_prev, W, U, b):
    # W: (4H, D), U: (4H, H), b: (4H,) xếp theo thứ tự [f, i, g, o]
    H = h_prev.shape[0]
    z = W @ x + U @ h_prev + b
    f = sigmoid(z[0:H])          # cổng quên
    i = sigmoid(z[H:2*H])        # cổng vào
    g = np.tanh(z[2*H:3*H])      # nội dung ứng viên
    o = sigmoid(z[3*H:4*H])      # cổng ra
    c = f * c_prev + i * g       # cập nhật cell state
    h = o * np.tanh(c)
    return h, c, f

rng = np.random.default_rng(42)
D, H = 2, 3
W = rng.normal(scale=0.5, size=(4*H, D))
U = rng.normal(scale=0.5, size=(4*H, H))
b = np.zeros(4*H)
b[0:H] = 1.0                     # bias cổng quên = 1: mặc định "nhớ"

xs = np.array([[ 0.5, -1.0],    # 4 ngày × [nhiệt độ, độ ẩm] đã chuẩn hóa
               [ 1.0,  0.0],
               [-0.5,  1.0],
               [ 0.0,  0.5]])

h, c = np.zeros(H), np.zeros(H)
for t, x in enumerate(xs, start=1):
    h, c, f = lstm_step(x, h, c, W, U, b)
    print(f"t={t}  f={np.round(f, 2)}  c={np.round(c, 3)}  h={np.round(h, 3)}")
```

Kết quả:

```
t=1  f=[0.83 0.67 0.76]  c=[-0.273  0.301  0.236]  h=[-0.149  0.167  0.138]
t=2  f=[0.77 0.8  0.45]  c=[-0.147  0.381  0.204]  h=[-0.082  0.17   0.125]
t=3  f=[0.6  0.79 0.66]  c=[ 0.175  0.141 -0.155]  h=[ 0.069  0.058 -0.06 ]
t=4  f=[0.67 0.78 0.68]  c=[ 0.237  0.026 -0.227]  h=[ 0.115  0.012 -0.109]
```

Nhờ bias = 1, cổng quên phần lớn nằm quanh 0.6–0.8 ngay từ đầu; riêng một chiều ở bước 2 tụt xuống 0.45 vì đầu vào đẩy nó xuống, tức cổng đã phản ứng theo dữ liệu dù chưa huấn luyện. \(h\) nhỏ hơn \(c\) vì cổng ra đang mở chừng một nửa. Thêm một lớp tuyến tính trên \(h\) ở bước cuối là có mô hình nhiều – một (ví dụ đoán mai có mưa không).

Trong thực tế ta dùng thư viện. Đoạn dưới là minh họa PyTorch (không chạy trong bài) cho một bộ phân loại chuỗi với LSTM hai lớp, hai chiều:

```
import torch
from torch import nn

class SeqClassifier(nn.Module):
    def __init__(self, n_features=8, hidden=32, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden,
                            num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.head = nn.Linear(2 * hidden, n_classes)   # 2 vì hai chiều

    def forward(self, x):                # x: (batch, T, n_features)
        out, (h_n, c_n) = self.lstm(x)   # h_n: (num_layers*2, batch, hidden)
        last = torch.cat([h_n[-2], h_n[-1]], dim=1)   # lớp trên cùng, cả hai chiều
        return self.head(last)
```

`batch_first=True` để tensor có dạng (batch, thời gian, đặc trưng); `dropout` chỉ áp dụng giữa các lớp chồng nhau. Đổi sang `nn.GRU` thì lớp này trả về `out, h_n`, không có `c_n`.

---

## X. RNN/LSTM hôm nay và ba lỗi hay gặp

### 1. Khi nào vẫn nên dùng?

Transformer đã thay RNN ở hầu hết bài toán ngôn ngữ quy mô lớn, nhưng RNN/LSTM vẫn hợp lý khi:

- Chuỗi thời gian vừa và nhỏ: dự báo nhu cầu, phát hiện bất thường từ cảm biến. Một LSTM nhỏ dễ huấn luyện và khó overfit hơn một Transformer trên vài nghìn chuỗi.
- Thiết bị nhỏ: trên vi điều khiển, đồng hồ, tai nghe, một GRU vài chục nghìn tham số tốn ít bộ nhớ và điện.
- Streaming: RNN chỉ giữ một vector trạng thái, mỗi bước mới tốn cùng một lượng tính toán, còn Transformer phải nhìn lại quá khứ nên chi phí tăng theo độ dài ngữ cảnh. Với nhận diện từ khóa đánh thức, "bộ nhớ hằng số" rất đáng giá.

Transformer thắng khi dữ liệu lớn, cần quan hệ rất xa và có GPU để huấn luyện song song.

### 2. Ba lỗi hay gặp

**1. Lấy trạng thái cuối sai chỗ khi có padding.** Gom chuỗi dài ngắn khác nhau vào một batch thường phải đệm số 0 vào cuối. Lấy `out[:, -1]` thì với chuỗi ngắn, ta đang lấy trạng thái sau khi đọc một loạt số 0. Mạng không báo lỗi, chỉ kém đi. Hãy lấy đầu ra tại vị trí cuối thật của từng chuỗi, hoặc dùng `pack_padded_sequence` để RNN bỏ qua phần đệm.

**2. Mang trạng thái qua các batch mà không cắt gradient.** Với truncated BPTT, quên `detach()` thì đồ thị tính toán nối dài qua mọi batch: bộ nhớ tăng tới khi tràn, hoặc PyTorch báo lỗi lan truyền ngược hai lần. Còn nếu các chuỗi giữa các batch không liên quan, phải đặt lại trạng thái về 0, đừng để trí nhớ của khách hàng A rò sang khách hàng B.

**3. Để tương lai rò vào quá khứ.** Các dạng hay gặp: fit scaler trên toàn bộ chuỗi trước khi chia, chia train/test ngẫu nhiên thay vì theo mốc thời gian, hay dùng bidirectional cho bài dự báo. Kết quả validation đẹp, nhưng chạy thật thì sụp. Quy tắc: mọi thứ mô hình dùng tại thời điểm \(t\) phải có sẵn tại thời điểm \(t\).

*Xem thêm:* cách chia dữ liệu và đánh giá cho đúng, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## XI. Tóm tắt

- Với dữ liệu chuỗi, đổi thứ tự là đổi nghĩa, và mỗi chuỗi dài ngắn khác nhau. RNN xử lý điều đó bằng một vòng lặp: một bộ trọng số duy nhất được áp lại ở mọi bước, và một vector trạng thái mang thông tin từ bước trước sang bước sau.
- Cùng một RNN giải được bốn dạng bài toán chuỗi, kể cả sinh văn bản bằng lấy mẫu.
- RNN huấn luyện bằng BPTT (chuỗi dài thì truncated BPTT). Tích các Jacobian làm gradient biến mất hoặc bùng nổ; bùng nổ chữa bằng gradient clipping, biến mất cần đổi kiến trúc.
- LSTM thêm cell state và ba cổng; phép cộng trên cell state tạo đường cao tốc cho gradient. GRU gọn hơn với hai cổng.
- Bidirectional nhìn cả hai phía, stacked cho biểu diễn sâu hơn. Seq2seq bị nút thắt ở vector ngữ cảnh, và việc gỡ nút thắt đó sinh ra attention.

Bài tiếp theo bắt đầu đúng chỗ bài này dừng: khi attention đã cho mỗi từ nhìn trực tiếp vào mọi từ khác, ta bỏ luôn vòng lặp hồi quy.

*Xem thêm:* self-attention, multi-head attention và encoder–decoder không cần hồi quy, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

<!-- EN -->

## I. When order carries meaning

This post is about neural networks for data where order carries meaning, such as text, time series and audio. It goes from the RNN and how to train it with BPTT, through vanishing and exploding gradients, to LSTMs, GRUs, encoder–decoder models and the road to attention, with hand calculations and numpy code.

First, read these two sentences:

> "Lan lends Minh a book."
> "Minh lends Lan a book."

Same five words, but the lender and the borrower have swapped places. If you only count words (a bag of words), the two sentences are identical. The information lives in the **order**.

Data where order carries meaning is called **sequence data**:

- Text: a sequence of words, characters or tokens.
- Time series: hourly power use, the temperature of a cold store every minute. "The price rose, then fell" and "the price fell, then rose" are two different stories, even though they pass through the same price levels.
- Audio: one second of speech recorded at 16 kHz is 16,000 numbers in a row.

The networks from earlier posts struggle with this kind of data:

- **Variable length.** An MLP needs a fixed-size input, but a comment can be 4 words or 400 words long. Cutting or padding to a fixed length is always a compromise.
- **No sharing of knowledge across positions.** If you flatten a sentence into one vector and feed it to an MLP, each position has its own weights. Learning that "not" at position 2 flips the meaning does not help when "not" appears at position 9.
- **Local view.** A 1D CNN does share weights, but each filter only sees a few neighboring steps. Linking two words 30 positions apart takes many stacked layers.

*See also:* sliding filters and the receptive field of convolutions, in [CNNs: teaching computers to see](#post-cnn)

People read differently: one word at a time, updating a summary in their head as they go. A Recurrent Neural Network (RNN) does exactly that.

---

## II. RNN: a loop with memory

### 1. The hidden state formula

At step \(t\), the RNN takes the input \(x_t\) and the **hidden state** \(h_{t-1}\) from the previous step, a vector that acts as memory:

$$
h_t = \tanh\left(W_h h_{t-1} + W_x x_t + b\right)
$$

Here \(W_h\) (size \(H \times H\)) turns the old memory into a contribution to the new memory, \(W_x\) (\(H \times D\)) reads the \(D\)-dimensional input, \(b\) is the bias, and usually \(h_0 = 0\). If you need an output at every step, add \(y_t = W_y h_t + b_y\) (then a softmax for classification).

This is just a familiar layer: multiply by a matrix, add a bias, apply an activation. The only new thing is that the input also includes the layer's own output from the previous step.

### 2. Unrolling the loop over time

An easier way to see it is to **unroll** the loop: for a sequence of length 4, draw 4 copies of the same cell, linked through the hidden state.

![A rolled RNN and the same RNN unrolled over time](assets/img/posts/rnn-lstm/rnn-unrolled.svg "Figure 1. Left: an RNN with its loop. Right: the same network unrolled over 4 steps; every step shares W_h, W_x and b")

Unrolled, an RNN looks like a 4-layer deep network, but **all 4 "layers" share one set of weights**. So the number of parameters stays the same no matter how long the sequence is, and what is learned at one position can be used at every other position. This is weight sharing across time, just as a CNN shares filters across space.

### 3. Three steps by hand

Take a very small RNN: a 2-dimensional hidden state and a single number as input.

$$
W_h = \begin{bmatrix} 0.5 & -0.4 \\ 0.3 & 0.6 \end{bmatrix}, \quad W_x = \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix}, \quad b = \begin{bmatrix} 0 \\ 0.1 \end{bmatrix}, \quad h_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

Let the RNN read sequence A \(= (1, 0, -1)\).

**Step 1** (\(x_1 = 1\)), the memory part is zero:

$$
z_1 = W_x \cdot 1 + b = \begin{bmatrix} 1.0 \\ -0.4 \end{bmatrix}, \quad h_1 = \tanh(z_1) = \begin{bmatrix} 0.762 \\ -0.380 \end{bmatrix}
$$

**Step 2** (\(x_2 = 0\)), only memory and bias are left:

$$
W_h h_1 = \begin{bmatrix} 0.5 \cdot 0.762 + (-0.4)(-0.380) \\ 0.3 \cdot 0.762 + 0.6 \cdot (-0.380) \end{bmatrix} = \begin{bmatrix} 0.533 \\ 0.001 \end{bmatrix}, \quad h_2 = \tanh\left(\begin{bmatrix} 0.533 \\ 0.101 \end{bmatrix}\right) = \begin{bmatrix} 0.488 \\ 0.100 \end{bmatrix}
$$

There is no new input, yet \(h_2\) is not zero: the network still "remembers" the 1 it just read.

**Step 3** (\(x_3 = -1\)):

$$
z_3 = W_h h_2 + W_x \cdot (-1) + b = \begin{bmatrix} 0.204 - 1.0 + 0 \\ 0.206 + 0.5 + 0.1 \end{bmatrix} = \begin{bmatrix} -0.796 \\ 0.806 \end{bmatrix}, \quad h_3 = \begin{bmatrix} -0.662 \\ 0.668 \end{bmatrix}
$$

Now reverse the order to get sequence B \(= (-1, 0, 1)\) and run it again (I checked with numpy):

| Sequence | Values | \(h_3\) |
| --- | --- | --- |
| A | 1, 0, −1 | (−0.662, 0.668) |
| B | −1, 0, 1 | (0.576, −0.418) |

Same "bag of values", but the two final states have almost opposite signs. A classifier on top of \(h_3\) can tell "rose then fell" from "fell then rose", which an MLP on a bag of words cannot do.

---

## III. Types of sequence tasks

The example above only reads the final state to classify, which is just one way to use an RNN. Depending on how you feed inputs and read outputs, the same RNN cell can solve four types of task:

| Type | Input → output | Example applications |
| --- | --- | --- |
| One to many | One input → a sequence | Image captioning; generating a melody from a seed note |
| Many to one | A sequence → one label | Sentiment of a product review; detecting a faulty machine from a vibration sensor sequence |
| Many to many, same length | One output for each input step | Named entity tagging (people, places) for each word; labeling the action in each video frame |
| Many to many, different length | Read the whole input sequence, then generate the output sequence | Machine translation; text summarization; speech to text |

![Four types of sequence task](assets/img/posts/rnn-lstm/sequence-tasks.svg "Figure 2. Light blue boxes are inputs, outlined boxes are RNN steps, yellow boxes are outputs. The last type uses two RNNs: an encoder that reads and a decoder that generates")

For **many to one**, we usually predict from the final state \(h_T\) only, so the network has to learn to pack the needed information into it. The last type is called **encoder–decoder** or **seq2seq**: one RNN reads and compresses the input sequence, another RNN generates the output sequence, so a 6-word source sentence can become an 8-word target sentence.

---

## IV. Character-level language models

An intuitive use of the many-to-many type is a **character-level language model**: the RNN reads text one character at a time and, at each step, predicts the **next character**. For "xin chào" ("hello" in Vietnamese), the (input → label) pairs are:

```
x → i,   i → n,   n → " ",   " " → c,   c → h,   h → à,   à → o
```

The output at each step goes through a softmax, and the loss is cross-entropy against the correct character. The text itself is the label; nobody has to annotate anything. With a large enough corpus, the network learns spelling, punctuation, and even that an opened bracket must be closed.

After training, we let the network write on its own: give it a prompt, get the distribution over the next character, **sample** one character, feed it in as the next input, and repeat. We sample instead of always taking the most likely character to avoid getting stuck in loops like "and and and".

The **temperature** \(T\) controls how "bold" the sampling is. It divides the logits before the softmax:

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

Suppose that after the prompt "xin ch" the network gives these logits for four candidates (numbers chosen by hand, recomputed with numpy):

| Next character | Logit | T = 0.5 | T = 1 | T = 2 |
| --- | --- | --- | --- | --- |
| "à" (xin chào, "hello") | 2.0 | 0.828 | 0.575 | 0.406 |
| "o" (xin cho…, "please give…") | 1.0 | 0.112 | 0.211 | 0.246 |
| "ú" (xin chú ý, "attention please") | 0.5 | 0.041 | 0.128 | 0.192 |
| "ờ" (xin chờ, "please wait") | 0.1 | 0.019 | 0.086 | 0.157 |

A small \(T\) makes the distribution peaked: the text is safe but repetitive. A large \(T\) makes it flat: more creative, but more likely to produce nonsense. This "predict the next piece, then sample" loop is also how large language models generate text; only the internal architecture and the scale differ.

*See also:* softmax, cross-entropy and the \(p - y\) gradient, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

---

## V. Training RNNs: Backpropagation Through Time

### 1. Backpropagation through the unrolled network

The examples above ran the RNN with weights chosen by hand; in practice the network has to learn them. An unrolled RNN is a multi-layer network, so we still train it with backpropagation (the chain rule from the loss back to the parameters). The name **Backpropagation Through Time (BPTT)** only stresses that we go backwards in time, from step \(T\) to step 1. Two points need attention:

- \(h_t\) affects the loss through the output at step \(t\) **and** through every later step, so the gradient at \(h_t\) is the sum of the two paths.
- \(W_h\) is shared across all steps, so its gradient is the **sum** of the contributions from every step:

$$
\frac{\partial L}{\partial W_h} = \sum_{t=1}^{T} \frac{\partial L}{\partial h_t} \, \frac{\partial h_t}{\partial W_h}\Big|_{h_{t-1} \text{ fixed}}
$$

*See also:* the chain rule and backpropagation layer by layer, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 2. Truncated BPTT

Full BPTT has to keep every \(h_t\) of the whole sequence in memory. A sensor log recorded every minute for a year has 525,600 steps, so that is not possible.

**Truncated BPTT** cuts the sequence into chunks, for example 200 steps (the sequence above becomes 2,628 chunks). Each chunk runs forward from the final state of the previous chunk, backpropagates only within those 200 steps, then passes its state to the next chunk but **cuts the gradient path** (in PyTorch, `h = h.detach()`). The state still carries information further than 200 steps, but the network is not directly taught dependencies longer than the chunk length.

---

## VI. Vanishing and exploding gradients

### 1. A product of Jacobians

Going back through that many steps has a cost. The gradient of the loss at step \(T\) with respect to a distant state \(h_k\) has to be multiplied through every step in between:

$$
\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T} \prod_{t=k+1}^{T} \frac{\partial h_t}{\partial h_{t-1}}, \qquad \frac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}\left(1 - h_t^2\right) W_h
$$

So the gradient is multiplied by \(W_h\) exactly \(T - k\) times, interleaved with the tanh derivative \(1 - h_t^2 \in (0, 1]\). Replace the matrix with a single number to make it easier to picture:

$$
0.9^{50} \approx 0.0052, \qquad 1.1^{50} \approx 117.4
$$

The two numbers differ by only 0.2 per step, yet after 50 steps the results are more than four orders of magnitude apart. For a matrix, the role of this "number" is played by the singular values of \(W_h\).

- **Vanishing gradients:** the signal from distant steps is close to zero by the time it arrives. The network cannot learn that a "but" at the start of the second clause reverses the whole review. The danger is that it is **silent**: the loss still goes down thanks to short-range relations.
- **Exploding gradients:** one update throws the weights far away, and the loss jumps or turns into `NaN`. This failure is noisy but easy to spot.

### 2. A numpy simulation

Simulate a 32-dimensional RNN with tanh. \(W_h\) is \(\gamma\) times an orthogonal matrix, so all its singular values equal \(\gamma\). Run 50 steps forward, multiply the Jacobians together and measure the norm of \(\partial h_t / \partial h_0\):

```
import numpy as np

def jacobian_norms(gamma, T=50, n=32, seed=0):
    """Norm of dh_t/dh_0 after t steps, with W_h = gamma * (orthogonal matrix)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    W_h = gamma * Q                      # every singular value of W_h equals gamma
    W_x = rng.normal(scale=0.1, size=(n, 1))
    xs = rng.normal(size=(T, 1))
    h, J, norms = np.zeros(n), np.eye(n), []
    for t in range(T):
        h = np.tanh(W_h @ h + W_x @ xs[t])
        J = np.diag(1 - h**2) @ W_h @ J  # multiply in one more Jacobian each step
        norms.append(np.linalg.norm(J, 2))
    return np.array(norms)

for gamma in (0.8, 1.0, 1.5):
    r = jacobian_norms(gamma)
    print(f"gamma={gamma}: " + "  ".join(f"t={t}: {r[t-1]:.2e}" for t in (1, 10, 25, 50)))
```

Output:

```
gamma=0.8: t=1: 8.00e-01  t=10: 8.97e-02  t=25: 2.30e-03  t=50: 5.09e-06
gamma=1.0: t=1: 1.00e+00  t=10: 7.21e-01  t=25: 2.97e-01  t=50: 6.18e-02
gamma=1.5: t=1: 1.50e+00  t=10: 1.70e+01  t=25: 3.47e+01  t=50: 3.31e+02
```

![Gradient norm versus number of steps back](assets/img/posts/rnn-lstm/gradient-norm.svg "Figure 3. Norm of ∂h_t/∂h_0 versus number of steps, log-scale vertical axis. Data from the numpy simulation above")

With \(\gamma = 0.8\), after 50 steps the gradient is only about \(5 \times 10^{-6}\). Even with a "just right" \(\gamma = 1\), only about 6% of the gradient is left, because the tanh derivative never exceeds 1. With \(\gamma = 1.5\), the gradient grows by a factor of hundreds; not exactly \(1.5^t\), because tanh saturation holds it back, but enough to wreck an update.

### 3. Gradient clipping

Exploding gradients have a simple fix: **gradient clipping**. Let \(g\) be the full gradient of the model and \(\tau\) a threshold; if the norm exceeds the threshold, shrink it but keep the direction:

$$
g \leftarrow g \cdot \min\left(1, \frac{\tau}{\lVert g \rVert}\right)
$$

For example, \(g = (3, 4)\) has norm 5; with \(\tau = 1\) it becomes \((0.6, 0.8)\): same direction, shorter step. In PyTorch this is `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, placed between `loss.backward()` and `optimizer.step()`.

*See also:* gradient clipping and other techniques for stable training, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)

Vanishing is harder: you cannot amplify a signal that is close to zero without amplifying the noise too. You need a path where the gradient is **not multiplied by \(W_h\) and tanh at every step**. That is the job of the LSTM.

---

## VII. LSTM and GRU: memory with gates

### 1. The cell state and three gates

**Long Short-Term Memory** (LSTM, Hochreiter and Schmidhuber, 1997) adds a second vector, the **cell state** \(c_t\), which works like a conveyor belt running through time. Information on the belt is only **multiplied** by a factor (to erase part of it) and **added** to with new information. No matrix multiplication or tanh blocks the main path.

The edits are decided by three **gates**. Each gate is a sigmoid layer that outputs numbers in \((0, 1)\), like a valve for each component. With \(\odot\) as element-wise multiplication, \(W\) as the matrices for the input and \(U\) for the hidden state:

$$
\begin{aligned}
f_t &= \sigma\left(W_f x_t + U_f h_{t-1} + b_f\right) \\
i_t &= \sigma\left(W_i x_t + U_i h_{t-1} + b_i\right) \\
o_t &= \sigma\left(W_o x_t + U_o h_{t-1} + b_o\right) \\
\tilde{c}_t &= \tanh\left(W_c x_t + U_c h_{t-1} + b_c\right) \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

\(f_t\) is the **forget gate**, \(i_t\) the **input gate**, \(o_t\) the **output gate**, and \(\tilde{c}_t\) the candidate content (exactly the plain RNN formula). The most important line is the one for \(c_t\): take the old memory, keep part of it according to the forget gate, then **add** the new content that passed through the input gate. The output gate chooses which part of the memory is exposed as \(h_t\), which is used for prediction and passed to the next step.

![Diagram of an LSTM cell](assets/img/posts/rnn-lstm/lstm-cell.svg "Figure 4. An LSTM cell: the cell state runs along the top and is only multiplied (forget gate) and added to (input gate × candidate content). The output gate chooses which part becomes h_t")

### 2. What question does each gate answer?

Imagine an LSTM reading this review: *"At first I was quite disappointed because delivery was slow, but after a week of use I found the battery lasts a very long time."*

| Gate | The question it answers | Example while reading the review above |
| --- | --- | --- |
| Forget gate \(f_t\) | Which part of the old memory is no longer worth keeping? | On "but": sharply reduce the "customer is disappointed" memory |
| Input gate \(i_t\) | Which new information is worth writing, and how strongly? | On "battery lasts a very long time": write a strong positive signal; on "I", "of": write almost nothing |
| Output gate \(o_t\) | Which part of the memory is needed right now? | After "the battery", to predict the next word it only needs to expose "talking about the battery"; the delivery issue is kept but not exposed |

This is only an interpretation to make it easier to picture. In practice the gates are multi-dimensional vectors, and the network learns by itself how to use each dimension.

### 3. Why does the cell state path help gradients travel far?

Look only at the straight path along the conveyor belt:

$$
\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t)
$$

Compared with a plain RNN, this Jacobian has **no \(W_h\)** and **no tanh derivative**. Going back 50 steps, the gradient is only multiplied by 50 forget-gate vectors, and the gate values are **learned** by the network from the data. When it needs long memory, the network keeps \(f_t\) close to 1: with \(f_t \approx 0.97\), after 50 steps \(0.97^{50} \approx 0.22\) remains, compared with about \(5 \times 10^{-6}\) for the RNN with \(\gamma = 0.8\) above. When old information is no longer useful, the network pushes \(f_t\) towards 0 to erase it.

This is the same "gradient highway" idea as the residual connection in ResNet: **addition** gives the gradient a straight path, only along time instead of along depth.

A practical tip: initialize the **forget gate bias to 1** so that \(f_t \approx \sigma(1) \approx 0.73\) from the start. But \(0.73^{50} \approx 1.6 \times 10^{-7}\), so this trick only helps at the start; to remember very far back, the network still has to learn to push \(f_t\) close to 1.

### 4. GRU: a leaner version

The **Gated Recurrent Unit** (GRU, Cho et al., 2014) drops the separate cell state and uses only two gates:

$$
\begin{aligned}
z_t &= \sigma\left(W_z x_t + U_z h_{t-1} + b_z\right) \\
r_t &= \sigma\left(W_r x_t + U_r h_{t-1} + b_r\right) \\
\tilde{h}_t &= \tanh\left(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\right) \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
\end{aligned}
$$

The **update gate** \(z_t\) merges the roles of forgetting and input: close to 0 keeps the old memory, close to 1 replaces it with new content. The **reset gate** \(r_t\) decides how much of the old memory to look at when computing the new content. The last line is still an **additive** blend, so the GRU also has a gradient highway. (Some libraries, PyTorch included, swap the roles of \(z_t\) and \(1 - z_t\); the idea is the same.)

Each linear block has \(H(H + D + 1)\) parameters; an RNN has 1 block, a GRU 3, an LSTM 4. With \(D = 50\), \(H = 128\):

| Criterion | Plain RNN | LSTM | GRU |
| --- | --- | --- | --- |
| Number of gates | 0 | 3 | 2 |
| State carried along | \(h_t\) | \(h_t\) and \(c_t\) | \(h_t\) |
| Number of parameters (D = 50, H = 128) | 22,912 | 91,648 (4×) | 68,736 (3×) |
| Long-range memory | Poor | Good | Good |

(PyTorch uses two bias vectors per block, so the real count is slightly higher, but the ratios are the same.) On many tasks LSTM and GRU perform about the same; the GRU is about a quarter lighter. The most practical approach is to try both on the validation set.

---

## VIII. Variants: bidirectional, stacked and seq2seq

### 1. Bidirectional and stacked

RNN, LSTM and GRU cells can also be combined in several ways. A plain RNN reads only left to right, so \(h_t\) only knows the past. But in "Bạn ấy đá bóng rất giỏi" ("He plays football very well") and "Hòn đá này rất nặng" ("This stone is very heavy"), telling whether "đá" is a verb ("kick") or a noun ("stone") requires looking at the words that follow. A **bidirectional RNN** runs one RNN forwards and one backwards, then concatenates the two states at each position:

$$
h_t = \left[\overrightarrow{h}_t \,;\, \overleftarrow{h}_t\right]
$$

The cost: you need the **whole sequence** before computing. It suits offline tasks (word tagging, text classification), and **cannot** be used for forecasting or streaming, because the "later" part has not happened yet.

A **stacked RNN** stacks several layers: the sequence of hidden states from the lower layer is the input sequence of the upper layer. Lower layers learn local patterns; upper layers learn more abstract ones. 2 to 4 layers are common, with dropout between layers.

*See also:* dropout and other ways to fight overfitting, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)

### 2. Seq2seq and the context vector bottleneck

The **seq2seq** architecture (Sutskever et al., 2014) uses an LSTM encoder to read the whole source sentence and takes its final state as the **context vector** \(c\). An LSTM decoder then starts from \(c\) and generates the target sentence one token at a time, feeding each generated token in as the next input.

![Seq2seq with the context vector bottleneck](assets/img/posts/rnn-lstm/seq2seq-bottleneck.svg "Figure 5. The encoder compresses the whole sequence into one fixed-size vector c, and the decoder must generate the entire output from c alone")

The problem sits right in the middle of the figure: whether the source sentence has 5 words or 50, all the information has to squeeze through **one fixed vector**. This is the **bottleneck**. The longer the sentence, the more easily details from its beginning get drowned out, and the translation quality of plain seq2seq drops clearly.

The fix (Bahdanau et al., 2014): keep **all** encoder states \(h_1, \dots, h_T\), and at each generation step let the decoder compute weights for which positions of the source sentence to "look at" most. That is **attention**. In 2017 the Transformer went one step further: it dropped the recurrent loop entirely, kept only attention, and processed the whole sentence in parallel.

---

## IX. Hands-on: an LSTM in numpy

To see how the gates react to data, the code below implements exactly the six lines of the LSTM formula and lets an untrained LSTM (2-dimensional input, 3-dimensional state) read 4 days of standardized weather data. The weights of the four blocks are packed into one matrix with \(4H\) rows, as real libraries do.

```
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def lstm_step(x, h_prev, c_prev, W, U, b):
    # W: (4H, D), U: (4H, H), b: (4H,) ordered as [f, i, g, o]
    H = h_prev.shape[0]
    z = W @ x + U @ h_prev + b
    f = sigmoid(z[0:H])          # forget gate
    i = sigmoid(z[H:2*H])        # input gate
    g = np.tanh(z[2*H:3*H])      # candidate content
    o = sigmoid(z[3*H:4*H])      # output gate
    c = f * c_prev + i * g       # update the cell state
    h = o * np.tanh(c)
    return h, c, f

rng = np.random.default_rng(42)
D, H = 2, 3
W = rng.normal(scale=0.5, size=(4*H, D))
U = rng.normal(scale=0.5, size=(4*H, H))
b = np.zeros(4*H)
b[0:H] = 1.0                     # forget gate bias = 1: "remember" by default

xs = np.array([[ 0.5, -1.0],    # 4 days × [temperature, humidity], standardized
               [ 1.0,  0.0],
               [-0.5,  1.0],
               [ 0.0,  0.5]])

h, c = np.zeros(H), np.zeros(H)
for t, x in enumerate(xs, start=1):
    h, c, f = lstm_step(x, h, c, W, U, b)
    print(f"t={t}  f={np.round(f, 2)}  c={np.round(c, 3)}  h={np.round(h, 3)}")
```

Output:

```
t=1  f=[0.83 0.67 0.76]  c=[-0.273  0.301  0.236]  h=[-0.149  0.167  0.138]
t=2  f=[0.77 0.8  0.45]  c=[-0.147  0.381  0.204]  h=[-0.082  0.17   0.125]
t=3  f=[0.6  0.79 0.66]  c=[ 0.175  0.141 -0.155]  h=[ 0.069  0.058 -0.06 ]
t=4  f=[0.67 0.78 0.68]  c=[ 0.237  0.026 -0.227]  h=[ 0.115  0.012 -0.109]
```

Thanks to the bias of 1, the forget gates mostly sit around 0.6–0.8 from the start; one dimension drops to 0.45 at step 2 because the input pushes it down, so the gate already reacts to the data even before training. \(h\) is smaller than \(c\) because the output gate is about half open. Add a linear layer on \(h\) at the last step and you have a many-to-one model (for example, predicting whether it will rain tomorrow).

In practice we use a library. The block below is a PyTorch illustration (not run in this post): a sequence classifier with a two-layer bidirectional LSTM.

```
import torch
from torch import nn

class SeqClassifier(nn.Module):
    def __init__(self, n_features=8, hidden=32, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden,
                            num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.head = nn.Linear(2 * hidden, n_classes)   # 2 for the two directions

    def forward(self, x):                # x: (batch, T, n_features)
        out, (h_n, c_n) = self.lstm(x)   # h_n: (num_layers*2, batch, hidden)
        last = torch.cat([h_n[-2], h_n[-1]], dim=1)   # top layer, both directions
        return self.head(last)
```

`batch_first=True` gives tensors the shape (batch, time, features); `dropout` only applies between stacked layers. If you switch to `nn.GRU`, the layer returns `out, h_n`, with no `c_n`.

---

## X. RNNs/LSTMs today and three common mistakes

### 1. When are they still worth using?

Transformers have replaced RNNs in most large-scale language tasks, but RNNs/LSTMs are still a sensible choice for:

- Small and medium time series: demand forecasting, anomaly detection from sensors. A small LSTM is easy to train and less prone to overfitting than a Transformer on a few thousand series.
- Small devices: on microcontrollers, watches and earbuds, a GRU with a few tens of thousands of parameters uses little memory and power.
- Streaming: an RNN keeps only one state vector, so each new step costs the same amount of compute, while a Transformer has to look back over the past, so its cost grows with the context length. For wake-word detection, "constant memory" is very valuable.

Transformers win when data is large, very long-range relations matter, and GPUs are available for parallel training.

### 2. Three common mistakes

**1. Taking the final state from the wrong place when there is padding.** Putting sequences of different lengths in one batch usually means padding zeros at the end. If you take `out[:, -1]`, then for short sequences you get the state after reading a run of zeros. The network does not raise an error; it just gets worse. Take the output at the real last position of each sequence, or use `pack_padded_sequence` so the RNN skips the padding.

**2. Carrying state across batches without cutting the gradient.** With truncated BPTT, forgetting `detach()` makes the computation graph grow across every batch: memory climbs until it runs out, or PyTorch complains about backpropagating twice. And if sequences in different batches are unrelated, reset the state to zero; do not let customer A's memory leak into customer B.

**3. Letting the future leak into the past.** Common forms: fitting a scaler on the whole series before splitting, splitting train/test at random instead of by a time cutoff, or using a bidirectional model for forecasting. Validation looks great, then the model collapses in production. The rule: everything the model uses at time \(t\) must be available at time \(t\).

*See also:* how to split data and evaluate correctly, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## XI. Summary

- In sequence data, changing the order changes the meaning, and sequences have different lengths. An RNN handles this with a loop: a single set of weights applied again at every step, and a state vector that carries information from one step to the next.
- The same RNN can solve four types of sequence task, including text generation by sampling.
- RNNs are trained with BPTT (truncated BPTT for long sequences). The product of Jacobians makes gradients vanish or explode; exploding is fixed with gradient clipping, vanishing needs a different architecture.
- The LSTM adds a cell state and three gates; addition on the cell state creates a gradient highway. The GRU is leaner, with two gates.
- Bidirectional models look both ways; stacked models give deeper representations. Seq2seq has a bottleneck at the context vector, and removing that bottleneck gave rise to attention.

The next post starts exactly where this one stops: once attention lets every word look directly at every other word, we drop the recurrent loop altogether.

*See also:* self-attention, multi-head attention and an encoder–decoder without recurrence, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)
