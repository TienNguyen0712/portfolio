---
category: "found"
date: { "vi": "25/10/2026", "en": "Oct 25, 2026" }
title: { "vi": "Nền tảng toán cho Học Sâu", "en": "Math foundations for deep learning" }
description: { "vi": "Vector và ma trận, softmax, cross-entropy và MLE, chain rule, gradient descent và Adam: phần toán đi cùng một bước huấn luyện mạng nơ-ron.", "en": "Vectors and matrices, softmax, cross-entropy and MLE, the chain rule, gradient descent and Adam: the math behind one training step of a neural network." }
tags: { "vi": ["Học sâu", "Toán", "Gradient", "Optimizer"], "en": ["Deep learning", "Math", "Gradient", "Optimizer"] }
views: 2
---

## Tổng quan

Bài này giải thích phần toán nằm sau một bước huấn luyện mạng nơ-ron. Một bước như vậy đi qua đúng năm phần toán, theo thứ tự:

1. Đại số tuyến tính: dữ liệu đi qua các layer bằng phép nhân ma trận.
2. Xác suất: điểm số đầu ra được đổi thành xác suất bằng softmax.
3. Hàm loss: cross-entropy đo xác suất đó sai bao nhiêu so với nhãn thật.
4. Chain rule: tính gradient của loss theo từng trọng số (backpropagation).
5. Tối ưu: dùng gradient để cập nhật trọng số (Gradient Descent, Momentum, Adam).

Bài đi lần lượt từng phần, mỗi phần có một ví dụ tính tay. Phần cuối bước ra ngoài vòng huấn luyện để nhìn vào chính ma trận: trị riêng, PCA và SVD, nền tảng của giảm chiều dữ liệu và LoRA. Các thư viện như PyTorch tự làm phần lớn những phép tính này, nhưng hiểu cơ chế bên dưới giúp bạn tránh lỗi sai kích thước ma trận và gỡ lỗi khi gradient bị triệt tiêu hoặc bùng nổ.

---

## 1. Vector, ma trận và một layer

### Một layer là một phép nhân ma trận

Một mẫu dữ liệu có \(d\) đặc trưng được viết thành vector \(x \in \mathbb{R}^d\). Một layer có \(m\) nơ-ron gồm ma trận trọng số \(W\) kích thước \(m \times d\) và vector bias \(b \in \mathbb{R}^m\):

$$
z = Wx + b
$$

Mỗi phần tử \(z_i\) là tổng có trọng số của các đặc trưng: hàng thứ \(i\) của \(W\) nhân với \(x\), cộng \(b_i\).

**Ví dụ:** với \(x = (1, 2)\), \(b = (0, -1)\) và

$$
W = \begin{pmatrix} 0.5 & -1 \\ 1 & 1 \end{pmatrix}
$$

ta có:

- \(z_1 = 0.5 \cdot 1 + (-1) \cdot 2 + 0 = -1.5\)
- \(z_2 = 1 \cdot 1 + 1 \cdot 2 - 1 = 2\)

### Hàm kích hoạt: vì sao cần phi tuyến

Sau phép nhân ma trận, mạng áp dụng một hàm kích hoạt, phổ biến nhất là ReLU: \(\text{ReLU}(z) = \max(0, z)\). Với ví dụ trên, \(\text{ReLU}(z) = (0, 2)\).

Nếu bỏ hàm kích hoạt, hai layer chồng lên nhau chỉ là \(W_2(W_1x) = (W_2W_1)x\), tức vẫn chỉ là một phép biến đổi tuyến tính. Mạng sâu bao nhiêu cũng không học được quan hệ phi tuyến. Hàm kích hoạt là thứ cho phép mạng học những đường biên phức tạp.

### Xử lý cả batch cùng lúc

Khi huấn luyện, ta đưa vào \(n\) mẫu một lúc, xếp thành ma trận \(X\) kích thước \(n \times d\):

$$
Z = XW^\top + b
$$

| Đại lượng | Kích thước | Ý nghĩa |
| --- | --- | --- |
| \(X\) | \(n \times d\) | \(n\) mẫu, mỗi mẫu \(d\) đặc trưng |
| \(W\) | \(m \times d\) | \(m\) nơ-ron, mỗi nơ-ron \(d\) trọng số |
| \(b\) | \(m\) | một bias cho mỗi nơ-ron, cộng vào mọi hàng |
| \(Z\) | \(n \times m\) | đầu ra của layer cho cả batch |

Lỗi hay gặp nhất khi viết code deep learning là sai kích thước ma trận. Viết bảng kích thước như trên trước khi code sẽ tránh được phần lớn lỗi này.

---

## 2. Từ điểm số đến xác suất: Softmax

Layer cuối của mô hình phân loại \(K\) lớp cho ra \(K\) điểm số \(z_1, \dots, z_K\) (gọi là logits). Softmax đổi chúng thành xác suất, dương và có tổng bằng 1:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

**Ví dụ:** với \(z = (2, 1, 0)\):

- \(e^2 \approx 7.389\), \(e^1 \approx 2.718\), \(e^0 = 1\), tổng \(\approx 11.107\)
- \(p \approx (0.665,\ 0.245,\ 0.090)\)

Lớp có điểm cao nhất nhận xác suất cao nhất, nhưng các lớp khác vẫn có phần. Với bài toán hai lớp, softmax rút gọn thành hàm sigmoid \(\sigma(z) = \frac{1}{1 + e^{-z}}\).

Xác suất từ softmax chưa chắc đã "đúng" theo nghĩa thực tế: mô hình có thể nói 0.9 nhưng thực ra chỉ đúng 70% số lần.

*Xem thêm:* cách kiểm tra xác suất có đáng tin không, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

---

## 3. Cross-Entropy, Likelihood và MLE

### Vì sao cần hàm loss

Hàm loss đo mức độ dự đoán của mô hình không khớp với nhãn thật. Gradient của loss sẽ được dùng để điều chỉnh tham số, nên loss phải là một con số duy nhất và tính đạo hàm được.

### Cross-Entropy cho phân loại

Với một mẫu có nhãn đúng \(y\), nếu mô hình dự đoán xác suất cho lớp đúng là \(p_y\), cross-entropy là:

$$
\boxed{L = -\ln(p_y)}
$$

| Xác suất cho lớp đúng | Loss | Nhận xét |
| --- | --- | --- |
| 0.9 | \(-\ln 0.9 \approx 0.105\) | Tự tin và đúng: loss nhỏ |
| 0.7 | \(-\ln 0.7 \approx 0.357\) | Đúng nhưng chưa chắc chắn |
| 0.1 | \(-\ln 0.1 \approx 2.303\) | Tự tin nhưng sai: loss lớn |

Loss tăng rất nhanh khi \(p_y\) tiến về 0. Đó là lý do cross-entropy phạt mạnh những dự đoán rất tự tin nhưng sai.

### Likelihood và MLE liên quan thế nào?

- Likelihood: đo mức độ dữ liệu quan sát được phù hợp với một bộ tham số. Với \(n\) mẫu độc lập, likelihood là tích \(\prod_{i} p_{y_i}\).
- Maximum Likelihood Estimation (MLE): chọn bộ tham số làm likelihood lớn nhất.
- Negative log-likelihood: lấy log để biến tích thành tổng (dễ tính và không bị tràn số), rồi đổi dấu để biến bài toán tìm cực đại thành tìm cực tiểu:

$$
-\ln \prod_{i=1}^{n} p_{y_i} = \sum_{i=1}^{n} -\ln p_{y_i}
$$

Vế phải chính là tổng cross-entropy trên dữ liệu. Vì vậy tối thiểu hóa cross-entropy chính là thực hiện MLE cho mô hình phân loại.

### Gradient của Softmax + Cross-Entropy

Khi ghép softmax với cross-entropy, gradient theo logits rút gọn thành một công thức rất gọn:

$$
\boxed{\frac{\partial L}{\partial z} = p - y}
$$

trong đó \(y\) là nhãn dạng one-hot. Với ví dụ \(p = (0.665, 0.245, 0.090)\) và lớp đúng là lớp 1, \(y = (1, 0, 0)\):

$$
p - y = (-0.335,\ 0.245,\ 0.090)
$$

Gradient âm ở lớp đúng (cần tăng điểm), dương ở các lớp sai (cần giảm điểm). Khi mô hình dự đoán hoàn hảo, \(p = y\) và gradient bằng 0.

*Xem thêm:* cross-entropy dùng làm metric đánh giá (Log Loss), trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## 4. Chain Rule và Backpropagation

### Vì sao cần Chain Rule?

Loss không phụ thuộc trực tiếp vào trọng số. Nó phụ thuộc vào dự đoán, dự đoán phụ thuộc vào các phép tính trung gian, và các phép tính đó mới phụ thuộc vào trọng số. Muốn biết trọng số \(w\) ảnh hưởng đến loss thế nào, cần nối đạo hàm qua từng bước. Đó là chain rule, quy tắc đạo hàm của hàm hợp.

### Ví dụ một trọng số

Xét mô hình \(y = wx\) với loss \(L = (y - t)^2\), trong đó \(t\) là giá trị đúng:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial w} = 2(y - t) \cdot x
$$

**Tính bằng số:** \(x = 2\), \(t = 4\), \(w = 1\).

- Forward: \(y = 2\), \(L = (2 - 4)^2 = 4\)
- Backward: \(\frac{\partial L}{\partial w} = 2(2 - 4) \cdot 2 = -8\)
- Cập nhật với \(\eta = 0.1\): \(w = 1 - 0.1 \cdot (-8) = 1.8\)
- Kiểm tra: \(y = 3.6\), \(L = 0.16\). Loss giảm từ 4 xuống 0.16 sau một bước.

### Mở rộng cho một layer

Với layer \(z = Wx + b\) theo sau là softmax và cross-entropy, chain rule cho:

$$
\frac{\partial L}{\partial W} = (p - y)\, x^\top, \qquad \frac{\partial L}{\partial b} = p - y
$$

Gradient \(\frac{\partial L}{\partial W}\) có cùng kích thước với \(W\) (\(m \times d\)), vì mỗi trọng số cần đúng một con số cho biết nên tăng hay giảm.

Backpropagation chỉ là áp dụng chain rule có hệ thống: tính forward từ đầu vào đến loss, lưu lại các giá trị trung gian, rồi đi ngược từ loss về từng layer. Mỗi layer nhận gradient từ layer sau, nhân với đạo hàm của chính nó và truyền tiếp về phía trước. Các thư viện như PyTorch làm việc này tự động (autograd), nhưng hiểu cơ chế giúp bạn gỡ lỗi khi gradient bị triệt tiêu hoặc bùng nổ.

---

## 5. Gradient Descent: từ gradient đến cập nhật tham số

Backpropagation cho ta gradient của loss theo từng trọng số. Việc còn lại là dùng gradient đó để cập nhật trọng số sao cho loss giảm.

### Gradient cho biết điều gì?

Xét hàm loss đơn giản \(L(w) = (w - 3)^2\). Mục tiêu là tìm \(w\) làm \(L\) nhỏ nhất. Đạo hàm:

$$
\frac{dL}{dw} = 2(w - 3)
$$

Đạo hàm cho biết loss thay đổi theo chiều nào và nhanh đến mức nào khi \(w\) thay đổi một lượng nhỏ:

- Gradient âm: tăng \(w\) một chút sẽ làm loss giảm.
- Gradient dương: tăng \(w\) một chút sẽ làm loss tăng.
- Gradient bằng 0: điểm đó có thể là cực tiểu, cực đại hoặc điểm yên ngựa.

### Công thức cập nhật

$$
\boxed{w_{\text{new}} = w_{\text{old}} - \eta \frac{dL}{dw}}
$$

- \(w_{\text{old}}\): tham số hiện tại.
- \(\eta\) (learning rate): kích thước bước cập nhật.
- Dấu trừ: đi ngược hướng gradient, tức hướng làm loss giảm.

![Gradient Descent trên hàm bậc hai](assets/img/posts/toan-hoc-hoc-sau/gradient-descent.svg "Hình 1. Ví dụ: L(w) = (w − 3)², bắt đầu từ w = 0 với η = 0.25")

### Chọn learning rate

Với hàm trên, thay công thức cập nhật vào ta được:

$$
w_{\text{new}} - 3 = (1 - 2\eta)(w_{\text{old}} - 3)
$$

Khoảng cách tới cực tiểu được nhân với \((1 - 2\eta)\) sau mỗi bước, nên:

| \(\eta\) | Hệ số \(1 - 2\eta\) | Điều xảy ra (bắt đầu từ \(w = 0\)) |
| --- | --- | --- |
| 0.05 | 0.9 | Hội tụ nhưng chậm: sau 10 bước \(w \approx 1.95\) |
| 0.25 | 0.5 | Hội tụ nhanh: 0 → 1.5 → 2.25 → 2.63 (Hình 1) |
| 0.5 | 0 | Tới đúng \(w = 3\) sau một bước |
| 1.0 | −1 | Dao động mãi giữa 0 và 6 |
| 1.1 | −1.2 | Phân kỳ: \(w\) ngày càng xa 3 |

Với mạng nơ-ron thật, không tính được \(\eta\) tối ưu như vậy. Learning rate quá lớn thường làm loss dao động hoặc thành NaN, quá nhỏ làm loss giảm rất chậm. Vì vậy người ta hay thử theo bậc (1e-2, 1e-3, 1e-4) rồi theo dõi đường loss.

---

## 6. Từ Gradient Descent đến Adam

Ví dụ ở phần trước dùng một hàm loss đơn giản, tính được gradient chính xác. Với mạng thật, gradient được tính trên dữ liệu, nên câu hỏi đầu tiên là mỗi bước cập nhật dùng bao nhiêu dữ liệu.

### Batch, Stochastic và Mini-batch

- Batch Gradient Descent: tính gradient trên toàn bộ dữ liệu cho mỗi bước. Chính xác nhưng quá chậm với dữ liệu lớn.
- Stochastic Gradient Descent (SGD): mỗi bước chỉ dùng một mẫu. Nhanh nhưng gradient rất nhiễu.
- Mini-batch: mỗi bước dùng một nhóm nhỏ (thường 32–512 mẫu). Đây là cách gần như mọi mô hình deep learning được huấn luyện, và khi nói "SGD" người ta thường ngầm hiểu là mini-batch.

### Momentum

Gradient của mini-batch dao động từ bước này sang bước khác. Momentum lấy trung bình động của gradient để đi mượt hơn:

$$
v_t = \beta v_{t-1} + g_t, \qquad w_t = w_{t-1} - \eta v_t
$$

với \(g_t\) là gradient ở bước \(t\), thường chọn \(\beta = 0.9\). Những hướng mà gradient đổi dấu liên tục sẽ triệt tiêu nhau. Những hướng mà gradient luôn cùng chiều sẽ được tăng tốc.

### Adam

Adam kết hợp momentum với việc chia bước cho từng tham số theo độ lớn gradient của chính tham số đó:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad w_t = w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

- \(m_t\): trung bình động của gradient (hướng đi).
- \(v_t\): trung bình động của bình phương gradient (độ lớn). Tham số nào có gradient lớn sẽ được chia cho số lớn, nên bước đi của mọi tham số có cỡ tương đương nhau.
- \(\hat{m}_t, \hat{v}_t\): hiệu chỉnh vì \(m_0 = v_0 = 0\) làm các bước đầu bị lệch về 0.
- Giá trị mặc định: \(\eta = 10^{-3}\), \(\beta_1 = 0.9\), \(\beta_2 = 0.999\), \(\epsilon = 10^{-8}\).

| Optimizer | Ưu điểm | Nhược điểm | Khi nào dùng |
| --- | --- | --- | --- |
| SGD | Đơn giản, thường tổng quát hóa tốt | Nhạy với learning rate, chậm | Baseline, bài toán nhỏ |
| SGD + Momentum | Nhanh và ổn định hơn SGD | Thêm một siêu tham số \(\beta\) | CNN cho ảnh |
| Adam / AdamW | Ít phải chỉnh learning rate, hội tụ nhanh | Tốn thêm bộ nhớ cho \(m\) và \(v\) | Mặc định cho Transformer và LLM |

AdamW là biến thể của Adam tách weight decay (regularization L2) ra khỏi bước cập nhật gradient. Hầu hết LLM hiện nay được huấn luyện bằng AdamW.

---

## 7. Trị riêng, PCA và SVD

Sáu phần trên đi theo một bước huấn luyện. Phần này nhìn vào chính ma trận: nó kéo giãn không gian theo những hướng nào? Câu hỏi đó dẫn tới trị riêng, PCA (giảm chiều dữ liệu) và SVD (nén ma trận, ý tưởng đứng sau LoRA).

### Trị riêng và vector riêng: những hướng chỉ bị kéo giãn

Nhân một vector với ma trận \(A\) thường làm vector đó vừa đổi độ dài vừa đổi hướng. Nhưng có một số hướng đặc biệt mà \(A\) chỉ kéo giãn (hoặc co lại, hoặc lật ngược), không xoay:

$$
Av = \lambda v, \qquad v \neq 0
$$

Khi đó \(v\) là **vector riêng** (eigenvector) và \(\lambda\) là **trị riêng** (eigenvalue), tức hệ số kéo giãn theo hướng đó.

**Ví dụ tính tay:** với

$$
A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}
$$

*Bước 1, tìm \(\lambda\).* Phương trình \((A - \lambda I)v = 0\) chỉ có nghiệm \(v \neq 0\) khi ma trận \(A - \lambda I\) suy biến, tức định thức bằng 0:

$$
\det(A - \lambda I) = (4 - \lambda)(3 - \lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)
$$

Vậy \(\lambda_1 = 5\) và \(\lambda_2 = 2\). Mẹo kiểm tra nhanh: tổng các trị riêng bằng vết của ma trận (4 + 3 = 7), tích bằng định thức (4 · 3 − 1 · 2 = 10).

*Bước 2, tìm \(v\) cho từng \(\lambda\):*

- \(\lambda_1 = 5\): hàng đầu của \(A - 5I\) là \((-1, 1)\), nên \(-v_x + v_y = 0\). Chọn \(v_1 = (1, 1)\). Kiểm tra: \(Av_1 = (5, 5) = 5v_1\).
- \(\lambda_2 = 2\): hàng đầu của \(A - 2I\) là \((2, 1)\), nên \(2v_x + v_y = 0\). Chọn \(v_2 = (1, -2)\). Kiểm tra: \(Av_2 = (2, -4) = 2v_2\).

Một vector bất kỳ thì không như vậy. Với \(x = (1, 0)\), ta có \(Ax = (4, 2)\): hướng đã thay đổi.

![Vector riêng của một ma trận 2x2](assets/img/posts/toan-hoc-hoc-sau/eigenvectors.svg "Hình 2. A chỉ kéo giãn (1, 1) gấp 5 lần và (1, −2) gấp 2 lần, nhưng làm (1, 0) đổi hướng")

numpy cho cùng kết quả (khối code ở cuối phần này). Vector riêng chỉ xác định đến một hệ số nhân, nên numpy trả về bản có độ dài 1: \((0.707, 0.707)\) cùng hướng với \((1, 1)\), và \((-0.447, 0.894)\) là \(-(1, -2)\) chia cho \(\sqrt{5}\).

Vì sao trị riêng quan trọng? Nếu nhân một vector với \(A\) nhiều lần liên tiếp, thành phần theo \(v_1\) bị nhân \(5^k\), thành phần theo \(v_2\) chỉ bị nhân \(2^k\), nên hướng có trị riêng lớn nhất sẽ lấn át. Trị riêng lớn hơn 1 làm giá trị bùng nổ, nhỏ hơn 1 làm giá trị tắt dần. Đây cũng là trực giác đằng sau gradient bùng nổ hoặc triệt tiêu khi nhân qua nhiều layer ở phần 4.

### Ma trận hiệp phương sai

Cho dữ liệu \(X\) gồm \(n\) mẫu và \(d\) đặc trưng. Trừ mỗi cột cho trung bình của nó ta được \(X_c\) (dữ liệu đã căn giữa). Ma trận hiệp phương sai là:

$$
C = \frac{1}{n - 1} X_c^\top X_c
$$

\(C\) có kích thước \(d \times d\). Phần tử trên đường chéo \(C_{jj}\) là phương sai của đặc trưng \(j\). Phần tử ngoài đường chéo \(C_{jk}\) là hiệp phương sai: dương nếu hai đặc trưng thường tăng cùng nhau, âm nếu cái này tăng thì cái kia giảm.

\(C\) là ma trận đối xứng, nên nó có hai tính chất rất tiện: các trị riêng là số thực không âm, và các vector riêng vuông góc với nhau. Ma trận \(A\) ở trên không đối xứng, nên \(v_1\) và \(v_2\) của nó không vuông góc.

**Ví dụ:** một quán cà phê có hai chi nhánh A và B. Số ly bán ra mỗi tuần (đơn vị: trăm ly) trong 8 tuần:

| Tuần | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chi nhánh A | 12 | 15 | 9 | 18 | 14 | 11 | 16 | 13 |
| Chi nhánh B | 10 | 15 | 9 | 14 | 11 | 10 | 16 | 13 |

Trung bình là 13.5 (A) và 12.25 (B). Ma trận hiệp phương sai:

$$
C = \begin{pmatrix} 8.286 & 6.286 \\ 6.286 & 6.786 \end{pmatrix}
$$

Hiệp phương sai 6.286 dương và khá lớn (hệ số tương quan khoảng 0.84): tuần nào A bán chạy thì B thường cũng bán chạy.

### PCA: xoay trục theo hướng dữ liệu trải rộng nhất

PCA (Principal Component Analysis) tìm một hướng \(w\) có độ dài 1 sao cho khi chiếu dữ liệu lên hướng đó, phương sai là lớn nhất. Phương sai của phép chiếu bằng \(w^\top C w\). Bài toán tối đa \(w^\top C w\) với ràng buộc \(\lVert w \rVert = 1\) có nghiệm là vector riêng của \(C\) ứng với trị riêng lớn nhất, và phương sai đạt được chính bằng trị riêng đó. Thành phần chính thứ hai là hướng vuông góc với hướng đầu và giữ được nhiều phương sai nhất trong phần còn lại, cứ thế tiếp tục.

Quy trình PCA gồm bốn bước:

1. Căn giữa dữ liệu (và chuẩn hóa nếu các cột khác đơn vị đo).
2. Tính ma trận hiệp phương sai \(C\).
3. Phân rã trị riêng của \(C\), xếp trị riêng giảm dần.
4. Giữ \(k\) vector riêng đầu tiên làm ma trận \(V_k\) và chiếu: \(Z = X_c V_k\).

Với dữ liệu quán cà phê, \(\lambda_1 = 13.866\) và \(\lambda_2 = 1.205\). Hai thành phần chính là \(\text{PC1} \approx (0.748, 0.664)\) và \(\text{PC2} \approx (0.664, -0.748)\). PC1 có hai trọng số cùng dấu và gần bằng nhau, nên nó gần như đo "tổng lượng bán của cả hai chi nhánh". PC2 có hai trọng số ngược dấu, đo "A bán nhiều hơn B bao nhiêu". Dấu của vector riêng không quan trọng: numpy có thể trả về \((-0.748, -0.664)\), vẫn là cùng một trục.

Tổng các trị riêng bằng tổng phương sai của dữ liệu (8.286 + 6.786 = 15.071). Vì vậy tỷ lệ phương sai giải thích (explained variance ratio) của thành phần \(i\) là:

$$
\text{EVR}_i = \frac{\lambda_i}{\sum_{j} \lambda_j}
$$

Ở đây \(\text{EVR}_1 = 13.866 / 15.071 \approx 0.920\). Chỉ cần một con số cho mỗi tuần (tọa độ trên PC1) là giữ được 92% phương sai của hai cột ban đầu.

![Trục PCA trên đám điểm bán hàng](assets/img/posts/toan-hoc-hoc-sau/pca-axes.svg "Hình 3. PC1 đi theo chiều dài của đám điểm và giải thích 92% phương sai; PC2 vuông góc với nó")

**Chọn k thế nào?**

- Ngưỡng tích lũy: chọn \(k\) nhỏ nhất sao cho tổng EVR của \(k\) thành phần đầu đạt 90–95%.
- Biểu đồ trị riêng (scree plot): vẽ trị riêng theo thứ tự giảm dần và cắt ở chỗ đường cong gãy khúc rồi đi ngang.
- Theo mục đích: để vẽ biểu đồ thì \(k = 2\) hoặc 3. Nếu PCA là bước tiền xử lý cho một mô hình, hãy chọn \(k\) bằng kết quả trên tập validation.

Ba lưu ý: PCA nhạy với đơn vị đo (cột tính bằng mét và cột tính bằng gam phải được chuẩn hóa trước), chỉ bắt được quan hệ tuyến tính, và hướng có phương sai lớn chưa chắc là hướng hữu ích nhất để dự đoán nhãn.

### SVD: phân rã cho mọi ma trận

Phân rã trị riêng cần ma trận vuông. SVD (Singular Value Decomposition) áp dụng được cho mọi ma trận \(X\) kích thước \(m \times n\):

$$
X = U \Sigma V^\top
$$

- \(U\) (\(m \times m\)) và \(V\) (\(n \times n\)): các cột trực chuẩn, tức dài 1 và vuông góc với nhau từng đôi.
- \(\Sigma\): ma trận đường chéo chứa các giá trị suy biến (singular values) \(\sigma_1 \geq \sigma_2 \geq \dots \geq 0\).

Đọc từ phải sang trái, mọi ma trận đều tách được thành xoay, kéo giãn rồi xoay: \(V^\top\) xoay, \(\Sigma\) kéo giãn dọc theo các trục, \(U\) xoay thêm một lần.

**Liên hệ với PCA.** Áp dụng SVD cho dữ liệu đã căn giữa: \(X_c^\top X_c = V \Sigma^2 V^\top\). Vậy các cột của \(V\) chính là các thành phần chính, và

$$
\lambda_i = \frac{\sigma_i^2}{n - 1}
$$

Với dữ liệu quán cà phê, \(\sigma_1 = 9.852\) và \(9.852^2 / 7 \approx 13.866 = \lambda_1\). Trong thực tế, các thư viện thường tính PCA bằng SVD trên \(X_c\) thay vì tạo ma trận \(C\), vì cách này ổn định số hơn.

### Xấp xỉ hạng thấp: giữ vài hướng lớn nhất

SVD có thể viết thành tổng của các ma trận hạng 1: \(X = \sum_i \sigma_i u_i v_i^\top\). Nếu chỉ giữ \(k\) số hạng đầu:

$$
X_k = \sum_{i=1}^{k} \sigma_i u_i v_i^\top
$$

Định lý Eckart–Young nói rằng \(X_k\) là ma trận hạng \(k\) gần \(X\) nhất (theo chuẩn Frobenius), và sai số chính là phần giá trị suy biến bị bỏ đi:

$$
\lVert X - X_k \rVert_F^2 = \sum_{i > k} \sigma_i^2
$$

Với dữ liệu quán cà phê, giữ \(k = 1\) làm mất \(\sigma_2^2 / (\sigma_1^2 + \sigma_2^2) \approx 8.0\%\), đúng bằng phần phương sai của PC2. PCA với \(k\) thành phần và xấp xỉ hạng \(k\) là cùng một việc.

Lợi ích rõ nhất là lưu trữ. Ma trận \(m \times n\) cần \(mn\) số, còn dạng hạng \(k\) chỉ cần \(k(m + n + 1)\) số. Ví dụ, một ma trận embedding 50.000 từ × 768 chiều có 38.400.000 số. Bản hạng 128 cần 128 × (50.000 + 768 + 1) = 6.498.432 số, ít hơn gần 6 lần. Mất bao nhiêu thông tin thì tùy vào các giá trị suy biến giảm nhanh hay chậm.

Ý tưởng này xuất hiện ở nhiều nơi:

- LoRA: khi fine-tune, LoRA biểu diễn phần cập nhật \(\Delta W = BA\) với \(B\) cỡ \(d \times r\) và \(A\) cỡ \(r \times d\), nên \(\Delta W\) có hạng không quá \(r\). LoRA không tính SVD mà huấn luyện trực tiếp hai thừa số nhỏ. Nó dựa trên cùng giả định với Eckart–Young: phần lớn thay đổi cần thiết nằm trong vài hướng chính.
- Embedding: LSA (Latent Semantic Analysis) áp dụng SVD lên ma trận từ-văn bản và giữ \(k\) hướng đầu làm vector ngữ nghĩa, một trong những cách làm embedding sớm nhất. Ngày nay PCA vẫn hay được dùng để giảm embedding 768 chiều xuống 2 chiều để vẽ, hoặc xuống ít chiều hơn để vector search rẻ hơn.
- Nén mô hình: thay lớp tuyến tính \(W\) bằng \(U_k \Sigma_k V_k^\top\) để giảm số tham số.

*Xem thêm:* LoRA và QLoRA trong thực tế, trong bài [Fine-tuning LLM: Cách biến một mô hình ngôn ngữ tổng quát thành chuyên gia trong một lĩnh vực](#post-fine-tuning-llm)

*Xem thêm:* từ vector từ đến embedding theo ngữ cảnh, trong bài [NLP: từ embedding đến BERT](#post-nlp-embedding-bert)

### Kiểm tra bằng numpy

```
import numpy as np

# 1) Trị riêng của ma trận 2x2
A = np.array([[4.0, 1.0], [2.0, 3.0]])
vals, vecs = np.linalg.eig(A)
print("eigenvalues:", vals.round(3))
print("eigenvectors (columns):\n", vecs.round(3))

# 2) PCA: 8 tuần bán hàng của hai chi nhánh (trăm ly)
X = np.array([[12, 10], [15, 15], [9, 9], [18, 14],
              [14, 11], [11, 10], [16, 16], [13, 13]], dtype=float)
Xc = X - X.mean(axis=0)                  # căn giữa từng cột
C = Xc.T @ Xc / (len(X) - 1)             # ma trận hiệp phương sai
lam, V = np.linalg.eigh(C)               # eigh: cho ma trận đối xứng
lam, V = lam[::-1], V[:, ::-1]           # xếp trị riêng giảm dần
print("PC1:", V[:, 0].round(3))
print("variance ratio:", (lam / lam.sum()).round(3))

# 3) SVD cho cùng kết quả: lambda = sigma^2 / (n - 1)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
print("sigma^2/(n-1):", (S**2 / (len(X) - 1)).round(3))

# 4) Xấp xỉ hạng 1: chỉ giữ giá trị suy biến lớn nhất
X1 = S[0] * np.outer(U[:, 0], Vt[0])
lost = np.linalg.norm(Xc - X1)**2 / np.linalg.norm(Xc)**2
print("lost variance:", lost.round(3))
```

Kết quả:

```
eigenvalues: [5. 2.]
eigenvectors (columns):
 [[ 0.707 -0.447]
 [ 0.707  0.894]]
PC1: [-0.748 -0.664]
variance ratio: [0.92 0.08]
sigma^2/(n-1): [13.866  1.205]
lost variance: 0.08
```

---

## Tổng kết

| Phần toán | Vai trò trong một bước huấn luyện |
| --- | --- |
| Vector, ma trận | Đưa dữ liệu qua các layer: \(z = Wx + b\) |
| Hàm kích hoạt | Cho phép mạng học quan hệ phi tuyến |
| Softmax | Đổi điểm số thành xác suất |
| Cross-entropy / MLE | Đo dự đoán sai bao nhiêu, đúng tinh thần ước lượng hợp lý cực đại |
| Chain rule / Backprop | Tính gradient của loss theo từng trọng số |
| Gradient Descent, Adam | Dùng gradient để cập nhật trọng số |
| Trị riêng, PCA, SVD | Ngoài bước huấn luyện: tìm hướng chính của dữ liệu, giảm chiều, nén ma trận (nền của LoRA) |

Cơ chế attention trong Transformer, \(\text{softmax}(QK^\top / \sqrt{d})\,V\), cũng chỉ gồm những mảnh đã có trong bài này: phép nhân ma trận, softmax và một phép nhân ma trận nữa.

*Xem thêm:* Transformer và cách LLM được huấn luyện, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

<!-- EN -->

## Overview

This post explains the math behind one training step of a neural network. Such a step uses exactly five pieces of math, in this order:

1. Linear algebra: data flows through the layers as matrix multiplications.
2. Probability: the output scores are turned into probabilities with softmax.
3. Loss function: cross-entropy measures how wrong those probabilities are compared with the true label.
4. Chain rule: the gradient of the loss with respect to every weight (backpropagation).
5. Optimization: the gradient is used to update the weights (gradient descent, momentum, Adam).

The post walks through each piece in turn, each with an example you can work out by hand. The last section steps outside the training loop to look at the matrix itself: eigenvalues, PCA and SVD, the basis of dimensionality reduction and LoRA. Libraries such as PyTorch do most of these computations for you, but knowing the mechanism underneath helps you avoid shape mismatches and debug vanishing or exploding gradients.

---

## 1. Vectors, matrices and a layer

### A layer is a matrix multiplication

A sample with \(d\) features is written as a vector \(x \in \mathbb{R}^d\). A layer with \(m\) neurons has a weight matrix \(W\) of size \(m \times d\) and a bias vector \(b \in \mathbb{R}^m\):

$$
z = Wx + b
$$

Each element \(z_i\) is a weighted sum of the features: row \(i\) of \(W\) times \(x\), plus \(b_i\).

**Example:** with \(x = (1, 2)\), \(b = (0, -1)\) and

$$
W = \begin{pmatrix} 0.5 & -1 \\ 1 & 1 \end{pmatrix}
$$

we get:

- \(z_1 = 0.5 \cdot 1 + (-1) \cdot 2 + 0 = -1.5\)
- \(z_2 = 1 \cdot 1 + 1 \cdot 2 - 1 = 2\)

### Activation functions: why we need non-linearity

After the matrix multiplication the network applies an activation function, most often ReLU: \(\text{ReLU}(z) = \max(0, z)\). In the example above, \(\text{ReLU}(z) = (0, 2)\).

Without activations, two stacked layers are just \(W_2(W_1x) = (W_2W_1)x\), which is still just one linear transformation. No matter how deep the network is, it could not learn non-linear relationships. Activations are what let a network learn complex decision boundaries.

### Processing a whole batch

During training we feed \(n\) samples at once, stacked into a matrix \(X\) of size \(n \times d\):

$$
Z = XW^\top + b
$$

| Quantity | Shape | Meaning |
| --- | --- | --- |
| \(X\) | \(n \times d\) | \(n\) samples, \(d\) features each |
| \(W\) | \(m \times d\) | \(m\) neurons, \(d\) weights each |
| \(b\) | \(m\) | one bias per neuron, added to every row |
| \(Z\) | \(n \times m\) | the layer's output for the whole batch |

The most common bug in deep learning code is a shape mismatch. Writing a shape table like this one before coding prevents most of them.

---

## 2. From scores to probabilities: softmax

The last layer of a \(K\)-class classifier outputs \(K\) scores \(z_1, \dots, z_K\) (called logits). Softmax turns them into probabilities that are positive and sum to 1:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

**Example:** with \(z = (2, 1, 0)\):

- \(e^2 \approx 7.389\), \(e^1 \approx 2.718\), \(e^0 = 1\), sum \(\approx 11.107\)
- \(p \approx (0.665,\ 0.245,\ 0.090)\)

The class with the highest score gets the highest probability, but the other classes still get a share. For two classes, softmax reduces to the sigmoid function \(\sigma(z) = \frac{1}{1 + e^{-z}}\).

Softmax probabilities are not necessarily "right" in the real-world sense: a model can say 0.9 and turn out to be right only 70% of the time.

*See also:* how to check whether probabilities can be trusted, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

---

## 3. Cross-entropy, likelihood and MLE

### Why we need a loss function

A loss function measures how far the model's predictions are from the true labels. Its gradient is what adjusts the parameters, so the loss has to be a single number and differentiable.

### Cross-entropy for classification

For a sample whose true label is \(y\), if the model gives the true class probability \(p_y\), the cross-entropy is:

$$
\boxed{L = -\ln(p_y)}
$$

| Probability of the true class | Loss | Comment |
| --- | --- | --- |
| 0.9 | \(-\ln 0.9 \approx 0.105\) | Confident and right: small loss |
| 0.7 | \(-\ln 0.7 \approx 0.357\) | Right but unsure |
| 0.1 | \(-\ln 0.1 \approx 2.303\) | Confident and wrong: large loss |

The loss grows very fast as \(p_y\) approaches 0. That is why cross-entropy punishes confident wrong predictions so hard.

### How likelihood and MLE fit in

- Likelihood: how well the observed data fits a given set of parameters. For \(n\) independent samples, the likelihood is the product \(\prod_{i} p_{y_i}\).
- Maximum likelihood estimation (MLE): choose the parameters that make the likelihood as large as possible.
- Negative log-likelihood: take the log to turn the product into a sum (easier to compute and no numeric underflow), then flip the sign to turn maximization into minimization:

$$
-\ln \prod_{i=1}^{n} p_{y_i} = \sum_{i=1}^{n} -\ln p_{y_i}
$$

The right-hand side is exactly the total cross-entropy over the data. So minimizing cross-entropy is doing MLE for a classification model.

### The gradient of softmax + cross-entropy

When softmax is combined with cross-entropy, the gradient with respect to the logits simplifies to a very compact formula:

$$
\boxed{\frac{\partial L}{\partial z} = p - y}
$$

where \(y\) is the one-hot label. With \(p = (0.665, 0.245, 0.090)\) and class 1 as the true class, \(y = (1, 0, 0)\):

$$
p - y = (-0.335,\ 0.245,\ 0.090)
$$

The gradient is negative for the true class (raise its score) and positive for the wrong classes (lower theirs). When the prediction is perfect, \(p = y\) and the gradient is 0.

*See also:* cross-entropy as an evaluation metric (log loss), in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## 4. The chain rule and backpropagation

### Why we need the chain rule

The loss does not depend on the weights directly. It depends on the prediction, the prediction depends on intermediate computations, and only those depend on the weights. To know how a weight \(w\) affects the loss, we chain the derivatives through every step. That is the chain rule for composite functions.

### A single-weight example

Take the model \(y = wx\) with loss \(L = (y - t)^2\), where \(t\) is the target:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial w} = 2(y - t) \cdot x
$$

**With numbers:** \(x = 2\), \(t = 4\), \(w = 1\).

- Forward: \(y = 2\), \(L = (2 - 4)^2 = 4\)
- Backward: \(\frac{\partial L}{\partial w} = 2(2 - 4) \cdot 2 = -8\)
- Update with \(\eta = 0.1\): \(w = 1 - 0.1 \cdot (-8) = 1.8\)
- Check: \(y = 3.6\), \(L = 0.16\). The loss drops from 4 to 0.16 in one step.

### Extending to a layer

For a layer \(z = Wx + b\) followed by softmax and cross-entropy, the chain rule gives:

$$
\frac{\partial L}{\partial W} = (p - y)\, x^\top, \qquad \frac{\partial L}{\partial b} = p - y
$$

The gradient \(\frac{\partial L}{\partial W}\) has the same shape as \(W\) (\(m \times d\)), because every weight needs exactly one number telling it whether to go up or down.

Backpropagation is just the chain rule applied systematically: run forward from the input to the loss while storing the intermediate values, then go backwards from the loss through each layer. Each layer takes the gradient from the layer after it, multiplies by its own derivative and passes the result back. Libraries such as PyTorch do this automatically (autograd), but knowing the mechanism helps you debug vanishing or exploding gradients.

---

## 5. Gradient descent: from gradient to parameter update

Backpropagation gives the gradient of the loss with respect to every weight. What remains is to use that gradient to update the weights so the loss goes down.

### What the gradient tells you

Take the simple loss \(L(w) = (w - 3)^2\). The goal is to find the \(w\) that makes \(L\) smallest. The derivative is:

$$
\frac{dL}{dw} = 2(w - 3)
$$

The derivative tells you in which direction, and how fast, the loss changes when \(w\) changes a little:

- Negative gradient: increasing \(w\) slightly lowers the loss.
- Positive gradient: increasing \(w\) slightly raises the loss.
- Zero gradient: the point may be a minimum, a maximum or a saddle point.

### The update rule

$$
\boxed{w_{\text{new}} = w_{\text{old}} - \eta \frac{dL}{dw}}
$$

- \(w_{\text{old}}\): the current parameter.
- \(\eta\) (learning rate): the step size.
- The minus sign: move against the gradient, the direction in which the loss decreases.

![Gradient descent on a quadratic](assets/img/posts/toan-hoc-hoc-sau/gradient-descent.svg "Figure 1. Example: L(w) = (w − 3)², starting at w = 0 with η = 0.25")

### Choosing the learning rate

Substituting the update rule into the function above gives:

$$
w_{\text{new}} - 3 = (1 - 2\eta)(w_{\text{old}} - 3)
$$

The distance to the minimum is multiplied by \((1 - 2\eta)\) at every step, so:

| \(\eta\) | Factor \(1 - 2\eta\) | What happens (starting at \(w = 0\)) |
| --- | --- | --- |
| 0.05 | 0.9 | Converges slowly: \(w \approx 1.95\) after 10 steps |
| 0.25 | 0.5 | Converges fast: 0 → 1.5 → 2.25 → 2.63 (Figure 1) |
| 0.5 | 0 | Lands exactly on \(w = 3\) in one step |
| 1.0 | −1 | Oscillates between 0 and 6 forever |
| 1.1 | −1.2 | Diverges: \(w\) moves further and further from 3 |

For a real neural network you cannot compute the best \(\eta\) like this. A learning rate that is too large usually makes the loss oscillate or turn into NaN, one that is too small makes it fall very slowly. That is why people try values by order of magnitude (1e-2, 1e-3, 1e-4) and watch the loss curve.

---

## 6. From gradient descent to Adam

The example in the previous section used a simple loss whose gradient can be computed exactly. In a real network the gradient is computed on data, so the first question is how much data each update step uses.

### Batch, stochastic and mini-batch

- Batch gradient descent: compute the gradient on the whole dataset for every step. Accurate but far too slow on large data.
- Stochastic gradient descent (SGD): use a single sample per step. Fast, but the gradient is very noisy.
- Mini-batch: use a small group per step (usually 32–512 samples). This is how almost every deep learning model is trained, and "SGD" usually means mini-batch in practice.

### Momentum

Mini-batch gradients jump around from one step to the next. Momentum keeps a moving average of the gradient so the path is smoother:

$$
v_t = \beta v_{t-1} + g_t, \qquad w_t = w_{t-1} - \eta v_t
$$

where \(g_t\) is the gradient at step \(t\), with \(\beta = 0.9\) as the usual choice. Directions where the gradient keeps flipping sign cancel out. Directions where it always points the same way speed up.

### Adam

Adam combines momentum with a per-parameter step size scaled by the size of that parameter's own gradients:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad w_t = w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

- \(m_t\): moving average of the gradient (the direction).
- \(v_t\): moving average of the squared gradient (the magnitude). Parameters with large gradients are divided by a large number, so every parameter takes steps of a similar size.
- \(\hat{m}_t, \hat{v}_t\): bias correction, because starting from \(m_0 = v_0 = 0\) pulls the first steps towards 0.
- Default values: \(\eta = 10^{-3}\), \(\beta_1 = 0.9\), \(\beta_2 = 0.999\), \(\epsilon = 10^{-8}\).

| Optimizer | Strengths | Weaknesses | When to use |
| --- | --- | --- | --- |
| SGD | Simple, often generalizes well | Sensitive to the learning rate, slow | Baselines, small problems |
| SGD + momentum | Faster and steadier than SGD | One more hyperparameter \(\beta\) | CNNs for images |
| Adam / AdamW | Less learning-rate tuning, fast convergence | Extra memory for \(m\) and \(v\) | Default for Transformers and LLMs |

AdamW is a variant of Adam that separates weight decay (L2 regularization) from the gradient update. Most LLMs today are trained with AdamW.

---

## 7. Eigenvalues, PCA and SVD

The six sections above follow one training step. This one looks at the matrix itself: in which directions does it stretch space? That question leads to eigenvalues, PCA (reducing the number of dimensions) and SVD (compressing matrices, the idea behind LoRA).

### Eigenvalues and eigenvectors: directions that only get stretched

Multiplying a vector by a matrix \(A\) usually changes both its length and its direction. But some special directions are only stretched by \(A\) (or shrunk, or flipped), never rotated:

$$
Av = \lambda v, \qquad v \neq 0
$$

Here \(v\) is an **eigenvector** and \(\lambda\) is its **eigenvalue**, the stretch factor along that direction.

**A worked example:** take

$$
A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}
$$

*Step 1, find \(\lambda\).* The equation \((A - \lambda I)v = 0\) has a solution \(v \neq 0\) only if \(A - \lambda I\) is singular, that is, its determinant is 0:

$$
\det(A - \lambda I) = (4 - \lambda)(3 - \lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)
$$

So \(\lambda_1 = 5\) and \(\lambda_2 = 2\). A quick check: the eigenvalues add up to the trace of the matrix (4 + 3 = 7) and multiply to its determinant (4 · 3 − 1 · 2 = 10).

*Step 2, find \(v\) for each \(\lambda\):*

- \(\lambda_1 = 5\): the first row of \(A - 5I\) is \((-1, 1)\), so \(-v_x + v_y = 0\). Pick \(v_1 = (1, 1)\). Check: \(Av_1 = (5, 5) = 5v_1\).
- \(\lambda_2 = 2\): the first row of \(A - 2I\) is \((2, 1)\), so \(2v_x + v_y = 0\). Pick \(v_2 = (1, -2)\). Check: \(Av_2 = (2, -4) = 2v_2\).

An arbitrary vector does not behave like this. For \(x = (1, 0)\) we get \(Ax = (4, 2)\): the direction has changed.

![Eigenvectors of a 2x2 matrix](assets/img/posts/toan-hoc-hoc-sau/eigenvectors.svg "Figure 2. A only stretches (1, 1) by 5 and (1, −2) by 2, but it turns (1, 0) to a new direction")

numpy gives the same result (the code block is at the end of this section). An eigenvector is only defined up to a scale factor, so numpy returns unit-length versions: \((0.707, 0.707)\) points the same way as \((1, 1)\), and \((-0.447, 0.894)\) is \(-(1, -2)\) divided by \(\sqrt{5}\).

Why do eigenvalues matter? If you multiply a vector by \(A\) many times in a row, its component along \(v_1\) is multiplied by \(5^k\) and its component along \(v_2\) only by \(2^k\), so the direction with the largest eigenvalue takes over. Eigenvalues above 1 make values blow up, eigenvalues below 1 make them fade away. This is also the intuition behind exploding or vanishing gradients when multiplying through many layers in section 4.

### The covariance matrix

Take data \(X\) with \(n\) samples and \(d\) features. Subtracting each column's mean gives \(X_c\) (centered data). The covariance matrix is:

$$
C = \frac{1}{n - 1} X_c^\top X_c
$$

\(C\) is \(d \times d\). A diagonal entry \(C_{jj}\) is the variance of feature \(j\). An off-diagonal entry \(C_{jk}\) is a covariance: positive if the two features tend to rise together, negative if one rises while the other falls.

\(C\) is symmetric, which gives it two handy properties: its eigenvalues are real and non-negative, and its eigenvectors are orthogonal to each other. The matrix \(A\) above is not symmetric, so its \(v_1\) and \(v_2\) are not orthogonal.

**Example:** a coffee shop has two branches, A and B. Cups sold per week (in hundreds of cups) over 8 weeks:

| Week | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Branch A | 12 | 15 | 9 | 18 | 14 | 11 | 16 | 13 |
| Branch B | 10 | 15 | 9 | 14 | 11 | 10 | 16 | 13 |

The means are 13.5 (A) and 12.25 (B). The covariance matrix is:

$$
C = \begin{pmatrix} 8.286 & 6.286 \\ 6.286 & 6.786 \end{pmatrix}
$$

The covariance of 6.286 is positive and fairly large (a correlation of about 0.84): in weeks when A sells well, B usually does too.

### PCA: rotating the axes to where the data spreads most

PCA (principal component analysis) looks for a unit-length direction \(w\) such that projecting the data onto it gives the largest variance. The variance of that projection is \(w^\top C w\). Maximizing \(w^\top C w\) subject to \(\lVert w \rVert = 1\) gives the eigenvector of \(C\) with the largest eigenvalue, and the variance reached is that eigenvalue. The second principal component is the direction orthogonal to the first that keeps the most of the remaining variance, and so on.

PCA has four steps:

1. Center the data (and standardize it if the columns use different units).
2. Compute the covariance matrix \(C\).
3. Eigen-decompose \(C\) and sort the eigenvalues in decreasing order.
4. Keep the first \(k\) eigenvectors as the matrix \(V_k\) and project: \(Z = X_c V_k\).

For the coffee shop data, \(\lambda_1 = 13.866\) and \(\lambda_2 = 1.205\). The two principal components are \(\text{PC1} \approx (0.748, 0.664)\) and \(\text{PC2} \approx (0.664, -0.748)\). PC1 has two weights with the same sign and similar size, so it roughly measures "total sales of both branches". PC2 has weights with opposite signs and measures "how much more A sells than B". The sign of an eigenvector does not matter: numpy may return \((-0.748, -0.664)\), which is the same axis.

The eigenvalues add up to the total variance of the data (8.286 + 6.786 = 15.071). So the explained variance ratio of component \(i\) is:

$$
\text{EVR}_i = \frac{\lambda_i}{\sum_{j} \lambda_j}
$$

Here \(\text{EVR}_1 = 13.866 / 15.071 \approx 0.920\). A single number per week (its coordinate on PC1) keeps 92% of the variance of the two original columns.

![PCA axes on the sales point cloud](assets/img/posts/toan-hoc-hoc-sau/pca-axes.svg "Figure 3. PC1 runs along the length of the point cloud and explains 92% of the variance; PC2 is orthogonal to it")

**How to choose k**

- Cumulative threshold: pick the smallest \(k\) whose first \(k\) components reach a total EVR of 90–95%.
- Scree plot: plot the eigenvalues in decreasing order and cut where the curve bends and flattens out.
- By purpose: for plotting, \(k = 2\) or 3. If PCA is a preprocessing step for a model, choose \(k\) by its score on the validation set.

Three caveats: PCA is sensitive to units (a column in meters and a column in grams must be standardized first), it only captures linear relationships, and the direction with the most variance is not necessarily the most useful one for predicting the label.

### SVD: a decomposition for every matrix

Eigen-decomposition needs a square matrix. SVD (singular value decomposition) works for any \(m \times n\) matrix \(X\):

$$
X = U \Sigma V^\top
$$

- \(U\) (\(m \times m\)) and \(V\) (\(n \times n\)): orthonormal columns, that is, unit length and pairwise orthogonal.
- \(\Sigma\): a diagonal matrix of singular values \(\sigma_1 \geq \sigma_2 \geq \dots \geq 0\).

Read from right to left, every matrix breaks down into a rotation, a stretch and another rotation: \(V^\top\) rotates, \(\Sigma\) stretches along the axes, \(U\) rotates once more.

**The link to PCA.** Apply SVD to the centered data: \(X_c^\top X_c = V \Sigma^2 V^\top\). So the columns of \(V\) are exactly the principal components, and

$$
\lambda_i = \frac{\sigma_i^2}{n - 1}
$$

For the coffee shop data, \(\sigma_1 = 9.852\) and \(9.852^2 / 7 \approx 13.866 = \lambda_1\). In practice, libraries usually compute PCA with an SVD of \(X_c\) instead of building \(C\), because it is numerically more stable.

### Low-rank approximation: keep only the largest directions

SVD can be written as a sum of rank-1 matrices: \(X = \sum_i \sigma_i u_i v_i^\top\). Keep only the first \(k\) terms:

$$
X_k = \sum_{i=1}^{k} \sigma_i u_i v_i^\top
$$

The Eckart–Young theorem says that \(X_k\) is the rank-\(k\) matrix closest to \(X\) (in the Frobenius norm), and the error is exactly the singular values that were dropped:

$$
\lVert X - X_k \rVert_F^2 = \sum_{i > k} \sigma_i^2
$$

For the coffee shop data, keeping \(k = 1\) loses \(\sigma_2^2 / (\sigma_1^2 + \sigma_2^2) \approx 8.0\%\), exactly the share of variance in PC2. PCA with \(k\) components and a rank-\(k\) approximation are the same thing.

The clearest win is storage. An \(m \times n\) matrix needs \(mn\) numbers, while its rank-\(k\) form needs only \(k(m + n + 1)\). For example, an embedding matrix with 50,000 words × 768 dimensions holds 38,400,000 numbers. A rank-128 version needs 128 × (50,000 + 768 + 1) = 6,498,432 numbers, almost 6 times fewer. How much information you lose depends on how fast the singular values fall off.

The same idea shows up in many places:

- LoRA: when fine-tuning, LoRA writes the update as \(\Delta W = BA\) with \(B\) of size \(d \times r\) and \(A\) of size \(r \times d\), so \(\Delta W\) has rank at most \(r\). LoRA does not compute an SVD; it trains the two small factors directly. It relies on the same assumption as Eckart–Young: most of the change you need lives in a few main directions.
- Embeddings: LSA (latent semantic analysis) applies SVD to a term-document matrix and keeps the first \(k\) directions as semantic vectors, one of the earliest ways to build embeddings. PCA is still widely used to reduce 768-dimensional embeddings to 2 dimensions for plotting, or to fewer dimensions to make vector search cheaper.
- Model compression: replace a linear layer \(W\) with \(U_k \Sigma_k V_k^\top\) to cut the number of parameters.

*See also:* LoRA and QLoRA in practice, in [Fine-tuning LLMs: turning a general language model into a domain specialist](#post-fine-tuning-llm)

*See also:* from word vectors to contextual embeddings, in [NLP: from embeddings to BERT](#post-nlp-embedding-bert)

### Checking with numpy

```
import numpy as np

# 1) Eigenvalues of a 2x2 matrix
A = np.array([[4.0, 1.0], [2.0, 3.0]])
vals, vecs = np.linalg.eig(A)
print("eigenvalues:", vals.round(3))
print("eigenvectors (columns):\n", vecs.round(3))

# 2) PCA: 8 weeks of sales at two branches (hundreds of cups)
X = np.array([[12, 10], [15, 15], [9, 9], [18, 14],
              [14, 11], [11, 10], [16, 16], [13, 13]], dtype=float)
Xc = X - X.mean(axis=0)                  # center each column
C = Xc.T @ Xc / (len(X) - 1)             # covariance matrix
lam, V = np.linalg.eigh(C)               # eigh: for symmetric matrices
lam, V = lam[::-1], V[:, ::-1]           # sort eigenvalues in decreasing order
print("PC1:", V[:, 0].round(3))
print("variance ratio:", (lam / lam.sum()).round(3))

# 3) SVD gives the same result: lambda = sigma^2 / (n - 1)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
print("sigma^2/(n-1):", (S**2 / (len(X) - 1)).round(3))

# 4) Rank-1 approximation: keep only the largest singular value
X1 = S[0] * np.outer(U[:, 0], Vt[0])
lost = np.linalg.norm(Xc - X1)**2 / np.linalg.norm(Xc)**2
print("lost variance:", lost.round(3))
```

Output:

```
eigenvalues: [5. 2.]
eigenvectors (columns):
 [[ 0.707 -0.447]
 [ 0.707  0.894]]
PC1: [-0.748 -0.664]
variance ratio: [0.92 0.08]
sigma^2/(n-1): [13.866  1.205]
lost variance: 0.08
```

---

## Summary

| Math | Role in one training step |
| --- | --- |
| Vectors, matrices | Move data through the layers: \(z = Wx + b\) |
| Activation functions | Let the network learn non-linear relationships |
| Softmax | Turn scores into probabilities |
| Cross-entropy / MLE | Measure how wrong the prediction is, in the maximum-likelihood sense |
| Chain rule / backprop | Compute the gradient of the loss for every weight |
| Gradient descent, Adam | Use the gradient to update the weights |
| Eigenvalues, PCA, SVD | Outside the training step: find the main directions in data, reduce dimensions, compress matrices (the basis of LoRA) |

Attention in a Transformer, \(\text{softmax}(QK^\top / \sqrt{d})\,V\), is built only from pieces in this post: a matrix multiplication, a softmax and another matrix multiplication.

*See also:* the Transformer and how LLMs are trained, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)
