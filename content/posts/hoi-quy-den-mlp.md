---
category: "ml"
date: { "vi": "30/11/2026", "en": "Nov 30, 2026" }
title: { "vi": "Từ hồi quy đến mạng nơ-ron nhiều lớp", "en": "From regression to multi-layer neural networks" }
description: { "vi": "Hồi quy tuyến tính, hồi quy logistic, perceptron và bài toán XOR, MLP và backpropagation tính tay: con đường từ một đường thẳng đến mạng nơ-ron, kèm code numpy tự viết.", "en": "Linear regression, logistic regression, the perceptron and XOR, MLPs and backpropagation by hand: the path from a straight line to a neural network, with hand-written numpy code." }
tags: { "vi": ["Học máy", "Học sâu", "Hồi quy", "MLP", "Backpropagation"], "en": ["Machine learning", "Deep learning", "Regression", "MLP", "Backpropagation"] }
views: 2
---

## I. Máy học là gì?

Giả sử mình phụ trách một quán cà phê và muốn biết mai nên pha sẵn bao nhiêu ly trà đá. Cách thứ nhất là **viết luật**: "trên 30 độ thì chuẩn bị 60 ly, dưới thì 45 ly". Ngưỡng và các con số đều do mình đoán, và thêm yếu tố nào (cuối tuần, trời mưa) thì bộ luật lại phình ra.

Cách thứ hai là **học từ dữ liệu**: ghi lại nhiệt độ và số ly bán mỗi ngày, chọn _dạng_ của quan hệ (ví dụ một đường thẳng), rồi để thuật toán tự tìm các con số. Thay vì lập trình câu trả lời, ta lập trình cách tìm câu trả lời.

Mọi mô hình trong bài này, từ một đường thẳng đến mạng nơ-ron nhiều lớp, đều học theo cùng một vòng lặp:

1. **Dự đoán:** đưa đầu vào qua mô hình với tham số hiện tại.
2. **Đo sai:** so dự đoán với đáp án bằng một **hàm loss**, ra một con số.
3. **Chỉnh:** sửa tham số theo hướng làm loss giảm, rồi lặp lại.

Các mô hình chỉ khác nhau ở dạng mô hình, loss và cách tính hướng sửa.

Bài này đi theo con đường từ một đường thẳng đến mạng nơ-ron: hồi quy tuyến tính, hồi quy logistic, perceptron và bài toán XOR mà không mô hình tuyến tính nào giải được, rồi MLP và backpropagation tính tay. Mỗi phần bắt đầu từ chỗ phần trước bị giới hạn. Cuối bài, mình ghép tất cả thành một MLP tự viết bằng numpy học được XOR.

---

## II. Hồi quy tuyến tính

### 1. Mô hình và hàm loss MSE

Số liệu 6 ngày bình thường của quán:

| Nhiệt độ \(x\) (°C) | 24 | 27 | 29 | 31 | 33 | 35 |
| --- | --- | --- | --- | --- | --- | --- |
| Số ly trà đá \(y\) | 42 | 50 | 58 | 61 | 70 | 74 |

Hồi quy tuyến tính giả định \(\hat{y} = w_0 + w_1 x\). Với \(d\) đặc trưng thì \(\hat{y} = w_0 + w_1 x_1 + \dots + w_d x_d\), viết gọn là \(\hat{y} = Xw\) nếu thêm vào ma trận dữ liệu \(X\) một cột toàn số 1. Sai số của từng ngày là **phần dư** \(e_i = y_i - \hat{y}_i\), và loss phổ biến nhất là trung bình bình phương phần dư:

$$
\text{MSE}(w) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2
$$

Vì sao bình phương?

- Cộng thẳng thì dư +5 và −5 triệt tiêu nhau. Trị tuyệt đối thì không có đạo hàm tại 0.
- Bình phương khả vi, đạo hàm tuyến tính theo tham số, nên hồi quy tuyến tính có nghiệm dạng đóng (mục 2).
- Nếu nhiễu có phân phối chuẩn, tối thiểu hóa MSE chính là ước lượng hợp lý cực đại (mục VII).
- Lỗi lớn bị phạt nặng: dư 2 ly tính là 4, dư 10 ly tính là 100.

Ý cuối là con dao hai lưỡi. Thêm một ngày lễ hội: 26 độ mà bán 110 ly. Một dòng bất thường đủ kéo cả đường thẳng đi chỗ khác:

| Dữ liệu | Đường hồi quy | Dự đoán ở 30°C |
| --- | --- | --- |
| 6 ngày bình thường | \(\hat{y} = 2.97x - 29.47\) | 59.7 ly |
| Thêm ngày lễ hội | \(\hat{y} = 0.78x + 43.50\) | 67.0 ly |

Trong mô hình mới, riêng điểm lễ hội chiếm 74% tổng bình phương phần dư. MSE "sợ" điểm này đến mức chịu khớp kém mọi điểm khác. Vì vậy hãy nhìn dữ liệu và xử lý điểm ngoại lai (outlier) trước, hoặc dùng loss ít nhạy hơn như MAE (mục VII).

![Đường hồi quy, phần dư và ảnh hưởng của một điểm ngoại lai](assets/img/posts/hoi-quy-den-mlp/regression-residuals.svg "Hình 1. Trên 6 ngày bình thường, phần dư (vạch đỏ) rất nhỏ. Thêm một ngày lễ hội, đường mới (nét đứt) gần như nằm ngang.")

### 2. Nghiệm dạng đóng: phương trình chuẩn

MSE của hồi quy tuyến tính là hàm lồi bậc hai, có dạng một cái bát. Cho gradient bằng 0 ta được **phương trình chuẩn** (normal equation):

$$
X^\top X\, w = X^\top y \quad \Longrightarrow \quad w = \left(X^\top X\right)^{-1} X^\top y
$$

Với 6 ngày, chỉ cần bốn tổng \(\sum x_i = 179\), \(\sum x_i^2 = 5421\), \(\sum y_i = 355\), \(\sum x_i y_i = 10831\):

$$
X^\top X = \begin{pmatrix} 6 & 179 \\ 179 & 5421 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 355 \\ 10831 \end{pmatrix}
$$

Định thức là \(6 \cdot 5421 - 179^2 = 485\), nên:

$$
w_1 = \frac{6 \cdot 10831 - 179 \cdot 355}{485} = \frac{1441}{485} \approx 2.971, \qquad w_0 = \frac{5421 \cdot 355 - 179 \cdot 10831}{485} \approx -29.47
$$

Nóng thêm 1 độ bán thêm khoảng 3 ly, và MSE trên 6 ngày chỉ là 1.21. Kiểm tra bằng numpy:

```
import numpy as np

x = np.array([24, 27, 29, 31, 33, 35.])
y = np.array([42, 50, 58, 61, 70, 74.])
X = np.column_stack([np.ones_like(x), x])      # thêm cột 1 cho w0

w = np.linalg.solve(X.T @ X, X.T @ y)          # giải hệ, không nghịch đảo trực tiếp
print(w.round(4))                              # [-29.4722   2.9711]
print(np.mean((y - X @ w) ** 2).round(4))      # 1.211
```

`np.linalg.solve` nhanh và ổn định số hơn việc nghịch đảo ma trận rồi nhân. Dù vậy, nghiệm dạng đóng có ba giới hạn:

- **Chỉ có khi mô hình tuyến tính theo tham số và loss là MSE.** Thêm sigmoid hay một lớp ẩn là hết công thức.
- **Tốn kém:** tạo \(X^\top X\) mất khoảng \(n d^2\) phép tính, giải hệ mất khoảng \(d^3\). Với \(d\) cỡ trăm nghìn, riêng ma trận \(d \times d\) đã không vừa bộ nhớ.
- **Có thể suy biến:** khi hai đặc trưng gần trùng nhau hoặc \(d > n\). Cách chữa thường dùng là thêm regularization (ridge).

Với mô hình lớn, ta không giải mà đi dần xuống đáy bát bằng gradient descent.

### 3. Gradient descent và vai trò của chuẩn hóa đầu vào

Gradient của MSE là \(\nabla_w \text{MSE} = \frac{2}{n} X^\top (Xw - y)\), và GD lặp lại \(w \leftarrow w - \eta \nabla_w \text{MSE}\). Phần chọn learning rate, mini-batch và Adam đã có ở bài trước.

*Xem thêm:* Gradient descent, learning rate, mini-batch và Adam, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

Vấn đề mình muốn nói ở đây là **thang đo**. Nhiệt độ quanh 30, còn cột hằng số luôn là 1, nên cái bát bị kéo dẹt: hai trị riêng của Hessian là khoảng 0.03 và 1809, chênh nhau gần 61.000 lần. Chạy GD trên dữ liệu gốc:

- \(\eta\) phải nhỏ hơn \(2/1809 \approx 0.0011\). Thử \(\eta = 0.002\) thì MSE vượt một triệu sau 3 bước.
- Với \(\eta = 0.001\), sau 10.000 bước MSE vẫn là 8.38 (tối ưu là 1.21). Hướng dốc đi xong từ lâu, hướng thoải gần như đứng yên.

**Chuẩn hóa** nhiệt độ thành \(z = (x - 29.83)/3.67\) thì Hessian thành \(2I\), bát tròn đều. Với \(\eta = 0.1\), GD về cách tối ưu dưới 1% chỉ sau 29 bước. Đường thẳng tốt nhất không đổi, chỉ có đường đi tới nó ngắn lại.

---

## III. Hồi quy logistic

### 1. Sigmoid và một ví dụ có số

Hồi quy tuyến tính dự đoán một con số, còn nhiều bài toán chỉ cần trả lời có hay không. Ví dụ: đoán khách có mua hàng trong tuần không, từ \(x_1\) là số lần ghé trang và \(x_2\) là số phút xem trang sản phẩm. Hồi quy tuyến tính sẽ cho ra "xác suất" kiểu 1.4 hay −0.3, nên hồi quy logistic đưa phần tuyến tính \(z = w^\top x + b\) qua hàm sigmoid:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,\big(1 - \sigma(z)\big)
$$

Sigmoid ép mọi số thực vào \((0, 1)\), với \(\sigma(0) = 0.5\). Đạo hàm của nó lớn nhất là 0.25, tại \(z = 0\).

Giả sử mô hình đã học được \(w = (0.8,\ 0.5)\), \(b = -6\). Khách ghé 4 lần, xem 5 phút có \(z = 0.8 \cdot 4 + 0.5 \cdot 5 - 6 = -0.3\) và \(p = \sigma(-0.3) \approx 0.426\).

| Khách \((x_1, x_2)\) | \(z\) | \(p\) | Dự đoán (ngưỡng 0.5) |
| --- | --- | --- | --- |
| (2, 3) | −2.9 | 0.052 | Không mua |
| (4, 5) | −0.3 | 0.426 | Không mua |
| (6, 4) | 0.8 | 0.690 | Mua |
| (8, 6) | 3.4 | 0.968 | Mua |

Con số 0.426 chỉ thật sự nghĩa là "43 trên 100 khách như vậy sẽ mua" nếu mô hình được calibrate tốt.

*Xem thêm:* Kiểm tra xác suất đầu ra có đáng tin không, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### 2. Binary cross-entropy

Loss chuẩn cho đầu ra xác suất là **binary cross-entropy** (BCE), chính là negative log-likelihood khi coi \(y\) là biến Bernoulli:

$$
L = -\left[\, y \ln p + (1 - y) \ln (1 - p) \,\right]
$$

Khách (4, 5) mà mua thật thì loss là \(-\ln 0.426 \approx 0.854\). Khách (8, 6) với \(p = 0.968\) mà không mua thì loss là \(-\ln 0.032 \approx 3.43\): tự tin mà sai bị phạt rất nặng. Ghép với sigmoid, gradient rút gọn còn:

$$
\frac{\partial L}{\partial w} = (p - y)\, x, \qquad \frac{\partial L}{\partial b} = p - y
$$

Với khách (4, 5) và \(y = 1\): \(p - y = -0.574\), gradient theo \(w\) là \((-2.30,\ -2.87)\), tức cần tăng cả hai trọng số. Khác hồi quy tuyến tính, ở đây không có nghiệm dạng đóng nên gradient descent là bắt buộc.

Sao không dùng MSE cho xác suất? Vì gradient của MSE qua sigmoid có thêm thừa số \(\sigma'(z)\). Khi mô hình tự tin mà sai (\(z = -6\) trong khi \(y = 1\)), thừa số này chỉ còn khoảng 0.0025, nên mô hình gần như không học từ chính lỗi tệ nhất của nó. BCE triệt tiêu đúng thừa số đó.

### 3. Ranh giới quyết định vẫn là đường thẳng

Mô hình đoán "mua" khi \(p > 0.5\), tức \(z > 0\). Ranh giới là \(0.8\, x_1 + 0.5\, x_2 = 6\), một **đường thẳng**. Các mức \(p = 0.1\) và \(p = 0.9\) (ứng với \(z = \pm \ln 9\)) là những đường song song với nó. Sigmoid chỉ quyết định xác suất đổi nhanh hay chậm khi đi qua ranh giới, không uốn cong được ranh giới. Hồi quy logistic vẫn là **mô hình tuyến tính**, và đó sẽ là vấn đề ở mục IV.

![Hàm sigmoid và ranh giới quyết định tuyến tính](assets/img/posts/hoi-quy-den-mlp/sigmoid-boundary.svg "Hình 2. Trái: sigmoid biến z thành xác suất. Phải: ranh giới p = 0.5 là một đường thẳng; các mức p = 0.1 và p = 0.9 song song với nó.")

Với \(K\) lớp, mô hình tính \(K\) điểm số rồi dùng softmax. Loss vẫn là cross-entropy, gradient theo điểm số vẫn là \(p - y\), và với \(K = 2\) softmax quay về sigmoid.

*Xem thêm:* Softmax, cross-entropy, MLE và gradient \(p - y\) có ví dụ tính tay, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

---

## IV. Perceptron và bài toán XOR

### 1. Perceptron dạy phép AND bằng tay

Để thấy giới hạn của ranh giới tuyến tính bằng một ví dụ cụ thể, ta xét perceptron (Rosenblatt, 1958). Nó tính cùng \(z = w^\top x + b\) nhưng dùng hàm bậc thang: \(\hat{y} = 1\) nếu \(z > 0\), ngược lại \(\hat{y} = 0\). Luật học rất đơn giản: lần lượt xét từng mẫu; mẫu nào đã phân loại đúng thì bỏ qua, mẫu nào sai thì dịch trọng số một chút theo hướng đáp án đúng:

$$
w \leftarrow w + \eta\, (t - \hat{y})\, x, \qquad b \leftarrow b + \eta\, (t - \hat{y})
$$

với \(t\) là nhãn đúng. Mình dạy phép AND, bắt đầu từ \(w = (0, 0)\), \(b = 0\), \(\eta = 0.5\), duyệt theo thứ tự (1, 1), (0, 0), (0, 1), (1, 0). Lượt đầu tiên:

| Mẫu | \(t\) | \(z\) | \(\hat{y}\) | Kết quả | \(w,\ b\) sau bước này |
| --- | --- | --- | --- | --- | --- |
| (1, 1) | 1 | 0 | 0 | Sai | (0.5, 0.5), 0.5 |
| (0, 0) | 0 | 0.5 | 1 | Sai | (0.5, 0.5), 0 |
| (0, 1) | 0 | 0.5 | 1 | Sai | (0.5, 0), −0.5 |
| (1, 0) | 0 | 0 | 0 | Đúng | (0.5, 0), −0.5 |

Cuối lượt 2, 3, 4 lần lượt là \(w = (0.5, 0),\ b = -1\), rồi \(w = (0.5, 0.5),\ b = -1\), rồi \(w = (1, 0.5),\ b = -1\). Lượt 5 không còn mẫu sai. Ranh giới cuối là \(x_1 + 0.5 x_2 = 1\): (1, 1) cho \(z = 0.5\), ba mẫu còn lại cho \(z \le 0\).

Để ý (1, 0) nằm **đúng trên** ranh giới. Perceptron dừng ngay khi tìm được một đường không sai mẫu nào, không cần đường đó cách xa dữ liệu, nên chỉ cần nhiễu nhẹ là mẫu đổi phe. Hồi quy logistic và SVM xử lý chuyện này tốt hơn. Định lý hội tụ của perceptron đảm bảo: nếu dữ liệu **tách được tuyến tính**, luật học dừng sau hữu hạn bước. Nếu không tách được thì sao?

### 2. XOR: không một đường thẳng nào tách được

XOR cho 1 khi hai đầu vào khác nhau: (0, 0) → 0, (0, 1) → 1, (1, 0) → 1, (1, 1) → 0. Một perceptron đúng với XOR phải thỏa:

- \(b \le 0\) (từ mẫu (0, 0))
- \(w_2 + b > 0\) và \(w_1 + b > 0\) (từ (0, 1) và (1, 0))
- \(w_1 + w_2 + b \le 0\) (từ (1, 1))

Cộng hai điều kiện giữa: \(w_1 + w_2 + 2b > 0\), tức \(w_1 + w_2 + b > -b \ge 0\), mâu thuẫn với điều kiện cuối. Không có đường thẳng nào, và luật perceptron chạy mãi không dừng. Giới hạn này đúng với **mọi** mô hình có ranh giới tuyến tính, kể cả hồi quy logistic. Năm 1969, Minsky và Papert phân tích kỹ những giới hạn kiểu này, và nghiên cứu mạng nơ-ron chững lại khá lâu sau đó.

### 3. Ghép hai lớp perceptron để giải XOR

XOR là "OR nhưng không phải AND". OR và AND đều tách được tuyến tính, nên ta đặt chúng ở lớp ẩn rồi thêm một perceptron ở lớp ra:

$$
h_1 = \text{step}(x_1 + x_2 - 0.5), \qquad h_2 = \text{step}(x_1 + x_2 - 1.5), \qquad \hat{y} = \text{step}(h_1 - h_2 - 0.5)
$$

| \((x_1, x_2)\) | \(h_1\) (OR) | \(h_2\) (AND) | \(h_1 - h_2 - 0.5\) | \(\hat{y}\) |
| --- | --- | --- | --- | --- |
| (0, 0) | 0 | 0 | −0.5 | 0 |
| (0, 1) | 1 | 0 | 0.5 | 1 |
| (1, 0) | 1 | 0 | 0.5 | 1 |
| (1, 1) | 1 | 1 | −0.5 | 0 |

Đúng cả bốn mẫu. Lớp ẩn đã **chuyển dữ liệu sang không gian mới** \((h_1, h_2)\): (0, 1) và (1, 0) chập thành cùng điểm (1, 0), và ở đó đường thẳng \(h_1 - h_2 = 0.5\) tách được hai lớp (Hình 3, ô giữa). Ở đây mình tự chọn trọng số; mục VIII sẽ để mạng tự học chúng.

![XOR không tách được trong không gian đầu vào nhưng tách được sau lớp ẩn](assets/img/posts/hoi-quy-den-mlp/xor-regions.svg "Hình 3. Trái: đường thẳng nào cũng xếp sai ít nhất một điểm. Giữa: sau lớp ẩn OR/AND, một đường thẳng là đủ. Phải: vùng dự đoán lớp 1 của mạng 2-3-1 tự học ở mục VIII, tính trên lưới điểm bằng numpy.")

---

## V. Mạng nơ-ron nhiều lớp (MLP)

### 1. Cấu trúc

Mạng vừa rồi là một **Multi-Layer Perceptron** (MLP) nhỏ. Tổng quát, mỗi lớp nhân ma trận trọng số với đầu ra lớp trước, cộng bias, rồi qua hàm kích hoạt \(g\):

$$
h^{(1)} = g\left(W_1 x + b_1\right), \qquad h^{(2)} = g\left(W_2 h^{(1)} + b_2\right), \qquad \hat{y} = f\left(W_3 h^{(2)} + b_3\right)
$$

- **Lớp ẩn:** các lớp ở giữa. Dữ liệu chỉ cho biết đầu ra đúng, không cho biết lớp giữa phải tính ra gì.
- **Độ rộng** là số nơ-ron mỗi lớp, **độ sâu** là số lớp. Chữ "sâu" trong học sâu nói về độ sâu này.
- **Lớp ra** \(f\) chọn theo bài toán: không có gì (hồi quy), sigmoid (2 lớp), softmax (nhiều lớp).

Có thể xem MLP là hồi quy logistic gắn thêm một bộ biến đổi đặc trưng tự học ở phía trước. Nếu bỏ hàm kích hoạt, các lớp tuyến tính gộp lại thành một (\(W_2 W_1 x\) vẫn chỉ là một ma trận nhân \(x\)) và mạng không giải được XOR.

![Sơ đồ một MLP với hai lớp ẩn](assets/img/posts/hoi-quy-den-mlp/mlp-diagram.svg "Hình 4. MLP 3-4-4-2: mỗi đường nối là một trọng số; tổng cộng 46 tham số kể cả bias.")

### 2. Định lý xấp xỉ vạn năng: nói gì và không nói gì

Một lớp ẩn đã đủ cho XOR. Vậy MLP biểu diễn được những hàm nào? Định lý xấp xỉ vạn năng (Cybenko 1989, Hornik 1991, Leshno và cộng sự 1993) nói: MLP với **một lớp ẩn** và hàm kích hoạt không phải đa thức (sigmoid, tanh, ReLU đều được) xấp xỉ được **mọi hàm liên tục trên một miền đóng và bị chặn** với sai số nhỏ tùy ý, **miễn là lớp ẩn đủ rộng**. Những gì định lý **không** hứa:

- **Cần bao nhiêu nơ-ron:** có thể tăng theo hàm mũ khi số chiều tăng. Có những hàm mạng sâu biểu diễn gọn, còn mạng nông cần nhiều nơ-ron hơn rất nhiều.
- **Tìm trọng số bằng cách nào:** định lý chỉ nói trọng số tốt tồn tại. Gradient descent vẫn có thể kẹt (mục VIII có ví dụ).
- **Tổng quát hóa:** khớp hàm trên miền đó khác với học nó từ một số hữu hạn mẫu có nhiễu.
- **Ngoài miền bị chặn:** không có đảm bảo gì. Một mạng ReLU, chẳng hạn, luôn thành tuyến tính khi đầu vào đi đủ xa theo một hướng bất kỳ.

### 3. Các hàm kích hoạt thường gặp

| Hàm | Công thức | Miền giá trị | Ưu điểm | Nhược điểm |
| --- | --- | --- | --- | --- |
| Sigmoid | \(\frac{1}{1 + e^{-z}}\) | (0, 1) | Đọc như xác suất; hợp cho lớp ra nhị phân | Bão hòa hai đầu, đạo hàm tối đa 0.25; đầu ra không quanh 0 |
| Tanh | \(\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}\) | (−1, 1) | Quanh 0, đạo hàm tối đa 1 | Vẫn bão hòa khi \(\lvert z \rvert\) lớn |
| ReLU | \(\max(0, z)\) | [0, ∞) | Rất rẻ, không bão hòa khi \(z > 0\); mặc định cho lớp ẩn | Nơ-ron "chết" nếu \(z\) luôn âm |
| Leaky ReLU | \(\max(\alpha z, z)\), thường \(\alpha = 0.01\) | (−∞, ∞) | Phía âm vẫn có gradient nhỏ | Thêm siêu tham số; không phải lúc nào cũng hơn ReLU |
| GELU | \(z\, \Phi(z)\), \(\Phi\) là hàm phân phối chuẩn tắc | khoảng (−0.17, ∞) | Mượt; mặc định trong BERT, GPT | Tốn tính toán hơn ReLU |

Đạo hàm sigmoid tối đa 0.25, nên qua 10 lớp sigmoid gradient bị nhân với tối đa \(0.25^{10} \approx 9.5 \times 10^{-7}\). Đó là **gradient biến mất** (vanishing gradient), lý do sigmoid gần như không còn dùng cho lớp ẩn của mạng sâu.

---

## VI. Backpropagation

### 1. Đồ thị tính toán

Ở mục IV, mình tự chọn trọng số cho mạng XOR. Để mạng tự học chúng, gradient descent cần đạo hàm của loss theo **từng** trọng số. Backpropagation viết mô hình thành **đồ thị tính toán**: chuỗi phép tính nhỏ (cộng, nhân, ReLU, bình phương). **Forward** tính và lưu giá trị từng nút. **Backward** đi ngược từ \(\partial L / \partial L = 1\): mỗi nút nhân gradient nhận từ phía sau với đạo hàm cục bộ của nó (chain rule) rồi chuyền tiếp.

### 2. Tính tay cho mạng 1-2-1

Mạng có 1 đầu vào, 2 nơ-ron ẩn ReLU, 1 đầu ra tuyến tính, loss bình phương:

$$
a_k = w_k x + b_k, \quad h_k = \text{ReLU}(a_k), \quad \hat{y} = v_1 h_1 + v_2 h_2 + c, \quad L = (\hat{y} - t)^2
$$

Tham số: \(w_1 = 0.5,\ b_1 = 0,\ w_2 = -1,\ b_2 = 0.5,\ v_1 = 2,\ v_2 = 1,\ c = 0.5\). Mẫu: \(x = 2\), \(t = 1\).

**Forward:** \(a_1 = 1\), \(h_1 = 1\); \(a_2 = -1.5\), \(h_2 = 0\) (ReLU chặn); \(\hat{y} = 2 \cdot 1 + 1 \cdot 0 + 0.5 = 2.5\); \(L = 1.5^2 = 2.25\).

**Backward:**

| Đại lượng | Công thức | Giá trị |
| --- | --- | --- |
| \(\partial L / \partial \hat{y}\) | \(2(\hat{y} - t)\) | 3 |
| \(\partial L / \partial v_1,\ \partial L / \partial v_2,\ \partial L / \partial c\) | \(3 h_1,\ 3 h_2,\ 3\) | 3, 0, 3 |
| \(\partial L / \partial h_1,\ \partial L / \partial h_2\) | \(3 v_1,\ 3 v_2\) | 6, 3 |
| \(\partial L / \partial a_1,\ \partial L / \partial a_2\) | \(6 \cdot \text{ReLU}'(a_1),\ 3 \cdot \text{ReLU}'(a_2)\) | 6, 0 |
| \(\partial L / \partial w_1,\ \partial L / \partial b_1\) | \(6 x,\ 6\) | 12, 6 |
| \(\partial L / \partial w_2,\ \partial L / \partial b_2\) | \(0 \cdot x,\ 0\) | 0, 0 |

![Đồ thị tính toán với giá trị forward và gradient backward](assets/img/posts/hoi-quy-den-mlp/backprop-graph.svg "Hình 5. Mỗi nút ghi giá trị forward (xanh) và gradient của loss theo nút đó (đỏ). Nhánh qua h2 bị ReLU chặn nên w2, b2 không nhận gradient.")

\(\partial L / \partial h_2 = 3\) khác 0, nhưng ReLU đang ở vùng âm nên chặn lại: \(w_2, b_2\) không học gì từ mẫu này. Nếu chuyện đó xảy ra với mọi mẫu, nơ-ron "chết" hẳn. Cập nhật một bước với \(\eta = 0.02\) cho \(\hat{y} = 1.216\) và \(L \approx 0.047\). Nhưng với \(\eta = 0.05\), \(w_1\) thành −0.1 và \(a_1 = -0.5\): cả hai nơ-ron đều tắt. Learning rate quá lớn là cách rất phổ biến để "giết" nơ-ron ReLU.

### 3. Kiểm tra bằng gradient số

Backprop viết tay rất dễ sai dấu. Cách kiểm tra chuẩn là so với sai phân trung tâm \(\frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}\):

```
x, t = 2.0, 1.0
P = dict(w1=0.5, b1=0.0, w2=-1.0, b2=0.5, v1=2.0, v2=1.0, c=0.5)
backprop = dict(w1=12, b1=6, w2=0, b2=0, v1=3, v2=0, c=3)    # bảng ở trên

def loss(P):
    h1, h2 = max(P["w1"] * x + P["b1"], 0), max(P["w2"] * x + P["b2"], 0)
    return (P["v1"] * h1 + P["v2"] * h2 + P["c"] - t) ** 2

eps = 1e-5
for k in P:
    plus, minus = {**P, k: P[k] + eps}, {**P, k: P[k] - eps}
    print(k, backprop[k], round((loss(plus) - loss(minus)) / (2 * eps), 6))
```

Cả bảy tham số khớp. Gradient số chỉ không đáng tin ngay tại điểm gãy của ReLU (\(a = 0\)); ở đây \(a_1, a_2\) đều cách xa 0.

### 4. Vì sao backprop rẻ

Gradient số cần 2 lần forward cho **mỗi** tham số: 92 lần cho mạng 46 tham số ở Hình 4, 200 triệu lần cho mạng 100 triệu tham số. Backprop chỉ cần **một lượt forward và một lượt backward** cho toàn bộ gradient, và lượt backward tốn cỡ vài lần lượt forward bất kể số tham số. Bí quyết là **dùng lại** gradient trung gian: \(\partial L / \partial \hat{y} = 3\) tính một lần rồi dùng chung cho \(v_1, v_2, c, h_1, h_2\). Cái giá là bộ nhớ, vì phải lưu mọi giá trị forward. PyTorch hay TensorFlow làm đúng việc này tự động (autograd).

---

## VII. Chọn hàm loss, khởi tạo trọng số và chuẩn hóa đầu vào

### 1. Hàm loss đi theo bài toán

Backprop cho ta gradient. Trước khi ghép mọi thứ thành một mạng hoàn chỉnh ở mục VIII, còn ba lựa chọn cần làm: hàm loss, cách khởi tạo trọng số và cách chuẩn hóa đầu vào. Mỗi loss phổ biến là negative log-likelihood của một giả định phân phối về nhãn:

| Bài toán | Giả định về \(y\) | Lớp ra | Loss | Dự đoán ra |
| --- | --- | --- | --- | --- |
| Hồi quy | Gaussian quanh \(\hat{y}\) | Tuyến tính | MSE \((y - \hat{y})^2\) | Trung bình có điều kiện |
| Hồi quy nhiều outlier | Laplace quanh \(\hat{y}\) | Tuyến tính | MAE \(\lvert y - \hat{y} \rvert\) | Trung vị có điều kiện |
| Phân loại nhị phân | Bernoulli(\(p\)) | Sigmoid | BCE | Xác suất lớp 1 |
| Phân loại \(K\) lớp | Categorical(\(p_1, \dots, p_K\)) | Softmax | Cross-entropy | Xác suất từng lớp |

Ví dụ với nhiễu Gaussian: \(-\ln p(y \mid x) = \frac{(y - \hat{y})^2}{2\sigma^2} + \text{hằng số}\), bỏ hằng số là còn MSE. Cột cuối giải thích vì sao MAE bền hơn: nếu chỉ đoán một hằng số cho quán cà phê, hằng số tối ưu theo MSE (trung bình) nhảy từ 59.2 lên 66.4 ly khi thêm ngày lễ hội, còn theo MAE (trung vị) chỉ đổi từ 59.5 lên 61 ly.

*Xem thêm:* Cross-entropy dùng làm metric (log loss), trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

### 2. Khởi tạo trọng số: không để bằng 0

Hồi quy tuyến tính và logistic khởi tạo bằng 0 vẫn ổn vì loss lồi. MLP thì không. Thử với mạng XOR ở mục VIII:

- **Tất cả bằng 0:** \(\tanh(0) = 0\) và \(W_2 = 0\) làm gradient của \(W_1, W_2\) đều bằng 0. Sau 3000 bước, mọi dự đoán vẫn là 0.5, loss đứng ở \(\ln 2 \approx 0.693\).
- **Tất cả bằng 0.5:** ba nơ-ron ẩn tính ra cùng giá trị, nhận cùng gradient, cập nhật giống hệt nhau mãi mãi. Sau 3000 bước, ba cột của \(W_1\) vẫn bằng nhau và dự đoán là (0.001, 0.666, 0.666, 0.667): mạng chỉ mạnh bằng 1 nơ-ron.

Khởi tạo ngẫu nhiên để **phá đối xứng**. Nhưng độ lớn cũng quan trọng. Mình đưa dữ liệu có độ lệch chuẩn 1 qua 10 lớp ReLU, mỗi lớp 256 nơ-ron:

| Độ lệch chuẩn của \(W\) | Độ lệch chuẩn tín hiệu ở lớp 10 |
| --- | --- |
| 0.01 | khoảng \(3 \times 10^{-10}\): tín hiệu biến mất |
| \(\sqrt{1/n}\) (Xavier dạng đơn giản) | 0.024: vẫn teo dần với ReLU |
| \(\sqrt{2/n}\) (He) | 0.99: giữ nguyên độ lớn |
| 0.1 | 2.97: tín hiệu phình ra |

- **Xavier (Glorot)** cho tanh, sigmoid: phương sai \(\frac{2}{n_\text{in} + n_\text{out}}\), hay dạng đơn giản \(\frac{1}{n_\text{in}}\).
- **He (Kaiming)** cho ReLU: phương sai \(\frac{2}{n_\text{in}}\). Hệ số 2 bù cho việc ReLU cắt mất khoảng một nửa tín hiệu.

Các lớp có sẵn trong framework đã tự khởi tạo kiểu này. Khi tự viết như mục VIII thì phải nhớ.

### 3. Chuẩn hóa đầu vào

Bài học ở mục II.3 vẫn đúng với mạng sâu, thêm một lý do: với tanh hay sigmoid, đầu vào cỡ hàng trăm làm nơ-ron bão hòa ngay từ đầu. Trừ trung bình, chia độ lệch chuẩn cho từng cột; tính hai con số đó **chỉ trên tập train** và lưu lại để dùng cho validation, test và lúc chạy thật. Với các lớp bên trong mạng, kỹ thuật tương tự là BatchNorm và LayerNorm.

---

## VIII. Tự viết MLP học XOR bằng numpy

Ghép tất cả lại: mạng 2-3-1 (lớp ẩn tanh, lớp ra sigmoid), loss BCE, khởi tạo Xavier, backprop viết tay, gradient descent trên cả 4 mẫu. Tổng cộng 13 tham số.

```
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)  # 4 mẫu x 2 đặc trưng
y = np.array([[0], [1], [1], [0]], dtype=float)              # cột (4, 1), không phải (4,)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def init(n_in, n_hidden, seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(1 / n_in), (n_in, n_hidden)),  # Xavier cho tanh
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, 1)),
        "b2": np.zeros(1),
    }


def forward(p, X):
    h = np.tanh(X @ p["W1"] + p["b1"])      # lớp ẩn
    p_hat = sigmoid(h @ p["W2"] + p["b2"])  # lớp ra: xác suất lớp 1
    return h, p_hat


def bce(p_hat, y, eps=1e-12):
    p_hat = np.clip(p_hat, eps, 1 - eps)    # tránh log(0)
    return -np.mean(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat))


def backward(p, X, y, h, p_hat):
    dz2 = (p_hat - y) / len(X)              # sigmoid + BCE: gradient theo logit là p - y
    da1 = (dz2 @ p["W2"].T) * (1 - h**2)    # đạo hàm tanh: 1 - tanh^2
    return {"W2": h.T @ dz2, "b2": dz2.sum(axis=0),
            "W1": X.T @ da1, "b1": da1.sum(axis=0)}


def train(n_hidden=3, seed=7, lr=1.0, epochs=3000, verbose=True):
    p = init(2, n_hidden, seed)
    for epoch in range(epochs + 1):
        h, p_hat = forward(p, X)                     # 1. dự đoán
        if verbose and epoch % 500 == 0:
            print(f"epoch {epoch:4d}  loss {bce(p_hat, y):.4f}")  # 2. đo sai
        grads = backward(p, X, y, h, p_hat)          # 3. tính gradient
        for k in p:
            p[k] -= lr * grads[k]                    # 4. chỉnh
    return p


p = train()
_, p_hat = forward(p, X)
print("xác suất:", p_hat.ravel().round(3))
print("dự đoán :", (p_hat.ravel() > 0.5).astype(int))
```

Kết quả:

```
epoch    0  loss 0.6915
epoch  500  loss 0.0069
epoch 1000  loss 0.0029
epoch 1500  loss 0.0018
epoch 2000  loss 0.0013
epoch 2500  loss 0.0011
epoch 3000  loss 0.0009
xác suất: [0.    0.999 0.999 0.001]
dự đoán : [0 1 1 0]
```

Loss bắt đầu gần \(\ln 2\) (đoán 50/50) và giảm còn 0.0009. Vùng quyết định của mạng là ô bên phải Hình 3: ranh giới cong mà không đường thẳng nào làm được. Hàm `backward` chính là bảng tính tay ở mục VI viết dạng ma trận, và mình đã kiểm tra nó bằng gradient số: sai khác lớn nhất trên 13 tham số khoảng \(7 \times 10^{-11}\).

**Thí nghiệm nên thử:** chạy `train` với 100 seed và đếm số lần mạng đúng cả 4 mẫu với loss dưới 0.1:

| Số nơ-ron ẩn | Thành công / 100 seed |
| --- | --- |
| 2 | 59 |
| 3 | 95 |
| 4 | 100 |

Với 2 nơ-ron, mạng về lý thuyết đủ sức giải XOR (mục IV dùng đúng 2 nơ-ron), nhưng gradient descent thất bại 41% số lần. Ví dụ `train(n_hidden=2, seed=1)` kẹt ở dự đoán (0, 0.5, 1, 0.5) với loss 0.347. Đây chính là điều định lý xấp xỉ vạn năng không hứa: mặt loss của MLP không còn là một cái bát, và thêm nơ-ron thường làm nó dễ tối ưu hơn.

---

## IX. Lỗi hay gặp và tóm tắt

### 1. Ba lỗi hay gặp

**1.1. Nhãn shape (n,) trong khi dự đoán shape (n, 1).** Numpy không báo lỗi mà tự broadcast: `p_hat - y.ravel()` với `p_hat` shape (4, 1) cho ra ma trận (4, 4). Loss vẫn ra số, chỉ là số sai. Hãy giữ nhãn dạng cột và thêm `assert p_hat.shape == y.shape` trước khi tính loss.

**1.2. log(0) khi sigmoid bão hòa.** Với float64, `sigmoid(40)` trả về đúng 1.0, nên `np.log(1 - p)` thành `-inf`. Sửa bằng cách kẹp xác suất như hàm `bce`, hoặc tính BCE thẳng từ logit bằng công thức ổn định \(\max(z, 0) - z y + \ln(1 + e^{-\lvert z \rvert})\). Đó là lý do các framework có loss "with logits" như `BCEWithLogitsLoss`.

**1.3. Chuẩn hóa sai chỗ.** Tính trung bình và độ lệch chuẩn trên toàn bộ dữ liệu trước khi chia train/test làm thông tin tập test rò vào huấn luyện (data leakage), kết quả đánh giá đẹp hơn thực tế. Ngược lại, quên chuẩn hóa lúc dự đoán thì mô hình nhận đầu vào ở thang đo nó chưa từng thấy. Cả hai đều không báo lỗi, chỉ lặng lẽ làm sai kết quả.

### 2. Tóm tắt

- Máy học là vòng lặp **dự đoán → đo sai → chỉnh**.
- **Hồi quy tuyến tính** dùng MSE, có nghiệm dạng đóng nhưng chỉ cho mô hình tuyến tính cỡ vừa. MSE nhạy outlier. Chuẩn hóa đầu vào làm GD nhanh hơn rất nhiều.
- **Hồi quy logistic** = tuyến tính + sigmoid + BCE, gradient \((p - y)\,x\), ranh giới vẫn là đường thẳng.
- **Perceptron** học được AND nhưng không học được XOR vì XOR không tách được tuyến tính.
- **MLP** dùng lớp ẩn phi tuyến để biến đổi dữ liệu cho đến khi tách được. Mạng đủ rộng biểu diễn được mọi hàm liên tục trên miền bị chặn, nhưng không ai hứa GD sẽ tìm ra.
- **Backpropagation** tính mọi gradient bằng chain rule trên đồ thị tính toán, chi phí cỡ vài lượt forward. Tự viết thì kiểm tra bằng gradient số.
- Loss chọn theo phân phối của nhãn; trọng số khởi tạo ngẫu nhiên theo Xavier hoặc He.

Mạng XOR được phép thuộc lòng cả 4 mẫu. Với dữ liệu thật, mạng đủ lớn cũng có thể thuộc lòng tập train mà đoán sai dữ liệu mới. Đó là chủ đề của bài tiếp theo.

*Xem thêm:* Chống overfitting và huấn luyện mạng sâu nhanh, ổn định hơn, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

<!-- EN -->

## I. What is machine learning?

Suppose I run a coffee shop and want to know how many glasses of iced tea to prepare for tomorrow. The first approach is to **write rules**: "above 30 degrees, prepare 60 glasses; otherwise 45". I guess the threshold and the numbers myself, and every new factor (weekends, rain) makes the rule set grow.

The second approach is to **learn from data**: record the temperature and the number of glasses sold each day, choose the _form_ of the relationship (for example a straight line), and let an algorithm find the numbers. Instead of programming the answer, we program how to find the answer.

Every model in this post, from a straight line to a multi-layer neural network, learns with the same loop:

1. **Predict:** pass the input through the model with the current parameters.
2. **Measure the error:** compare the prediction with the answer using a **loss function**, which gives a single number.
3. **Adjust:** change the parameters in the direction that lowers the loss, then repeat.

The models differ only in the form of the model, the loss, and how the direction of the update is computed.

This post follows the path from a straight line to a neural network: linear regression, logistic regression, the perceptron and the XOR problem that no linear model can solve, then MLPs and backpropagation by hand. Each part starts where the previous one runs into a limit. At the end, I put everything together into a hand-written numpy MLP that learns XOR.

---

## II. Linear regression

### 1. The model and the MSE loss

Data from 6 normal days at the shop:

| Temperature \(x\) (°C) | 24 | 27 | 29 | 31 | 33 | 35 |
| --- | --- | --- | --- | --- | --- | --- |
| Glasses of iced tea \(y\) | 42 | 50 | 58 | 61 | 70 | 74 |

Linear regression assumes \(\hat{y} = w_0 + w_1 x\). With \(d\) features, \(\hat{y} = w_0 + w_1 x_1 + \dots + w_d x_d\), written compactly as \(\hat{y} = Xw\) if we add a column of ones to the data matrix \(X\). The error on each day is the **residual** \(e_i = y_i - \hat{y}_i\), and the most common loss is the mean of the squared residuals:

$$
\text{MSE}(w) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2
$$

Why square them?

- If we just add residuals, +5 and −5 cancel out. The absolute value has no derivative at 0.
- The square is differentiable and its derivative is linear in the parameters, so linear regression has a closed-form solution (section 2).
- If the noise is normally distributed, minimizing MSE is exactly maximum likelihood estimation (section VII).
- Large errors are punished hard: an error of 2 glasses counts as 4, an error of 10 glasses counts as 100.

The last point cuts both ways. Add one festival day: 26 degrees and 110 glasses sold. A single unusual row is enough to pull the whole line somewhere else:

| Data | Regression line | Prediction at 30°C |
| --- | --- | --- |
| 6 normal days | \(\hat{y} = 2.97x - 29.47\) | 59.7 glasses |
| Plus the festival day | \(\hat{y} = 0.78x + 43.50\) | 67.0 glasses |

In the new model, the festival point alone accounts for 74% of the total squared residuals. MSE is so "afraid" of this point that it accepts a poor fit on every other point. So look at the data and handle outliers first, or use a less sensitive loss such as MAE (section VII).

![Regression line, residuals and the effect of one outlier](assets/img/posts/hoi-quy-den-mlp/regression-residuals.svg "Figure 1. On the 6 normal days, the residuals (red bars) are very small. With one festival day added, the new line (dashed) is almost flat.")

### 2. The closed-form solution: the normal equation

The MSE of linear regression is a convex quadratic function, shaped like a bowl. Setting the gradient to 0 gives the **normal equation**:

$$
X^\top X\, w = X^\top y \quad \Longrightarrow \quad w = \left(X^\top X\right)^{-1} X^\top y
$$

For the 6 days, we only need four sums \(\sum x_i = 179\), \(\sum x_i^2 = 5421\), \(\sum y_i = 355\), \(\sum x_i y_i = 10831\):

$$
X^\top X = \begin{pmatrix} 6 & 179 \\ 179 & 5421 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 355 \\ 10831 \end{pmatrix}
$$

The determinant is \(6 \cdot 5421 - 179^2 = 485\), so:

$$
w_1 = \frac{6 \cdot 10831 - 179 \cdot 355}{485} = \frac{1441}{485} \approx 2.971, \qquad w_0 = \frac{5421 \cdot 355 - 179 \cdot 10831}{485} \approx -29.47
$$

One degree warmer means about 3 more glasses sold, and the MSE on the 6 days is only 1.21. Checking with numpy:

```
import numpy as np

x = np.array([24, 27, 29, 31, 33, 35.])
y = np.array([42, 50, 58, 61, 70, 74.])
X = np.column_stack([np.ones_like(x), x])      # add a column of ones for w0

w = np.linalg.solve(X.T @ X, X.T @ y)          # solve the system, no direct inverse
print(w.round(4))                              # [-29.4722   2.9711]
print(np.mean((y - X @ w) ** 2).round(4))      # 1.211
```

`np.linalg.solve` is faster and numerically more stable than inverting the matrix and then multiplying. Even so, the closed-form solution has three limits:

- **It only exists when the model is linear in the parameters and the loss is MSE.** Add a sigmoid or a hidden layer and the formula is gone.
- **It is expensive:** building \(X^\top X\) takes about \(n d^2\) operations, and solving the system takes about \(d^3\). With \(d\) in the hundreds of thousands, the \(d \times d\) matrix alone does not fit in memory.
- **It can be singular:** when two features are nearly identical or when \(d > n\). The usual fix is to add regularization (ridge).

For large models, we do not solve; we walk down to the bottom of the bowl step by step with gradient descent.

### 3. Gradient descent and why input scaling matters

The gradient of MSE is \(\nabla_w \text{MSE} = \frac{2}{n} X^\top (Xw - y)\), and GD repeats \(w \leftarrow w - \eta \nabla_w \text{MSE}\). Choosing the learning rate, mini-batches and Adam were covered in an earlier post.

*See also:* Gradient descent, learning rate, mini-batches and Adam, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

The issue I want to point out here is **scale**. Temperatures are around 30, while the constant column is always 1, so the bowl is stretched flat: the two eigenvalues of the Hessian are about 0.03 and 1809, almost 61,000 times apart. Running GD on the raw data:

- \(\eta\) must be smaller than \(2/1809 \approx 0.0011\). With \(\eta = 0.002\), MSE goes above one million after 3 steps.
- With \(\eta = 0.001\), MSE is still 8.38 after 10,000 steps (the optimum is 1.21). The steep direction finished long ago; the flat direction has barely moved.

**Standardizing** the temperature to \(z = (x - 29.83)/3.67\) turns the Hessian into \(2I\), a perfectly round bowl. With \(\eta = 0.1\), GD gets within 1% of the optimum after only 29 steps. The best line does not change; only the path to it gets shorter.

---

## III. Logistic regression

### 1. The sigmoid and a worked example

Linear regression predicts a number, but many problems only need a yes or no answer. For example: predict whether a customer will buy this week, from \(x_1\), the number of site visits, and \(x_2\), the minutes spent on product pages. Linear regression would output "probabilities" such as 1.4 or −0.3, so logistic regression passes the linear part \(z = w^\top x + b\) through the sigmoid function:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,\big(1 - \sigma(z)\big)
$$

The sigmoid squeezes every real number into \((0, 1)\), with \(\sigma(0) = 0.5\). Its derivative is largest at \(z = 0\), where it equals 0.25.

Suppose the model has learned \(w = (0.8,\ 0.5)\), \(b = -6\). A customer with 4 visits and 5 minutes has \(z = 0.8 \cdot 4 + 0.5 \cdot 5 - 6 = -0.3\) and \(p = \sigma(-0.3) \approx 0.426\).

| Customer \((x_1, x_2)\) | \(z\) | \(p\) | Prediction (threshold 0.5) |
| --- | --- | --- | --- |
| (2, 3) | −2.9 | 0.052 | No purchase |
| (4, 5) | −0.3 | 0.426 | No purchase |
| (6, 4) | 0.8 | 0.690 | Purchase |
| (8, 6) | 3.4 | 0.968 | Purchase |

The number 0.426 only truly means "43 out of 100 such customers will buy" if the model is well calibrated.

*See also:* Checking whether output probabilities can be trusted, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### 2. Binary cross-entropy

The standard loss for a probability output is **binary cross-entropy** (BCE), which is the negative log-likelihood when \(y\) is treated as a Bernoulli variable:

$$
L = -\left[\, y \ln p + (1 - y) \ln (1 - p) \,\right]
$$

If customer (4, 5) does buy, the loss is \(-\ln 0.426 \approx 0.854\). If customer (8, 6) with \(p = 0.968\) does not buy, the loss is \(-\ln 0.032 \approx 3.43\): being confident and wrong is punished very hard. Combined with the sigmoid, the gradient simplifies to:

$$
\frac{\partial L}{\partial w} = (p - y)\, x, \qquad \frac{\partial L}{\partial b} = p - y
$$

For customer (4, 5) with \(y = 1\): \(p - y = -0.574\), and the gradient with respect to \(w\) is \((-2.30,\ -2.87)\), so both weights need to increase. Unlike linear regression, there is no closed-form solution here, so gradient descent is required.

Why not use MSE for probabilities? Because the gradient of MSE through the sigmoid carries an extra factor \(\sigma'(z)\). When the model is confident and wrong (\(z = -6\) while \(y = 1\)), this factor is only about 0.0025, so the model learns almost nothing from its own worst mistake. BCE cancels exactly that factor.

### 3. The decision boundary is still a straight line

The model predicts "purchase" when \(p > 0.5\), that is, when \(z > 0\). The boundary is \(0.8\, x_1 + 0.5\, x_2 = 6\), a **straight line**. The levels \(p = 0.1\) and \(p = 0.9\) (corresponding to \(z = \pm \ln 9\)) are lines parallel to it. The sigmoid only decides how fast the probability changes when crossing the boundary; it cannot bend the boundary. Logistic regression is still a **linear model**, and that will be a problem in section IV.

![The sigmoid function and a linear decision boundary](assets/img/posts/hoi-quy-den-mlp/sigmoid-boundary.svg "Figure 2. Left: the sigmoid turns z into a probability. Right: the boundary p = 0.5 is a straight line; the levels p = 0.1 and p = 0.9 are parallel to it.")

With \(K\) classes, the model computes \(K\) scores and applies softmax. The loss is still cross-entropy, the gradient with respect to the scores is still \(p - y\), and with \(K = 2\) softmax reduces to the sigmoid.

*See also:* Softmax, cross-entropy, MLE and the \(p - y\) gradient with a worked example, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

---

## IV. The perceptron and the XOR problem

### 1. Teaching a perceptron AND by hand

To see the limit of a linear boundary in a concrete example, take the perceptron (Rosenblatt, 1958). It computes the same \(z = w^\top x + b\) but uses a step function: \(\hat{y} = 1\) if \(z > 0\), otherwise \(\hat{y} = 0\). The learning rule is very simple: go through the samples one by one; skip samples that are already classified correctly, and for each wrong sample shift the weights a little toward the correct answer:

$$
w \leftarrow w + \eta\, (t - \hat{y})\, x, \qquad b \leftarrow b + \eta\, (t - \hat{y})
$$

where \(t\) is the true label. I teach it AND, starting from \(w = (0, 0)\), \(b = 0\), \(\eta = 0.5\), in the order (1, 1), (0, 0), (0, 1), (1, 0). The first pass:

| Sample | \(t\) | \(z\) | \(\hat{y}\) | Result | \(w,\ b\) after this step |
| --- | --- | --- | --- | --- | --- |
| (1, 1) | 1 | 0 | 0 | Wrong | (0.5, 0.5), 0.5 |
| (0, 0) | 0 | 0.5 | 1 | Wrong | (0.5, 0.5), 0 |
| (0, 1) | 0 | 0.5 | 1 | Wrong | (0.5, 0), −0.5 |
| (1, 0) | 0 | 0 | 0 | Correct | (0.5, 0), −0.5 |

At the end of passes 2, 3 and 4 we get \(w = (0.5, 0),\ b = -1\), then \(w = (0.5, 0.5),\ b = -1\), then \(w = (1, 0.5),\ b = -1\). Pass 5 has no wrong samples. The final boundary is \(x_1 + 0.5 x_2 = 1\): (1, 1) gives \(z = 0.5\), and the other three samples give \(z \le 0\).

Notice that (1, 0) lies **exactly on** the boundary. The perceptron stops as soon as it finds a line with no mistakes; it does not need that line to be far from the data, so a little noise is enough to flip a sample to the other side. Logistic regression and SVMs handle this better. The perceptron convergence theorem guarantees that if the data is **linearly separable**, the learning rule stops after a finite number of steps. What if it is not separable?

### 2. XOR: no straight line can separate it

XOR outputs 1 when the two inputs differ: (0, 0) → 0, (0, 1) → 1, (1, 0) → 1, (1, 1) → 0. A perceptron that gets XOR right must satisfy:

- \(b \le 0\) (from sample (0, 0))
- \(w_2 + b > 0\) and \(w_1 + b > 0\) (from (0, 1) and (1, 0))
- \(w_1 + w_2 + b \le 0\) (from (1, 1))

Adding the two middle conditions: \(w_1 + w_2 + 2b > 0\), so \(w_1 + w_2 + b > -b \ge 0\), which contradicts the last condition. No such line exists, and the perceptron rule runs forever. This limit applies to **every** model with a linear boundary, including logistic regression. In 1969, Minsky and Papert analyzed limits of this kind in detail, and neural network research stalled for quite a while afterward.

### 3. Stacking two layers of perceptrons to solve XOR

XOR is "OR but not AND". OR and AND are both linearly separable, so we put them in a hidden layer and add one perceptron in the output layer:

$$
h_1 = \text{step}(x_1 + x_2 - 0.5), \qquad h_2 = \text{step}(x_1 + x_2 - 1.5), \qquad \hat{y} = \text{step}(h_1 - h_2 - 0.5)
$$

| \((x_1, x_2)\) | \(h_1\) (OR) | \(h_2\) (AND) | \(h_1 - h_2 - 0.5\) | \(\hat{y}\) |
| --- | --- | --- | --- | --- |
| (0, 0) | 0 | 0 | −0.5 | 0 |
| (0, 1) | 1 | 0 | 0.5 | 1 |
| (1, 0) | 1 | 0 | 0.5 | 1 |
| (1, 1) | 1 | 1 | −0.5 | 0 |

All four samples are correct. The hidden layer has **moved the data into a new space** \((h_1, h_2)\): (0, 1) and (1, 0) merge into the same point (1, 0), and there the line \(h_1 - h_2 = 0.5\) separates the two classes (Figure 3, middle panel). Here I chose the weights by hand; section VIII lets the network learn them.

![XOR is not separable in the input space but is separable after the hidden layer](assets/img/posts/hoi-quy-den-mlp/xor-regions.svg "Figure 3. Left: any straight line misclassifies at least one point. Middle: after the OR/AND hidden layer, one straight line is enough. Right: the region predicted as class 1 by the 2-3-1 network trained in section VIII, computed on a grid with numpy.")

---

## V. Multi-layer neural networks (MLPs)

### 1. Structure

The network above is a small **Multi-Layer Perceptron** (MLP). In general, each layer multiplies the previous layer's output by a weight matrix, adds a bias, and passes the result through an activation function \(g\):

$$
h^{(1)} = g\left(W_1 x + b_1\right), \qquad h^{(2)} = g\left(W_2 h^{(1)} + b_2\right), \qquad \hat{y} = f\left(W_3 h^{(2)} + b_3\right)
$$

- **Hidden layers:** the layers in the middle. The data only tells us the correct output, not what the middle layers should compute.
- **Width** is the number of neurons per layer, and **depth** is the number of layers. The "deep" in deep learning refers to this depth.
- **The output layer** \(f\) depends on the task: nothing (regression), sigmoid (2 classes), softmax (many classes).

You can think of an MLP as logistic regression with a self-learned feature transformer in front of it. Without activation functions, the linear layers collapse into one (\(W_2 W_1 x\) is still just one matrix times \(x\)) and the network cannot solve XOR.

![Diagram of an MLP with two hidden layers](assets/img/posts/hoi-quy-den-mlp/mlp-diagram.svg "Figure 4. A 3-4-4-2 MLP: each connection is one weight; 46 parameters in total, including biases.")

### 2. The universal approximation theorem: what it says and what it does not

One hidden layer was enough for XOR. So which functions can an MLP represent? The universal approximation theorem (Cybenko 1989, Hornik 1991, Leshno et al. 1993) says: an MLP with **one hidden layer** and a non-polynomial activation function (sigmoid, tanh and ReLU all qualify) can approximate **any continuous function on a closed and bounded domain** to any desired accuracy, **as long as the hidden layer is wide enough**. What the theorem does **not** promise:

- **How many neurons are needed:** the number can grow exponentially with the dimension. Some functions have a compact representation in a deep network, while a shallow network needs far more neurons.
- **How to find the weights:** the theorem only says good weights exist. Gradient descent can still get stuck (section VIII has an example).
- **Generalization:** fitting a function on that domain is different from learning it from a finite number of noisy samples.
- **Outside the bounded domain:** there is no guarantee at all. A ReLU network, for instance, always becomes linear when the input goes far enough in any direction.

### 3. Common activation functions

| Function | Formula | Range | Strengths | Weaknesses |
| --- | --- | --- | --- | --- |
| Sigmoid | \(\frac{1}{1 + e^{-z}}\) | (0, 1) | Reads as a probability; suits a binary output layer | Saturates at both ends, maximum derivative 0.25; output not centered at 0 |
| Tanh | \(\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}\) | (−1, 1) | Centered at 0, maximum derivative 1 | Still saturates when \(\lvert z \rvert\) is large |
| ReLU | \(\max(0, z)\) | [0, ∞) | Very cheap, does not saturate for \(z > 0\); default for hidden layers | Neurons "die" if \(z\) is always negative |
| Leaky ReLU | \(\max(\alpha z, z)\), usually \(\alpha = 0.01\) | (−∞, ∞) | Small gradient on the negative side | One more hyperparameter; not always better than ReLU |
| GELU | \(z\, \Phi(z)\), \(\Phi\) is the standard normal CDF | about (−0.17, ∞) | Smooth; default in BERT, GPT | More costly to compute than ReLU |

The sigmoid's derivative is at most 0.25, so through 10 sigmoid layers the gradient is multiplied by at most \(0.25^{10} \approx 9.5 \times 10^{-7}\). This is the **vanishing gradient** problem, and the reason the sigmoid is almost never used in the hidden layers of deep networks anymore.

---

## VI. Backpropagation

### 1. The computational graph

In section IV, I chose the weights of the XOR network by hand. For the network to learn them itself, gradient descent needs the derivative of the loss with respect to **every** weight. Backpropagation writes the model as a **computational graph**: a chain of small operations (add, multiply, ReLU, square). The **forward** pass computes and stores the value of each node. The **backward** pass goes in reverse, starting from \(\partial L / \partial L = 1\): each node multiplies the gradient it receives from downstream by its local derivative (the chain rule) and passes it on.

### 2. Working through a 1-2-1 network by hand

The network has 1 input, 2 ReLU hidden neurons, 1 linear output, and a squared loss:

$$
a_k = w_k x + b_k, \quad h_k = \text{ReLU}(a_k), \quad \hat{y} = v_1 h_1 + v_2 h_2 + c, \quad L = (\hat{y} - t)^2
$$

Parameters: \(w_1 = 0.5,\ b_1 = 0,\ w_2 = -1,\ b_2 = 0.5,\ v_1 = 2,\ v_2 = 1,\ c = 0.5\). Sample: \(x = 2\), \(t = 1\).

**Forward:** \(a_1 = 1\), \(h_1 = 1\); \(a_2 = -1.5\), \(h_2 = 0\) (blocked by ReLU); \(\hat{y} = 2 \cdot 1 + 1 \cdot 0 + 0.5 = 2.5\); \(L = 1.5^2 = 2.25\).

**Backward:**

| Quantity | Formula | Value |
| --- | --- | --- |
| \(\partial L / \partial \hat{y}\) | \(2(\hat{y} - t)\) | 3 |
| \(\partial L / \partial v_1,\ \partial L / \partial v_2,\ \partial L / \partial c\) | \(3 h_1,\ 3 h_2,\ 3\) | 3, 0, 3 |
| \(\partial L / \partial h_1,\ \partial L / \partial h_2\) | \(3 v_1,\ 3 v_2\) | 6, 3 |
| \(\partial L / \partial a_1,\ \partial L / \partial a_2\) | \(6 \cdot \text{ReLU}'(a_1),\ 3 \cdot \text{ReLU}'(a_2)\) | 6, 0 |
| \(\partial L / \partial w_1,\ \partial L / \partial b_1\) | \(6 x,\ 6\) | 12, 6 |
| \(\partial L / \partial w_2,\ \partial L / \partial b_2\) | \(0 \cdot x,\ 0\) | 0, 0 |

![Computational graph with forward values and backward gradients](assets/img/posts/hoi-quy-den-mlp/backprop-graph.svg "Figure 5. Each node shows its forward value (blue) and the gradient of the loss with respect to that node (red). The branch through h2 is blocked by ReLU, so w2 and b2 receive no gradient.")

\(\partial L / \partial h_2 = 3\) is not zero, but the ReLU is in its negative region and blocks it: \(w_2, b_2\) learn nothing from this sample. If that happens for every sample, the neuron is completely "dead". One update step with \(\eta = 0.02\) gives \(\hat{y} = 1.216\) and \(L \approx 0.047\). But with \(\eta = 0.05\), \(w_1\) becomes −0.1 and \(a_1 = -0.5\): both neurons are switched off. A learning rate that is too large is a very common way to "kill" ReLU neurons.

### 3. Checking with numerical gradients

Hand-written backprop very easily gets a sign wrong. The standard check is to compare with the central difference \(\frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}\):

```
x, t = 2.0, 1.0
P = dict(w1=0.5, b1=0.0, w2=-1.0, b2=0.5, v1=2.0, v2=1.0, c=0.5)
backprop = dict(w1=12, b1=6, w2=0, b2=0, v1=3, v2=0, c=3)    # table above

def loss(P):
    h1, h2 = max(P["w1"] * x + P["b1"], 0), max(P["w2"] * x + P["b2"], 0)
    return (P["v1"] * h1 + P["v2"] * h2 + P["c"] - t) ** 2

eps = 1e-5
for k in P:
    plus, minus = {**P, k: P[k] + eps}, {**P, k: P[k] - eps}
    print(k, backprop[k], round((loss(plus) - loss(minus)) / (2 * eps), 6))
```

All seven parameters match. The numerical gradient is only unreliable right at the kink of the ReLU (\(a = 0\)); here \(a_1\) and \(a_2\) are both far from 0.

### 4. Why backprop is cheap

The numerical gradient needs 2 forward passes for **each** parameter: 92 for the 46-parameter network in Figure 4, and 200 million for a network with 100 million parameters. Backprop needs only **one forward pass and one backward pass** for the whole gradient, and the backward pass costs a few times a forward pass regardless of the number of parameters. The trick is to **reuse** intermediate gradients: \(\partial L / \partial \hat{y} = 3\) is computed once and then shared by \(v_1, v_2, c, h_1, h_2\). The price is memory, because every forward value must be stored. PyTorch and TensorFlow do exactly this automatically (autograd).

---

## VII. Choosing the loss, initializing weights and scaling inputs

### 1. The loss follows the task

Backprop gives us the gradients. Before putting everything together into a complete network in section VIII, three choices remain: the loss function, how to initialize the weights, and how to scale the inputs. Each common loss is the negative log-likelihood of an assumed distribution for the label:

| Task | Assumption about \(y\) | Output layer | Loss | Predicts |
| --- | --- | --- | --- | --- |
| Regression | Gaussian around \(\hat{y}\) | Linear | MSE \((y - \hat{y})^2\) | Conditional mean |
| Regression with many outliers | Laplace around \(\hat{y}\) | Linear | MAE \(\lvert y - \hat{y} \rvert\) | Conditional median |
| Binary classification | Bernoulli(\(p\)) | Sigmoid | BCE | Probability of class 1 |
| \(K\)-class classification | Categorical(\(p_1, \dots, p_K\)) | Softmax | Cross-entropy | Probability of each class |

Example with Gaussian noise: \(-\ln p(y \mid x) = \frac{(y - \hat{y})^2}{2\sigma^2} + \text{constant}\), and dropping the constant leaves MSE. The last column explains why MAE is more robust: if we only predict a constant for the coffee shop, the optimal constant under MSE (the mean) jumps from 59.2 to 66.4 glasses when the festival day is added, while under MAE (the median) it only moves from 59.5 to 61 glasses.

*See also:* Cross-entropy used as a metric (log loss), in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

### 2. Weight initialization: do not use zeros

Linear and logistic regression are fine with zero initialization because the loss is convex. MLPs are not. Trying it on the XOR network from section VIII:

- **All zeros:** \(\tanh(0) = 0\) and \(W_2 = 0\) make the gradients of \(W_1, W_2\) both zero. After 3000 steps, every prediction is still 0.5 and the loss stays at \(\ln 2 \approx 0.693\).
- **All 0.5:** the three hidden neurons compute the same value, receive the same gradient, and update identically forever. After 3000 steps, the three columns of \(W_1\) are still equal and the predictions are (0.001, 0.666, 0.666, 0.667): the network is only as strong as 1 neuron.

Random initialization **breaks the symmetry**. But the scale matters too. I pass data with standard deviation 1 through 10 ReLU layers of 256 neurons each:

| Standard deviation of \(W\) | Standard deviation of the signal at layer 10 |
| --- | --- |
| 0.01 | about \(3 \times 10^{-10}\): the signal vanishes |
| \(\sqrt{1/n}\) (simple Xavier) | 0.024: still shrinks with ReLU |
| \(\sqrt{2/n}\) (He) | 0.99: keeps its size |
| 0.1 | 2.97: the signal blows up |

- **Xavier (Glorot)** for tanh and sigmoid: variance \(\frac{2}{n_\text{in} + n_\text{out}}\), or the simple form \(\frac{1}{n_\text{in}}\).
- **He (Kaiming)** for ReLU: variance \(\frac{2}{n_\text{in}}\). The factor 2 compensates for ReLU cutting off about half of the signal.

Built-in framework layers already initialize this way. When you write it yourself, as in section VIII, you have to remember.

### 3. Input scaling

The lesson from section II.3 still holds for deep networks, with one more reason: with tanh or sigmoid, inputs in the hundreds saturate the neurons from the start. Subtract the mean and divide by the standard deviation for each column; compute those two numbers **on the training set only** and save them for validation, test and production. For the layers inside the network, the analogous techniques are BatchNorm and LayerNorm.

---

## VIII. Writing an MLP that learns XOR in numpy

Putting it all together: a 2-3-1 network (tanh hidden layer, sigmoid output layer), BCE loss, Xavier initialization, hand-written backprop, and gradient descent on all 4 samples. 13 parameters in total.

```
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)  # 4 samples x 2 features
y = np.array([[0], [1], [1], [0]], dtype=float)              # column (4, 1), not (4,)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def init(n_in, n_hidden, seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(1 / n_in), (n_in, n_hidden)),  # Xavier for tanh
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, 1)),
        "b2": np.zeros(1),
    }


def forward(p, X):
    h = np.tanh(X @ p["W1"] + p["b1"])      # hidden layer
    p_hat = sigmoid(h @ p["W2"] + p["b2"])  # output layer: probability of class 1
    return h, p_hat


def bce(p_hat, y, eps=1e-12):
    p_hat = np.clip(p_hat, eps, 1 - eps)    # avoid log(0)
    return -np.mean(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat))


def backward(p, X, y, h, p_hat):
    dz2 = (p_hat - y) / len(X)              # sigmoid + BCE: gradient w.r.t. the logit is p - y
    da1 = (dz2 @ p["W2"].T) * (1 - h**2)    # tanh derivative: 1 - tanh^2
    return {"W2": h.T @ dz2, "b2": dz2.sum(axis=0),
            "W1": X.T @ da1, "b1": da1.sum(axis=0)}


def train(n_hidden=3, seed=7, lr=1.0, epochs=3000, verbose=True):
    p = init(2, n_hidden, seed)
    for epoch in range(epochs + 1):
        h, p_hat = forward(p, X)                     # 1. predict
        if verbose and epoch % 500 == 0:
            print(f"epoch {epoch:4d}  loss {bce(p_hat, y):.4f}")  # 2. measure the error
        grads = backward(p, X, y, h, p_hat)          # 3. compute the gradient
        for k in p:
            p[k] -= lr * grads[k]                    # 4. adjust
    return p


p = train()
_, p_hat = forward(p, X)
print("probabilities:", p_hat.ravel().round(3))
print("predictions  :", (p_hat.ravel() > 0.5).astype(int))
```

Output:

```
epoch    0  loss 0.6915
epoch  500  loss 0.0069
epoch 1000  loss 0.0029
epoch 1500  loss 0.0018
epoch 2000  loss 0.0013
epoch 2500  loss 0.0011
epoch 3000  loss 0.0009
probabilities: [0.    0.999 0.999 0.001]
predictions  : [0 1 1 0]
```

The loss starts near \(\ln 2\) (a 50/50 guess) and drops to 0.0009. The network's decision region is the right panel of Figure 3: a curved boundary that no straight line can produce. The `backward` function is exactly the hand calculation table from section VI written in matrix form, and I checked it with numerical gradients: the largest difference over the 13 parameters is about \(7 \times 10^{-11}\).

**An experiment worth trying:** run `train` with 100 seeds and count how often the network gets all 4 samples right with a loss below 0.1:

| Hidden neurons | Successes / 100 seeds |
| --- | --- |
| 2 | 59 |
| 3 | 95 |
| 4 | 100 |

With 2 neurons, the network is in theory able to solve XOR (section IV used exactly 2 neurons), but gradient descent fails 41% of the time. For example, `train(n_hidden=2, seed=1)` gets stuck at predictions (0, 0.5, 1, 0.5) with a loss of 0.347. This is exactly what the universal approximation theorem does not promise: the loss surface of an MLP is no longer a bowl, and adding neurons often makes it easier to optimize.

---

## IX. Common mistakes and summary

### 1. Three common mistakes

**1.1. Labels with shape (n,) while predictions have shape (n, 1).** Numpy does not raise an error; it broadcasts: `p_hat - y.ravel()` with `p_hat` of shape (4, 1) gives a (4, 4) matrix. The loss is still a number, just the wrong number. Keep labels as a column and add `assert p_hat.shape == y.shape` before computing the loss.

**1.2. log(0) when the sigmoid saturates.** In float64, `sigmoid(40)` returns exactly 1.0, so `np.log(1 - p)` becomes `-inf`. Fix it by clipping the probability as the `bce` function does, or compute BCE directly from the logit with the stable formula \(\max(z, 0) - z y + \ln(1 + e^{-\lvert z \rvert})\). This is why frameworks have "with logits" losses such as `BCEWithLogitsLoss`.

**1.3. Scaling in the wrong place.** Computing the mean and standard deviation on the whole dataset before the train/test split leaks test-set information into training (data leakage), and the evaluation looks better than reality. Conversely, forgetting to scale at prediction time feeds the model inputs on a scale it has never seen. Neither raises an error; both quietly make the results wrong.

### 2. Summary

- Machine learning is the loop **predict → measure the error → adjust**.
- **Linear regression** uses MSE and has a closed-form solution, but only for medium-sized linear models. MSE is sensitive to outliers. Scaling the inputs makes GD much faster.
- **Logistic regression** = linear + sigmoid + BCE, with gradient \((p - y)\,x\); the boundary is still a straight line.
- **The perceptron** can learn AND but not XOR, because XOR is not linearly separable.
- **MLPs** use nonlinear hidden layers to transform the data until it becomes separable. A wide enough network can represent any continuous function on a bounded domain, but nobody promises that GD will find it.
- **Backpropagation** computes every gradient with the chain rule on the computational graph, at the cost of a few forward passes. If you write it yourself, check it with numerical gradients.
- Choose the loss from the distribution of the label; initialize weights randomly with Xavier or He.

The XOR network was allowed to memorize all 4 samples. With real data, a large enough network can also memorize the training set and still get new data wrong. That is the topic of the next post.

*See also:* Fighting overfitting and training deep networks faster and more stably, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)
