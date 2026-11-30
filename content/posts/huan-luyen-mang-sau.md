---
category: "dl"
date: { "vi": "30/11/2026", "en": "Nov 30, 2026" }
title: { "vi": "Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn", "en": "Training deep networks: fighting overfitting and converging faster" }
description: { "vi": "Overfitting qua một thí nghiệm khớp đa thức, cách chia train/validation/test, L1/L2, early stopping, dropout, data augmentation, RMSprop và Adam, lịch learning rate, BatchNorm, residual connection và checklist khi mô hình không chịu học.", "en": "Overfitting through a polynomial-fitting experiment, train/validation/test splits, L1/L2, early stopping, dropout, data augmentation, RMSprop and Adam, learning rate schedules, BatchNorm, residual connections and a checklist for when the model will not learn." }
tags: { "vi": ["Học sâu", "Regularization", "Optimizer", "Overfitting"], "en": ["Deep learning", "Regularization", "Optimizer", "Overfitting"] }
views: 2
---

## Tổng quan

Viết xong một mạng nơ-ron mới là một nửa công việc. Nửa còn lại là làm cho nó **học đúng thứ cần học** và **học xong trong thời gian hợp lý**:

- Mô hình càng lớn càng dễ **học vẹt**: nhớ cả nhiễu, gặp dữ liệu mới thì đoán sai.
- Mạng càng sâu thì gradient càng dễ yếu dần hoặc dao động, khiến huấn luyện **chậm hoặc không hội tụ**.

Bài này đi qua bộ công cụ chuẩn cho cả hai vấn đề. Mọi con số đều do mình tự chạy bằng numpy trên một bộ dữ liệu nhỏ tự tạo; code đầy đủ nằm ở phần VIII.

*Xem thêm:* Bài trước của chuỗi, trong bài [Từ hồi quy đến mạng nơ-ron nhiều lớp](#post-hoi-quy-den-mlp)

---

## I. Khi mô hình học vẹt

### 1. Ba đa thức trên cùng dữ liệu

Mình tạo dữ liệu từ một quy luật mà mô hình không được biết trước:

$$
y = 3x^3 - 2x + \varepsilon, \qquad x \sim \text{Uniform}(-1, 1), \qquad \varepsilon \sim \mathcal{N}(0,\ 0.25^2)
$$

Lấy **20 điểm** để huấn luyện, **200 điểm** khác để kiểm tra, rồi khớp ba đa thức bậc 1, 3 và 15 bằng bình phương tối thiểu và đo MSE trên cả hai tập.

![Ba đa thức bậc 1, 3, 15 khớp trên cùng 20 điểm](assets/img/posts/huan-luyen-mang-sau/fit-degrees.svg "Hình 1. Cùng 20 điểm huấn luyện: bậc 1 quá cứng, bậc 3 vừa đủ, bậc 15 uốn theo từng điểm nhiễu")

| Mô hình | Số tham số | MSE train | MSE validation | \(\max \lvert w \rvert\) | Chẩn đoán |
| --- | --- | --- | --- | --- | --- |
| Bậc 1 | 2 | 0.256 | 0.278 | 0.05 | Underfit |
| Bậc 3 | 4 | 0.034 | 0.064 | 2.69 | Vừa đủ |
| Bậc 15 | 16 | 0.023 | 0.950 | 13551 | Overfit |

- **Bậc 1** sai nhiều trên cả hai tập: đường thẳng không uốn theo hình chữ S được. Đây là **underfitting**.
- **Bậc 3** có MSE validation 0.064, sát mức nhiễu \(0.25^2 = 0.0625\), mức mà không mô hình nào vượt qua được. Hệ số học được \((-0.12,\ -1.79,\ 0.25,\ 2.69)\) khá gần hệ số thật \((0,\ -2,\ 0,\ 3)\).
- **Bậc 15** có MSE train thấp nhất nhưng MSE validation gấp gần 15 lần bậc 3. Để đi sát từng điểm nhiễu, nó cần hệ số tới hàng chục nghìn, và giữa các điểm thì đường cong vọt lên vọt xuống. Đây là **overfitting**.

Dấu hiệu nhận biết luôn là **khoảng cách** giữa train và validation. Sai số train thấp chưa nói lên điều gì.

*Xem thêm:* Underfitting, overfitting và đánh giá trên nhiều lần chia, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

### 2. Capacity, bias và variance

Độ "linh hoạt" của họ hàm mà mô hình có thể học, gọi là **capacity**, quyết định nó rơi vào đầu nào: quá ít linh hoạt thì underfit, quá nhiều so với lượng dữ liệu thì overfit. Sai số kỳ vọng trên một điểm mới tách được thành ba phần:

$$
\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\text{Var}\big[\hat{f}(x)\big]}_{\text{variance}} + \sigma^2
$$

**Bias** là mức lệch trung bình khỏi quy luật thật; **variance** là mức dự đoán thay đổi khi đổi bộ dữ liệu huấn luyện; \(\sigma^2 = 0.0625\) là nhiễu không thể giảm. Để thấy bằng số, mình lặp lại thí nghiệm **2000 lần**, mỗi lần rút 20 điểm mới, và ghi dự đoán tại \(x = 0.5\) (giá trị thật −0.625):

| Mô hình | Trung vị dự đoán | 50% dự đoán ở giữa | 90% dự đoán ở giữa |
| --- | --- | --- | --- |
| Bậc 1 | −0.129 | [−0.243, −0.010] | [−0.418, 0.169] |
| Bậc 3 | −0.625 | [−0.692, −0.557] | [−0.803, −0.442] |
| Bậc 15 | −0.618 | [−0.984, −0.240] | [−14.4, 15.4] |

Bậc 1 ổn định nhưng **lệch hẳn**: bias lớn. Bậc 15 trung vị gần đúng nhưng **dao động dữ dội**: variance lớn. Bậc 3 vừa trúng vừa ổn định. Các kỹ thuật ở nửa đầu bài này, gọi chung là **regularization**, đều nhằm giảm variance mà không tăng bias quá nhiều. Mạng nơ-ron hiện đại gần như luôn có capacity rất lớn so với dữ liệu, nên đây là việc thường ngày.

---

## II. Chia dữ liệu: train, validation và test

Mọi chẩn đoán ở phần I đều dựa vào một tập dữ liệu mà mô hình không được học. Cách chia và dùng các tập này quyết định con số đánh giá có đáng tin hay không.

### 1. Vai trò của từng tập

| Tập | Dùng để | Tỷ lệ thường gặp |
| --- | --- | --- |
| Train | Cập nhật trọng số bằng gradient | 60–80% |
| Validation | Chọn siêu tham số, so sánh cấu hình, quyết định khi nào dừng | 10–20% |
| Test | Báo cáo con số cuối cùng, chỉ mở một lần | 10–20% |

Với vài nghìn mẫu, 70/15/15 là điểm khởi đầu hợp lý (hoặc dùng k-fold). Với hàng triệu mẫu, vài chục nghìn mẫu cho mỗi tập đánh giá là đủ, nên 98/1/1 cũng bình thường. Hai nguyên tắc: chia theo **đơn vị độc lập** (mọi ảnh của một bệnh nhân nằm cùng một tập, dữ liệu thời gian thì tương lai dành cho đánh giá), và mọi **thống kê tiền xử lý** chỉ tính trên train.

### 2. Rò rỉ khi chọn mô hình trên tập test

Thử 30 cấu hình rồi báo cáo cấu hình có điểm test cao nhất thì con số sẽ **lạc quan một cách có hệ thống**. Mình mô phỏng: 30 cấu hình có độ chính xác thật **đều là 80%**, tập test 300 mẫu. Lặp lại 10.000 lần, cấu hình "tốt nhất" trên test có điểm trung bình **84.6%**, 90% số lần nằm trong 83.0–86.3%. Không cấu hình nào thật sự hơn 80%; việc chọn cái cao nhất chỉ nhặt phần may mắn vào kết quả.

Cách đúng: chọn trên validation, đánh giá **một lần** trên test. Nếu sau đó bạn sửa mô hình vì điểm test chưa đẹp, tập test đã thành validation thứ hai.

*Xem thêm:* K-fold, stratified và group k-fold, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## III. Phạt trọng số lớn: L2 và L1

### 1. L2 (weight decay)

Mô hình học vẹt ở phần I có hệ số tới 13551: trọng số lớn cho phép hàm đổi giá trị rất nhanh giữa hai điểm gần nhau. L2 **cộng thêm một khoản phạt theo độ lớn trọng số**:

$$
J(w) = L(w) + \lambda \lVert w \rVert_2^2 = L(w) + \lambda \sum_{j} w_j^2
$$

Khoản phạt góp thêm \(2\lambda w\) vào gradient, nên bước cập nhật thành:

$$
w \leftarrow (1 - 2\eta\lambda)\, w - \eta \nabla L(w)
$$

Mỗi bước, trọng số bị **nhân với một số nhỏ hơn 1** trước khi đi theo gradient của dữ liệu. Với \(\eta = 0.1,\ \lambda = 0.01\), hệ số đó là 0.998; một trọng số không được dữ liệu "cần đến" sau 1000 bước chỉ còn \(0.998^{1000} \approx 0.135\) lần ban đầu. Vì vậy L2 còn gọi là **weight decay**.

Với Adam, cộng \(2\lambda w\) vào gradient không còn tương đương weight decay vì gradient bị chia cho \(\sqrt{\hat{v}}\). AdamW tách bước thu nhỏ trọng số ra riêng, nên thực tế người ta dùng AdamW.

*Xem thêm:* Công thức Adam và AdamW, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 2. L2 trên đa thức bậc 15

Giữ đa thức bậc 15 và 20 điểm, chỉ tăng dần \(\lambda\) (MSE cộng phạt L2 có nghiệm dạng đóng, code ở phần VIII):

| \(\lambda\) | MSE train | MSE validation | Khoảng cách | \(\lVert w \rVert_2\) |
| --- | --- | --- | --- | --- |
| 0 | 0.023 | 0.950 | 0.927 | 20128.78 |
| \(10^{-5}\) | 0.028 | 0.068 | 0.040 | 7.28 |
| \(10^{-4}\) | 0.029 | 0.068 | 0.039 | 4.39 |
| \(10^{-3}\) | 0.033 | **0.067** | 0.034 | 2.67 |
| \(10^{-2}\) | 0.050 | 0.089 | 0.040 | 1.34 |
| \(10^{-1}\) | 0.095 | 0.148 | 0.053 | 0.65 |
| 1 | 0.195 | 0.240 | 0.044 | 0.16 |

- Chỉ một chút phạt (\(\lambda = 10^{-5}\)) đã kéo độ lớn trọng số từ hơn 20 nghìn xuống 7, MSE validation từ 0.950 xuống 0.068, khoảng cách train–validation từ 0.927 xuống 0.040.
- MSE train **tăng nhẹ**: mô hình không còn được phép đi sát từng điểm nhiễu.
- Phạt quá tay (\(\lambda = 1\)) thì cả hai cùng tăng: underfit trở lại.

Với \(\lambda = 10^{-3}\), đa thức 16 tham số đạt MSE validation 0.067, ngang bậc 3. Đây là cách làm quen thuộc với mạng nơ-ron: thay vì tìm kích thước "vừa khít", ta **dùng mô hình lớn rồi kiềm chế bằng regularization**.

### 3. L1 và tính thưa

$$
J(w) = L(w) + \lambda \sum_{j} \lvert w_j \rvert
$$

Gradient của \(\lvert w \rvert\) là \(\pm 1\), nên L1 đẩy mọi trọng số về 0 với **cùng một lực**, kể cả khi trọng số đã rất nhỏ. Nhiều trọng số vì thế dừng ở **đúng 0**. Lực kéo của L2 là \(2\lambda w\), yếu dần khi \(w\) nhỏ, nên trọng số chỉ tiến về gần 0.

Trên cùng ví dụ với \(\lambda = 10^{-3}\) (L1 giải bằng ISTA, tức gradient kèm bước cắt về 0):

| Phạt | Hệ số bằng đúng 0 (trên 16) | MSE train | MSE validation |
| --- | --- | --- | --- |
| L2 | 0 | 0.033 | 0.067 |
| L1 | 11 | 0.032 | 0.065 |

L1 giữ lại hệ số tự do, \(x\) và \(x^3\) (đúng hai số hạng của quy luật thật, giá trị −1.75 và 2.65) cùng hai hệ số bậc cao nhỏ, loại hẳn 11 hệ số còn lại. L1 vì vậy vừa là regularization vừa là **chọn đặc trưng tự động**.

| Tiêu chí | L2 (Ridge, weight decay) | L1 (Lasso) |
| --- | --- | --- |
| Khoản phạt | \(\lambda \sum_j w_j^2\) | \(\lambda \sum_j \lvert w_j \rvert\) |
| Tác dụng | Kéo mọi trọng số về gần 0 theo tỷ lệ, hiếm khi bằng 0 hẳn | Ép nhiều trọng số bằng 0 tuyệt đối, tạo mô hình thưa |
| Dùng khi | Mặc định cho mạng nơ-ron | Muốn mô hình thưa, dễ giải thích |

Elastic Net cộng cả hai khoản phạt. Dưới góc nhìn xác suất, L2 ứng với giả định trọng số có phân phối chuẩn quanh 0, L1 ứng với phân phối Laplace: cả hai đều nói với mô hình rằng "lời giải đơn giản thường đúng hơn".

---

## IV. Dừng sớm, nhiều mô hình và tắt bớt nơ-ron

### 1. Early stopping

Để thấy overfitting diễn ra **theo thời gian**, mình huấn luyện bằng numpy một mạng hai lớp ẩn, mỗi lớp 64 nơ-ron tanh (khoảng 4.400 tham số), Adam với \(\eta = 0.01\), trên đúng 20 điểm ở phần I.

![Đường loss train và validation với điểm dừng sớm](assets/img/posts/huan-luyen-mang-sau/early-stopping.svg "Hình 2. Validation loss thấp nhất ở bước 670 rồi tăng dần, trong khi train loss tiếp tục giảm về gần 0")

Validation loss thấp nhất là **0.067 ở bước 670** (train 0.034). Từ khoảng bước 2500, train loss tiếp tục lao xuống còn validation tăng lên; đến bước 6000, train chỉ còn 0.0006 nhưng validation là 0.218, gấp hơn 3 lần lúc tốt nhất.

Early stopping khai thác đúng hình dạng này:

1. Sau mỗi epoch, đo validation loss.
2. Mỗi khi đạt mức thấp mới, **lưu lại trọng số**.
3. Nếu sau một số bước (**patience**) không có mức thấp mới, dừng và **khôi phục** trọng số đã lưu.

Với patience = 500 bước, quá trình dừng ở bước 1170 và dùng trọng số ở bước 670: tiết kiệm 80% thời gian và tránh toàn bộ đoạn overfitting. Bắt đầu từ trọng số nhỏ, dừng sớm nghĩa là trọng số chưa kịp phình to, nên tác dụng gần giống L2. Chỉ cần nhớ: patience quá ngắn dễ dừng nhầm vì validation loss có nhiễu.

### 2. Ensemble

Huấn luyện vài mô hình độc lập (khởi tạo khác nhau, hoặc tập con dữ liệu khác nhau như bagging) rồi lấy trung bình dự đoán. Lỗi ngẫu nhiên của từng mô hình triệt tiêu bớt, tức **variance giảm** còn bias gần như giữ nguyên. Cái giá là chi phí huấn luyện và dự đoán nhân lên nhiều lần.

*Xem thêm:* Bagging, Random Forest và Boosting, trong bài [Từ một cây quyết định đến cả khu rừng: Decision Tree, Ensemble và SHAP](#post-ensemble-shap)

### 3. Dropout

Ở mỗi bước huấn luyện, mỗi nơ-ron trong lớp có dropout bị **tắt với xác suất \(p\)** (đầu ra bằng 0). Bước sau tung đồng xu lại, nên mạng bị "đục lỗ" mỗi lần một kiểu.

![Dropout khi huấn luyện và khi dự đoán](assets/img/posts/huan-luyen-mang-sau/dropout.svg "Hình 3. Khi huấn luyện, mỗi bước tắt ngẫu nhiên một phần nơ-ron và phóng to phần còn lại; khi dự đoán, mọi nơ-ron đều bật")

**Inverted dropout.** Tắt một nửa số nơ-ron thì tín hiệu sang lớp sau chỉ còn khoảng một nửa, nhưng khi dự đoán mọi nơ-ron đều bật. Để hai chế độ khớp nhau, ta phóng to các nơ-ron còn sống ngay lúc huấn luyện:

$$
\tilde{a}_i = \frac{m_i \, a_i}{1 - p}, \qquad m_i \sim \text{Bernoulli}(1 - p)
$$

Khi đó \(\mathbb{E}[\tilde{a}_i] = a_i\), và lúc dự đoán dùng nguyên \(a_i\). Ví dụ với \(p = 0.5\), \(a = (0.8,\ 1.5,\ 0.3,\ 2.0)\): mặt nạ \(m = (1, 1, 0, 1)\) cho \((1.6,\ 3.0,\ 0,\ 4.0)\); trung bình qua 100.000 mặt nạ ngẫu nhiên là \((0.798,\ 1.503,\ 0.299,\ 1.996)\), khớp với \(a\).

**Vì sao hiệu quả?**

- **Không nơ-ron nào được ỷ lại.** "Đồng đội" có thể vắng bất cứ lúc nào, nên mỗi nơ-ron phải tự học một đặc trưng có ích thay vì phối hợp với vài nơ-ron khác để ghi nhớ một mẫu cụ thể.
- **Ensemble giá rẻ.** Một lớp \(n\) nơ-ron có \(2^n\) cách tắt, mỗi cách là một mạng con. Vì vậy có thể xem dropout như một ensemble khổng lồ của các mạng con, nhưng chỉ tốn chi phí huấn luyện một mạng.

**Chỉ bật khi huấn luyện.** Trong PyTorch, `model.train()` bật dropout, `model.eval()` tắt nó. Tỷ lệ \(p\) thường là 0.1–0.5; không đặt dropout ngay trên lớp đầu ra.

---

## V. Data augmentation

Thuốc chữa overfitting tốt nhất là **thêm dữ liệu**. Khi không thu thập thêm được, ta tạo biến thể ngẫu nhiên của mẫu sẵn có mỗi lần nó được lấy ra huấn luyện, với điều kiện biến thể **giữ nguyên nhãn**.

| Loại dữ liệu | Nhóm biến đổi | Ví dụ |
| --- | --- | --- |
| Ảnh | Hình học | Lật ngang, xoay nhẹ, cắt ngẫu nhiên, dịch, co giãn |
| Ảnh | Màu sắc, nhiễu | Đổi độ sáng và độ tương phản, thêm nhiễu, làm mờ, che một ô ngẫu nhiên (cutout) |
| Ảnh | Trộn mẫu | Mixup, CutMix: trộn hai ảnh và trộn nhãn theo cùng tỷ lệ |
| Văn bản | Thay và viết lại | Từ đồng nghĩa, chèn hoặc xóa vài từ, dịch sang ngôn ngữ khác rồi dịch ngược |
| Âm thanh | Tín hiệu và phổ | Thêm tiếng ồn, đổi tốc độ và cao độ, che một dải tần hoặc đoạn thời gian trên spectrogram |

**Cảnh báo: biến đổi làm đổi nhãn.** Luôn hỏi: "chuyên gia nhìn mẫu đã biến đổi có còn gán đúng nhãn cũ không?"

- Chữ viết tay: xoay 180° biến 6 thành 9, lật ngang biến "b" thành "d".
- Văn bản cảm xúc: thay từng chữ trong "không tệ" bằng từ đồng nghĩa có thể đảo nghĩa câu.
- Phát hiện vật thể: lật hoặc cắt ảnh thì khung bao phải biến đổi theo.

Augmentation **chỉ áp dụng cho tập train**; validation và test giữ nguyên để đo đúng trên dữ liệu thật.

---

## VI. Tối ưu nhanh hơn

Các phần trên xử lý vấn đề thứ nhất trong phần Tổng quan: học vẹt. Từ đây, bài chuyển sang vấn đề thứ hai: huấn luyện chậm hoặc không hội tụ.

### 1. Vấn đề: thung lũng hẹp và dài

Mặt mất mát của mạng nơ-ron thường dốc theo một số hướng và thoải theo hướng khác. Hàm hai biến đơn giản nhất có tính chất này:

$$
L(w_1, w_2) = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right)
$$

Theo \(w_2\), độ cong lớn gấp 100 lần. Gradient descent phải chọn \(\eta < 2/100\) để không phân kỳ theo \(w_2\), nhưng khi đó theo \(w_1\) mỗi bước chỉ rút ngắn khoảng cách tới đáy chưa đến 2%. SGD nhảy qua lại giữa hai vách và bò rất chậm dọc lòng thung lũng.

![Quỹ đạo SGD, Momentum và Adam trên hàm hình elip](assets/img/posts/huan-luyen-mang-sau/optimizers.svg "Hình 4. Sau 60 bước, SGD vẫn còn xa đáy; Momentum và Adam đã đến gần cực tiểu")

Mình chạy bốn thuật toán từ \((-4.5,\ 0.6)\), mỗi thuật toán dùng learning rate tốt nhất tìm được trên một lưới giá trị:

| Thuật toán | Learning rate | Số bước đến khi \(L < 0.001\) |
| --- | --- | --- |
| SGD | 0.018 | 254 |
| Momentum (\(\beta = 0.9\)) | 0.0055 | 93 |
| RMSprop (\(\rho = 0.9\)) | 0.008 | 594 |
| Adam (mặc định) | 0.12 | 93 |

### 2. Momentum: thêm quán tính

Hình dung một quả bóng lăn thay vì một người bước từng bước. Quả bóng **cộng dồn vận tốc** từ các gradient gần đây: theo \(w_2\) gradient đổi dấu liên tục nên **triệt tiêu nhau**, theo \(w_1\) gradient luôn cùng chiều nên **tăng tốc**. Với \(\beta = 0.9\), trên đoạn dốc đều bước đi dài gấp khoảng 10 lần SGD cùng \(\eta\). Quán tính còn giúp vượt vùng bằng phẳng và hố nông. Biến thể **Nesterov** tính gradient tại vị trí "sắp tới" để phanh sớm hơn.

*Xem thêm:* Công thức Momentum, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 3. RMSprop: mỗi tham số một bước đi riêng

RMSprop **chia bước của từng tham số cho độ lớn gần đây của gradient chính tham số đó**:

$$
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2
$$

$$
w_t = w_{t-1} - \eta\, \frac{g_t}{\sqrt{s_t} + \epsilon}
$$

\(g_t^2\) tính theo **từng phần tử**, nên mỗi tham số có \(s_t\) riêng; \(\rho\) thường là 0.9, \(\epsilon \approx 10^{-8}\) để tránh chia cho 0. Tham số có gradient lớn (\(w_2\)) bị chia cho số lớn nên bước ngắn lại; tham số có gradient nhỏ (\(w_1\)) được bước dài ra. Mọi tham số bước với cỡ xấp xỉ \(\eta\), rất có ích khi các tham số có thang đo khác nhau hoặc gradient đổi độ lớn theo thời gian, như trong RNN.

Điều đó cũng giải thích con số 594: vì bước luôn cỡ \(\eta\), RMSprop với \(\eta\) cố định **không chậm lại được khi gần đáy** mà cứ nhảy quanh cực tiểu. Muốn xuống tới \(L < 0.001\) phải chọn \(\eta\) nhỏ, và khi đó đoạn đầu lại chậm. Vì vậy RMSprop gần như luôn đi kèm lịch giảm learning rate.

### 4. Adam = Momentum + RMSprop

Adam giữ **trung bình động của gradient** như Momentum và **trung bình động của bình phương gradient** như RMSprop, kèm hiệu chỉnh vì cả hai bắt đầu từ 0. Trên Hình 4, Adam chỉ lượn nhẹ theo \(w_2\) và tiến đều về đáy. Khác RMSprop, nó đậu được ở đáy: \(\hat{v}\) có trí nhớ dài (\(\beta_2 = 0.999\)) nên vẫn "nhớ" các gradient lớn lúc đầu, gradient nhỏ dần thì bước cũng nhỏ dần. Mình thử RMSprop với cùng \(\eta = 0.12\): nó kẹt ở \(L \approx 0.18\), nhảy qua lại quanh đáy mãi.

*Xem thêm:* Công thức Adam và hiệu chỉnh độ lệch, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

| Thuật toán | Ý tưởng | Khi nào dùng |
| --- | --- | --- |
| SGD + Momentum | Thêm quán tính | CNN cho ảnh, khi có thời gian dò learning rate và lịch giảm |
| RMSprop | Bước riêng cho từng tham số | Từng phổ biến cho RNN và học tăng cường |
| Adam / AdamW | Momentum + RMSprop | Mặc định khi bắt đầu; gần như bắt buộc với Transformer |

Lời khuyên: bắt đầu bằng AdamW với \(\eta = 10^{-3}\), có mô hình chạy ổn rồi mới thử SGD + Momentum nếu cần ép thêm độ chính xác.

### 5. Lịch learning rate

Đầu quá trình ta muốn bước dài để đi nhanh, gần đáy muốn bước ngắn để không nhảy qua lại. Ký hiệu \(\eta_0\) là learning rate ban đầu, \(t\) là epoch hiện tại, \(T\) là tổng số epoch.

**5.1. Step decay**

$$
\eta_t = \eta_0 \cdot \gamma^{\,k(t)}
$$

với \(\gamma = 0.1\) và \(k(t)\) là số mốc đã qua. Trên Hình 5, hai mốc là epoch 40 và 70, nên \(\eta\) đi 0.1 → 0.01 → 0.001. Đồ thị loss thường tụt một bậc ngay sau mỗi mốc.

**5.2. Cosine annealing**

$$
\eta_t = \eta_{\min} + \tfrac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T}\right)
$$

Ở \(t = T/2\), \(\eta\) bằng trung bình hai đầu: với \(\eta_{\max} = 0.1,\ \eta_{\min} = 0\) thì \(\eta_{50} = 0.05\). Không có mốc nào phải chọn tay, nên cosine là mặc định phổ biến hiện nay.

**5.3. Warmup**

$$
\eta_t = \eta_{\max} \cdot \frac{t + 1}{W}, \qquad t < W
$$

Trong \(W\) epoch đầu, \(\eta\) tăng tuyến tính lên \(\eta_{\max}\) rồi mới giảm theo cosine hoặc step. Lúc mới khởi tạo, trọng số còn ngẫu nhiên và trung bình động của Adam chưa ổn định, một bước quá mạnh có thể đẩy mô hình vào vùng tệ. Warmup gần như bắt buộc với Transformer.

![Ba lịch learning rate](assets/img/posts/huan-luyen-mang-sau/lr-schedules.svg "Hình 5. Step decay giảm theo bậc, cosine giảm mượt, warmup tăng dần trong 5 epoch đầu rồi mới giảm")

Ngoài ra còn kiểu **giảm khi chững lại** (reduce on plateau): chia \(\eta\) cho 10 khi validation loss không cải thiện sau một số epoch.

---

## VII. Batch Normalization và kết nối tắt

Optimizer và lịch learning rate giúp đi nhanh hơn trên một mặt loss cho trước. Hai kỹ thuật trong phần này thay đổi chính cấu trúc mạng, để mạng rất sâu vẫn huấn luyện được.

### 1. Batch Normalization

Mỗi lần các lớp phía trước được cập nhật, phân phối đầu ra của chúng xê dịch, nên các lớp phía sau liên tục phải thích nghi lại với đầu vào mới. **BatchNorm** chuẩn hóa đầu ra lớp ẩn, cho từng nơ-ron, theo thống kê của mini-batch:

$$
\mu_B = \frac{1}{m}\sum_{i=1}^{m} z_i, \qquad \sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m} (z_i - \mu_B)^2
$$

$$
\hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma\, \hat{z}_i + \beta
$$

\(\gamma, \beta\) là tham số học được, cho phép mạng tự chọn lại thang đo, thậm chí "hoàn tác" phép chuẩn hóa nếu cần.

**Ví dụ:** batch \(z = (2,\ 4,\ 6,\ 12)\) cho \(\mu_B = 6\), \(\sigma_B^2 = 14\), \(\sigma_B \approx 3.742\), nên \(\hat{z} \approx (-1.069,\ -0.535,\ 0,\ 1.604)\). Với \(\gamma = 2,\ \beta = 0.5\): \(y \approx (-1.638,\ -0.569,\ 0.5,\ 3.707)\).

**Train và eval khác nhau.** Khi huấn luyện, BatchNorm dùng thống kê của batch hiện tại và cập nhật một **trung bình chạy**. Khi dự đoán (có thể chỉ một mẫu), nó dùng trung bình chạy đã lưu. Quên chuyển sang eval nghĩa là dự đoán của một mẫu phụ thuộc vào các mẫu khác trong batch.

BatchNorm cho phép learning rate lớn hơn, ít nhạy với khởi tạo, hội tụ nhanh hơn và có chút tác dụng regularization. Nó kém ổn định khi batch rất nhỏ; Transformer vì vậy dùng **LayerNorm**, chuẩn hóa theo đặc trưng của từng mẫu.

### 2. Residual connection

Về lý thuyết, mạng sâu hơn không thể tệ hơn mạng nông: các lớp thừa chỉ cần học hàm "giữ nguyên". Thực tế, chồng quá nhiều lớp thì **cả sai số train** cũng tăng. Đây là vấn đề tối ưu chứ không phải overfitting: học hàm đồng nhất qua nhiều lớp phi tuyến rất khó, và gradient yếu dần khi đi ngược qua nhiều lớp.

ResNet (2015) thêm một **đường tắt** cộng thẳng đầu vào vào đầu ra của khối:

$$
y = x + F(x)
$$

- **Dễ học "không làm gì":** chỉ cần đẩy \(F(x)\) về 0, việc weight decay vốn khuyến khích. Khối chỉ phải học **phần chênh lệch**.
- **Đường cao tốc cho gradient:** \(\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}\). Số hạng \(I\) bảo đảm gradient luôn có đường đi thẳng về lớp trước mà không bị nhân qua hàng chục ma trận trọng số.

Nhờ vậy mạng hàng trăm lớp trở nên huấn luyện được. Mỗi khối attention và feed-forward trong Transformer đều được bọc bằng một kết nối tắt kèm LayerNorm.

*Xem thêm:* Kết nối tắt trong từng khối Transformer, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

---

## VIII. Thử tay: overfitting và L2 bằng numpy

Đoạn code tái tạo phần I, phần III.2 và quy trình chọn mô hình đúng ở phần II: chọn \(\lambda\) bằng validation, mở tập test đúng một lần.

```
import numpy as np

rng = np.random.default_rng(6)
f = lambda x: 3 * x**3 - 2 * x            # quy luật thật, mô hình không được biết

def make_data(n):
    x = rng.uniform(-1, 1, n)
    return x, f(x) + rng.normal(0, 0.25, n)   # cộng nhiễu

x_tr, y_tr = make_data(20)    # 20 điểm để học
x_va, y_va = make_data(200)   # 200 điểm để chọn mô hình
x_te, y_te = make_data(200)   # 200 điểm, chỉ mở ra một lần ở cuối

def features(x, degree):
    return np.vander(x, degree + 1, increasing=True)   # cột 1, x, x^2, ..., x^d

def fit(x, y, degree, lam=0.0):
    # cực tiểu (1/n)*||Xw - y||^2 + lam*||w||^2
    X, n = features(x, degree), len(y)
    if lam == 0:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    return np.linalg.solve(X.T @ X / n + lam * np.eye(degree + 1), X.T @ y / n)

def mse(w, x, y, degree):
    return np.mean((features(x, degree) @ w - y) ** 2)

print("1) Đổi bậc đa thức, không regularization")
for d in [1, 3, 15]:
    w = fit(x_tr, y_tr, d)
    print(f"  bậc {d:2d}: train {mse(w, x_tr, y_tr, d):.3f}"
          f"  val {mse(w, x_va, y_va, d):7.3f}  max|w| {np.abs(w).max():9.2f}")

print("2) Bậc 15, tăng dần hệ số L2")
results = []
for lam in [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]:
    w = fit(x_tr, y_tr, 15, lam)
    tr, va = mse(w, x_tr, y_tr, 15), mse(w, x_va, y_va, 15)
    results.append((va, lam, w))
    print(f"  lam {lam:<6g}: train {tr:.3f}  val {va:.3f}"
          f"  khoảng cách {va - tr:.3f}  ||w|| {np.linalg.norm(w):8.2f}")

va, lam, w = min(results, key=lambda r: r[0])   # chọn bằng validation
print(f"3) Chọn lam = {lam:g} theo validation; test MSE = {mse(w, x_te, y_te, 15):.3f}")
```

Kết quả:

```
1) Đổi bậc đa thức, không regularization
  bậc  1: train 0.256  val   0.278  max|w|      0.05
  bậc  3: train 0.034  val   0.064  max|w|      2.69
  bậc 15: train 0.023  val   0.950  max|w|  13551.24
2) Bậc 15, tăng dần hệ số L2
  lam 0     : train 0.023  val 0.950  khoảng cách 0.927  ||w|| 20128.78
  lam 1e-05 : train 0.028  val 0.068  khoảng cách 0.040  ||w||     7.28
  lam 0.0001: train 0.029  val 0.068  khoảng cách 0.039  ||w||     4.39
  lam 0.001 : train 0.033  val 0.067  khoảng cách 0.034  ||w||     2.67
  lam 0.01  : train 0.050  val 0.089  khoảng cách 0.040  ||w||     1.34
  lam 0.1   : train 0.095  val 0.148  khoảng cách 0.053  ||w||     0.65
  lam 1     : train 0.195  val 0.240  khoảng cách 0.044  ||w||     0.16
3) Chọn lam = 0.001 theo validation; test MSE = 0.065
```

- Để code ngắn, mình phạt cả hệ số tự do \(w_0\); thư viện thật thường không phạt bias.
- MSE test 0.065 rất gần MSE validation 0.067: dấu hiệu quy trình chọn mô hình không bị rò rỉ.
- Thử đổi seed: MSE validation của bậc 15 không regularization có lúc vài chục, có lúc hàng triệu, vì 20 điểm ngẫu nhiên thường không phủ hết hai đầu đoạn \([-1, 1]\). Đó chính là variance lớn. Có L2, các con số ổn định hơn nhiều.
- Nếu terminal Windows báo lỗi khi in tiếng Việt, đặt biến môi trường `PYTHONIOENCODING=utf-8`.

---

## IX. Khi mô hình không chịu học

Một mạng nơ-ron có lỗi thường không làm chương trình dừng lại; nó chỉ lặng lẽ học kém. Vì vậy cần gỡ lỗi theo thứ tự, từ đơn giản đến phức tạp.

### 1. Bắt đầu từ nhỏ: overfit thử 10 mẫu

1. Lấy khoảng **10 mẫu**, **tắt hết** dropout, weight decay và augmentation.
2. Huấn luyện vài trăm bước, kỳ vọng loss về **gần 0** và đúng 100% trên chính 10 mẫu đó.
3. Qua được mới tăng dần dữ liệu, rồi bật lại từng thành phần, mỗi lần một thứ.

Mạng đủ lớn phải học thuộc được 10 mẫu. Nếu không, lỗi gần như chắc chắn nằm ở **code** (nhãn lệch với đầu vào, quên cập nhật trọng số, loss sai định dạng), không phải do dữ liệu hay mô hình.

### 2. Bảng chẩn đoán

| Hiện tượng | Nguyên nhân thường gặp | Cách sửa |
| --- | --- | --- |
| Loss gần như không đổi | Learning rate quá nhỏ; quên bước cập nhật hoặc quên xóa gradient cũ; nhãn bị xáo lệch | Tăng \(\eta\) gấp 10; kiểm tra vòng lặp; overfit thử 10 mẫu |
| Loss nhảy lung tung hoặc NaN | Learning rate quá lớn; log của 0; dữ liệu có NaN hoặc giá trị cực lớn | Giảm \(\eta\) 10 lần; warmup hoặc gradient clipping; chuẩn hóa đầu vào |
| Cả hai đường loss cùng cao | Underfitting | Tăng kích thước mô hình hoặc số epoch, giảm mức phạt |
| Khoảng cách train–validation ngày càng doãng ra | Overfitting | Có thêm dữ liệu (thật hoặc augmentation), tăng weight decay hay dropout, dừng sớm |
| Tốt bất ngờ ngay epoch đầu | Rò rỉ: đặc trưng chứa thông tin nhãn, mẫu trùng giữa các tập | Kiểm tra từng đặc trưng; loại trùng trước khi chia |

Kiểm tra nhanh dữ liệu: in vài mẫu kèm nhãn để nhìn bằng mắt; xáo dữ liệu trước khi chia batch; thử thay đầu vào bằng số ngẫu nhiên, nếu loss không tệ đi thì mạng đang không dùng đến dữ liệu.

### 3. Ba lỗi hay gặp

**3.1. Chuẩn hóa trước khi chia dữ liệu**

Tính trung bình và độ lệch chuẩn trên toàn bộ dữ liệu rồi mới chia nghĩa là tập train đã "nhìn trộm" tập test. Với dữ liệu nhỏ hoặc trôi theo thời gian, con số đánh giá có thể đẹp hơn thực tế đáng kể. Chia trước, tính thống kê trên train sau.

**3.2. Quên chế độ eval**

Dropout và BatchNorm hoạt động khác nhau giữa lúc học và lúc dự đoán. Quên chuyển chế độ làm kết quả đánh giá dao động và thấp hơn thật, còn mô hình triển khai thì dự đoán phụ thuộc vào các mẫu khác trong batch.

**3.3. Chồng quá nhiều regularization**

Weight decay lớn, dropout cao, augmentation mạnh cùng lúc dễ gây underfit, rồi ta kết luận nhầm rằng kiến trúc yếu. Dòng \(\lambda = 1\) ở phần III.2 là ví dụ: MSE validation tăng từ 0.067 lên 0.240 chỉ vì phạt quá tay. Thêm từng kỹ thuật một và đo lại.

---

## Tóm tắt

- **Overfitting:** sai số train giảm còn sai số validation đứng lại rồi tăng, do variance lớn. Luôn giữ riêng tập validation, và chỉ mở tập test một lần.
- **Chống overfitting:** phạt trọng số (L2 cho mô hình mượt, L1 cho mô hình thưa), dừng ở epoch có validation tốt nhất, kết hợp nhiều mô hình, ngẫu nhiên bỏ bớt nơ-ron khi học, và mở rộng dữ liệu bằng các biến đổi không làm đổi nhãn.
- **Hội tụ nhanh hơn:** Momentum làm mượt hướng đi, RMSprop co giãn bước cho từng tham số theo độ lớn gradient của nó, Adam kết hợp hai ý tưởng; lịch learning rate để bước lớn khi mới bắt đầu và nhỏ dần khi gần đích.
- **Mạng rất sâu:** BatchNorm giữ phân phối các lớp ổn định, kết nối tắt mở đường cao tốc cho gradient.
- **Khi mô hình không học:** đơn giản hóa, overfit thử 10 mẫu, kiểm tra dữ liệu, rồi bật lại từng thành phần.

*Xem thêm:* Áp dụng tất cả cho một kiến trúc dành riêng cho ảnh, trong bài [CNN: dạy máy tính nhìn ảnh](#post-cnn)

<!-- EN -->

## Overview

Writing a new neural network is half the job. The other half is making it **learn the right thing** and **finish learning in a reasonable time**:

- The larger the model, the easier it **memorizes**: it learns the noise too, and then guesses wrong on new data.
- The deeper the network, the more easily gradients fade or oscillate, so training becomes **slow or fails to converge**.

This post walks through the standard toolkit for both problems. Every number comes from my own numpy runs on a small, self-made dataset; the full code is in Part VIII.

*See also:* The previous post in the series, in [From regression to multi-layer neural networks](#post-hoi-quy-den-mlp)

---

## I. When a model memorizes

### 1. Three polynomials on the same data

I generate data from a rule the model does not know in advance:

$$
y = 3x^3 - 2x + \varepsilon, \qquad x \sim \text{Uniform}(-1, 1), \qquad \varepsilon \sim \mathcal{N}(0,\ 0.25^2)
$$

I take **20 points** for training and **200 other points** for checking, then fit polynomials of degree 1, 3 and 15 by least squares and measure the MSE on both sets.

![Polynomials of degree 1, 3 and 15 fitted to the same 20 points](assets/img/posts/huan-luyen-mang-sau/fit-degrees.svg "Figure 1. Same 20 training points: degree 1 is too rigid, degree 3 is just right, degree 15 bends to follow every noisy point")

| Model | Parameters | Train MSE | Validation MSE | \(\max \lvert w \rvert\) | Diagnosis |
| --- | --- | --- | --- | --- | --- |
| Degree 1 | 2 | 0.256 | 0.278 | 0.05 | Underfit |
| Degree 3 | 4 | 0.034 | 0.064 | 2.69 | Just right |
| Degree 15 | 16 | 0.023 | 0.950 | 13,551 | Overfit |

- **Degree 1** makes large errors on both sets: a straight line cannot bend into the S shape. This is **underfitting**.
- **Degree 3** has a validation MSE of 0.064, close to the noise level \(0.25^2 = 0.0625\), which no model can beat. Its learned coefficients \((-0.12,\ -1.79,\ 0.25,\ 2.69)\) are fairly close to the true ones \((0,\ -2,\ 0,\ 3)\).
- **Degree 15** has the lowest train MSE, but its validation MSE is almost 15 times that of degree 3. To pass close to every noisy point, it needs coefficients in the tens of thousands, and between the points the curve shoots up and down. This is **overfitting**.

The telltale sign is always the **gap** between train and validation. A low train error on its own says nothing.

*See also:* Underfitting, overfitting and evaluating over many splits, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

### 2. Capacity, bias and variance

How "flexible" the family of functions a model can learn is, called its **capacity**, decides which end it falls into: too little flexibility and it underfits, too much relative to the amount of data and it overfits. The expected error at a new point splits into three parts:

$$
\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\text{Var}\big[\hat{f}(x)\big]}_{\text{variance}} + \sigma^2
$$

**Bias** is the average deviation from the true rule; **variance** is how much the prediction changes when the training set changes; \(\sigma^2 = 0.0625\) is the irreducible noise. To see it in numbers, I repeat the experiment **2,000 times**, each time drawing 20 new points, and record the prediction at \(x = 0.5\) (true value −0.625):

| Model | Median prediction | Middle 50% of predictions | Middle 90% of predictions |
| --- | --- | --- | --- |
| Degree 1 | −0.129 | [−0.243, −0.010] | [−0.418, 0.169] |
| Degree 3 | −0.625 | [−0.692, −0.557] | [−0.803, −0.442] |
| Degree 15 | −0.618 | [−0.984, −0.240] | [−14.4, 15.4] |

Degree 1 is stable but **clearly off**: high bias. Degree 15 has a median close to the truth but **swings wildly**: high variance. Degree 3 is both accurate and stable. The techniques in the first half of this post, together called **regularization**, all aim to reduce variance without raising bias too much. Modern neural networks almost always have very large capacity relative to their data, so this is everyday work.

---

## II. Splitting data: train, validation and test

Every diagnosis in Part I relies on a dataset the model did not learn from. How you split and use these sets decides whether the evaluation numbers can be trusted.

### 1. The role of each set

| Set | Used to | Typical share |
| --- | --- | --- |
| Train | Update the weights with gradients | 60–80% |
| Validation | Choose hyperparameters, compare configurations, decide when to stop | 10–20% |
| Test | Report the final number, opened only once | 10–20% |

With a few thousand samples, 70/15/15 is a reasonable starting point (or use k-fold). With millions of samples, a few tens of thousands per evaluation set is enough, so 98/1/1 is also normal. Two principles: split by **independent unit** (all images of one patient go in the same set; for time data, keep the future for evaluation), and compute every **preprocessing statistic** on train only.

### 2. Leakage from choosing the model on the test set

If you try 30 configurations and report the one with the highest test score, the number will be **systematically optimistic**. I simulated this: 30 configurations whose true accuracy is **80% for all of them**, and a test set of 300 samples. Over 10,000 repetitions, the "best" configuration on test scored **84.6%** on average, and 90% of the time it fell within 83.0–86.3%. No configuration is truly better than 80%; picking the highest one just adds luck to the result.

The right way: choose on validation and evaluate **once** on test. If you then change the model because the test score is not good enough, the test set has become a second validation set.

*See also:* K-fold, stratified and group k-fold, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## III. Penalizing large weights: L2 and L1

### 1. L2 (weight decay)

The memorizing model in Part I had coefficients up to 13,551: large weights let a function change value very quickly between two nearby points. L2 **adds a penalty based on the size of the weights**:

$$
J(w) = L(w) + \lambda \lVert w \rVert_2^2 = L(w) + \lambda \sum_{j} w_j^2
$$

The penalty adds \(2\lambda w\) to the gradient, so the update step becomes:

$$
w \leftarrow (1 - 2\eta\lambda)\, w - \eta \nabla L(w)
$$

At each step, the weights are **multiplied by a number smaller than 1** before following the gradient of the data. With \(\eta = 0.1,\ \lambda = 0.01\), that factor is 0.998; a weight the data does not "need" shrinks to only \(0.998^{1000} \approx 0.135\) of its initial value after 1,000 steps. That is why L2 is also called **weight decay**.

With Adam, adding \(2\lambda w\) to the gradient is no longer equivalent to weight decay, because the gradient is divided by \(\sqrt{\hat{v}}\). AdamW applies the weight shrinking as a separate step, so in practice people use AdamW.

*See also:* The Adam and AdamW formulas, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 2. L2 on the degree-15 polynomial

Keep the degree-15 polynomial and the 20 points, and only increase \(\lambda\) step by step (MSE plus an L2 penalty has a closed-form solution; the code is in Part VIII):

| \(\lambda\) | Train MSE | Validation MSE | Gap | \(\lVert w \rVert_2\) |
| --- | --- | --- | --- | --- |
| 0 | 0.023 | 0.950 | 0.927 | 20,128.78 |
| \(10^{-5}\) | 0.028 | 0.068 | 0.040 | 7.28 |
| \(10^{-4}\) | 0.029 | 0.068 | 0.039 | 4.39 |
| \(10^{-3}\) | 0.033 | **0.067** | 0.034 | 2.67 |
| \(10^{-2}\) | 0.050 | 0.089 | 0.040 | 1.34 |
| \(10^{-1}\) | 0.095 | 0.148 | 0.053 | 0.65 |
| 1 | 0.195 | 0.240 | 0.044 | 0.16 |

- A tiny penalty (\(\lambda = 10^{-5}\)) already pulls the weight norm from over 20,000 down to 7, the validation MSE from 0.950 to 0.068, and the train–validation gap from 0.927 to 0.040.
- The train MSE **rises slightly**: the model is no longer allowed to pass close to every noisy point.
- With too much penalty (\(\lambda = 1\)), both rise: underfitting returns.

With \(\lambda = 10^{-3}\), the 16-parameter polynomial reaches a validation MSE of 0.067, on par with degree 3. This is the familiar approach for neural networks: instead of searching for a size that "fits exactly", we **use a large model and restrain it with regularization**.

### 3. L1 and sparsity

$$
J(w) = L(w) + \lambda \sum_{j} \lvert w_j \rvert
$$

The gradient of \(\lvert w \rvert\) is \(\pm 1\), so L1 pushes every weight toward 0 with **the same force**, even when the weight is already very small. Many weights therefore stop at **exactly 0**. The pull of L2 is \(2\lambda w\), which weakens as \(w\) gets small, so weights only get close to 0.

On the same example with \(\lambda = 10^{-3}\) (L1 solved with ISTA, i.e. a gradient step followed by shrinking toward 0):

| Penalty | Coefficients exactly 0 (out of 16) | Train MSE | Validation MSE |
| --- | --- | --- | --- |
| L2 | 0 | 0.033 | 0.067 |
| L1 | 11 | 0.032 | 0.065 |

L1 keeps the intercept, \(x\) and \(x^3\) (exactly the two terms of the true rule, with values −1.75 and 2.65) plus two small high-degree coefficients, and removes the other 11 entirely. So L1 is both regularization and **automatic feature selection**.

| Criterion | L2 (Ridge, weight decay) | L1 (Lasso) |
| --- | --- | --- |
| Penalty | \(\lambda \sum_j w_j^2\) | \(\lambda \sum_j \lvert w_j \rvert\) |
| Effect | Pulls all weights proportionally toward 0, rarely exactly 0 | Forces many weights to exactly 0, giving a sparse model |
| Use when | Default for neural networks | You want a sparse, easy-to-explain model |

Elastic Net adds both penalties. From a probabilistic view, L2 corresponds to assuming the weights follow a normal distribution around 0, and L1 to a Laplace distribution: both tell the model that "simple solutions are usually more correct".

---

## IV. Stopping early, many models and switching off neurons

### 1. Early stopping

To see overfitting happen **over time**, I trained in numpy a network with two hidden layers of 64 tanh neurons each (about 4,400 parameters), using Adam with \(\eta = 0.01\), on the same 20 points as in Part I.

![Train and validation loss curves with the early stopping point](assets/img/posts/huan-luyen-mang-sau/early-stopping.svg "Figure 2. Validation loss is lowest at step 670 and then rises, while train loss keeps falling toward 0")

The lowest validation loss is **0.067 at step 670** (train 0.034). From around step 2,500, train loss keeps dropping while validation rises; by step 6,000, train is only 0.0006 but validation is 0.218, more than 3 times its best value.

Early stopping exploits exactly this shape:

1. After each epoch, measure the validation loss.
2. Each time it reaches a new low, **save the weights**.
3. If there is no new low after a number of steps (the **patience**), stop and **restore** the saved weights.

With patience = 500 steps, training stops at step 1,170 and uses the weights from step 670: 80% of the time is saved and the whole overfitting stretch is avoided. Starting from small weights, stopping early means the weights have not had time to grow, so the effect is close to L2. Just remember: a patience that is too short can stop by mistake, because validation loss is noisy.

### 2. Ensemble

Train several independent models (different initializations, or different data subsets as in bagging) and average their predictions. The random errors of the individual models partly cancel out, so **variance drops** while bias stays about the same. The price is that training and prediction cost several times more.

*See also:* Bagging, Random Forest and Boosting, in [From one decision tree to a forest: decision trees, ensembles and SHAP](#post-ensemble-shap)

### 3. Dropout

At each training step, each neuron in a dropout layer is **switched off with probability \(p\)** (its output is 0). At the next step the coin is tossed again, so the network gets "holes punched" in a different way each time.

![Dropout during training and during prediction](assets/img/posts/huan-luyen-mang-sau/dropout.svg "Figure 3. During training, each step randomly switches off some neurons and scales up the rest; during prediction, all neurons are on")

**Inverted dropout.** If half the neurons are switched off, the signal passed to the next layer is only about half as strong, yet during prediction all neurons are on. To make the two modes match, we scale up the surviving neurons during training:

$$
\tilde{a}_i = \frac{m_i \, a_i}{1 - p}, \qquad m_i \sim \text{Bernoulli}(1 - p)
$$

Then \(\mathbb{E}[\tilde{a}_i] = a_i\), and prediction uses \(a_i\) as is. For example, with \(p = 0.5\) and \(a = (0.8,\ 1.5,\ 0.3,\ 2.0)\): the mask \(m = (1, 1, 0, 1)\) gives \((1.6,\ 3.0,\ 0,\ 4.0)\); the average over 100,000 random masks is \((0.798,\ 1.503,\ 0.299,\ 1.996)\), which matches \(a\).

**Why does it work?**

- **No neuron can rely on others.** Its "teammates" can be absent at any moment, so each neuron has to learn a useful feature on its own, instead of teaming up with a few other neurons to memorize a specific sample.
- **A cheap ensemble.** A layer of \(n\) neurons has \(2^n\) ways to switch neurons off, each one a subnetwork. So dropout can be seen as a huge ensemble of subnetworks that costs only as much as training one network.

**Only on during training.** In PyTorch, `model.train()` turns dropout on and `model.eval()` turns it off. The rate \(p\) is usually 0.1–0.5; do not put dropout right on the output layer.

---

## V. Data augmentation

The best cure for overfitting is **more data**. When you cannot collect more, you create random variants of existing samples each time they are drawn for training, as long as the variant **keeps the label**.

| Data type | Transformation group | Examples |
| --- | --- | --- |
| Image | Geometric | Horizontal flip, slight rotation, random crop, shift, scaling |
| Image | Color, noise | Change brightness and contrast, add noise, blur, mask a random patch (cutout) |
| Image | Mixing samples | Mixup, CutMix: blend two images and blend their labels in the same ratio |
| Text | Replace and rewrite | Synonyms, insert or delete a few words, translate into another language and back |
| Audio | Signal and spectrum | Add noise, change speed and pitch, mask a frequency band or time segment on the spectrogram |

**Warning: transformations that change the label.** Always ask: "would an expert looking at the transformed sample still give it the same label?"

- Handwriting: a 180° rotation turns 6 into 9, a horizontal flip turns "b" into "d".
- Sentiment text: replacing each word of "không tệ" ("not bad") with a synonym can flip the meaning of the sentence.
- Object detection: if you flip or crop the image, the bounding boxes must be transformed too.

Augmentation **applies to the train set only**; validation and test stay unchanged so that they measure performance on real data.

---

## VI. Optimizing faster

The parts above deal with the first problem from the overview: memorization. From here on, the post turns to the second problem: training that is slow or fails to converge.

### 1. The problem: a long, narrow valley

The loss surface of a neural network is often steep in some directions and flat in others. The simplest two-variable function with this property:

$$
L(w_1, w_2) = \tfrac{1}{2}\left(w_1^2 + 100\, w_2^2\right)
$$

Along \(w_2\), the curvature is 100 times larger. Gradient descent must pick \(\eta < 2/100\) to avoid diverging along \(w_2\), but then along \(w_1\) each step shortens the distance to the bottom by less than 2%. SGD bounces between the two walls and crawls very slowly along the valley floor.

![Paths of SGD, Momentum and Adam on an elliptical function](assets/img/posts/huan-luyen-mang-sau/optimizers.svg "Figure 4. After 60 steps, SGD is still far from the bottom; Momentum and Adam are already close to the minimum")

I ran four algorithms from \((-4.5,\ 0.6)\), each with the best learning rate found on a grid of values:

| Algorithm | Learning rate | Steps until \(L < 0.001\) |
| --- | --- | --- |
| SGD | 0.018 | 254 |
| Momentum (\(\beta = 0.9\)) | 0.0055 | 93 |
| RMSprop (\(\rho = 0.9\)) | 0.008 | 594 |
| Adam (default) | 0.12 | 93 |

### 2. Momentum: adding inertia

Picture a rolling ball instead of a person taking one step at a time. The ball **accumulates velocity** from recent gradients: along \(w_2\) the gradient keeps changing sign, so the contributions **cancel out**; along \(w_1\) the gradient always points the same way, so the ball **speeds up**. With \(\beta = 0.9\), on a steady slope the steps are about 10 times longer than SGD with the same \(\eta\). Inertia also helps get past flat regions and shallow dips. The **Nesterov** variant computes the gradient at the "upcoming" position so it can brake earlier.

*See also:* The Momentum formula, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 3. RMSprop: a separate step size for each parameter

RMSprop **divides each parameter's step by the recent size of that parameter's own gradient**:

$$
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2
$$

$$
w_t = w_{t-1} - \eta\, \frac{g_t}{\sqrt{s_t} + \epsilon}
$$

\(g_t^2\) is computed **element-wise**, so each parameter has its own \(s_t\); \(\rho\) is usually 0.9, and \(\epsilon \approx 10^{-8}\) avoids division by 0. A parameter with a large gradient (\(w_2\)) is divided by a large number, so its step gets shorter; a parameter with a small gradient (\(w_1\)) gets a longer step. Every parameter steps by roughly \(\eta\), which helps a lot when parameters have different scales or when gradient sizes change over time, as in RNNs.

This also explains the number 594: because the step is always about \(\eta\), RMSprop with a fixed \(\eta\) **cannot slow down near the bottom** and keeps bouncing around the minimum. To get down to \(L < 0.001\) you have to choose a small \(\eta\), and then the early phase is slow again. That is why RMSprop almost always comes with a learning rate decay schedule.

### 4. Adam = Momentum + RMSprop

Adam keeps a **moving average of the gradient** like Momentum and a **moving average of the squared gradient** like RMSprop, plus a correction because both start at 0. In Figure 4, Adam only weaves slightly along \(w_2\) and moves steadily toward the bottom. Unlike RMSprop, it can settle at the bottom: \(\hat{v}\) has a long memory (\(\beta_2 = 0.999\)), so it still "remembers" the large early gradients, and as the gradients shrink the steps shrink too. I tried RMSprop with the same \(\eta = 0.12\): it got stuck at \(L \approx 0.18\), bouncing around the bottom forever.

*See also:* The Adam formula and bias correction, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

| Algorithm | Idea | When to use |
| --- | --- | --- |
| SGD + Momentum | Add inertia | CNNs for images, when you have time to tune the learning rate and decay schedule |
| RMSprop | A separate step for each parameter | Once popular for RNNs and reinforcement learning |
| Adam / AdamW | Momentum + RMSprop | Default when starting out; almost mandatory for Transformers |

Advice: start with AdamW at \(\eta = 10^{-3}\); once the model runs well, try SGD + Momentum if you need to squeeze out more accuracy.

### 5. Learning rate schedules

Early in training we want long steps to move fast; near the bottom we want short steps so we do not bounce around. Let \(\eta_0\) be the initial learning rate, \(t\) the current epoch and \(T\) the total number of epochs.

**5.1. Step decay**

$$
\eta_t = \eta_0 \cdot \gamma^{\,k(t)}
$$

with \(\gamma = 0.1\) and \(k(t)\) the number of milestones passed. In Figure 5, the two milestones are epochs 40 and 70, so \(\eta\) goes 0.1 → 0.01 → 0.001. The loss curve usually drops a step right after each milestone.

**5.2. Cosine annealing**

$$
\eta_t = \eta_{\min} + \tfrac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T}\right)
$$

At \(t = T/2\), \(\eta\) equals the average of the two ends: with \(\eta_{\max} = 0.1,\ \eta_{\min} = 0\), \(\eta_{50} = 0.05\). There are no milestones to pick by hand, so cosine is the popular default today.

**5.3. Warmup**

$$
\eta_t = \eta_{\max} \cdot \frac{t + 1}{W}, \qquad t < W
$$

During the first \(W\) epochs, \(\eta\) rises linearly to \(\eta_{\max}\) and only then decays with cosine or step decay. Right after initialization, the weights are still random and Adam's moving averages are not yet stable, so a step that is too strong can push the model into a bad region. Warmup is almost mandatory for Transformers.

![Three learning rate schedules](assets/img/posts/huan-luyen-mang-sau/lr-schedules.svg "Figure 5. Step decay drops in stages, cosine decays smoothly, warmup rises over the first 5 epochs before decaying")

There is also **reduce on plateau**: divide \(\eta\) by 10 when the validation loss has not improved for a number of epochs.

---

## VII. Batch Normalization and skip connections

Optimizers and learning rate schedules help us move faster on a given loss surface. The two techniques in this part change the structure of the network itself, so that very deep networks can still be trained.

### 1. Batch Normalization

Each time the earlier layers are updated, the distribution of their outputs shifts, so the later layers keep having to adapt to new inputs. **BatchNorm** normalizes the output of a hidden layer, per neuron, using the statistics of the mini-batch:

$$
\mu_B = \frac{1}{m}\sum_{i=1}^{m} z_i, \qquad \sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m} (z_i - \mu_B)^2
$$

$$
\hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma\, \hat{z}_i + \beta
$$

\(\gamma, \beta\) are learned parameters that let the network choose its own scale again, and even "undo" the normalization if needed.

**Example:** the batch \(z = (2,\ 4,\ 6,\ 12)\) gives \(\mu_B = 6\), \(\sigma_B^2 = 14\), \(\sigma_B \approx 3.742\), so \(\hat{z} \approx (-1.069,\ -0.535,\ 0,\ 1.604)\). With \(\gamma = 2,\ \beta = 0.5\): \(y \approx (-1.638,\ -0.569,\ 0.5,\ 3.707)\).

**Train and eval differ.** During training, BatchNorm uses the statistics of the current batch and updates a **running average**. During prediction (possibly on a single sample), it uses the saved running average. Forgetting to switch to eval means the prediction for one sample depends on the other samples in the batch.

BatchNorm allows larger learning rates, is less sensitive to initialization, converges faster and has a slight regularizing effect. It is less stable with very small batches; that is why Transformers use **LayerNorm**, which normalizes over the features of each sample.

### 2. Residual connection

In theory, a deeper network cannot be worse than a shallower one: the extra layers only need to learn the "keep as is" function. In practice, stacking too many layers raises **even the train error**. This is an optimization problem, not overfitting: learning the identity function through many nonlinear layers is very hard, and the gradient fades as it travels back through many layers.

ResNet (2015) adds a **shortcut** that adds the block's input directly to its output:

$$
y = x + F(x)
$$

- **Easy to learn "do nothing":** just push \(F(x)\) to 0, which weight decay already encourages. The block only has to learn **the difference**.
- **A highway for the gradient:** \(\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}\). The \(I\) term guarantees the gradient always has a direct path back to earlier layers without being multiplied through dozens of weight matrices.

This is what made networks with hundreds of layers trainable. Every attention and feed-forward block in a Transformer is wrapped in a skip connection with LayerNorm.

*See also:* Skip connections in each Transformer block, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

---

## VIII. Try it yourself: overfitting and L2 in numpy

The code reproduces Part I, Part III.2 and the correct model-selection procedure from Part II: choose \(\lambda\) with validation, and open the test set exactly once.

```
import numpy as np

rng = np.random.default_rng(6)
f = lambda x: 3 * x**3 - 2 * x            # true rule, unknown to the model

def make_data(n):
    x = rng.uniform(-1, 1, n)
    return x, f(x) + rng.normal(0, 0.25, n)   # add noise

x_tr, y_tr = make_data(20)    # 20 points to learn from
x_va, y_va = make_data(200)   # 200 points to choose the model
x_te, y_te = make_data(200)   # 200 points, opened only once at the end

def features(x, degree):
    return np.vander(x, degree + 1, increasing=True)   # columns 1, x, x^2, ..., x^d

def fit(x, y, degree, lam=0.0):
    # minimize (1/n)*||Xw - y||^2 + lam*||w||^2
    X, n = features(x, degree), len(y)
    if lam == 0:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    return np.linalg.solve(X.T @ X / n + lam * np.eye(degree + 1), X.T @ y / n)

def mse(w, x, y, degree):
    return np.mean((features(x, degree) @ w - y) ** 2)

print("1) Vary the polynomial degree, no regularization")
for d in [1, 3, 15]:
    w = fit(x_tr, y_tr, d)
    print(f"  degree {d:2d}: train {mse(w, x_tr, y_tr, d):.3f}"
          f"  val {mse(w, x_va, y_va, d):7.3f}  max|w| {np.abs(w).max():9.2f}")

print("2) Degree 15, increasing the L2 coefficient")
results = []
for lam in [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]:
    w = fit(x_tr, y_tr, 15, lam)
    tr, va = mse(w, x_tr, y_tr, 15), mse(w, x_va, y_va, 15)
    results.append((va, lam, w))
    print(f"  lam {lam:<6g}: train {tr:.3f}  val {va:.3f}"
          f"  gap {va - tr:.3f}  ||w|| {np.linalg.norm(w):8.2f}")

va, lam, w = min(results, key=lambda r: r[0])   # choose by validation
print(f"3) Chose lam = {lam:g} by validation; test MSE = {mse(w, x_te, y_te, 15):.3f}")
```

Output:

```
1) Vary the polynomial degree, no regularization
  degree  1: train 0.256  val   0.278  max|w|      0.05
  degree  3: train 0.034  val   0.064  max|w|      2.69
  degree 15: train 0.023  val   0.950  max|w|  13551.24
2) Degree 15, increasing the L2 coefficient
  lam 0     : train 0.023  val 0.950  gap 0.927  ||w|| 20128.78
  lam 1e-05 : train 0.028  val 0.068  gap 0.040  ||w||     7.28
  lam 0.0001: train 0.029  val 0.068  gap 0.039  ||w||     4.39
  lam 0.001 : train 0.033  val 0.067  gap 0.034  ||w||     2.67
  lam 0.01  : train 0.050  val 0.089  gap 0.040  ||w||     1.34
  lam 0.1   : train 0.095  val 0.148  gap 0.053  ||w||     0.65
  lam 1     : train 0.195  val 0.240  gap 0.044  ||w||     0.16
3) Chose lam = 0.001 by validation; test MSE = 0.065
```

- To keep the code short, I also penalize the intercept \(w_0\); real libraries usually do not penalize the bias.
- The test MSE of 0.065 is very close to the validation MSE of 0.067: a sign that the model-selection procedure did not leak.
- Try a different seed: the validation MSE of the unregularized degree-15 model is sometimes in the tens and sometimes in the millions, because 20 random points often do not cover both ends of \([-1, 1]\). That is high variance. With L2, the numbers are much more stable.
- If your Windows terminal raises an encoding error when printing non-ASCII text, set the environment variable `PYTHONIOENCODING=utf-8`.

---

## IX. When the model will not learn

A buggy neural network usually does not crash; it just quietly learns badly. That is why debugging should go in order, from simple to complex.

### 1. Start small: try to overfit 10 samples

1. Take about **10 samples** and **turn off** dropout, weight decay and augmentation.
2. Train for a few hundred steps and expect the loss to reach **near 0** and 100% accuracy on those same 10 samples.
3. Only after that passes, gradually add more data, then turn components back on, one at a time.

A large enough network must be able to memorize 10 samples. If it cannot, the bug is almost certainly in the **code** (labels misaligned with inputs, a missing weight update, a loss with the wrong format), not in the data or the model.

### 2. Diagnosis table

| Symptom | Common causes | Fix |
| --- | --- | --- |
| Loss barely changes | Learning rate too small; missing update step or not clearing old gradients; labels shuffled out of alignment | Increase \(\eta\) 10 times; check the loop; try to overfit 10 samples |
| Loss jumps around or becomes NaN | Learning rate too large; log of 0; data contains NaN or extreme values | Decrease \(\eta\) 10 times; warmup or gradient clipping; normalize the inputs |
| Both loss curves are high | Underfitting | Increase model size or number of epochs, reduce the penalty |
| The train–validation gap keeps widening | Overfitting | Get more data (real or augmented), increase weight decay or dropout, stop early |
| Surprisingly good from the first epoch | Leakage: features carry label information, duplicate samples across sets | Check each feature; remove duplicates before splitting |

Quick data checks: print a few samples with their labels and look at them; shuffle the data before batching; try replacing the inputs with random numbers, and if the loss does not get worse, the network is not using the data.

### 3. Three common mistakes

**3.1. Normalizing before splitting the data**

Computing the mean and standard deviation on the whole dataset before splitting means the train set has "peeked" at the test set. With small data, or data that drifts over time, the evaluation numbers can look noticeably better than reality. Split first, then compute the statistics on train.

**3.2. Forgetting eval mode**

Dropout and BatchNorm behave differently during training and prediction. Forgetting to switch modes makes evaluation results fluctuate and come out lower than they really are, and in a deployed model, a prediction depends on the other samples in the batch.

**3.3. Stacking too much regularization**

Large weight decay, high dropout and strong augmentation all at once easily cause underfitting, and then we wrongly conclude that the architecture is weak. The \(\lambda = 1\) row in Part III.2 is an example: the validation MSE rises from 0.067 to 0.240 just from too much penalty. Add one technique at a time and measure again.

---

## Summary

- **Overfitting:** train error falls while validation error stalls and then rises, because of high variance. Always keep a separate validation set, and open the test set only once.
- **Fighting overfitting:** penalize weights (L2 for smooth models, L1 for sparse models), stop at the epoch with the best validation score, combine several models, randomly drop neurons during training, and expand the data with transformations that do not change the label.
- **Converging faster:** Momentum smooths the direction of travel, RMSprop scales each parameter's step by the size of its gradient, Adam combines the two ideas; a learning rate schedule takes large steps at the start and smaller ones near the goal.
- **Very deep networks:** BatchNorm keeps layer distributions stable, and skip connections open a highway for the gradient.
- **When the model will not learn:** simplify, try to overfit 10 samples, check the data, then turn components back on one at a time.

*See also:* Applying all of this to an architecture built for images, in [CNNs: teaching computers to see](#post-cnn)
