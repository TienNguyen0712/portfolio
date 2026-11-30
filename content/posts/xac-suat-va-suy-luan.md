---
category: "found"
date: { "vi": "30/11/2026", "en": "Nov 30, 2026" }
title:
  { "vi": "Xác suất và suy luận thống kê", "en": "Probability and statistical inference" }
description:
  {
    "vi": "Từ bài toán xét nghiệm 16,7% đến định lý Bayes, phân phối, CLT, khoảng tin cậy và kiểm định giả thuyết: nền tảng thống kê phía sau các mô hình AI.",
    "en": "From the 16.7% medical test puzzle to Bayes' theorem, distributions, the CLT, confidence intervals and hypothesis testing: the statistics behind AI models.",
  }
tags:
  {
    "vi": ["Xác suất thống kê", "Nền tảng", "Khoa học dữ liệu"],
    "en": ["Statistics", "Foundations", "Data science"],
  }
views: 2
---

## I. Xét nghiệm dương tính, khả năng bị bệnh là bao nhiêu?

Giả sử một bệnh hiếm gặp có tỷ lệ mắc là 1% dân số, và có một loại xét nghiệm cho bệnh này:

- Nếu một người **mắc bệnh**, xét nghiệm cho kết quả dương tính với xác suất 99% (độ nhạy).
- Nếu một người **không mắc bệnh**, xét nghiệm vẫn cho kết quả dương tính với xác suất 5% (dương tính giả, báo động giả).

**Hỏi:** Một người có kết quả dương tính. Xác suất người đó thật sự mắc bệnh là bao nhiêu?

Đa số mọi người sẽ đoán khoảng **95–99%**. Tuy nhiên đáp án đúng chỉ là **16,7%**. Vì sao trực giác lại sai nặng như vậy?

Bài này bắt đầu từ câu hỏi đó rồi đi qua phần nền thống kê đứng sau cách ta đọc kết quả và so sánh các mô hình AI: xác suất có điều kiện và định lý Bayes (phần II), biến ngẫu nhiên và các phân phối thường gặp (phần III), luật số lớn và định lý giới hạn trung tâm (phần IV), khoảng tin cậy (phần V) và kiểm định giả thuyết (phần VI). Phần cuối tóm tắt lại kiến thức và kèm vài câu hỏi phỏng vấn hay gặp.

---

## II. Xác suất có điều kiện và định lý Bayes

### 1. Xác suất có điều kiện: khi một thông tin mới thay đổi cách nhìn nhận sự việc

Quay lại vấn đề ở phần I. Một bệnh viện xét nghiệm cho 10.000 người, và ta muốn biết xác suất một người thực sự mắc bệnh khi biết kết quả xét nghiệm của họ là dương tính. Hãy so sánh hai câu hỏi:

- Xác suất một người dương tính **khi biết họ mắc bệnh**?
- Xác suất một người mắc bệnh **khi biết họ dương tính**?

Hai câu hỏi nghe giống nhau nhưng hỏi về hai đại lượng khác nhau. Cả hai đều là **xác suất có điều kiện**: xác suất một sự kiện xảy ra khi đã biết một sự kiện khác xảy ra.

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

Trong đó:

- \(A\): sự kiện chúng ta muốn tính xác suất.
- \(B\): sự kiện đã biết là xảy ra.
- \(A \cap B\): hai sự kiện cùng xảy ra.
- \(P(B)\): xác suất của điều kiện đã biết.

Khi biết \(B\) xảy ra, ta không còn quan tâm đến toàn bộ không gian mẫu ban đầu. Ta chỉ xét những trường hợp thuộc \(B\), rồi xem trong đó có bao nhiêu trường hợp cũng thuộc \(A\).

*Ví dụ: phân tích 10.000 người được xét nghiệm*

Với tỷ lệ mắc bệnh 1%, độ nhạy 99% và tỷ lệ dương tính giả 5%, ta có bảng:

| Tình trạng | Dương tính | Âm tính | Tổng |
| --- | --- | --- | --- |
| Mắc bệnh | 99 | 1 | 100 |
| Không mắc bệnh | 495 | 9.405 | 9.900 |
| **Tổng** | **594** | **9.406** | **10.000** |

Quan sát bảng, trong 10.000 người:

- Có 100 người mắc bệnh, trong đó 99 người dương tính.
- Có 9.900 người khỏe mạnh, nhưng 495 người trong số đó nhận kết quả dương tính giả.

Nếu một người dương tính, xác suất người đó thực sự mắc bệnh là:

$$
P(D \mid +) = \frac{99}{594} \approx \boxed{16.67\%}
$$

![Sơ đồ tần suất cho 10.000 người](assets/img/posts/xac-suat-va-suy-luan/bayes-frequency.svg "Hình 1. Trong 594 người dương tính, chỉ 99 người thật sự mắc bệnh")

**Kiểm chứng bằng mô phỏng.** Thay vì tin công thức, hãy tạo 1 triệu người ngẫu nhiên và đếm:

```
import numpy as np

rng = np.random.default_rng(42)
n = 1_000_000
sick = rng.random(n) < 0.01                      # 1% mắc bệnh
positive = np.where(sick,
                    rng.random(n) < 0.99,        # bệnh: 99% dương tính
                    rng.random(n) < 0.05)        # khỏe: 5% dương tính giả

print("P(bệnh | dương tính) =", sick[positive].mean())
```

Kết quả in ra xấp xỉ **0,167**, đúng như bảng đếm. Mỗi lần đổi `seed`, con số dao động rất nhẹ quanh 16,7%.

Dù xét nghiệm có độ nhạy 99%, một người nhận kết quả dương tính chỉ có khoảng 16,7% khả năng thực sự mắc bệnh trong kịch bản này. Lý do là số người khỏe mạnh quá đông: dù chỉ 5% trong số họ bị báo động giả, con số đó (495) vẫn lớn gấp 5 lần số người bệnh thật (99).

Vì vậy, một xác suất luôn cần được đọc cùng điều kiện đi kèm. Không thể chỉ nhìn vào độ chính xác của xét nghiệm mà bỏ qua tỷ lệ mắc bệnh trong cộng đồng.

### 2. Định lý Bayes: cập nhật niềm tin khi có bằng chứng mới

Trong khoa học dữ liệu, ta thường gặp một bài toán ngược:

> Khi quan sát được một kết quả, xác suất của nguyên nhân đứng phía sau kết quả đó là bao nhiêu?

Định lý Bayes giải quyết đúng vấn đề này:

$$
P(D \mid +) = \frac{P(+ \mid D)\,P(D)}{P(+)}
$$

| Ký hiệu | Ý nghĩa | Giá trị |
| --- | --- | --- |
| \(P(D)\) | Xác suất mắc bệnh ban đầu | 0.01 |
| \(P(+ \mid D)\) | Xác suất dương tính nếu mắc bệnh | 0.99 |
| \(P(+ \mid \neg D)\) | Xác suất dương tính giả | 0.05 |
| \(P(+)\) | Xác suất nhận kết quả dương tính | Cần tính |
| \(P(D \mid +)\) | Xác suất mắc bệnh sau khi biết kết quả dương tính | Cần tìm |

Đầu tiên, tính xác suất xét nghiệm dương tính bằng công thức xác suất toàn phần:

$$
P(+) = P(+ \mid D)\,P(D) + P(+ \mid \neg D)\,P(\neg D) = 0.99 \times 0.01 + 0.05 \times 0.99 = 0.0594
$$

Tiếp theo, áp dụng định lý Bayes:

$$
P(D \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} \approx \boxed{16.67\%}
$$

Bảng đếm tần suất và công thức Bayes cho cùng một kết quả, vì Bayes chỉ là cách tổ chức lại chính những con số trong bảng để trả lời một câu hỏi ngược.

### 3. Base rate fallacy: cái bẫy bỏ qua tỷ lệ nền

Một sai lầm phổ biến khi suy luận xác suất là chỉ chú ý đến thông tin nổi bật mà quên mất tỷ lệ xuất hiện ban đầu của sự kiện. Trong ví dụ trên, con số 99% rất dễ gây ấn tượng, nhưng tỷ lệ mắc bệnh ban đầu chỉ là 1%. Đó chính là **base rate**, tỷ lệ nền.

Nếu bỏ qua tỷ lệ nền, ta rất dễ kết luận rằng xét nghiệm dương tính đồng nghĩa với khả năng mắc bệnh gần 99%. Đây là **base rate fallacy**.

Trong Machine Learning, vấn đề này đặc biệt quan trọng khi xử lý **dữ liệu mất cân bằng**. Ví dụ một hệ thống phát hiện gian lận giao dịch có:

- 99% giao dịch bình thường.
- 1% giao dịch gian lận.

Một mô hình có thể đạt accuracy 99% chỉ bằng cách dự đoán mọi giao dịch đều bình thường, nhưng lại không phát hiện được bất kỳ giao dịch gian lận nào. Vì vậy, accuracy không phải lúc nào cũng là thước đo phù hợp.

### 4. Liên hệ Machine Learning: precision chính là xác suất Bayes

Hãy nhìn lại kết quả:

$$
P(D \mid +) = \frac{99}{594}
$$

Trong Machine Learning, đại lượng này chính là **precision**, còn gọi là Positive Predictive Value (PPV):

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

Trong khi đó, độ nhạy của xét nghiệm chính là **recall**:

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

Hai chỉ số trả lời hai câu hỏi khác nhau:

| Metric | Câu hỏi |
| --- | --- |
| Precision | Trong những trường hợp mô hình dự đoán dương tính, bao nhiêu trường hợp thực sự dương tính? |
| Recall | Trong tất cả trường hợp thực sự dương tính, mô hình phát hiện được bao nhiêu? |

Recall cao không đồng nghĩa với precision cao. Khi dữ liệu mất cân bằng, mô hình có thể phát hiện phần lớn trường hợp dương tính nhưng đồng thời tạo ra rất nhiều cảnh báo sai, đúng như bài toán xét nghiệm.

*Xem thêm:* Accuracy, precision, recall, F1, ROC-AUC và PR-AUC, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

### 5. Prior, likelihood và posterior: ba thành phần của định lý Bayes

Định lý Bayes có thể đọc như một quá trình suy luận gồm ba bước:

| Bước | Ý nghĩa | Trong ví dụ |
| --- | --- | --- |
| **Prior** | Niềm tin ban đầu, trước khi có bằng chứng | \(P(D) = 1\%\): tỷ lệ mắc bệnh trước khi xét nghiệm |
| **Likelihood** | Bằng chứng phù hợp với giả thuyết đến đâu | \(P(+ \mid D) = 99\%\): nếu mắc bệnh, khả năng dương tính là bao nhiêu |
| **Posterior** | Niềm tin sau khi quan sát | \(P(D \mid +) = 16.67\%\): xác suất mắc bệnh sau khi biết kết quả |

Giả sử người đó làm thêm xét nghiệm lần thứ hai. Nếu hai lần xét nghiệm **độc lập có điều kiện** khi biết tình trạng bệnh, và cả hai đều dương tính:

$$
P(D \mid ++) = \frac{P(++ \mid D)\,P(D)}{P(++)}
$$

với \(P(++ \mid D) = 0.99^2\) và \(P(++ \mid \neg D) = 0.05^2\). Do đó:

$$
P(D \mid ++) = \frac{0.99^2 \times 0.01}{0.99^2 \times 0.01 + 0.05^2 \times 0.99} \approx \boxed{79.84\%}
$$

Niềm tin đã thay đổi đáng kể sau khi có thêm bằng chứng. Posterior của lần xét nghiệm thứ nhất (16,67%) trở thành prior cho lần thứ hai.

Tuy nhiên, giả định độc lập có điều kiện không phải lúc nào cũng đúng. Nếu hai lần xét nghiệm cùng chịu ảnh hưởng của một yếu tố gây sai lệch (ví dụ cùng một lỗi lấy mẫu), ta không thể đơn giản nhân hai likelihood như trên.

Trong AI, tư duy Bayes xuất hiện trong Naive Bayes, Bayesian Networks, Bayesian Optimization và nhiều hệ thống suy luận xác suất.

---

## III. Biến ngẫu nhiên và các phân phối xác suất thường gặp

### 1. Biến ngẫu nhiên là gì?

Sau khi hiểu cách tính xác suất, ta cần một công cụ để biểu diễn kết quả của các hiện tượng ngẫu nhiên. Đó là **biến ngẫu nhiên** (random variable).

Hãy tưởng tượng một website thương mại điện tử muốn phân tích hành vi khách hàng. Mỗi lượt truy cập có thể dẫn đến:

- Khách hàng nhấn vào quảng cáo.
- Khách hàng không nhấn vào quảng cáo.
- Khách hàng mua hàng.
- Khách hàng rời khỏi website.

Biến ngẫu nhiên gán một con số cho mỗi kết quả đó. Có hai loại chính:

**Biến ngẫu nhiên rời rạc** chỉ nhận các giá trị đếm được. Ví dụ, gọi \(X\) là số đơn hàng một cửa hàng nhận được trong một giờ:

$$
X \in \{0, 1, 2, 3, \ldots\}
$$

Không thể nhận được 2,5 đơn hàng trong một giờ.

**Biến ngẫu nhiên liên tục** có thể nhận mọi giá trị thực trong một khoảng. Ví dụ, gọi \(Y\) là thời gian một khách hàng ở lại website:

$$
Y \in [0, +\infty)
$$

Giá trị của \(Y\) có thể là 12,3 giây, 12,35 giây hoặc 12,351 giây.

### 2. Kỳ vọng và phương sai: trung bình và mức độ biến động

**Kỳ vọng** (expected value) là giá trị trung bình ta mong đợi nếu lặp lại phép thử rất nhiều lần. Với biến rời rạc:

$$
E[X] = \sum_x x\,P(X = x)
$$

Ví dụ, số đơn hàng mỗi giờ có phân phối:

| Số đơn hàng | Xác suất |
| --- | --- |
| 0 | 0.2 |
| 1 | 0.3 |
| 2 | 0.3 |
| 3 | 0.2 |

$$
E[X] = 0(0.2) + 1(0.3) + 2(0.3) + 3(0.2) = \boxed{1.5}
$$

Nghĩa là về lâu dài, hệ thống nhận trung bình 1,5 đơn hàng mỗi giờ.

**Phương sai** (variance) cho biết mức độ phân tán quanh giá trị trung bình:

$$
\text{Var}(X) = E[(X - \mu)^2] = E[X^2] - (E[X])^2
$$

Với ví dụ trên:

$$
E[X^2] = 0 + 0.3 + 1.2 + 1.8 = 3.3, \qquad \text{Var}(X) = 3.3 - 1.5^2 = 1.05, \qquad \sigma = \sqrt{1.05} \approx 1.025
$$

Ý nghĩa thực tế: hai hệ thống có cùng số đơn hàng trung bình, nhưng hệ thống có phương sai lớn hơn sẽ biến động nhiều hơn và khó dự đoán hơn.

### 3. Những phân phối xác suất thường gặp trong Data Science

Mỗi loại dữ liệu có một dạng phân phối riêng. Chọn đúng phân phối giúp xây dựng mô hình thống kê và Machine Learning phù hợp.

| Phân phối | Ký hiệu | Mô tả | Ví dụ trong Data Science |
| --- | --- | --- | --- |
| Bernoulli / Binomial | \(X \sim \text{Bernoulli}(p)\) | Thành công hoặc thất bại | Người dùng có nhấn quảng cáo không; tỷ lệ chuyển đổi |
| Poisson | \(X \sim \text{Poisson}(\lambda)\) | Số lần sự kiện xảy ra trong một khoảng | Số đơn hàng mỗi giờ, số request mỗi phút |
| Normal | \(X \sim N(\mu, \sigma^2)\) | Hình chuông, đối xứng quanh trung bình | Sai số đo, nhiễu, phân phối của trung bình mẫu |
| Exponential | \(X \sim \text{Exp}(\lambda)\) | Thời gian chờ giữa các sự kiện | Thời gian giữa hai request liên tiếp |
| Log-normal | \(\ln X \sim N(\mu, \sigma^2)\) | Lệch phải | Thời gian xử lý, giá trị giao dịch, thu nhập |

![Hình dạng của 5 phân phối thường gặp](assets/img/posts/xac-suat-va-suy-luan/distributions.svg "Hình 2. Hai phân phối rời rạc (cột) và ba phân phối liên tục (đường cong)")

### 4. Vì sao dữ liệu thực tế hiếm khi có phân phối chuẩn?

Trong sách giáo khoa, phân phối chuẩn xuất hiện rất thường xuyên. Nhưng khi làm việc với dữ liệu thực tế, bạn sẽ thấy không phải dữ liệu nào cũng có hình chuông đẹp đẽ.

Hãy xem dữ liệu thu nhập của 1.000 người. Phần lớn có thu nhập nằm trong một khoảng phổ biến, nhưng một số ít có thu nhập cực kỳ cao. Điều này tạo ra **phân phối lệch phải**, với các đặc điểm:

- **Đuôi dài (long tail):** có một số quan sát rất lớn so với phần còn lại.
- **Outlier:** xuất hiện các giá trị bất thường.
- **Độ lệch (skewness):** phân phối không đối xứng.

**Mean hay median?** Giả sử thu nhập của năm người là \([8, 9, 10, 11, 100]\):

$$
\bar{x} = \frac{8 + 9 + 10 + 11 + 100}{5} = 27.6, \qquad \text{Median} = 10
$$

Giá trị 100 kéo trung bình lên đáng kể, trong khi median vẫn phản ánh vị trí trung tâm của phần lớn dữ liệu. Vì vậy:

- **Mean** phù hợp khi dữ liệu không quá lệch và outlier không chi phối.
- **Median** thường phù hợp hơn khi dữ liệu lệch mạnh hoặc có outlier.

**Liên hệ ML:** phân phối dữ liệu ảnh hưởng trực tiếp đến tiền xử lý (ví dụ lấy log cho biến lệch phải), feature engineering, lựa chọn hàm loss và cách đánh giá mô hình.

---

## IV. Từ mẫu đến tổng thể: luật số lớn và định lý giới hạn trung tâm

### 1. Tổng thể và mẫu: chúng ta thực sự đang quan sát điều gì?

Phần III mô tả dữ liệu ta có trong tay. Nhưng dữ liệu đó gần như luôn chỉ là một phần của thứ ta muốn hiểu. Trong Data Science, hiếm khi ta thu thập được toàn bộ dữ liệu của đối tượng nghiên cứu. Ví dụ, muốn biết thời gian trung bình người dùng sử dụng một ứng dụng mỗi ngày, trong khi ứng dụng có hàng triệu người dùng. Thay vào đó, ta chọn một nhóm người dùng đại diện để phân tích.

| Khái niệm | Ý nghĩa | Ký hiệu |
| --- | --- | --- |
| Population (tổng thể) | Toàn bộ đối tượng nghiên cứu |  |
| Sample (mẫu) | Một phần được chọn từ tổng thể |  |
| Parameter (tham số) | Đại lượng đặc trưng của tổng thể | \(\mu, \sigma\) |
| Statistic (thống kê) | Đại lượng tính từ mẫu | \(\bar{x}, s\) |

Một điểm quan trọng: \(\mu\) là trung bình thực của tổng thể, còn \(\bar{x}\) là trung bình tính từ mẫu, và nói chung \(\mu \ne \bar{x}\). Ta dùng \(\bar{x}\) để **ước lượng** \(\mu\).

### 2. Luật số lớn (Law of Large Numbers)

Hãy tưởng tượng bạn tung một đồng xu cân bằng, \(P(\text{Heads}) = 0.5\). Nếu chỉ tung 10 lần, bạn có thể được 7 lần mặt ngửa, tức tỷ lệ 0.7. Điều này không có nghĩa đồng xu bị lệch. Khi số lần tung tăng lên, tỷ lệ mặt ngửa quan sát được sẽ tiến dần về 0.5.

Đây là trực giác của luật số lớn:

$$
\bar{X}_n \xrightarrow{P} \mu
$$

Khi số quan sát đủ lớn, trung bình mẫu hội tụ về kỳ vọng thật (dưới các điều kiện thích hợp).

```
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 10000
flips = np.random.binomial(1, 0.5, n)
running_mean = np.cumsum(flips) / np.arange(1, n + 1)

plt.figure(figsize=(10, 5))
plt.plot(running_mean, label="Running mean")
plt.axhline(0.5, linestyle="--", label="True mean")
plt.xlabel("Number of flips")
plt.ylabel("Proportion of heads")
plt.title("Law of Large Numbers")
plt.legend()
plt.show()
```

Khi chạy đoạn mã, bạn sẽ thấy tỷ lệ mặt ngửa dao động mạnh lúc đầu rồi dần ổn định quanh 0.5.

### 3. Định lý giới hạn trung tâm: vì sao trung bình mẫu có xu hướng phân phối chuẩn?

Đây là một trong những định lý quan trọng nhất của thống kê.

Hãy tưởng tượng thời gian phản hồi của server có phân phối exponential: lệch phải rất rõ, phần lớn request được xử lý nhanh nhưng một số mất rất lâu. Câu hỏi là: nếu lấy nhiều mẫu từ dữ liệu này và tính trung bình mỗi mẫu, **phân phối của các giá trị trung bình** đó sẽ trông như thế nào?

**Định lý giới hạn trung tâm** (Central Limit Theorem, CLT) trả lời: với các quan sát độc lập, cùng phân phối, có kỳ vọng và phương sai hữu hạn,

$$
\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} N(0, 1)
$$

Nghĩa là khi cỡ mẫu đủ lớn, phân phối của trung bình mẫu xấp xỉ phân phối chuẩn, **ngay cả khi dữ liệu gốc không chuẩn**.

Lưu ý: CLT nói về phân phối của **trung bình mẫu**. Nó không khẳng định dữ liệu gốc sẽ trở thành phân phối chuẩn.

*Thí nghiệm: lấy mẫu từ phân phối exponential*

```
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
sample_sizes = [1, 5, 30]
num_samples = 10000

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, n in zip(axes, sample_sizes):
    samples = np.random.exponential(scale=1, size=(num_samples, n))
    means = samples.mean(axis=1)
    ax.hist(means, bins=50, density=True)
    ax.set_title(f"Sample size n = {n}")
    ax.set_xlabel("Sample mean")
    ax.set_ylabel("Density")

plt.tight_layout()
plt.show()
```

Bạn sẽ quan sát được:

- Với \(n = 1\): phân phối vẫn lệch phải rất rõ.
- Với \(n = 5\): phân phối bắt đầu cân đối hơn.
- Với \(n = 30\): phân phối của trung bình mẫu đã gần hình chuông.

![Phân phối của trung bình mẫu khi n tăng](assets/img/posts/xac-suat-va-suy-luan/clt.svg "Hình 3. Dữ liệu gốc lệch phải, nhưng trung bình của 30 giá trị đã gần phân phối chuẩn và hẹp hơn hẳn")

### 4. Standard error: muốn sai số giảm một nửa cần gấp bốn lần dữ liệu

Thí nghiệm trên còn cho thấy phân phối của trung bình mẫu hẹp lại khi cỡ mẫu tăng. Độ rộng đó được đo bằng độ lệch chuẩn của trung bình mẫu, gọi là **standard error** (SE):

$$
SE = \frac{\sigma}{\sqrt{n}}
$$

Điểm đáng chú ý nằm ở \(\sqrt{n}\) dưới mẫu số. Với 100 quan sát, \(SE = \sigma / 10\). Tăng lên 400 quan sát thì \(SE = \sigma / 20\): sai số chỉ giảm một nửa. Do đó:

$$
\boxed{\text{Muốn SE giảm một nửa: } n_{\text{mới}} = 4\,n_{\text{cũ}}}
$$

Đây là lý do thu thập thêm dữ liệu không phải lúc nào cũng mang lại cải thiện tương xứng.

### 5. Khi nào CLT không cứu được chúng ta?

CLT rất mạnh nhưng không phải phép màu. Cần thận trọng khi:

- Cỡ mẫu nhỏ trong khi phân phối gốc lệch mạnh.
- Dữ liệu có đuôi quá dày, phương sai không hữu hạn.
- Các quan sát phụ thuộc mạnh vào nhau.
- Mẫu không đại diện cho tổng thể.

Một triệu bản ghi bị lệch không nhất thiết tốt hơn một nghìn bản ghi được lấy mẫu đúng cách.

---

## V. Khoảng tin cậy (Confidence Interval)

### 1. Ước lượng điểm và ước lượng khoảng

Standard error cho biết một ước lượng từ mẫu dao động bao nhiêu. Khoảng tin cậy đưa độ dao động đó vào chính con số ta báo cáo. Giả sử bạn muốn biết tỷ lệ khách hàng mua hàng sau khi nhấn vào quảng cáo. Sau khi thu thập dữ liệu, bạn có \(\hat{p} = 12\%\). Đây là một **ước lượng điểm** (point estimate).

Nhưng tỷ lệ thực sự của toàn bộ khách hàng có đúng là 12% không? Không nhất thiết. Nếu lấy một mẫu khác, kết quả có thể là 11,8%, 12,3% hoặc 11,5%. Thay vì chỉ đưa ra một con số, ta dùng **ước lượng khoảng** (interval estimate), ví dụ \(CI_{95\%} = [11.2\%, 12.8\%]\). Khoảng này thể hiện mức độ bất định của ước lượng.

### 2. Công thức khoảng tin cậy 95%

Khi mẫu đủ lớn để xấp xỉ chuẩn, khoảng tin cậy cho trung bình thường được viết:

$$
\bar{x} \pm 1.96\,\frac{s}{\sqrt{n}}
$$

Trong đó:

- \(\bar{x}\): trung bình mẫu.
- \(s\): độ lệch chuẩn mẫu.
- \(n\): cỡ mẫu.
- 1.96: phân vị chuẩn tương ứng với khoảng hai phía 95%.

Lưu ý: đây là dạng xấp xỉ chuẩn. Khi mẫu nhỏ và phương sai tổng thể chưa biết, nên dùng phân phối Student's t thay cho 1.96.

**Ví dụ: tỷ lệ chuyển đổi.** Một website có 10.000 lượt truy cập và 1.200 lượt chuyển đổi:

$$
\hat{p} = \frac{1200}{10000} = 0.12, \qquad SE = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}} = \sqrt{\frac{0.12 \times 0.88}{10000}} \approx 0.00325
$$

Khoảng tin cậy 95%:

$$
0.12 \pm 1.96 \times 0.00325 \quad \Rightarrow \quad \boxed{CI_{95\%} \approx [11.36\%,\ 12.64\%]}
$$

Như vậy, thay vì chỉ báo cáo tỷ lệ chuyển đổi 12%, ta có thêm thông tin về độ bất định của ước lượng.

### 3. Hiểu đúng ý nghĩa của khoảng tin cậy

Đây là một trong những khái niệm bị hiểu sai nhiều nhất. Câu nói *"khoảng tin cậy 95% nghĩa là xác suất giá trị thật nằm trong khoảng này là 95%"* **không chính xác** theo trường phái frequentist.

Cách hiểu đúng:

> Nếu lặp lại quy trình lấy mẫu và xây dựng khoảng tin cậy rất nhiều lần, khoảng 95% số khoảng tạo ra sẽ chứa tham số thật.

Hãy tưởng tượng ta tạo 100 khoảng tin cậy từ 100 mẫu độc lập. Kỳ vọng là khoảng 95 khoảng chứa giá trị thật và khoảng 5 khoảng không chứa. Giá trị thật được xem là **cố định**; chính các khoảng tin cậy thay đổi vì mỗi lần lấy mẫu cho kết quả khác nhau.

![20 khoảng tin cậy 95% từ 20 mẫu](assets/img/posts/xac-suat-va-suy-luan/ci-coverage.svg "Hình 4. Giá trị thật đứng yên, các khoảng tin cậy thay đổi theo mẫu; 19 trên 20 khoảng chứa giá trị thật")

**Kiểm chứng bằng mô phỏng.** Lặp lại 10.000 lần: lấy một mẫu 30 quan sát, dựng khoảng tin cậy 95%, rồi đếm xem bao nhiêu khoảng chứa giá trị thật:

```
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
true_mean, n, trials = 10, 30, 10_000
t = stats.t.ppf(0.975, df=n - 1)        # 2.045 với n = 30

covered = 0
for _ in range(trials):
    x = rng.normal(true_mean, 2, n)
    half = t * x.std(ddof=1) / np.sqrt(n)
    covered += (x.mean() - half <= true_mean <= x.mean() + half)

print("Tỷ lệ khoảng chứa giá trị thật:", covered / trials)   # ≈ 0.95
```

Tỷ lệ in ra xấp xỉ 0,95. Đó chính xác là ý nghĩa của chữ "95%": một tính chất của **quy trình**, không phải của một khoảng cụ thể.

### 4. Bootstrap CI: khi công thức truyền thống không đủ

Trong Machine Learning, không phải metric nào cũng có công thức khoảng tin cậy đơn giản, ví dụ AUC, F1-score, Brier score hay tỷ số O:E (observed-to-expected). Khi đó, **bootstrap** là một phương pháp rất hữu ích:

1. Có một tập dữ liệu gồm \(n\) quan sát.
2. Lấy mẫu ngẫu nhiên **có hoàn lại** từ tập đó, mỗi mẫu bootstrap cũng có kích thước \(n\).
3. Tính metric trên mẫu mới.
4. Lặp lại 1.000 lần hoặc nhiều hơn.
5. Lấy phân vị 2,5% và 97,5% của các giá trị metric thu được làm khoảng tin cậy 95%.

```
import numpy as np

np.random.seed(42)
data = np.random.normal(10, 2, 1000)

bootstrap_means = []
for _ in range(1000):
    sample = np.random.choice(data, size=len(data), replace=True)
    bootstrap_means.append(sample.mean())

ci = np.percentile(bootstrap_means, [2.5, 97.5])
print("95% Bootstrap CI:", ci)
```

Lưu ý: với dữ liệu có cấu trúc nhóm (nhiều lần khám của cùng một bệnh nhân) hoặc chuỗi thời gian, bootstrap phải giữ nguyên cấu trúc phụ thuộc đó. Lấy mẫu từng hàng độc lập có thể cho khoảng tin cậy hẹp sai lệch.

**Liên hệ nghiên cứu:** trong bài toán dự đoán tử vong ở bệnh nhân ICU, mình dùng bootstrap 1.000 lần theo bệnh nhân để ước lượng độ bất định của AUC, Brier score và tỷ số O:E.

*Xem thêm:* Bootstrap CI trong một nghiên cứu thật, trong bài [Mô hình dự đoán tử vong sepsis suy giảm ra sao sau 12 năm? Kiểm định theo thời gian trên MIMIC-IV](#post-mo-hinh-suy-giam)

Ý tưởng lấy mẫu có hoàn lại cũng xuất hiện trong Bagging (Bootstrap Aggregating) của Ensemble Learning. Hai phương pháp dùng chung một cách lấy mẫu, nhưng mục tiêu khác nhau:

- **Bootstrap CI:** ước lượng độ bất định của một metric.
- **Bagging:** kết hợp nhiều mô hình để cải thiện dự đoán.

*Xem thêm:* Bootstrap trong Bagging, trong bài [Từ một cây quyết định đến cả khu rừng: Decision Tree, Ensemble và SHAP](#post-ensemble-shap)

### 5. So sánh hai mô hình: AUC 0.82 và 0.80 có thực sự khác nhau?

| Mô hình | AUC |
| --- | --- |
| Model A | 0.82 |
| Model B | 0.80 |

Nhìn vào kết quả, Model A có vẻ tốt hơn. Nhưng chênh lệch 0.02 có đủ bằng chứng để kết luận không? Ta cần xét độ bất định của **chênh lệch** AUC. Một cách tiếp cận là **bootstrap ghép cặp**:

1. Lấy một mẫu bootstrap từ tập kiểm tra.
2. Tính AUC của Model A và Model B **trên cùng mẫu đó**.
3. Tính hiệu số \(\Delta AUC = AUC_A - AUC_B\).
4. Lặp lại nhiều lần và xây dựng khoảng tin cậy cho \(\Delta AUC\).

Ghép cặp quan trọng vì hai mô hình được chấm trên cùng bệnh nhân, nên phần lớn dao động ngẫu nhiên triệt tiêu nhau trong hiệu số.

Nếu khoảng tin cậy của chênh lệch không chứa 0, đó là bằng chứng thống kê cho thấy hai mô hình khác nhau. Nhưng không chứa 0 chưa chắc là khác biệt có ý nghĩa thực tế. Ngược lại, nếu khoảng tin cậy chứa 0, ta **cũng chưa thể** kết luận hai mô hình tương đương (xem mục VI.6).

---

## VI. Kiểm định giả thuyết (Hypothesis Testing)

### 1. H₀ và H₁: chúng ta đang cố gắng chứng minh điều gì?

Câu hỏi ở cuối phần V, chênh lệch quan sát được là thật hay chỉ do ngẫu nhiên, cũng là câu hỏi mà kiểm định giả thuyết trả lời. Ta bắt đầu bằng một ví dụ đơn giản hơn. Bạn nhận được một đồng xu và muốn kiểm tra xem nó có cân không. Tung 100 lần, được 65 lần mặt ngửa. Đồng xu có bị lệch không?

Để trả lời, ta đặt hai giả thuyết:

- **Giả thuyết không** (null hypothesis): đồng xu cân bằng, \(H_0: p = 0.5\).
- **Giả thuyết đối** (alternative hypothesis): đồng xu không cân bằng, \(H_1: p \ne 0.5\).

Sau đó xem kết quả quan sát được có **đủ bất thường** nếu \(H_0\) đúng hay không. Đây là nền tảng của kiểm định giả thuyết.

### 2. p-value: một trong những khái niệm bị hiểu sai nhiều nhất

p-value thường bị diễn giải sai thành *"xác suất \(H_0\) đúng"*. Định nghĩa đúng là:

> p-value là xác suất quan sát được kết quả **bằng hoặc cực đoan hơn** kết quả thực tế, **giả sử \(H_0\) đúng**.

Với ví dụ đồng xu, p-value hai phía là:

$$
p = 2\,P(X \ge 65), \quad X \sim \text{Binomial}(100, 0.5) \quad \Rightarrow \quad p \approx 0.0035
$$

p-value nhỏ nghĩa là kết quả 65 lần mặt ngửa rất khó xảy ra nếu đồng xu cân bằng, nên ta bác bỏ \(H_0\) ở mức 0.05.

![Vùng bác bỏ và p-value của phép thử đồng xu](assets/img/posts/xac-suat-va-suy-luan/rejection-region.svg "Hình 5. Nếu đồng xu cân bằng, số mặt ngửa tập trung quanh 50; 65 nằm sâu trong vùng bác bỏ")

Nhưng ta **không thể** nói "\(H_0\) chỉ có 0,35% khả năng đúng". Hãy nhớ lại bài toán xét nghiệm ở phần II:

$$
P(\text{Data} \mid H_0) \ne P(H_0 \mid \text{Data})
$$

Đây chính là lỗi nhầm \(P(+ \mid D)\) với \(P(D \mid +)\), và cũng là điểm khác biệt giữa suy luận frequentist và Bayesian.

### 3. Mức ý nghĩa α, lỗi loại I và lỗi loại II

Khi kiểm định giả thuyết, ta có thể đưa ra quyết định sai theo hai cách:

| Thực tế / Quyết định | Không bác bỏ H₀ | Bác bỏ H₀ |
| --- | --- | --- |
| H₀ đúng | Quyết định đúng | **Lỗi loại I** |
| H₀ sai | **Lỗi loại II** | Quyết định đúng |

- **Mức ý nghĩa:** \(\alpha = P(\text{lỗi loại I})\), thường chọn \(\alpha = 0.05\).
- **Power** của kiểm định: \(1 - \beta\), trong đó \(\beta\) là xác suất mắc lỗi loại II.

Cấu trúc này khá giống confusion matrix trong Machine Learning:

| Kiểm định thống kê | Phân loại |
| --- | --- |
| Lỗi loại I | False positive |
| Lỗi loại II | False negative |
| Bác bỏ đúng | True positive |
| Không bác bỏ đúng | True negative |

Đây là một phép tương đồng hữu ích để ghi nhớ, nhưng hai khái niệm không hoàn toàn đồng nhất về cách xây dựng và diễn giải.

### 4. Những kiểm định thống kê thường gặp

| Kiểm định | Khi nào sử dụng |
| --- | --- |
| z-test | So sánh trung bình hoặc tỷ lệ khi điều kiện xấp xỉ chuẩn phù hợp |
| t-test | So sánh trung bình khi phương sai tổng thể chưa biết |
| Chi-square | Kiểm tra mối liên hệ giữa các biến phân loại |
| Mann–Whitney U | So sánh phân phối hoặc thứ hạng của hai nhóm độc lập |
| Permutation test | Hoán vị nhãn để tạo phân phối dưới H₀; dùng được cho hầu hết trường hợp |

Không có kiểm định nào phù hợp với mọi loại dữ liệu. Ví dụ:

- So sánh tỷ lệ chuyển đổi giữa hai nhóm A/B: kiểm định hai tỷ lệ hoặc chi-square.
- So sánh doanh thu trung bình giữa hai nhóm: t-test, khi các điều kiện phù hợp.
- Dữ liệu lệch mạnh: cân nhắc Mann–Whitney hoặc bootstrap.
- Muốn ít giả định nhất: permutation test.

Lưu ý: Mann–Whitney không mặc nhiên là kiểm định khác biệt trung vị; cách diễn giải phụ thuộc vào hình dạng phân phối của hai nhóm.

**Ví dụ permutation test.** So sánh thời gian ở lại trang (giây) của hai phiên bản giao diện. Ý tưởng: nếu \(H_0\) đúng (hai phiên bản như nhau), thì nhãn A/B chỉ là ngẫu nhiên, nên xáo trộn nhãn cũng không làm thay đổi gì. Ta xáo nhãn nhiều lần để xem chênh lệch quan sát được có hiếm không:

```
import numpy as np

rng = np.random.default_rng(10)
a = rng.exponential(60, 200)           # phiên bản A: trung bình thật 60 giây, dữ liệu lệch phải
b = rng.exponential(70, 200)           # phiên bản B: trung bình thật 70 giây
observed = b.mean() - a.mean()

pooled = np.concatenate([a, b])
diffs = []
for _ in range(10_000):
    rng.shuffle(pooled)                # xáo trộn nhãn A/B
    diffs.append(pooled[200:].mean() - pooled[:200].mean())

p_value = np.mean(np.abs(diffs) >= abs(observed))   # hai phía
print(f"chênh lệch = {observed:.1f} giây, p-value = {p_value:.4f}")
```

Với `seed = 10`, kết quả là chênh lệch khoảng 19,7 giây và p-value ≈ 0,001, nên ta bác bỏ \(H_0\).

Nhưng hãy thử đổi `seed` vài lần: dù chênh lệch **thật** luôn là 10 giây, rất nhiều lần p-value lại lớn hơn 0,05 và ta không phát hiện được khác biệt. Lý do là 200 người mỗi nhóm là quá ít so với độ dao động của dữ liệu thời gian. Đó là bài toán **power** và **cỡ mẫu**, nội dung chính của phần tiếp theo về A/B testing.

Permutation test không cần giả định phân phối chuẩn, nên rất hợp với dữ liệu lệch như thời gian hay doanh thu. Cái giá phải trả là thời gian tính toán.

### 5. Ý nghĩa thống kê khác ý nghĩa thực tế

Giả sử một công ty triển khai mô hình gợi ý sản phẩm mới. Sau khi thử nghiệm trên một triệu người dùng, tỷ lệ chuyển đổi tăng từ 10,00% lên 10,02%. Với cỡ mẫu rất lớn, chênh lệch nhỏ này vẫn có thể **có ý nghĩa thống kê**. Nhưng mức cải thiện 0,02 điểm phần trăm có đáng để đầu tư hàng triệu USD vào hệ thống mới không? Đó là câu hỏi về **ý nghĩa thực tế**.

- **Statistical significance:** sự khác biệt có đủ bằng chứng thống kê hay không?
- **Practical significance:** sự khác biệt có đủ lớn để tạo ra giá trị thực tế hay không?

Trong nghiên cứu AI, đừng chỉ báo cáo p-value. Hãy báo cáo thêm **effect size**, **khoảng tin cậy**, và ngưỡng cải thiện được xem là có ý nghĩa thực tế.

### 6. Không có ý nghĩa thống kê không có nghĩa là hai mô hình bằng nhau

Đây là một lỗi suy luận khá nghiêm trọng. Giả sử so sánh hai mô hình dự đoán bệnh nhân ICU có AUC 0.82 và 0.80, và kiểm định cho \(p = 0.12\). Với mức ý nghĩa 0.05, ta không bác bỏ \(H_0\). Nhưng điều này **không có nghĩa** hai mô hình bằng nhau. Có thể:

- Dữ liệu chưa đủ lớn.
- Metric dao động quá nhiều.
- Khác biệt thật sự nhỏ.
- Phương pháp kiểm định chưa đủ nhạy.

Nếu mục tiêu là chứng minh hai mô hình **tương đương** trong một ngưỡng chấp nhận được, cần một phương pháp khác: **TOST** (two one-sided tests). Ví dụ, nhóm nghiên cứu quy định trước rằng chênh lệch AUC trong khoảng

$$
-\Delta < AUC_A - AUC_B < \Delta
$$

được xem là tương đương về mặt thực tiễn, rồi dùng TOST để kiểm định. Bài ICU của mình dùng đúng cách này với biên \(\Delta = 0.03\). Phần tiếp theo của series sẽ đi sâu vào TOST, power, cỡ mẫu và A/B testing.

---

## VII. Tổng kết và câu hỏi phỏng vấn

### 1. Bảng tổng kết kiến thức

| Khái niệm | Công thức / Ý nghĩa | Lỗi thường gặp |
| --- | --- | --- |
| Xác suất có điều kiện | \(P(A \mid B)\) | Nhầm \(P(A \mid B)\) với \(P(B \mid A)\) |
| Định lý Bayes | Cập nhật prior thành posterior | Bỏ qua base rate |
| Biến ngẫu nhiên | Gán số cho kết quả ngẫu nhiên | Nhầm rời rạc với liên tục |
| Kỳ vọng | \(E[X]\) | Coi kỳ vọng là kết quả của một lần quan sát |
| Phương sai | \(\text{Var}(X)\) | Chỉ nhìn mean mà bỏ qua độ biến động |
| Luật số lớn | Trung bình mẫu hội tụ về kỳ vọng | Nghĩ mẫu lớn nào cũng đại diện tốt |
| CLT | Trung bình mẫu có phân phối gần chuẩn | Nghĩ dữ liệu gốc phải chuẩn |
| Standard error | \(\sigma / \sqrt{n}\) | Nhầm SE với độ lệch chuẩn |
| Khoảng tin cậy | Khoảng ước lượng tham số | Diễn giải sai "xác suất 95%" |
| Bootstrap | Lấy mẫu có hoàn lại | Bỏ qua cấu trúc phụ thuộc của dữ liệu |
| p-value | Xác suất dữ liệu cực đoan nếu H₀ đúng | Coi p-value là xác suất H₀ đúng |
| Lỗi loại I | Bác bỏ H₀ khi H₀ đúng | Không quan tâm chi phí cảnh báo sai |
| Lỗi loại II | Không bác bỏ H₀ khi H₀ sai | Không xét đến power |

### 2. Câu hỏi phỏng vấn thường gặp

1. **Giải thích p-value cho người không chuyên.** Gợi ý: "Nếu thật sự không có khác biệt, thì khả năng thấy một kết quả lệch như thế này là bao nhiêu."
2. **Vì sao xét nghiệm 99% chính xác mà dương tính vẫn có thể chỉ đúng 17%?** Gợi ý: base rate thấp khiến số dương tính giả áp đảo số dương tính thật.
3. **Khoảng tin cậy 95% nghĩa là gì?** Gợi ý: nói về quy trình lặp lại lấy mẫu, không phải xác suất của tham số.
4. **Khi nào dùng bootstrap thay cho công thức?** Gợi ý: khi metric phức tạp (AUC, F1, O:E) hoặc giả định phân phối không đáng tin.
5. **Trong bài toán phát hiện gian lận, lỗi loại I hay loại II tệ hơn?** Gợi ý: không có đáp án chung, phải so chi phí bỏ sót gian lận với chi phí chặn nhầm khách hàng thật.

### 3. Kết luận: thống kê giúp chúng ta suy nghĩ đúng

Một mô hình AI có thể dự đoán rất tốt trên tập kiểm tra, nhưng điều đó chưa đủ để khẳng định nó hoạt động tốt ngoài thực tế. Ta cần:

- **Xác suất** để đánh giá một dự đoán.
- **Phân phối** để hiểu dữ liệu.
- **Luật số lớn và CLT** để hiểu quá trình lấy mẫu.
- **Khoảng tin cậy** để định lượng sự bất định.
- **Kiểm định giả thuyết** để đánh giá bằng chứng.
- **Suy luận Bayes** để cập nhật niềm tin khi có thông tin mới.

Thuật toán chỉ là một phần của AI. Phần còn lại là làm việc với dữ liệu và sự bất định, và đưa ra quyết định khi chúng ta không biết chắc mọi thứ.

<!-- EN -->

## I. You tested positive. How likely is it that you are sick?

Suppose a rare disease affects 1% of the population, and there is a test for it:

- If a person **has the disease**, the test is positive with probability 99% (the sensitivity).
- If a person **does not have the disease**, the test is still positive with probability 5% (a false positive, or false alarm).

**Question:** a person tests positive. What is the probability that they actually have the disease?

Most people guess around **95–99%**. The correct answer is only **16.7%**. Why is intuition so far off?

This post starts from that question and works through the statistics behind how we read results and compare AI models: conditional probability and Bayes' theorem (part II), random variables and common distributions (part III), the law of large numbers and the central limit theorem (part IV), confidence intervals (part V) and hypothesis testing (part VI). The last part sums everything up and adds a few common interview questions.

---

## II. Conditional probability and Bayes' theorem

### 1. Conditional probability: when new information changes the picture

Back to the problem in part I. A hospital tests 10,000 people, and we want the probability that a person is actually sick given that their test is positive. Compare two questions:

- The probability that a person tests positive **given that they are sick**?
- The probability that a person is sick **given that they tested positive**?

The two questions sound alike, but they ask about different quantities. Both are **conditional probabilities**: the probability of an event given that another event has happened.

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

where:

- \(A\): the event whose probability we want.
- \(B\): the event we know has happened.
- \(A \cap B\): both events happen.
- \(P(B)\): the probability of the known condition.

Once we know \(B\) has happened, we no longer care about the whole sample space. We look only at the cases in \(B\), then ask how many of those are also in \(A\).

*Example: 10,000 people tested*

With 1% prevalence, 99% sensitivity and a 5% false positive rate:

| Condition | Positive | Negative | Total |
| --- | --- | --- | --- |
| Sick | 99 | 1 | 100 |
| Healthy | 495 | 9,405 | 9,900 |
| **Total** | **594** | **9,406** | **10,000** |

Out of 10,000 people:

- 100 are sick, and 99 of them test positive.
- 9,900 are healthy, but 495 of them get a false positive.

If a person tests positive, the probability that they are actually sick is:

$$
P(D \mid +) = \frac{99}{594} \approx \boxed{16.67\%}
$$

![A frequency tree for 10,000 people](assets/img/posts/xac-suat-va-suy-luan/bayes-frequency.svg "Figure 1. Of the 594 people who test positive, only 99 are actually sick")

**Checking it with a simulation.** Instead of trusting the formula, create 1 million random people and count:

```
import numpy as np

rng = np.random.default_rng(42)
n = 1_000_000
sick = rng.random(n) < 0.01                      # 1% are sick
positive = np.where(sick,
                    rng.random(n) < 0.99,        # sick: 99% test positive
                    rng.random(n) < 0.05)        # healthy: 5% false positives

print("P(sick | positive) =", sick[positive].mean())
```

It prints roughly **0.167**, just like the table. Change the `seed` and the number moves only slightly around 16.7%.

Even though the test has 99% sensitivity, a person who tests positive has only about a 16.7% chance of being sick in this scenario. The reason is that healthy people are so numerous: even 5% of them (495) outnumber the truly sick (99) five to one.

So a probability always has to be read together with its condition. You cannot look only at the test's accuracy and ignore how common the disease is.

### 2. Bayes' theorem: updating beliefs with new evidence

In data science we often face the reverse problem:

> Having observed an outcome, what is the probability of the cause behind it?

Bayes' theorem answers exactly that:

$$
P(D \mid +) = \frac{P(+ \mid D)\,P(D)}{P(+)}
$$

| Symbol | Meaning | Value |
| --- | --- | --- |
| \(P(D)\) | Prior probability of being sick | 0.01 |
| \(P(+ \mid D)\) | Probability of testing positive if sick | 0.99 |
| \(P(+ \mid \neg D)\) | False positive rate | 0.05 |
| \(P(+)\) | Probability of a positive test | To compute |
| \(P(D \mid +)\) | Probability of being sick after a positive test | What we want |

First, compute the probability of a positive test with the law of total probability:

$$
P(+) = P(+ \mid D)\,P(D) + P(+ \mid \neg D)\,P(\neg D) = 0.99 \times 0.01 + 0.05 \times 0.99 = 0.0594
$$

Then apply Bayes' theorem:

$$
P(D \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} \approx \boxed{16.67\%}
$$

The frequency table and Bayes' formula give the same answer, because Bayes simply reorganizes the numbers in the table to answer a reverse question.

### 3. The base rate fallacy

A common mistake in probabilistic reasoning is to focus on the striking number and forget how common the event was in the first place. In the example above, 99% is the number that grabs attention, but the disease rate is only 1%. That is the **base rate**.

Ignore the base rate and it is easy to conclude that a positive test means a 99% chance of being sick. This is the **base rate fallacy**.

In machine learning it matters most with **imbalanced data**. Take a fraud detection system where:

- 99% of transactions are legitimate.
- 1% are fraudulent.

A model can reach 99% accuracy just by predicting that every transaction is legitimate, while catching no fraud at all. That is why accuracy is not always the right metric.

### 4. The machine learning connection: precision is a Bayes probability

Look at the result again:

$$
P(D \mid +) = \frac{99}{594}
$$

In machine learning this quantity is **precision**, also called the positive predictive value (PPV):

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

Meanwhile, the test's sensitivity is **recall**:

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

The two metrics answer different questions:

| Metric | Question |
| --- | --- |
| Precision | Of the cases the model predicts positive, how many are actually positive? |
| Recall | Of all the truly positive cases, how many does the model catch? |

High recall does not imply high precision. With imbalanced data, a model can catch most positives while also raising a flood of false alarms, exactly like the medical test.

*See also:* accuracy, precision, recall, F1, ROC-AUC and PR-AUC, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

### 5. Prior, likelihood and posterior: the three parts of Bayes' theorem

Bayes' theorem can be read as an inference process in three steps:

| Step | Meaning | In the example |
| --- | --- | --- |
| **Prior** | The initial belief, before any evidence | \(P(D) = 1\%\): the disease rate before testing |
| **Likelihood** | How well the evidence fits the hypothesis | \(P(+ \mid D) = 99\%\): if sick, how likely a positive test is |
| **Posterior** | The belief after observing | \(P(D \mid +) = 16.67\%\): the probability of being sick after the result |

Suppose the person takes a second test. If the two tests are **conditionally independent** given the disease status, and both are positive:

$$
P(D \mid ++) = \frac{P(++ \mid D)\,P(D)}{P(++)}
$$

with \(P(++ \mid D) = 0.99^2\) and \(P(++ \mid \neg D) = 0.05^2\). So:

$$
P(D \mid ++) = \frac{0.99^2 \times 0.01}{0.99^2 \times 0.01 + 0.05^2 \times 0.99} \approx \boxed{79.84\%}
$$

Our belief has changed substantially with more evidence. The posterior after the first test (16.67%) becomes the prior for the second.

But conditional independence does not always hold. If both tests are affected by the same source of error (say, the same sampling mistake), we cannot simply multiply the two likelihoods like this.

In AI, Bayesian thinking shows up in Naive Bayes, Bayesian networks, Bayesian optimization and many other probabilistic reasoning systems.

---

## III. Random variables and common distributions

### 1. What is a random variable?

Once we can compute probabilities, we need a tool to represent the outcomes of random phenomena. That tool is the **random variable**.

Imagine an e-commerce site analyzing customer behavior. Each visit can lead to:

- The customer clicks an ad.
- The customer does not click.
- The customer buys something.
- The customer leaves the site.

A random variable assigns a number to each of these outcomes. There are two main kinds:

A **discrete random variable** takes countable values. For example, let \(X\) be the number of orders a shop receives in an hour:

$$
X \in \{0, 1, 2, 3, \ldots\}
$$

You cannot receive 2.5 orders in an hour.

A **continuous random variable** can take any real value in a range. For example, let \(Y\) be how long a customer stays on the site:

$$
Y \in [0, +\infty)
$$

\(Y\) could be 12.3 seconds, 12.35 seconds or 12.351 seconds.

### 2. Expected value and variance: the average and the spread

The **expected value** is the average you would expect if you repeated the experiment many times. For a discrete variable:

$$
E[X] = \sum_x x\,P(X = x)
$$

For example, suppose orders per hour follow this distribution:

| Orders | Probability |
| --- | --- |
| 0 | 0.2 |
| 1 | 0.3 |
| 2 | 0.3 |
| 3 | 0.2 |

$$
E[X] = 0(0.2) + 1(0.3) + 2(0.3) + 3(0.2) = \boxed{1.5}
$$

So in the long run the system receives 1.5 orders per hour on average.

The **variance** measures the spread around the average:

$$
\text{Var}(X) = E[(X - \mu)^2] = E[X^2] - (E[X])^2
$$

For the example above:

$$
E[X^2] = 0 + 0.3 + 1.2 + 1.8 = 3.3, \qquad \text{Var}(X) = 3.3 - 1.5^2 = 1.05, \qquad \sigma = \sqrt{1.05} \approx 1.025
$$

In practice: two systems can have the same average number of orders, but the one with the larger variance fluctuates more and is harder to predict.

### 3. Common distributions in data science

Each kind of data has its own typical distribution. Choosing the right one helps you build suitable statistical and machine learning models.

| Distribution | Notation | Description | Data science example |
| --- | --- | --- | --- |
| Bernoulli / Binomial | \(X \sim \text{Bernoulli}(p)\) | Success or failure | Whether a user clicks an ad; conversion rate |
| Poisson | \(X \sim \text{Poisson}(\lambda)\) | Number of events in an interval | Orders per hour, requests per minute |
| Normal | \(X \sim N(\mu, \sigma^2)\) | Bell-shaped, symmetric around the mean | Measurement error, noise, the distribution of a sample mean |
| Exponential | \(X \sim \text{Exp}(\lambda)\) | Waiting time between events | Time between two consecutive requests |
| Log-normal | \(\ln X \sim N(\mu, \sigma^2)\) | Right-skewed | Processing time, transaction value, income |

![The shapes of five common distributions](assets/img/posts/xac-suat-va-suy-luan/distributions.svg "Figure 2. Two discrete distributions (bars) and three continuous ones (curves)")

### 4. Why is real data rarely normal?

Textbooks are full of normal distributions. But in real work you will find that most data does not form a neat bell curve.

Consider the incomes of 1,000 people. Most fall in a common range, but a few are extremely high. This produces a **right-skewed distribution**, with:

- **A long tail:** a few observations far larger than the rest.
- **Outliers:** unusual values.
- **Skewness:** the distribution is not symmetric.

**Mean or median?** Suppose five people's incomes are \([8, 9, 10, 11, 100]\):

$$
\bar{x} = \frac{8 + 9 + 10 + 11 + 100}{5} = 27.6, \qquad \text{Median} = 10
$$

The value 100 drags the mean up sharply, while the median still reflects where most of the data sits. So:

- **The mean** works when the data is not too skewed and outliers do not dominate.
- **The median** is usually better when the data is strongly skewed or has outliers.

**The ML connection:** the data's distribution directly affects preprocessing (for example, taking the log of a right-skewed feature), feature engineering, the choice of loss function and how the model is evaluated.

---

## IV. From sample to population: the law of large numbers and the central limit theorem

### 1. Population and sample: what are we really observing?

Part III described the data we have in hand. But that data is almost always only part of what we want to understand. In data science we rarely get all the data about what we study. Say you want the average daily time users spend in an app that has millions of users. Instead, you pick a representative group of users to analyze.

| Concept | Meaning | Symbol |
| --- | --- | --- |
| Population | Everything we want to study |  |
| Sample | The part we select from the population |  |
| Parameter | A quantity describing the population | \(\mu, \sigma\) |
| Statistic | A quantity computed from the sample | \(\bar{x}, s\) |

An important point: \(\mu\) is the true population mean, \(\bar{x}\) is the mean computed from the sample, and in general \(\mu \ne \bar{x}\). We use \(\bar{x}\) to **estimate** \(\mu\).

### 2. The law of large numbers

Imagine tossing a fair coin, \(P(\text{Heads}) = 0.5\). With only 10 tosses you might get 7 heads, a proportion of 0.7. That does not mean the coin is biased. As the number of tosses grows, the observed proportion of heads approaches 0.5.

That is the intuition behind the law of large numbers:

$$
\bar{X}_n \xrightarrow{P} \mu
$$

With enough observations, the sample mean converges to the true expected value (under suitable conditions).

```
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 10000
flips = np.random.binomial(1, 0.5, n)
running_mean = np.cumsum(flips) / np.arange(1, n + 1)

plt.figure(figsize=(10, 5))
plt.plot(running_mean, label="Running mean")
plt.axhline(0.5, linestyle="--", label="True mean")
plt.xlabel("Number of flips")
plt.ylabel("Proportion of heads")
plt.title("Law of Large Numbers")
plt.legend()
plt.show()
```

Run the code and you will see the proportion of heads swing wildly at first, then settle around 0.5.

### 3. The central limit theorem: why sample means tend to be normal

This is one of the most important theorems in statistics.

Imagine server response times follow an exponential distribution: strongly right-skewed, most requests handled fast but a few taking very long. The question is: if we take many samples from this data and compute the mean of each, what does **the distribution of those means** look like?

The **central limit theorem** (CLT) answers: for independent, identically distributed observations with finite mean and variance,

$$
\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} N(0, 1)
$$

That is, for a large enough sample size, the distribution of the sample mean is approximately normal, **even when the original data is not**.

Note: the CLT is about the distribution of the **sample mean**. It does not say the raw data becomes normal.

*Experiment: sampling from an exponential distribution*

```
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
sample_sizes = [1, 5, 30]
num_samples = 10000

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, n in zip(axes, sample_sizes):
    samples = np.random.exponential(scale=1, size=(num_samples, n))
    means = samples.mean(axis=1)
    ax.hist(means, bins=50, density=True)
    ax.set_title(f"Sample size n = {n}")
    ax.set_xlabel("Sample mean")
    ax.set_ylabel("Density")

plt.tight_layout()
plt.show()
```

You will see that:

- With \(n = 1\): the distribution is still clearly right-skewed.
- With \(n = 5\): it starts to look more balanced.
- With \(n = 30\): the distribution of the sample mean is already close to a bell curve.

![The distribution of the sample mean as n grows](assets/img/posts/xac-suat-va-suy-luan/clt.svg "Figure 3. The raw data is right-skewed, but the mean of 30 values is already close to normal and much narrower")

### 4. Standard error: halving the error takes four times the data

The experiment also shows the distribution of the sample mean getting narrower as the sample size grows. That width is measured by the standard deviation of the sample mean, called the **standard error** (SE):

$$
SE = \frac{\sigma}{\sqrt{n}}
$$

The key is the \(\sqrt{n}\) in the denominator. With 100 observations, \(SE = \sigma / 10\). Go up to 400 and \(SE = \sigma / 20\): the error only halves. Therefore:

$$
\boxed{\text{To halve the SE: } n_{\text{new}} = 4\,n_{\text{old}}}
$$

This is why collecting more data does not always bring a proportional improvement.

### 5. When the CLT cannot save us

The CLT is powerful but not magic. Be careful when:

- The sample is small and the original distribution is strongly skewed.
- The data has very heavy tails and infinite variance.
- Observations depend strongly on each other.
- The sample does not represent the population.

A million biased records are not necessarily better than a thousand properly sampled ones.

---

## V. Confidence intervals

### 1. Point estimates and interval estimates

The standard error tells us how much an estimate from a sample moves around. A confidence interval builds that movement into the number we report. Say you want the share of customers who buy after clicking an ad. After collecting data you get \(\hat{p} = 12\%\). That is a **point estimate**.

But is the true rate for all customers exactly 12%? Not necessarily. Another sample might give 11.8%, 12.3% or 11.5%. Instead of a single number, we use an **interval estimate**, for example \(CI_{95\%} = [11.2\%, 12.8\%]\). The interval expresses how uncertain the estimate is.

### 2. The 95% confidence interval formula

When the sample is large enough for a normal approximation, the confidence interval for a mean is usually written:

$$
\bar{x} \pm 1.96\,\frac{s}{\sqrt{n}}
$$

where:

- \(\bar{x}\): the sample mean.
- \(s\): the sample standard deviation.
- \(n\): the sample size.
- 1.96: the normal quantile for a two-sided 95% interval.

Note: this is the normal approximation. With a small sample and unknown population variance, use the Student's t distribution instead of 1.96.

**Example: conversion rate.** A website has 10,000 visits and 1,200 conversions:

$$
\hat{p} = \frac{1200}{10000} = 0.12, \qquad SE = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}} = \sqrt{\frac{0.12 \times 0.88}{10000}} \approx 0.00325
$$

The 95% confidence interval:

$$
0.12 \pm 1.96 \times 0.00325 \quad \Rightarrow \quad \boxed{CI_{95\%} \approx [11.36\%,\ 12.64\%]}
$$

So instead of reporting just a 12% conversion rate, we also report how uncertain that estimate is.

### 3. What a confidence interval really means

This is one of the most misunderstood ideas in statistics. The sentence *"a 95% confidence interval means there is a 95% probability that the true value lies in this interval"* is **not correct** in the frequentist view.

The correct reading:

> If we repeated the sampling and interval-building procedure many times, about 95% of the intervals produced would contain the true parameter.

Imagine building 100 confidence intervals from 100 independent samples. We expect about 95 to contain the true value and about 5 to miss it. The true value is treated as **fixed**; it is the intervals that change, because each sample is different.

![Twenty 95% confidence intervals from twenty samples](assets/img/posts/xac-suat-va-suy-luan/ci-coverage.svg "Figure 4. The true value stays put while the intervals move with each sample; 19 of 20 contain the true value")

**Checking it with a simulation.** Repeat 10,000 times: draw a sample of 30 observations, build a 95% confidence interval, and count how many intervals contain the true value:

```
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
true_mean, n, trials = 10, 30, 10_000
t = stats.t.ppf(0.975, df=n - 1)        # 2.045 for n = 30

covered = 0
for _ in range(trials):
    x = rng.normal(true_mean, 2, n)
    half = t * x.std(ddof=1) / np.sqrt(n)
    covered += (x.mean() - half <= true_mean <= x.mean() + half)

print("Share of intervals containing the true value:", covered / trials)   # ≈ 0.95
```

It prints roughly 0.95. That is exactly what "95%" means: a property of the **procedure**, not of any single interval.

### 4. Bootstrap confidence intervals: when formulas are not enough

In machine learning, many metrics have no simple confidence interval formula: AUC, F1-score, the Brier score or the O:E (observed-to-expected) ratio. The **bootstrap** is very useful here:

1. Start with a dataset of \(n\) observations.
2. Draw a random sample **with replacement**; each bootstrap sample also has size \(n\).
3. Compute the metric on that sample.
4. Repeat 1,000 times or more.
5. Take the 2.5% and 97.5% percentiles of the resulting metric values as the 95% confidence interval.

```
import numpy as np

np.random.seed(42)
data = np.random.normal(10, 2, 1000)

bootstrap_means = []
for _ in range(1000):
    sample = np.random.choice(data, size=len(data), replace=True)
    bootstrap_means.append(sample.mean())

ci = np.percentile(bootstrap_means, [2.5, 97.5])
print("95% Bootstrap CI:", ci)
```

Note: with grouped data (several visits by the same patient) or time series, the bootstrap must preserve that dependence. Resampling individual rows can give misleadingly narrow intervals.

**A research example:** in my ICU mortality project, I used 1,000 patient-level bootstrap resamples to estimate the uncertainty of AUC, the Brier score and the O:E ratio.

*See also:* bootstrap confidence intervals in a real study, in [How sepsis mortality models drift over 12 years: a temporal validation on MIMIC-IV](#post-mo-hinh-suy-giam)

Sampling with replacement also appears in bagging (bootstrap aggregating) in ensemble learning. The two methods share the same sampling idea but serve different goals:

- **Bootstrap CI:** estimate the uncertainty of a metric.
- **Bagging:** combine many models to improve predictions.

*See also:* the bootstrap in bagging, in [From one decision tree to a forest: decision trees, ensembles and SHAP](#post-ensemble-shap)

### 5. Comparing two models: are AUCs of 0.82 and 0.80 really different?

| Model | AUC |
| --- | --- |
| Model A | 0.82 |
| Model B | 0.80 |

Model A looks better. But is a 0.02 gap enough evidence? We need the uncertainty of the **difference** in AUC. One approach is the **paired bootstrap**:

1. Draw one bootstrap sample from the test set.
2. Compute the AUC of model A and model B **on that same sample**.
3. Compute the difference \(\Delta AUC = AUC_A - AUC_B\).
4. Repeat many times and build a confidence interval for \(\Delta AUC\).

Pairing matters because both models are scored on the same patients, so much of the random variation cancels out in the difference.

If the confidence interval of the difference excludes 0, that is statistical evidence that the models differ. But excluding 0 does not guarantee a practically meaningful difference. Conversely, if the interval contains 0, we **still cannot** conclude that the models are equivalent (see section VI.6).

---

## VI. Hypothesis testing

### 1. H₀ and H₁: what are we trying to show?

The question at the end of part V, whether an observed difference is real or just chance, is also the question hypothesis testing answers. We start with a simpler example. You are handed a coin and want to check whether it is fair. You toss it 100 times and get 65 heads. Is it biased?

To answer, set up two hypotheses:

- **The null hypothesis:** the coin is fair, \(H_0: p = 0.5\).
- **The alternative hypothesis:** the coin is not fair, \(H_1: p \ne 0.5\).

Then ask whether the observed result would be **unusual enough** if \(H_0\) were true. This is the foundation of hypothesis testing.

### 2. The p-value: one of the most misunderstood ideas

The p-value is often misread as *"the probability that \(H_0\) is true"*. The correct definition is:

> The p-value is the probability of observing a result **as extreme as or more extreme than** the actual one, **assuming \(H_0\) is true**.

For the coin, the two-sided p-value is:

$$
p = 2\,P(X \ge 65), \quad X \sim \text{Binomial}(100, 0.5) \quad \Rightarrow \quad p \approx 0.0035
$$

A small p-value means 65 heads would be very unlikely with a fair coin, so we reject \(H_0\) at the 0.05 level.

![The rejection region and p-value for the coin test](assets/img/posts/xac-suat-va-suy-luan/rejection-region.svg "Figure 5. With a fair coin, the number of heads clusters around 50; 65 lies deep in the rejection region")

But we **cannot** say "\(H_0\) has only a 0.35% chance of being true". Recall the medical test in part II:

$$
P(\text{Data} \mid H_0) \ne P(H_0 \mid \text{Data})
$$

This is the same mistake as confusing \(P(+ \mid D)\) with \(P(D \mid +)\), and it is also the dividing line between frequentist and Bayesian inference.

### 3. Significance level α, type I and type II errors

A hypothesis test can reach the wrong decision in two ways:

| Reality / Decision | Do not reject H₀ | Reject H₀ |
| --- | --- | --- |
| H₀ true | Correct | **Type I error** |
| H₀ false | **Type II error** | Correct |

- **Significance level:** \(\alpha = P(\text{type I error})\), usually set to \(\alpha = 0.05\).
- **Power** of the test: \(1 - \beta\), where \(\beta\) is the probability of a type II error.

This structure looks a lot like a confusion matrix in machine learning:

| Hypothesis testing | Classification |
| --- | --- |
| Type I error | False positive |
| Type II error | False negative |
| Correct rejection | True positive |
| Correct non-rejection | True negative |

It is a useful analogy for remembering, but the two ideas are not identical in how they are built and interpreted.

### 4. Common statistical tests

| Test | When to use it |
| --- | --- |
| z-test | Compare means or proportions when a normal approximation is reasonable |
| t-test | Compare means when the population variance is unknown |
| Chi-square | Test the association between categorical variables |
| Mann–Whitney U | Compare the distributions or ranks of two independent groups |
| Permutation test | Shuffle labels to build the distribution under H₀; works in most situations |

No test fits every kind of data. For example:

- Comparing conversion rates between groups A and B: a two-proportion test or chi-square.
- Comparing average revenue between two groups: a t-test, when its conditions hold.
- Strongly skewed data: consider Mann–Whitney or the bootstrap.
- Wanting as few assumptions as possible: a permutation test.

Note: Mann–Whitney is not automatically a test of a difference in medians; how to interpret it depends on the shapes of the two distributions.

**A permutation test example.** Compare time on page (seconds) for two versions of an interface. The idea: if \(H_0\) is true (the versions are the same), the A/B labels are arbitrary, so shuffling them should change nothing. We shuffle the labels many times to see whether the observed difference is rare:

```
import numpy as np

rng = np.random.default_rng(10)
a = rng.exponential(60, 200)           # version A: true mean 60 s, right-skewed data
b = rng.exponential(70, 200)           # version B: true mean 70 s
observed = b.mean() - a.mean()

pooled = np.concatenate([a, b])
diffs = []
for _ in range(10_000):
    rng.shuffle(pooled)                # shuffle the A/B labels
    diffs.append(pooled[200:].mean() - pooled[:200].mean())

p_value = np.mean(np.abs(diffs) >= abs(observed))   # two-sided
print(f"difference = {observed:.1f} s, p-value = {p_value:.4f}")
```

With `seed = 10` the result is a difference of about 19.7 seconds with a p-value of about 0.001, so we reject \(H_0\).

But try changing the `seed` a few times: even though the **true** difference is always 10 seconds, the p-value is often above 0.05 and we fail to detect it. The reason is that 200 people per group is too few given how much time-on-page data varies. That is a question of **power** and **sample size**, the main topic of the next part on A/B testing.

A permutation test assumes no normal distribution, so it suits skewed data such as time or revenue well. The price is computation time.

### 5. Statistical significance is not practical significance

Suppose a company launches a new product recommendation model. After testing on a million users, the conversion rate rises from 10.00% to 10.02%. With such a large sample, this tiny difference can still be **statistically significant**. But is a 0.02 percentage-point improvement worth millions of dollars invested in a new system? That is a question of **practical significance**.

- **Statistical significance:** is there enough statistical evidence of a difference?
- **Practical significance:** is the difference big enough to create real value?

In AI research, do not report only p-values. Report the **effect size**, the **confidence interval**, and the threshold of improvement that counts as practically meaningful.

### 6. "Not significant" does not mean two models are equal

This is a serious reasoning error. Suppose you compare two ICU prediction models with AUCs of 0.82 and 0.80, and the test gives \(p = 0.12\). At the 0.05 level we do not reject \(H_0\). But that **does not mean** the models are equal. It could be that:

- There is not enough data.
- The metric varies too much.
- The true difference is small.
- The test is not sensitive enough.

If the goal is to show that two models are **equivalent** within an acceptable margin, you need a different method: **TOST** (two one-sided tests). For example, the team fixes in advance that an AUC difference within

$$
-\Delta < AUC_A - AUC_B < \Delta
$$

counts as practically equivalent, then uses TOST to test it. My ICU study used exactly this approach with a margin of \(\Delta = 0.03\). The next part of this series goes deeper into TOST, power, sample size and A/B testing.

---

## VII. Summary and interview questions

### 1. Summary table

| Concept | Formula / meaning | Common mistake |
| --- | --- | --- |
| Conditional probability | \(P(A \mid B)\) | Confusing \(P(A \mid B)\) with \(P(B \mid A)\) |
| Bayes' theorem | Updates a prior into a posterior | Ignoring the base rate |
| Random variable | Assigns a number to a random outcome | Mixing up discrete and continuous |
| Expected value | \(E[X]\) | Treating it as the result of a single observation |
| Variance | \(\text{Var}(X)\) | Looking only at the mean and ignoring the spread |
| Law of large numbers | The sample mean converges to the expected value | Thinking any large sample is representative |
| CLT | The sample mean is approximately normal | Thinking the raw data must be normal |
| Standard error | \(\sigma / \sqrt{n}\) | Confusing SE with the standard deviation |
| Confidence interval | An interval estimate of a parameter | Misreading "95% probability" |
| Bootstrap | Resampling with replacement | Ignoring dependence in the data |
| p-value | Probability of data this extreme if H₀ is true | Treating it as the probability that H₀ is true |
| Type I error | Rejecting H₀ when it is true | Ignoring the cost of false alarms |
| Type II error | Not rejecting H₀ when it is false | Ignoring power |

### 2. Common interview questions

1. **Explain a p-value to a non-specialist.** Hint: "If there really were no difference, how likely would we be to see a result this far off?"
2. **Why can a 99%-accurate test be right only 17% of the time when it says positive?** Hint: a low base rate makes false positives outnumber true positives.
3. **What does a 95% confidence interval mean?** Hint: talk about repeating the sampling procedure, not the probability of the parameter.
4. **When would you use the bootstrap instead of a formula?** Hint: when the metric is complex (AUC, F1, O:E) or the distributional assumptions are doubtful.
5. **In fraud detection, is a type I or type II error worse?** Hint: there is no universal answer; compare the cost of missing fraud with the cost of blocking a genuine customer.

### 3. Conclusion: statistics helps us think correctly

An AI model can predict very well on a test set, but that is not enough to say it works well in the real world. We need:

- **Probability** to evaluate a prediction.
- **Distributions** to understand the data.
- **The law of large numbers and the CLT** to understand sampling.
- **Confidence intervals** to quantify uncertainty.
- **Hypothesis testing** to weigh evidence.
- **Bayesian inference** to update beliefs with new information.

Algorithms are only one part of AI. The rest is working with data and uncertainty, and making decisions when we cannot be sure of everything.
