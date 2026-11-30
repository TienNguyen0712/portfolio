---
category: "mlops"
date: { "vi": "18/10/2026", "en": "Oct 18, 2026" }
title: { "vi": "Xác suất dự đoán có đáng tin? Calibration, CITL và ECE", "en": "Can you trust predicted probabilities? Calibration, CITL and ECE" }
description: { "vi": "Xác suất mô hình còn đáng tin cậy trong tương lai?", "en": "Will the model's probabilities stay trustworthy in the future?" }
tags: { "vi": ["Calibration", "Xác suất", "Đánh giá"], "en": ["Calibration", "Probability", "Evaluation"] }
views: 2
---

Ở những bài trước, ta đã đi qua các phương pháp phát hiện dữ liệu thay đổi và xem sự thay đổi đó ảnh hưởng thế nào đến hiệu suất của mô hình. Bài này chuyển sang chính xác suất mà mô hình dự đoán: liệu các xác suất đó có còn đáng tin trong tương lai hay không? Một mô hình có thể xếp hạng bệnh nhân tốt nhưng vẫn đưa ra xác suất sai lệch, nên ta cần những công cụ riêng để kiểm tra. Bài viết đi qua calibration curve, calibration intercept và slope, CITL và ECE, kèm cách đọc từng chỉ số.

## Calibration: Dự đoán đúng chưa đủ. Xác suất còn phải đáng tin

Như ở bài trước, ta dùng ví dụ dự đoán nguy cơ tái nhập viện trong 30 ngày. Giả sử mô hình có AUC khá cao, 0.8. Con số này chỉ cho biết mô hình phân biệt được bệnh nhân có nguy cơ tái nhập viện cao hơn với bệnh nhân có nguy cơ thấp hơn. Nó chưa cho biết các tỷ lệ phần trăm mà mô hình dự đoán chính xác đến đâu.

**Điều này đặt ra câu hỏi:** trong nhóm bệnh nhân có xác suất dự đoán khoảng 0.8, biến cố có thực sự xảy ra ở gần 80% số người hay không?

Nếu tỷ lệ thực tế chỉ là 50%, mô hình có thể đang quá tự tin. Đây là vấn đề **hiệu chỉnh xác suất** (calibration).

Về mặt lý tưởng, một mô hình được hiệu chuẩn thỏa mãn:

$$
\[
P(Y=1\mid \hat p=p)=p
\]
$$

Trong đó:

- \(Y\) là kết quả thực tế.
- \(\hat p\) là xác suất dự đoán.
- \(p\) là một mức xác suất cụ thể.

Trong thực tế, dữ liệu hữu hạn khiến ta không thể kiểm tra điều kiện này tại từng giá trị xác suất riêng lẻ. Vì vậy, chúng ta sử dụng các phương pháp xấp xỉ như calibration curve, calibration intercept, calibration slope và ECE.

**Lưu ý:** như đoạn đầu đã nói, cần phân biệt rõ hai khái niệm:

- **Discrimination**: mô hình có xếp người nguy cơ cao lên trên người nguy cơ thấp không?
- **Calibration**: xác suất dự đoán có phù hợp với tần suất thực tế không?

> Một mô hình có thể xếp hạng tốt nhưng chưa chắc đã dự đoán xác suất chính xác.

### Calibration curve: Biểu đồ theo dõi xác suất của mô hình

Biểu đồ này trả lời câu hỏi: **khi mô hình dự đoán một mức xác suất, thì trong các trường hợp nhận mức xác suất đó, kết quả có thực sự xảy ra với tỷ lệ tương ứng không?**

- Trục x: Xác suất trung bình mô hình dự đoán
- Trục y: Tỷ lệ sự kiện quan sát được

Đường lý tưởng là đường chéo y = x. Trên đường này, xác suất dự đoán và tỷ lệ thực tế bằng nhau.

![Calibration curve với ba trường hợp](assets/img/posts/xac-suat-du-doan/calibration-curve.svg "Hình 1. Calibration curve: lý tưởng, overprediction và underprediction")


Có ba trường hợp thường gặp:

- Nằm gần đường lý tưởng: xác suất dự đoán tương đối phù hợp với tần suất quan sát.
- Nằm dưới đường lý tưởng: mô hình thường dự đoán xác suất cao hơn tỷ lệ thực tế (overprediction).
- Nằm trên đường lý tưởng: mô hình thường dự đoán xác suất thấp hơn tỷ lệ thực tế (underprediction).

Ví dụ, tại vùng xác suất dự đoán trung bình 0,70, nếu tỷ lệ sự kiện thực tế chỉ là 0,50, mô hình đang dự đoán cao hơn thực tế khoảng 20 điểm phần trăm ở vùng đó.

**Lưu ý:** một calibration curve gập ghềnh không nhất thiết chứng minh mô hình kém. Các bin có ít quan sát có thể tạo ra tỷ lệ thực tế rất nhiễu. Vì vậy cần xem số mẫu trong mỗi bin, đồng thời vẽ thêm khoảng tin cậy quanh đường cong, tính theo cách phù hợp với cấu trúc dữ liệu.

### Calibration intercept và calibration slope: Hai chỉ số cho biết mô hình sai theo cách nào

Nếu calibration hỏi "xác suất có đáng tin không", thì calibration intercept và calibration slope giúp ta chẩn đoán hai dạng sai lệch quan trọng.

**Calibration intercept: mô hình dự đoán quá cao hay quá thấp?**

Với mô hình dự đoán xác suất nhị phân, ta ước lượng mô hình hiệu chuẩn tiêu chuẩn sau:

$$
\[
\operatorname{logit}P(Y=1)
=\alpha+\beta\operatorname{logit}(\hat p)
\]
$$

Trong đó:

- \(\alpha\): calibration intercept.
- \(\beta\): calibration slope.
- \(\hat p\): xác suất do mô hình ban đầu dự đoán.
- \(\operatorname{logit}(p)=\ln\left(\frac{p}{1-p}\right)\).

Intercept cho biết mô hình có xu hướng dự đoán nguy cơ cao hơn hay thấp hơn mức quan sát được, trong khuôn khổ dạng mô hình tiêu chuẩn này.

Nếu:

- Intercept gần 0: không có sai lệch tổng thể rõ rệt theo mô hình hiệu chuẩn.
- Intercept âm: thường biểu thị mô hình dự đoán quá cao về mặt tổng thể.
- Intercept dương: thường biểu thị mô hình dự đoán quá thấp về mặt tổng thể.

Cách đọc dấu như trên áp dụng cho mô hình hiệu chuẩn logistic tiêu chuẩn, trong đó slope được ước lượng đồng thời. Nó không thay thế việc xem calibration curve.

Ví dụ, mô hình dự đoán nguy cơ trung bình 20%, nhưng tỷ lệ biến cố thực tế chỉ 12%. Đây là dấu hiệu mô hình đang dự đoán nguy cơ cao hơn mức quan sát được trong quần thể đang xét.

Tuy nhiên, không nên kết luận chỉ từ trung bình xác suất rằng calibration intercept chắc chắn âm, bởi intercept trong mô hình hiệu chuẩn còn phụ thuộc vào slope và phân phối các xác suất dự đoán.

### Calibration slope: Mức độ cực đoan của dự đoán có phù hợp không?

Calibration slope kiểm tra liệu các dự đoán nguy cơ thấp và cao có bị đẩy ra quá xa hay bị co lại quá mức hay không.

Trong mô hình hiệu chuẩn lý tưởng:

$$
\[
\alpha=0,\qquad \beta=1
\]
$$

Hãy hình dung mô hình dự đoán nguy cơ 80% cho một nhóm người có nguy cơ cao, nhưng dữ liệu thực tế cho thấy nguy cơ của nhóm tương ứng thấp hơn đáng kể. Đồng thời, mô hình lại dự đoán nguy cơ quá thấp cho những người có nguy cơ thấp. Đây là kiểu sai lệch có thể dẫn tới slope nhỏ hơn 1.

Diễn giải thường gặp:

| Calibration slope | Ý nghĩa thường gặp                                                       |
| ----------------- | ------------------------------------------------------------------------ |
| \(\beta\approx1\) | Độ phân tán của dự đoán tương đối phù hợp                                |
| \(\beta<1\)       | Dự đoán thường quá cực đoan; có thể là dấu hiệu overfitting              |
| \(\beta>1\)       | Dự đoán có thể chưa đủ phân biệt về mức độ nguy cơ; cần xem xét bối cảnh |

Slope nhỏ hơn 1 thường gặp khi mô hình quá khớp với dữ liệu huấn luyện. Nhưng slope lớn hơn 1 không tự động chứng minh mô hình bị underfitting; thay đổi quần thể và các vấn đề về phân phối dữ liệu cũng có thể ảnh hưởng.

### Ví dụ: Intercept và slope nói lên hai điều khác nhau

Giả sử mô hình có:

- Calibration intercept = −0,4.
- Calibration slope = 0,65.

Ta có hai dấu hiệu:

1. Intercept âm gợi ý mức nguy cơ dự đoán đang cao hơn mức phù hợp với dữ liệu đánh giá.
2. Slope thấp hơn 1 cho thấy các xác suất dự đoán có thể quá cực đoan, chẳng hạn dự đoán nguy cơ cao quá cao và nguy cơ thấp quá thấp.

Đây là hai chiều sai lệch khác nhau. Một mô hình có thể có intercept gần 0 nhưng slope thấp hơn 1, hoặc slope gần 1 nhưng intercept lệch khỏi 0. Vì vậy, không thể đánh giá đầy đủ hiệu chuẩn bằng một con số duy nhất.

## CITL (Calibration-in-the-large): Đánh giá sai lệch tổng thể

Intercept và slope ở phần trước được ước lượng cùng lúc. CITL, viết tắt của calibration-in-the-large, là một cách khác để đánh giá sai lệch hiệu chuẩn tổng thể.

Với mô hình dự đoán xác suất nhị phân, CITL thường được ước lượng bằng cách giữ hệ số của dự đoán ban đầu cố định ở 1 và chỉ ước lượng hệ số chặn:

$$
\[
\operatorname{logit}P(Y=1)
=\alpha_{\mathrm{CITL}}+\operatorname{logit}(\hat p)
\]
$$

Giá trị lý tưởng:

$$
\[
\alpha_{\mathrm{CITL}}=0
\]
$$

CITL khác với calibration intercept trong mô hình ước lượng đồng thời cả intercept và slope. Sự khác biệt này rất quan trọng trong nghiên cứu, bởi hai đại lượng không nhất thiết bằng nhau.

Ví dụ dễ hiểu:

Một mô hình được phát triển tại quần thể A, nơi tỷ lệ biến cố là 10%. Khi triển khai tại quần thể B, tỷ lệ biến cố tăng lên 18%, nhưng mối quan hệ giữa các yếu tố dự báo và nguy cơ vẫn tương đối ổn định.

Trong trường hợp này, mô hình có thể cần điều chỉnh intercept để phản ánh nguy cơ nền mới, thay vì phải huấn luyện lại toàn bộ mô hình.

Đây là lý do CITL hữu ích: nó giúp nhận diện trường hợp sai lệch nguy cơ nền có thể là vấn đề chính.

**Điểm cần thận trọng:** tỷ lệ biến cố thay đổi không đủ để kết luận rằng chỉ cần chỉnh intercept. Phải kiểm tra thêm slope, calibration curve và hiệu năng phân biệt.

## ECE (Expected Calibration Error): Đánh giá sai lệch theo từng nhóm

CITL nhìn vào sai lệch trên toàn bộ dữ liệu. ECE thì chia nhỏ ra: đây là một metric tóm tắt sai lệch hiệu chuẩn bằng cách chia các dự đoán thành những nhóm xác suất rồi so sánh xác suất trung bình với tỷ lệ kết quả thực tế trong từng nhóm.

Giả sử ta chia dự đoán thành \(M\) nhóm. ECE thường được tính như sau:

$$
\[
ECE=\sum_{m=1}^{M}
\frac{|B_m|}{N}
\left|\operatorname{acc}(B_m)
-\operatorname{conf}(B_m)\right|
\]
$$

Trong đó:

- \(B_m\): nhóm dự đoán thứ \(m\).
- \(\operatorname{acc}(B_m)\): tỷ lệ kết quả dương tính quan sát được trong nhóm.
- \(\operatorname{conf}(B_m)\): xác suất dự đoán trung bình của nhóm.
- \(|B_m|/N\): tỷ trọng mẫu trong nhóm.

Với phân loại nhị phân, công thức này dùng xác suất dự đoán của lớp dương tính và tỷ lệ nhãn dương tính thực tế trong từng nhóm.

Ví dụ:

| Nhóm | Xác suất dự đoán trung bình | Tỷ lệ thực tế | Sai lệch tuyệt đối |
| ---- | --------------------------- | ------------- | ------------------ |
| A    | 10%                         | 12%           | 2 điểm %           |
| B    | 30%                         | 25%           | 5 điểm %           |
| C    | 70%                         | 60%           | 10 điểm %          |

Nếu ba nhóm có cùng số mẫu:

$$
\[
ECE=\frac{0,02+0,05+0,10}{3}
\approx0,0567
\]
$$

ECE xấp xỉ 5,67 điểm phần trăm.

ECE có ưu điểm gì?

- Dễ giải thích.
- Có thể dùng để theo dõi hiệu chuẩn theo thời gian.
- Hữu ích khi cần một chỉ số tóm tắt duy nhất.

ECE có những hạn chế nào?

- Thứ nhất, ECE phụ thuộc vào cách chia nhóm. Thay đổi số nhóm hoặc ranh giới các nhóm có thể làm kết quả thay đổi.
- Thứ hai, ECE có thể che giấu sai lệch cục bộ. Hai mô hình có cùng ECE vẫn có thể sai lệch rất khác nhau ở vùng xác suất thấp hoặc cao.
- Thứ ba, ECE có thể đánh giá thấp sai lệch khi số lượng mẫu hạn chế, do ước lượng tỷ lệ thực tế trong từng nhóm không ổn định.

Vì vậy, không nên báo cáo ECE một mình. Hãy kết hợp với calibration curve, calibration intercept, slope và khoảng tin cậy.

<!-- EN -->

In the earlier posts we looked at methods for spotting data shift and at how a shift affects model performance. This post turns to the probabilities themselves: will the probabilities the model predicts still be trustworthy in the future? A model can rank patients well and still give probabilities that are off, so we need separate tools to check them. The post covers the calibration curve, the calibration intercept and slope, CITL and ECE, and how to read each one.

## Calibration: being right is not enough. The probabilities must be trustworthy too

As in the previous post, we use the prediction of 30-day hospital readmission as the running example. Say a model has a high AUC of 0.8. That only tells us the model separates patients at higher risk of readmission from those at lower risk. It does not tell us how accurate the predicted percentages are.

**This raises a question:** among patients with a predicted probability of about 0.8, does the event actually happen in close to 80% of them?

If the real rate is only 50%, the model may be overconfident. This is the problem of **probability calibration**.

Ideally, a calibrated model satisfies:

$$
\[
P(Y=1\mid \hat p=p)=p
\]
$$

Where:

- \(Y\) is the actual outcome.
- \(\hat p\) is the predicted probability.
- \(p\) is a specific probability level.

In practice, finite data means we cannot check this condition at every single probability value. So we use approximate methods such as the calibration curve, calibration intercept, calibration slope and ECE.

**Note:** as mentioned above, we need to keep two ideas apart:

- **Discrimination**: does the model rank high-risk people above low-risk people?
- **Calibration**: do the predicted probabilities match the observed frequencies?

> A model can rank well and still not predict accurate probabilities.

### Calibration curve: a chart that tracks the model's probabilities

It answers the question: **when the model predicts a given probability, does the outcome really happen at that rate in the cases that received it?**

- x-axis: the mean probability predicted by the model
- y-axis: the observed event rate

The ideal line is the diagonal y = x. On this line, the predicted probability equals the observed rate.

![Calibration curve with three cases](assets/img/posts/xac-suat-du-doan/calibration-curve.svg "Figure 1. Calibration curve: ideal, overprediction and underprediction")


There are three common patterns:

- Close to the ideal line: predicted probabilities roughly match the observed frequencies.
- Below the ideal line: the model tends to predict higher probabilities than the observed rate (overprediction).
- Above the ideal line: the model tends to predict lower probabilities than the observed rate (underprediction).

For example, in the region where the mean predicted probability is 0.70, if the observed event rate is only 0.50, the model is predicting about 20 percentage points too high in that region.

**Note:** a bumpy calibration curve does not by itself prove the model is poor. Bins with few observations can produce very noisy observed rates. So check the sample count in each bin, and add confidence intervals around the curve that fit the structure of the data.

### Calibration intercept and calibration slope: two numbers that show how the model is wrong

If calibration asks "can the probabilities be trusted?", the calibration intercept and calibration slope help diagnose two important kinds of error.

**Calibration intercept: does the model predict too high or too low?**

For a model that predicts binary probabilities, we estimate the following standard calibration model:

$$
\[
\operatorname{logit}P(Y=1)
=\alpha+\beta\operatorname{logit}(\hat p)
\]
$$

Where:

- \(\alpha\): calibration intercept.
- \(\beta\): calibration slope.
- \(\hat p\): the probability predicted by the original model.
- \(\operatorname{logit}(p)=\ln\left(\frac{p}{1-p}\right)\).

The intercept tells us whether the model tends to predict risks that are higher or lower than the observed level, given the standard model form.

If:

- The intercept is close to 0: no clear overall bias under the calibration model.
- The intercept is negative: usually means the model predicts too high overall.
- The intercept is positive: usually means the model predicts too low overall.

These sign readings apply to the standard logistic calibration model, where the slope is estimated at the same time. They do not replace looking at the calibration curve.

For example, the model predicts a mean risk of 20%, but the observed event rate is only 12%. This is a sign that the model predicts a higher risk than what is observed in the population under study.

However, we should not conclude from the mean probability alone that the calibration intercept must be negative, because the intercept in the calibration model also depends on the slope and on the distribution of the predicted probabilities.

### Calibration slope: is the spread of the predictions right?

The calibration slope checks whether low and high risk predictions are pushed too far apart or squeezed too close together.

In the ideal calibration model:

$$
\[
\alpha=0,\qquad \beta=1
\]
$$

Imagine the model predicts 80% for a high-risk group, but the data show that the real risk of that group is clearly lower. At the same time, the model predicts risks that are too low for low-risk people. This kind of error can lead to a slope below 1.

Common readings:

| Calibration slope | Common meaning                                                              |
| ----------------- | --------------------------------------------------------------------------- |
| \(\beta\approx1\) | The spread of the predictions is about right                                |
| \(\beta<1\)       | Predictions are often too extreme; may be a sign of overfitting             |
| \(\beta>1\)       | Predictions may not separate risk levels enough; the context needs a look   |

A slope below 1 is common when the model overfits the training data. But a slope above 1 does not automatically prove underfitting; a change in population and other problems in the data distribution can also affect it.

### Example: intercept and slope say two different things

Suppose the model has:

- Calibration intercept = −0.4.
- Calibration slope = 0.65.

We get two signals:

1. The negative intercept suggests the predicted risk level is higher than what fits the evaluation data.
2. The slope below 1 shows the predicted probabilities may be too extreme, for example high risks predicted too high and low risks predicted too low.

These are two different directions of error. A model can have an intercept close to 0 but a slope below 1, or a slope close to 1 but an intercept away from 0. So calibration cannot be fully assessed with a single number.

## CITL (calibration-in-the-large): measuring overall bias

The intercept and slope in the previous section are estimated together. CITL, short for calibration-in-the-large, is another way to measure overall calibration bias.

For a model that predicts binary probabilities, CITL is usually estimated by fixing the coefficient of the original prediction at 1 and estimating only the intercept:

$$
\[
\operatorname{logit}P(Y=1)
=\alpha_{\mathrm{CITL}}+\operatorname{logit}(\hat p)
\]
$$

Ideal value:

$$
\[
\alpha_{\mathrm{CITL}}=0
\]
$$

CITL is different from the calibration intercept in the model that estimates the intercept and the slope together. This difference matters in research, because the two quantities are not necessarily equal.

A simple example:

A model is developed in population A, where the event rate is 10%. When it is deployed in population B, the event rate rises to 18%, but the relationship between the predictors and the risk stays fairly stable.

In this case, the model may only need an intercept adjustment to reflect the new baseline risk, instead of a full retrain.

This is why CITL is useful: it helps identify cases where a shift in baseline risk may be the main problem.

**A point of caution:** a change in the event rate is not enough to conclude that adjusting the intercept is all that is needed. You also have to check the slope, the calibration curve and discrimination performance.

## ECE (Expected Calibration Error): measuring the error group by group

CITL looks at the bias across all the data. ECE breaks it down: it is a metric that summarizes calibration error by splitting the predictions into probability groups and comparing the mean predicted probability with the observed outcome rate in each group.

Suppose we split the predictions into \(M\) groups. ECE is usually computed as:

$$
\[
ECE=\sum_{m=1}^{M}
\frac{|B_m|}{N}
\left|\operatorname{acc}(B_m)
-\operatorname{conf}(B_m)\right|
\]
$$

Where:

- \(B_m\): the \(m\)-th prediction group.
- \(\operatorname{acc}(B_m)\): the observed rate of positive outcomes in the group.
- \(\operatorname{conf}(B_m)\): the mean predicted probability of the group.
- \(|B_m|/N\): the share of the sample in the group.

For binary classification, this formula uses the predicted probability of the positive class and the observed rate of positive labels in each group.

Example:

| Group | Mean predicted probability | Observed rate | Absolute error |
| ----- | -------------------------- | ------------- | -------------- |
| A     | 10%                        | 12%           | 2 pp           |
| B     | 30%                        | 25%           | 5 pp           |
| C     | 70%                        | 60%           | 10 pp          |

If the three groups have the same sample size:

$$
\[
ECE=\frac{0,02+0,05+0,10}{3}
\approx0,0567
\]
$$

ECE is about 5.67 percentage points.

What are the strengths of ECE?

- Easy to explain.
- Can be used to track calibration over time.
- Useful when you need a single summary number.

What are the limits of ECE?

- First, ECE depends on how the groups are split. Changing the number of groups or their boundaries can change the result.
- Second, ECE can hide local errors. Two models with the same ECE can still be wrong in very different ways in the low or high probability range.
- Third, ECE can underestimate the error when the sample is small, because the observed rate in each group is not stable.

So do not report ECE on its own. Combine it with the calibration curve, calibration intercept, slope and confidence intervals.
