---
category: "ml"
date: { "vi": "14/10/2026", "en": "Oct 14, 2026" }
title: { "vi": "Phương pháp đánh giá mô hình Học máy", "en": "Methods for evaluating machine learning models" }
description: { "vi": "Cách xác định một mô hình học máy hoạt động hiệu quả khi thực hiện bài toán", "en": "How to tell whether a machine learning model works well for its task." }
tags: { "vi": ["Đánh giá", "Học máy", "Metric"], "en": ["Evaluation", "Machine learning", "Metrics"] }
views: 15
---

## Tổng quan

Trong thực tế có rất nhiều bài toán học máy khác nhau, chẳng hạn dự đoán một tin nhắn có phải spam hay không, hay phân biệt các loài hoa. Dù là bài toán nào, sau khi huấn luyện xong ta đều phải trả lời một câu hỏi: làm sao biết mô hình có thực sự dự đoán tốt?

Câu hỏi đó thật ra gồm nhiều câu hỏi nhỏ hơn:

- Mô hình dự đoán đúng bao nhiêu phần trăm?
- Mô hình có bỏ sót nhãn xấu nào không?
- Mô hình có đánh dấu nhầm nhãn nào không?
- Mô hình có hoạt động tốt trên dữ liệu mới hay không?
- Khi thay đổi dữ liệu, kết quả có ổn định không?

Không có một metric (thang đo) nào trả lời được tất cả những câu hỏi này. Vì vậy, bài viết này đi qua các metric cho từng loại bài toán (phân loại, hồi quy, phân cụm, xếp hạng), cách dùng cross-validation để kiểm tra độ ổn định của kết quả, và cách chọn metric phù hợp với mục tiêu của một dự án thực tế. Cuối bài có một ví dụ về phát hiện gian lận và danh sách những sai lầm thường gặp khi đánh giá mô hình.

## Quy trình đánh giá một mô hình học máy

Học máy có rất nhiều dạng bài toán khác nhau như:

- Phân loại (classification): tin nhắn spam hay không spam, bộ dữ liệu Titanic, ...
- Hồi quy (regression): giá nhà, nhiệt độ, ...
- Phân cụm (clustering): gom nhóm dữ liệu khi không có nhãn sẵn, thuộc nhóm học không giám sát.
- Xếp hạng và gợi ý (ranking, recommendation): sắp xếp kết quả theo mức độ liên quan hoặc hữu ích.

Ngoài ra còn có các bài toán đặc thù khác. Mỗi loại bài toán cần những metric đánh giá riêng.

Dù là loại bài toán nào, quy trình đánh giá đều bắt đầu giống nhau: chia tập dữ liệu thành các tập nhỏ hơn, mỗi tập có một vai trò riêng trong quá trình huấn luyện và đánh giá mô hình.

| Tập dữ liệu | Mục đích                                                      | Có dùng để cập nhật trọng số mô hình?  |
| ----------- | ------------------------------------------------------------- | -------------------------------------- |
| Training    | Học các tham số của mô hình                                   | Có                                     |
| Validation  | Chọn thuật toán, siêu tham số, ngưỡng dự đoán                 | Thông thường không trực tiếp           |
| Test        | Đánh giá cuối cùng trên dữ liệu chưa dùng để lựa chọn mô hình | Không                                  |

**Lưu ý quan trọng:** Nếu bạn liên tục thử nghiệm trên tập test rồi điều chỉnh mô hình dựa trên kết quả đó, tập test dần trở thành dữ liệu phục vụ việc lựa chọn mô hình. Khi ấy, kết quả đánh giá cuối cùng có thể lạc quan hơn thực tế. Với dữ liệu chuỗi thời gian, cần chia dữ liệu theo thời gian thay vì chia ngẫu nhiên một cách máy móc.

## 1. Classification: Đánh giá bài toán phân loại

Đây là nhóm metric quan trọng nhất cần nắm vững vì chúng xuất hiện rất thường xuyên trong học máy, khai phá dữ liệu và học sâu.

Để dễ hiểu, ta sẽ sử dụng xuyên suốt một ví dụ:

Một mô hình AI dự đoán khách hàng có rời bỏ dịch vụ hay không. Ta quy ước:

- **Positive (P):** Khách hàng sẽ rời bỏ dịch vụ.
- **Negative (N):** Khách hàng không rời bỏ dịch vụ.

Sau khi chạy mô hình trên 100 khách hàng, ta có kết quả như sau.

### Confusion Matrix: Ma trận nhầm lẫn

- **TP (True Positive)**: Dự đoán rời bỏ và thực tế rời bỏ _(30)_
- **FP (False Positive)**: Dự đoán rời bỏ nhưng thực tế không _(10)_
- **TN (True Negative)**: Dự đoán không rời bỏ và thực tế không rời bỏ _(40)_
- **FN (False Negative)**: Dự đoán không rời bỏ nhưng thực tế có rời bỏ _(20)_

![Ma trận nhầm lẫn với ví dụ khách hàng rời bỏ](assets/img/posts/phuong-phap-danh-gia/confusion-matrix.svg "Hình 1. Ma trận nhầm lẫn: Precision đọc theo hàng, Recall đọc theo cột, Accuracy là đường chéo")


Điểm cần nhớ: FP và FN là hai loại lỗi khác nhau, và chi phí của chúng phụ thuộc vào ứng dụng.

Ví dụ, trong phát hiện gian lận, bỏ sót giao dịch gian lận có thể rất tốn kém. Trong hệ thống lọc thư, đánh dấu nhầm email công việc quan trọng thành spam cũng có thể gây hậu quả lớn.

### Accuracy: Độ chính xác tổng thể

Accuracy cho biết tỷ lệ dự đoán đúng trên toàn bộ mẫu.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

Với ví dụ trên:

$$
Accuracy=\frac{40+30}{100} = 0.70 = 70\%
$$

Nghĩa là mô hình dự đoán đúng cho 70 trên 100 khách hàng.

**Ưu điểm**

- Dễ hiểu, dễ tính.
- Phù hợp khi các lớp tương đối cân bằng và chi phí các loại lỗi không quá khác biệt.

**Nhược điểm:** Accuracy có thể gây hiểu lầm nghiêm trọng khi dữ liệu mất cân bằng. Accuracy cao chưa chắc mô hình đã tốt (ví dụ phát hiện gian lận ở cuối bài cho thấy rõ điều này). Vì vậy ta cần thêm những metric nhìn vào từng loại lỗi, bắt đầu với Precision.

### Precision: Độ chính xác của các dự đoán Positive

> Trong tất cả các trường hợp mô hình dự đoán là Positive, bao nhiêu là thực sự Positive?

$$
\[
Precision=\frac{TP}{TP+FP}
\]
$$

Áp dụng ví dụ:

$$
\[
Precision=\frac{30}{30+10}=75\%
\]
$$

Trong 40 khách hàng được dự đoán sẽ rời bỏ, chỉ có 30 người thực sự rời bỏ.

**Khi nào cần Precision cao?**

- Hệ thống phát hiện gian lận, khi việc chặn nhầm giao dịch hợp lệ rất tốn kém.
- Hệ thống gắn cờ nội dung vi phạm, khi cảnh báo sai ảnh hưởng đến người dùng.
- Hệ thống gợi ý khách hàng cần được nhân viên liên hệ, khi nguồn lực chăm sóc có hạn.

Precision cao giúp giảm tỷ lệ dự đoán Positive sai, nhưng không đảm bảo mô hình phát hiện được tất cả các trường hợp Positive.

### Recall: Độ bao phủ các trường hợp Positive

> Trong tất cả các trường hợp thực sự Positive, mô hình phát hiện được bao nhiêu?

Recall còn được gọi là Sensitivity hoặc True Positive Rate (TPR).

$$
\[
Recall=\frac{TP}{TP+FN}
\]
$$

Áp dụng ví dụ:

$$
\[
Recall=\frac{30}{30+20}=60\%
\]
$$

Có 50 khách hàng thực sự rời bỏ, nhưng mô hình chỉ phát hiện được 30 người.

**Khi nào cần Recall cao?**

- Sàng lọc bệnh: hạn chế bỏ sót người có nguy cơ.
- Phát hiện gian lận: hạn chế giao dịch gian lận lọt qua.
- Phát hiện sự cố an ninh mạng: hạn chế bỏ sót cuộc tấn công.

Recall cao không có nghĩa mô hình luôn chính xác. Mô hình có thể tăng Recall bằng cách dự đoán Positive nhiều hơn, nhưng điều đó thường làm tăng FP.

### F1-score: Cân bằng Precision và Recall

$$
F1-score là trung bình điều hòa của Precision và Recall:
\[
F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}
\]
$$

Thay số:

$$
\[
F1=2\cdot\frac{0.75\cdot0.60}{0.75+0.60}
\approx0.667
\]
$$

Vậy F1-score xấp xỉ 66,7%.

F1-score có đặc điểm quan trọng: nếu một trong hai giá trị Precision hoặc Recall thấp, F1 sẽ bị kéo xuống đáng kể.

**Khi nào dùng F1?**

- Khi cả việc bỏ sót Positive và dự đoán nhầm Positive đều đáng quan tâm.
- Khi muốn tóm tắt Precision và Recall bằng một con số.
- Khi đánh giá phân loại với dữ liệu mất cân bằng, đặc biệt nếu quan tâm đến lớp thiểu số.

Tuy nhiên, F1 không tính trực tiếp True Negative và không phản ánh chi phí kinh doanh cụ thể của từng loại lỗi.

### Specificity: Khả năng nhận diện Negative

Specificity còn được gọi là True Negative Rate (TNR):

$$
\[
Specificity=\frac{TN}{TN+FP}
\]
$$

$$
Với ví dụ:
\[
Specificity=\frac{40}{40+10}=80\%
\]
$$

Nghĩa là mô hình nhận diện đúng 80% khách hàng thực sự không rời bỏ.
Metric này thường quan trọng trong các hệ thống sàng lọc, chẩn đoán và phát hiện bất thường, khi cần đánh giá đồng thời khả năng phát hiện Positive và khả năng loại trừ Negative.

Một cặp metric đáng nhớ:

- Recall = TPR: phát hiện được bao nhiêu Positive thật.
- Specificity = TNR: nhận diện được bao nhiêu Negative thật.

Từ Specificity có thể suy ra FPR:

$$
\[
FPR=1-Specificity=\frac{FP}{FP+TN}
\]
$$

FPR (False Positive Rate) đo tỷ lệ Negative bị dự đoán nhầm thành Positive.

### Balanced Accuracy

Khi dữ liệu mất cân bằng, Balanced Accuracy là một lựa chọn hữu ích:

$$
\[
BalancedAccuracy=\frac{Recall+Specificity}{2}
\]
$$

Với ví dụ trên:

$$
\[
BalancedAccuracy=\frac{0.60+0.80}{2}=70\%
\]
$$

Khác với Accuracy thông thường, metric này cho trọng số ngang nhau đối với tỷ lệ nhận diện đúng của hai lớp trong bài toán nhị phân.

## Các metric nâng cao trong Classification

Các metric ở trên đều tính trên nhãn cuối cùng, tức là sau khi đã chọn một ngưỡng. Phần này xét những metric dùng trực tiếp xác suất mà mô hình dự đoán, cùng với cách tổng hợp metric khi có nhiều lớp.

### ROC-AUC

Một mô hình phân loại thường dự đoán xác suất, chẳng hạn:

- Khách hàng A: xác suất rời bỏ 0,92.
- Khách hàng B: xác suất rời bỏ 0,65.
- Khách hàng C: xác suất rời bỏ 0,15.

Để biến xác suất thành nhãn, ta cần chọn một ngưỡng. Nếu ngưỡng là 0,5 thì xác suất từ 0,5 trở lên được dự đoán là Positive.

Nhưng điều gì xảy ra nếu đổi ngưỡng từ 0,5 sang 0,3 hoặc 0,8?

- Ngưỡng thấp hơn thường làm Recall tăng nhưng có thể khiến FP tăng.
- Ngưỡng cao hơn thường làm Precision tăng nhưng có thể khiến FN tăng.

ROC-AUC đánh giá khả năng phân biệt hai lớp của mô hình trên nhiều ngưỡng khác nhau.

Đường ROC biểu diễn:

- Trục X: False Positive Rate.
- Trục Y: True Positive Rate (Recall).

AUC là diện tích dưới đường ROC.

| ROC-AUC    | Diễn giải khái quát                                           |
| ---------- | ------------------------------------------------------------- |
| 1,0        | Phân biệt hoàn hảo trên tập dữ liệu đánh giá                  |
| Khoảng 0,9 | Khả năng phân biệt rất tốt trong nhiều bối cảnh               |
| Khoảng 0,7 | Có khả năng phân biệt nhưng còn hạn chế                       |
| 0,5        | Tương đương xếp hạng ngẫu nhiên trong điều kiện thông thường  |
| Dưới 0,5   | Có thể đảo ngược thứ tự dự đoán; cần kiểm tra mô hình và nhãn |

Các khoảng trên chỉ mang tính tham khảo, không phải chuẩn đánh giá chung cho mọi lĩnh vực.

**Cách hiểu xác suất rất quan trọng:** ROC-AUC có thể diễn giải là xác suất một mẫu Positive ngẫu nhiên được mô hình xếp hạng cao hơn một mẫu Negative ngẫu nhiên, với cách xử lý phù hợp cho các trường hợp hòa điểm.

ROC-AUC không cho biết ngưỡng nào tối ưu, cũng không đảm bảo xác suất dự đoán đã được hiệu chỉnh tốt.

### Precision–Recall Curve và PR-AUC

- Precision–Recall Curve biểu diễn Precision theo Recall khi thay đổi threshold.
- PR-AUC thường được quan tâm khi lớp Positive hiếm, ví dụ:
  - Giao dịch gian lận.
  - Lỗi máy móc hiếm gặp.
  - Phát hiện sự kiện bất thường.
  - Phát hiện bệnh có tỷ lệ mắc thấp.

Khi tỷ lệ Positive rất thấp, ROC-AUC đôi khi trông khá tốt ngay cả khi số lượng cảnh báo sai là đáng kể. Precision–Recall giúp đánh giá trực tiếp hơn mối quan hệ giữa chất lượng cảnh báo và khả năng tìm được Positive.

Cần phân biệt Average Precision (AP) với cách tính diện tích hình học PR-AUC bằng nội suy hình thang: chúng có liên quan nhưng không phải lúc nào cũng bằng nhau.

### Log Loss: Đánh giá xác suất dự đoán

Accuracy chỉ quan tâm nhãn cuối cùng, trong khi Log Loss đánh giá chất lượng xác suất.

Với phân loại nhị phân:
\[
LogLoss=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
\]

Trong đó:

- \(y_i\in\{0,1\}\): nhãn thực tế.
- \(p_i\): xác suất mô hình dự đoán cho lớp Positive.
- \(N\): số mẫu.

Ví dụ, một trường hợp thực sự Positive:

- Mô hình A dự đoán xác suất 0,90.
- Mô hình B dự đoán xác suất 0,60.

Cả hai đều dự đoán đúng nhãn nếu dùng threshold 0,5. Nhưng A có Log Loss thấp hơn đối với mẫu này vì đưa ra xác suất phù hợp hơn với kết quả thực tế.

Ngược lại, mô hình dự đoán 0,99 nhưng thực tế là Negative sẽ bị phạt mạnh.

Nên dùng Log Loss khi chất lượng xác suất có ý nghĩa, chẳng hạn định giá rủi ro, dự báo xác suất khách hàng rời bỏ hoặc các hệ thống ra quyết định dựa trên xác suất.

*Xem thêm:* Log Loss chính là cross-entropy, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### Brier Score

Brier Score là sai số bình phương trung bình giữa xác suất dự đoán và nhãn thực tế:

$$
\[
Brier=\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2
\]
$$

Với phân loại nhị phân, giá trị càng thấp càng tốt; bằng 0 là dự đoán xác suất hoàn hảo trên các mẫu được đánh giá.

Brier Score cũng đánh giá chất lượng xác suất nhưng sử dụng bình phương sai số thay vì hàm logarit. Do đó, Brier Score phạt các dự đoán sai theo cách khác với Log Loss.

*Xem thêm:* cách đánh giá độ tin cậy của xác suất dự đoán, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### Macro, Micro và Weighted F1

Khi phân loại nhiều lớp, ví dụ phân loại ảnh thành mèo, chó và chim, cách tổng hợp metric rất quan trọng.
Giả sử tập dữ liệu có:

- 900 ảnh mèo.
- 90 ảnh chó.
- 10 ảnh chim.

Có ba cách tính phổ biến:

| Cách tính   | Nguyên tắc                              | Khi nào hữu ích?                            |
| ----------- | --------------------------------------- | ------------------------------------------- |
| Macro F1    | Tính F1 từng lớp rồi lấy trung bình đều | Quan tâm mọi lớp ngang nhau                 |
| Weighted F1 | Lấy trung bình F1 theo số mẫu từng lớp  | Muốn phản ánh phân bố lớp                   |
| Micro F1    | Gộp TP, FP, FN của các lớp rồi tính F1  | Quan tâm hiệu quả tổng hợp trên các dự đoán |

Trong bài toán phân loại đơn nhãn nhiều lớp, Micro F1 bằng Accuracy khi tính trên cùng tập dữ liệu và các dự đoán đều thuộc đúng một lớp. Đây không phải tính chất đúng cho mọi bài toán đa nhãn.

Kinh nghiệm: Nếu lớp chim chỉ chiếm 1% dữ liệu nhưng rất quan trọng, đừng chỉ báo cáo Weighted F1. Hãy xem thêm F1 của từng lớp và Macro F1.

## 2. Regression: Các metric đánh giá bài toán hồi quy

Khác với Classification, Regression dự đoán giá trị số liên tục. Do đó, chúng ta cần đo khoảng cách giữa giá trị dự đoán và giá trị thực tế.

Giả sử mô hình dự đoán giá nhà với dữ liệu sau:

| Căn nhà | Giá thực tế | Giá dự đoán | Sai số \(y-\hat y\) |
| ------- | ----------- | ----------- | ------------------- |
| A       | 100         | 110         | -10                 |
| B       | 200         | 190         | 10                  |
| C       | 300         | 330         | -30                 |
| D       | 400         | 370         | 30                  |

Đơn vị có thể là triệu đồng hoặc một đơn vị giá giả định, miễn là các giá trị cùng đơn vị.

### MAE (Mean Absolute Error)

MAE là trung bình của trị tuyệt đối sai số.

$$
\[MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat y_i|\]
$$

$$
\[
MAE=\frac{10+10+30+30}{4}=20
\]
$$

Mô hình có sai số tuyệt đối trung bình là 20 đơn vị giá.

**Ưu điểm**

- Dễ hiểu, cùng đơn vị với giá trị cần dự đoán.
- Ít nhạy cảm với sai số cực lớn hơn MSE và RMSE.
- Phù hợp khi muốn đo mức sai lệch điển hình.

**Nhược điểm**

- Không phạt sai số lớn mạnh như MSE.
- Không thể hiện trực tiếp hướng sai lệch: dự đoán cao hay thấp.

### MSE (Mean Squared Error)

MSE là trung bình bình phương sai số:

$$
\[
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat y_i)^2
\]
$$

$$
\[
MSE=\frac{10^2+10^2+30^2+30^2}{4}=500
\]
$$

MSE bằng 500 đơn vị bình phương.

**Điểm đặc biệt:** việc bình phương sai số khiến những dự đoán lệch rất xa bị phạt mạnh hơn.

Ví dụ, sai số 10 đóng góp \(100\), trong khi sai số 100 đóng góp \(10.000\).

Khi nào dùng MSE? Khi sai số lớn cần bị phạt mạnh, chẳng hạn trong một số bài toán dự báo và khi tối ưu mô hình bằng hàm mất mát bình phương.

### RMSE (Root Mean Squared Error)

RMSE là căn bậc hai của MSE:

$$
\[
RMSE=\sqrt{MSE}
\]
$$

Trong ví dụ:

$$
\[
RMSE=\sqrt{500}\approx22.36
\]
$$

RMSE có cùng đơn vị với biến mục tiêu nên thường dễ diễn giải hơn MSE.
So sánh với MAE:

- MAE = 20.
- RMSE ≈ 22,36.

RMSE lớn hơn MAE trong ví dụ này vì những sai số lớn được nhấn mạnh thông qua phép bình phương.
Khi nào nên dùng RMSE? Khi muốn một metric có cùng đơn vị với biến cần dự đoán nhưng vẫn nhạy với sai số lớn.

### R²: Hệ số xác định

R² so sánh mức sai số của mô hình với mức biến thiên của dữ liệu thực tế quanh giá trị trung bình.

$$
\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}
\]
$$

Trong đó \(\bar y\) là trung bình các giá trị thực tế.
Cách hiểu:

- \(R^2=1\): dự đoán hoàn hảo trên tập dữ liệu đánh giá.
- \(R^2=0\): mô hình có tổng bình phương sai số bằng mô hình luôn dự đoán giá trị trung bình trên tập đó.
- \(R^2<0\): mô hình có tổng bình phương sai số lớn hơn phương án dự đoán trung bình.

Một hiểu lầm thường gặp là R² luôn nằm trong khoảng 0 đến 1. Thực tế, trên dữ liệu đánh giá độc lập, R² có thể âm.

Cũng cần nhớ: R² không phải tỷ lệ phần trăm dự đoán đúng, và R² cao không đảm bảo sai số tuyệt đối đủ nhỏ cho ứng dụng thực tế.

### MAPE (Mean Absolute Percentage Error)

MAPE đo sai số tuyệt đối theo tỷ lệ phần trăm:

$$
\[
MAPE=\frac{100\%}{N}
\sum_{i=1}^{N}\left|\frac{y_i-\hat y_i}{y_i}\right|
\]
$$

- Ưu điểm là dễ diễn giải theo phần trăm. Tuy nhiên, MAPE gặp vấn đề khi giá trị thực tế bằng 0 và có thể trở nên cực lớn khi giá trị thực tế rất gần 0.
- Ngoài ra, MAPE có thể gây khó khăn khi so sánh các bài toán có nhiều giá trị nhỏ.

### So sánh các metric Regression

| Metric | Đo lường                                  | Đặc điểm chính                       | Càng tốt khi    |
| ------ | ----------------------------------------- | ------------------------------------ | --------------- |
| MAE    | Sai số tuyệt đối trung bình               | Dễ hiểu, ít nhạy với ngoại lệ hơn    | Càng thấp       |
| MSE    | Sai số bình phương trung bình             | Phạt mạnh sai số lớn                 | Càng thấp       |
| RMSE   | Căn bậc hai của MSE                       | Cùng đơn vị với mục tiêu             | Càng thấp       |
| R²     | So sánh sai số với biến thiên của dữ liệu | Có thể âm                            | Thường càng cao |
| MAPE   | Sai số phần trăm tuyệt đối                | Có vấn đề với giá trị thực tế bằng 0 | Càng thấp       |

Khi báo cáo kết quả hồi quy, nên kết hợp ít nhất một metric sai số và một metric tương đối như R² nếu phù hợp.

## 3. Clustering: Đánh giá bài toán phân cụm

Clustering có một điểm khác biệt cơ bản: thường không có nhãn chuẩn để so sánh trực tiếp với dự đoán.

Ví dụ, ta có dữ liệu hành vi của 1.000 khách hàng và muốn chia họ thành 4 nhóm. Làm sao biết kết quả phân cụm tốt?

Có hai trường hợp:

- Không có nhãn chuẩn: đánh giá cấu trúc các cụm bằng những metric nội tại.
- Có nhãn tham chiếu độc lập: có thể so sánh các cụm với nhãn đó bằng metric ngoại tại.

### Silhouette Score

Silhouette đo mức độ một điểm dữ liệu phù hợp với cụm của nó so với các cụm lân cận.

$$
\[
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
\]
$$

Trong đó:

- \(a(i)\): khoảng cách trung bình từ điểm \(i\) đến các điểm khác trong cùng cụm.
- \(b(i)\): khoảng cách trung bình nhỏ nhất từ điểm \(i\) đến một cụm khác.

Silhouette nằm trong khoảng từ -1 đến 1.

| Giá trị | Cách diễn giải |
| --- | --- |
| Gần 1 | Điểm thường nằm gần cụm của mình và xa cụm khác |
| Gần 0 | Điểm nằm gần ranh giới giữa các cụm |
| Gần -1 | Điểm có thể phù hợp với một cụm khác hơn |

Silhouette trung bình cao thường gợi ý cụm được phân tách tốt theo khoảng cách đã chọn. Tuy nhiên, nó không chứng minh các cụm có ý nghĩa về mặt kinh doanh.

### Davies–Bouldin Index (DBI)

DBI đánh giá mức độ tương tự giữa các cụm dựa trên độ phân tán nội cụm và khoảng cách giữa các cụm.

- Giá trị thấp thường tốt hơn.
- Giá trị cao thường cho thấy các cụm kém tách biệt hoặc có độ phân tán lớn.

DBI không có một ngưỡng tốt/xấu phổ quát. Nên so sánh các mô hình trên cùng dữ liệu, cùng cách tiền xử lý và cùng khoảng cách.

### Calinski–Harabasz Index

Calinski–Harabasz Index so sánh độ phân tán giữa các cụm với độ phân tán bên trong cụm, có điều chỉnh theo số cụm và số điểm dữ liệu.

- Giá trị cao thường cho thấy cụm gọn và tách biệt hơn theo tiêu chí của metric.
- Giá trị không thể được diễn giải độc lập như một xác suất hay phần trăm chất lượng.

### Các metric khi có nhãn tham chiếu

Nếu đã có nhãn tham chiếu đáng tin cậy, có thể sử dụng:

- Adjusted Rand Index (ARI): so sánh cách các cặp điểm được gom chung hoặc tách riêng, có hiệu chỉnh theo mức đồng thuận ngẫu nhiên.
- Normalized Mutual Information (NMI): đo mức thông tin chung giữa phân cụm và nhãn tham chiếu, được chuẩn hóa.
- Homogeneity và Completeness: lần lượt xem xét mỗi cụm có tập trung vào một lớp tham chiếu và mỗi lớp tham chiếu có được gom tập trung vào một cụm hay không.

Các metric này có giá trị cao thường cho thấy mức độ phù hợp tốt hơn với nhãn tham chiếu, nhưng kết quả còn phụ thuộc cách chuẩn hóa và dữ liệu cụ thể.

**Lưu ý:** Cụm có Silhouette cao không nhất thiết là cụm tốt nhất về mặt ứng dụng. Ví dụ, phân khúc khách hàng còn cần kiểm tra tính dễ hiểu, khả năng hành động và giá trị kinh doanh của từng nhóm.

## 4. Ranking và Recommendation: Đánh giá hệ thống xếp hạng

Với hệ thống tìm kiếm và gợi ý, đầu ra là một danh sách đã được sắp xếp. Metric phân loại thông thường không phản ánh đầy đủ chất lượng của danh sách đó, vì thứ tự của các kết quả rất quan trọng.

### Precision@K và Recall@K

- Precision@K: tỷ lệ mục liên quan trong K mục đầu tiên.
- Recall@K: tỷ lệ mục liên quan được tìm thấy trong K mục đầu tiên so với toàn bộ mục liên quan.
  Ví dụ: hệ thống gợi ý 5 phim, trong đó 3 phim đúng là người dùng thích, và người dùng chỉ có đúng 3 phim liên quan trong toàn bộ kho:
  $$
  \[
  Precision@5=\frac{3}{5}=0.6
  \]
  $$
  $$
  \[
  Recall@5=\frac{3}{3}=1.0
  \]
  $$
  Hệ thống tìm thấy toàn bộ phim liên quan, nhưng cũng đưa ra hai phim không liên quan.

### MAP (Mean Average Precision)

Average Precision thường đánh giá chất lượng và thứ tự của các kết quả liên quan trong một danh sách. MAP là trung bình Average Precision qua nhiều truy vấn hoặc người dùng.

MAP hữu ích khi muốn đánh giá chất lượng xếp hạng của nhiều truy vấn thay vì chỉ một danh sách.

### NDCG (Normalized Discounted Cumulative Gain)

NDCG xét cả mức độ liên quan và vị trí xuất hiện. Kết quả liên quan xuất hiện ở đầu danh sách được ưu tiên hơn kết quả ở cuối danh sách.

NDCG đặc biệt hữu ích khi nhãn liên quan có nhiều mức, chẳng hạn:

- 0: không liên quan.
- 1: ít liên quan.
- 2: khá liên quan.
- 3: rất liên quan.

Với công cụ tìm kiếm và hệ thống gợi ý, đây thường là góc nhìn thực tế hơn so với chỉ đếm số mục liên quan.

*Xem thêm:* cách áp dụng các metric xếp hạng (kèm MRR) cho hệ thống truy xuất, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

## 5. Cross-validation: Các phương pháp đánh giá độ ổn định

Một metric tốt trên một lần chia dữ liệu chưa chắc phản ánh chính xác khả năng tổng quát hóa của mô hình.

Ví dụ, mô hình đạt Accuracy 92% trên lần chia thứ nhất nhưng chỉ 78% trên lần chia thứ hai. Điều này có thể cho thấy kết quả phụ thuộc khá nhiều vào cách lấy mẫu.

Cross-validation giúp đánh giá sự biến động đó.

### K-Fold Cross-Validation

Lấy ví dụ 5-Fold Cross-Validation: chia dữ liệu thành 5 phần, lần lượt dùng 1 phần để đánh giá và 4 phần còn lại để huấn luyện. Mỗi phần (fold) được dùng làm tập đánh giá đúng một lần.

![Sơ đồ 5-Fold Cross-Validation](assets/img/posts/phuong-phap-danh-gia/kfold.svg "Hình 2. 5-Fold Cross-Validation: mỗi phần làm tập đánh giá đúng một lần")


Giả sử Accuracy thu được qua 5 fold là:

$$
\[
90\%,\ 92\%,\ 88\%,\ 91\%,\ 89\%
\]
$$

$$
Accuracy trung bình:
\[
\overline{Accuracy}=\frac{90+92+88+91+89}{5}=90\%
\]
$$

Độ lệch chuẩn mẫu của 5 kết quả này xấp xỉ 1,58 điểm phần trăm.

Ta có thể báo cáo: Accuracy trung bình 90%, độ lệch chuẩn mẫu khoảng 1,58 điểm phần trăm.

Kết quả này cung cấp nhiều thông tin hơn một con số Accuracy 90% từ một lần chia dữ liệu duy nhất.

Tuy nhiên, độ lệch chuẩn thấp không đảm bảo mô hình tốt; nó chỉ cho biết kết quả qua các fold tương đối ổn định trong thiết lập đánh giá đó.

### Các phương pháp chia dữ liệu khác

| Phương pháp       | Khi nào sử dụng?                                               |
| ----------------- | -------------------------------------------------------------- |
| Hold-out          | Dữ liệu đủ lớn, cần cách đánh giá đơn giản                     |
| K-Fold            | Muốn đánh giá ổn định hơn trên nhiều lần chia                  |
| Stratified K-Fold | Phân loại có phân bố lớp cần được giữ tương đối đồng đều       |
| Group K-Fold      | Nhiều mẫu thuộc cùng người dùng, bệnh nhân, thiết bị hoặc nhóm |
| Time Series Split | Dự báo dữ liệu theo thời gian                                  |
| Leave-One-Out     | Dữ liệu nhỏ, chấp nhận chi phí huấn luyện cao                  |

Một lỗi rất nghiêm trọng: nếu cùng một bệnh nhân xuất hiện ở cả tập train và test, mô hình có thể nhận ra đặc trưng của bệnh nhân thay vì học quy luật cần thiết. Với dữ liệu có cấu trúc nhóm, phải chia theo nhóm phù hợp.

Với bài toán dự báo theo thời gian, việc dùng dữ liệu tương lai để huấn luyện rồi đánh giá trên quá khứ có thể gây rò rỉ thông tin. Quy trình đánh giá phải mô phỏng đúng thời điểm mà mô hình được triển khai.

## 6. Overfitting và Underfitting: Đánh giá khả năng tổng quát hóa

Cross-validation cho biết kết quả có ổn định hay không. Để biết mô hình học chưa đủ hay học quá mức, ta so sánh lỗi trên tập train với lỗi trên tập validation. Underfitting và overfitting là hai hiện tượng cần hiểu trước khi kết luận mô hình nào tốt hơn.

### Underfitting: Học chưa đủ

Mô hình quá đơn giản để nắm bắt quy luật của dữ liệu.

- Lỗi trên train cao.
- Lỗi trên validation thường cũng cao.
- Có thể cần mô hình phù hợp hơn hoặc đặc trưng tốt hơn.

### Overfitting: Học quá mức

Mô hình ghi nhớ cả nhiễu hoặc đặc điểm riêng của dữ liệu huấn luyện.

- Lỗi trên train rất thấp.
- Lỗi trên validation cao hơn đáng kể.
- Có thể cần regularization, dữ liệu tốt hơn hoặc giảm độ phức tạp mô hình.

### Good generalization: Tổng quát hóa tốt

Mô hình học được quy luật có ích và hoạt động tốt trên dữ liệu chưa thấy.

- Lỗi train thấp.
- Lỗi validation cũng thấp.
- Khoảng cách giữa hai kết quả thường hợp lý.

## Làm thế nào để chọn metric phù hợp với bài toán?

Sau khi đi qua từng nhóm metric, bảng dưới đây tổng hợp những lựa chọn bạn có thể cân nhắc khi xây dựng dự án thực tế.

| Bài toán | Metric nên cân nhắc | Lý do |
| --- | --- | --- |
| Phân loại thông thường | Accuracy, F1, Confusion Matrix | Xem tổng thể và từng loại lỗi |
| Phát hiện gian lận | Precision, Recall, PR-AUC | Quan tâm lớp gian lận và cảnh báo sai |
| Sàng lọc bệnh | Recall, Specificity | Cân bằng bỏ sót và dương tính giả |
| Phân loại mất cân bằng | Macro F1, PR-AUC, Balanced Accuracy | Tránh để lớp đa số chi phối |
| Dự đoán xác suất | Log Loss, Brier Score, Calibration | Đánh giá chất lượng xác suất |
| Dự đoán giá nhà | MAE, RMSE, R² | Đo sai số và khả năng giải thích biến thiên |
| Dự báo doanh thu | MAE, RMSE, MASE hoặc metric theo mục tiêu | Đánh giá sai số dự báo và baseline |
| Phân cụm | Silhouette, DBI, ARI nếu có nhãn tham chiếu | Đánh giá cấu trúc hoặc mức phù hợp với nhãn |
| Tìm kiếm, gợi ý | NDCG@K, Recall@K, MAP | Xem chất lượng và thứ tự kết quả |
| Nhận diện đối tượng | IoU, mAP | Đánh giá vị trí và khả năng phát hiện đối tượng |

Lưu ý rằng bảng này là hướng dẫn lựa chọn ban đầu, không phải danh sách bắt buộc. Metric cuối cùng phải phù hợp với mục tiêu ứng dụng và cách thức đánh giá được xác định trước.

## Ví dụ thực tế: Xây dựng hệ thống phát hiện gian lận

Giả sử bạn xây dựng mô hình phát hiện giao dịch gian lận cho một ngân hàng.

Tập test gồm 10.000 giao dịch:

- 100 giao dịch gian lận.
- 9.900 giao dịch hợp lệ.

Mô hình phát hiện đúng 80 giao dịch gian lận và cảnh báo nhầm 120 giao dịch hợp lệ.

Khi đó:

- TP = 80.
- FN = 20.
- FP = 120.
- TN = 9.780.

Ta tính được:

$$
\[
Accuracy=\frac{80+9780}{10000}=98.6\%
\]
$$

$$
\[
Precision=\frac{80}{80+120}=40\%
\]
$$

$$
\[
Recall=\frac{80}{80+20}=80\%
\]
$$

$$
\[
F1=\frac{2(0.4)(0.8)}{0.4+0.8}
\approx53.3\%
\]
$$

Mô hình có Accuracy 98,6%, nghe có vẻ rất tốt. Nhưng Precision chỉ 40%, nghĩa là trong 200 giao dịch bị cảnh báo, chỉ có 80 giao dịch thực sự gian lận.

Đồng thời, mô hình vẫn bỏ sót 20 giao dịch gian lận.

Nên cải thiện như thế nào?

Không nên chỉ tìm cách tăng Accuracy. Thay vào đó, cần xác định:

1. Chi phí bỏ sót giao dịch gian lận là bao nhiêu?
2. Chi phí kiểm tra một giao dịch hợp lệ bị cảnh báo nhầm là bao nhiêu?
3. Nhân viên có đủ khả năng xử lý số lượng cảnh báo không?
4. Có thể điều chỉnh threshold để đạt sự cân bằng phù hợp không?
5. Hiệu quả có duy trì trên dữ liệu ở những thời điểm tiếp theo không?

Nếu mô hình tạo ra xác suất đáng tin cậy, ta có thể chọn threshold dựa trên chi phí sai lầm hoặc yêu cầu vận hành. Sau đó đánh giá lại Precision, Recall, F1 và các metric liên quan trên tập validation, rồi kiểm tra cuối cùng trên test set.

**Bài học:** hãy chọn metric phản ánh đúng mục tiêu cần giải quyết. Trong ví dụ này, metric có giá trị cao nhất là Accuracy, nhưng chính nó lại che đi việc phần lớn cảnh báo là nhầm.

## Những sai lầm phổ biến khi đánh giá mô hình

**Sai lầm 1: Chỉ báo cáo Accuracy.** Đặc biệt nguy hiểm khi các lớp mất cân bằng. Nên xem thêm Confusion Matrix, Precision, Recall và các metric phù hợp với lớp thiểu số.

**Sai lầm 2: Đánh giá trên dữ liệu train.** Kết quả train không cho biết đầy đủ khả năng tổng quát hóa. Cần đánh giá trên dữ liệu chưa được sử dụng để huấn luyện.

**Sai lầm 3: Rò rỉ dữ liệu (Data Leakage).** Ví dụ, chuẩn hóa dữ liệu bằng cách tính trung bình và độ lệch chuẩn trên toàn bộ dataset trước khi chia train/test. Các thống kê từ test khi ấy đã ảnh hưởng đến quy trình huấn luyện. Nên học các phép biến đổi trên train, sau đó áp dụng chúng lên validation và test.

**Sai lầm 4: Chọn metric sau khi nhìn kết quả.** Nên xác định metric chính và tiêu chí thành công trước khi đánh giá cuối cùng, để tránh vô tình chọn cách đo khiến mô hình trông tốt hơn.

**Sai lầm 5: Bỏ qua baseline.** Hãy so sánh với một mô hình đơn giản hoặc phương pháp dự đoán cơ sở. Nếu mô hình phức tạp không cải thiện đủ nhiều so với baseline, nó có thể không đáng để triển khai.

**Sai lầm 6: Không xem xét độ bất định.** Hai mô hình có metric gần nhau chưa chắc khác biệt có ý nghĩa. Cross-validation, khoảng tin cậy hoặc bootstrap có thể giúp đánh giá mức độ bất định, với điều kiện thiết kế lấy mẫu phù hợp.

## Tổng kết kiến thức

Nếu cần ghi nhớ những điểm cốt lõi, hãy sử dụng bảng sau:

| Bạn muốn biết điều gì? | Metric hoặc phương pháp |
| --- | --- |
| Mô hình dự đoán đúng bao nhiêu? | Accuracy |
| Các dự đoán Positive đúng bao nhiêu? | Precision |
| Phát hiện được bao nhiêu Positive thực tế? | Recall |
| Precision và Recall cân bằng ra sao? | F1-score |
| Mô hình phân biệt hai lớp tốt đến đâu trên nhiều ngưỡng? | ROC-AUC |
| Chất lượng truy xuất lớp hiếm như thế nào? | PR-AUC |
| Xác suất dự đoán có tốt không? | Log Loss, Brier Score, Calibration |
| Dự đoán số sai lệch bao nhiêu? | MAE, RMSE |
| Mô hình giải thích biến thiên tốt đến đâu theo tiêu chí R²? | R² |
| Các cụm có gọn và tách biệt không? | Silhouette, DBI |
| Danh sách gợi ý được xếp hạng tốt không? | NDCG@K, MAP |
| Kết quả có ổn định qua các lần chia dữ liệu? | Cross-validation |
| Mô hình có tổng quát hóa tốt không? | Train/validation/test, learning curves |

Tư duy quan trọng nhất khi đánh giá học máy gồm ba bước:

- Xác định mục tiêu: Bạn muốn tối ưu điều gì và lỗi nào tốn kém nhất?
- Chọn cách đánh giá: Chọn metric, chiến lược chia dữ liệu và baseline phù hợp.
- Kiểm chứng kết quả: Kiểm tra khả năng tổng quát hóa, độ ổn định, rò rỉ dữ liệu và tính phù hợp với ứng dụng thực tế.

Một mô hình chỉ thực sự có giá trị khi kết quả đánh giá phản ánh đúng hiệu quả mà nó sẽ mang lại trên dữ liệu mới.

<!-- EN -->

## Overview

In practice there are many different machine learning problems, such as predicting whether a message is spam or telling flower species apart. Whatever the problem, once the model is trained we have to answer one question: how do we know whether it really predicts well?

That question breaks down into several smaller ones:

- What percentage of predictions does the model get right?
- Does the model miss any bad labels?
- Does the model flag any labels by mistake?
- Does the model work well on new data?
- When the data changes, are the results stable?

No single metric can answer all of these questions. So this post goes through the metrics for each type of problem (classification, regression, clustering, ranking), how to use cross-validation to check whether the results are stable, and how to choose metrics that fit the goal of a real project. It ends with a fraud detection example and a list of common mistakes in model evaluation.

## The process for evaluating a machine learning model

Machine learning covers many kinds of problems, such as:

- Classification: spam or not spam, the Titanic dataset, ...
- Regression: house prices, temperature, ...
- Clustering: grouping data when no labels are available, which is part of unsupervised learning.
- Ranking and recommendation: sorting results by relevance or usefulness.

There are also other specialized problems. Each type of problem needs its own evaluation metrics.

Whatever the type of problem, the evaluation process starts the same way: split the dataset into smaller sets, each with its own role in training and evaluating the model.

| Dataset    | Purpose                                                        | Used to update model weights? |
| ---------- | -------------------------------------------------------------- | ----------------------------- |
| Training   | Learn the model's parameters                                   | Yes                           |
| Validation | Choose the algorithm, hyperparameters and prediction threshold | Usually not directly          |
| Test       | Final evaluation on data not used for model selection          | No                            |

**Important note:** If you keep testing on the test set and then adjust the model based on the results, the test set gradually becomes data for model selection. The final evaluation can then be more optimistic than reality. With time series data, split the data by time instead of splitting it at random out of habit.

## 1. Classification: evaluating classification problems

This is the most important group of metrics to master, because they appear very often in machine learning, data mining and deep learning.

To keep things simple, we will use one example throughout:

An AI model predicts whether a customer will leave a service (churn). We define:

- **Positive (P):** the customer will leave the service.
- **Negative (N):** the customer will not leave the service.

After running the model on 100 customers, we get these results.

### Confusion Matrix

- **TP (True Positive)**: predicted to churn and actually churned _(30)_
- **FP (False Positive)**: predicted to churn but actually stayed _(10)_
- **TN (True Negative)**: predicted to stay and actually stayed _(40)_
- **FN (False Negative)**: predicted to stay but actually churned _(20)_

![Confusion matrix for the customer churn example](assets/img/posts/phuong-phap-danh-gia/confusion-matrix.svg "Figure 1. Confusion matrix: read Precision across the row, Recall down the column, and Accuracy along the diagonal")


Key point: FP and FN are two different kinds of error, and their cost depends on the application.

For example, in fraud detection, missing a fraudulent transaction can be very costly. In an email filter, wrongly marking an important work email as spam can also have serious consequences.

### Accuracy: overall correctness

Accuracy is the share of correct predictions across all samples.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

With the example above:

$$
Accuracy=\frac{40+30}{100} = 0.70 = 70\%
$$

This means the model predicts correctly for 70 of the 100 customers.

**Pros**

- Easy to understand and compute.
- Suitable when the classes are fairly balanced and the costs of different errors are not very different.

**Cons:** Accuracy can be seriously misleading when the data is imbalanced. A high Accuracy does not mean the model is good (the fraud detection example at the end of the post shows this clearly). So we also need metrics that look at each type of error, starting with Precision.

### Precision: how accurate the Positive predictions are

> Of all the cases the model predicts as Positive, how many are actually Positive?

$$
\[
Precision=\frac{TP}{TP+FP}
\]
$$

Applying the example:

$$
\[
Precision=\frac{30}{30+10}=75\%
\]
$$

Of the 40 customers predicted to churn, only 30 actually churned.

**When do you need high Precision?**

- Fraud detection systems, when blocking a valid transaction by mistake is very costly.
- Systems that flag policy-violating content, when false alerts affect users.
- Systems that pick customers for staff to contact, when support resources are limited.

High Precision reduces the rate of wrong Positive predictions, but it does not guarantee that the model finds all Positive cases.

### Recall: coverage of Positive cases

> Of all the truly Positive cases, how many does the model find?

Recall is also called Sensitivity or True Positive Rate (TPR).

$$
\[
Recall=\frac{TP}{TP+FN}
\]
$$

Applying the example:

$$
\[
Recall=\frac{30}{30+20}=60\%
\]
$$

There are 50 customers who actually churned, but the model only finds 30 of them.

**When do you need high Recall?**

- Disease screening: avoid missing people at risk.
- Fraud detection: avoid letting fraudulent transactions through.
- Cybersecurity incident detection: avoid missing attacks.

High Recall does not mean the model is always accurate. A model can raise Recall by predicting Positive more often, but that usually increases FP.

### F1-score: balancing Precision and Recall

$$
The F1-score is the harmonic mean of Precision and Recall:
\[
F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}
\]
$$

Plugging in the numbers:

$$
\[
F1=2\cdot\frac{0.75\cdot0.60}{0.75+0.60}
\approx0.667
\]
$$

So the F1-score is about 66.7%.

The F1-score has an important property: if either Precision or Recall is low, F1 is pulled down sharply.

**When to use F1?**

- When both missing Positives and wrongly predicting Positives matter.
- When you want to summarize Precision and Recall in one number.
- When evaluating classification on imbalanced data, especially if you care about the minority class.

However, F1 does not use True Negatives directly and does not reflect the specific business cost of each type of error.

### Specificity: recognizing Negatives

Specificity is also called True Negative Rate (TNR):

$$
\[
Specificity=\frac{TN}{TN+FP}
\]
$$

$$
With the example:
\[
Specificity=\frac{40}{40+10}=80\%
\]
$$

This means the model correctly identifies 80% of the customers who actually stay.
This metric is often important in screening, diagnosis and anomaly detection systems, when you need to assess both the ability to find Positives and the ability to rule out Negatives.

A pair of metrics worth remembering:

- Recall = TPR: how many true Positives are found.
- Specificity = TNR: how many true Negatives are recognized.

From Specificity we also get FPR:

$$
\[
FPR=1-Specificity=\frac{FP}{FP+TN}
\]
$$

FPR (False Positive Rate) measures the share of Negatives wrongly predicted as Positive.

### Balanced Accuracy

When the data is imbalanced, Balanced Accuracy is a useful choice:

$$
\[
BalancedAccuracy=\frac{Recall+Specificity}{2}
\]
$$

With the example above:

$$
\[
BalancedAccuracy=\frac{0.60+0.80}{2}=70\%
\]
$$

Unlike plain Accuracy, this metric gives equal weight to the correct-recognition rate of each of the two classes in a binary problem.

## Advanced classification metrics

The metrics above are all computed on the final labels, after a threshold has been chosen. This part covers metrics that use the predicted probabilities directly, plus how to aggregate metrics when there are many classes.

### ROC-AUC

A classification model usually predicts a probability, for example:

- Customer A: churn probability 0.92.
- Customer B: churn probability 0.65.
- Customer C: churn probability 0.15.

To turn a probability into a label, we need to choose a threshold. If the threshold is 0.5, probabilities of 0.5 or higher are predicted as Positive.

But what happens if we change the threshold from 0.5 to 0.3 or 0.8?

- A lower threshold usually raises Recall but can increase FP.
- A higher threshold usually raises Precision but can increase FN.

ROC-AUC measures how well the model separates the two classes across many thresholds.

The ROC curve shows:

- X axis: False Positive Rate.
- Y axis: True Positive Rate (Recall).

AUC is the area under the ROC curve.

| ROC-AUC   | General interpretation                                               |
| --------- | -------------------------------------------------------------------- |
| 1.0       | Perfect separation on the evaluation set                             |
| About 0.9 | Very good separation in many settings                                |
| About 0.7 | Some separation, but limited                                         |
| 0.5       | Equivalent to random ranking under normal conditions                 |
| Below 0.5 | The prediction order may be reversed; check the model and the labels |

These ranges are only a rough guide, not a common standard for every field.

**The probability interpretation is very important:** ROC-AUC can be read as the probability that the model ranks a random Positive sample higher than a random Negative sample, with suitable handling of ties.

ROC-AUC does not tell you which threshold is optimal, and it does not guarantee that the predicted probabilities are well calibrated.

### Precision–Recall Curve and PR-AUC

- The Precision–Recall Curve plots Precision against Recall as the threshold changes.
- PR-AUC is usually of interest when the Positive class is rare, for example:
  - Fraudulent transactions.
  - Rare machine faults.
  - Anomalous event detection.
  - Detecting diseases with low prevalence.

When the Positive rate is very low, ROC-AUC can sometimes look quite good even when the number of false alarms is large. Precision–Recall gives a more direct view of the trade-off between alert quality and the ability to find Positives.

Distinguish Average Precision (AP) from the geometric PR-AUC area computed with trapezoidal interpolation: they are related but not always equal.

### Log Loss: evaluating predicted probabilities

Accuracy only looks at the final label, while Log Loss evaluates the quality of the probabilities.

For binary classification:
\[
LogLoss=-\frac{1}{N}\sum_{i=1}^{N}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
\]

Where:

- \(y_i\in\{0,1\}\): the actual label.
- \(p_i\): the probability the model predicts for the Positive class.
- \(N\): the number of samples.

For example, take one truly Positive case:

- Model A predicts a probability of 0.90.
- Model B predicts a probability of 0.60.

Both predict the correct label with a threshold of 0.5. But A has a lower Log Loss on this sample because its probability fits the actual outcome better.

Conversely, a model that predicts 0.99 when the actual label is Negative is penalized heavily.

Use Log Loss when probability quality matters, for example in risk pricing, forecasting churn probability, or decision systems based on probabilities.

*See also:* Log Loss is cross-entropy, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### Brier Score

The Brier Score is the mean squared error between the predicted probability and the actual label:

$$
\[
Brier=\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2
\]
$$

For binary classification, lower is better; 0 means perfect probability predictions on the evaluated samples.

The Brier Score also evaluates probability quality, but it uses squared error instead of a logarithm. So it penalizes wrong predictions differently from Log Loss.

*See also:* how to check whether predicted probabilities are reliable, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### Macro, Micro and Weighted F1

In multi-class classification, for example classifying images as cats, dogs and birds, how you aggregate the metric matters a lot.
Suppose the dataset has:

- 900 cat images.
- 90 dog images.
- 10 bird images.

There are three common ways to compute it:

| Method      | Rule                                                 | When is it useful?                                    |
| ----------- | ---------------------------------------------------- | ----------------------------------------------------- |
| Macro F1    | Compute F1 per class, then take the simple average   | All classes matter equally                            |
| Weighted F1 | Average the per-class F1 weighted by class size      | You want to reflect the class distribution            |
| Micro F1    | Pool TP, FP and FN across classes, then compute F1   | You care about overall performance across predictions |

In single-label multi-class classification, Micro F1 equals Accuracy when computed on the same dataset and every prediction belongs to exactly one class. This does not hold for every multi-label problem.

Tip: if the bird class is only 1% of the data but is very important, do not report only Weighted F1. Also look at per-class F1 and Macro F1.

## 2. Regression: metrics for regression problems

Unlike classification, regression predicts continuous numeric values. So we need to measure the distance between the predicted value and the actual value.

Suppose a model predicts house prices with the following data:

| House | Actual price | Predicted price | Error \(y-\hat y\) |
| ----- | ------------ | --------------- | ------------------ |
| A     | 100          | 110             | -10                |
| B     | 200          | 190             | 10                 |
| C     | 300          | 330             | -30                |
| D     | 400          | 370             | 30                 |

The unit could be millions of VND or a made-up price unit, as long as all values use the same unit.

### MAE (Mean Absolute Error)

MAE is the mean of the absolute errors.

$$
\[MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat y_i|\]
$$

$$
\[
MAE=\frac{10+10+30+30}{4}=20
\]
$$

The model's mean absolute error is 20 price units.

**Pros**

- Easy to understand; same unit as the target value.
- Less sensitive to very large errors than MSE and RMSE.
- Suitable when you want to measure the typical size of the error.

**Cons**

- Does not penalize large errors as strongly as MSE.
- Does not directly show the direction of the error: whether predictions are too high or too low.

### MSE (Mean Squared Error)

MSE is the mean of the squared errors:

$$
\[
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat y_i)^2
\]
$$

$$
\[
MSE=\frac{10^2+10^2+30^2+30^2}{4}=500
\]
$$

MSE equals 500 squared units.

**Key property:** squaring the errors penalizes predictions that are far off more heavily.

For example, an error of 10 contributes \(100\), while an error of 100 contributes \(10{,}000\).

When should you use MSE? When large errors must be penalized heavily, for example in some forecasting problems and when training a model with a squared loss function.

### RMSE (Root Mean Squared Error)

RMSE is the square root of MSE:

$$
\[
RMSE=\sqrt{MSE}
\]
$$

In the example:

$$
\[
RMSE=\sqrt{500}\approx22.36
\]
$$

RMSE has the same unit as the target variable, so it is usually easier to interpret than MSE.
Compared with MAE:

- MAE = 20.
- RMSE ≈ 22.36.

RMSE is larger than MAE in this example because squaring emphasizes the large errors.
When should you use RMSE? When you want a metric in the same unit as the target that is still sensitive to large errors.

### R²: Coefficient of determination

R² compares the model's error with how much the actual data varies around its mean.

$$
\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}
\]
$$

Where \(\bar y\) is the mean of the actual values.
How to read it:

- \(R^2=1\): perfect predictions on the evaluation set.
- \(R^2=0\): the model's sum of squared errors equals that of a model that always predicts the mean on that set.
- \(R^2<0\): the model's sum of squared errors is larger than that of predicting the mean.

A common misunderstanding is that R² always lies between 0 and 1. In fact, on independent evaluation data, R² can be negative.

Also remember: R² is not the percentage of correct predictions, and a high R² does not guarantee that the absolute error is small enough for the real application.

### MAPE (Mean Absolute Percentage Error)

MAPE measures absolute error as a percentage:

$$
\[
MAPE=\frac{100\%}{N}
\sum_{i=1}^{N}\left|\frac{y_i-\hat y_i}{y_i}\right|
\]
$$

- Its advantage is that it is easy to interpret as a percentage. However, MAPE breaks when the actual value is 0 and can become extremely large when the actual value is very close to 0.
- MAPE can also make it hard to compare problems that have many small values.

### Comparing regression metrics

| Metric | What it measures                              | Main property                                   | Better when    |
| ------ | --------------------------------------------- | ----------------------------------------------- | -------------- |
| MAE    | Mean absolute error                           | Easy to understand, less sensitive to outliers  | Lower          |
| MSE    | Mean squared error                            | Penalizes large errors heavily                  | Lower          |
| RMSE   | Square root of MSE                            | Same unit as the target                         | Lower          |
| R²     | Compares error with the variation in the data | Can be negative                                 | Usually higher |
| MAPE   | Mean absolute percentage error                | Breaks when the actual value is 0               | Lower          |

When reporting regression results, combine at least one error metric with a relative metric such as R², if suitable.

## 3. Clustering: evaluating clustering problems

Clustering has one basic difference: there are usually no ground-truth labels to compare predictions against directly.

For example, we have behavior data for 1,000 customers and want to split them into 4 groups. How do we know the clustering is good?

There are two cases:

- No ground-truth labels: evaluate the cluster structure with internal metrics.
- Independent reference labels available: compare the clusters with those labels using external metrics.

### Silhouette Score

Silhouette measures how well a data point fits its own cluster compared with neighboring clusters.

$$
\[
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
\]
$$

Where:

- \(a(i)\): the mean distance from point \(i\) to the other points in the same cluster.
- \(b(i)\): the smallest mean distance from point \(i\) to another cluster.

Silhouette ranges from -1 to 1.

| Value | Interpretation |
| --- | --- |
| Close to 1 | The point usually lies close to its own cluster and far from other clusters |
| Close to 0 | The point lies near the boundary between clusters |
| Close to -1 | The point may fit another cluster better |

A high mean Silhouette usually suggests the clusters are well separated under the chosen distance. However, it does not prove that the clusters are meaningful for the business.

### Davies–Bouldin Index (DBI)

DBI measures how similar the clusters are, based on the spread within each cluster and the distance between clusters.

- Lower values are usually better.
- Higher values usually mean the clusters are poorly separated or widely spread.

DBI has no universal good/bad threshold. Compare models on the same data, with the same preprocessing and the same distance.

### Calinski–Harabasz Index

The Calinski–Harabasz Index compares the spread between clusters with the spread within clusters, adjusted for the number of clusters and the number of data points.

- Higher values usually mean the clusters are more compact and better separated by this metric's criterion.
- The value cannot be read on its own as a probability or a percentage of quality.

### Metrics when reference labels are available

If reliable reference labels exist, you can use:

- Adjusted Rand Index (ARI): compares how pairs of points are grouped together or kept apart, adjusted for chance agreement.
- Normalized Mutual Information (NMI): measures the shared information between the clustering and the reference labels, normalized.
- Homogeneity and Completeness: check, respectively, whether each cluster focuses on one reference class and whether each reference class is grouped into one cluster.

High values of these metrics usually mean a better match with the reference labels, but the results also depend on the normalization and the specific data.

**Note:** A cluster with a high Silhouette is not necessarily the best cluster for the application. For example, customer segmentation also needs to check how understandable, actionable and valuable each group is for the business.

## 4. Ranking and Recommendation: evaluating ranking systems

In search and recommender systems, the output is a ranked list. A standard classification metric does not fully reflect the quality of that list, because the order of the results matters a lot.

### Precision@K and Recall@K

- Precision@K: the share of relevant items among the first K items.
- Recall@K: the share of all relevant items that are found in the first K items.
  For example, the system recommends 5 movies, 3 of them are ones the user actually likes, and the user has exactly 3 relevant movies in the whole catalog:
  $$
  \[
  Precision@5=\frac{3}{5}=0.6
  \]
  $$
  $$
  \[
  Recall@5=\frac{3}{3}=1.0
  \]
  $$
  The system finds all the relevant movies, but it also returns two irrelevant ones.

### MAP (Mean Average Precision)

Average Precision usually evaluates the quality and order of the relevant results in one list. MAP is the mean Average Precision across many queries or users.

MAP is useful when you want to evaluate ranking quality across many queries instead of a single list.

### NDCG (Normalized Discounted Cumulative Gain)

NDCG considers both the level of relevance and the position. Relevant results at the top of the list count more than results at the bottom.

NDCG is especially useful when relevance labels have several levels, for example:

- 0: not relevant.
- 1: slightly relevant.
- 2: fairly relevant.
- 3: highly relevant.

For search engines and recommender systems, this is usually a more realistic view than just counting relevant items.

*See also:* applying ranking metrics (plus MRR) to retrieval systems, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

## 5. Cross-validation: methods for evaluating stability

A good metric on one data split may not accurately reflect how well the model generalizes.

For example, a model reaches 92% Accuracy on the first split but only 78% on the second. This suggests the result depends quite a lot on how the data was sampled.

Cross-validation helps measure that variation.

### K-Fold Cross-Validation

Take 5-Fold Cross-Validation as an example: split the data into 5 parts, then in turn use 1 part for evaluation and the other 4 parts for training. Each part (fold) is used as the evaluation set exactly once.

![5-Fold Cross-Validation diagram](assets/img/posts/phuong-phap-danh-gia/kfold.svg "Figure 2. 5-Fold Cross-Validation: each part is the evaluation set exactly once")


Suppose the Accuracy across the 5 folds is:

$$
\[
90\%,\ 92\%,\ 88\%,\ 91\%,\ 89\%
\]
$$

$$
Mean Accuracy:
\[
\overline{Accuracy}=\frac{90+92+88+91+89}{5}=90\%
\]
$$

The sample standard deviation of these 5 results is about 1.58 percentage points.

We can report: mean Accuracy 90%, sample standard deviation about 1.58 percentage points.

This tells you more than a single 90% Accuracy from one data split.

However, a low standard deviation does not guarantee a good model; it only shows that the results are fairly stable across folds in that evaluation setup.

### Other ways to split the data

| Method            | When to use it?                                                            |
| ----------------- | -------------------------------------------------------------------------- |
| Hold-out          | The data is large enough and a simple evaluation is enough                 |
| K-Fold            | You want a more stable estimate across several splits                      |
| Stratified K-Fold | Classification where the class distribution should stay roughly even      |
| Group K-Fold      | Many samples belong to the same user, patient, device or group             |
| Time Series Split | Forecasting time-ordered data                                              |
| Leave-One-Out     | Small data, and a high training cost is acceptable                         |

A very serious mistake: if the same patient appears in both the train and test sets, the model may learn to recognize the patient instead of the pattern it needs. With grouped data, split by the right group.

In time series forecasting, training on future data and then evaluating on the past can leak information. The evaluation process must mirror the point in time at which the model is deployed.

## 6. Overfitting and Underfitting: evaluating generalization

Cross-validation tells you whether the results are stable. To tell whether a model has learned too little or too much, compare its error on the training set with its error on the validation set. Underfitting and overfitting are two things to understand before deciding which model is better.

### Underfitting: not learning enough

The model is too simple to capture the patterns in the data.

- High error on train.
- Error on validation is usually high as well.
- You may need a better-suited model or better features.

### Overfitting: learning too much

The model memorizes noise or quirks of the training data.

- Very low error on train.
- Noticeably higher error on validation.
- You may need regularization, better data or a less complex model.

### Good generalization

The model learns useful patterns and works well on unseen data.

- Low train error.
- Low validation error too.
- The gap between the two is usually reasonable.

## How do you choose the right metric for a problem?

Now that we have gone through each group of metrics, the table below sums up the options to consider when building a real project.

| Problem | Metrics to consider | Reason |
| --- | --- | --- |
| Standard classification | Accuracy, F1, Confusion Matrix | See the overall picture and each type of error |
| Fraud detection | Precision, Recall, PR-AUC | Focus on the fraud class and false alarms |
| Disease screening | Recall, Specificity | Balance missed cases and false positives |
| Imbalanced classification | Macro F1, PR-AUC, Balanced Accuracy | Keep the majority class from dominating |
| Probability prediction | Log Loss, Brier Score, Calibration | Evaluate probability quality |
| House price prediction | MAE, RMSE, R² | Measure error and how much variation is explained |
| Revenue forecasting | MAE, RMSE, MASE or a goal-specific metric | Evaluate forecast error against a baseline |
| Clustering | Silhouette, DBI, ARI if reference labels exist | Evaluate structure or agreement with the labels |
| Search, recommendation | NDCG@K, Recall@K, MAP | Check result quality and order |
| Object detection | IoU, mAP | Evaluate localization and detection ability |

Note that this table is a starting guide, not a mandatory list. The final metric must fit the application's goal and an evaluation plan defined in advance.

## Real-world example: building a fraud detection system

Suppose you build a model to detect fraudulent transactions for a bank.

The test set has 10,000 transactions:

- 100 fraudulent transactions.
- 9,900 valid transactions.

The model correctly detects 80 fraudulent transactions and wrongly flags 120 valid ones.

Then:

- TP = 80.
- FN = 20.
- FP = 120.
- TN = 9,780.

We get:

$$
\[
Accuracy=\frac{80+9780}{10000}=98.6\%
\]
$$

$$
\[
Precision=\frac{80}{80+120}=40\%
\]
$$

$$
\[
Recall=\frac{80}{80+20}=80\%
\]
$$

$$
\[
F1=\frac{2(0.4)(0.8)}{0.4+0.8}
\approx53.3\%
\]
$$

The model has 98.6% Accuracy, which sounds very good. But Precision is only 40%: of the 200 flagged transactions, only 80 are actually fraudulent.

At the same time, the model still misses 20 fraudulent transactions.

How should we improve it?

Do not just try to raise Accuracy. Instead, work out:

1. What does it cost to miss a fraudulent transaction?
2. What does it cost to check a valid transaction that was flagged by mistake?
3. Can staff handle the number of alerts?
4. Can the threshold be adjusted to reach a suitable balance?
5. Does performance hold on data from later time periods?

If the model produces reliable probabilities, we can choose the threshold based on the cost of errors or on operational requirements. Then re-evaluate Precision, Recall, F1 and related metrics on the validation set, and do a final check on the test set.

**Lesson:** choose the metric that reflects the goal you need to reach. In this example the metric with the highest value is Accuracy, yet it hides the fact that most alerts are false.

## Common mistakes when evaluating models

**Mistake 1: Reporting only Accuracy.** Especially dangerous when the classes are imbalanced. Also look at the Confusion Matrix, Precision, Recall and metrics suited to the minority class.

**Mistake 2: Evaluating on training data.** Training results do not fully show generalization. Evaluate on data that was not used for training.

**Mistake 3: Data leakage.** For example, standardizing the data with the mean and standard deviation of the whole dataset before splitting into train/test. Statistics from the test set then influence the training process. Learn the transformations on the training set, then apply them to the validation and test sets.

**Mistake 4: Choosing the metric after seeing the results.** Define the main metric and the success criteria before the final evaluation, so you do not accidentally pick a measure that makes the model look better.

**Mistake 5: Ignoring the baseline.** Compare with a simple model or a basic prediction method. If a complex model does not improve enough over the baseline, it may not be worth deploying.

**Mistake 6: Ignoring uncertainty.** Two models with similar metrics may not differ in a meaningful way. Cross-validation, confidence intervals or bootstrap can help estimate uncertainty, provided the sampling design is appropriate.

## Summary

If you need to remember the core points, use this table:

| What do you want to know? | Metric or method |
| --- | --- |
| How many predictions are correct? | Accuracy |
| How many Positive predictions are correct? | Precision |
| How many actual Positives are found? | Recall |
| How well are Precision and Recall balanced? | F1-score |
| How well does the model separate two classes across many thresholds? | ROC-AUC |
| How good is retrieval of a rare class? | PR-AUC |
| Are the predicted probabilities good? | Log Loss, Brier Score, Calibration |
| How far off are numeric predictions? | MAE, RMSE |
| How well does the model explain variation, by the R² criterion? | R² |
| Are the clusters compact and well separated? | Silhouette, DBI |
| Is the recommendation list ranked well? | NDCG@K, MAP |
| Are the results stable across data splits? | Cross-validation |
| Does the model generalize well? | Train/validation/test, learning curves |

The most important mindset when evaluating machine learning has three steps:

- Define the goal: what do you want to optimize, and which error is most costly?
- Choose the evaluation: pick suitable metrics, a data-split strategy and a baseline.
- Verify the results: check generalization, stability, data leakage and fit with the real application.

A model is only truly valuable when its evaluation reflects the performance it will deliver on new data.

