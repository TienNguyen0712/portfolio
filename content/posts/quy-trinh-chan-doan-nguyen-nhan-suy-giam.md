---
category: "mlops"
date: { "vi": "19/10/2026", "en": "Oct 19, 2026" }
title: { "vi": "Một quy trình đánh giá Suy giảm hiệu năng", "en": "A process for diagnosing performance degradation" }
description: { "vi": "Tại sao mô hình Machine Learning suy giảm sau triển khai?", "en": "Why do machine learning models degrade after deployment?" }
tags: { "vi": ["Quy trình", "Suy giảm mô hình", "Giám sát"], "en": ["Process", "Model degradation", "Monitoring"] }
views: 2
---

## Bức tranh tổng thể

Sau khi triển khai, hiệu năng của một mô hình học máy có thể suy giảm. Khi thấy dấu hiệu đó, ta không nên chọn ngay một metric hay chạy một kiểm định thống kê để xem mô hình suy giảm thế nào. Thay vào đó, cần xây dựng một **quy trình** chẩn đoán nguyên nhân suy giảm hiệu năng.

Lý do là phát hiện mô hình suy giảm, xác định nguyên nhân và chứng minh nguyên nhân đó gây ra suy giảm là ba nhiệm vụ khác nhau. Một mô hình có thể có data drift nhưng hiệu năng không giảm; ngược lại, hiệu năng có thể giảm dù các kiểm tra drift thông thường không phát hiện bất thường.

Bài viết này chia quy trình đó thành 6 bước:

- Bước 1: Xác nhận suy giảm (So sánh hiệu năng hiện tại với baseline, dùng cùng định nghĩa metric và đánh giá phù hợp)
- Bước 2: Xác định phạm vi (Kiểm tra dữ liệu đầu vào, dự đoán, nhãn thật, từng nhóm người dùng và hệ thống vận hành)
- Bước 3: Chẩn đoán giả thuyết (Kiểm tra data drift, chất lượng dữ liệu năm, calibration, thay đổi ngưỡng và hệ thống)
- Bước 4: Phân rã mức suy giảm (Tách theo thời gian, feature, phân khúc và loại lỗi để biết phần nào đóng góp vào sự giảm)
- Bước 5: Định lượng mức độ và độ chắc chắn (Dùng metric phù hợp, CI, kiểm định thống kê)
- Bước 6: Kiểm chứng nguyên nhân và hành động (Thực hiện phân tích đối chứng, sửa lỗi hoặc cập nhật mô hình, đánh giá lại trên dữ liệu độc lập trước triển khai)

Mỗi bước trả lời một câu hỏi khác nhau.

![Sơ đồ sáu bước chẩn đoán suy giảm](assets/img/posts/quy-trinh-chan-doan-nguyen-nhan-suy-giam/quy-trinh.svg "Hình 1. Sáu bước của quy trình, theo các mục bên dưới")

## Bước 1: Làm sao biết hiệu năng thực sự suy giảm?

Trước tiên, cần xác định hiệu năng nào đang suy giảm. Không có một metric duy nhất phù hợp với tất cả bài toán.

Giả sử mô hình phân loại gian lận có baseline AUC = 0.94. Sau triển khai, AUC đo trên dữ liệu đã có nhãn giảm còn 0.86. Đây là dấu hiệu đáng điều tra, nhưng chưa đủ để kết luận mô hình thực sự đã suy giảm: có thể tập dữ liệu mới khó hơn, cách gán nhãn đã thay đổi, hoặc quy trình đánh giá bị lỗi.

Các metric nên theo dõi theo loại bài toán:

| Bài toán | Metric chính | Metric bổ sung |
| --- | --- | --- |
| Phân loại nhị phân | PR-AUC hoặc ROC-AUC | Precision, Recall, F1, confusion matrix |
| Phân loại mất cân bằng | PR-AUC, Recall tại Precision mục tiêu | Precision, F1, false-positive rate |
| Hồi quy | MAE, RMSE | \(R^2\), residual distribution |
| Dự báo chuỗi thời gian | MAE, RMSE, MASE hoặc WAPE phù hợp | Sai số theo chân trời dự báo |
| Dự đoán xác suất | Brier score, log loss | Calibration curve, calibration slope |
| Xếp hạng | NDCG@k, MAP@k, Recall@k | Hit rate@k |
| Phân loại theo ngưỡng vận hành | Metric tại ngưỡng đang dùng | Chi phí FP/FN, tỷ lệ cảnh báo |

Nguyên tắc: chọn metric dựa trên mục tiêu sử dụng và chi phí sai lầm, không chọn chỉ vì metric đó phổ biến.

Ví dụ, trong phát hiện gian lận, ROC-AUC có thể vẫn cao nhưng Recall tại ngưỡng vận hành giảm mạnh. Điều này có nghĩa mô hình vẫn xếp hạng tương đối tốt, nhưng hệ thống có thể bỏ sót nhiều giao dịch gian lận hơn.

Cách so sánh baseline và production:

- Dùng cùng định nghĩa nhãn, cách tính metric và quy tắc lọc dữ liệu.
- So sánh các khoảng thời gian tương đương, đồng thời kiểm tra mùa vụ và thay đổi cơ cấu dữ liệu.
- Báo cáo cả độ thay đổi tuyệt đối, tỷ lệ thay đổi và độ bất định của ước lượng.
- Nếu có thể, đánh giá mô hình cũ và mới trên cùng một tập mẫu có nhãn để so sánh công bằng.

Ví dụ:

$$
\[
\Delta \text{AUC} = 0.86 - 0.94 = -0.08
\]
$$

Tức là AUC giảm 0.08 điểm. Muốn biết mức giảm này có đáng tin cậy không, ta cần khoảng tin cậy hoặc một kiểm định phù hợp. Muốn biết tại sao AUC giảm, ta phải chẩn đoán tiếp ở các bước sau.

## Bước 2: Đánh giá trên những khía cạnh nào?

Sau khi xác nhận có dấu hiệu suy giảm, ta chia vấn đề thành năm nhóm cần kiểm tra.

### A. Chất lượng dữ liệu (Data quality)

Câu hỏi: dữ liệu production có sai, thiếu hoặc khác định dạng so với dữ liệu lúc huấn luyện không?

- Metric: missing rate, duplicate rate, invalid-value rate, schema violation rate, tỷ lệ giá trị ngoài miền hợp lệ.
- Phương pháp: data validation, schema checks, kiểm tra phân phối và kiểm tra logic nghiệp vụ.
- Ví dụ: một feature có tỷ lệ thiếu tăng từ 1% lên 18%.

### B. Thay đổi phân phối dữ liệu (Data drift)

Câu hỏi: dữ liệu đầu vào production có khác dữ liệu tham chiếu không?

- Metric: PSI, KS statistic, Jensen–Shannon divergence, Wasserstein distance.
- Phương pháp: so sánh phân phối từng feature, kiểm tra drift theo thời gian và theo phân khúc.
- Ví dụ: tỷ lệ giao dịch từ thiết bị di động tăng mạnh.

Lưu ý: drift cho biết dữ liệu đã thay đổi, nhưng tự nó không chứng minh mô hình mất hiệu năng.

*Xem thêm:* cách đo thay đổi phân phối bằng Domain Classifier và PSI, trong bài [Nhận biết dữ liệu thay đổi: Domain Classifier, PSI và Case-mix shift](#post-thay-doi-mo-hinh)

### C. Quan hệ giữa đầu vào và kết quả (Concept drift)

Câu hỏi: cùng một kiểu đầu vào, xác suất hoặc quy luật tạo ra nhãn có thay đổi không?

- Metric: Recall, Precision, MAE, RMSE, log loss, Brier score (tùy bài toán).
- Phương pháp: đánh giá trên nhãn mới, so sánh lỗi theo feature/nhóm/thời gian, kiểm tra quan hệ feature–target.
- Ví dụ: hành vi gian lận thay đổi khiến những đặc trưng từng hữu ích không còn phân biệt tốt.

Không thể xác nhận concept drift chỉ bằng cách nhìn phân phối \(X\); thông thường cần nhãn hoặc bằng chứng gián tiếp.

### D. Hành vi dự đoán và ngưỡng quyết định

Câu hỏi: mô hình có dự đoán lệch, quá tự tin, hoặc sử dụng ngưỡng không còn phù hợp không?

- Metric: phân phối score, tỷ lệ dự đoán dương, calibration error, Brier score, Precision/Recall tại ngưỡng đang dùng.
- Phương pháp: reliability diagram, calibration analysis, threshold analysis.
- Ví dụ: xác suất dự đoán vẫn được xếp hạng tốt nhưng xác suất 0.8 không còn tương ứng với tỷ lệ xảy ra sự kiện khoảng 80%.

*Xem thêm:* bài, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### E. Hệ thống vận hành (Operational performance)

Câu hỏi: mô hình có được gọi đúng và trả kết quả đúng hạn không?

- Metric: latency p50/p95/p99, timeout rate, error rate, throughput, tỷ lệ fallback, tỷ lệ feature bị thiếu khi serving.
- Phương pháp: log tracing, service monitoring, so sánh online/offline features.
- Ví dụ: mô hình offline vẫn tốt nhưng một feature trong production bị lệch đơn vị, khiến dự đoán sai.

Nhóm A, B, D và E có thể giám sát khá sớm. Nhóm C thường cần nhãn thật, mà nhãn có thể đến muộn nhiều ngày hoặc nhiều tuần.

## Bước 3: Chọn phương pháp để kiểm tra từng giả thuyết

Mỗi nhóm ở bước trước gợi ra một vài giả thuyết về nguyên nhân suy giảm. Để kiểm tra từng giả thuyết cần chọn đúng phương pháp, vì không phải phương pháp nào cũng trả lời cùng một câu hỏi. Bảng dưới đây là bản đồ chọn phương pháp trong thực tế.

| Câu hỏi cần trả lời                         | Phương pháp                                                              | Kết quả nhận được                                        |
| ------------------------------------------- | ------------------------------------------------------------------------ | -------------------------------------------------------- |
| Hiệu năng có giảm thật không?               | So sánh metric theo thời gian, confidence interval, kiểm định phù hợp    | Mức giảm và độ bất định                                  |
| Phân phối đầu vào có thay đổi không?        | PSI, KS, Wasserstein, JS divergence                                      | Feature hoặc phân phối có dấu hiệu drift                 |
| Mức giảm bắt đầu từ lúc nào?                | Control chart, CUSUM, change-point detection                             | Thời điểm hoặc giai đoạn bất thường                      |
| Nhóm nào bị ảnh hưởng?                      | Slice analysis, subgroup metrics                                         | Nhóm người dùng, thời gian hoặc loại dữ liệu có lỗi tăng |
| Mô hình sai theo kiểu nào?                  | Error analysis, confusion matrix, residual analysis                      | False positive, false negative hoặc dạng sai số nổi bật  |
| Dữ liệu nhiễu có làm mô hình yếu đi không?  | Robustness test, noise stress test                                       | Mức suy giảm dưới các điều kiện nhiễu                    |
| Mô hình mới có thực sự tốt hơn?             | Paired bootstrap CI, kiểm định so sánh phù hợp                           | Khoảng bất định của chênh lệch hiệu năng                 |
| Sửa nguyên nhân có cải thiện kết quả không? | Controlled experiment, replay/backtesting, shadow hoặc canary deployment | Bằng chứng trước–sau hoặc giữa các phương án             |

Ví dụ: dùng CUSUM để phát hiện sự thay đổi theo thời gian.

Giả sử baseline của MAE là 10. Ta muốn phát hiện lỗi tăng dần, chứ không chỉ một đợt tăng bất thường. CUSUM tích lũy độ lệch của metric so với mức nền. Một dạng CUSUM một phía để phát hiện MAE tăng là:

$$
\[
S_t^+ = \max(0,S_{t-1}^+ + e_t-k)
\]
$$

Trong đó:

- \(e_t\): MAE quan sát ở kỳ \(t\) trừ MAE baseline.
- \(k\): mức lệch nhỏ mà ta chấp nhận hoặc muốn bỏ qua.
- \(S_t^+\): tổng độ lệch tích lũy.
- \(h\): ngưỡng cảnh báo được thiết lập từ đặc tính dữ liệu và mức false alarm chấp nhận được.

Khi \(S_t^+>h\), hệ thống phát cảnh báo. Giá trị \(k\) và \(h\) phải được hiệu chỉnh theo dữ liệu baseline, mức nhiễu và tần suất giám sát; không nên chọn tùy ý.

CUSUM chỉ phát hiện thay đổi chứ không xác định nguyên nhân. Sau khi có cảnh báo, ta vẫn phải kiểm tra dữ liệu, nhóm bị ảnh hưởng, nhãn và hệ thống serving.

## Bước 4: Phân rã mức suy giảm để tìm nguyên nhân

Đây là bước quan trọng nhất trong chẩn đoán. Câu hỏi lúc này không chỉ là "metric nào giảm?" mà là "phần nào của hệ thống hoặc dữ liệu đóng góp vào sự giảm đó?".

Một cách thực hành là phân rã theo bốn hướng:

1. Theo thời gian: lỗi tăng bắt đầu khi nào? Có trùng với lần cập nhật feature, pipeline, mô hình hoặc chính sách nghiệp vụ không?
2. Theo feature: những feature nào thay đổi nhiều nhất? Các mẫu có feature đó có lỗi nhiều hơn không?
3. Theo phân khúc: hiệu năng giảm trên toàn bộ dữ liệu hay chỉ một nhóm, chẳng hạn thiết bị, vùng địa lý hoặc nhóm khách hàng?
4. Theo loại lỗi: false negative, false positive, sai số lớn, hoặc dự đoán xác suất thiếu calibration tăng lên?

Ví dụ minh họa cho mô hình phát hiện gian lận:

| Quan sát | Giả thuyết cần kiểm tra | Phép kiểm tra tiếp theo |
| --- | --- | --- |
| Recall giảm, Precision gần như giữ nguyên | Mô hình bỏ sót nhiều trường hợp hơn | Kiểm tra false negative theo thời gian và nhóm |
| AUC gần như giữ nguyên nhưng Precision tại ngưỡng giảm | Tỷ lệ gian lận hoặc phân phối score thay đổi | Kiểm tra prevalence, PR curve và ngưỡng |
| AUC và Recall đều giảm | Khả năng phân biệt giảm hoặc dữ liệu/nhãn có vấn đề | Kiểm tra concept drift, feature quality và nhãn |
| Chỉ một nhóm thiết bị suy giảm | Feature hoặc hành vi của nhóm đó thay đổi | Slice analysis, kiểm tra pipeline theo thiết bị |
| Feature drift lớn nhưng metric vẫn ổn | Dữ liệu thay đổi nhưng chưa ảnh hưởng đáng kể đến dự đoán | Tiếp tục theo dõi và xác nhận trên nhãn |

Những quan sát trong bảng chỉ tạo ra giả thuyết, không phải kết luận nhân quả.

**Làm sao kiểm chứng một nguyên nhân?**

Giả sử ta nghi ngờ `feature transaction_frequency` bị tính sai sau khi cập nhật pipeline.
Một quy trình kiểm chứng hợp lý:

- So sánh giá trị feature trong log production với giá trị được tính lại từ dữ liệu gốc.
- Kiểm tra xem những mẫu có feature sai có tỷ lệ lỗi cao hơn không.
- Tính lại feature bằng logic đúng, sau đó chạy lại mô hình trên cùng tập mẫu.
- So sánh metric trước và sau khi sửa feature, dùng cùng nhãn và cùng mẫu đánh giá.
- Tính khoảng tin cậy của chênh lệch hiệu năng, đồng thời kiểm tra các yếu tố khác có thể gây nhiễu.

Nếu việc sửa feature làm hiệu năng phục hồi trên cùng tập đánh giá, đó là bằng chứng mạnh hơn so với việc chỉ quan sát rằng feature drift xảy ra cùng lúc với metric giảm. Tuy nhiên, mức độ kết luận nhân quả còn phụ thuộc vào cách kiểm soát các thay đổi khác.

## Bước 5: Dùng metric nào để kết luận mức suy giảm đáng tin cậy?

Cả khi xác nhận mức giảm lúc đầu lẫn khi so sánh hiệu năng trước và sau khi sửa, ta đều cần biết chênh lệch quan sát được có đáng tin hay không. Metric hiệu năng cho biết mô hình tốt đến đâu, còn confidence interval và kiểm định giúp ta đánh giá mức bất định của kết quả.

Giả sử hai phiên bản mô hình được đánh giá trên cùng 1.000 mẫu:

- Mô hình A có Accuracy = 91%.
- Mô hình B có Accuracy = 92%.

Chênh lệch quan sát được là 1 điểm phần trăm. Nhưng chưa thể kết luận B tốt hơn một cách đáng tin cậy chỉ từ hai con số này.

Ta có thể dùng paired bootstrap confidence interval:

1. Lấy mẫu có hoàn lại từ 1.000 mẫu kiểm tra.
2. Dùng đúng cùng các mẫu được lấy cho cả mô hình A và B.
3. Tính chênh lệch metric giữa hai mô hình.
4. Lặp lại nhiều lần để tạo phân phối chênh lệch.
5. Tính khoảng tin cậy, chẳng hạn 95%.

Nếu khoảng tin cậy của chênh lệch không chứa 0, đó là bằng chứng thống kê cho thấy chênh lệch khác 0 trong khuôn khổ phương pháp và giả định đã dùng. Nếu khoảng tin cậy chứa 0, ta chưa có đủ bằng chứng về sự khác biệt; điều đó không chứng minh hai mô hình tương đương.

Nếu dữ liệu có cấu trúc phụ thuộc, như nhiều bản ghi của cùng một khách hàng hoặc dữ liệu chuỗi thời gian, cách bootstrap phải giữ được cấu trúc phụ thuộc đó. Bootstrap thông thường trên từng dòng có thể tạo ra khoảng tin cậy quá hẹp.

*Xem thêm:* định nghĩa và cách chọn từng metric, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

## Bước 6: Từ chẩn đoán đến hành động

Chỉ khi đã có bằng chứng về nguyên nhân, ta mới chọn cách xử lý.

| Nguyên nhân có bằng chứng | Hành động thường xem xét |
| --- | --- |
| Sai schema, lỗi pipeline, feature tính sai | Sửa pipeline và kiểm tra lại dữ liệu |
| Thiếu hoặc sai nhãn | Sửa quy trình gán nhãn, kiểm toán mẫu nhãn |
| Phân phối thay đổi nhưng mô hình vẫn phù hợp | Tiếp tục giám sát, đánh giá theo nhóm |
| Calibration suy giảm | Hiệu chỉnh xác suất nếu được xác nhận là phù hợp |
| Ngưỡng quyết định không còn phù hợp | Điều chỉnh ngưỡng theo chi phí nghiệp vụ và ràng buộc vận hành |
| Quan hệ feature–target thay đổi | Đánh giá lại feature, dữ liệu huấn luyện và phương án huấn luyện lại |
| Latency hoặc lỗi serving tăng | Khắc phục hệ thống, kiểm tra feature parity và fallback |

Sau khi thay đổi, phải đánh giá lại bằng tập dữ liệu độc lập phù hợp, so sánh với baseline và kiểm tra các nhóm quan trọng. Không nên tự động retrain chỉ vì một cảnh báo drift.

## Kết luận: một quy trình nghiên cứu đúng cần trả lời được gì?

Một đánh giá tốt về suy giảm hiệu năng sau triển khai phải có đủ bốn đầu ra:

1. Detection: hiệu năng nào suy giảm, bắt đầu từ khi nào, mức giảm bao nhiêu?
2. Localization: suy giảm tập trung ở thời gian, nhóm dữ liệu, feature hoặc loại lỗi nào?
3. Diagnosis: bằng chứng nào ủng hộ hoặc bác bỏ từng giả thuyết về nguyên nhân?
4. Validation: sau khi sửa, hiệu năng có phục hồi trên đánh giá độc lập không, và độ bất định của kết quả là bao nhiêu?

<!-- EN -->

## The big picture

After deployment, a machine learning model's performance can degrade. When we see signs of this, we should not pick a metric or run a statistical test right away to see how the model has degraded. Instead, we need to build a **process** for diagnosing the causes of performance degradation.

The reason is that detecting degradation, finding its cause and proving that the cause produced the drop are three different tasks. A model can have data drift without losing performance. The reverse also happens: performance can drop even when the usual drift checks find nothing unusual.

This post splits that process into 6 steps:

- Step 1: Confirm the drop (compare current performance with the baseline, using the same metric definition and a suitable evaluation)
- Step 2: Define the scope (check input data, predictions, true labels, each user group and the serving system)
- Step 3: Diagnose hypotheses (check data drift, data quality, calibration, threshold changes and the system)
- Step 4: Break down the drop (split by time, feature, segment and error type to see which part drives the drop)
- Step 5: Measure size and certainty (use suitable metrics, confidence intervals, statistical tests)
- Step 6: Verify the cause and act (run a controlled comparison, fix the bug or update the model, evaluate again on independent data before deployment)

Each step answers a different question.

![Diagram of the six steps for diagnosing degradation](assets/img/posts/quy-trinh-chan-doan-nguyen-nhan-suy-giam/quy-trinh.svg "Figure 1. The six steps of the process, following the sections below")

## Step 1: How do we know performance has really dropped?

First, we need to define which performance is dropping. No single metric fits every problem.

Suppose a fraud classifier has a baseline AUC = 0.94. After deployment, AUC measured on labeled data falls to 0.86. This is a sign worth investigating. It is not yet enough to conclude that the model has really degraded: the new data may be harder, the labeling may have changed, or the evaluation process may be broken.

Metrics to track by problem type:

| Problem | Main metric | Extra metrics |
| --- | --- | --- |
| Binary classification | PR-AUC or ROC-AUC | Precision, Recall, F1, confusion matrix |
| Imbalanced classification | PR-AUC, Recall at a target Precision | Precision, F1, false-positive rate |
| Regression | MAE, RMSE | \(R^2\), residual distribution |
| Time-series forecasting | MAE, RMSE, MASE or WAPE as suitable | Error by forecast horizon |
| Probability prediction | Brier score, log loss | Calibration curve, calibration slope |
| Ranking | NDCG@k, MAP@k, Recall@k | Hit rate@k |
| Classification at an operating threshold | Metric at the threshold in use | FP/FN cost, alert rate |

Rule: choose a metric based on how the model is used and what errors cost, not because the metric is popular.

For example, in fraud detection, ROC-AUC can stay high while Recall at the operating threshold falls sharply. This means the model still ranks cases fairly well, but the system may miss more fraudulent transactions.

How to compare baseline and production:

- Use the same label definition, metric calculation and data filtering rules.
- Compare equivalent time periods, and check for seasonality and changes in data mix.
- Report the absolute change, the relative change and the uncertainty of the estimate.
- If possible, evaluate the old and new models on the same labeled sample for a fair comparison.

Example:

$$
\Delta \text{AUC} = 0.86 - 0.94 = -0.08
$$

So AUC dropped by 0.08 points. To know whether this drop is reliable, we need a confidence interval or a suitable test. To know why AUC dropped, we have to keep diagnosing in the next steps.

## Step 2: Which aspects should we evaluate?

Once we have confirmed signs of degradation, we split the problem into five groups to check.

### A. Data quality

Question: is the production data wrong, missing or in a different format compared with the training data?

- Metrics: missing rate, duplicate rate, invalid-value rate, schema violation rate, rate of values outside the valid range.
- Methods: data validation, schema checks, distribution checks and business-logic checks.
- Example: the missing rate of one feature rises from 1% to 18%.

### B. Data drift

Question: does the production input data differ from the reference data?

- Metrics: PSI, KS statistic, Jensen–Shannon divergence, Wasserstein distance.
- Methods: compare the distribution of each feature, check drift over time and by segment.
- Example: the share of transactions from mobile devices rises sharply.

Note: drift tells us the data has changed. It does not by itself prove the model has lost performance.

*See also:* measuring distribution shift with a domain classifier and PSI, in [Detecting data shift: domain classifiers, PSI and case-mix shift](#post-thay-doi-mo-hinh)

### C. The relationship between inputs and outcomes (Concept drift)

Question: for the same kind of input, has the probability or the rule that produces the label changed?

- Metrics: Recall, Precision, MAE, RMSE, log loss, Brier score (depending on the problem).
- Methods: evaluate on new labels, compare errors by feature/group/time, check the feature–target relationship.
- Example: fraud behavior changes, so features that used to be useful no longer separate the classes well.

You cannot confirm concept drift by looking only at the distribution of \(X\). You usually need labels or indirect evidence.

### D. Prediction behavior and decision threshold

Question: are the model's predictions skewed or overconfident, or is it using a threshold that no longer fits?

- Metrics: score distribution, positive prediction rate, calibration error, Brier score, Precision/Recall at the threshold in use.
- Methods: reliability diagram, calibration analysis, threshold analysis.
- Example: predicted probabilities still rank well, but a probability of 0.8 no longer matches an event rate of about 80%.

*See also:* [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### E. Operational performance

Question: is the model being called correctly and returning results on time?

- Metrics: latency p50/p95/p99, timeout rate, error rate, throughput, fallback rate, rate of missing features at serving time.
- Methods: log tracing, service monitoring, comparing online and offline features.
- Example: the model is still good offline, but one feature in production has the wrong unit, which leads to wrong predictions.

Groups A, B, D and E can be monitored quite early. Group C usually needs true labels, and labels can arrive days or weeks late.

## Step 3: Choose a method to test each hypothesis

Each group in the previous step suggests a few hypotheses about the cause of the drop. Testing each one takes the right method, because not every method answers the same question. The table below is a practical map for choosing a method.

| Question to answer | Method | What you get |
| --- | --- | --- |
| Has performance really dropped? | Compare metrics over time, confidence interval, suitable test | Size of the drop and its uncertainty |
| Has the input distribution changed? | PSI, KS, Wasserstein, JS divergence | Features or distributions that show drift |
| When did the drop start? | Control chart, CUSUM, change-point detection | Time point or period of abnormal behavior |
| Which group is affected? | Slice analysis, subgroup metrics | User groups, time periods or data types with rising errors |
| How is the model wrong? | Error analysis, confusion matrix, residual analysis | False positives, false negatives or dominant error patterns |
| Does noisy data weaken the model? | Robustness test, noise stress test | Degradation under noisy conditions |
| Is the new model really better? | Paired bootstrap CI, suitable comparison test | Uncertainty interval of the performance difference |
| Does fixing the cause improve results? | Controlled experiment, replay/backtesting, shadow or canary deployment | Before–after evidence, or evidence across options |

Example: using CUSUM to detect change over time.

Suppose the baseline MAE is 10. We want to detect errors that rise gradually, not just a single abnormal spike. CUSUM accumulates the deviation of a metric from its baseline level. One form of one-sided CUSUM for detecting a rise in MAE is:

$$
S_t^+ = \max(0,S_{t-1}^+ + e_t-k)
$$

Where:

- \(e_t\): the observed MAE in period \(t\) minus the baseline MAE.
- \(k\): the small deviation we accept or want to ignore.
- \(S_t^+\): the cumulative sum of deviations.
- \(h\): the alert threshold, set from the properties of the data and the acceptable false-alarm rate.

When \(S_t^+>h\), the system raises an alert. The values of \(k\) and \(h\) must be tuned to the baseline data, the noise level and the monitoring frequency; they should not be chosen arbitrarily.

CUSUM only detects change; it does not identify the cause. After an alert, we still have to check the data, the affected groups, the labels and the serving system.

## Step 4: Break down the drop to find the cause

This is the most important step in the diagnosis. We do not only ask "which metric dropped?" but "which part of the system or the data contributes to that drop?".

In practice, break it down along four directions:

1. By time: when did the errors start rising? Does it match an update to a feature, the pipeline, the model or a business policy?
2. By feature: which features changed the most? Do samples with those features have more errors?
3. By segment: does performance drop on all the data or only on one group, such as a device type, a region or a customer group?
4. By error type: are false negatives, false positives, large errors or poorly calibrated probabilities increasing?

An illustrative example for a fraud detection model:

| Observation | Hypothesis to test | Next check |
| --- | --- | --- |
| Recall drops, Precision stays about the same | The model misses more cases | Check false negatives by time and group |
| AUC stays about the same but Precision at the threshold drops | The fraud rate or the score distribution changed | Check prevalence, the PR curve and the threshold |
| Both AUC and Recall drop | Discrimination has weakened, or the data/labels have problems | Check concept drift, feature quality and labels |
| Only one device group degrades | Features or behavior of that group changed | Slice analysis, check the pipeline by device |
| Large feature drift but the metric is stable | The data changed but has not yet affected predictions much | Keep monitoring and confirm with labels |

The observations in the table only generate hypotheses. They are not causal conclusions.

**How do we verify a cause?**

Suppose we suspect that `feature transaction_frequency` is computed incorrectly after a pipeline update.
A sound verification process:

- Compare the feature values in the production logs with values recomputed from the raw data.
- Check whether samples with wrong feature values have a higher error rate.
- Recompute the feature with the correct logic, then run the model again on the same sample.
- Compare the metric before and after the fix, using the same labels and the same evaluation sample.
- Compute the confidence interval of the performance difference, and check for other factors that could confound the result.

If fixing the feature restores performance on the same evaluation set, that is stronger evidence than just seeing feature drift happen at the same time as the metric drop. Still, how strong the causal conclusion is depends on how well other changes are controlled.

## Step 5: Which metric lets us conclude that the drop is reliable?

Both when we first confirm the drop and when we compare performance before and after a fix, we need to know whether the observed difference can be trusted. Performance metrics tell us how good the model is, while confidence intervals and tests help us judge how uncertain the result is.

Suppose two versions of a model are evaluated on the same 1,000 samples:

- Model A has Accuracy = 91%.
- Model B has Accuracy = 92%.

The observed difference is 1 percentage point. But these two numbers alone are not enough to conclude reliably that B is better.

We can use a paired bootstrap confidence interval:

1. Sample with replacement from the 1,000 test samples.
2. Use exactly the same drawn samples for both model A and model B.
3. Compute the metric difference between the two models.
4. Repeat many times to build a distribution of the difference.
5. Compute the confidence interval, for example 95%.

If the confidence interval of the difference does not contain 0, that is statistical evidence that the difference is not 0, within the method and assumptions used. If the interval contains 0, we do not have enough evidence of a difference; this does not prove the two models are equivalent.

If the data has a dependence structure, such as many records from the same customer or time-series data, the bootstrap must preserve that structure. A plain row-level bootstrap can produce confidence intervals that are too narrow.

*See also:* definitions of each metric and how to choose one, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

## Step 6: From diagnosis to action

Only once we have evidence of the cause do we choose how to respond.

| Cause with evidence | Action usually considered |
| --- | --- |
| Wrong schema, pipeline bug, feature computed incorrectly | Fix the pipeline and check the data again |
| Missing or wrong labels | Fix the labeling process, audit a sample of labels |
| Distribution changed but the model still fits | Keep monitoring, evaluate by group |
| Calibration degraded | Recalibrate probabilities if this is confirmed to be appropriate |
| Decision threshold no longer fits | Adjust the threshold based on business costs and operational constraints |
| Feature–target relationship changed | Re-evaluate features, training data and retraining options |
| Latency or serving errors increased | Fix the system, check feature parity and fallback |

After a change, evaluate again on a suitable independent dataset, compare with the baseline and check the important groups. Do not retrain automatically just because of a drift alert.

## Conclusion: what should a sound investigation be able to answer?

A good evaluation of post-deployment performance degradation must produce four outputs:

1. Detection: which performance dropped, when did it start, and by how much?
2. Localization: is the drop concentrated in a time period, a data group, a feature or an error type?
3. Diagnosis: what evidence supports or rejects each hypothesis about the cause?
4. Validation: after the fix, does performance recover on an independent evaluation, and how uncertain is the result?
