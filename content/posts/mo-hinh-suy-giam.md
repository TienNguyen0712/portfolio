---
category: "mlops"
date: { "vi": "16/10/2026", "en": "Oct 16, 2026" }
title: { "vi": "Mô hình dự đoán tử vong sepsis suy giảm ra sao sau 12 năm? Kiểm định theo thời gian trên MIMIC-IV", "en": "How sepsis mortality models drift over 12 years: a temporal validation on MIMIC-IV" }
description: { "vi": "Huấn luyện mô hình trên dữ liệu 2008–10, đóng băng rồi đo trên các năm sau: AUROC giảm nhẹ, calibration lệch khác nhau giữa Logistic Regression và LightGBM, và huấn luyện lại bằng dữ liệu mới hiệu quả hơn hiệu chỉnh.", "en": "Train on 2008–10, freeze, and measure on later years: AUROC dropped slightly, calibration drifted differently for logistic regression and LightGBM, and refitting on recent data beat recalibration." }
tags: { "vi": ["Học máy", "Y tế", "Suy giảm mô hình", "MIMIC-IV"], "en": ["Machine learning", "Healthcare", "Model degradation", "MIMIC-IV"] }
views: 2
---

## Tóm tắt nhanh

Bài này trình bày một nghiên cứu kiểm định theo thời gian trên MIMIC-IV. Nghiên cứu đặt câu hỏi: một mô hình dự đoán tử vong cho bệnh nhân sepsis, xây dựng trên dữ liệu cũ, sẽ hoạt động ra sao với bệnh nhân của những năm sau, và nên cập nhật mô hình đó khi nào, bằng cách nào? Cuối bài có phần bài học cho người làm Machine Learning. Các kết quả chính:

- Mô hình dự đoán tử vong cho bệnh nhân sepsis trong ICU được huấn luyện trên dữ liệu 2008–10, đóng băng, rồi đánh giá trên ba giai đoạn tiếp theo của MIMIC-IV, mỗi giai đoạn dài ba năm (tổng cộng 12.528 bệnh nhân).
- Tỷ lệ tử vong tăng từ 11,3% lên 18,7%. Sau 12 năm, AUROC giảm khoảng 0,03. Mức giảm này không có ý nghĩa thống kê, nhưng cũng không đủ để chứng minh AUROC ổn định.
- Calibration lệch theo cách phụ thuộc vào loại mô hình: LightGBM và SOFA ngày càng đoán thấp nguy cơ, còn Logistic Regression thì gần như không.
- Huấn luyện lại bằng dữ liệu gần đây cải thiện mô hình nhiều hơn hiệu chỉnh xác suất. Với cùng số lượng mẫu, dữ liệu mới tốt hơn dữ liệu cũ.
- Một quy tắc chọn cách cập nhật, với các ngưỡng được chốt trước bằng mô phỏng, đã không cập nhật khi drift còn nhỏ và đã chọn huấn luyện lại khi drift lớn nhất.

---

## I. Vì sao cần nghiên cứu này?

Phần lớn mô hình dự đoán lâm sàng được đánh giá bằng cách chia ngẫu nhiên hoặc cross-validation trên dữ liệu cùng giai đoạn với lúc huấn luyện. Nhưng khi đưa vào sử dụng, mô hình gặp dữ liệu của tương lai: phác đồ điều trị, cách ghi chép hồ sơ, cách mã hóa bệnh và đặc điểm bệnh nhân đều đã thay đổi. Sepsis là trường hợp điển hình, vì định nghĩa, cách nhận biết và cách điều trị đều thay đổi nhiều trong thập kỷ qua.

Các nghiên cứu trước còn ba khoảng trống:

1. **Chỉ nhìn AUROC.** Một mô hình có thể giữ nguyên AUROC nhưng xác suất dự đoán ngày càng sai. Trong khi đó, chính xác suất mới là thứ bác sĩ dùng để tư vấn và đặt ngưỡng quyết định.
2. **Tập trung vào làm mô hình "bền" hơn**, mà ít khi tách riêng khả năng phân biệt và calibration để xem cái nào thay đổi.
3. **Chọn cách cập nhật mô hình sau khi đã nhìn dữ liệu kiểm tra**, rồi lại chấm điểm trên chính dữ liệu đó. Cách làm này cho kết quả đẹp hơn thực tế.

Nghiên cứu này đặt ra ba mục tiêu:
- Đo riêng mức thay đổi của khả năng phân biệt và của calibration theo thời gian.
- Tìm nguồn gốc của sự thay đổi.
- Đánh giá một quy tắc chọn cách cập nhật mô hình, với toàn bộ protocol được chốt trước khi nhìn kết quả kiểm tra.

---

## II. Dữ liệu và thiết kế

### Chia theo thời gian

Dữ liệu là MIMIC-IV v3.1 của Beth Israel Deaconess Medical Center (Boston). MIMIC-IV dời ngày tháng của mỗi bệnh nhân để ẩn danh, và chỉ cho biết năm mốc (anchor year) của bệnh nhân nằm trong nhóm ba năm nào (`anchor_year_group`). Nghiên cứu dùng nhóm này làm trục thời gian:

| Giai đoạn | Vai trò | Số bệnh nhân | Tỷ lệ tử vong |
| --- | --- | --- | --- |
| 2008–10 | Huấn luyện và tinh chỉnh | 3.159 | 11,3% |
| 2011–13 | Tham chiếu: ngoài mẫu về thời gian nhưng gần lúc huấn luyện | 3.322 | 11,6% |
| 2014–16 | Kiểm tra 1 | 3.516 | 13,2% |
| 2017–19 | Kiểm tra 2 | 2.531 | 18,7% |
| 2020–22 | Chỉ dùng cho phân tích độ nhạy | 863 | — |

![Thiết kế nghiên cứu: chia dữ liệu theo năm và mốc dự đoán](assets/img/posts/mo-hinh-suy-giam/thiet-ke-nghien-cuu.svg "Hình 1. Chia MIMIC-IV theo nhóm năm và mốc thời gian dự đoán của một bệnh nhân")

### Một cái bẫy trong MIMIC-IV

`anchor_year_group` chỉ cho biết vị trí **năm mốc** của bệnh nhân. Một lần nhập viện xảy ra vài năm sau năm mốc thực ra thuộc giai đoạn muộn hơn. Nếu không xử lý, dữ liệu sẽ bị xếp sai giai đoạn:
- Có 87 lần nhập viện được xếp vào 2008–19 nhưng lại có ghi chép về chăm sóc COVID-19.
- Trong 2017–19, 22% số lần nhập viện lệch năm mốc không có dữ liệu thuốc truyền (input events), trong khi con số này là 0% ở nhóm không lệch.

Vì vậy nghiên cứu chỉ giữ những lần nhập viện xảy ra đúng năm mốc (year offset = 0), là những lần mà nhóm năm phản ánh đúng thời gian thật.

### Vì sao loại 2020–22?

Trong MIMIC-IV 3.1, khoảng 58% số lần nhập ICU giai đoạn 2020–22 thiếu dữ liệu thuốc truyền (gồm cả thuốc vận mạch), so với 4–6% ở các giai đoạn trước. Thiếu dữ liệu này làm sai biến "có dùng thuốc vận mạch", sai thành phần tim mạch của SOFA và sai cả việc xác định Sepsis-3. Giai đoạn này chỉ được dùng trong phân tích độ nhạy, với 863 bệnh nhân có dữ liệu đầy đủ.

### Đối tượng và nhãn

- Người lớn (≥ 18 tuổi), lần nhập ICU đầu tiên, thỏa Sepsis-3 với thời điểm khởi phát trước thời điểm dự đoán.
- **Thời điểm dự đoán `t₀`** = vào ICU + 24 giờ. Bệnh nhân phải còn sống và còn nằm viện tại `t₀`.
- **Nhãn chính:** tử vong trong thời gian nằm viện, xảy ra sau `t₀`. Hồ sơ có thông tin tử vong mâu thuẫn (có cờ tử vong nhưng không có thời điểm, hoặc tử vong trước `t₀`) bị loại.
- **Nhãn phụ** (phân tích độ nhạy): tử vong hoặc chuyển sang chăm sóc cuối đời (hospice).

---

## III. Mô hình

Trên nhóm bệnh nhân này, nghiên cứu xây dựng hai mô hình học máy (Logistic Regression và LightGBM) và một mô hình so sánh dựa trên SOFA. Hai mô hình học máy dùng 37 biến dự báo, tất cả đều đo trước `t₀`:
- Tuổi, giới tính.
- 8 chỉ số sinh hiệu (nhịp tim, huyết áp, nhịp thở, nhiệt độ, SpO₂, GCS).
- 24 chỉ số xét nghiệm trong 24 giờ đầu, lấy giá trị xấu nhất theo hướng sinh lý.
- Có dùng thuốc vận mạch, thở máy xâm lấn, lọc máu hay không.

Các điểm số mức độ nặng (như SOFA) không được dùng làm biến dự báo. Nếu dùng, sự thay đổi của chính điểm số sẽ lẫn với sự thay đổi của các thành phần bên trong nó.

| Mô hình | Cấu hình |
| --- | --- |
| Logistic Regression (LR) | Phạt L1, C = 0,37. Điền khuyết bằng trung vị kèm cột chỉ báo thiếu, chuẩn hóa robust |
| LightGBM | 700 cây, learning rate 0,0087, 63 lá, tối thiểu 161 mẫu mỗi lá. Tự xử lý giá trị thiếu |
| SOFA (so sánh) | Đổi điểm SOFA thành xác suất bằng một logistic regression fit trên 2008–10 |

Siêu tham số được tìm một lần bằng Optuna (40 lần thử), tối thiểu log-loss trong cross-validation 5-fold trên 2008–10. Sau đó mô hình được huấn luyện lại trên toàn bộ 2008–10 và đóng băng. Nghiên cứu không cân bằng lại lớp, vì mục tiêu là xác suất có calibration tốt.

---

## IV. Cách đánh giá

Vì mục tiêu là đo riêng khả năng phân biệt và calibration, mỗi mô hình được chấm trên nhiều metric:

| Khía cạnh | Metric | Giá trị lý tưởng |
| --- | --- | --- |
| Phân biệt | AUROC, Average precision | Càng cao càng tốt |
| Độ chính xác tổng thể | Brier score, scaled Brier | Brier càng thấp càng tốt |
| Calibration tổng thể | CITL (calibration-in-the-large) | 0 |
| Độ cực đoan của dự đoán | Calibration slope | 1 |
| Số ca tử vong thật so với dự đoán | Tỷ số O:E (observed : expected) | 1. Lớn hơn 1 nghĩa là mô hình đoán thấp |

Có hai lựa chọn quan trọng trong cách đánh giá:

**1. Mốc so sánh là giai đoạn 2011–13, không phải cross-validation.** Cross-validation trên 2008–10 cho kết quả lạc quan, vì dữ liệu kiểm tra cùng thời với dữ liệu huấn luyện. Giai đoạn 2011–13 đã nằm ngoài mẫu về thời gian nhưng còn gần lúc huấn luyện, nên là mốc "drift thấp" hợp lý hơn.

**2. Kiểm định tương đương, không chỉ kiểm định khác biệt.** "AUROC không giảm có ý nghĩa thống kê" không có nghĩa là "AUROC ổn định". Nghiên cứu chốt trước một biên tương đương ±0,03 cho AUROC. Mô hình chỉ được coi là ổn định khi khoảng tin cậy 90% của mức thay đổi nằm trọn trong biên này (kiểm định hai phía một chiều, TOST).

Khoảng tin cậy được tính bằng bootstrap theo bệnh nhân (1.000 lần). So sánh với SOFA dùng kiểm định DeLong có hiệu chỉnh Holm. Ngoài ra còn có decision curve analysis để đo lợi ích lâm sàng, và phân tích theo nhóm tuổi và giới tính.

*Xem thêm:* ý nghĩa của từng metric, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

*Xem thêm:* CITL, calibration slope và ECE, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

---

## V. Kết quả 1: Mô hình đóng băng thay đổi thế nào?

### Bệnh nhân nặng hơn và tỷ lệ tử vong tăng

Trong 12.528 bệnh nhân, 1.677 người (13,4%) tử vong trong viện sau `t₀`. Tuổi, giới tính và điểm SAPS II gần như không đổi giữa các giai đoạn, nhưng:
- Tỷ lệ tử vong tăng từ 11,3% lên 18,7%. Sau khi hiệu chỉnh theo tuổi và SOFA, nguy cơ vẫn cao hơn (2017–19 so với 2008–10: OR 1,52, KTC 95% 1,30–1,78).
- Dùng thuốc vận mạch tăng từ 46,4% lên 58,9%, lọc máu tăng từ 3,4% lên 7,6%, trong khi thở máy xâm lấn giảm từ 65,8% xuống 52,4%.

### Hiệu năng theo từng giai đoạn

| Mô hình | Giai đoạn | AUROC (KTC 95%) | O:E | Calibration slope |
| --- | --- | --- | --- | --- |
| LR | 2011–13 | 0,801 (0,777–0,823) | 0,93 | 0,91 |
| LR | 2014–16 | 0,804 (0,783–0,825) | 0,93 | 0,91 |
| LR | 2017–19 | 0,774 (0,751–0,797) | 0,95 | 0,82 |
| LightGBM | 2011–13 | 0,828 (0,808–0,847) | 1,07 | 0,87 |
| LightGBM | 2014–16 | 0,827 (0,809–0,845) | 1,09 | 0,86 |
| LightGBM | 2017–19 | 0,801 (0,779–0,821) | 1,23 | 0,86 |
| SOFA | 2011–13 | 0,682 (0,653–0,713) | 0,99 | 0,97 |
| SOFA | 2014–16 | 0,703 (0,677–0,730) | 1,08 | 1,06 |
| SOFA | 2017–19 | 0,707 (0,678–0,735) | 1,36 | 1,01 |

![Hiệu năng của các mô hình đóng băng theo thời gian](assets/img/posts/mo-hinh-suy-giam/hieu-nang-theo-thoi-gian.png "Hình 2. AUROC (A), tỷ số O:E (B) và calibration slope (C) của mô hình đóng băng qua các giai đoạn. Thanh lỗi là khoảng tin cậy 95%")

### Đọc kết quả

**Khả năng phân biệt giảm nhẹ, và không thể coi là ổn định.** AUROC giữ nguyên ở 2014–16, rồi giảm ở 2017–19: LR giảm 0,027 (KTC 95% −0,059 đến 0,006), LightGBM giảm 0,026 (−0,055 đến 0,002). Cả hai khoảng tin cậy đều chứa 0, nên nếu chỉ kiểm định khác biệt thì sẽ kết luận "không giảm". Nhưng không mô hình nào chứng minh được tương đương trong biên ±0,03. Với LightGBM, khoảng tin cậy 90% (−0,050 đến −0,004) còn nằm hoàn toàn dưới 0.

**Calibration lệch khác nhau tùy loại mô hình.**
- **LR:** O:E gần như đứng yên (0,93 → 0,95), nhưng slope giảm từ 0,91 xuống 0,82, tức dự đoán trở nên quá cực đoan với nhóm bệnh nhân mới.
- **LightGBM:** O:E tăng từ 1,07 lên 1,23 (chênh 0,16, KTC 95% 0,03–0,29). Số ca tử vong thật ngày càng vượt số mô hình dự đoán.
- **SOFA:** lệch nhiều nhất, O:E tăng từ 0,99 lên 1,36.

Cả hai mô hình học máy đều tốt hơn SOFA ở mọi giai đoạn (chênh AUROC của LightGBM so với SOFA: 0,146, 0,124 và 0,094; mọi p < 0,001 sau hiệu chỉnh Holm). Tuy vậy, khoảng cách này thu hẹp dần theo thời gian.

---

## VI. Kết quả 2: Drift đến từ đâu?

Để tìm hiểu vì sao hiệu năng của các mô hình đóng băng thay đổi, nghiên cứu chốt trước bốn giả thuyết, mỗi giả thuyết được kiểm tra bằng một công cụ:

| Giả thuyết | Công cụ | Kết quả |
| --- | --- | --- |
| Tỷ lệ tử vong thay đổi | Tỷ lệ theo giai đoạn, OR đã hiệu chỉnh | Tăng thật, kể cả sau hiệu chỉnh tuổi và SOFA |
| Mức độ thiếu dữ liệu thay đổi | Tỷ lệ thiếu theo biến và giai đoạn | Lactate và đông máu ít thiếu hơn; pH và PaO₂/FiO₂ thiếu nhiều hơn ở 2017–19 |
| Đặc điểm bệnh nhân thay đổi (case-mix) | SMD, PSI, domain classifier | Domain classifier tách mỗi giai đoạn khỏi 2008–10 với AUROC 0,82, 0,95 và 0,98 |
| Quan hệ biến – kết quả thay đổi | Local refit gain | Huấn luyện lại ngay trong giai đoạn kiểm tra cải thiện AUROC của LightGBM |

**Case-mix thay đổi dần dần.** Domain classifier gần như phân biệt hoàn toàn 2017–19 với 2008–10 (AUROC 0,98). Các biến thay đổi nhiều nhất là chloride, anion gap và bicarbonate (độ lệch chuẩn hóa khoảng ±0,5), cùng với tỷ lệ dùng thuốc vận mạch và thở máy.

**Phân rã mức suy giảm chỉ mang tính mô tả.** Nghiên cứu dự định phân rã sự thay đổi hiệu năng thành phần do tỷ lệ tử vong, phần do case-mix và phần chưa giải thích được, bằng trọng số tỷ lệ mật độ. Nhưng cách tính này không đạt tiêu chí cân bằng đã chốt trước (cỡ mẫu hiệu dụng chỉ còn 41%, 19% và 15%), nên kết quả không được dùng để kết luận. Ở mức mô tả, thay đổi tỷ lệ tử vong là thành phần đóng góp lớn nhất vào sự lệch O:E ở 2017–19.

**Huấn luyện lại có lợi ở giai đoạn sau, nhưng không có lợi ở giai đoạn tham chiếu.** "Local refit gain" là mức chênh AUROC giữa một mô hình huấn luyện lại ngay trong giai đoạn đó (dự đoán out-of-fold, giữ nguyên siêu tham số) và mô hình đóng băng:

| Mô hình | 2011–13 | 2014–16 | 2017–19 |
| --- | --- | --- | --- |
| LightGBM | −0,015 | +0,029 (0,015–0,045) | +0,023 (0,008–0,039) |
| LR | −0,014 | +0,019 (0,007–0,032) | +0,010 (−0,004 đến 0,023) |

Ở 2011–13, huấn luyện lại còn làm AUROC giảm, đúng như kỳ vọng với một giai đoạn ít drift. Ở các giai đoạn sau, mức tăng dương cho thấy mô hình đóng băng đã bỏ lỡ những thay đổi về case-mix hoặc về quan hệ giữa biến và kết quả. Mức tăng này gợi ý (nhưng không chứng minh) rằng có concept drift.

### Vì sao LR và LightGBM lệch khác nhau?

Bệnh nhân giai đoạn sau có SOFA cao hơn, dùng thuốc vận mạch nhiều hơn và rối loạn kiềm toan nặng hơn.
- **Logistic Regression ngoại suy được:** nguy cơ dự đoán tăng tuyến tính theo các biến này, nên đuổi kịp tỷ lệ tử vong tăng.
- **Cây quyết định không dự đoán vượt ra ngoài vùng nguy cơ đã học** từ dữ liệu huấn luyện. Bệnh nhân nặng hơn trước vẫn chỉ nhận mức nguy cơ cao nhất từng thấy, nên LightGBM đoán thấp dần.

Tuy vậy, LR cũng không hoàn toàn ổn: slope giảm xuống 0,82, và O:E của nó gần 1 một phần chỉ vì ngay từ đầu nó đã hơi đoán cao. Calibration tốt ở loại mô hình này không đảm bảo calibration tốt ở loại khác, nên việc giám sát phải làm riêng cho từng mô hình.

### Một nguyên nhân nằm ngoài dữ liệu sinh lý

Tỷ lệ tử vong tăng trong khi tuổi gần như không đổi và SOFA chỉ tăng nhẹ là điều bất thường, vì các báo cáo dân số cho thấy tử vong do sepsis đang giảm. Một manh mối là mã DNR (không hồi sức) lúc xuất viện tăng từ 1,1% lên 26,5%:
- Bước nhảy từ 1,1% (2008–10) lên 13,9% (2011–13) trùng với thời điểm ICD-9 ra mã riêng cho DNR (V49.86, tháng 10/2010). Vì vậy một phần xu hướng này đến từ cách mã hóa, không phải từ thực hành lâm sàng.
- Ở nhóm không có mã DNR, tỷ lệ tử vong lại **giảm** (10,8% xuống 5,4–6,3%) và mô hình ngày càng đoán **cao** (O:E của LR từ 0,57 xuống 0,39).

Mã DNR được ghi sau `t₀`, nên phân tích này chỉ mang tính mô tả. Nhưng nó cho thấy một tỷ số O:E tổng thể có thể che giấu hai xu hướng ngược chiều ở hai nhóm bệnh nhân khác nhau.

*Xem thêm:* PSI, domain classifier và case-mix shift, trong bài [Nhận biết dữ liệu thay đổi: Domain Classifier, PSI và Case-mix shift](#post-thay-doi-mo-hinh)

*Xem thêm:* quy trình từ phát hiện đến kết luận, trong bài [Một quy trình đánh giá Suy giảm hiệu năng](#post-quy-trinh-chan-doan-nguyen-nhan-suy-giam)

---

## VII. Kết quả 3: Cập nhật mô hình thế nào?

Câu hỏi thực tế tiếp theo là khi nào nên cập nhật mô hình đóng băng, và cập nhật bằng cách nào.

### Bốn cách cập nhật, từ nhẹ đến nặng

| Cách | Làm gì |
| --- | --- |
| Không cập nhật | Giữ nguyên mô hình đóng băng |
| Cập nhật intercept | Ước lượng lại CITL, dời toàn bộ xác suất lên hoặc xuống |
| Platt scaling | Ước lượng lại cả intercept và slope |
| Huấn luyện lại (refit) | Huấn luyện lại trên dữ liệu gộp: dữ liệu phát triển cộng dữ liệu cập nhật |

### Quy tắc chọn cách cập nhật

Quy tắc chạy trên dữ liệu cập nhật, theo thứ bậc:
1. **Huấn luyện lại** nếu cận dưới KTC 95% của local refit gain (AUROC) lớn hơn 0,005 và có ít nhất 100 ca tử vong.
2. Nếu không, **Platt scaling** nếu slope khác 1 rõ rệt (KTC không chứa 1 và lệch hơn 0,15) và có ít nhất 100 ca tử vong.
3. Nếu không, **cập nhật intercept** nếu KTC của CITL không chứa 0 (cần ít nhất 30 ca tử vong).
4. Nếu không, **không cập nhật**.

Các ngưỡng (0,005; 0,15; 30; 100) không được chọn trên dữ liệu thật. Chúng được chọn trên một mô phỏng chỉ dùng biến của 2008–10, trong đó nhãn được sinh lại theo năm kịch bản đã biết trước: không drift, lệch intercept, lệch slope, lệch cả hai, và thay đổi quan hệ của một biến. Bộ ngưỡng có mức "hối tiếc" Brier thấp nhất so với lựa chọn lý tưởng được chốt ngày 08/11/2026, trước khi dùng đến giai đoạn kiểm tra.

**Kiểm tra quy tắc:**
- Trong mô phỏng, quy tắc chỉ gây hại (Brier xấu hơn không cập nhật quá 0,0005) ở 3,8% số lần chạy.
- Ở giai đoạn 2011–13, nơi gần như không có drift, quy tắc chọn không cập nhật trong 13/15 lần với LR và 12/15 lần với LightGBM. Đây đúng là hành vi mong muốn.

### Đánh giá cuốn chiếu (rolling-origin)

Mô hình đóng băng được cập nhật bằng dữ liệu của giai đoạn trước, rồi chấm điểm trên toàn bộ giai đoạn sau: 2014–16 được cập nhật bằng 2011–13, và 2017–19 bằng 2014–16. Nhãn của giai đoạn đang chấm điểm không bao giờ được dùng để fit, tinh chỉnh hay chọn bất cứ thứ gì.

| Mô hình | Giai đoạn kiểm tra | Quy tắc chọn | O:E sau cập nhật | ΔBrier so với không cập nhật |
| --- | --- | --- | --- | --- |
| LR | 2014–16 | Không cập nhật | 0,93 | ≈ 0 |
| LR | 2017–19 | Huấn luyện lại | 1,02 | −0,0029 (−0,0048 đến −0,0009) |
| LightGBM | 2014–16 | Không cập nhật | 1,09 | 0 |
| LightGBM | 2017–19 | Huấn luyện lại | 1,21 | −0,0073 (−0,0104 đến −0,0042) |

![Tỷ số O:E dưới bốn chiến lược cập nhật](assets/img/posts/mo-hinh-suy-giam/chien-luoc-cap-nhat.png "Hình 3. Tỷ số O:E ở các giai đoạn kiểm tra dưới bốn chiến lược cập nhật: (A) Logistic Regression, (B) LightGBM")

Ở 2017–19, huấn luyện lại cho Brier thấp nhất trong bốn chiến lược với cả hai mô hình, và quy tắc đã chọn đúng nó. Sau khi huấn luyện lại, LR có calibration tốt (O:E 1,02), nhưng LightGBM vẫn đoán thấp (O:E 1,21). Cập nhật intercept đưa O:E của LightGBM về 1,13 nhưng không cải thiện được AUROC.

Quy tắc có một điểm yếu là phản ứng chậm. Ở 2014–16, quy tắc không cập nhật, vì drift chưa đủ rõ trong dữ liệu 2011–13. Trong khi đó, nếu cập nhật intercept thì O:E của LightGBM đã có thể về 1,03.

### Dữ liệu mới hay dữ liệu nhiều?

Nghiên cứu so sánh các cách chọn dữ liệu huấn luyện: cố định (2008–10), mở rộng (mọi giai đoạn trước), cuốn chiếu (chỉ giai đoạn liền trước), và các thiết kế giữ nguyên cỡ mẫu để tách tác động của "mới" khỏi tác động của "nhiều".

- Mở rộng dữ liệu huấn luyện tăng AUROC của LightGBM ở 2017–19 thêm 0,033 (0,022–0,046) so với thiết kế cố định.
- **Với cùng cỡ mẫu, dữ liệu gần nhất tốt hơn dữ liệu cũ:** +0,031 ở 2014–16 và +0,018 ở 2017–19.
- Với LR, mức cải thiện nhỏ hơn (+0,014 khi mở rộng so với cố định ở 2017–19).

---

## VIII. Phân tích độ nhạy, nhóm con và lợi ích lâm sàng

**Đổi nhãn thành "tử vong hoặc chuyển hospice":** AUROC giảm có ý nghĩa ở 2017–19 (LR −0,034, LightGBM −0,036), và O:E của LightGBM lên tới 1,36. Việc chuyển hospice phụ thuộc vào các cuộc trao đổi về mục tiêu điều trị, điều mà dữ liệu sinh lý trong 24 giờ đầu không nắm bắt được.

**Thêm giai đoạn 2020–22 (n = 863):** AUROC giảm 0,049 (LR) và 0,077 (LightGBM) so với 2011–13, O:E của LightGBM là 1,53. Lần này huấn luyện lại không cải thiện khả năng phân biệt (local refit gain 0,002). Khi cách thu thập dữ liệu thay đổi đột ngột, không nên tin vào một quy tắc cập nhật tự động.

Đáng chú ý, AUROC của SOFA không giảm trong cả hai phân tích này. Điều đó gợi ý rằng tín hiệu tiên lượng vẫn còn, và thứ bị cũ dần là các quan hệ mà mô hình đa biến đã học.

**Nhóm ≥ 80 tuổi** có kết quả kém nhất: ở 2017–19, AUROC của LightGBM là 0,716, so với 0,815 và 0,831 ở hai nhóm trẻ hơn, và LightGBM đoán thấp nhiều nhất ở nhóm này (O:E 1,40). Giữa nam và nữ không có khác biệt nhất quán.

**Lợi ích lâm sàng:** trong decision curve analysis, cả hai mô hình có net benefit cao hơn SOFA ở mọi ngưỡng từ 5% đến 50%. Ở ngưỡng 20% trong 2017–19, net benefit là 0,074 (LightGBM), 0,067 (LR) và 0,048 (SOFA).

---

## IX. Bài học cho người làm Machine Learning

1. **Đánh giá theo thời gian, không chia ngẫu nhiên.** Cross-validation trên 2008–10 cho AUROC 0,840 với LightGBM, còn giai đoạn tham chiếu gần nhất chỉ đạt 0,828, và con số này tiếp tục giảm về sau.
2. **"Không khác biệt có ý nghĩa" không có nghĩa là "ổn định".** Hãy chốt trước một biên tương đương và kiểm tra xem khoảng tin cậy có nằm trong biên đó không.
3. **Theo dõi calibration, và theo dõi riêng cho từng loại mô hình.** AUROC có thể gần như đứng yên trong khi xác suất dự đoán ngày càng sai.
4. **Dữ liệu mới quan trọng hơn dữ liệu nhiều.** Khi tỷ lệ sự kiện hoặc case-mix thay đổi, hãy lên kế hoạch huấn luyện lại định kỳ, thay vì chỉ hiệu chỉnh xác suất.
5. **Hiểu dữ liệu được tạo ra như thế nào trước khi tin mô hình.** Cái bẫy anchor year và việc thiếu dữ liệu thuốc truyền năm 2020–22 đều làm sai kết luận nếu không phát hiện ra.
6. **Chốt protocol trước khi nhìn dữ liệu kiểm tra.** Mọi ngưỡng của quy tắc cập nhật được chọn trên mô phỏng và chốt trước, nên kết quả không bị "chọn sau khi đã biết đáp án".

---

## X. Hạn chế

- **Một bệnh viện:** chưa rõ kết quả có đúng cho bệnh viện hay hệ thống y tế khác không.
- **Cỡ mẫu phát triển nhỏ:** sau khi chỉ giữ những lần nhập viện đúng năm mốc, giai đoạn 2008–10 còn 356 ca tử vong cho 37 biến. Ngay từ giai đoạn tham chiếu, dự đoán của LightGBM đã quá cực đoan (slope 0,87).
- **Chỉ có hai cặp giai đoạn liên tiếp** cho đánh giá cuốn chiếu, nên so sánh giữa các chiến lược cập nhật chỉ mang tính mô tả.
- **Độ phân giải thời gian thấp:** MIMIC-IV chỉ cho nhóm ba năm, không có ngày tháng thật.
- **Phân rã drift không đạt tiêu chí cân bằng**, và trạng thái DNR trước `t₀` không đo được một cách đáng tin cậy.
- Chưa phân tích theo chủng tộc và sắc tộc.

---

## Kết luận

Sau 12 năm trên MIMIC-IV, các mô hình dự đoán tử vong sepsis đóng băng từ lúc phát triển đã mất một phần khả năng phân biệt. Sự lệch calibration phụ thuộc vào loại mô hình: LightGBM và SOFA ngày càng đoán thấp nguy cơ, còn Logistic Regression giữ O:E gần 1 nhưng slope giảm xuống 0,82, tức dự đoán trở nên quá cực đoan. Huấn luyện lại bằng dữ liệu gần đây cải thiện hiệu năng nhiều hơn chỉ hiệu chỉnh xác suất, và một quy tắc chốt ngưỡng trước bằng mô phỏng đã chọn huấn luyện lại đúng lúc drift lớn nhất.

Mô hình ICU khi triển khai cần được theo dõi cả calibration lẫn khả năng phân biệt, đánh giá độ ổn định bằng biên tương đương thay vì kiểm định ý nghĩa, và được cập nhật bằng dữ liệu mới khi tỷ lệ sự kiện hoặc đặc điểm bệnh nhân thay đổi.

<!-- EN -->

## Key points

This post presents a temporal validation study on MIMIC-IV. It asks how a mortality model for sepsis patients, built on older data, performs on patients from later years, and when and how such a model should be updated. The end of the post draws lessons for machine learning practitioners. The main findings:

- Mortality prediction models for ICU sepsis patients were trained on 2008–10 data, frozen, and evaluated on the next three windows of MIMIC-IV, each three years long (12,528 patients in total).
- Mortality rose from 11.3% to 18.7%. Over 12 years AUROC fell by about 0.03. That drop was not statistically significant, but stability could not be shown either.
- Calibration drift depended on the model family: LightGBM and SOFA increasingly underestimated risk, while logistic regression barely moved.
- Refitting on recent data helped more than recalibration. At equal sample size, recent data beat older data.
- An updating rule with thresholds fixed in advance on simulation did not update when drift was small and chose refitting when drift was largest.

---

## I. Why this study?

Most clinical prediction models are evaluated with random splits or cross-validation on data from the same period as their development. Once deployed, though, a model meets data from the future: treatment protocols, documentation, coding and the patients themselves have all changed. Sepsis is a textbook case, since its definition, recognition and treatment have all changed a lot over the past decade.

Earlier work left three gaps:

1. **Looking only at AUROC.** A model can keep its AUROC while its predicted probabilities get steadily worse, and probabilities are what clinicians use for counseling and decision thresholds.
2. **Focusing on making models more robust**, rarely separating discrimination from calibration to see which one changes.
3. **Choosing how to update a model after looking at the test data**, then scoring it on that same data. This makes results look better than reality.

This study had three objectives:
- Measure changes in discrimination and in calibration separately over time.
- Find where the changes come from.
- Evaluate a rule for choosing how to update the model, with the whole protocol fixed in advance of looking at test results.

---

## II. Data and design

### Splitting by time

The data is MIMIC-IV v3.1 from Beth Israel Deaconess Medical Center (Boston). MIMIC-IV shifts each patient's dates for de-identification and only reports which three-year group the patient's anchor year falls in (`anchor_year_group`). The study used this group as its time axis:

| Window | Role | Patients | Mortality |
| --- | --- | --- | --- |
| 2008–10 | Development and tuning | 3,159 | 11.3% |
| 2011–13 | Reference: out of sample in time but close to development | 3,322 | 11.6% |
| 2014–16 | Test 1 | 3,516 | 13.2% |
| 2017–19 | Test 2 | 2,531 | 18.7% |
| 2020–22 | Sensitivity analysis only | 863 | — |

![Study design: splitting data by year and the prediction time](assets/img/posts/mo-hinh-suy-giam/thiet-ke-nghien-cuu.svg "Figure 1. Splitting MIMIC-IV by year group, and the prediction timeline for one patient")

### A trap in MIMIC-IV

`anchor_year_group` only locates the patient's **anchor year**. A stay that happens a few years after the anchor year actually belongs to a later period. Left untreated, data ends up in the wrong window:
- 87 stays assigned to 2008–19 had COVID-19 care documentation.
- In 2017–19, 22% of stays offset from the anchor year had no input events, compared with 0% of stays with no offset.

So the study kept only stays in the patient's anchor year (year offset = 0), where the year group reflects real time.

### Why 2020–22 was left out

In MIMIC-IV 3.1, about 58% of ICU stays in 2020–22 lack input events (including vasopressors), compared with 4–6% in earlier windows. That breaks the vasopressor flag, the cardiovascular SOFA component and Sepsis-3 identification. The window was used only in a sensitivity analysis, with the 863 patients whose data was complete.

### Participants and outcome

- Adults (≥ 18 years) at their first ICU stay, meeting Sepsis-3 with onset before the prediction time.
- **Prediction time `t₀`** = ICU admission + 24 hours. Patients had to be alive and still in hospital at `t₀`.
- **Primary outcome:** in-hospital death after `t₀`. Records with inconsistent death information (a death flag without a time, or death before `t₀`) were excluded.
- **Secondary outcome** (sensitivity analysis): death or discharge to hospice.

---

## III. Models

On this cohort the study built two machine learning models (logistic regression and LightGBM) and a SOFA-based comparator. The two machine learning models use 37 predictors, all measured before `t₀`:
- Age and sex.
- 8 vital signs (heart rate, blood pressure, respiratory rate, temperature, SpO₂, GCS).
- 24 lab values from the first 24 hours, taking the value in the direction of worse physiology.
- Whether the patient received vasopressors, invasive ventilation or renal replacement therapy.

Severity scores (such as SOFA) were not used as predictors. Otherwise drift in the score itself would be mixed up with drift in its components.

| Model | Configuration |
| --- | --- |
| Logistic regression (LR) | L1 penalty, C = 0.37. Median imputation with missing-value indicators, robust scaling |
| LightGBM | 700 trees, learning rate 0.0087, 63 leaves, at least 161 samples per leaf. Handles missing values natively |
| SOFA (comparator) | SOFA mapped to a probability with a logistic regression fitted on 2008–10 |

Hyperparameters were tuned once with Optuna (40 trials), minimizing log-loss in 5-fold cross-validation within 2008–10. The models were then refitted on all of 2008–10 and frozen. Classes were not rebalanced, since the goal was well-calibrated probabilities.

---

## IV. How performance was measured

Since the goal was to measure discrimination and calibration separately, each model was scored on several metrics:

| Aspect | Metric | Ideal value |
| --- | --- | --- |
| Discrimination | AUROC, average precision | Higher is better |
| Overall accuracy | Brier score, scaled Brier | Lower Brier is better |
| Overall calibration | CITL (calibration-in-the-large) | 0 |
| How extreme predictions are | Calibration slope | 1 |
| Observed versus predicted deaths | O:E ratio (observed : expected) | 1. Above 1 means the model under-predicts |

Two choices matter most:

**1. The reference is the 2011–13 window, not cross-validation.** Cross-validation within 2008–10 is optimistic, because the test folds come from the same period as training. The 2011–13 window is out of sample in time but still close to development, which makes it a more sensible "low-drift" baseline.

**2. Equivalence testing, not just difference testing.** "AUROC did not drop significantly" does not mean "AUROC is stable". The study fixed an equivalence margin of ±0.03 for AUROC in advance. A model counts as stable only if the 90% confidence interval of its change lies entirely within that margin (two one-sided tests, TOST).

Confidence intervals came from a patient-level bootstrap (1,000 resamples). Comparisons with SOFA used DeLong's test with Holm adjustment. Decision curve analysis measured clinical usefulness, and performance was also checked by age group and sex.

*See also:* what each metric means, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

*See also:* CITL, calibration slope and ECE, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

---

## V. Result 1: How did the frozen models change?

### Sicker patients and rising mortality

Of 12,528 patients, 1,677 (13.4%) died in hospital after `t₀`. Age, sex and SAPS II barely changed across windows, but:
- Mortality rose from 11.3% to 18.7%. The increase held after adjusting for age and SOFA (2017–19 vs 2008–10: OR 1.52, 95% CI 1.30–1.78).
- Vasopressor use rose from 46.4% to 58.9% and renal replacement therapy from 3.4% to 7.6%, while invasive ventilation fell from 65.8% to 52.4%.

### Performance by window

| Model | Window | AUROC (95% CI) | O:E | Calibration slope |
| --- | --- | --- | --- | --- |
| LR | 2011–13 | 0.801 (0.777–0.823) | 0.93 | 0.91 |
| LR | 2014–16 | 0.804 (0.783–0.825) | 0.93 | 0.91 |
| LR | 2017–19 | 0.774 (0.751–0.797) | 0.95 | 0.82 |
| LightGBM | 2011–13 | 0.828 (0.808–0.847) | 1.07 | 0.87 |
| LightGBM | 2014–16 | 0.827 (0.809–0.845) | 1.09 | 0.86 |
| LightGBM | 2017–19 | 0.801 (0.779–0.821) | 1.23 | 0.86 |
| SOFA | 2011–13 | 0.682 (0.653–0.713) | 0.99 | 0.97 |
| SOFA | 2014–16 | 0.703 (0.677–0.730) | 1.08 | 1.06 |
| SOFA | 2017–19 | 0.707 (0.678–0.735) | 1.36 | 1.01 |

![Performance of frozen models over time](assets/img/posts/mo-hinh-suy-giam/hieu-nang-theo-thoi-gian.png "Figure 2. AUROC (A), O:E ratio (B) and calibration slope (C) of the frozen models across windows. Error bars are 95% confidence intervals")

### Reading the results

**Discrimination dropped slightly, and cannot be called stable.** AUROC was unchanged in 2014–16 and lower in 2017–19: LR −0.027 (95% CI −0.059 to 0.006), LightGBM −0.026 (−0.055 to 0.002). Both intervals contain 0, so a difference test alone would conclude "no drop". Yet neither model could be shown to be equivalent within ±0.03. For LightGBM, the 90% confidence interval (−0.050 to −0.004) lay entirely below zero.

**Calibration drift depended on the model family.**
- **LR:** O:E barely moved (0.93 → 0.95), but the slope fell from 0.91 to 0.82, meaning predictions became too extreme for the newer patients.
- **LightGBM:** O:E rose from 1.07 to 1.23 (difference 0.16, 95% CI 0.03–0.29). Observed deaths increasingly exceeded predicted deaths.
- **SOFA:** drifted most, with O:E rising from 0.99 to 1.36.

Both machine learning models beat SOFA in every window (AUROC difference, LightGBM minus SOFA: 0.146, 0.124 and 0.094; all p < 0.001 after Holm adjustment), though the gap narrowed over time.

---

## VI. Result 2: Where does the drift come from?

To find out why the frozen models' performance changed, the study fixed four hypotheses in advance, each tested with one tool:

| Hypothesis | Tool | Finding |
| --- | --- | --- |
| Mortality rate changed | Rates by window, adjusted OR | A real rise, even after adjusting for age and SOFA |
| Missingness changed | Share missing per variable and window | Lactate and coagulation tests missing less often; pH and PaO₂/FiO₂ missing more often in 2017–19 |
| Patient mix changed (case-mix) | SMD, PSI, domain classifier | A domain classifier separated each window from 2008–10 with AUROC 0.82, 0.95 and 0.98 |
| Predictor–outcome relationships changed | Local refit gain | Refitting within the test window improved LightGBM's AUROC |

**Case-mix shifted progressively.** The domain classifier almost perfectly told 2017–19 apart from 2008–10 (AUROC 0.98). The largest shifts were in chloride, anion gap and bicarbonate (standardized differences around ±0.5), along with vasopressor use and ventilation.

**The decomposition is descriptive only.** The study planned to split the change in performance into a prevalence part, a case-mix part and an unexplained part using density-ratio weights. The weighting did not meet the balance criteria fixed in advance (effective sample size only 41%, 19% and 15%), so the result was not used to draw conclusions. Descriptively, the change in mortality rate was the largest contributor to the O:E shift in 2017–19.

**Refitting helped in later windows but not in the reference window.** The "local refit gain" is the AUROC difference between a model refitted within that window (out-of-fold predictions, same hyperparameters) and the frozen model:

| Model | 2011–13 | 2014–16 | 2017–19 |
| --- | --- | --- | --- |
| LightGBM | −0.015 | +0.029 (0.015–0.045) | +0.023 (0.008–0.039) |
| LR | −0.014 | +0.019 (0.007–0.032) | +0.010 (−0.004 to 0.023) |

In 2011–13 refitting actually lowered AUROC, as you would expect in a low-drift window. In later windows the positive gain shows the frozen model missed changes in case-mix or in predictor–outcome relationships. It suggests, but does not prove, concept drift.

### Why did LR and LightGBM drift differently?

Patients in later windows had higher SOFA, more vasopressor use and larger acid–base abnormalities.
- **Logistic regression extrapolates:** predicted risk rises linearly with these variables, so it kept up with rising mortality.
- **Trees cannot predict beyond the range of risk learned** from the training data. Sicker patients than before still get only the highest risk the model has seen, so LightGBM under-predicted more and more.

LR was not drift-free, though: its slope fell to 0.82, and its O:E stayed near 1 partly because it slightly over-predicted from the start. Good calibration in one model family does not guarantee it in another, so monitoring has to be model-specific.

### A cause outside the physiology

Rising mortality while age stayed flat and SOFA rose only slightly is unexpected, since population reports show sepsis mortality falling. One clue is that DNR (do-not-resuscitate) codes at discharge rose from 1.1% to 26.5%:
- The jump from 1.1% (2008–10) to 13.9% (2011–13) coincides with ICD-9 introducing a dedicated DNR code (V49.86, October 2010). Part of the trend therefore comes from coding, not from clinical practice.
- Among patients without a DNR code, mortality actually **fell** (10.8% to 5.4–6.3%) and the models increasingly **over-predicted** (LR O:E from 0.57 to 0.39).

DNR codes are recorded after `t₀`, so this is descriptive only. It does show that a single overall O:E ratio can hide two opposite trends in two different groups of patients.

*See also:* PSI, domain classifiers and case-mix shift, in [Detecting data shift: domain classifiers, PSI and case-mix shift](#post-thay-doi-mo-hinh)

*See also:* the process from detection to conclusion, in [A process for diagnosing performance degradation](#post-quy-trinh-chan-doan-nguyen-nhan-suy-giam)

---

## VII. Result 3: How should the model be updated?

The next practical question is when to update a frozen model, and how.

### Four updating methods, from light to heavy

| Method | What it does |
| --- | --- |
| No update | Keep the frozen model |
| Intercept updating | Re-estimate CITL, shifting all probabilities up or down |
| Platt scaling | Re-estimate both intercept and slope |
| Refit | Retrain on pooled data: development plus updating data |

### The updating rule

The rule runs on the updating data, in order:
1. **Refit** if the lower 95% bound of the local refit gain (AUROC) exceeds 0.005 and there are at least 100 deaths.
2. Otherwise, **Platt scaling** if the slope clearly differs from 1 (CI excludes 1 and the difference exceeds 0.15) with at least 100 deaths.
3. Otherwise, **intercept updating** if the CITL confidence interval excludes 0 (needs at least 30 deaths).
4. Otherwise, **no update**.

The thresholds (0.005, 0.15, 30, 100) were not chosen on real data. They were chosen on a simulation that used only 2008–10 predictors, with outcomes regenerated under five known scenarios: no drift, intercept shift, slope shift, both, and a change in one predictor's relationship. The combination with the lowest Brier regret against an oracle was frozen on 8 November 2026, before the test windows were touched.

**Checking the rule:**
- In simulation the rule harmed performance (Brier worse than no update by more than 0.0005) in only 3.8% of runs.
- In 2011–13, where there was almost no drift, it chose no update in 13 of 15 LR runs and 12 of 15 LightGBM runs, which is the behavior you want.

### Rolling-origin evaluation

The frozen model was updated with data from the previous window and scored on all of the next: 2014–16 updated with 2011–13, and 2017–19 with 2014–16. Labels from the window being scored were never used to fit, tune or select anything.

| Model | Test window | Rule chose | O:E after update | ΔBrier vs no update |
| --- | --- | --- | --- | --- |
| LR | 2014–16 | No update | 0.93 | ≈ 0 |
| LR | 2017–19 | Refit | 1.02 | −0.0029 (−0.0048 to −0.0009) |
| LightGBM | 2014–16 | No update | 1.09 | 0 |
| LightGBM | 2017–19 | Refit | 1.21 | −0.0073 (−0.0104 to −0.0042) |

![O:E ratio under four updating strategies](assets/img/posts/mo-hinh-suy-giam/chien-luoc-cap-nhat.png "Figure 3. O:E ratio in the test windows under four updating strategies: (A) logistic regression, (B) LightGBM")

In 2017–19, refitting gave the lowest Brier score of the four strategies for both models, and the rule picked it. After refitting, LR was well calibrated (O:E 1.02) but LightGBM still under-predicted (O:E 1.21). Intercept updating brought LightGBM's O:E to 1.13 but did not improve AUROC.

The rule's weakness is that it reacts slowly. In 2014–16 it did not update, because the drift was not yet visible in the 2011–13 data, even though intercept updating would have brought LightGBM's O:E to 1.03.

### Recent data or more data?

The study compared ways of choosing training data: fixed (2008–10), expanding (all previous windows), rolling (only the previous window), and designs that hold the sample size fixed to separate the effect of "recent" from the effect of "more".

- Expanding the training data raised LightGBM's AUROC in 2017–19 by 0.033 (0.022–0.046) over the fixed design.
- **At equal sample size, the most recent data beat older data:** +0.031 in 2014–16 and +0.018 in 2017–19.
- Gains were smaller for LR (+0.014 for expanding vs fixed in 2017–19).

---

## VIII. Sensitivity analyses, subgroups and clinical usefulness

**With "death or discharge to hospice" as the outcome:** AUROC fell significantly in 2017–19 (LR −0.034, LightGBM −0.036), and LightGBM's O:E reached 1.36. Discharge to hospice depends on goals-of-care conversations, which physiological data from the first 24 hours does not capture.

**Adding 2020–22 (n = 863):** AUROC fell by 0.049 (LR) and 0.077 (LightGBM) relative to 2011–13, and LightGBM's O:E was 1.53. This time refitting did not improve discrimination (local refit gain 0.002). When data capture changes abruptly, an automatic updating rule should not be trusted.

Notably, SOFA's AUROC did not fall in either analysis. That suggests the prognostic signal is still there, and what grows old is the relationships the multivariable models learned.

**Patients aged ≥ 80** fared worst: in 2017–19, LightGBM's AUROC was 0.716, versus 0.815 and 0.831 in the two younger groups, and LightGBM under-predicted most in this group (O:E 1.40). There was no consistent difference between men and women.

**Clinical usefulness:** in decision curve analysis, both models had higher net benefit than SOFA at every threshold from 5% to 50%. At a 20% threshold in 2017–19, net benefit was 0.074 (LightGBM), 0.067 (LR) and 0.048 (SOFA).

---

## IX. Lessons for machine learning practitioners

1. **Evaluate forward in time, not with random splits.** Cross-validation in 2008–10 gave LightGBM an AUROC of 0.840; the nearest reference window gave only 0.828, and it kept falling after that.
2. **"Not significantly different" is not "stable".** Fix an equivalence margin in advance and check whether the confidence interval sits inside it.
3. **Monitor calibration, and monitor it per model family.** AUROC can stay almost flat while predicted probabilities get steadily worse.
4. **Recent data matters more than more data.** When event rates or case-mix change, plan periodic refitting instead of relying on recalibration alone.
5. **Understand how the data was generated before trusting the model.** The anchor-year trap and the missing input events in 2020–22 would both have distorted the conclusions if left undetected.
6. **Fix the protocol before looking at test data.** Every threshold in the updating rule was chosen on simulation and frozen in advance, so the results were not "picked after seeing the answer".

---

## X. Limitations

- **A single hospital:** whether the findings hold for other hospitals or health systems is unknown.
- **A small development sample:** after keeping only anchor-year stays, 2008–10 had 356 deaths for 37 predictors. From the reference window onwards, LightGBM's predictions were too extreme (slope 0.87).
- **Only two consecutive window pairs** for the rolling-origin evaluation, so comparisons between updating strategies are descriptive.
- **Coarse time resolution:** MIMIC-IV gives three-year groups, not real dates.
- **The drift decomposition did not meet its balance criteria**, and DNR status before `t₀` could not be measured reliably.
- Race and ethnicity were not analyzed.

---

## Conclusion

Over 12 years in MIMIC-IV, sepsis mortality models frozen at development lost some discrimination. Calibration drift depended on the model family: LightGBM and SOFA increasingly under-predicted risk, while logistic regression kept O:E near 1 but its slope fell to 0.82, meaning its predictions became too extreme. Refitting with recent data improved performance more than recalibration alone, and a rule with thresholds fixed in advance on simulation chose refitting exactly when drift was largest.

Deployed ICU models should be monitored for both calibration and discrimination, with stability judged against equivalence margins rather than significance tests, and updated with recent data when event rates or the patient mix change.
