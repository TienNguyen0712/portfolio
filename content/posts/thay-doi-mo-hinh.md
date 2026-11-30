---
category: "mlops"
date: { "vi": "16/10/2026", "en": "Oct 16, 2026" }
title: { "vi": "Nhận biết dữ liệu thay đổi: Domain Classifier, PSI và Case-mix shift", "en": "Detecting data shift: domain classifiers, PSI and case-mix shift" }
description: { "vi": "Liệu các mô hình dự đoán vẫn giữ được hiệu năng với dữ liệu tương lai?", "en": "Will a predictive model keep its performance on future data?" }
tags: { "vi": ["Học máy", "Xác suất", "Hiệu năng", "Thay đổi dữ liệu"], "en": ["Machine learning", "Probability", "Performance", "Data shift"] }
views: 18
---

## Mở đầu

Một mô hình học máy được huấn luyện trên dữ liệu quá khứ, nhưng khi triển khai lại phải dự đoán trên dữ liệu tương lai. Nếu dữ liệu đã thay đổi, ta cần nhận ra điều đó và đo được mức thay đổi trước khi kết luận gì về mô hình. Bài viết này trình bày ba công cụ cho việc đó: Domain Classifier để biết dữ liệu mới có khác dữ liệu cũ hay không, PSI để đo mức khác biệt, và khái niệm case-mix shift để hiểu vì sao AUC có thể giảm dù mô hình không hề thay đổi.

Đây là phần đầu tiên của loạt bài 5 phần. Các phần đi theo 5 giai đoạn trong vòng đời của mô hình và nối với nhau thành một mạch lập luận: **phát hiện thay đổi -> đo ảnh hưởng -> xác định nguyên nhân -> quyết định hành động -> chứng minh kết quả**. Phần này ứng với giai đoạn đầu: so sánh dữ liệu quá khứ với dữ liệu tương lai để xem có gì thay đổi.

Các thuật ngữ trong bài thường xuất hiện trong nghiên cứu về mô hình dự đoán lâm sàng, nên ví dụ xuyên suốt là dự đoán nguy cơ tái nhập viện trong 30 ngày. Các nguyên tắc này cũng áp dụng được cho tín dụng, dự báo rủi ro, phát hiện lỗi và nhiều bài toán học máy khác.

## Domain Classifier: Làm thế nào biết dữ liệu triển khai khác dữ liệu huấn luyện?

Hãy tưởng tượng bạn xây dựng một mô hình Machine Learning để dự đoán bệnh nhân có quay lại bệnh viện trong 30 ngày hay không.
Bạn huấn luyện mô hình trên dữ liệu năm 2024, và kết quả trên tập kiểm thử khá tốt. Đến năm 2026, bệnh viện đưa mô hình vào dùng cho bệnh nhân mới.
Vấn đề là bệnh nhân năm 2026 có thể khác bệnh nhân năm 2024. Ví dụ:

- Tỷ lệ bệnh nhân lớn tuổi tăng lên.
- Mức độ nghiêm trọng của bệnh thay đổi.
- Quy trình tiếp nhận bệnh nhân được cập nhật.
- Một số xét nghiệm được thực hiện theo phương pháp mới.

Câu hỏi đặt ra là: "Dữ liệu mà mô hình đang gặp có khác với dữ liệu mà nó từng học hay không?" Domain Classifier là một cách để trả lời câu hỏi này.

### Domain Classifier là gì?

Domain Classifier là một mô hình phân loại dùng để phân biệt dữ liệu đến từ hai nguồn khác nhau.

Trong ví dụ này, ta có hai tập dữ liệu:

- Tập nguồn (Source): dữ liệu bệnh nhân năm 2024.
- Tập đích (Target): dữ liệu bệnh nhân năm 2026.

Ta tạo thêm một biến nhãn, gọi là domain:

| Bệnh nhân | Tuổi | Chỉ số sức khỏe | Domain |
| --- | --- | --- | --- |
| A | 45 | 0.32 | 0 (năm 2024) |
| B | 72 | 0.81 | 0 (năm 2024) |
| C | 68 | 0.76 | 1 (năm 2026) |
| D | 39 | 0.28 | 1 (năm 2026) |

Lưu ý: nhãn domain không cho biết bệnh nhân có tái nhập viện hay không. Nó chỉ cho biết bản ghi thuộc nguồn dữ liệu nào.

Sau đó, ta huấn luyện một mô hình để dự đoán:

$$
\[
P(\text{Domain}=1\mid X)
\]
$$

Nói đơn giản, mô hình phải trả lời câu hỏi: "Chỉ nhìn vào các đặc điểm của bệnh nhân, tôi có đoán được người này thuộc năm 2024 hay năm 2026 không?"

### AUC của Domain Classifier có ý nghĩa gì?

Sau khi huấn luyện, ta đánh giá bộ phân loại bằng AUC (Area Under the ROC Curve).

- Trường hợp A, AUC gần 0.5 (khó phân biệt): bộ phân loại gần như không phân biệt được hai nguồn dữ liệu dựa trên những biến đã cung cấp.
- Trường hợp B, AUC cao (dễ phân biệt): bộ phân loại phân biệt khá tốt dữ liệu năm 2024 và năm 2026. Đây là tín hiệu cho thấy phân phối dữ liệu có thể đã thay đổi, đáng để điều tra.

**Tại sao lại như vậy?**

Nếu đặc điểm của bệnh nhân ở hai thời điểm khá giống nhau, việc xác định một bệnh nhân đến từ năm nào sẽ khó hơn. Ngược lại, nếu hai tập dữ liệu khác nhau rõ rệt, bộ phân loại có thể học được những quy luật để phân biệt chúng.

Tuy nhiên, AUC cao của Domain Classifier không có nghĩa là mô hình dự đoán tái nhập viện đã xuống cấp. Nó chỉ cho thấy dữ liệu có thể phân biệt được theo nguồn. Muốn biết hiệu năng dự đoán có suy giảm hay không, ta vẫn phải đánh giá kết quả dự đoán trên dữ liệu có nhãn kết quả thực tế.

Tương tự, AUC gần 0.5 cũng không chứng minh hai phân phối hoàn toàn giống nhau. Kết quả đó có thể do bộ phân loại chưa đủ mạnh, cỡ mẫu nhỏ, hoặc khác biệt nằm ở những biến chưa được đưa vào.

### Quy trình sử dụng trong thực tế

Một quy trình cơ bản có thể gồm năm bước:

1. Chọn các biến đầu vào có thể so sánh được giữa hai giai đoạn.
2. Gắn nhãn nguồn dữ liệu: 0 cho dữ liệu cũ, 1 cho dữ liệu mới.
3. Chia tập dữ liệu và huấn luyện Domain Classifier.
4. Đánh giá AUC trên tập kiểm tra độc lập, không đánh giá trên chính dữ liệu huấn luyện.
5. Nếu AUC cao, phân tích xem biến nào góp phần tạo ra khác biệt và khác biệt đó có ảnh hưởng đến quyết định của mô hình hay không.

_Một lưu ý thực hành_: nên kiểm soát sự chênh lệch về số lượng bản ghi giữa hai nguồn, để mô hình không chỉ học những khác biệt do cách lấy mẫu hoặc cách thu thập dữ liệu tạo ra.

### Domain Classifier khác PSI như thế nào?

PSI, chỉ số được trình bày ở phần tiếp theo, cũng giúp nhận diện sự thay đổi dữ liệu, nhưng nhìn vấn đề theo cách khác với Domain Classifier.

| Đặc điểm | Domain Classifier | PSI |
| --- | --- | --- |
| Cách tiếp cận | Huấn luyện bộ phân loại | So sánh tỷ lệ giữa các nhóm |
| Xem xét nhiều biến cùng lúc | Có thể | Thường được tính riêng cho từng biến hoặc từng nhóm |
| Phát hiện khác biệt phức tạp | Có thể, tùy mô hình | Hạn chế hơn |
| Phụ thuộc vào lựa chọn mô hình hoặc cách chia nhóm | Có | Có |
| Cho biết hiệu năng dự đoán suy giảm? | Không trực tiếp | Không |

Hãy hình dung PSI như việc so sánh cơ cấu độ tuổi giữa hai năm, còn Domain Classifier giống như hỏi: nhìn tổng hợp nhiều đặc điểm cùng lúc, có đoán được dữ liệu thuộc năm nào không?
Cả hai đều là công cụ chẩn đoán, không phải bằng chứng độc lập rằng mô hình đã thất bại.

### Những sai lầm cần tránh

- Sai lầm thứ nhất: coi AUC cao của Domain Classifier là bằng chứng mô hình không còn dùng được.
  - Không đúng. Dữ liệu có thể thay đổi trong khi mối quan hệ giữa các biến đầu vào và kết quả vẫn ổn định.
- Sai lầm thứ hai: coi AUC bằng 0.5 là bằng chứng dữ liệu không thay đổi.
  - Không đúng. Kết quả đó chỉ nói rằng, theo cách đánh giá hiện tại, bộ phân loại chưa phân biệt được hai nguồn tốt hơn mức ngẫu nhiên.
- Sai lầm thứ ba: chỉ kiểm tra phân phối dữ liệu mà bỏ qua kết quả thực tế.
  - Nếu có nhãn kết quả, hãy theo dõi thêm các chỉ số như AUC của mô hình dự đoán chính, Brier score và calibration. Nếu nhãn đến chậm, cần tách bạch cảnh báo sớm về dữ liệu với đánh giá hiệu năng thực tế.

### Kết luận

Domain Classifier trả lời một câu hỏi cụ thể: có thể phân biệt dữ liệu mới với dữ liệu cũ dựa trên các đặc điểm quan sát được hay không?

Nếu câu trả lời là có, đó là lý do để điều tra sâu hơn. Bước tiếp theo là xác định xem sự thay đổi ấy có làm giảm chất lượng dự đoán, độ tin cậy của xác suất, hay mức độ phù hợp của mô hình với nhóm người dùng mới hay không.

---

## Population Stability Index (PSI): Đo lường mức độ thay đổi của dữ liệu như thế nào?

Hãy tưởng tượng bạn đang theo dõi mô hình dự đoán nguy cơ tái nhập viện trong vòng 30 ngày, và đã phát hiện (chẳng hạn bằng Domain Classifier) rằng dữ liệu bệnh nhân năm 2026 có vẻ khác năm 2024. Câu hỏi tiếp theo cụ thể hơn: phân phối dữ liệu đã thay đổi nhiều đến mức nào?
Ví dụ, tỷ lệ bệnh nhân lớn tuổi tăng từ 20% lên 40%. Đây là một thay đổi đo được. Nhưng làm thế nào để gộp sự thay đổi ở nhiều nhóm tuổi thành một con số? Population Stability Index (PSI) là một trong những chỉ số thường được dùng cho mục đích này.

### PSI là gì?

PSI là chỉ số đo mức độ khác biệt giữa phân phối của một biến (hoặc một nhóm dữ liệu) ở hai thời điểm hay hai tập dữ liệu. Ta thường gọi:

- Expected distribution: phân phối tham chiếu, chẳng hạn dữ liệu huấn luyện năm 2024.
- Actual distribution: phân phối hiện tại, chẳng hạn dữ liệu triển khai năm 2026.

Từ "expected" ở đây không nhất thiết có nghĩa là phân phối do một mô hình dự đoán ra. Nó thường chỉ là phân phối tham chiếu được chọn trước.
PSI có thể được tính cho một biến riêng lẻ, chẳng hạn tuổi, thu nhập hoặc điểm tín dụng. Trong thực tế, người ta cũng có thể tính PSI cho phân phối điểm dự đoán sau khi chia điểm thành các nhóm.
Lưu ý rằng PSI đo sự thay đổi phân phối và không trực tiếp đo độ chính xác của mô hình.

### Công thức PSI

Công thức phổ biến là:

$$
\[
\mathrm{PSI}=\sum_{i=1}^{k}
(A_i-E_i)\ln\left(\frac{A_i}{E_i}\right)
\]
$$

Trong đó:

- \(k\): số nhóm dữ liệu.
- \(E_i\): tỷ lệ của nhóm \(i\) trong phân phối tham chiếu.
- \(A_i\): tỷ lệ của nhóm \(i\) trong phân phối hiện tại.
- \(\ln\): logarit tự nhiên.

Mỗi nhóm đóng góp một phần vào tổng PSI. Cộng tất cả các phần đó lại, ta được chỉ số chung.

**Tại sao công thức lại có dạng này?**

Xét thành phần của nhóm \(i\):
\[
(A_i-E_i)\ln\left(\frac{A_i}{E_i}\right)
\]

Công thức kết hợp hai yếu tố:

1. Mức chênh lệch: \(A_i-E_i\) cho biết tỷ lệ thay đổi bao nhiêu.
2. Mức thay đổi tương đối: \(\ln(A_i/E_i)\) cho biết tỷ lệ hiện tại lớn hơn hay nhỏ hơn tỷ lệ tham chiếu.

Nếu hai tỷ lệ bằng nhau, phần đóng góp bằng 0. Nếu chúng khác nhau, phần đóng góp không âm. Vì vậy, PSI tổng thể không âm khi các tỷ lệ được xác định hợp lệ.
Tuy nhiên, đừng hiểu PSI là tỷ lệ phần trăm. PSI = 0.2 không có nghĩa là dữ liệu đã thay đổi 20%.

### Ví dụ tính PSI từng bước

Để ví dụ đơn giản, giả sử ta chia bệnh nhân thành hai nhóm tuổi:

- Nhóm 1: dưới 65 tuổi.
- Nhóm 2: từ 65 tuổi trở lên.

Phân phối ở hai thời điểm như sau:

| Nhóm tuổi | Dữ liệu tham chiếu \(E_i\) | Dữ liệu hiện tại \(A_i\) |
| --- | --- | --- |
| Dưới 65 tuổi | 80% | 60% |
| Từ 65 tuổi trở lên | 20% | 40% |

Nhận xét ban đầu: tỷ lệ bệnh nhân từ 65 tuổi trở lên đã tăng gấp đôi, từ 20% lên 40%.

Bây giờ, ta tính PSI.

Bước 1: Tính đóng góp của nhóm dưới 65 tuổi.

$$
\[
(0.60-0.80)\ln\left(\frac{0.60}{0.80}\right)
\]
$$

$$
\[
=(-0.20)\ln(0.75)\approx 0.0575
\]
$$

Bước 2: Tính đóng góp của nhóm từ 65 tuổi trở lên.

$$
\[
(0.40-0.20)\ln\left(\frac{0.40}{0.20}\right)
\]
$$

$$
\[
=(0.20)\ln(2)\approx 0.1386
\]
$$

Bước 3: Cộng các phần đóng góp.

$$
\[
\mathrm{PSI}=0.0575+0.1386
\]
$$

$$
\[
\boxed{\mathrm{PSI}\approx 0.1961}
\]
$$

**Kết quả ví dụ:** PSI ≈ 0.196.

Theo phép đo này, tỷ lệ giữa hai nhóm tuổi đã thay đổi đáng kể so với phân phối tham chiếu.
Đây là kết luận mô tả về phân phối, chưa phải kết luận rằng mô hình dự đoán đã suy giảm hiệu năng.

![Biểu đồ PSI theo nhóm tuổi](assets/img/posts/thay-doi-mo-hinh/psi.svg "Hình 1. Đóng góp của từng nhóm tuổi vào PSI và vị trí của PSI ≈ 0.196 trên thang ngưỡng tham khảo")

### PSI bao nhiêu thì được xem là cao?

Một số tài liệu thực hành dùng các ngưỡng tham khảo sau:

| PSI | Cách diễn giải thường gặp |
| --- | --- |
| Dưới 0.10 | Thay đổi nhỏ |
| 0.10 đến dưới 0.25 | Thay đổi cần chú ý |
| Từ 0.25 trở lên | Thay đổi lớn, nên điều tra |

Đây là những quy ước kinh nghiệm, không phải ngưỡng thống kê phổ quát được bảo đảm đúng cho mọi lĩnh vực.

**Vì sao cần thận trọng?**

Một PSI bằng 0.12 có thể đáng chú ý trong ứng dụng này nhưng chưa chắc quan trọng trong ứng dụng khác. Ý nghĩa của nó phụ thuộc vào biến đang theo dõi, quy mô mẫu, cách chia nhóm và hậu quả nếu phân phối thay đổi.
Vì vậy, thay vì viết:

- PSI = 0.12, do đó mô hình đã không còn đáng tin cậy.

hãy diễn giải cẩn thận hơn:

- PSI của biến tuổi đạt 0.12 so với phân phối tham chiếu. Theo quy ước giám sát đang áp dụng, đây là tín hiệu cần điều tra. Cần đánh giá thêm hiệu năng và calibration trên dữ liệu hiện tại trước khi kết luận về chất lượng dự đoán.

### PSI có những hạn chế nào?

- Hạn chế 1: Kết quả phụ thuộc vào cách chia nhóm.
  Giả sử bạn chia tuổi thành hai nhóm: dưới 65 và từ 65 trở lên. Một cách chia khác có thể là dưới 40, 40–64, 65–79 và từ 80 trở lên.
  Hai cách chia này có thể cho ra PSI khác nhau vì chúng tóm tắt dữ liệu theo những cách khác nhau.
  Do đó, khi theo dõi PSI theo thời gian, bạn nên giữ cách chia nhóm nhất quán và xác định rõ các nhóm trước khi so sánh.
- Hạn chế 2: PSI không cho biết nguyên nhân thay đổi.
  PSI có thể cho biết phân phối tuổi đã thay đổi, nhưng tự nó không giải thích được vì sao.
  Nguyên nhân có thể là thay đổi cơ cấu bệnh nhân, thay đổi quy trình thu thập dữ liệu hoặc một yếu tố khác. Muốn tìm nguyên nhân, ta cần phân tích thêm.
- Hạn chế 3: PSI không đánh giá trực tiếp chất lượng dự đoán.
  Đây là hạn chế quan trọng nhất.
  Mô hình có thể tiếp tục dự đoán tốt dù phân phối đầu vào thay đổi. Ngược lại, phân phối đầu vào có thể trông khá ổn định trong khi mối quan hệ giữa biến đầu vào và kết quả đã thay đổi.
  Vì vậy, khi có nhãn kết quả thực tế, nên kết hợp PSI với các chỉ số đánh giá hiệu năng và độ hiệu chỉnh xác suất.
- Hạn chế 4: Các tỷ lệ bằng 0 cần được xử lý cẩn thận.
  Nếu \(A_i=0\) hoặc \(E_i=0\), biểu thức logarit không xác định theo công thức thông thường. Trong thực tế, người phân tích có thể gộp nhóm hoặc dùng một phép điều chỉnh nhỏ cho các ô có tần suất bằng 0.
  Cách xử lý cần được quy định nhất quán, báo cáo rõ ràng và không được tạo ra kết quả gây hiểu nhầm.

### Khi nào nên sử dụng PSI?

PSI hữu ích khi bạn muốn:

- Theo dõi phân phối dữ liệu đầu vào sau khi triển khai mô hình.
- So sánh cơ cấu dữ liệu hiện tại với tập huấn luyện hoặc một giai đoạn tham chiếu.
- Xác định những biến có thay đổi đáng chú ý để điều tra.
- Theo dõi phân phối điểm dự đoán theo thời gian.

Ví dụ, một dashboard giám sát mô hình có thể theo dõi PSI của tuổi, mức độ bệnh, số lần nhập viện trước đây và điểm dự đoán. Nếu một số biến có PSI tăng mạnh, nhóm vận hành sẽ kiểm tra nguyên nhân và đánh giá xem có cần thực hiện thêm các phép kiểm định hay không.

Tuy nhiên, đừng chỉ nhìn PSI của từng biến riêng lẻ rồi cho rằng đã kiểm tra được mọi khác biệt trong dữ liệu đa chiều. Những thay đổi trong mối quan hệ giữa các biến có thể không được phản ánh đầy đủ qua các PSI đơn biến.

### Kết luận: Hãy xem PSI là tín hiệu cảnh báo, không phải phán quyết

PSI giúp định lượng mức độ thay đổi phân phối giữa dữ liệu tham chiếu và dữ liệu hiện tại. Chỉ số này tương đối dễ tính, dễ trình bày và hữu ích trong hệ thống giám sát mô hình. Khi dùng PSI, hãy nhớ ba điều:

1. PSI không phải phần trăm thay đổi.
2. Các ngưỡng 0.10 và 0.25 chỉ là quy ước tham khảo.
3. PSI cao không tự động có nghĩa là hiệu năng mô hình đã giảm.

Trong một quy trình đánh giá nghiêm túc, ta cần đi từ phát hiện sự thay đổi dữ liệu đến kiểm tra ảnh hưởng của nó đối với kết quả dự đoán.

---

## Case-mix shift: Vì sao AUC có thể giảm dù mô hình không hề thay đổi?

Domain Classifier và PSI cho biết dữ liệu đầu vào có thay đổi hay không và thay đổi bao nhiêu, nhưng chưa cho biết thay đổi đó ảnh hưởng thế nào đến các chỉ số hiệu năng như AUC. Để thấy điều này, hãy quay lại ví dụ mô hình dự đoán bệnh nhân có tái nhập viện trong vòng 30 ngày hay không.
Năm 2024, mô hình được đánh giá trên dữ liệu của một bệnh viện và đạt AUC = 0.84. Đến năm 2026, khi áp dụng cho một nhóm bệnh nhân khác, AUC chỉ còn 0.76.
Bạn có thể nghĩ ngay rằng mô hình đã xuống cấp. Nhưng hãy dừng lại một chút.
Giả sử năm 2026 bệnh viện tiếp nhận nhiều bệnh nhân có bệnh nền phức tạp hơn, nhiều ca nguy cơ cao hơn, và cơ cấu tuổi cũng khác trước. Mô hình vẫn giữ nguyên công thức, nhưng nhóm người mà nó dự đoán đã thay đổi.
Vậy AUC giảm là do mô hình không còn phù hợp, hay do chính bài toán dự đoán đã khác đi? Để trả lời, ta cần hiểu khái niệm case-mix shift.

### Case-mix shift là gì?

Case-mix shift là sự thay đổi về cơ cấu đặc điểm của nhóm đối tượng mà mô hình đang đánh giá hoặc dự đoán.
Trong ví dụ bệnh viện, các đặc điểm đó có thể bao gồm:

- Tuổi của bệnh nhân.
- Mức độ nghiêm trọng của bệnh.
- Số bệnh nền.
- Tiền sử nhập viện.
- Các chỉ số xét nghiệm.
- Tỷ lệ bệnh nhân thuộc những nhóm nguy cơ khác nhau.

Giả sử dữ liệu của hai giai đoạn có đặc điểm như sau:

| Đặc điểm | Năm 2024 | Năm 2026 |
| --- | --- | --- |
| Bệnh nhân nguy cơ cao | 20% | 45% |
| Bệnh nhân có nhiều bệnh nền | 25% | 50% |
| Tuổi trung bình | 56 | 67 |
| Tỷ lệ tái nhập viện | 12% | 20% |

Đây là một ví dụ giả định, cho thấy nhóm bệnh nhân năm 2026 khác đáng kể so với nhóm bệnh nhân năm 2024.

Tuy nhiên, case-mix shift không đồng nghĩa với model drift. Case-mix shift mô tả sự thay đổi trong cơ cấu đối tượng. Model drift là cách gọi rộng hơn, thường dùng cho những thay đổi ảnh hưởng đến hành vi hoặc hiệu năng của mô hình theo thời gian. Một case-mix shift có thể làm thay đổi hiệu năng quan sát được, nhưng không phải lúc nào cũng có nghĩa là mối quan hệ dự đoán của mô hình đã thay đổi.

### Vì sao case-mix shift có thể làm AUC giảm?

Để hiểu điều này, trước hết ta cần biết AUC đo lường điều gì.
AUC là diện tích dưới đường cong ROC. Có thể diễn giải AUC là xác suất mô hình xếp một trường hợp dương tính cao hơn một trường hợp âm tính, khi cả hai được chọn ngẫu nhiên (các trường hợp đồng điểm được xử lý theo cách phù hợp).
Ví dụ, nếu chọn ngẫu nhiên một bệnh nhân tái nhập viện và một bệnh nhân không tái nhập viện, AUC phản ánh khả năng mô hình cho bệnh nhân tái nhập viện điểm nguy cơ cao hơn.
Như vậy, AUC đánh giá khả năng phân biệt và xếp hạng, chứ không trực tiếp đánh giá xác suất dự đoán có chính xác hay không.

**Một cách hình dung**

Nếu nhóm bệnh nhân mới có những đặc điểm khiến hai nhóm kết quả khó phân biệt hơn, AUC quan sát được có thể giảm, ngay cả khi mô hình không được cập nhật.
Điều này không có nghĩa là mọi case-mix shift đều làm AUC giảm. Tùy cấu trúc dữ liệu, AUC cũng có thể tăng hoặc gần như không đổi.

AUC phụ thuộc vào cách các trường hợp dương tính và âm tính phân bố trong quần thể được đánh giá.
Vì vậy, khi so sánh AUC giữa hai bệnh viện hoặc hai thời điểm, ta đang so sánh cả mô hình lẫn những quần thể mà mô hình được áp dụng.

### Phân biệt ba loại thay đổi thường bị nhầm lẫn

Đây là phần quan trọng nhất của bài viết. Case-mix shift là cách nói trong bối cảnh ứng dụng; khi phân tích sự thay đổi dữ liệu, Machine Learning thường dùng ba khái niệm xác suất sau.

**1. Covariate shift: phân phối đầu vào thay đổi**

Về mặt lý thuyết, covariate shift thường được định nghĩa là:

$$
\[
P_{\text{new}}(X)\ne P_{\text{old}}(X)
\]
$$

trong khi mối quan hệ giữa đầu vào và kết quả được giả định không đổi:

$$
\[
P_{\text{new}}(Y\mid X)
=
P_{\text{old}}(Y\mid X)
\]
$$

Nói dễ hiểu: cơ cấu các đặc điểm đầu vào thay đổi, nhưng hai đối tượng có cùng đặc điểm \(X\) vẫn có quy luật xác suất cho kết quả \(Y\) như trước.
Ví dụ: bệnh viện tiếp nhận nhiều bệnh nhân lớn tuổi hơn, nhưng mối quan hệ giữa tuổi, các biến lâm sàng và nguy cơ tái nhập viện vẫn ổn định.
Lưu ý rằng điều kiện trên là giả định của covariate shift theo nghĩa kỹ thuật. Với dữ liệu thực tế, giả định này cần được kiểm tra hoặc biện luận, không thể mặc nhiên coi là đúng.

**Label shift: phân phối kết quả thay đổi**

Label shift thường được mô tả bằng:

$$
\[
P_{\text{new}}(Y)\ne P_{\text{old}}(Y)
\]
$$

trong khi phân phối đầu vào có điều kiện theo kết quả được giả định không đổi:

$$
\[
P_{\text{new}}(X\mid Y)
=
P_{\text{old}}(X\mid Y)
\]
$$

Ví dụ, tỷ lệ tái nhập viện tăng từ 12% lên 20%. Tuy nhiên, chỉ riêng việc tỷ lệ này tăng chưa đủ để kết luận đã xảy ra label shift theo nghĩa kỹ thuật; cần xem xét thêm các phân phối có điều kiện.
Thay đổi về tỷ lệ kết quả có thể ảnh hưởng đến calibration, độ chính xác tại một ngưỡng quyết định và các chỉ số phụ thuộc vào ngưỡng. Còn AUC, vốn dựa trên việc xếp hạng dương tính so với âm tính, có thể giữ nguyên trong một số điều kiện nhất định của label shift.

**Concept shift: mối quan hệ giữa đầu vào và kết quả thay đổi**

Concept shift thường được dùng để mô tả tình huống:

$$
\[
P_{\text{new}}(Y\mid X)
\ne
P_{\text{old}}(Y\mid X)
\]
$$

Ví dụ, với cùng một nhóm đặc điểm bệnh nhân, xác suất tái nhập viện đã thay đổi do quy trình điều trị, khả năng tiếp cận chăm sóc sau xuất viện hoặc các yếu tố khác.
Khi đó, mô hình học từ dữ liệu cũ có thể không còn mô tả tốt quy luật hiện tại.
Khái niệm concept drift thường được dùng rộng hơn trong giám sát mô hình theo thời gian; cách gọi và phạm vi có thể khác nhau giữa các tài liệu.

**Bảng tổng hợp**

| Loại thay đổi | Điều thay đổi chính | Câu hỏi cần đặt ra |
| --- | --- | --- |
| Case-mix shift | Cơ cấu đặc điểm đối tượng thay đổi | Nhóm bệnh nhân hiện tại khác trước ở điểm nào? |
| Covariate shift | \(P(X)\) thay đổi | Phân phối đầu vào có thay đổi trong khi \(P(Y\mid X)\) ổn định không? |
| Label shift | \(P(Y)\) thay đổi | Tỷ lệ kết quả thay đổi trong khi \(P(X\mid Y)\) ổn định không? |
| Concept shift | \(P(Y\mid X)\) thay đổi | Quy luật liên hệ giữa đầu vào và kết quả có thay đổi không? |

Case-mix shift là cách mô tả sự thay đổi cơ cấu đối tượng trong bối cảnh ứng dụng. Covariate shift, label shift và concept shift là những khái niệm xác suất cụ thể hơn. Chúng liên quan với nhau nhưng không hoàn toàn đồng nghĩa.

### Làm thế nào biết AUC giảm là do case-mix shift hay do mô hình xuống cấp?

Không có một chỉ số duy nhất nào trả lời đầy đủ câu hỏi này. Ta cần một quy trình đánh giá có hệ thống.

- Bước 1: Kiểm tra phân phối đầu vào.
  So sánh tuổi, mức độ bệnh, bệnh nền, tiền sử nhập viện và các biến quan trọng khác giữa dữ liệu cũ và mới.
  Có thể dùng PSI, thống kê mô tả, biểu đồ phân phối hoặc Domain Classifier. Mục tiêu là xác định biến nào đã thay đổi.
- Bước 2: Kiểm tra tỷ lệ kết quả thực tế.
  Khi đã có đủ nhãn, so sánh tỷ lệ tái nhập viện giữa các giai đoạn. Nếu tỷ lệ này khác nhau, hãy điều tra nguyên nhân và xem nó ảnh hưởng thế nào đến các chỉ số hiệu năng.
- Bước 3: Đánh giá trên các nhóm tương đồng.
  So sánh hiệu năng theo nhóm tuổi, mức độ bệnh hoặc các phân nhóm phù hợp. Cách này giúp xác định hiệu năng giảm tập trung ở một số nhóm hay xuất hiện ở khắp các nhóm.
- Bước 4: Chuẩn hóa cơ cấu quần thể khi phù hợp.
  Có thể dùng phân tầng hoặc trọng số để đưa hai quần thể về một cơ cấu tham chiếu chung, với điều kiện dữ liệu đủ độ bao phủ và các giả định cần thiết được đáp ứng.
- Bước 5: Đánh giá calibration và các chỉ số khác.
  Ngoài AUC, xem xét calibration intercept, calibration slope và Brier score. Mỗi chỉ số trả lời một khía cạnh khác nhau của chất lượng dự đoán.

Một lưu ý quan trọng: chuẩn hóa theo cơ cấu quần thể không tự động xác định được nguyên nhân nhân quả. Kết quả vẫn phụ thuộc vào cách chọn biến, phương pháp chuẩn hóa và các giả định về dữ liệu.

**Vì sao cần đánh giá cả AUC lẫn calibration?**

Giả sử mô hình đưa ra xác suất tái nhập viện cho từng bệnh nhân.
Có hai câu hỏi riêng biệt:

- Discrimination: Mô hình có xếp bệnh nhân nguy cơ cao trên bệnh nhân nguy cơ thấp không?
- Calibration: Trong nhóm bệnh nhân được dự đoán nguy cơ 20%, tỷ lệ thực tế có kết quả dương tính có gần 20% không?

AUC chủ yếu trả lời câu hỏi thứ nhất, còn calibration trả lời câu hỏi thứ hai.
Do đó, một mô hình có thể có AUC tương đối tốt nhưng dự đoán xác suất quá cao hoặc quá thấp. Ngược lại, calibration có thể khá tốt ở mức tổng thể trong khi mô hình vẫn phân biệt các trường hợp chưa tốt.

| Góc nhìn | Câu hỏi |
| --- | --- |
| AUC (xếp hạng) | Mô hình có đặt trường hợp thực sự xảy ra kết quả ở mức nguy cơ cao hơn trường hợp không xảy ra kết quả không? |
| Calibration (độ khớp xác suất) | Những xác suất mô hình đưa ra có khớp với tần suất kết quả quan sát được không? |

Trong một hệ thống giám sát, xem cả hai chỉ số giúp tránh kết luận sai do chỉ nhìn một chỉ số.

*Xem thêm:* giải thích chi tiết về calibration, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### Một ví dụ về cách diễn giải kết quả

Giả sử nhóm đánh giá thu được kết quả sau:

| Chỉ số | Giai đoạn cũ | Giai đoạn mới |
| --- | --- | --- |
| AUC | 0.84 | 0.76 |
| Tỷ lệ tái nhập viện | 12% | 20% |
| PSI của tuổi | 0.04 | 0.22 |

Một cách diễn giải chưa tốt:

- AUC giảm từ 0.84 xuống 0.76, chứng minh mô hình đã lỗi thời và cần huấn luyện lại.

Cách diễn giải này chưa tốt vì ta chưa biết sự khác biệt đến từ cơ cấu bệnh nhân, thay đổi trong quy trình thu thập dữ liệu, thay đổi quy luật kết quả hay các yếu tố khác. Một cách diễn giải cẩn thận hơn:

- Hiệu năng phân biệt quan sát được giảm trong giai đoạn mới, đồng thời cơ cấu tuổi và tỷ lệ tái nhập viện cũng thay đổi. Các kết quả này cho thấy cần đánh giá sâu hơn theo nhóm đối tượng và xem xét calibration trên dữ liệu mới trước khi quyết định cập nhật mô hình.

### Những sai lầm thường gặp

- Sai lầm 1: Mọi sự thay đổi dữ liệu đều là lỗi của mô hình.
  - Không đúng. Dữ liệu thay đổi là tín hiệu cần điều tra, chưa phải bằng chứng mô hình sai.
- Sai lầm 2: AUC giảm chắc chắn có nghĩa là mô hình đã học sai quy luật.
  - Không đúng. Case-mix shift có thể làm AUC thay đổi, ngay cả khi cơ chế dự đoán có điều kiện vẫn ổn định.
- Sai lầm 3: AUC không đổi nghĩa là mô hình vẫn hoạt động tốt.
  - Không đúng. AUC có thể không đổi trong khi calibration xấu đi hoặc tỷ lệ kết quả thay đổi.
- Sai lầm 4: Chỉ cần cân bằng lại dữ liệu là giải quyết được mọi vấn đề.
  - Không đúng. Reweighting hay standardization chỉ có ý nghĩa khi điều kiện và giả định phù hợp. Chúng không thể tự khắc phục mọi dạng concept shift hay vấn đề chất lượng dữ liệu.

### Kết luận

Case-mix shift cho thấy hiệu năng của mô hình phụ thuộc vào cả bản thân thuật toán lẫn quần thể được đưa vào đánh giá.
Khi AUC giảm, đừng vội kết luận mô hình thất bại. Hãy kiểm tra:

- Quần thể mới khác quần thể cũ như thế nào?
- Tỷ lệ kết quả thực tế có thay đổi không?
- Hiệu năng thay đổi ra sao trong các nhóm tương đồng?
- Calibration có còn phù hợp không?
- Sau khi chuẩn hóa cơ cấu quần thể một cách hợp lý, kết quả có khác đi không?

Đánh giá mô hình tốt đòi hỏi tính đúng chỉ số và hiểu được những điều kiện khiến chỉ số đó thay đổi.

<!-- EN -->

## Introduction

A machine learning model is trained on past data, but once deployed it has to predict on future data. If the data has changed, we need to notice it and measure how much it changed before drawing any conclusion about the model. This post covers three tools for that: a Domain Classifier to tell whether new data differs from old data, PSI to measure how large the difference is, and the idea of case-mix shift to explain why AUC can drop even when the model has not changed at all.

This is the first part of a 5-part series. The parts follow 5 stages in the life of a model and form one line of reasoning: **detect a change -> measure its effect -> find the cause -> decide what to do -> prove the result**. This part covers the first stage: comparing past data with future data to see what has changed.

The terms in this post often appear in studies of clinical prediction models, so the running example is predicting 30-day hospital readmission. The same principles also apply to credit, risk forecasting, fault detection and many other machine learning problems.

## Domain Classifier: how do you know deployment data differs from training data?

Imagine you build a machine learning model to predict whether a patient will come back to the hospital within 30 days.
You train the model on 2024 data, and the results on the test set are quite good. In 2026 the hospital starts using it for new patients.
The problem is that patients in 2026 may differ from patients in 2024. For example:

- The share of older patients goes up.
- Disease severity changes.
- The patient intake process is updated.
- Some lab tests are run with a new method.

The question is: "Is the data the model now sees different from the data it learned from?" A Domain Classifier is one way to answer it.

### What is a Domain Classifier?

A Domain Classifier is a classification model that tells apart data from two different sources.

In this example we have two datasets:

- Source: patient data from 2024.
- Target: patient data from 2026.

We add one label variable, called domain:

| Patient | Age | Health score | Domain |
| --- | --- | --- | --- |
| A | 45 | 0.32 | 0 (year 2024) |
| B | 72 | 0.81 | 0 (year 2024) |
| C | 68 | 0.76 | 1 (year 2026) |
| D | 39 | 0.28 | 1 (year 2026) |

Note: the domain label does not say whether the patient was readmitted. It only says which data source the record comes from.

Then we train a model to predict:

$$
\[
P(\text{Domain}=1\mid X)
\]
$$

Put simply, the model has to answer: "Looking only at the patient's features, can I guess whether this person is from 2024 or from 2026?"

### What does the AUC of a Domain Classifier mean?

After training, we evaluate the classifier with AUC (Area Under the ROC Curve).

- Case A, AUC close to 0.5 (hard to tell apart): the classifier can barely separate the two data sources using the given variables.
- Case B, high AUC (easy to tell apart): the classifier separates 2024 and 2026 data quite well. This signals that the data distribution may have changed, which is worth investigating.

**Why is that?**

If patient features at the two time points are quite similar, it is harder to tell which year a patient comes from. If the two datasets differ clearly, the classifier can learn patterns that separate them.

However, a high Domain Classifier AUC does not mean the readmission model has degraded. It only shows that the data can be told apart by source. To know whether predictive performance has dropped, we still have to evaluate the predictions on data with real outcome labels.

In the same way, an AUC close to 0.5 does not prove the two distributions are identical. That result can come from a classifier that is not strong enough, a small sample, or differences that sit in variables not included.

### How it is used in practice

A basic process can have five steps:

1. Choose input variables that are comparable between the two periods.
2. Label the data source: 0 for old data, 1 for new data.
3. Split the data and train the Domain Classifier.
4. Evaluate AUC on an independent test set, not on the training data itself.
5. If AUC is high, find which variables drive the difference and check whether that difference affects the model's decisions.

_A practical note_: control the imbalance in the number of records between the two sources, so the model does not only learn differences created by sampling or by how the data was collected.

### How is a Domain Classifier different from PSI?

PSI, covered in the next section, also helps detect data change, but it looks at the problem differently from a Domain Classifier.

| Feature | Domain Classifier | PSI |
| --- | --- | --- |
| Approach | Train a classifier | Compare proportions across groups |
| Looks at many variables at once | Yes | Usually computed for each variable or group separately |
| Detects complex differences | Yes, depending on the model | More limited |
| Depends on the choice of model or binning | Yes | Yes |
| Tells you predictive performance dropped? | Not directly | No |

Think of PSI as comparing the age structure between two years, while a Domain Classifier asks: looking at many features together, can you guess which year the data belongs to?
Both are diagnostic tools, not standalone proof that the model has failed.

### Mistakes to avoid

- Mistake one: treating a high Domain Classifier AUC as proof that the model can no longer be used.
  - Wrong. The data may change while the relationship between inputs and outcome stays stable.
- Mistake two: treating an AUC of 0.5 as proof that the data has not changed.
  - Wrong. That result only says that, in the current evaluation, the classifier could not separate the two sources better than chance.
- Mistake three: checking only the data distribution and ignoring real outcomes.
  - If you have outcome labels, also track metrics such as the AUC of the main prediction model, the Brier score and calibration. If labels arrive late, keep a clear line between an early warning about the data and an evaluation of real performance.

### Conclusion

A Domain Classifier answers one specific question: can new data be told apart from old data based on the observed features?

If the answer is yes, that is a reason to look deeper. The next step is to find out whether the change lowers prediction quality, the reliability of the probabilities, or how well the model fits the new group of users.

---

## Population Stability Index (PSI): how do you measure how much data has changed?

Imagine you are monitoring a model that predicts the risk of 30-day readmission, and you have found (with a Domain Classifier, for example) that 2026 patient data seems different from 2024. The next question is more specific: how much has the data distribution changed?
For example, the share of older patients rises from 20% to 40%. This is a change you can measure. But how do you combine the change across several age groups into one number? The Population Stability Index (PSI) is one index often used for this.

### What is PSI?

PSI measures how much the distribution of one variable (or one group of data) differs between two time points or two datasets. We usually call them:

- Expected distribution: the reference distribution, for example the 2024 training data.
- Actual distribution: the current distribution, for example the 2026 deployment data.

The word "expected" here does not have to mean a distribution predicted by a model. It usually just means the reference distribution chosen in advance.
PSI can be computed for a single variable, such as age, income or credit score. In practice, PSI can also be computed for the distribution of predicted scores after binning the scores into groups.
Note that PSI measures a change in distribution. It does not directly measure model accuracy.

### The PSI formula

The common formula is:

$$
\[
\mathrm{PSI}=\sum_{i=1}^{k}
(A_i-E_i)\ln\left(\frac{A_i}{E_i}\right)
\]
$$

Where:

- \(k\): the number of groups.
- \(E_i\): the share of group \(i\) in the reference distribution.
- \(A_i\): the share of group \(i\) in the current distribution.
- \(\ln\): the natural logarithm.

Each group contributes a part of the total PSI. Adding all the parts gives one overall index.

**Why does the formula look like this?**

Take the term for group \(i\):
\[
(A_i-E_i)\ln\left(\frac{A_i}{E_i}\right)
\]

The formula combines two factors:

1. The difference: \(A_i-E_i\) tells how much the share changed.
2. The relative change: \(\ln(A_i/E_i)\) shows whether the current share is larger or smaller than the reference share.

If the two shares are equal, the term is 0. If they differ, the term is non-negative. So the overall PSI is non-negative when the shares are valid.
However, do not read PSI as a percentage. PSI = 0.2 does not mean the data changed by 20%.

### Computing PSI step by step

To keep the example simple, suppose we split patients into two age groups:

- Group 1: under 65.
- Group 2: 65 and over.

The distributions at the two time points are:

| Age group | Reference data \(E_i\) | Current data \(A_i\) |
| --- | --- | --- |
| Under 65 | 80% | 60% |
| 65 and over | 20% | 40% |

First observation: the share of patients aged 65 and over has doubled, from 20% to 40%.

Now we compute PSI.

Step 1: compute the contribution of the under-65 group.

$$
\[
(0.60-0.80)\ln\left(\frac{0.60}{0.80}\right)
\]
$$

$$
\[
=(-0.20)\ln(0.75)\approx 0.0575
\]
$$

Step 2: compute the contribution of the 65-and-over group.

$$
\[
(0.40-0.20)\ln\left(\frac{0.40}{0.20}\right)
\]
$$

$$
\[
=(0.20)\ln(2)\approx 0.1386
\]
$$

Step 3: add the contributions.

$$
\[
\mathrm{PSI}=0.0575+0.1386
\]
$$

$$
\[
\boxed{\mathrm{PSI}\approx 0.1961}
\]
$$

**Example result:** PSI ≈ 0.196.

By this measure, the split between the two age groups has changed noticeably compared with the reference distribution.
This is a statement about the distribution. It is not yet a conclusion that the prediction model has lost performance.

![PSI chart by age group](assets/img/posts/thay-doi-mo-hinh/psi.svg "Figure 1. Contribution of each age group to PSI and where PSI ≈ 0.196 sits on the reference threshold scale")

### How high does PSI have to be to count as high?

Some practice guides use these reference thresholds:

| PSI | Common interpretation |
| --- | --- |
| Below 0.10 | Small change |
| 0.10 to below 0.25 | Change worth attention |
| 0.25 and above | Large change, should be investigated |

These are rules of thumb, not universal statistical thresholds that are guaranteed to hold in every field.

**Why be careful?**

A PSI of 0.12 can matter in one application and not matter much in another. Its meaning depends on the variable being tracked, the sample size, the binning and the cost if the distribution changes.
So instead of writing:

- PSI = 0.12, so the model is no longer reliable.

write a more careful interpretation:

- The PSI of age is 0.12 against the reference distribution. Under the monitoring rules in use, this is a signal to investigate. Performance and calibration on current data must be checked before drawing conclusions about prediction quality.

### What are the limits of PSI?

- Limit 1: the result depends on the binning.
  Suppose you split age into two groups: under 65 and 65 and over. Another split could be under 40, 40–64, 65–79 and 80 and over.
  The two splits can give different PSI values because they summarize the data in different ways.
  So when you track PSI over time, keep the binning consistent and define the groups before comparing.
- Limit 2: PSI does not tell you why the change happened.
  PSI can show that the age distribution changed, but it cannot explain why on its own.
  The cause could be a change in the patient mix, a change in how data is collected, or something else. Finding the cause needs more analysis.
- Limit 3: PSI does not directly evaluate prediction quality.
  This is the most important limit.
  A model can keep predicting well even when the input distribution changes. And the input distribution can look quite stable while the relationship between inputs and outcome has changed.
  So once real outcome labels are available, PSI should be combined with performance metrics and probability calibration.
- Limit 4: shares equal to 0 need careful handling.
  If \(A_i=0\) or \(E_i=0\), the logarithm is undefined under the usual formula. In practice, analysts may merge groups or apply a small correction to cells with a frequency of 0.
  The handling should be fixed in advance, reported clearly and chosen so it does not produce misleading results.

### When should you use PSI?

PSI is useful when you want to:

- Track the distribution of input data after a model is deployed.
- Compare the current data structure with the training set or a reference period.
- Find variables with notable change to investigate.
- Track the distribution of predicted scores over time.

For example, a model monitoring dashboard can track the PSI of age, disease severity, number of previous admissions and the predicted score. If some variables show a sharp rise in PSI, the operations team checks the cause and decides whether further tests are needed.

However, do not look only at the PSI of each single variable and assume you have checked every difference in multi-dimensional data. Changes in the relationships between variables may not show up fully in single-variable PSI values.

### Conclusion: treat PSI as a warning signal, not a verdict

PSI quantifies how much the distribution has changed between reference data and current data. It is fairly easy to compute, easy to present and useful in a model monitoring system. When you use it, remember three things:

1. PSI is not a percentage change.
2. The 0.10 and 0.25 thresholds are only reference conventions.
3. A high PSI does not automatically mean model performance has dropped.

In a serious evaluation process, we need to go from detecting a data change to checking its effect on the predictions.

---

## Case-mix shift: why can AUC drop even when the model has not changed at all?

A Domain Classifier and PSI tell you whether the input data has changed and by how much, but not how that change affects performance metrics such as AUC. To see this, go back to the model that predicts whether a patient will be readmitted within 30 days.
In 2024 the model was evaluated on data from one hospital and reached AUC = 0.84. In 2026, applied to a different group of patients, AUC is only 0.76.
You might think right away that the model has degraded. But stop for a moment.
Suppose the hospital in 2026 admits more patients with complex comorbidities, more high-risk cases, and a different age structure. The model keeps the same formula, but the group of people it predicts for has changed.
So did AUC drop because the model no longer fits, or because the prediction problem itself has become different? To answer that, we need to understand case-mix shift.

### What is case-mix shift?

Case-mix shift is a change in the makeup of the group of subjects the model is evaluating or predicting for.
In the hospital example, these characteristics can include:

- Patient age.
- Disease severity.
- Number of comorbidities.
- Admission history.
- Lab values.
- The share of patients in different risk groups.

Suppose the data from the two periods looks like this:

| Characteristic | Year 2024 | Year 2026 |
| --- | --- | --- |
| High-risk patients | 20% | 45% |
| Patients with many comorbidities | 25% | 50% |
| Mean age | 56 | 67 |
| Readmission rate | 12% | 20% |

This is a hypothetical example. It shows that the 2026 patient group differs noticeably from the 2024 group.

However, case-mix shift is not the same as model drift. Case-mix shift describes a change in the makeup of the subjects. Model drift is a broader term, usually used for changes that affect the behavior or performance of a model over time. A case-mix shift can change the observed performance, but it does not always mean the model's predictive relationship has changed.

### Why can case-mix shift lower AUC?

To understand this, we first need to know what AUC measures.
AUC is the area under the ROC curve. AUC can be read as the probability that the model ranks a randomly chosen positive case higher than a randomly chosen negative case, with suitable handling of ties.
For example, if one readmitted patient and one patient who was not readmitted are picked at random, AUC reflects how likely the model is to give the readmitted patient a higher risk score.
So AUC evaluates the ability to discriminate and rank. It does not directly evaluate whether the predicted probabilities are accurate.

**One way to picture it**

If the new patient group has features that make the two outcome groups harder to tell apart, the observed AUC can drop, even when the model has not been updated.
This does not mean every case-mix shift lowers AUC. Depending on the data structure, AUC can also rise or stay about the same.

AUC depends on how positive and negative cases are distributed in the population being evaluated.
So when we compare AUC between two hospitals or two time points, we are comparing both the model and the populations the model is applied to.

### Three kinds of change that are often confused

This is the most important part of the post. Case-mix shift is a term from the applied setting; when machine learning analyzes data change, it usually uses the three probability concepts below.

**1. Covariate shift: the input distribution changes**

In theory, covariate shift is usually defined as:

$$
\[
P_{\text{new}}(X)\ne P_{\text{old}}(X)
\]
$$

while the relationship between inputs and outcome is assumed unchanged:

$$
\[
P_{\text{new}}(Y\mid X)
=
P_{\text{old}}(Y\mid X)
\]
$$

In plain words: the makeup of the input features changes, but if two subjects have the same features \(X\), the probability rule for the outcome \(Y\) is the same as before.
Example: the hospital admits more older patients, but the relationship between age, clinical variables and readmission risk stays stable.
Note that the condition above is the assumption of covariate shift in the technical sense. In real data it has to be tested or argued for. It cannot be taken as true by default.

**Label shift: the outcome distribution changes**

Label shift is usually described by:

$$
\[
P_{\text{new}}(Y)\ne P_{\text{old}}(Y)
\]
$$

while the distribution of the inputs given the outcome is assumed unchanged:

$$
\[
P_{\text{new}}(X\mid Y)
=
P_{\text{old}}(X\mid Y)
\]
$$

For example, the readmission rate rises from 12% to 20%. However, a rise in this rate alone is not enough to conclude that label shift in the technical sense has happened; the conditional distributions also need to be checked.
A change in the outcome rate can affect calibration, accuracy at a decision threshold, and threshold-dependent metrics. AUC, which is based on ranking positives against negatives, can stay the same under certain label shift conditions.

**Concept shift: the relationship between inputs and outcome changes**

Concept shift is usually used to describe the situation:

$$
\[
P_{\text{new}}(Y\mid X)
\ne
P_{\text{old}}(Y\mid X)
\]
$$

For example, for the same group of patient features, the probability of readmission has changed because of treatment protocols, access to care after discharge, or other factors.
In this case, a model learned from old data may no longer describe the current pattern well.
The term concept drift is often used more broadly in monitoring models over time; the name and scope can differ between sources.

**Summary table**

| Type of change | What mainly changes | Question to ask |
| --- | --- | --- |
| Case-mix shift | The makeup of subject characteristics changes | How does the current patient group differ from before? |
| Covariate shift | \(P(X)\) changes | Has the input distribution changed while \(P(Y\mid X)\) stays stable? |
| Label shift | \(P(Y)\) changes | Has the outcome rate changed while \(P(X\mid Y)\) stays stable? |
| Concept shift | \(P(Y\mid X)\) changes | Has the rule linking inputs and outcome changed? |

Case-mix shift describes a change in the makeup of subjects in an applied setting. Covariate shift, label shift and concept shift are more specific probability concepts. They are related but not fully the same.

### How do you tell whether an AUC drop comes from case-mix shift or from model degradation?

No single metric can fully answer this question. We need a systematic evaluation process.

- Step 1: Check the input distribution.
  Compare age, disease severity, comorbidities, admission history and other important variables between old and new data.
  You can use PSI, descriptive statistics, distribution plots or a Domain Classifier. The goal is to find which variables have changed.
- Step 2: Check the real outcome rate.
  Once labels are complete, compare readmission rates between periods. If the rates differ, investigate why and consider how this affects the performance metrics.
- Step 3: Evaluate on comparable subgroups.
  Compare performance by age group, disease severity or other suitable subgroups. This shows whether the drop is concentrated in some groups or spread across all of them.
- Step 4: Standardize the population structure when appropriate.
  You can use stratification or weighting to bring the two populations to a common reference structure, provided there is enough data coverage and the needed assumptions hold.
- Step 5: Evaluate calibration and other metrics.
  Besides AUC, look at calibration intercept, calibration slope and Brier score. Each metric answers a different aspect of prediction quality.

An important note: standardizing the population structure does not automatically identify the causal reason. The result still depends on the choice of variables, the standardization method and the assumptions about the data.

**Why evaluate both AUC and calibration?**

Suppose the model gives each patient a probability of readmission.
There are two separate questions:

- Discrimination: does the model rank higher-risk patients above lower-risk patients?
- Calibration: among patients predicted at 20% risk, is the real share with a positive outcome close to 20%?

AUC mainly answers the first question, and calibration answers the second.
So a model can have a fairly good AUC but predict probabilities that are too high or too low. And calibration can be fairly good overall while the model still separates cases poorly.

| View | Question |
| --- | --- |
| AUC (ranking) | Does the model place the cases where the outcome really happened at a higher risk than the cases where it did not? |
| Calibration (probability fit) | Do the probabilities the model gives match the observed outcome frequencies? |

In a monitoring system, looking at both helps avoid wrong conclusions drawn from a single metric.

*See also:* a detailed explanation of calibration, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### An example of how to interpret results

Suppose the evaluation team gets these results:

| Metric | Old period | New period |
| --- | --- | --- |
| AUC | 0.84 | 0.76 |
| Readmission rate | 12% | 20% |
| PSI of age | 0.04 | 0.22 |

A weak interpretation:

- AUC dropped from 0.84 to 0.76, which proves the model is outdated and must be retrained.

This is weak because we do not yet know whether the difference comes from the patient mix, a change in how data is collected, a change in the outcome pattern, or other factors. A more careful interpretation:

- The observed discrimination dropped in the new period, and the age structure and readmission rate also changed. These results show the need for a deeper evaluation by subgroup and a check of calibration on new data before deciding to update the model.

### Common mistakes

- Mistake 1: every data change is the model's fault.
  - Wrong. A data change is a signal to investigate, not proof that the model is wrong.
- Mistake 2: a drop in AUC surely means the model learned the wrong pattern.
  - Wrong. Case-mix shift can change AUC even when the conditional prediction mechanism stays stable.
- Mistake 3: an unchanged AUC means the model still works well.
  - Wrong. AUC can stay the same while calibration gets worse or the outcome rate changes.
- Mistake 4: rebalancing the data is enough to solve every problem.
  - Wrong. Reweighting or standardization only makes sense when the conditions and assumptions fit. They cannot fix every form of concept shift or data quality problem on their own.

### Conclusion

Case-mix shift shows that model performance depends on both the algorithm itself and the population used for evaluation.
When AUC drops, do not rush to conclude the model has failed. Check:

- How does the new population differ from the old one?
- Has the real outcome rate changed?
- How does performance change within comparable subgroups?
- Is calibration still adequate?
- After a reasonable standardization of the population structure, do the results change?

Good model evaluation means computing metrics correctly and understanding the conditions that make those metrics change.
