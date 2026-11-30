---
category: "ml"
date: { "vi": "29/11/2026", "en": "Nov 29, 2026" }
title:
  {
    "vi": "Từ một cây quyết định đến cả khu rừng: Decision Tree, Ensemble và SHAP",
    "en": "From one decision tree to a forest: decision trees, ensembles and SHAP",
  }
description:
  {
    "vi": "Hiểu Decision Tree, Bagging, Random Forest và Gradient Boosting qua hình ảnh và ví dụ tính tay, vì sao cây không ngoại suy được, và cách giải thích mô hình bằng SHAP.",
    "en": "Decision trees, bagging, random forests and gradient boosting through pictures and worked examples, why trees cannot extrapolate, and how to explain a model with SHAP.",
  }
tags:
  {
    "vi": ["Học máy", "Cây quyết định", "Ensemble", "SHAP"],
    "en": ["Machine learning", "Decision tree", "Ensemble", "SHAP"],
  }
views: 2
---

## I. Nếu chỉ hỏi một người, liệu quyết định có chính xác?

Giả sử ta đang tuyển một nhân viên văn phòng và có dữ liệu lịch sử gồm:

- Tuổi ứng viên
- Số năm kinh nghiệm
- Điểm đánh giá kỹ thuật
- Trình độ học vấn
- Kết quả tuyển dụng trước đây

Ta muốn xây dựng một mô hình dự đoán ứng viên có vượt qua vòng phỏng vấn hay không.

Cách đơn giản nhất là dùng **một cây quyết định**, giống như hỏi ý kiến một chuyên gia duy nhất. Nhưng nếu có 100 chuyên gia cùng đánh giá, mỗi người nhìn từ một góc khác nhau, và 80 người cho rằng ứng viên phù hợp, ta có thể lấy biểu quyết đa số. Kết quả thường đáng tin hơn ý kiến của một người. Đây chính là nền tảng của **Ensemble Learning**:

> Thay vì dùng một mô hình duy nhất, chúng ta kết hợp nhiều mô hình để tạo ra một mô hình tổng hợp mạnh hơn.

Bài viết đi theo thứ tự: một cây → nhiều cây độc lập (Bagging, Random Forest) → nhiều cây nối tiếp sửa lỗi cho nhau (Boosting) → giải thích mô hình đã học được gì (SHAP).

---

## II. Decision Tree: khi máy tính học cách suy nghĩ bằng các câu hỏi

### 1. Decision Tree là gì?

**Cây quyết định (Decision Tree)** là thuật toán học máy dùng cấu trúc cây để dự đoán. Nó hoạt động bằng cách liên tục đặt câu hỏi về dữ liệu, mỗi câu trả lời dẫn tới một nhánh, cho đến khi gặp một nút lá chứa kết quả.

![Một cây quyết định dự đoán kết quả tuyển dụng](assets/img/posts/ensemble-shap/decision-tree.svg "Hình 1. Cây quyết định cho 10 ứng viên: hỏi kinh nghiệm trước, rồi mới hỏi điểm kỹ thuật")

Cây quyết định gồm các thành phần:

| Thành phần | Ý nghĩa |
| --- | --- |
| Root node | Nút gốc, điểm bắt đầu |
| Decision node | Nút đặt điều kiện để chia dữ liệu |
| Branch | Nhánh, biểu diễn kết quả của điều kiện |
| Leaf node | Nút lá, chứa kết quả dự đoán |

Nút lá dự đoán **lớp chiếm đa số** trong các mẫu huấn luyện rơi vào nó (với bài toán hồi quy thì là **giá trị trung bình**). Chi tiết nhỏ này sẽ quan trọng ở phần VII.

### 2. Decision Tree học như thế nào?

Cây không tự biết nên hỏi câu gì. Ở mỗi nút, nó thử mọi đặc trưng và mọi ngưỡng chia, rồi chọn cách chia làm các nhóm con **thuần nhất** nhất. Một tiêu chí phổ biến là **Gini impurity**:

$$
\text{Gini}(D) = 1 - \sum_{i=1}^{C} p_i^2
$$

Trong đó:

- \(C\): số lớp.
- \(p_i\): tỷ lệ mẫu thuộc lớp thứ \(i\).

Gini càng thấp thì nhóm càng thuần nhất:

- Nhóm A: 100% ứng viên đạt → Gini = 0.
- Nhóm B: 50% đạt, 50% không đạt → Gini = 0.5.

**Ví dụ tính tay.** Có 10 ứng viên: 6 đạt, 4 không đạt. Gini của nút gốc là \(1 - (0.6^2 + 0.4^2) = 0.48\). Cây so sánh hai cách chia:

- **Chia theo "Kinh nghiệm > 3 năm":**
  - Nhóm "không": 4 người, 1 đạt và 3 không → Gini \(= 1 - (0.25^2 + 0.75^2) = 0.375\).
  - Nhóm "có": 6 người, 5 đạt và 1 không → Gini \(= 1 - (\tfrac{5}{6})^2 - (\tfrac{1}{6})^2 \approx 0.278\).
  - Gini có trọng số: \(0.4 \times 0.375 + 0.6 \times 0.278 = 0.317\). Mức giảm là \(0.48 - 0.317 = 0.163\).
- **Chia theo "Có bằng đại học":** hai nhóm đều 3 đạt, 2 không → Gini của mỗi nhóm vẫn là 0.48. Mức giảm bằng 0, chia xong cũng không thuần hơn.

Cây chọn cách chia thứ nhất, rồi lặp lại cho từng nhóm con.

![So sánh hai cách chia theo Gini](assets/img/posts/ensemble-shap/gini-split.svg "Hình 2. Chia theo kinh nghiệm làm Gini giảm 0.163, chia theo bằng cấp không giảm chút nào")

Một tiêu chí khác là **entropy** (dùng trong ID3, C4.5):

$$
H(D) = -\sum_{i=1}^{C} p_i \log_2 p_i
$$

Với nút gốc ở trên, \(H = -(0.6\log_2 0.6 + 0.4\log_2 0.4) \approx 0.971\). Mức giảm entropy sau khi chia gọi là **Information Gain**. Trong thực tế, Gini và entropy thường chọn ra những cách chia gần như giống nhau. Gini được dùng mặc định trong scikit-learn vì tính nhanh hơn (không cần log).

### 3. Điểm yếu của Decision Tree

Điểm yếu này chính là lý do ta cần đến Ensemble Learning. Một cây quyết định không bị giới hạn sẽ chia mãi cho đến khi mỗi lá chỉ còn vài mẫu, tức là **ghi nhớ** gần như mọi trường hợp trong tập huấn luyện. Kết quả thường thấy:

- Training accuracy: 99%.
- Testing accuracy: 72%.

Mô hình đã học quá kỹ dữ liệu huấn luyện, kể cả nhiễu và những quy luật không tổng quát. Theo ngôn ngữ bias-variance, cây sâu có **bias thấp nhưng variance cao**: chỉ cần đổi vài mẫu huấn luyện là cây có thể mọc ra hoàn toàn khác.

Có thể hạn chế bằng cách cắt tỉa (giới hạn `max_depth`, `min_samples_leaf`), nhưng có một cách mạnh hơn.

Vậy nếu một cây chưa đủ tốt, tại sao không xây nhiều cây rồi kết hợp chúng lại?

---

## III. Ensemble Learning: sức mạnh của trí tuệ tập thể

Ensemble Learning kết hợp nhiều mô hình thành một mô hình tổng hợp. Có ba nhóm phương pháp thường gặp:

| Phương pháp | Ý tưởng chính | Chủ yếu giảm |
| --- | --- | --- |
| Bagging | Huấn luyện nhiều mô hình **độc lập** trên các mẫu dữ liệu khác nhau | Variance |
| Boosting | Huấn luyện **tuần tự**, mô hình sau sửa lỗi của các mô hình trước | Bias |
| Stacking | Kết hợp dự đoán của nhiều mô hình thông qua một meta-model | Tùy mô hình thành phần |

---

## IV. Bagging: đừng chỉ hỏi một cây, hãy hỏi nhiều cây

### 1. Bagging là gì?

Bagging là viết tắt của **Bootstrap Aggregating**:

1. Lấy nhiều tập dữ liệu con từ tập huấn luyện ban đầu.
2. Mỗi tập được lấy bằng **bootstrap sampling**.
3. Huấn luyện một mô hình riêng trên mỗi tập.
4. Kết hợp dự đoán của các mô hình.

### 2. Bootstrap sampling hoạt động như thế nào?

Giả sử tập dữ liệu ban đầu có 10 mẫu:

```
D = [A, B, C, D, E, F, G, H, I, J]
```

Tạo ba tập bootstrap bằng cách rút ngẫu nhiên **có hoàn lại** 10 lần:

```
Bootstrap 1: [A, B, B, D, E, F, H, H, I, J]
Bootstrap 2: [A, A, C, C, E, F, G, I, I, J]
Bootstrap 3: [B, C, D, D, E, G, G, H, I, J]
```

Có thể thấy:

- Một mẫu có thể xuất hiện nhiều lần.
- Một số mẫu không xuất hiện (Bootstrap 1 thiếu C và G).
- Mỗi tập bootstrap có kích thước bằng tập ban đầu.

**Bao nhiêu mẫu bị bỏ sót?** Xác suất một mẫu không được chọn trong \(n\) lần rút là \((1 - \tfrac{1}{n})^n\). Khi \(n\) lớn, con số này tiến về \(e^{-1} \approx 0.368\). Vậy mỗi cây **không nhìn thấy khoảng 36,8% dữ liệu**. Những mẫu này gọi là **out-of-bag (OOB)**, và có thể dùng để đánh giá cây đó miễn phí, giống một tập validation có sẵn.

### 3. Kiến trúc Bagging

![Kiến trúc Bagging và Random Forest](assets/img/posts/ensemble-shap/bagging-rf.svg "Hình 3. Mỗi tập bootstrap huấn luyện một cây; Random Forest còn chọn ngẫu nhiên đặc trưng ở mỗi lần chia; kết quả được biểu quyết")

Vì các cây được huấn luyện **độc lập** với nhau, ta có thể huấn luyện chúng song song.

### 4. Ví dụ: ba cây cùng dự đoán

| Cây | Dự đoán |
| --- | --- |
| Tree 1 | Đạt |
| Tree 2 | Không đạt |
| Tree 3 | Đạt |

$$
\text{Prediction} = \text{MajorityVote}(1, 0, 1) = 1
$$

Kết quả cuối cùng: Đạt.

Với bài toán hồi quy, Bagging lấy trung bình:

$$
\hat{y} = \frac{1}{M}\sum_{m=1}^{M}\hat{y}_m
$$

trong đó \(M\) là số mô hình.

### 5. Vì sao Bagging hiệu quả?

Giả sử mỗi cây có phương sai dự đoán \(\sigma^2\), và hai cây bất kỳ có hệ số tương quan \(\rho\). Phương sai của trung bình \(M\) cây là:

$$
\text{Var}(\bar{y}) = \rho\,\sigma^2 + \frac{1 - \rho}{M}\,\sigma^2
$$

Công thức này cho thấy hai điều:

- Tăng số cây \(M\) chỉ làm nhỏ **số hạng thứ hai**. Thêm cây không bao giờ làm mô hình tệ đi, nhưng lợi ích giảm dần.
- **Số hạng thứ nhất không giảm theo \(M\).** Với \(\sigma^2 = 1\) và \(M = 100\): nếu các cây độc lập (\(\rho = 0\)) thì phương sai chỉ còn 0.01, nhưng nếu \(\rho = 0.5\) thì vẫn là 0.505.

Vì vậy Bagging không đảm bảo lúc nào cũng tốt hơn một Decision Tree đơn lẻ. Nếu các cây mắc cùng một sai lầm (\(\rho\) cao), biểu quyết đa số không tự giải quyết được. Muốn ensemble mạnh, phải **giảm tương quan giữa các cây**. Đây là lý do Random Forest ra đời.

---

## V. Random Forest: khi Bagging được nâng cấp thành một khu rừng ngẫu nhiên

### 1. Random Forest là gì?

**Random Forest (rừng ngẫu nhiên)** kết hợp hai cơ chế:

- **Bootstrap sampling:** tạo ra các tập huấn luyện khác nhau.
- **Random feature selection:** ở **mỗi lần chia nút**, chỉ xét một tập con đặc trưng được chọn ngẫu nhiên.

Cơ chế thứ hai là khác biệt quan trọng giữa Random Forest và Bagging với cây thông thường. Nếu có một đặc trưng rất mạnh (ví dụ điểm kỹ thuật), mọi cây trong Bagging đều sẽ chia theo nó ở nút gốc và trở nên giống nhau. Random Forest buộc một số cây không được nhìn thấy đặc trưng đó ở một số nút, nên các cây khác nhau hơn, tức \(\rho\) nhỏ hơn.

### 2. Kiến trúc Random Forest

1. **Input dataset:** dữ liệu ban đầu.
2. **Bootstrap sampling:** tạo nhiều tập bootstrap.
3. **Random feature selection:** khi mỗi cây cần chia một nút, chỉ xét một tập con đặc trưng chọn ngẫu nhiên.
4. **Multiple decision trees:** mỗi cây được huấn luyện trên tập bootstrap của nó, với việc chọn đặc trưng ngẫu nhiên.
5. **Aggregation:** phân loại thì biểu quyết đa số (hoặc lấy trung bình xác suất), hồi quy thì lấy trung bình.
6. **Final prediction:** trả về kết quả cuối cùng.

Ví dụ dữ liệu có 5 đặc trưng:

```
X = [Age, Experience, Education, Technical_Score, Interview_Score]
```

Tại một nút, mỗi cây có thể được xét những tập con khác nhau:

```
Tree 1: [Age, Technical_Score]
Tree 2: [Experience, Education]
Tree 3: [Interview_Score, Age]
```

Lưu ý: tập con được chọn lại **ở mỗi nút**, không phải cố định một lần cho cả cây. Kích thước thường dùng là \(\sqrt{p}\) đặc trưng cho bài toán phân loại (với \(p\) là tổng số đặc trưng) và \(p/3\) cho hồi quy.

### 3. Ví dụ: Random Forest dự đoán khả năng tuyển dụng

| Cây | Dự đoán |
| --- | --- |
| Tree 1 | Đạt |
| Tree 2 | Đạt |
| Tree 3 | Không đạt |
| Tree 4 | Đạt |
| Tree 5 | Đạt |

Tỷ lệ phiếu bầu:

$$
P(\text{Đạt}) = \frac{4}{5} = 80\%
$$

Kết quả biểu quyết: Đạt.

Lưu ý: 80% ở đây là **tỷ lệ phiếu bầu**, không mặc nhiên là xác suất ứng viên thực sự đạt 80%. Muốn dùng con số này như xác suất, cần kiểm tra calibration.

*Xem thêm:* khi nào xác suất dự đoán đáng tin, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### 4. Các siêu tham số quan trọng

| Siêu tham số | Ý nghĩa | Gợi ý |
| --- | --- | --- |
| `n_estimators` | Số cây | Vài trăm; nhiều hơn không làm hại, chỉ chậm hơn |
| `max_features` | Số đặc trưng xét ở mỗi nút | \(\sqrt{p}\) cho phân loại |
| `max_depth` | Độ sâu tối đa của mỗi cây | Thường để cây mọc sâu, ensemble sẽ lo phần variance |
| `min_samples_leaf` | Số mẫu tối thiểu ở một lá | Tăng lên nếu dữ liệu nhiều nhiễu |
| `oob_score` | Đánh giá bằng mẫu out-of-bag | Bật lên để có ước lượng nhanh mà không cần tách validation |

---

## VI. Boosting: những cây nối tiếp sửa lỗi cho nhau

Bagging xây các cây **độc lập** rồi lấy trung bình. Boosting làm ngược lại: xây các cây **nối tiếp nhau**, mỗi cây mới tập trung vào phần mà các cây trước còn làm sai.

### 1. Gradient Boosting

Mô hình được xây dần qua từng bước:

$$
F_m(x) = F_{m-1}(x) + \eta \, h_m(x)
$$

Trong đó:

- \(F_{m-1}\): mô hình sau \(m-1\) cây.
- \(h_m\): cây thứ \(m\), thường là một cây **nông** (vài tầng).
- \(\eta\): learning rate, quyết định mỗi cây được "nói" bao nhiêu.

Với bài toán hồi quy dùng sai số bình phương, cây mới chỉ cần học **phần dư** (residual) \(r = y - F_{m-1}(x)\). Tổng quát hơn, cây mới học **gradient âm của hàm loss**. Với phân loại dùng log loss, gradient đó chính là \(y - p\), giống công thức gradient của softmax và cross-entropy.

**Ví dụ tính tay.** Ba mẫu có giá trị thật \(y = (3, 5, 8)\):

1. Bắt đầu bằng trung bình: \(F_0 = 5.33\). Phần dư \(r_0 = (-2.33, -0.33, 2.67)\).
2. Cây 1 học \(r_0\). Giả sử nó học khớp hoàn toàn, với \(\eta = 0.5\) ta cộng thêm một nửa: \(F_1 = (4.17, 5.17, 6.67)\). Phần dư còn \((-1.17, -0.17, 1.33)\).
3. Cây 2 học phần dư mới, phần dư lại giảm một nửa: \((-0.58, -0.08, 0.67)\).

![Gradient Boosting học dần trên phần dư](assets/img/posts/ensemble-shap/boosting.svg "Hình 4. Mỗi cây học phần sai số còn lại; với η = 0.5 phần dư giảm một nửa sau mỗi vòng")

Learning rate nhỏ khiến mỗi cây chỉ sửa một phần lỗi, nên cần nhiều cây hơn, nhưng mô hình thường tổng quát hóa tốt hơn.

*Xem thêm:* gradient descent và gradient của cross-entropy, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 2. XGBoost và LightGBM

Đây là hai thư viện gradient boosting phổ biến nhất, thường thắng trên dữ liệu dạng bảng:

- **XGBoost:** thêm regularization vào hàm mục tiêu (phạt số lá và độ lớn giá trị ở lá), dùng cả đạo hàm bậc hai để chọn cách chia, và tự xử lý giá trị thiếu.
- **LightGBM:** gom giá trị liên tục thành các **histogram** để chia nhanh hơn, và cho cây mọc theo **từng lá** (leaf-wise): luôn chia cái lá làm loss giảm nhiều nhất, thay vì mọc đều từng tầng. Nhờ vậy rất nhanh trên dữ liệu lớn, nhưng dễ overfit hơn nếu không giới hạn số lá.

Các siêu tham số quan trọng: số cây, `learning_rate`, `num_leaves` hoặc `max_depth`, số mẫu tối thiểu ở lá, và tỷ lệ lấy mẫu dòng hoặc cột. Ví dụ, mô hình LightGBM trong dự án ICU của mình dùng 700 cây, learning rate 0,0087, 63 lá và tối thiểu 161 mẫu ở mỗi lá.

### 3. Bagging hay Boosting?

| Tiêu chí | Bagging / Random Forest | Boosting |
| --- | --- | --- |
| Cách xây cây | Độc lập, song song | Tuần tự, cây sau phụ thuộc cây trước |
| Cây thành phần | Sâu (variance cao) | Nông (bias cao) |
| Chủ yếu giảm | Variance | Bias |
| Nhạy với siêu tham số | Ít, chạy mặc định thường đã ổn | Nhiều, cần chỉnh learning rate và số cây |
| Rủi ro overfit | Thấp | Cao hơn nếu quá nhiều cây; dùng early stopping |

---

## VII. Điểm yếu chung: cây không ngoại suy được

Dù là Bagging hay Boosting, mọi mô hình dựa trên cây đều có chung một giới hạn: **dự đoán chỉ có thể là giá trị trung bình của một lá đã thấy trong dữ liệu huấn luyện**. Khi gặp dữ liệu nằm ngoài vùng đã thấy, ví dụ một bệnh nhân nặng hơn mọi bệnh nhân trong tập huấn luyện, cây vẫn trả về giá trị của lá ngoài cùng. Đường dự đoán "đi ngang".

![Cây không ngoại suy, mô hình tuyến tính thì có](assets/img/posts/ensemble-shap/extrapolation.svg "Hình 5. Ngoài vùng dữ liệu huấn luyện, mô hình tuyến tính tiếp tục theo xu hướng, còn ensemble cây đi ngang")

Mô hình tuyến tính như Logistic Regression thì khác: nó tiếp tục theo xu hướng đã học, kể cả với dữ liệu ngoài vùng.

Mình đã gặp đúng chuyện này trong dự án ICU. Khi bệnh nhân ICU giai đoạn sau nặng hơn và tỷ lệ tử vong tăng, LightGBM **đoán thấp dần** (tỷ số O:E tăng từ 1,07 lên 1,23), còn Logistic Regression gần như không lệch (0,93 → 0,95).

*Xem thêm:* kết quả đầy đủ của dự án, trong bài [Mô hình dự đoán tử vong sepsis suy giảm ra sao sau 12 năm? Kiểm định theo thời gian trên MIMIC-IV](#post-mo-hinh-suy-giam)

---

## VIII. Mô hình đã học được gì? Feature importance và SHAP

Một Random Forest hay LightGBM có hàng trăm cây, nên không thể đọc từng cây như Hình 1. Ta cần công cụ khác để trả lời hai câu hỏi: **đặc trưng nào quan trọng**, và **vì sao mô hình đưa ra dự đoán này cho ứng viên này**.

### 1. Feature importance mặc định dễ gây hiểu lầm

Thư viện cây thường có sẵn **impurity-based importance**: cộng dồn mức giảm Gini mà mỗi đặc trưng tạo ra. Cách này có hai vấn đề:

- **Thiên vị đặc trưng có nhiều giá trị** (liên tục, nhiều mức), vì chúng có nhiều ngưỡng để thử, nên dễ tìm được một lần chia "may mắn".
- Được tính trên **dữ liệu huấn luyện**, nên đặc trưng bị overfit vẫn có thể trông quan trọng.

Một lựa chọn tốt hơn là **permutation importance**: xáo trộn ngẫu nhiên một cột trên tập validation và đo hiệu năng giảm bao nhiêu. Nhưng cả hai cách đều chỉ cho biết tầm quan trọng **tổng thể**, không giải thích được **một dự đoán cụ thể**.

### 2. SHAP: chia công bằng phần đóng góp của từng đặc trưng

SHAP (SHapley Additive exPlanations) dựa trên **giá trị Shapley** trong lý thuyết trò chơi. Bài toán gốc là: một nhóm người cùng làm ra một khoản tiền, chia thế nào cho công bằng? Ở đây, "khoản tiền" là chênh lệch giữa dự đoán cho ứng viên này và dự đoán trung bình, còn "những người chơi" là các đặc trưng.

Giá trị Shapley của một đặc trưng là **phần đóng góp biên trung bình** của nó, tính trên mọi thứ tự có thể đưa các đặc trưng vào.

**Ví dụ tính tay với 2 đặc trưng:** Kinh nghiệm (E) và Điểm kỹ thuật (T). Giả sử mô hình cho xác suất đạt:

| Đặc trưng được biết | Dự đoán |
| --- | --- |
| Không biết gì (trung bình) | 0.40 |
| Chỉ biết E | 0.55 |
| Chỉ biết T | 0.60 |
| Biết cả E và T | 0.85 |

Có hai thứ tự đưa đặc trưng vào:

- E trước rồi T: E góp \(0.55 - 0.40 = 0.15\), T góp \(0.85 - 0.55 = 0.30\).
- T trước rồi E: T góp \(0.60 - 0.40 = 0.20\), E góp \(0.85 - 0.60 = 0.25\).

Lấy trung bình: \(\phi_E = (0.15 + 0.25)/2 = 0.20\) và \(\phi_T = (0.30 + 0.20)/2 = 0.25\).

Kiểm tra: \(0.40 + 0.20 + 0.25 = 0.85\), đúng bằng dự đoán. Đây là tính chất quan trọng nhất của SHAP: **giá trị nền cộng tổng các giá trị SHAP luôn bằng đúng dự đoán**:

$$
f(x) = \mathbb{E}[f(X)] + \sum_{j=1}^{p} \phi_j
$$

Với nhiều đặc trưng, số thứ tự tăng theo giai thừa nên không thể tính hết. Với mô hình cây, thuật toán **TreeSHAP** tính chính xác giá trị SHAP trong thời gian đa thức, nên chạy được trên Random Forest, XGBoost và LightGBM.

### 3. Đọc biểu đồ SHAP

**Waterfall plot** giải thích một dự đoán: bắt đầu từ giá trị nền, mỗi đặc trưng đẩy dự đoán lên hoặc xuống.

![SHAP waterfall cho một ứng viên](assets/img/posts/ensemble-shap/shap-waterfall.svg "Hình 6. Điểm kỹ thuật và kinh nghiệm đẩy xác suất đạt từ 0.40 lên 0.72; điểm phỏng vấn kéo xuống một chút (số liệu minh họa)")

**Beeswarm plot** tổng hợp cho toàn bộ dữ liệu: mỗi chấm là một mẫu, trục ngang là giá trị SHAP, màu là giá trị đặc trưng. Nó cho thấy cả tầm quan trọng lẫn chiều tác động, ví dụ "điểm kỹ thuật cao thì xác suất đạt tăng".

### 4. Giới hạn của SHAP

- SHAP chỉ mô tả cách mô hình dùng các đặc trưng. Giá trị SHAP lớn nghĩa là mô hình dựa nhiều vào đặc trưng đó, không có nghĩa đặc trưng đó **gây ra** kết quả.
- Các đặc trưng tương quan với nhau (như tuổi và số năm kinh nghiệm) có thể chia phần đóng góp cho nhau một cách khó diễn giải.
- Mô hình sai thì lời giải thích cũng giải thích một mô hình sai. Hãy đánh giá mô hình trước, rồi mới giải thích.

---

## IX. So sánh tổng hợp

| Tiêu chí | Decision Tree | Bagging | Random Forest | Gradient Boosting |
| --- | --- | --- | --- | --- |
| Số lượng cây | Một | Nhiều | Nhiều | Nhiều |
| Bootstrap sampling | Không | Có | Có | Thường có lấy mẫu con |
| Chọn đặc trưng ngẫu nhiên | Không | Không | Có | Tùy chọn |
| Huấn luyện | Một cây | Song song | Song song | Tuần tự |
| Chủ yếu giảm | Không áp dụng | Variance | Variance | Bias |
| Khả năng diễn giải | Cao | Thấp, cần SHAP | Thấp, cần SHAP | Thấp, cần SHAP |
| Ngoại suy | Không | Không | Không | Không |

Một điểm cần phân biệt: Random Forest là một trường hợp cụ thể của Bagging với cây quyết định, có thêm cơ chế chọn đặc trưng ngẫu nhiên. Bagging không nhất thiết phải dùng cây, nó có thể dùng mô hình nền khác.

**Khi nào chọn mô hình cây, khi nào chọn mô hình tuyến tính?**

- Chọn **ensemble cây** khi dữ liệu dạng bảng có quan hệ phi tuyến và tương tác giữa các đặc trưng, và dữ liệu khi triển khai nằm trong vùng đã thấy lúc huấn luyện.
- Chọn **mô hình tuyến tính** khi cần giải thích đơn giản bằng hệ số, khi dữ liệu ít, hoặc khi dữ liệu tương lai có thể vượt ra ngoài vùng huấn luyện.
- Tốt nhất là thử cả hai, đánh giá trên tập kiểm tra theo thời gian, và theo dõi calibration sau khi triển khai.

*Xem thêm:* cách đánh giá mô hình phân loại, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## X. Tổng kết: từ một cây đến cả khu rừng

1. **Decision Tree:** học bằng cách chia dữ liệu theo các câu hỏi, chọn cách chia làm Gini giảm nhiều nhất. Dễ hiểu nhưng variance cao.
2. **Bagging:** huấn luyện nhiều cây trên các mẫu bootstrap rồi lấy trung bình, giảm variance. Có sẵn khoảng 36,8% mẫu out-of-bag để đánh giá.
3. **Random Forest:** Bagging cộng chọn đặc trưng ngẫu nhiên ở mỗi nút, để các cây ít tương quan với nhau hơn.
4. **Gradient Boosting:** các cây nông nối tiếp nhau học phần sai số còn lại, giảm bias. XGBoost và LightGBM là lựa chọn mạnh nhất cho dữ liệu bảng.
5. **Giới hạn:** cây không ngoại suy được, cần theo dõi khi dữ liệu thay đổi.
6. **SHAP:** chia công bằng dự đoán cho từng đặc trưng, giải thích được cả tổng thể lẫn từng trường hợp.

Thêm thật nhiều mô hình không tự làm ensemble tốt lên. Một ensemble tốt cần những mô hình đủ giỏi và sai theo những cách khác nhau, để lỗi của chúng không trùng nhau. Random Forest đạt điều này bằng cách làm các cây ít tương quan với nhau, còn Gradient Boosting cho mỗi cây học đúng phần lỗi mà các cây trước để lại.

<!-- EN -->

## I. If you ask only one person, is the decision reliable?

Suppose we are hiring an office worker and have historical data with:

- The candidate's age
- Years of experience
- Technical assessment score
- Education level
- Past hiring outcomes

We want a model that predicts whether a candidate will pass the interview.

The simplest approach is **a single decision tree**, like asking one expert. But if 100 experts assessed the candidate, each from a different angle, and 80 of them said the candidate fits, we could take a majority vote. The result is usually more reliable than one person's opinion. This is the foundation of **ensemble learning**:

> Instead of a single model, we combine many models into one stronger model.

The post goes in this order: one tree → many independent trees (bagging, random forests) → many trees in sequence, each fixing the last (boosting) → explaining what the model learned (SHAP).

---

## II. Decision trees: teaching a computer to think in questions

### 1. What is a decision tree?

A **decision tree** is a machine learning algorithm that uses a tree structure to make predictions. It keeps asking questions about the data; each answer leads down a branch until it reaches a leaf that holds the result.

![A decision tree predicting hiring outcomes](assets/img/posts/ensemble-shap/decision-tree.svg "Figure 1. A decision tree for 10 candidates: it asks about experience first, then about the technical score")

A decision tree has these parts:

| Part | Meaning |
| --- | --- |
| Root node | The starting point |
| Decision node | A node that sets a condition to split the data |
| Branch | The outcome of a condition |
| Leaf node | A node that holds the prediction |

A leaf predicts **the majority class** of the training samples that reach it (for regression, **the mean value**). This small detail will matter in section VII.

### 2. How does a decision tree learn?

The tree does not know which question to ask. At each node it tries every feature and every threshold, then picks the split that makes the child groups **purest**. A common criterion is **Gini impurity**:

$$
\text{Gini}(D) = 1 - \sum_{i=1}^{C} p_i^2
$$

where:

- \(C\): the number of classes.
- \(p_i\): the share of samples in class \(i\).

The lower the Gini, the purer the group:

- Group A: 100% of candidates pass → Gini = 0.
- Group B: 50% pass, 50% fail → Gini = 0.5.

**A worked example.** There are 10 candidates: 6 pass, 4 fail. The root's Gini is \(1 - (0.6^2 + 0.4^2) = 0.48\). The tree compares two splits:

- **Split on "experience > 3 years":**
  - "No" group: 4 people, 1 pass and 3 fail → Gini \(= 1 - (0.25^2 + 0.75^2) = 0.375\).
  - "Yes" group: 6 people, 5 pass and 1 fail → Gini \(= 1 - (\tfrac{5}{6})^2 - (\tfrac{1}{6})^2 \approx 0.278\).
  - Weighted Gini: \(0.4 \times 0.375 + 0.6 \times 0.278 = 0.317\). The decrease is \(0.48 - 0.317 = 0.163\).
- **Split on "has a university degree":** both groups have 3 pass and 2 fail → each still has Gini 0.48. The decrease is 0; the split makes nothing purer.

The tree picks the first split, then repeats the process for each child group.

![Comparing two splits by Gini](assets/img/posts/ensemble-shap/gini-split.svg "Figure 2. Splitting on experience lowers Gini by 0.163, splitting on degree does not lower it at all")

Another criterion is **entropy** (used in ID3 and C4.5):

$$
H(D) = -\sum_{i=1}^{C} p_i \log_2 p_i
$$

For the root above, \(H = -(0.6\log_2 0.6 + 0.4\log_2 0.4) \approx 0.971\). The drop in entropy after a split is called **information gain**. In practice Gini and entropy usually pick almost the same splits. Gini is the default in scikit-learn because it is faster to compute (no logarithm).

### 3. The weakness of a decision tree

This weakness is the reason we need ensemble learning. An unrestricted decision tree keeps splitting until each leaf holds only a few samples, which means it **memorizes** almost every case in the training set. A typical result:

- Training accuracy: 99%.
- Test accuracy: 72%.

The model learned the training data too well, including the noise and patterns that do not generalize. In bias-variance terms, a deep tree has **low bias but high variance**: change a few training samples and the tree can grow into something completely different.

Pruning (limiting `max_depth` or `min_samples_leaf`) helps, but there is a more powerful approach.

So if one tree is not good enough, why not build many trees and combine them?

---

## III. Ensemble learning: the power of collective intelligence

Ensemble learning combines many models into one. There are three common families:

| Method | Main idea | Mainly reduces |
| --- | --- | --- |
| Bagging | Train many models **independently** on different samples of the data | Variance |
| Boosting | Train models **in sequence**, each one fixing the errors of the previous ones | Bias |
| Stacking | Combine the predictions of several models through a meta-model | Depends on the base models |

---

## IV. Bagging: don't ask one tree, ask many

### 1. What is bagging?

Bagging stands for **bootstrap aggregating**:

1. Draw many subsets from the original training set.
2. Each subset is drawn by **bootstrap sampling**.
3. Train a separate model on each subset.
4. Combine the models' predictions.

### 2. How does bootstrap sampling work?

Suppose the original dataset has 10 samples:

```
D = [A, B, C, D, E, F, G, H, I, J]
```

We create three bootstrap samples by drawing 10 times at random **with replacement**:

```
Bootstrap 1: [A, B, B, D, E, F, H, H, I, J]
Bootstrap 2: [A, A, C, C, E, F, G, I, I, J]
Bootstrap 3: [B, C, D, D, E, G, G, H, I, J]
```

Notice that:

- A sample can appear more than once.
- Some samples do not appear at all (bootstrap 1 is missing C and G).
- Each bootstrap sample is the same size as the original set.

**How many samples are left out?** The probability that a sample is never picked in \(n\) draws is \((1 - \tfrac{1}{n})^n\). As \(n\) grows this approaches \(e^{-1} \approx 0.368\). So each tree **never sees about 36.8% of the data**. These samples are called **out-of-bag (OOB)** and can be used to evaluate that tree for free, like a built-in validation set.

### 3. The bagging architecture

![The bagging and random forest architecture](assets/img/posts/ensemble-shap/bagging-rf.svg "Figure 3. Each bootstrap sample trains one tree; a random forest also picks features at random at every split; the results are combined by vote")

Because the trees are trained **independently** of each other, they can be trained in parallel.

### 4. Example: three trees predict together

| Tree | Prediction |
| --- | --- |
| Tree 1 | Pass |
| Tree 2 | Fail |
| Tree 3 | Pass |

$$
\text{Prediction} = \text{MajorityVote}(1, 0, 1) = 1
$$

Final result: pass.

For regression, bagging takes the average:

$$
\hat{y} = \frac{1}{M}\sum_{m=1}^{M}\hat{y}_m
$$

where \(M\) is the number of models.

### 5. Why does bagging work?

Suppose each tree's prediction has variance \(\sigma^2\), and any two trees have correlation \(\rho\). The variance of the average of \(M\) trees is:

$$
\text{Var}(\bar{y}) = \rho\,\sigma^2 + \frac{1 - \rho}{M}\,\sigma^2
$$

This formula shows two things:

- Adding trees only shrinks **the second term**. More trees never make the model worse, but the benefit diminishes.
- **The first term does not shrink with \(M\).** With \(\sigma^2 = 1\) and \(M = 100\): if the trees are independent (\(\rho = 0\)) the variance drops to 0.01, but if \(\rho = 0.5\) it is still 0.505.

So bagging is not guaranteed to beat a single decision tree every time. If the trees all make the same mistake (high \(\rho\)), a majority vote cannot fix it. A strong ensemble needs **less correlation between its trees**. That is why random forests were invented.

---

## V. Random forests: an upgrade to bagging

### 1. What is a random forest?

A **random forest** combines two mechanisms:

- **Bootstrap sampling:** creates different training sets.
- **Random feature selection:** at **every split**, only a random subset of features is considered.

The second mechanism is the key difference between a random forest and plain bagging with trees. If one feature is very strong (say, the technical score), every bagged tree will split on it at the root and the trees end up alike. A random forest forces some trees not to see that feature at some nodes, so the trees differ more, which means a smaller \(\rho\).

### 2. The random forest architecture

1. **Input dataset:** the original data.
2. **Bootstrap sampling:** create many bootstrap samples.
3. **Random feature selection:** whenever a tree needs to split a node, it only considers a random subset of features.
4. **Multiple decision trees:** each tree is trained on its bootstrap sample with random feature selection.
5. **Aggregation:** majority vote (or averaged probabilities) for classification, the mean for regression.
6. **Final prediction:** return the result.

For example, with 5 features:

```
X = [Age, Experience, Education, Technical_Score, Interview_Score]
```

At one node, each tree may consider a different subset:

```
Tree 1: [Age, Technical_Score]
Tree 2: [Experience, Education]
Tree 3: [Interview_Score, Age]
```

Note: the subset is redrawn **at every node**, not fixed once for the whole tree. Typical sizes are \(\sqrt{p}\) features for classification (where \(p\) is the total number of features) and \(p/3\) for regression.

### 3. Example: a random forest predicts a hiring outcome

| Tree | Prediction |
| --- | --- |
| Tree 1 | Pass |
| Tree 2 | Pass |
| Tree 3 | Fail |
| Tree 4 | Pass |
| Tree 5 | Pass |

Share of votes:

$$
P(\text{Pass}) = \frac{4}{5} = 80\%
$$

Majority vote: pass.

Note: 80% here is **the share of votes**, not automatically the probability that the candidate really passes. To use this number as a probability, check its calibration.

*See also:* when predicted probabilities can be trusted, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### 4. Key hyperparameters

| Hyperparameter | Meaning | Guideline |
| --- | --- | --- |
| `n_estimators` | Number of trees | A few hundred; more does no harm, it is only slower |
| `max_features` | Features considered at each node | \(\sqrt{p}\) for classification |
| `max_depth` | Maximum depth of each tree | Usually let trees grow deep; the ensemble handles the variance |
| `min_samples_leaf` | Minimum samples in a leaf | Raise it if the data is noisy |
| `oob_score` | Evaluate with out-of-bag samples | Turn it on for a quick estimate without a separate validation set |

---

## VI. Boosting: trees in sequence, each fixing the last

Bagging builds **independent** trees and averages them. Boosting does the opposite: it builds trees **one after another**, each new tree focusing on what the previous ones still get wrong.

### 1. Gradient boosting

The model is built step by step:

$$
F_m(x) = F_{m-1}(x) + \eta \, h_m(x)
$$

where:

- \(F_{m-1}\): the model after \(m-1\) trees.
- \(h_m\): tree number \(m\), usually a **shallow** tree (a few levels).
- \(\eta\): the learning rate, how much each tree gets to "say".

For regression with squared error, the new tree just learns the **residuals** \(r = y - F_{m-1}(x)\). More generally, the new tree learns **the negative gradient of the loss**. For classification with log loss, that gradient is \(y - p\), the same as the gradient of softmax with cross-entropy.

**A worked example.** Three samples with true values \(y = (3, 5, 8)\):

1. Start with the mean: \(F_0 = 5.33\). Residuals \(r_0 = (-2.33, -0.33, 2.67)\).
2. Tree 1 learns \(r_0\). Assuming it fits them exactly, with \(\eta = 0.5\) we add half: \(F_1 = (4.17, 5.17, 6.67)\). The residuals become \((-1.17, -0.17, 1.33)\).
3. Tree 2 learns the new residuals, and they halve again: \((-0.58, -0.08, 0.67)\).

![Gradient boosting learning on the residuals](assets/img/posts/ensemble-shap/boosting.svg "Figure 4. Each tree learns the error that is left; with η = 0.5 the residuals halve every round")

A small learning rate means each tree fixes only part of the error, so more trees are needed, but the model usually generalizes better.

*See also:* gradient descent and the gradient of cross-entropy, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 2. XGBoost and LightGBM

These are the two most popular gradient boosting libraries, and they usually win on tabular data:

- **XGBoost:** adds regularization to the objective (penalizing the number of leaves and the size of leaf values), uses second-order derivatives to choose splits, and handles missing values natively.
- **LightGBM:** bins continuous values into **histograms** to split faster, and grows trees **leaf-wise**: it always splits the leaf that reduces the loss most, instead of growing level by level. That makes it very fast on large data, but more prone to overfitting if the number of leaves is not limited.

Key hyperparameters: the number of trees, `learning_rate`, `num_leaves` or `max_depth`, the minimum samples per leaf, and row or column subsampling. For example, the LightGBM model in my ICU project used 700 trees, a learning rate of 0.0087, 63 leaves and at least 161 samples per leaf.

### 3. Bagging or boosting?

| Criterion | Bagging / random forest | Boosting |
| --- | --- | --- |
| How trees are built | Independently, in parallel | In sequence, each depending on the previous |
| Base trees | Deep (high variance) | Shallow (high bias) |
| Mainly reduces | Variance | Bias |
| Sensitivity to hyperparameters | Low; defaults often work | High; tune the learning rate and number of trees |
| Overfitting risk | Low | Higher with too many trees; use early stopping |

---

## VII. A shared weakness: trees cannot extrapolate

Whether it uses bagging or boosting, every tree-based model shares one limitation: **a prediction can only be the mean of a leaf seen in the training data**. When it meets data outside the range it has seen, for example a patient sicker than any patient in the training set, the tree still returns the value of its outermost leaf. The prediction goes flat.

![Trees do not extrapolate, linear models do](assets/img/posts/ensemble-shap/extrapolation.svg "Figure 5. Outside the training data, a linear model keeps following the trend while a tree ensemble goes flat")

A linear model such as logistic regression is different: it keeps following the trend it learned, even outside that range.

I ran into exactly this in my ICU project. As ICU patients in later years became sicker and mortality rose, LightGBM **increasingly under-predicted** (its O:E ratio rose from 1.07 to 1.23), while logistic regression barely drifted (0.93 → 0.95).

*See also:* the project's full results, in [How sepsis mortality models drift over 12 years: a temporal validation on MIMIC-IV](#post-mo-hinh-suy-giam)

---

## VIII. What did the model learn? Feature importance and SHAP

A random forest or LightGBM model has hundreds of trees, so you cannot read them one by one like Figure 1. We need other tools to answer two questions: **which features matter**, and **why the model made this prediction for this candidate**.

### 1. Default feature importance can mislead

Tree libraries usually provide **impurity-based importance**: the total Gini decrease each feature produces. It has two problems:

- **It favors features with many values** (continuous, many levels), because they have more thresholds to try and so find a "lucky" split more easily.
- It is computed on **the training data**, so an overfitted feature can still look important.

A better option is **permutation importance**: randomly shuffle one column in the validation set and measure how much performance drops. But both methods only give **overall** importance; neither explains **an individual prediction**.

### 2. SHAP: fairly sharing out each feature's contribution

SHAP (SHapley Additive exPlanations) is based on **Shapley values** from game theory. The original problem: a group of people earn some money together; how do you split it fairly? Here, the "money" is the difference between the prediction for this candidate and the average prediction, and the "players" are the features.

A feature's Shapley value is **its average marginal contribution**, taken over every possible order in which the features can be added.

**A worked example with 2 features:** experience (E) and technical score (T). Suppose the model gives these pass probabilities:

| Features known | Prediction |
| --- | --- |
| Nothing (the average) | 0.40 |
| Only E | 0.55 |
| Only T | 0.60 |
| Both E and T | 0.85 |

There are two orders in which to add the features:

- E then T: E adds \(0.55 - 0.40 = 0.15\), T adds \(0.85 - 0.55 = 0.30\).
- T then E: T adds \(0.60 - 0.40 = 0.20\), E adds \(0.85 - 0.60 = 0.25\).

Averaging: \(\phi_E = (0.15 + 0.25)/2 = 0.20\) and \(\phi_T = (0.30 + 0.20)/2 = 0.25\).

Check: \(0.40 + 0.20 + 0.25 = 0.85\), exactly the prediction. This is SHAP's most important property: **the base value plus the sum of the SHAP values always equals the prediction**:

$$
f(x) = \mathbb{E}[f(X)] + \sum_{j=1}^{p} \phi_j
$$

With many features, the number of orders grows factorially, so they cannot all be enumerated. For tree models, the **TreeSHAP** algorithm computes exact SHAP values in polynomial time, so it runs on random forests, XGBoost and LightGBM.

### 3. Reading SHAP plots

A **waterfall plot** explains one prediction: it starts from the base value, and each feature pushes the prediction up or down.

![A SHAP waterfall for one candidate](assets/img/posts/ensemble-shap/shap-waterfall.svg "Figure 6. The technical score and experience push the pass probability from 0.40 to 0.72; the interview score pulls it down slightly (illustrative numbers)")

A **beeswarm plot** summarizes the whole dataset: each dot is a sample, the horizontal axis is its SHAP value, and the color is the feature value. It shows both importance and direction, for example "a high technical score raises the pass probability".

### 4. Limits of SHAP

- SHAP only describes how the model uses the features. A large SHAP value means the model relies heavily on that feature, not that the feature **causes** the outcome.
- Correlated features (such as age and years of experience) can split credit between them in ways that are hard to interpret.
- If the model is wrong, the explanation explains a wrong model. Evaluate the model first, then explain it.

---

## IX. Overall comparison

| Criterion | Decision tree | Bagging | Random forest | Gradient boosting |
| --- | --- | --- | --- | --- |
| Number of trees | One | Many | Many | Many |
| Bootstrap sampling | No | Yes | Yes | Often subsampling |
| Random feature selection | No | No | Yes | Optional |
| Training | One tree | Parallel | Parallel | Sequential |
| Mainly reduces | Not applicable | Variance | Variance | Bias |
| Interpretability | High | Low, needs SHAP | Low, needs SHAP | Low, needs SHAP |
| Extrapolation | No | No | No | No |

One distinction to keep in mind: a random forest is a specific case of bagging with decision trees, plus random feature selection. Bagging does not have to use trees; it can use other base models.

**When should you choose trees, and when a linear model?**

- Choose **a tree ensemble** when tabular data has non-linear relationships and interactions between features, and the data at deployment stays within the range seen during training.
- Choose **a linear model** when you need a simple explanation through coefficients, when data is scarce, or when future data may go beyond the training range.
- Best of all, try both, evaluate them on a test set split by time, and monitor calibration after deployment.

*See also:* how to evaluate classification models, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## X. Summary: from one tree to a whole forest

1. **Decision tree:** learns by splitting the data with questions, choosing the split that lowers Gini most. Easy to understand but high variance.
2. **Bagging:** trains many trees on bootstrap samples and averages them, reducing variance. About 36.8% of samples are left out-of-bag for evaluation.
3. **Random forest:** bagging plus random feature selection at each node, so the trees are less correlated.
4. **Gradient boosting:** shallow trees in sequence learn the error that is left, reducing bias. XGBoost and LightGBM are the strongest choices for tabular data.
5. **The limitation:** trees cannot extrapolate, so watch them when the data changes.
6. **SHAP:** fairly splits a prediction among the features, explaining both the overall model and individual cases.

Adding more models does not by itself make an ensemble better. A good ensemble needs models that are good enough and wrong in different ways, so their errors do not overlap. Random forests get there by making the trees less correlated, while gradient boosting has each tree learn exactly the error the previous trees left behind.
