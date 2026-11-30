---
category: "found"
date: { "vi": "12/12/2026", "en": "Dec 12, 2026" }
title: { "vi": "Trực quan hóa dữ liệu và kể chuyện bằng số liệu", "en": "Data visualization and storytelling with numbers" }
description: { "vi": "Chọn biểu đồ theo câu hỏi, mắt người đọc biểu đồ ra sao, màu sắc, những biểu đồ gây hiểu lầm (trục cắt, hai trục, chọn khung thời gian), độ bất định, phân phối và histogram, dọn dẹp một biểu đồ mặc định, rồi kể chuyện bằng số liệu cho người ra quyết định. Mọi hình vẽ từ một bộ dữ liệu thương mại điện tử tự tạo.", "en": "Choosing a chart by the question, how the eye reads charts, color, misleading charts (truncated axes, dual axes, cherry-picked windows), uncertainty, distributions and histograms, decluttering a default chart, then telling a story with numbers for decision makers. Every figure comes from one invented e-commerce dataset." }
tags: { "vi": ["Trực quan hóa dữ liệu", "Kể chuyện bằng dữ liệu", "Phân tích dữ liệu", "Phỏng vấn"], "en": ["Data visualization", "Data storytelling", "Data analysis", "Interviews"] }
views: 2
---

## I. Vì sao Data Scientist phải biết vẽ biểu đồ

Một phân tích tốt mà trình bày bằng một biểu đồ khó đọc thì gần như không tồn tại. Người quản lý có ba mươi giây cho slide của ta. Nếu trong ba mươi giây đó họ không thấy điều cần thấy, mô hình hay câu truy vấn đằng sau dù đúng đến đâu cũng không dẫn đến quyết định nào.

Bài này đi qua những gì mình thấy cần nhất khi làm biểu đồ cho công việc phân tích: chọn biểu đồ theo câu hỏi, cách mắt người đọc biểu đồ, màu sắc, những biểu đồ gây hiểu lầm, cách thể hiện độ bất định và phân phối, dọn dẹp một biểu đồ mặc định, và cuối cùng là kể chuyện bằng số liệu cho người ra quyết định. Mọi hình vẽ đều lấy từ một bộ dữ liệu thương mại điện tử tự tạo. Ở đây hình vẽ chính là nội dung, nên mình để hình nói trước rồi mới giải thích.

### 1. Khám phá và giải thích là hai việc khác nhau

Biểu đồ phục vụ hai mục đích:

- **Khám phá (exploration).** Người xem là chính mình. Mục tiêu là tìm ra điều gì đó: phân phối lệch, giá trị lạ, mối quan hệ bất ngờ. Ta vẽ hàng chục biểu đồ nhanh, xấu cũng được, rồi bỏ đi gần hết.
- **Giải thích (explanation).** Người xem là người khác. Mục tiêu là truyền đạt **một** điều đã tìm ra. Ta vẽ một hoặc hai biểu đồ, chăm chút từng chi tiết, và loại bỏ mọi thứ không phục vụ điều đó.

Lỗi phổ biến nhất là mang biểu đồ khám phá đi trình bày: mười đường màu, chú thích ở góc, tiêu đề là tên cột. Nó bắt người xem tự làm lại phần phân tích của ta.

Vì vậy, trước khi vẽ, hãy trả lời hai câu: **ai xem** và **họ cần quyết định gì**. Giám đốc cần biết có phải làm gì không, còn kỹ sư dữ liệu cần thấy chi tiết và đơn vị.

### 2. Bộ dữ liệu dùng xuyên suốt bài

Mình tự tạo bằng numpy một cửa hàng đồ gia dụng online giả lập ở Việt Nam, theo dõi từ tháng 1/2025 đến tháng 10/2026.

| Bảng | Một dòng là | Các cột |
| --- | --- | --- |
| Doanh thu | một tháng, một vùng, một kênh | tháng, vùng (Hà Nội, TP.HCM, miền Trung, miền Tây), kênh (Website, App, Sàn A, Sàn B, Social), doanh thu (tỷ đồng) |
| Rời bỏ | một tháng, một vùng | số khách đang hoạt động đầu tháng, số khách rời bỏ trong tháng |
| Đơn hàng | một đơn | giá trị đơn (nghìn đồng), nhóm sản phẩm |

Doanh thu có mùa vụ: tăng mạnh trước Tết (cuối tháng 1/2025, giữa tháng 2/2026), giảm sâu ngay sau Tết, tăng lại vào các đợt sale 11.11 và 12.12. Từ tháng 1 đến tháng 10/2026, cửa hàng thu 45,6 tỷ đồng, tăng 14% so với cùng kỳ năm 2025. Có một chuyện đang xảy ra ở miền Trung mà ta sẽ thấy dần qua các biểu đồ.

---

## II. Chọn biểu đồ theo câu hỏi

Đừng bắt đầu bằng "mình muốn vẽ biểu đồ gì". Hãy bắt đầu bằng "người xem cần trả lời câu hỏi gì". Phần lớn câu hỏi kinh doanh thuộc một trong năm loại.

| Loại câu hỏi | Ví dụ trên dữ liệu cửa hàng | Nên dùng | Nên tránh |
| --- | --- | --- | --- |
| So sánh | Kênh nào mang về nhiều doanh thu nhất? | Cột ngang đã sắp xếp, dot plot | Pie nhiều lát, cột 3D |
| Xu hướng | Doanh thu thay đổi thế nào qua 22 tháng? | Đường (line), cột nếu ít mốc | Pie theo từng tháng |
| Phân phối | Giá trị đơn hàng trông ra sao? | Histogram, ECDF, box plot, strip plot | Chỉ báo cáo trung bình |
| Quan hệ | Chi phí quảng cáo và doanh thu có đi cùng nhau? | Scatter, thêm đường xu hướng | Hai trục y |
| Thành phần | Mỗi kênh chiếm bao nhiêu phần? | Cột chồng 100%, cột ngang, waterfall | Pie hơn 3 lát, donut 3D |

Vài ghi chú cho bảng trên:

- **So sánh**: cột ngang dễ đọc tên dài hơn cột đứng. Sắp xếp từ lớn đến nhỏ, trừ khi nhóm có thứ tự tự nhiên như tháng.
- **Xu hướng**: gần như luôn là đường. Muốn so tăng trưởng của các nhóm có quy mô rất khác nhau thì đổi về chỉ số (tháng đầu = 100) thay vì dùng hai trục.
- **Quan hệ**: scatter. Khi có hàng chục nghìn điểm, giảm độ đậm (alpha) hoặc dùng heatmap hai chiều.

Còn một trường hợp nữa: khi chỉ có **một con số** quan trọng (doanh thu tháng này, tỷ lệ rời bỏ hiện tại), đừng vẽ biểu đồ. Viết con số đó thật to, kèm so sánh với tháng trước hoặc mục tiêu.

---

## III. Mắt người đọc biểu đồ thế nào

### 1. Vị trí trên cùng một trục thắng độ dài, góc và diện tích

Bảng ở phần II có lý do đằng sau: mắt người không đọc mọi kiểu biểu đồ chính xác như nhau. Mỗi biểu đồ **mã hóa** con số thành thứ nhìn thấy được: vị trí, độ dài, góc, diện tích, độ đậm của màu. Mắt người so sánh các kiểu mã hóa này với độ chính xác rất khác nhau.

Năm 1984, William Cleveland và Robert McGill cho người xem ước lượng tỷ lệ giữa hai giá trị được vẽ theo nhiều kiểu. Mình chỉ giữ lại trực giác chính, không nhắc con số cụ thể:

1. **Vị trí trên cùng một trục** là dễ so sánh nhất. Hai điểm trên cùng thang đo, mắt chỉ cần so độ cao.
2. **Độ dài** đứng sau, với điều kiện các cột có chung đường gốc.
3. **Góc và độ dốc** khó hơn. Góc 83 và 79 độ gần như không phân biệt được.
4. **Diện tích, thể tích và độ đậm màu** là khó nhất. Một hình tròn có diện tích gấp đôi trông không lớn gấp đôi.

Hệ quả thực hành rất đơn giản: **điều quan trọng nhất cần so sánh thì đặt trên vị trí hoặc độ dài, chung một trục**. Dùng màu và diện tích cho thông tin phụ.

### 2. Pie chart và bar chart

![Pie chart và bar chart cho cùng năm con số](assets/img/posts/truc-quan-hoa-du-lieu/pie-vs-bar.svg "Hình 1. Cùng tỷ trọng doanh thu theo kênh năm 2026. Bên trái là pie chart mặc định: Website (23,3%) và App (22,8%) trông như nhau. Bên phải là cột ngang đã sắp xếp, có nhãn: chênh lệch nhỏ vẫn thấy được.")

Hãy thử với Hình 1 bên trái: Website hay App lớn hơn? Hai lát bánh chênh 0,5 điểm phần trăm, khoảng 2 độ. Không ai thấy được. Mắt còn phải nhảy qua lại giữa lát bánh và chú thích để biết màu nào là kênh nào.

Bên phải, cùng năm con số nằm trên một đường gốc chung, đã sắp xếp, có nhãn ngay cạnh cột. Thứ hạng đọc được trong một giây.

Pie chart không bị cấm. Nó ổn khi chỉ có hai hoặc ba phần và thông điệp là "một phần chiếm gần hết" hoặc "khoảng một nửa". Nhưng khi các phần gần bằng nhau, hoặc có từ bốn phần trở lên, cột ngang gần như luôn tốt hơn.

### 3. Màu sắc

![Ba loại thang màu và cách dùng một màu nhấn](assets/img/posts/truc-quan-hoa-du-lieu/color-scales.svg "Hình 2. Thang tuần tự cho một đại lượng từ thấp đến cao, thang phân kỳ cho giá trị trên hoặc dưới một mốc, thang phân loại cho các nhóm không có thứ tự, và một màu nhấn trên nền xám.")

Màu là kênh mã hóa yếu cho con số chính xác, nhưng rất mạnh để **nhóm** và để **gây chú ý**. Có ba loại thang màu, mỗi loại hợp với một kiểu dữ liệu.

**3.1. Thang tuần tự (sequential).** Một màu đi từ nhạt đến đậm, dùng cho một đại lượng chỉ có chiều "nhiều hơn": doanh thu, số đơn, tỷ lệ giữ chân. Heatmap doanh thu theo vùng và tháng ở góc trên bên trái Hình 2 cho thấy ngay TP.HCM và Hà Nội đậm hơn hẳn miền Trung và miền Tây, và tháng 2 đậm nhất vì Tết.

*Xem thêm:* cách tính bảng cohort retention vẽ bằng thang màu tuần tự, trong bài [SQL cho Data Science](#post-sql-data-science)

**3.2. Thang phân kỳ (diverging).** Hai màu tỏa ra từ một điểm giữa có ý nghĩa, thường là 0, 100% hoặc mục tiêu. Ở góc trên bên phải, xanh là tăng so với năm ngoái, đỏ là giảm, trắng là đứng yên: cột Website gần như trắng toàn bộ. Chỉ dùng thang phân kỳ khi điểm giữa thật sự có nghĩa. Dùng nó cho doanh thu sẽ khiến người xem đi tìm một ranh giới không tồn tại.

**3.3. Thang phân loại (categorical).** Các màu khác hẳn nhau, không có thứ tự, dùng cho nhóm như vùng hay kênh. Hai nguyên tắc:

- Không quá năm, sáu màu. Gộp các nhóm nhỏ thành "Khác" hoặc tách thành nhiều biểu đồ nhỏ.
- Chọn bảng màu an toàn cho người mù màu. Mù màu đỏ–xanh lá khá phổ biến ở nam giới (thường được ước tính khoảng 8%), nên đừng để cặp đỏ–xanh lá là cách **duy nhất** phân biệt "tốt" và "xấu". Bảng Okabe–Ito ở góc dưới bên trái là lựa chọn phổ biến.

**3.4. Một màu nhấn.** Mẹo mình dùng nhiều nhất: tô xám mọi thứ làm bối cảnh, rồi dùng **một** màu cho đúng điều cần nói. Ở góc dưới bên phải Hình 2, bốn kênh xám, kênh Social màu xanh: tăng 47,5% so với cùng kỳ, gấp khoảng ba lần kênh đứng thứ hai. Mắt tự tìm đến chỗ có màu.

---

## IV. Biểu đồ trung thực

Một biểu đồ có thể dùng số liệu đúng mà vẫn khiến người xem hiểu sai, thường do thiết lập mặc định hoặc do muốn kết quả trông ấn tượng hơn.

### 1. Trục y bị cắt

![Biểu đồ cột với trục y bị cắt và bản sửa](assets/img/posts/truc-quan-hoa-du-lieu/truncated-axis.svg "Hình 3. Tỷ lệ rời bỏ ở Hà Nội tháng 9 và tháng 10/2026. Bên trái, trục y bắt đầu từ 5,5% nên cột tháng 10 cao gấp 7,2 lần. Bên phải, trục bắt đầu từ 0 và có khoảng tin cậy 95%: hai khoảng chồng lên nhau.")

Tỷ lệ rời bỏ ở Hà Nội tăng từ 5,57% lên 6,01%. Biểu đồ bên trái của Hình 3 cắt trục y ở 5,5%, nên cột tháng 10 cao gấp 7,2 lần cột tháng 9. Thực tế thay đổi là bao nhiêu?

```python
import math
n = 14_000                      # khách Hà Nội đang hoạt động đầu tháng
sep, oct_ = 780 / n, 842 / n    # tỷ lệ rời bỏ tháng 9 và tháng 10

real = oct_ / sep - 1                        # thay đổi thật, tính tương đối
base = 0.055                                 # trục y bắt đầu từ 5,5%
drawn = (oct_ - base) / (sep - base) - 1     # thay đổi chiều cao cột trên hình
print(f"thật: {real:+.1%}   trên hình: {drawn:+.0%}   lie factor: {drawn / real:.0f}")

se = lambda p: math.sqrt(p * (1 - p) / n)
for name, p in [("T9 ", sep), ("T10", oct_)]:
    print(f"{name}: {p:.2%}   khoảng 95%: {p - 1.96 * se(p):.2%} đến {p + 1.96 * se(p):.2%}")

pool = (780 + 842) / (2 * n)
z = (oct_ - sep) / math.sqrt(pool * (1 - pool) * 2 / n)
print(f"z = {z:.2f}   p-value = {math.erfc(abs(z) / math.sqrt(2)):.2f}")
```

```text
thật: +7.9%   trên hình: +620%   lie factor: 78
T9 : 5.57%   khoảng 95%: 5.19% đến 5.95%
T10: 6.01%   khoảng 95%: 5.62% đến 6.41%
z = 1.59   p-value = 0.11
```

Edward Tufte gọi tỷ số giữa mức thay đổi trên hình và mức thay đổi trong dữ liệu là **lie factor**:

$$
\text{lie factor} = \frac{\Delta_{\text{drawn}}}{\Delta_{\text{data}}} = \frac{620\%}{7.9\%} \approx 78
$$

Biểu đồ trung thực có lie factor gần 1. Ở đây là 78.

Quy tắc: **biểu đồ cột phải bắt đầu từ 0**, vì cột mã hóa giá trị bằng độ dài, cắt gốc là cắt mất một phần độ dài. Biểu đồ đường thì khác: nó mã hóa bằng vị trí, nên trục không bắt đầu từ 0 là chấp nhận được khi ta quan tâm đến biến động, miễn là trục được ghi rõ.

Bản sửa bên phải còn làm thêm một việc: thêm khoảng tin cậy. Hai khoảng chồng lên nhau, và kiểm định z cho p = 0,11. Với 14.000 khách, mức tăng 0,4 điểm này hoàn toàn có thể chỉ là dao động ngẫu nhiên. Tiêu đề trung thực là "tăng 0,4 điểm, nằm trong mức nhiễu", không phải "tăng vọt".

### 2. Hai trục y

Biểu đồ hai trục y (dual axis) vẽ hai đại lượng có đơn vị khác nhau, ví dụ doanh thu (tỷ đồng) bên trái và số đơn hàng bên phải, trên cùng một khung. Vấn đề là thang của mỗi trục do người vẽ chọn tùy ý. Đổi thang trục phải là đường số đơn trông phẳng hoặc trông tăng nhanh hơn doanh thu. Chỗ hai đường cắt nhau cũng chỉ do cách chọn thang, nhưng người xem gần như luôn đọc nó thành một sự kiện.

Ba cách thay thế:

- **Hai biểu đồ xếp chồng** dùng chung trục thời gian, mỗi biểu đồ có trục y riêng.
- **Đổi về chỉ số**: chia mỗi chuỗi cho giá trị tháng đầu và nhân 100, rồi vẽ trên một trục.
- **Vẽ chính tỷ số** nếu đó mới là điều cần nói, ví dụ giá trị đơn trung bình bằng doanh thu chia số đơn.

### 3. Chọn khung thời gian có lợi

![Khung thời gian được chọn so với toàn bộ lịch sử doanh thu](assets/img/posts/truc-quan-hoa-du-lieu/cherry-pick.svg "Hình 4. Bên trái, doanh thu từ tháng 3 đến tháng 10/2026 tăng 39%. Bên phải, đủ 22 tháng: năm 2025 cùng giai đoạn cũng tăng 35% vì tháng 3 luôn là đáy sau Tết. Tăng trưởng thật so với cùng kỳ là 13%.")

Bên trái Hình 4 là kiểu slide hay gặp: "Doanh thu tăng 39% kể từ tháng 3". Con số đúng: tháng 3/2026 đạt 3,64 tỷ, tháng 10 đạt 5,05 tỷ. Nhưng tháng 3 là tháng ngay sau Tết, luôn là đáy của năm. Chọn điểm bắt đầu ở đáy thì đường nào cũng đi lên.

Bên phải là toàn bộ 22 tháng. Cùng giai đoạn tháng 3 đến tháng 10 năm 2025, doanh thu cũng tăng 35%. Phần lớn "tăng trưởng 39%" chỉ là mùa vụ. So tháng 10/2026 với tháng 10/2025, mức tăng thật là 13%.

Cách phòng tránh:

- Với dữ liệu có mùa vụ, so sánh **cùng kỳ năm trước** (year over year) thay vì tháng liền trước.
- Hiển thị đủ lịch sử để người xem thấy chu kỳ, rồi dùng màu nhấn cho giai đoạn đang bàn.
- Ghi rõ khung thời gian và lý do chọn nó. Nếu chọn khung khác làm kết luận đảo ngược, đó là điều người xem cần biết.

### 4. Thể hiện độ bất định

Biểu đồ chỉ có ước lượng điểm ngầm nói rằng con số chính xác tuyệt đối. Thêm khoảng tin cậy có ba tác dụng:

- Ngăn người xem phản ứng với nhiễu, như ở Hình 3.
- Cho thấy nhóm nào có ít dữ liệu. Miền Trung có 5.000 khách, ít hơn Hà Nội gần ba lần, nên khoảng tin cậy rộng hơn khoảng 1,7 lần (căn bậc hai của 2,8).
- Làm người xem tin biểu đồ hơn, vì nó không giả vờ chắc chắn.

Dùng thanh sai số (error bar) cho cột và điểm, dải mờ (band) cho đường như ở Hình 6. Luôn ghi rõ đó là khoảng gì: khoảng tin cậy 95%, một độ lệch chuẩn hay khoảng dự báo có độ rộng rất khác nhau.

*Xem thêm:* khoảng tin cậy, sai số chuẩn và bootstrap, trong bài [Xác suất và suy luận thống kê](#post-xac-suat-va-suy-luan)

---

## V. Phân phối: đừng chỉ báo cáo trung bình

### 1. Cùng trung bình, cùng độ lệch chuẩn, khác hình dạng

Ước lượng điểm che đi độ bất định; một con số trung bình còn che cả hình dạng của dữ liệu. Năm 1973, nhà thống kê Francis Anscombe đưa ra bốn bộ dữ liệu có cùng trung bình, phương sai và hệ số tương quan, nhưng khi vẽ scatter thì trông hoàn toàn khác nhau. Mình làm một phiên bản một chiều cho giá trị đơn hàng: tạo bốn hình dạng khác nhau, rồi dời và co giãn để mọi bộ có **đúng** trung bình 350 nghìn đồng và độ lệch chuẩn 100 nghìn đồng.

```python
import numpy as np
rng = np.random.default_rng(350)
N = 2000

def fix(z, mean=350.0, sd=100.0):
    # dời và co giãn để trung bình và độ lệch chuẩn đúng bằng mean, sd
    return mean + sd * (z - z.mean()) / z.std()

shapes = {
    "Symmetric":    fix(rng.normal(0, 1, N)),
    "Right-skewed": fix(rng.lognormal(0, 0.5, N)),
    "Two groups":   fix(np.where(rng.random(N) < 0.5, rng.normal(-1, 0.22, N), rng.normal(1, 0.22, N))),
    "Outliers":     fix(np.where(rng.random(N) < 0.97, rng.normal(0, 1, N), rng.normal(9, 1, N))),
}
for name, x in shapes.items():
    print(f"{name:<13} mean={x.mean():.0f} sd={x.std():.0f} median={np.median(x):.0f} "
          f"p95={np.percentile(x, 95):.0f} max={x.max():.0f}")

for edges in (np.arange(50, 651, 200),):
    counts, _ = np.histogram(shapes["Two groups"], bins=edges)
    print(f"width {edges[1] - edges[0]:>3}:", counts)
```

```text
Symmetric     mean=350 sd=100 median=350 p95=516 max=697
Right-skewed  mean=350 sd=100 median=327 p95=526 max=1384
Two groups    mean=350 sd=100 median=402 p95=474 max=514
Outliers      mean=350 sd=100 median=337 p95=449 max=969
width 200: [ 484 1099  417]
```

![Bốn phân phối cùng trung bình và độ lệch chuẩn, và ảnh hưởng của độ rộng bin](assets/img/posts/truc-quan-hoa-du-lieu/distributions.svg "Hình 5. Bên trái, bốn bộ giá trị đơn hàng có cùng trung bình 350 và độ lệch chuẩn 100 nhưng hình dạng khác hẳn. Bên phải, bộ hai nhóm vẽ với ba độ rộng bin: ở độ rộng 200, hai nhóm biến thành một đỉnh.")

Chỉ báo cáo "trung bình 350 nghìn, độ lệch chuẩn 100 nghìn" thì bốn bộ như nhau. Hình 5 bên trái cho thấy bốn câu chuyện khác nhau:

- **Đối xứng**: trung bình là một con số đại diện tốt.
- **Lệch phải**: vài đơn rất lớn (đến 1,38 triệu) kéo trung bình lên trên trung vị. Một nửa số đơn dưới 327 nghìn.
- **Hai nhóm**: có lẽ là hai loại khách, mua lẻ quanh 250 nghìn và mua combo quanh 450 nghìn. Gần như **không có đơn nào** quanh 350 nghìn, đúng chỗ trung bình. Chiến dịch "tặng quà cho đơn từ 350 nghìn" dựa trên trung bình sẽ đặt ngưỡng vào khoảng trống.
- **Ngoại lai**: khoảng 3% đơn nằm rất xa, có thể là khách sỉ hoặc lỗi nhập liệu. Cần kiểm tra trước khi tính bất kỳ thống kê nào.

Bài học: trước khi tóm tắt một biến bằng trung bình, **hãy vẽ nó**. Báo cáo thêm trung vị và vài phân vị (p25, p75, p95) thường hữu ích hơn độ lệch chuẩn khi dữ liệu lệch.

### 2. Độ rộng bin của histogram

Histogram phụ thuộc vào lựa chọn của người vẽ: độ rộng bin và điểm bắt đầu của bin. Hình 5 bên phải vẽ cùng bộ "hai nhóm" ba lần:

- **Bin rộng 5**: thấy hai nhóm, nhưng hình răng cưa vì mỗi bin có ít điểm.
- **Bin rộng 25**: hai nhóm rõ ràng, hình mượt vừa phải.
- **Bin rộng 200**, bắt đầu từ 50: ba bin có 484, 1.099 và 417 đơn. Bin giữa (250 đến 450) chứa nửa trên của nhóm thấp và nửa dưới của nhóm cao, nên histogram có **một** đỉnh. Hai nhóm biến mất.

Vài cách tránh bị bin đánh lừa:

- Luôn thử vài độ rộng bin khi khám phá. Quy tắc mặc định của thư viện (Sturges, Freedman–Diaconis...) chỉ là điểm xuất phát.
- Dùng **ECDF** (hàm phân phối tích lũy thực nghiệm). Nó không có bin, mỗi điểm dữ liệu là một bước, nên không giấu được hình dạng. Hai nhóm hiện ra thành hai đoạn dốc.
- Với ít dữ liệu, dùng **strip plot** (vẽ từng điểm, thêm chút dao động ngẫu nhiên theo chiều ngang) thay vì tóm tắt.
- Cẩn thận với **box plot**: nó chỉ vẽ trung vị, hai tứ phân vị và râu. Với bộ "hai nhóm", box plot chỉ là một hộp hơi rộng, không cho thấy khoảng trống ở giữa.

---

## VI. Dọn dẹp một biểu đồ mặc định

![Biểu đồ mặc định và bản đã dọn dẹp](assets/img/posts/truc-quan-hoa-du-lieu/declutter.svg "Hình 6. Tỷ lệ rời bỏ theo vùng năm 2026. Bên trái là biểu đồ với thiết lập mặc định. Bên phải là cùng dữ liệu sau khi dọn dẹp: tiêu đề nói kết luận, ba vùng màu xám, miền Trung màu xanh kèm dải tin cậy 95%, nhãn đặt trực tiếp.")

Các nguyên tắc ở những phần trước (một màu nhấn, dải tin cậy, trục rõ ràng) dễ thấy hơn khi áp lên một biểu đồ thật. Bên trái Hình 6 là thứ ta nhận được với thiết lập mặc định: khung đen, lưới dày hai chiều, chấm ở mọi điểm, hộp chú thích che dữ liệu, nhãn ngày xoay nghiêng, trục y ghi 0.02 thay vì 2%, tiêu đề chỉ là tên biến. Thông tin đủ cả, nhưng người xem phải tự tìm điều đáng chú ý.

Mình dọn theo sáu bước, mỗi bước hỏi: chi tiết này có giúp người xem hiểu điều cần nói không?

1. **Bỏ khung và lưới dọc.** Chỉ giữ vài đường lưới ngang nhạt.
2. **Bỏ chấm ở mọi điểm.** Chỉ giữ chấm ở điểm sẽ được nhắc tới.
3. **Bỏ hộp chú thích, đặt nhãn trực tiếp** ở cuối mỗi đường. Ba vùng đi cùng nhau dùng chung một nhãn.
4. **Dùng một màu nhấn.** Ba vùng ổn định màu xám, miền Trung màu xanh. Thêm dải tin cậy 95% để thấy mức tăng vượt xa nhiễu.
5. **Đơn giản hóa trục.** Ghi phần trăm, ít mốc, nhãn tháng nằm ngang.
6. **Viết tiêu đề hành động.** "Central churn more than doubled since April" thay cho "Churn rate by region", kèm một dòng phụ ghi đơn vị và ý nghĩa của dải màu.

Kết quả: người xem thấy ngay miền Trung tăng từ 4,8% vào tháng 4 lên 11,9% vào tháng 10, trong khi ba vùng còn lại dao động quanh 5,5% đến 6%.

Các hình trong bài do mình vẽ bằng một script Python tự ghi file SVG. Với matplotlib, sáu bước trên tương ứng với đoạn code dưới đây. Đây là **minh họa, chưa được chạy**; `months`, `churn`, `lo`, `hi` là dữ liệu đã chuẩn bị sẵn:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3.5))
for region in ["Hanoi", "HCMC", "Mekong"]:
    ax.plot(months, churn[region], color="#b4bccc", lw=1.5)
ax.fill_between(months, lo, hi, color="#9fb0ff", alpha=0.45)
ax.plot(months, churn["Central"], color="#2740f0", lw=2.5)
ax.text(months[-1], churn["Central"][-1], "  Central 11.9%", color="#2740f0", va="center")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.yaxis.grid(True, color="#d3d9e6")
ax.set_axisbelow(True)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Central churn more than doubled since April", loc="left", fontweight="bold")
```

---

## VII. Kể chuyện bằng số liệu

Một biểu đồ tốt trả lời một câu hỏi. Một câu chuyện tốt nối nhiều câu trả lời thành một lý do để hành động.

### 1. Bố cục: bối cảnh, phát hiện, hệ quả, đề xuất

Mình dùng bốn bước cho gần như mọi bài trình bày phân tích:

1. **Bối cảnh.** Người xem cần biết gì để hiểu phát hiện? "Tỷ lệ rời bỏ hàng tháng của cửa hàng ổn định quanh 5% đến 6% từ đầu năm."
2. **Phát hiện.** Một điều, nói bằng một câu, kèm một biểu đồ. "Từ tháng 5, tỷ lệ rời bỏ ở miền Trung tăng liên tục, từ 4,8% lên 11,9% vào tháng 10. Các vùng khác không đổi."
3. **Hệ quả.** Vì sao người xem nên quan tâm? Quy ra đơn vị họ dùng: tiền, khách, thời gian. "Riêng tháng 10, miền Trung mất thêm khoảng 350 khách so với mức bình thường, trong một vùng chiếm 14% doanh thu." (5.000 khách nhân với khoảng 7 điểm phần trăm vượt mức bình thường.)
4. **Đề xuất.** Cụ thể, có người chịu trách nhiệm, có cách kiểm tra. "Kiểm tra thời gian giao hàng ở miền Trung từ tháng 5 và gọi khảo sát 100 khách vừa rời bỏ trước 20/12."

Thứ tự này ngược với lúc làm phân tích. Khi trình bày, ta bắt đầu bằng kết luận và chỉ giữ những biểu đồ chứng minh cho nó. Phần còn lại để ở phụ lục.

### 2. Tiêu đề là kết luận

Tiêu đề mô tả nói biểu đồ **vẽ gì**. Tiêu đề hành động nói người xem **nên thấy gì**.

| Tiêu đề mô tả | Tiêu đề hành động |
| --- | --- |
| Tỷ trọng doanh thu theo kênh | Website và App dẫn đầu, gần như ngang nhau |
| Doanh thu theo tháng 2025–2026 | Mức tăng từ tháng 3 chủ yếu do mùa vụ, tăng thật 13% so với cùng kỳ |
| Tỷ lệ rời bỏ theo vùng | Tỷ lệ rời bỏ ở miền Trung tăng hơn gấp đôi từ tháng 4 |
| Tăng trưởng theo kênh | Social tăng 47,5%, gấp ba kênh đứng thứ hai |

Mẹo kiểm tra: chỉ đọc các tiêu đề slide theo thứ tự, có hiểu được câu chuyện không?

Tiêu đề hành động phải đúng với dữ liệu. "Tỷ lệ rời bỏ ở Hà Nội tăng vọt" cho Hình 3 là tiêu đề hành động, nhưng sai, vì khoảng tin cậy không ủng hộ nó.

### 3. Một slide cho quản lý

Khi chỉ có một slide, mình dùng khung này:

> **Tiêu đề:** Tỷ lệ rời bỏ ở miền Trung tăng hơn gấp đôi từ tháng 4, cần tìm nguyên nhân trước mùa Tết
> **Hình:** bản "sau" của Hình 6, không thêm gì khác.
> **Ba ý chính:** (1) miền Trung từ 4,8% lên 11,9%, ba vùng còn lại ổn định quanh 6%; (2) mức tăng vượt xa khoảng tin cậy, không phải nhiễu; (3) riêng tháng 10 mất thêm khoảng 350 khách.
> **Đề xuất:** kiểm tra dữ liệu giao hàng miền Trung từ tháng 5 và khảo sát 100 khách vừa rời bỏ. Kết quả trước 20/12.
> **Chưa biết:** nguyên nhân. Dữ liệu hiện có không đủ để kết luận.

Dòng cuối quan trọng hơn vẻ ngoài của nó. Nói rõ điều **chưa biết** giúp người xem không nhầm tương quan thành nguyên nhân.

### 4. Báo cáo kết quả thí nghiệm

Với kết quả A/B test, thêm ba điều:

- Vẽ **hiệu ứng kèm khoảng tin cậy**, không chỉ vẽ hai cột tỷ lệ chuyển đổi cạnh nhau. Người xem cần biết "chênh bao nhiêu và chắc đến đâu".
- Vạch sẵn trên hình mốc 0 và mức hiệu ứng nhỏ nhất đáng triển khai (MDE).
- Ghi rõ metric chính được chọn trước khi chạy thí nghiệm. Đừng để tiêu đề nói về metric phụ đẹp nhất.

*Xem thêm:* thiết kế thí nghiệm, cỡ mẫu và cách đọc khoảng tin cậy của hiệu ứng, trong bài [A/B testing và suy luận nhân quả](#post-a-b-testing)

---

## VIII. Công cụ, checklist và câu hỏi phỏng vấn

### 1. Công cụ

**matplotlib và seaborn.** matplotlib là thư viện nền của Python, kiểm soát được mọi chi tiết nhưng code dài. seaborn xây trên matplotlib, vẽ nhanh các biểu đồ thống kê (histogram, box plot, violin, scatter có đường hồi quy) từ DataFrame. Bộ đôi này hợp cho khám phá trong notebook và hình tĩnh trong báo cáo.

**plotly.** Biểu đồ tương tác: rê chuột xem giá trị, phóng to, bật tắt nhóm. Hữu ích khi người xem cần tự đào sâu, hoặc trong ứng dụng nhỏ dựng bằng Dash hay Streamlit.

**Công cụ BI (Power BI, Tableau, Looker Studio, Metabase).** Kết nối thẳng vào cơ sở dữ liệu, kéo thả để tạo dashboard, có phân quyền và lịch cập nhật. Đây là nơi phần lớn người trong công ty thật sự xem số liệu. DS cần biết lúc nào một câu hỏi nên thành dashboard thay vì một phân tích một lần.

### 2. Checklist trước khi gửi biểu đồ

- Biểu đồ trả lời câu hỏi nào? Tiêu đề có nói câu trả lời không?
- Điều quan trọng nhất có được mã hóa bằng vị trí hoặc độ dài trên một trục chung?
- Biểu đồ cột có bắt đầu từ 0? Trục có ghi đơn vị?
- Khung thời gian có đủ để thấy mùa vụ? Có so sánh cùng kỳ khi cần?
- Có khoảng tin cậy hoặc ghi chú về độ bất định khi số liệu là ước lượng?
- Màu có mục đích? Đã thay đỏ–xanh lá bằng bảng màu an toàn?
- Đã bỏ khung, lưới thừa, chú thích có thể thay bằng nhãn trực tiếp?
- Người không biết dữ liệu có hiểu biểu đồ trong mười giây?

### 3. Câu hỏi phỏng vấn thường gặp

1. **Khi nào nên dùng pie chart?** Gợi ý: ít phần (hai, ba), thông điệp là tỷ trọng lớn của một phần. Còn lại dùng cột ngang đã sắp xếp vì mắt so độ dài trên trục chung chính xác hơn so góc.
2. **Biểu đồ cột có phải luôn bắt đầu từ 0 không? Còn biểu đồ đường?** Gợi ý: cột thì có, vì giá trị nằm ở độ dài. Đường thì không bắt buộc, vì giá trị nằm ở vị trí, nhưng phải ghi trục rõ ràng.
3. **Giá trị đơn trung bình tăng 10%. Bạn kiểm tra gì trước khi báo cáo?** Gợi ý: vẽ phân phối, xem trung vị và các phân vị, tìm ngoại lai và đơn sỉ, kiểm tra thay đổi thành phần khách hàng, xem khoảng tin cậy.
4. **Vì sao không nên dùng hai trục y?** Gợi ý: thang hai trục chọn tùy ý, điểm cắt nhau không có nghĩa. Thay bằng hai biểu đồ chung trục x, đổi về chỉ số, hoặc vẽ tỷ số.
5. **Trình bày một kết quả cho giám đốc trong một slide thế nào?** Gợi ý: tiêu đề là kết luận, một biểu đồ đã dọn dẹp với một màu nhấn, ba ý chính, một đề xuất cụ thể, và nói rõ điều chưa biết.

Trực quan hóa là cách ta kiểm tra số liệu khi khám phá, và là cách số liệu đến được với người ra quyết định, nên đừng để nó thành bước trang trí cuối cùng.

<!-- EN -->

## I. Why data scientists need to know how to draw charts

A good analysis presented with a hard-to-read chart barely exists. A manager gives our slide thirty seconds. If they do not see what they need to see in those thirty seconds, the model or query behind it leads to no decision, however correct it is.

This post covers what I find most useful when making charts for analytical work: choosing a chart by the question, how the eye reads charts, color, misleading charts, showing uncertainty and distributions, decluttering a default chart, and finally telling a story with numbers for decision makers. Every figure comes from one invented e-commerce dataset. Here the figures are the content, so I let each figure speak first and explain afterwards.

### 1. Exploration and explanation are different jobs

Charts serve two purposes:

- **Exploration.** The audience is yourself. The goal is to find something: a skewed distribution, an odd value, an unexpected relationship. We draw dozens of quick charts, ugly is fine, and throw most of them away.
- **Explanation.** The audience is someone else. The goal is to communicate **one** finding. We draw one or two charts, polish every detail, and remove everything that does not serve that finding.

The most common mistake is presenting an exploration chart: ten colored lines, a legend in the corner, a column name as the title. It makes the audience redo our analysis.

So before drawing, answer two questions: **who is looking** and **what do they need to decide**. A director needs to know whether to act. A data engineer needs details and units.

### 2. The dataset used throughout the post

I built an invented online home-goods shop in Vietnam with numpy, tracked from January 2025 to October 2026.

| Table | One row is | Columns |
| --- | --- | --- |
| Revenue | one month, one region, one channel | month, region (Hanoi, HCMC, Central, Mekong Delta), channel (Website, App, Marketplace A, Marketplace B, Social), revenue (billion VND) |
| Churn | one month, one region | active customers at the start of the month, customers who churned during the month |
| Orders | one order | order value (thousand VND), product group |

Revenue is seasonal: it peaks before Tet (late January 2025, mid February 2026), drops sharply right after Tet, and rises again with the 11.11 and 12.12 sales. From January to October 2026 the shop took in 45.6 billion VND, up 14% on the same period of 2025. Something is happening in the Central region, and we will see it gradually through the charts.

---

## II. Choosing a chart by the question

Do not start with "what chart do I want to draw". Start with "what question does the audience need answered". Most business questions fall into one of five types.

| Question type | Example on the shop data | Use | Avoid |
| --- | --- | --- | --- |
| Comparison | Which channel brings in the most revenue? | Sorted horizontal bars, dot plot | Many-slice pies, 3D bars |
| Trend | How did revenue change over 22 months? | Line, bars if there are few points | One pie per month |
| Distribution | What do order values look like? | Histogram, ECDF, box plot, strip plot | Reporting only the mean |
| Relationship | Do ad spend and revenue move together? | Scatter, plus a trend line | Dual y-axes |
| Composition | What share does each channel have? | 100% stacked bars, horizontal bars, waterfall | Pies with more than 3 slices, 3D donuts |

A few notes on the table:

- **Comparison**: horizontal bars handle long names better than vertical ones. Sort from largest to smallest, unless the groups have a natural order such as months.
- **Trend**: almost always a line. To compare growth across groups of very different size, convert to an index (first month = 100) instead of using two axes.
- **Relationship**: scatter. With tens of thousands of points, lower the opacity (alpha) or use a 2D heatmap.

One more case: when there is only **one number** that matters (this month's revenue, the current churn rate), do not draw a chart. Write the number large, with a comparison to last month or to the target.

---

## III. How the eye reads a chart

### 1. Position on a common scale beats length, angle and area

The table in Part II has a reason behind it: the eye does not read every kind of chart equally accurately. Every chart **encodes** numbers as something visible: position, length, angle, area, color intensity. The eye compares these encodings with very different accuracy.

In 1984, William Cleveland and Robert McGill asked people to estimate the ratio between two values drawn in different ways. I keep only the main intuition, not their specific numbers:

1. **Position on a common scale** is the easiest to compare. Two points on the same scale: the eye only compares heights.
2. **Length** comes next, as long as the bars share a baseline.
3. **Angle and slope** are harder. Angles of 83 and 79 degrees are nearly impossible to tell apart.
4. **Area, volume and color intensity** are the hardest. A circle with twice the area does not look twice as large.

The practical consequence is simple: **put the most important comparison on position or length, on a common axis**. Use color and area for secondary information.

### 2. Pie chart and bar chart

![Pie chart and bar chart for the same five numbers](assets/img/posts/truc-quan-hoa-du-lieu/pie-vs-bar.svg "Figure 1. The same revenue shares by channel in 2026. Left, a default pie chart: Website (23.3%) and App (22.8%) look the same. Right, sorted horizontal bars with labels: the small gap is still visible.")

Try it with the left side of Figure 1: is Website or App bigger? The two slices differ by 0.5 percentage points, about 2 degrees. Nobody can see that. The eye also has to jump between the slices and the legend to know which color is which channel.

On the right, the same five numbers sit on a common baseline, sorted, with labels right next to the bars. The ranking can be read in one second.

Pie charts are not forbidden. They work with two or three parts when the message is "one part is almost everything" or "about half". But when the parts are close in size, or there are four or more, horizontal bars are almost always better.

### 3. Color

![Three kinds of color scale and how to use one highlight color](assets/img/posts/truc-quan-hoa-du-lieu/color-scales.svg "Figure 2. A sequential scale for one quantity from low to high, a diverging scale for values above or below a midpoint, a categorical scale for unordered groups, and one highlight color on a grey background.")

Color is a weak encoding for exact numbers, but very strong for **grouping** and for **drawing attention**. There are three kinds of color scale, each suited to one kind of data.

**3.1. Sequential scales.** One hue from light to dark, for a quantity that only goes "more": revenue, orders, retention. The heatmap of revenue by region and month in the top left of Figure 2 shows at once that HCMC and Hanoi are much darker than Central and Mekong, and that February is the darkest month because of Tet.

*See also:* how to compute a cohort retention table drawn with a sequential color scale, in [SQL for data science](#post-sql-data-science)

**3.2. Diverging scales.** Two hues spreading out from a meaningful midpoint, usually 0, 100% or a target. In the top right, blue means growth versus last year, red means decline, white means flat: the Website column is almost entirely white. Use a diverging scale only when the midpoint really means something. Using it for revenue makes the audience look for a boundary that does not exist.

**3.3. Categorical scales.** Clearly different hues with no order, for groups such as regions or channels. Two rules:

- No more than five or six colors. Merge small groups into "Other" or split into small multiples.
- Choose a colorblind-safe palette. Red-green color blindness is fairly common among men (often estimated at about 8%), so never let red versus green be the **only** way to tell "good" from "bad". The Okabe-Ito palette in the bottom left is a popular choice.

**3.4. One highlight color.** The trick I use most: paint everything grey as context, then use **one** color for exactly the point you want to make. In the bottom right of Figure 2, four channels are grey and Social is blue: up 47.5% year over year, about three times the next channel. The eye goes straight to the color.

---

## IV. Honest charts

A chart can use correct numbers and still mislead, usually because of default settings or a wish to make the result look more impressive.

### 1. A truncated y-axis

![A bar chart with a truncated y-axis and the corrected version](assets/img/posts/truc-quan-hoa-du-lieu/truncated-axis.svg "Figure 3. Hanoi churn in September and October 2026. Left, the y-axis starts at 5.5%, so the October bar is 7.2 times as tall. Right, the axis starts at 0 and shows 95% intervals: the two intervals overlap.")

Churn in Hanoi rose from 5.57% to 6.01%. The left chart in Figure 3 cuts the y-axis at 5.5%, so the October bar is 7.2 times as tall as the September bar. How large is the real change?

```python
import math
n = 14_000                      # active Hanoi customers at the start of the month
sep, oct_ = 780 / n, 842 / n    # churn rate in September and October

real = oct_ / sep - 1                        # real change, relative
base = 0.055                                 # the y-axis starts at 5.5%
drawn = (oct_ - base) / (sep - base) - 1     # change in bar height on the chart
print(f"real: {real:+.1%}   drawn: {drawn:+.0%}   lie factor: {drawn / real:.0f}")

se = lambda p: math.sqrt(p * (1 - p) / n)
for name, p in [("Sep", sep), ("Oct", oct_)]:
    print(f"{name}: {p:.2%}   95% interval: {p - 1.96 * se(p):.2%} to {p + 1.96 * se(p):.2%}")

pool = (780 + 842) / (2 * n)
z = (oct_ - sep) / math.sqrt(pool * (1 - pool) * 2 / n)
print(f"z = {z:.2f}   p-value = {math.erfc(abs(z) / math.sqrt(2)):.2f}")
```

```text
real: +7.9%   drawn: +620%   lie factor: 78
Sep: 5.57%   95% interval: 5.19% to 5.95%
Oct: 6.01%   95% interval: 5.62% to 6.41%
z = 1.59   p-value = 0.11
```

Edward Tufte called the ratio between the change shown in the graphic and the change in the data the **lie factor**:

$$
\text{lie factor} = \frac{\Delta_{\text{drawn}}}{\Delta_{\text{data}}} = \frac{620\%}{7.9\%} \approx 78
$$

An honest chart has a lie factor close to 1. Here it is 78.

The rule: **bar charts must start at 0**, because bars encode values as length, and cutting the base cuts away part of the length. Line charts are different: they encode with position, so an axis that does not start at 0 is acceptable when we care about variation, as long as the axis is clearly labeled.

The corrected chart on the right also does one more thing: it adds confidence intervals. The two intervals overlap, and the z-test gives p = 0.11. With 14,000 customers, this 0.4-point rise could easily be random fluctuation. The honest title is "up 0.4 points, within the noise", not "churn jumps".

### 2. Dual y-axes

A dual-axis chart draws two quantities with different units, for example revenue (billion VND) on the left and number of orders on the right, in the same frame. The problem is that the scale of each axis is chosen freely by whoever draws it. Change the right-hand scale and the orders line looks flat, or looks like it grows faster than revenue. The point where the two lines cross is also just a result of the chosen scales, yet the audience almost always reads it as an event.

Three alternatives:

- **Two stacked charts** sharing the time axis, each with its own y-axis.
- **Convert to an index**: divide each series by its first month and multiply by 100, then plot on one axis.
- **Plot the ratio itself** if that is the real message, for example average order value as revenue divided by orders.

### 3. Cherry-picked time windows

![A chosen time window compared with the full revenue history](assets/img/posts/truc-quan-hoa-du-lieu/cherry-pick.svg "Figure 4. Left, revenue from March to October 2026 rises 39%. Right, all 22 months: the same period in 2025 also rose 35% because March is always the post-Tet low. Real year-over-year growth is 13%.")

The left side of Figure 4 is a common kind of slide: "Revenue up 39% since March". The number is correct: March 2026 brought in 3.64 billion and October 5.05 billion. But March is the month right after Tet, always the low point of the year. Start a line at its lowest point and it can only go up.

The right side shows all 22 months. Over the same March-to-October period in 2025, revenue also rose 35%. Most of the "39% growth" is just seasonality. Comparing October 2026 with October 2025, the real growth is 13%.

How to avoid it:

- With seasonal data, compare with **the same period last year** (year over year) instead of the previous month.
- Show enough history for the audience to see the cycle, then use a highlight color for the period under discussion.
- State the time window and why you chose it. If a different window reverses the conclusion, the audience needs to know.

### 4. Showing uncertainty

A chart with only point estimates implicitly says the numbers are exact. Adding confidence intervals has three benefits:

- It stops the audience from reacting to noise, as in Figure 3.
- It shows which groups have little data. Central has 5,000 customers, almost three times fewer than Hanoi, so its intervals are about 1.7 times wider (the square root of 2.8).
- It makes the audience trust the chart more, because it does not pretend to be certain.

Use error bars for bars and points, and shaded bands for lines as in Figure 6. Always say what kind of interval it is: a 95% confidence interval, one standard deviation and a prediction interval have very different widths.

*See also:* confidence intervals, standard errors and the bootstrap, in [Probability and statistical inference](#post-xac-suat-va-suy-luan)

---

## V. Distributions: do not report only the mean

### 1. Same mean, same standard deviation, different shapes

A point estimate hides the uncertainty; a single mean can also hide the shape of the data. In 1973, the statistician Francis Anscombe published four datasets with the same means, variances and correlation that look completely different as scatter plots. I made a one-dimensional version for order values: create four different shapes, then shift and rescale them so every set has **exactly** a mean of 350 thousand VND and a standard deviation of 100 thousand VND.

```python
import numpy as np
rng = np.random.default_rng(350)
N = 2000

def fix(z, mean=350.0, sd=100.0):
    # shift and rescale so the mean and SD are exactly mean, sd
    return mean + sd * (z - z.mean()) / z.std()

shapes = {
    "Symmetric":    fix(rng.normal(0, 1, N)),
    "Right-skewed": fix(rng.lognormal(0, 0.5, N)),
    "Two groups":   fix(np.where(rng.random(N) < 0.5, rng.normal(-1, 0.22, N), rng.normal(1, 0.22, N))),
    "Outliers":     fix(np.where(rng.random(N) < 0.97, rng.normal(0, 1, N), rng.normal(9, 1, N))),
}
for name, x in shapes.items():
    print(f"{name:<13} mean={x.mean():.0f} sd={x.std():.0f} median={np.median(x):.0f} "
          f"p95={np.percentile(x, 95):.0f} max={x.max():.0f}")

for edges in (np.arange(50, 651, 200),):
    counts, _ = np.histogram(shapes["Two groups"], bins=edges)
    print(f"width {edges[1] - edges[0]:>3}:", counts)
```

```text
Symmetric     mean=350 sd=100 median=350 p95=516 max=697
Right-skewed  mean=350 sd=100 median=327 p95=526 max=1384
Two groups    mean=350 sd=100 median=402 p95=474 max=514
Outliers      mean=350 sd=100 median=337 p95=449 max=969
width 200: [ 484 1099  417]
```

![Four distributions with the same mean and standard deviation, and the effect of bin width](assets/img/posts/truc-quan-hoa-du-lieu/distributions.svg "Figure 5. Left, four sets of order values with the same mean of 350 and standard deviation of 100 but very different shapes. Right, the two-group set drawn with three bin widths: at width 200 the two groups become one hump.")

Report only "mean 350 thousand, standard deviation 100 thousand" and the four sets are identical. The left side of Figure 5 shows four different stories:

- **Symmetric**: the mean is a good summary.
- **Right-skewed**: a few very large orders (up to 1.38 million) pull the mean above the median. Half of all orders are below 327 thousand.
- **Two groups**: probably two kinds of customer, single-item buyers around 250 thousand and bundle buyers around 450 thousand. There are almost **no orders** around 350 thousand, exactly where the mean is. A "free gift for orders from 350 thousand" campaign based on the mean would put its threshold in the gap.
- **Outliers**: about 3% of orders are far away, perhaps wholesale buyers or data entry errors. Check them before computing any statistic.

The lesson: before summarizing a variable with its mean, **plot it**. Reporting the median and a few percentiles (p25, p75, p95) is often more useful than the standard deviation when the data are skewed.

### 2. Histogram bin width

A histogram depends on choices made by whoever draws it: the bin width and where the bins start. The right side of Figure 5 draws the same "two groups" set three times:

- **Bin width 5**: the two groups are visible, but the shape is jagged because each bin has few points.
- **Bin width 25**: two clear groups, reasonably smooth.
- **Bin width 200**, starting at 50: the three bins hold 484, 1,099 and 417 orders. The middle bin (250 to 450) holds the upper half of the low group and the lower half of the high group, so the histogram has **one** peak. The two groups disappear.

A few ways to avoid being fooled by bins:

- Always try several bin widths while exploring. Library defaults (Sturges, Freedman-Diaconis...) are only a starting point.
- Use an **ECDF** (empirical cumulative distribution function). It has no bins: each data point is one step, so it cannot hide the shape. Two groups show up as two steep sections.
- With little data, use a **strip plot** (draw every point, with a little horizontal jitter) instead of a summary.
- Be careful with **box plots**: they only draw the median, the two quartiles and the whiskers. For the "two groups" set, the box plot is just a slightly wide box that hides the gap in the middle.

---

## VI. Decluttering a default chart

![A default chart and the decluttered version](assets/img/posts/truc-quan-hoa-du-lieu/declutter.svg "Figure 6. Churn by region in 2026. Left, a chart with default settings. Right, the same data after decluttering: the title states the conclusion, three regions are grey, Central is blue with a 95% band, and labels sit directly on the lines.")

The principles from the earlier parts (one highlight color, a confidence band, clear axes) are easier to see on a real chart. The left side of Figure 6 is what we get with default settings: a black frame, heavy gridlines in both directions, markers on every point, a legend box covering the data, tilted date labels, a y-axis showing 0.02 instead of 2%, and a variable name as the title. All the information is there, but the audience has to find the interesting part on their own.

I clean it up in six steps, each asking: does this detail help the audience understand the point?

1. **Remove the frame and vertical gridlines.** Keep only a few light horizontal gridlines.
2. **Remove markers from every point.** Keep markers only on points you will mention.
3. **Remove the legend box and label lines directly** at their ends. Three regions that move together share one label.
4. **Use one highlight color.** The three stable regions are grey, Central is blue. Add a 95% band to show the rise is far beyond the noise.
5. **Simplify the axes.** Show percentages, few ticks, horizontal month labels.
6. **Write an action title.** "Central churn more than doubled since April" instead of "Churn rate by region", with a subtitle stating the unit and what the band means.

The result: the audience sees at once that Central rose from 4.8% in April to 11.9% in October, while the other three regions hovered around 5.5% to 6%.

The figures in this post were drawn by a Python script that writes SVG files directly. With matplotlib, the six steps above correspond to the code below. This is **an illustration that was not run**; `months`, `churn`, `lo` and `hi` are data prepared beforehand:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3.5))
for region in ["Hanoi", "HCMC", "Mekong"]:
    ax.plot(months, churn[region], color="#b4bccc", lw=1.5)
ax.fill_between(months, lo, hi, color="#9fb0ff", alpha=0.45)
ax.plot(months, churn["Central"], color="#2740f0", lw=2.5)
ax.text(months[-1], churn["Central"][-1], "  Central 11.9%", color="#2740f0", va="center")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.yaxis.grid(True, color="#d3d9e6")
ax.set_axisbelow(True)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Central churn more than doubled since April", loc="left", fontweight="bold")
```

---

## VII. Storytelling with numbers

A good chart answers one question. A good story links several answers into a reason to act.

### 1. Structure: context, finding, implication, recommendation

I use four steps for almost every analytical presentation:

1. **Context.** What does the audience need to know to understand the finding? "The shop's monthly churn has been stable at around 5% to 6% since the start of the year."
2. **Finding.** One thing, said in one sentence, with one chart. "Since May, churn in Central has risen steadily, from 4.8% to 11.9% in October. The other regions have not changed."
3. **Implication.** Why should the audience care? Translate into the units they use: money, customers, time. "In October alone, Central lost about 350 more customers than normal, in a region that brings in 14% of revenue." (5,000 customers times about 7 percentage points above normal.)
4. **Recommendation.** Specific, with an owner and a way to check. "Review delivery times in Central since May and call 100 recently churned customers for a survey before December 20."

This order is the reverse of how we do the analysis. When presenting, start with the conclusion and keep only the charts that support it. The rest goes to the appendix.

### 2. The title is the takeaway

A descriptive title says **what the chart shows**. An action title says **what the audience should see**.

| Descriptive title | Action title |
| --- | --- |
| Revenue share by channel | Website and App lead, almost tied |
| Monthly revenue 2025–2026 | The rise since March is mostly seasonal; real growth is 13% year over year |
| Churn rate by region | Churn in Central more than doubled since April |
| Growth by channel | Social grew 47.5%, three times the next channel |

A quick test: read only the slide titles in order. Do they tell the story?

An action title must be true to the data. "Churn in Hanoi jumps" for Figure 3 is an action title, but a wrong one, because the confidence intervals do not support it.

### 3. One slide for a manager

When I only have one slide, I use this template:

> **Title:** Churn in Central more than doubled since April; we need the cause before Tet
> **Figure:** the "after" version of Figure 6, nothing else.
> **Three points:** (1) Central went from 4.8% to 11.9%, the other three regions are stable at around 6%; (2) the rise is far outside the confidence band, so it is not noise; (3) in October alone we lost about 350 extra customers.
> **Recommendation:** review Central delivery data since May and survey 100 recently churned customers. Results by December 20.
> **Unknown:** the cause. The data we have is not enough to conclude.

The last line matters more than it looks. Saying clearly what is **unknown** keeps the audience from mistaking a correlation for a cause.

### 4. Reporting experiment results

For A/B test results, add three things:

- Plot **the effect with its confidence interval**, not just two bars of conversion rates side by side. The audience needs to know "how big is the difference and how sure are we".
- Mark zero and the smallest effect worth shipping (the MDE) on the chart.
- State the primary metric chosen before the experiment started. Do not let the title talk about the best-looking secondary metric.

*See also:* experiment design, sample size and how to read the confidence interval of an effect, in [A/B testing and causal inference](#post-a-b-testing)

---

## VIII. Tools, checklist and interview questions

### 1. Tools

**matplotlib and seaborn.** matplotlib is Python's base plotting library: it controls every detail, but the code is long. seaborn builds on matplotlib and quickly draws statistical charts (histograms, box plots, violins, scatter plots with a regression line) from a DataFrame. The pair suits exploration in notebooks and static figures in reports.

**plotly.** Interactive charts: hover to see values, zoom, toggle groups. Useful when the audience needs to dig in on their own, or inside a small app built with Dash or Streamlit.

**BI tools (Power BI, Tableau, Looker Studio, Metabase).** They connect directly to the database, build dashboards by drag and drop, and handle permissions and refresh schedules. This is where most people in a company actually look at numbers. A data scientist needs to know when a question should become a dashboard instead of a one-off analysis.

### 2. Checklist before sending a chart

- Which question does the chart answer? Does the title state the answer?
- Is the most important comparison encoded as position or length on a common axis?
- Do bar charts start at 0? Do the axes show units?
- Is the time window long enough to show seasonality? Is there a year-over-year comparison where needed?
- Are there confidence intervals or a note on uncertainty when the numbers are estimates?
- Does every color have a purpose? Has red-green been replaced with a safe palette?
- Have the frame, extra gridlines and any legend that could be direct labels been removed?
- Can someone who does not know the data understand the chart in ten seconds?

### 3. Common interview questions

1. **When should you use a pie chart?** Hint: few parts (two or three), and the message is that one part has a large share. Otherwise use sorted horizontal bars, because the eye compares lengths on a common axis more accurately than angles.
2. **Must a bar chart always start at 0? What about a line chart?** Hint: bars yes, because the value lives in the length. Lines not necessarily, because the value lives in the position, but the axis must be clearly labeled.
3. **Average order value rose 10%. What do you check before reporting it?** Hint: plot the distribution, look at the median and percentiles, look for outliers and wholesale orders, check for changes in the customer mix, look at the confidence interval.
4. **Why avoid dual y-axes?** Hint: both scales are arbitrary and the crossing point means nothing. Use two charts sharing the x-axis, an index, or plot the ratio.
5. **How would you present a result to a director in one slide?** Hint: the title is the conclusion, one decluttered chart with one highlight color, three key points, one specific recommendation, and a clear statement of what is unknown.

Visualization is how we check numbers while exploring, and how numbers reach the people who make decisions, so it should not be left as a decorative last step.
