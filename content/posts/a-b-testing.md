---
category: "found"
date: { "vi": "01/12/2026", "en": "Dec 1, 2026" }
title: { "vi": "A/B testing và suy luận nhân quả", "en": "A/B testing and causal inference" }
description: { "vi": "Thiết kế A/B test, tính cỡ mẫu và power, phân tích bằng z-test và bootstrap, các bẫy peeking, đa kiểm định và SRM, kiểm định tương đương TOST, rồi từ tương quan đến nhân quả với Simpson's paradox và difference-in-differences.", "en": "Designing an A/B test, sample size and power, analysis with a z-test and the bootstrap, the traps of peeking, multiple testing and SRM, equivalence testing with TOST, then from correlation to causation with Simpson's paradox and difference-in-differences." }
tags: { "vi": ["A/B testing", "Suy luận nhân quả", "Xác suất thống kê", "Khoa học dữ liệu"], "en": ["A/B testing", "Causal inference", "Statistics", "Data science"] }
views: 2
---

## I. Trang thanh toán mới tăng chuyển đổi từ 10% lên 10,5%: có nên triển khai?

Đội sản phẩm thiết kế lại trang thanh toán (checkout) và chạy thử một tuần: 5.000 người thấy trang cũ, 5.000 người thấy trang mới.

| Nhóm | Người dùng | Đơn hàng | Tỷ lệ chuyển đổi |
| --- | --- | --- | --- |
| A (trang cũ) | 5.000 | 500 | 10,0% |
| B (trang mới) | 5.000 | 525 | 10,5% |

Trang mới tăng 0,5 điểm phần trăm, tức tăng tương đối 5%. Với một trang thương mại điện tử lớn, đó là rất nhiều tiền. Có nên triển khai?

Kiểm định z hai tỷ lệ cho \(p \approx 0.41\), và khoảng tin cậy 95% của chênh lệch là từ −0,69 đến +1,69 điểm. Khoảng này chứa cả khả năng trang mới tệ hơn. Thử nghiệm quá nhỏ nên gần như không cho biết gì, kể cả việc trang mới có vô dụng hay không: với 5.000 người mỗi nhóm, xác suất phát hiện một mức tăng thật 0,5 điểm chỉ khoảng 13%.

Bài này là phần 2 của [Xác suất và suy luận thống kê](#post-xac-suat-va-suy-luan). Phần 1 đã định nghĩa p-value, khoảng tin cậy, lỗi loại I/II và permutation test. Ở đây mình dùng chúng để trả lời: thiết kế thử nghiệm thế nào, cần bao nhiêu người, phân tích ra sao, tránh những bẫy nào, và làm gì khi không thể chia ngẫu nhiên.

---

## II. Thiết kế một A/B test

A/B test là một **thí nghiệm ngẫu nhiên có đối chứng**: chia ngẫu nhiên người dùng thành nhóm đối chứng A và nhóm thử nghiệm B, cho mỗi nhóm thấy một phiên bản, rồi so sánh. Phần khó nhất là các quyết định trước khi bấm nút chạy.

### 1. Giả thuyết và metric chính

Giả thuyết tốt nói rõ thay đổi gì, ảnh hưởng tới ai, đo bằng gì:

> Gộp ba bước thanh toán thành một trang sẽ làm tăng tỷ lệ người dùng hoàn tất đơn hàng trong 7 ngày kể từ lần đầu vào giỏ hàng.

Từ đó chốt **một metric chính**: số người có ít nhất một đơn hàng chia cho số người trong thử nghiệm. Metric chính phải được chọn **trước khi** xem dữ liệu. Xem xong mới chọn metric đẹp nhất thì p-value mất ý nghĩa (mục V.2).

Đây cũng là chỗ khác giữa đánh giá offline và online. Mô hình gợi ý có AUC cao hơn trên tập kiểm tra chưa chắc làm tăng doanh thu. A/B test đo trực tiếp thứ ta quan tâm.

*Xem thêm:* các metric đánh giá offline, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

### 2. Guardrail metrics

Một thay đổi có thể tăng chuyển đổi nhưng gây hại chỗ khác. Ta theo dõi thêm các **guardrail metrics**: giá trị đơn hàng trung bình, tỷ lệ hủy đơn, thời gian tải trang, tỷ lệ lỗi. Chúng không dùng để chứng minh trang mới tốt hơn, mà để chặn triển khai khi có tác dụng phụ.

### 3. Đơn vị ngẫu nhiên hóa: user hay session?

Với trang thanh toán, nên chia theo **người dùng** thay vì theo lượt truy cập (session):

- **Trải nghiệm nhất quán.** Chia theo session thì một người có thể thấy trang cũ hôm nay, trang mới hôm sau, và hiệu ứng hai phiên bản trộn vào nhau.
- **Độc lập.** Các session của cùng một người liên quan với nhau. Kiểm định z coi mỗi quan sát là độc lập, nên đếm một người 10 lần làm sai số chuẩn bị ước lượng quá nhỏ và p-value nhỏ hơn thực tế.
- **Khớp với metric.** Metric tính theo người dùng thì đơn vị chia nhóm cũng là người dùng.

Cách làm phổ biến là băm `user_id` cùng tên thí nghiệm: cùng một người luôn vào cùng một nhóm.

### 4. Chạy trọn tuần

Thời gian chạy bằng cỡ mẫu cần thiết (phần III) chia cho lượng người dùng mỗi ngày, rồi làm tròn lên trọn tuần, vì hành vi mua sắm cuối tuần khác ngày thường. Dù đủ cỡ mẫu sau 10 ngày, vẫn nên chạy đủ 14 ngày.

### 5. A/A test

Trước khi tin A/B test, hãy chạy **A/A test**: hai nhóm cùng thấy trang cũ. Vì không có khác biệt thật, khoảng 5% số A/A test được phép cho \(p < 0.05\), và tỷ lệ chia nhóm phải gần 50/50. Nếu A/A test "có ý nghĩa" thường xuyên hơn, lỗi nằm ở hệ thống: chia nhóm không ngẫu nhiên, mất log, hoặc sai số chuẩn tính sai như lỗi đếm session ở trên.

---

## III. Power và cỡ mẫu

Phần I cho thấy thử nghiệm quá nhỏ thì gần như không kết luận được gì. Muốn biết cần bao nhiêu người, trước hết phải chốt bốn đại lượng sau.

### 1. Bốn đại lượng ràng buộc nhau

| Đại lượng | Ý nghĩa | Giá trị hay dùng |
| --- | --- | --- |
| α | Xác suất báo có hiệu ứng khi không có | 0,05 |
| Power \(1 - \beta\) | Xác suất phát hiện hiệu ứng bằng MDE | 0,80 |
| MDE | Hiệu ứng nhỏ nhất muốn phát hiện | Do kinh doanh quyết định |
| Phương sai | Độ dao động của metric | Ước lượng từ dữ liệu cũ |

**MDE** (minimum detectable effect) là đại lượng quan trọng nhất và hay bị bỏ qua nhất. Nó trả lời: "Mức tăng nhỏ nhất đáng để triển khai là bao nhiêu?" Nếu trang mới chỉ đáng làm khi chuyển đổi tăng ít nhất 0,5 điểm, thì MDE = 0,5 điểm.

### 2. Công thức cỡ mẫu cho hai tỷ lệ

Với kiểm định hai phía, tỷ lệ nền \(p_1\) và \(p_2 = p_1 + \text{MDE}\), số người cần cho **mỗi nhóm** là:

$$
n = \frac{\left( z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_1(1-p_1) + p_2(1-p_2)} \right)^2}{(p_2 - p_1)^2}, \qquad \bar{p} = \frac{p_1 + p_2}{2}
$$

Tính tay cho \(p_1 = 0.10\), \(p_2 = 0.105\), α = 0,05, power 80%:

- \(z_{0.975} = 1.960\), \(z_{0.80} = 0.842\), \(\bar{p} = 0.1025\).
- Hai căn bậc hai đều xấp xỉ 0.4289, nên tử số là \((1.960 \times 0.4289 + 0.842 \times 0.4289)^2 = 1.2017^2 = 1.444\).
- Mẫu số: \(0.005^2 = 0.000025\).

$$
n = \frac{1.444}{0.000025} \approx 57\,763
$$

Tức **57.763 người mỗi nhóm**. Nếu trang thanh toán có 10.000 người mới mỗi ngày, cần 11,6 ngày, làm tròn lên 14 ngày. Mẫu số là \(\delta^2\), nên **MDE giảm một nửa thì cỡ mẫu tăng gấp bốn**, đúng quy luật "sai số giảm một nửa cần gấp bốn lần dữ liệu" ở phần 1.

```
import math
from statistics import NormalDist

def sample_size(p1, p2, alpha=0.05, power=0.80):
    z = NormalDist().inv_cdf
    p_bar = (p1 + p2) / 2
    a = z(1 - alpha / 2) * math.sqrt(2 * p_bar * (1 - p_bar))
    b = z(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil((a + b) ** 2 / (p2 - p1) ** 2)

for p2 in [0.105, 0.11, 0.12]:
    print(f"10% -> {p2:.1%}: n = {sample_size(0.10, p2):,} per group")
```

```
10% -> 10.5%: n = 57,763 per group
10% -> 11.0%: n = 14,751 per group
10% -> 12.0%: n = 3,841 per group
```

### 3. Kiểm tra bằng mô phỏng

Công thức dựa trên xấp xỉ chuẩn. Để kiểm tra, giả sử trang mới thật sự tăng chuyển đổi từ 10% lên 10,5%, chạy 4.000 thử nghiệm giả lập ở mỗi cỡ mẫu và đếm tỷ lệ \(p < 0.05\). Tỷ lệ đó chính là power.

```
import numpy as np
rng = np.random.default_rng(3)

def simulated_power(n, p_a=0.10, p_b=0.105, sims=4_000):
    xa = rng.binomial(n, p_a, sims)            # số đơn hàng nhóm A
    xb = rng.binomial(n, p_b, sims)            # số đơn hàng nhóm B
    pool = (xa + xb) / (2 * n)
    z = (xb - xa) / n / np.sqrt(pool * (1 - pool) * 2 / n)
    return (np.abs(z) > 1.96).mean()

for n in [5_000, 20_000, 40_000, 57_763, 80_000]:
    print(f"n = {n:>6}: power = {simulated_power(n):.2f}")
```

```
n =   5000: power = 0.14
n =  20000: power = 0.38
n =  40000: power = 0.65
n =  57763: power = 0.80
n =  80000: power = 0.91
```

Ở 57.763 người mỗi nhóm, mô phỏng cho đúng 80%. Ở 5.000 người như phần I, power chỉ khoảng 13–14%: nếu trang mới thật sự tốt hơn 0,5 điểm, cứ bảy lần thì sáu lần ta bỏ lỡ.

![Đường cong power theo cỡ mẫu cho ba mức MDE](assets/img/posts/a-b-testing/power-curve.svg "Hình 1. Power theo số người mỗi nhóm, tỷ lệ nền 10%. MDE nhỏ đi một nửa thì đường cong dịch sang phải bốn lần. Chấm tròn rỗng là kết quả mô phỏng, khớp với công thức.")

Thử nghiệm thiếu power còn một hệ quả nữa: khi nó **có** ra kết quả có ý nghĩa, hiệu ứng ước lượng thường bị phóng đại, vì chỉ những mẫu tình cờ lệch mạnh mới vượt được ngưỡng. Đó là lý do nhiều "mức tăng 8%" từ thử nghiệm nhỏ biến mất khi triển khai thật.

### 4. Vì sao 200 người mỗi nhóm ở phần 1 là không đủ

Ở phần 1, mình so sánh thời gian ở lại trang bằng permutation test: trung bình thật 60 và 70 giây, dữ liệu phân phối mũ, 200 người mỗi nhóm. Chênh lệch thật 10 giây, nhưng nhiều seed cho p-value lớn hơn 0,05. Với phân phối mũ, độ lệch chuẩn bằng trung bình, nên:

$$
SE = \sqrt{\frac{60^2}{200} + \frac{70^2}{200}} = \sqrt{42.5} \approx 6.52 \text{ s}
$$

Hiệu ứng thật chỉ bằng \(10 / 6.52 \approx 1.53\) lần sai số chuẩn, chưa tới 1,96. Power xấp xỉ \(P(Z > 1.96 - 1.53) \approx 0.34\), mô phỏng cũng cho 34%. Muốn power 80% cần:

$$
n = \frac{(1.96 + 0.84)^2 (60^2 + 70^2)}{10^2} \approx 668
$$

người mỗi nhóm, gấp hơn ba lần (mô phỏng ở 668 người cho khoảng 81%). Khi một thử nghiệm "không có ý nghĩa", câu hỏi đầu tiên là: nó có đủ power không?

---

## IV. Phân tích kết quả

Với cỡ mẫu đã tính ở phần III, giả sử ta chạy đúng thiết kế trong 14 ngày:

| Nhóm | Người dùng | Đơn hàng | Tỷ lệ chuyển đổi |
| --- | --- | --- | --- |
| A (trang cũ) | 58.120 | 5.830 | 10,03% |
| B (trang mới) | 57.940 | 6.140 | 10,60% |

### 1. Kiểm định z hai tỷ lệ

Dưới \(H_0: p_A = p_B\), gộp hai nhóm để ước lượng tỷ lệ chung \(\hat{p}\):

$$
z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}
$$

Ở đây \(z = 3.17\), p-value hai phía 0,0015. Ta bác bỏ \(H_0\).

### 2. Khoảng tin cậy: tuyệt đối và tương đối

p-value chỉ nói "có khác biệt". Câu hỏi kinh doanh là "khác bao nhiêu". Khoảng tin cậy 95% cho chênh lệch dùng sai số chuẩn không gộp:

$$
(\hat{p}_B - \hat{p}_A) \pm 1.96\sqrt{\frac{\hat{p}_A(1-\hat{p}_A)}{n_A} + \frac{\hat{p}_B(1-\hat{p}_B)}{n_B}}
$$

Kết quả: +0,57 điểm phần trăm, khoảng tin cậy từ +0,22 đến +0,92 điểm. Tính theo mức tăng tương đối thì \(\hat{p}_B / \hat{p}_A - 1 = 5.6\%\). Chia hai đầu khoảng tuyệt đối cho \(\hat{p}_A\) cho khoảng gần đúng 2,2% đến 9,1%, nhưng cách này bỏ qua sai số của chính mẫu số. Luôn ghi rõ con số là tuyệt đối hay tương đối: "tăng 5,6%" và "tăng 0,57 điểm" là cùng một kết quả.

### 3. Bootstrap

Bootstrap cho khoảng tin cậy mà không cần công thức: lấy mẫu có hoàn lại trong từng nhóm, tính chênh lệch hoặc tỷ số, lặp 10.000 lần. Với metric 0/1, lấy lại \(n\) người từ một nhóm có \(k\) người mua tương đương với rút một số từ \(\text{Binomial}(n, k/n)\), nên code rất nhanh:

```
import numpy as np
from statistics import NormalDist

na, xa = 58_120, 5_830      # A: trang cũ
nb, xb = 57_940, 6_140      # B: trang mới
pa, pb = xa / na, xb / nb
diff = pb - pa

pool = (xa + xb) / (na + nb)
se0 = np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
z = diff / se0
p_value = 2 * (1 - NormalDist().cdf(abs(z)))

se = np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
lo, hi = diff - 1.96 * se, diff + 1.96 * se
print(f"A = {pa:.2%}, B = {pb:.2%}, diff = {diff:.2%}")
print(f"z = {z:.2f}, p = {p_value:.4f}, 95% CI = [{lo:.2%}, {hi:.2%}]")

rng = np.random.default_rng(7)
boot_a = rng.binomial(na, pa, 10_000) / na
boot_b = rng.binomial(nb, pb, 10_000) / nb
print("bootstrap CI, diff:", np.percentile(boot_b - boot_a, [2.5, 97.5]).round(4))
print("bootstrap CI, lift:", np.percentile(boot_b / boot_a - 1, [2.5, 97.5]).round(3))
```

```
A = 10.03%, B = 10.60%, diff = 0.57%
z = 3.17, p = 0.0015, 95% CI = [0.22%, 0.92%]
bootstrap CI, diff: [0.0021 0.0092]
bootstrap CI, lift: [0.021 0.093]
```

Khoảng bootstrap cho chênh lệch gần như trùng công thức. Khoảng cho mức tăng tương đối là 2,1% đến 9,3%, rộng hơn một chút vì đã tính cả sai số của mẫu số. Với metric như doanh thu mỗi người (lệch phải, nhiều số 0), phải lấy mẫu lại từng người dùng, không dùng được lối tắt nhị thức.

### 4. Có nên triển khai?

Khác biệt có ý nghĩa thống kê và ước lượng điểm 0,57 vượt MDE 0,5. Nhưng đầu dưới khoảng tin cậy chỉ là 0,22: dữ liệu vẫn phù hợp với một mức tăng nhỏ hơn MDE. Nếu trang mới đã xây xong và guardrail không xấu đi, triển khai là hợp lý vì gần như chắc chắn nó không gây hại. Nếu triển khai tốn kém và chỉ đáng khi mức tăng vượt 0,5 điểm, ta chưa chắc được điều đó. Hãy báo cáo khoảng tin cậy và so nó với ngưỡng có ý nghĩa thực tế, đừng chỉ báo cáo "p < 0,05".

---

## V. Những cái bẫy thường gặp

Các con số ở phần IV chỉ đáng tin khi thử nghiệm được chạy và đọc đúng cách, và có năm cái bẫy hay làm hỏng điều đó.

### 1. Peeking: nhìn kết quả mỗi ngày

Thử nghiệm thiết kế 14 ngày. Ngày thứ 4, ai đó thấy \(p = 0.03\) trên dashboard và đề nghị dừng sớm. Đây là một trong những lỗi phổ biến nhất.

α = 0,05 chỉ đúng khi kiểm định **đúng một lần** ở cỡ mẫu định trước. p-value dao động lên xuống trong lúc thử nghiệm chạy. Nếu nhìn nhiều lần và dừng ngay khi \(p < 0.05\), chỉ cần nó chạm ngưỡng một lần do may rủi là ta đã dừng. Mô phỏng một **A/A test**, mỗi nhóm 20.000 người, nhìn nhiều lần cách đều nhau:

```
import numpy as np
rng = np.random.default_rng(1)
p, n_total, sims = 0.10, 20_000, 20_000     # A/A test: không có khác biệt thật

def false_positive_rate(looks):
    step = n_total // looks
    xa = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    xb = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    n = step * np.arange(1, looks + 1)
    pool = (xa + xb) / (2 * n)
    z = (xb - xa) / n / np.sqrt(pool * (1 - pool) * 2 / n)
    return (np.abs(z) > 1.96).any(axis=1).mean()   # dừng ở lần "có ý nghĩa" đầu tiên

for looks in [1, 2, 5, 10, 20, 50, 100]:
    print(f"{looks:>3} looks: {false_positive_rate(looks):.1%}")
```

```
  1 looks: 5.1%
  2 looks: 8.2%
  5 looks: 13.8%
 10 looks: 19.3%
 20 looks: 24.6%
 50 looks: 31.7%
100 looks: 37.4%
```

![Tỷ lệ dương tính giả tăng theo số lần nhìn kết quả](assets/img/posts/a-b-testing/peeking.svg "Hình 2. A/A test không có khác biệt thật. Nhìn một lần cho đúng 5%; nhìn 20 lần thì gần một phần tư số thử nghiệm tuyên bố có người thắng.")

Nhìn mỗi ngày trong 14 ngày (14 lần nhìn) đẩy tỷ lệ dương tính giả lên khoảng 22%. Cách xử lý: chốt cỡ mẫu và chỉ phân tích một lần. Nếu cần dừng sớm, dùng **kiểm định tuần tự** thiết kế cho việc nhìn nhiều lần, ví dụ alpha spending kiểu O'Brien–Fleming: ngưỡng rất chặt ở những lần nhìn đầu, nới dần về cuối, sao cho tổng lỗi loại I vẫn là 5%. Dừng sớm vì guardrail xấu đi nghiêm trọng thì luôn được phép, vì đó là quyết định an toàn chứ không phải tuyên bố thắng.

### 2. Nhiều metric, nhiều biến thể

Mỗi kiểm định có 5% khả năng báo động giả. Với 10 metric độc lập, xác suất có ít nhất một metric "có ý nghĩa" dù không có gì thay đổi là \(1 - 0.95^{10} \approx 40\%\). Với 20 metric là 64%. Chia nhỏ theo thiết bị, quốc gia hay thêm biến thể cũng là tăng số kiểm định.

- **Bonferroni:** với \(m\) kiểm định, dùng ngưỡng \(\alpha / m\). Kiểm soát xác suất có **bất kỳ** báo động giả nào. Đơn giản nhưng khắt khe.
- **Benjamini–Hochberg (BH):** kiểm soát **tỷ lệ phát hiện sai** (false discovery rate) trong số các kết quả được tuyên bố. Xếp p-value tăng dần, tìm \(k\) lớn nhất sao cho \(p_{(k)} \le k\alpha / m\), rồi bác bỏ \(k\) giả thuyết đầu.

Ví dụ 8 metric phụ có p-value 0,001; 0,008; 0,012; 0,030; 0,041; 0,20; 0,47; 0,81. Không điều chỉnh thì 5 metric "có ý nghĩa". Bonferroni (ngưỡng 0,00625) giữ lại 1. Với BH, ba p-value đầu nằm dưới ngưỡng 0,00625; 0,0125; 0,01875, còn p-value thứ tư (0,030) vượt ngưỡng 0,025, nên BH giữ lại 3.

```
import numpy as np

p = np.array([0.001, 0.008, 0.012, 0.030, 0.041, 0.20, 0.47, 0.81])
m, alpha = len(p), 0.05

bonferroni = p <= alpha / m
order = np.argsort(p)
passed = p[order] <= alpha * np.arange(1, m + 1) / m
k = passed.nonzero()[0].max() + 1 if passed.any() else 0
bh = np.zeros(m, bool)
bh[order[:k]] = True
print("Bonferroni:", bonferroni.sum(), "| BH:", bh.sum())
```

```
Bonferroni: 1 | BH: 3
```

Cách đơn giản nhất vẫn là chốt trước **một** metric chính. Metric phụ dùng để hiểu thêm, không dùng để tuyên bố thắng.

### 3. Sample ratio mismatch (SRM)

Thiết kế 50/50, nhưng nhóm A có 50.600 người, nhóm B có 49.400. Lệch 50,6% so với 49,4% trông vô hại, nhưng kiểm định chi-square nói khác:

$$
\chi^2 = \frac{(50600 - 50000)^2}{50000} + \frac{(49400 - 50000)^2}{50000} = 14.4, \qquad p \approx 0.00015
$$

Có cơ chế nào đó làm mất người dùng ở một nhóm, ví dụ trang mới tải chậm nên người mạng yếu thoát trước khi được ghi log. Những người bị mất thường không ngẫu nhiên, nên khi có SRM thì **không được tin kết quả**, dù metric chính đẹp đến đâu. Với số liệu ở phần IV, \(\chi^2 = 0.28\), \(p = 0.60\): không có SRM. Kiểm tra này nên chạy tự động, trước khi nhìn bất kỳ metric nào.

### 4. Novelty effect

Người dùng quen có thể bấm vào trang mới chỉ vì nó lạ. Giả sử mức tăng là +1,1 điểm ở tuần 1, +0,6 ở tuần 2, rồi ổn định quanh +0,4. Chạy một tuần sẽ ước lượng gần gấp ba hiệu ứng lâu dài. Cách phát hiện: vẽ hiệu ứng theo tuần và so sánh **người dùng mới** (không có thói quen cũ) với người dùng cũ. Nếu hiệu ứng giảm dần, hãy chạy lâu hơn hoặc giữ một nhóm holdout.

### 5. Network effect và interference

Mọi phân tích ở trên giả định kết quả của một người không phụ thuộc vào nhóm của người khác (giả định SUTVA). Giả định này bị vi phạm khi người dùng tương tác: tính năng chia sẻ mới ở nhóm B gửi thêm nội dung cho bạn bè ở nhóm A, hay giảm giá cho nhóm B làm họ mua hết hàng tồn của nhóm A. Cách xử lý là chia ngẫu nhiên theo **cụm** (theo thành phố, cộng đồng, hoặc khung thời gian xen kẽ), với cái giá là ít đơn vị độc lập hơn nên power thấp hơn.

---

## VI. Kiểm định tương đương và non-inferiority

### 1. Khi mục tiêu là "không tệ hơn"

Các phần trên đều tìm cách chứng minh phiên bản mới tốt hơn. Đôi khi mục tiêu lại khác. Giả sử đội kỹ thuật viết lại trang thanh toán trên hệ thống nhẹ hơn, giảm 30% chi phí máy chủ. Câu hỏi là chuyển đổi có **giữ nguyên** không. Phần 1 đã nhấn mạnh "không có ý nghĩa thống kê" không có nghĩa là "bằng nhau". Muốn chứng minh tương đương, ta **đảo giả thuyết**: \(H_0\) là "khác nhau đáng kể", và dữ liệu phải đủ mạnh để bác bỏ nó. Trước hết, chốt một **biên tương đương** Δ: khác biệt nhỏ hơn Δ không quan trọng về mặt thực tế. Ở đây Δ = 0,3 điểm phần trăm.

### 2. TOST: hai kiểm định một phía

Với \(\delta = p_B - p_A\), TOST kiểm định hai giả thuyết không:

$$
H_{01}: \delta \le -\Delta \qquad \text{and} \qquad H_{02}: \delta \ge +\Delta
$$

Bác bỏ **cả hai** ở mức α thì kết luận \(-\Delta < \delta < \Delta\). Điều này tương đương với quy tắc trực quan: **khoảng tin cậy 90% nằm trọn trong \((-\Delta, +\Delta)\)**. Dùng 90% vì mỗi phía chỉ "tiêu" 5%.

**Ví dụ.** 100.000 người mỗi nhóm: trang cũ 10.000 đơn (10,00%), trang mới 9.950 đơn (9,95%).

- \(\hat{\delta} = -0.0005\) (−0,05 điểm), \(SE = 0.00134\).
- Phía dưới: \(z_1 = (-0.0005 + 0.003)/0.00134 = 1.87\), p-value 0,031.
- Phía trên: \(z_2 = (-0.0005 - 0.003)/0.00134 = -2.61\), p-value 0,0045.
- p-value TOST là giá trị lớn hơn, 0,031 < 0,05: **tương đương**. Khoảng tin cậy 90% là **−0,27 đến +0,17 điểm**, nằm trọn trong ±0,3.

```
import numpy as np
from statistics import NormalDist
N = NormalDist()

n, xa, xb, margin = 100_000, 10_000, 9_950, 0.003
pa, pb = xa / n, xb / n
diff = pb - pa
se = np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)

p_lower = 1 - N.cdf((diff + margin) / se)   # H0: diff <= -margin
p_upper = N.cdf((diff - margin) / se)       # H0: diff >= +margin
lo, hi = diff - 1.645 * se, diff + 1.645 * se
print(f"diff = {diff:.2%}, 90% CI = [{lo:.2%}, {hi:.2%}]")
print(f"p_lower = {p_lower:.3f}, p_upper = {p_upper:.4f}, TOST p = {max(p_lower, p_upper):.3f}")
```

```
diff = -0.05%, 90% CI = [-0.27%, 0.17%]
p_lower = 0.031, p_upper = 0.0045, TOST p = 0.031
```

Kiểm định khác biệt thông thường trên cùng dữ liệu cho \(p = 0.71\), tức chỉ nói được "không thấy khác biệt". TOST biến điều đó thành kết luận có kiểm soát lỗi: "khác biệt, nếu có, nhỏ hơn 0,3 điểm". Để ý cỡ mẫu ở đây lớn hơn phần IV: biên hẹp đòi hỏi khoảng tin cậy hẹp.

![Năm trường hợp khoảng tin cậy so với biên tương đương](assets/img/posts/a-b-testing/tost-ci.svg "Hình 3. Đọc kết quả bằng khoảng tin cậy 90% và biên ±Δ. A: tương đương. B: khác 0 nhưng vẫn tương đương. C: chưa kết luận được. D: giảm có ý nghĩa và không tương đương. E: khác biệt vượt biên.")

Trường hợp B có ý nghĩa thống kê nhưng vẫn tương đương, vì khác biệt quá nhỏ để quan trọng. Trường hợp C không có ý nghĩa thống kê nhưng **cũng không** tương đương: dữ liệu chưa đủ để nói gì.

### 3. Non-inferiority

Với trang rẻ hơn, ta không phiền nếu nó tốt hơn, chỉ cần nó **không tệ hơn quá Δ**. Kiểm định **non-inferiority** chỉ kiểm định \(H_{01}\), tức yêu cầu đầu dưới của khoảng tin cậy 90% lớn hơn \(-\Delta\). Ở ví dụ trên, −0,27 > −0,3 nên đạt.

### 4. Liên hệ nghiên cứu: biên ±0,03 AUROC

Trong nghiên cứu mô hình dự đoán tử vong sepsis, mình dùng đúng logic này để hỏi "mô hình có ổn định theo thời gian không?". Biên tương đương chốt trước là ±0,03 AUROC, khoảng tin cậy 90% tính bằng bootstrap theo bệnh nhân. Ở giai đoạn 2017–19, AUROC của LightGBM giảm 0,026. Khoảng tin cậy 95% chứa 0, nên kiểm định khác biệt sẽ nói "không giảm". Nhưng khoảng 90% là −0,050 đến −0,004: vượt biên −0,03 và nằm hoàn toàn dưới 0. Đó là trường hợp D trong Hình 3.

*Xem thêm:* TOST áp dụng cho một nghiên cứu thật, trong bài [Mô hình dự đoán tử vong sepsis suy giảm ra sao sau 12 năm? Kiểm định theo thời gian trên MIMIC-IV](#post-mo-hinh-suy-giam)

---

## VII. Từ tương quan đến nhân quả

Mọi ví dụ ở trên đều có chia ngẫu nhiên. Khi không có nó, một tương quan rất dễ bị đọc nhầm thành quan hệ nhân quả.

### 1. Confounding

Người dùng tính năng "lưu giỏ hàng" có tỷ lệ mua cao gấp đôi người không dùng. Tính năng này có làm tăng mua sắm không? Chưa chắc: người **đã có ý định mua** vừa hay lưu giỏ, vừa hay mua. Ý định mua là một **biến gây nhiễu** (confounder): nó ảnh hưởng tới cả "nguyên nhân" lẫn "kết quả", tạo ra tương quan mà không cần quan hệ nhân quả.

### 2. Simpson's paradox

Một công ty ra mắt giao diện thanh toán mới **không qua A/B test**: ứng dụng di động cập nhật trước, desktop cập nhật sau. Một tháng sau:

| Thiết bị | Giao diện cũ | Giao diện mới | Chênh lệch |
| --- | --- | --- | --- |
| Desktop | 1.200 / 8.000 = 15,0% | 320 / 2.000 = 16,0% | +1,0 điểm |
| Mobile | 100 / 2.000 = 5,0% | 480 / 8.000 = 6,0% | +1,0 điểm |
| **Tổng** | 1.300 / 10.000 = 13,0% | 800 / 10.000 = 8,0% | **−5,0 điểm** |

Giao diện mới tốt hơn 1 điểm trên **cả** desktop **lẫn** mobile, nhưng gộp lại thì tệ hơn 5 điểm. Đây là **Simpson's paradox**.

![Simpson's paradox: giao diện mới thắng ở từng thiết bị nhưng thua ở tổng](assets/img/posts/a-b-testing/simpson.svg "Hình 4. Giao diện mới tốt hơn 1 điểm trên cả desktop và mobile, nhưng thua 5 điểm khi gộp, vì 80% người dùng giao diện mới là người dùng mobile.")

Lời giải nằm ở **cơ cấu**: 80% người thấy giao diện mới dùng mobile (tỷ lệ mua thấp), còn 80% người thấy giao diện cũ dùng desktop (tỷ lệ mua cao). Con số tổng chủ yếu so sánh người dùng mobile với người dùng desktop. Thiết bị là confounder: nó quyết định ai thấy giao diện nào, và cũng ảnh hưởng trực tiếp tới khả năng mua. Hiện tượng này cũng chính là **case-mix shift** khi đánh giá mô hình.

*Xem thêm:* case-mix shift khi giám sát mô hình, trong bài [Nhận biết dữ liệu thay đổi: Domain Classifier, PSI và Case-mix shift](#post-thay-doi-mo-hinh)

Nhưng đừng rút ra bài học "luôn tin số liệu chia nhóm". Nên điều chỉnh theo confounder, nhưng không nên điều chỉnh theo biến nằm **trên đường đi** của hiệu ứng. Nếu giao diện mới làm người dùng xem nhiều sản phẩm hơn và nhờ đó mua nhiều hơn, chia theo "số sản phẩm đã xem" sẽ xóa mất chính hiệu ứng ta muốn đo.

### 3. Vì sao ngẫu nhiên hóa loại bỏ confounding

Hãy vẽ cấu trúc nhân quả thành một **DAG** (directed acyclic graph): mỗi biến là một nút, mũi tên từ X sang Y nghĩa là X ảnh hưởng trực tiếp tới Y. Ví dụ trên có ba mũi tên: Thiết bị → Giao diện, Thiết bị → Chuyển đổi, và Giao diện → Chuyển đổi. Tương quan giữa giao diện và chuyển đổi đi qua hai con đường: con đường nhân quả, và con đường **cửa sau** (back-door) Giao diện ← Thiết bị → Chuyển đổi. Số liệu tổng trộn cả hai.

Khi chia ngẫu nhiên, **đồng xu** quyết định giao diện. Không biến nào khác, đo được hay không, còn mũi tên đi vào Giao diện. Con đường cửa sau bị cắt, chỉ còn con đường nhân quả. Đây là sức mạnh thật của A/B test: nó loại bỏ cả những confounder ta **không biết** tới, như ý định mua.

![Đồ thị nhân quả: triển khai không ngẫu nhiên và A/B test](assets/img/posts/a-b-testing/confounding-dag.svg "Hình 5. Trái: thiết bị quyết định ai thấy giao diện mới và cũng ảnh hưởng tới chuyển đổi, tạo con đường cửa sau. Phải: đồng xu quyết định giao diện, mũi tên từ thiết bị vào giao diện biến mất.")

### 4. Khi không thể ngẫu nhiên hóa: phân tầng

Đôi khi không chạy được A/B test: tính năng đã triển khai, thay đổi giá phải áp dụng đồng loạt, hoặc chia ngẫu nhiên là phi đạo đức. Cách đơn giản nhất là **phân tầng**: so sánh trong từng tầng của confounder, rồi lấy trung bình theo một cơ cấu chung. Trong ví dụ Simpson, mỗi thiết bị chiếm 50% tổng số 20.000 người:

$$
\text{Old} = 0.5 \times 15\% + 0.5 \times 5\% = 10\%, \qquad \text{New} = 0.5 \times 16\% + 0.5 \times 6\% = 11\%
$$

Hiệu ứng sau điều chỉnh là **+1,0 điểm**, đúng dấu. Khi có nhiều confounder, ta dùng hồi quy có biến kiểm soát hoặc propensity score. Nhưng mọi cách điều chỉnh đều dựa trên hai giả định:

- **Không có confounder chưa đo.** Nếu ý định mua ảnh hưởng tới cả hai mà không đo được, điều chỉnh theo thiết bị là chưa đủ.
- **Có chồng lấn** (overlap): mỗi tầng phải có người ở cả hai nhóm. Nếu mọi người dùng mobile đều thấy giao diện mới, không có gì để so sánh trong tầng đó.

### 5. Difference-in-differences

Từ tháng 3, thành phố A áp dụng miễn phí vận chuyển, thành phố B thì không:

| Thành phố | Tháng 2 | Tháng 3 | Thay đổi |
| --- | --- | --- | --- |
| A (miễn phí vận chuyển) | 8,0% | 9,5% | +1,5 điểm |
| B (không đổi) | 7,0% | 7,8% | +0,8 điểm |

So sánh trước–sau ở A (+1,5) gộp cả xu hướng chung, ví dụ đợt khuyến mãi toàn quốc tháng 3. So sánh A với B trong tháng 3 (+1,7) gộp cả khác biệt sẵn có giữa hai thành phố. **Difference-in-differences** (DiD) trừ hai lần:

$$
\text{DiD} = (9.5 - 8.0) - (7.8 - 7.0) = 1.5 - 0.8 = 0.7 \text{ pp}
$$

Lần trừ thứ nhất loại khác biệt cố định giữa hai thành phố, lần thứ hai loại xu hướng chung theo thời gian. Ước lượng hiệu ứng là **+0,7 điểm**. Giả định cốt lõi là **xu hướng song song**: nếu không có chính sách, A sẽ thay đổi giống B. Không kiểm chứng trực tiếp được, nhưng có thể kiểm tra gián tiếp bằng cách vẽ hai đường trong nhiều tháng **trước** chính sách. Ngoài ra, không được có sự kiện nào khác chỉ xảy ra ở A đúng tháng 3.

---

## VIII. Tổng kết và câu hỏi phỏng vấn

### 1. Câu hỏi phỏng vấn thường gặp

1. **Tính cỡ mẫu A/B test thế nào?** Gợi ý: cần α, power, MDE và phương sai. Cỡ mẫu tỷ lệ với \(1/\text{MDE}^2\).
2. **Vì sao chia theo user thay vì session?** Gợi ý: trải nghiệm nhất quán, các session của một người không độc lập, đơn vị chia phải khớp metric.
3. **Ngày thứ 3 của thử nghiệm 14 ngày, p = 0,03. Có dừng không?** Gợi ý: không. Nhìn nhiều lần làm tăng lỗi loại I; muốn dừng sớm phải dùng kiểm định tuần tự thiết kế từ trước.
4. **Theo dõi 20 metric, 1 metric có ý nghĩa. Kết luận gì?** Gợi ý: xác suất có ít nhất một dương tính giả là 64%. Điều chỉnh Bonferroni hoặc BH, ưu tiên metric chính.
5. **Kết quả không có ý nghĩa thống kê. Hai phiên bản có như nhau không?** Gợi ý: chưa chắc. Kiểm tra power, xem khoảng tin cậy, dùng TOST nếu muốn chứng minh tương đương.
6. **Không chạy được A/B test, ước lượng hiệu ứng thế nào?** Gợi ý: phân tầng, hồi quy, propensity score, DiD, kèm giả định: không có confounder chưa đo, overlap, xu hướng song song.

### 2. Tóm tắt

| Bước | Câu hỏi | Lỗi thường gặp |
| --- | --- | --- |
| Thiết kế | Metric chính, guardrail, đơn vị chia | Chọn metric sau khi xem dữ liệu |
| Cỡ mẫu | MDE nào đáng triển khai? | Thử nghiệm thiếu power |
| Kiểm tra | A/A test, SRM | Bỏ qua lệch tỷ lệ chia nhóm |
| Phân tích | Khác bao nhiêu? | Chỉ báo cáo p-value |
| Diễn giải | Hiệu ứng có bền không? | Peeking, đa kiểm định, novelty |
| Tương đương | Có "không tệ hơn" không? | Coi "không có ý nghĩa" là "bằng nhau" |
| Nhân quả | Có confounder không? | Nhầm tương quan với nhân quả |

A/B test trả lời câu hỏi nhân quả nhờ một ý tưởng đơn giản: để đồng xu quyết định. Nhưng đồng xu chỉ giải quyết confounding; cỡ mẫu, số lần nhìn, số metric và cách đọc khoảng tin cậy vẫn là việc của người phân tích.

<!-- EN -->

## I. A new checkout page lifts conversion from 10% to 10.5%: should we ship it?

The product team redesigned the checkout page and ran a one-week test: 5,000 users saw the old page and 5,000 saw the new one.

| Group | Users | Orders | Conversion rate |
| --- | --- | --- | --- |
| A (old page) | 5,000 | 500 | 10.0% |
| B (new page) | 5,000 | 525 | 10.5% |

The new page is 0.5 percentage points higher, a 5% relative lift. For a large e-commerce site, that is a lot of money. Should we ship it?

A two-proportion z-test gives \(p \approx 0.41\), and the 95% confidence interval for the difference runs from −0.69 to +1.69 points. That interval includes the new page being worse. The test is too small to tell us much of anything, including whether the new page is useless: with 5,000 users per group, the chance of detecting a true 0.5-point lift is only about 13%.

This post is part 2 of [Probability and statistical inference](#post-xac-suat-va-suy-luan). Part 1 defined p-values, confidence intervals, type I/II errors and the permutation test. Here I use them to answer: how to design a test, how many users it needs, how to analyze it, which traps to avoid, and what to do when you cannot randomize.

---

## II. Designing an A/B test

An A/B test is a **randomized controlled trial**: randomly split users into a control group A and a treatment group B, show each group one version, and compare. The hardest part is the decisions you make before pressing start.

### 1. Hypothesis and primary metric

A good hypothesis says what changes, who it affects and how it is measured:

> Merging the three checkout steps into one page will increase the share of users who complete an order within 7 days of first visiting the cart.

From this we fix **one primary metric**: the number of users with at least one order divided by the number of users in the experiment. The primary metric must be chosen **before** looking at the data. If you pick the best-looking metric afterwards, the p-value loses its meaning (section V.2).

This is also where offline and online evaluation differ. A recommender with a higher AUC on the test set does not necessarily raise revenue. An A/B test measures what we actually care about.

*See also:* offline evaluation metrics, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

### 2. Guardrail metrics

A change can raise conversion and cause harm elsewhere. So we also track **guardrail metrics**: average order value, cancellation rate, page load time, error rate. They are not used to prove the new page is better, but to block a launch when there is a side effect.

### 3. Randomization unit: user or session?

For a checkout page, randomize by **user** rather than by visit (session):

- **Consistent experience.** With session-level randomization, one person may see the old page today and the new page tomorrow, and the effects of the two versions blend together.
- **Independence.** Sessions from the same person are related. The z-test treats every observation as independent, so counting one person 10 times underestimates the standard error and makes the p-value too small.
- **Matching the metric.** If the metric is per user, the randomization unit should be the user too.

A common approach is to hash the `user_id` together with the experiment name: the same person always lands in the same group.

### 4. Run full weeks

The run length is the required sample size (section III) divided by daily traffic, rounded up to full weeks because weekend shopping differs from weekdays. If you reach the sample size after 10 days, still run for 14.

### 5. A/A test

Before trusting an A/B test, run an **A/A test**: both groups see the old page. Since there is no real difference, only about 5% of A/A tests should give \(p < 0.05\), and the split should be close to 50/50. If A/A tests come out "significant" more often, the problem is in the system: a non-random split, lost logs, or a wrong standard error like the session-counting error above.

---

## III. Power and sample size

Section I showed that a test that is too small can conclude almost nothing. To know how many users you need, first pin down the four quantities below.

### 1. Four quantities that constrain each other

| Quantity | Meaning | Typical value |
| --- | --- | --- |
| α | Probability of reporting an effect when there is none | 0.05 |
| Power \(1 - \beta\) | Probability of detecting an effect equal to the MDE | 0.80 |
| MDE | Smallest effect we want to detect | Set by the business |
| Variance | How much the metric fluctuates | Estimated from past data |

The **MDE** (minimum detectable effect) is the most important quantity and the one most often skipped. It answers: "What is the smallest lift worth shipping?" If the new page is only worth it with at least a 0.5-point lift, then MDE = 0.5 points.

### 2. The sample size formula for two proportions

For a two-sided test with baseline rate \(p_1\) and \(p_2 = p_1 + \text{MDE}\), the number of users needed in **each group** is:

$$
n = \frac{\left( z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_1(1-p_1) + p_2(1-p_2)} \right)^2}{(p_2 - p_1)^2}, \qquad \bar{p} = \frac{p_1 + p_2}{2}
$$

By hand for \(p_1 = 0.10\), \(p_2 = 0.105\), α = 0.05, 80% power:

- \(z_{0.975} = 1.960\), \(z_{0.80} = 0.842\), \(\bar{p} = 0.1025\).
- Both square roots are about 0.4289, so the numerator is \((1.960 \times 0.4289 + 0.842 \times 0.4289)^2 = 1.2017^2 = 1.444\).
- Denominator: \(0.005^2 = 0.000025\).

$$
n = \frac{1.444}{0.000025} \approx 57{,}763
$$

That is **57,763 users per group**. If the checkout page sees 10,000 new users a day, we need 11.6 days, rounded up to 14 days. The denominator is \(\delta^2\), so **halving the MDE quadruples the sample size**, the same "halving the error takes four times the data" rule from part 1.

```
import math
from statistics import NormalDist

def sample_size(p1, p2, alpha=0.05, power=0.80):
    z = NormalDist().inv_cdf
    p_bar = (p1 + p2) / 2
    a = z(1 - alpha / 2) * math.sqrt(2 * p_bar * (1 - p_bar))
    b = z(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil((a + b) ** 2 / (p2 - p1) ** 2)

for p2 in [0.105, 0.11, 0.12]:
    print(f"10% -> {p2:.1%}: n = {sample_size(0.10, p2):,} per group")
```

```
10% -> 10.5%: n = 57,763 per group
10% -> 11.0%: n = 14,751 per group
10% -> 12.0%: n = 3,841 per group
```

### 3. Checking by simulation

The formula relies on a normal approximation. To check it, assume the new page truly lifts conversion from 10% to 10.5%, run 4,000 simulated experiments at each sample size, and count the share with \(p < 0.05\). That share is the power.

```
import numpy as np
rng = np.random.default_rng(3)

def simulated_power(n, p_a=0.10, p_b=0.105, sims=4_000):
    xa = rng.binomial(n, p_a, sims)            # orders in group A
    xb = rng.binomial(n, p_b, sims)            # orders in group B
    pool = (xa + xb) / (2 * n)
    z = (xb - xa) / n / np.sqrt(pool * (1 - pool) * 2 / n)
    return (np.abs(z) > 1.96).mean()

for n in [5_000, 20_000, 40_000, 57_763, 80_000]:
    print(f"n = {n:>6}: power = {simulated_power(n):.2f}")
```

```
n =   5000: power = 0.14
n =  20000: power = 0.38
n =  40000: power = 0.65
n =  57763: power = 0.80
n =  80000: power = 0.91
```

At 57,763 users per group, the simulation gives exactly 80%. At 5,000 users, as in section I, power is only about 13–14%: if the new page really is 0.5 points better, we would miss it six times out of seven.

![Power curves versus sample size for three MDEs](assets/img/posts/a-b-testing/power-curve.svg "Figure 1. Power versus users per group at a 10% baseline. Halving the MDE shifts the curve four times to the right. Hollow dots are simulation results and match the formula.")

An underpowered test has one more consequence: when it **does** come out significant, the estimated effect tends to be exaggerated, because only samples that happened to deviate strongly can clear the threshold. This is why many "8% lifts" from small tests vanish after launch.

### 4. Why 200 people per group in part 1 was not enough

In part 1, I compared time on page with a permutation test: true means of 60 and 70 seconds, exponential data, 200 people per group. The true difference was 10 seconds, yet many seeds gave p-values above 0.05. For an exponential distribution the standard deviation equals the mean, so:

$$
SE = \sqrt{\frac{60^2}{200} + \frac{70^2}{200}} = \sqrt{42.5} \approx 6.52 \text{ s}
$$

The true effect is only \(10 / 6.52 \approx 1.53\) standard errors, short of 1.96. Power is roughly \(P(Z > 1.96 - 1.53) \approx 0.34\), and a simulation also gives 34%. For 80% power we need:

$$
n = \frac{(1.96 + 0.84)^2 (60^2 + 70^2)}{10^2} \approx 668
$$

people per group, more than three times as many (a simulation at 668 gives about 81%). When a test comes out "not significant", the first question is: did it have enough power?

---

## IV. Analyzing the results

With the sample size from section III, suppose we run the test as designed for 14 days:

| Group | Users | Orders | Conversion rate |
| --- | --- | --- | --- |
| A (old page) | 58,120 | 5,830 | 10.03% |
| B (new page) | 57,940 | 6,140 | 10.60% |

### 1. The two-proportion z-test

Under \(H_0: p_A = p_B\), pool the two groups to estimate a common rate \(\hat{p}\):

$$
z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}
$$

Here \(z = 3.17\), two-sided p-value 0.0015. We reject \(H_0\).

### 2. Confidence intervals: absolute and relative

A p-value only says "there is a difference". The business question is "how big". The 95% confidence interval for the difference uses the unpooled standard error:

$$
(\hat{p}_B - \hat{p}_A) \pm 1.96\sqrt{\frac{\hat{p}_A(1-\hat{p}_A)}{n_A} + \frac{\hat{p}_B(1-\hat{p}_B)}{n_B}}
$$

Result: +0.57 percentage points, with a confidence interval of +0.22 to +0.92 points. As a relative lift, \(\hat{p}_B / \hat{p}_A - 1 = 5.6\%\). Dividing both ends of the absolute interval by \(\hat{p}_A\) gives roughly 2.2% to 9.1%, but this ignores the uncertainty of the denominator itself. Always say whether a number is absolute or relative: "up 5.6%" and "up 0.57 points" are the same result.

### 3. The bootstrap

The bootstrap gives a confidence interval without a formula: resample with replacement within each group, compute the difference or ratio, and repeat 10,000 times. For a 0/1 metric, resampling \(n\) users from a group with \(k\) buyers is equivalent to drawing one number from \(\text{Binomial}(n, k/n)\), so the code is fast:

```
import numpy as np
from statistics import NormalDist

na, xa = 58_120, 5_830      # A: old page
nb, xb = 57_940, 6_140      # B: new page
pa, pb = xa / na, xb / nb
diff = pb - pa

pool = (xa + xb) / (na + nb)
se0 = np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
z = diff / se0
p_value = 2 * (1 - NormalDist().cdf(abs(z)))

se = np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
lo, hi = diff - 1.96 * se, diff + 1.96 * se
print(f"A = {pa:.2%}, B = {pb:.2%}, diff = {diff:.2%}")
print(f"z = {z:.2f}, p = {p_value:.4f}, 95% CI = [{lo:.2%}, {hi:.2%}]")

rng = np.random.default_rng(7)
boot_a = rng.binomial(na, pa, 10_000) / na
boot_b = rng.binomial(nb, pb, 10_000) / nb
print("bootstrap CI, diff:", np.percentile(boot_b - boot_a, [2.5, 97.5]).round(4))
print("bootstrap CI, lift:", np.percentile(boot_b / boot_a - 1, [2.5, 97.5]).round(3))
```

```
A = 10.03%, B = 10.60%, diff = 0.57%
z = 3.17, p = 0.0015, 95% CI = [0.22%, 0.92%]
bootstrap CI, diff: [0.0021 0.0092]
bootstrap CI, lift: [0.021 0.093]
```

The bootstrap interval for the difference almost matches the formula. The interval for the relative lift is 2.1% to 9.3%, slightly wider because it includes the uncertainty of the denominator. For metrics like revenue per user (right-skewed, many zeros), you must resample individual users; the binomial shortcut does not apply.

### 4. Should we ship it?

The difference is statistically significant, and the point estimate of 0.57 is above the 0.5 MDE. But the lower end of the interval is only 0.22: the data are still consistent with a lift below the MDE. If the new page is already built and the guardrails did not get worse, shipping is reasonable because it almost certainly does no harm. If the launch is expensive and only pays off above 0.5 points, we cannot be sure of that yet. Report the confidence interval and compare it with the threshold of practical significance; do not just report "p < 0.05".

---

## V. Common traps

The numbers in section IV are only trustworthy if the test is run and read correctly, and five traps often break that.

### 1. Peeking: checking the result every day

The test is designed for 14 days. On day 4, someone sees \(p = 0.03\) on the dashboard and proposes stopping early. This is one of the most common mistakes.

α = 0.05 only holds when you test **exactly once** at a sample size fixed in advance. The p-value drifts up and down while the test runs. If you look many times and stop as soon as \(p < 0.05\), it only has to touch the threshold once by luck for you to stop. Simulate an **A/A test** with 20,000 users per group and several evenly spaced looks:

```
import numpy as np
rng = np.random.default_rng(1)
p, n_total, sims = 0.10, 20_000, 20_000     # A/A test: no true difference

def false_positive_rate(looks):
    step = n_total // looks
    xa = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    xb = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    n = step * np.arange(1, looks + 1)
    pool = (xa + xb) / (2 * n)
    z = (xb - xa) / n / np.sqrt(pool * (1 - pool) * 2 / n)
    return (np.abs(z) > 1.96).any(axis=1).mean()   # stop at the first "significant" look

for looks in [1, 2, 5, 10, 20, 50, 100]:
    print(f"{looks:>3} looks: {false_positive_rate(looks):.1%}")
```

```
  1 looks: 5.1%
  2 looks: 8.2%
  5 looks: 13.8%
 10 looks: 19.3%
 20 looks: 24.6%
 50 looks: 31.7%
100 looks: 37.4%
```

![False positive rate rising with the number of looks](assets/img/posts/a-b-testing/peeking.svg "Figure 2. An A/A test with no real difference. One look gives the expected 5%; with 20 looks, almost a quarter of tests declare a winner.")

Looking every day for 14 days (14 looks) pushes the false positive rate to about 22%. The fix: fix the sample size and analyze once. If you need to stop early, use **sequential testing** designed for repeated looks, for example O'Brien–Fleming-style alpha spending: very strict thresholds at the early looks that relax toward the end, so the overall type I error stays at 5%. Stopping early because a guardrail gets seriously worse is always allowed, because that is a safety decision, not a claim of victory.

### 2. Many metrics, many variants

Each test has a 5% chance of a false alarm. With 10 independent metrics, the probability that at least one is "significant" when nothing changed is \(1 - 0.95^{10} \approx 40\%\). With 20 metrics it is 64%. Slicing by device or country, or adding variants, also adds tests.

- **Bonferroni:** with \(m\) tests, use the threshold \(\alpha / m\). It controls the probability of **any** false alarm. Simple but strict.
- **Benjamini–Hochberg (BH):** controls the **false discovery rate** among the results declared significant. Sort the p-values in increasing order, find the largest \(k\) with \(p_{(k)} \le k\alpha / m\), and reject the first \(k\) hypotheses.

Example: 8 secondary metrics with p-values 0.001, 0.008, 0.012, 0.030, 0.041, 0.20, 0.47, 0.81. Without correction, 5 metrics are "significant". Bonferroni (threshold 0.00625) keeps 1. With BH, the first three p-values are below their thresholds 0.00625, 0.0125 and 0.01875, while the fourth (0.030) exceeds 0.025, so BH keeps 3.

```
import numpy as np

p = np.array([0.001, 0.008, 0.012, 0.030, 0.041, 0.20, 0.47, 0.81])
m, alpha = len(p), 0.05

bonferroni = p <= alpha / m
order = np.argsort(p)
passed = p[order] <= alpha * np.arange(1, m + 1) / m
k = passed.nonzero()[0].max() + 1 if passed.any() else 0
bh = np.zeros(m, bool)
bh[order[:k]] = True
print("Bonferroni:", bonferroni.sum(), "| BH:", bh.sum())
```

```
Bonferroni: 1 | BH: 3
```

The simplest fix is still to fix **one** primary metric in advance. Secondary metrics help you understand the result, not declare a winner.

### 3. Sample ratio mismatch (SRM)

The design is 50/50, but group A has 50,600 users and group B 49,400. A 50.6% versus 49.4% split looks harmless, but a chi-square test says otherwise:

$$
\chi^2 = \frac{(50600 - 50000)^2}{50000} + \frac{(49400 - 50000)^2}{50000} = 14.4, \qquad p \approx 0.00015
$$

Something is dropping users from one group, for example the new page loads slowly so users on weak connections leave before being logged. The lost users are usually not random, so with an SRM you **must not trust the result**, however good the primary metric looks. For the numbers in section IV, \(\chi^2 = 0.28\), \(p = 0.60\): no SRM. This check should run automatically, before looking at any metric.

### 4. Novelty effect

Regular users may click on the new page just because it is new. Suppose the lift is +1.1 points in week 1, +0.6 in week 2, then settles around +0.4. A one-week test would estimate almost three times the long-term effect. To spot it, plot the effect by week and compare **new users** (who have no old habits) with returning users. If the effect fades, run longer or keep a holdout group.

### 5. Network effects and interference

Everything above assumes that one person's outcome does not depend on other people's groups (the SUTVA assumption). It breaks when users interact: a new sharing feature in group B sends more content to friends in group A, or a discount for group B makes them buy up the stock that group A would have bought. The fix is to randomize by **cluster** (by city, community, or alternating time windows), at the price of fewer independent units and therefore lower power.

---

## VI. Equivalence and non-inferiority testing

### 1. When the goal is "not worse"

The sections above all try to show that the new version is better. Sometimes the goal is different. Suppose the engineering team rewrites the checkout page on a lighter system that cuts server costs by 30%. The question is whether conversion **stays the same**. Part 1 stressed that "not statistically significant" does not mean "equal". To show equivalence, we **flip the hypotheses**: \(H_0\) becomes "meaningfully different", and the data must be strong enough to reject it. First, fix an **equivalence margin** Δ: differences smaller than Δ do not matter in practice. Here Δ = 0.3 percentage points.

### 2. TOST: two one-sided tests

With \(\delta = p_B - p_A\), TOST tests two null hypotheses:

$$
H_{01}: \delta \le -\Delta \qquad \text{and} \qquad H_{02}: \delta \ge +\Delta
$$

Rejecting **both** at level α lets us conclude \(-\Delta < \delta < \Delta\). This is equivalent to an intuitive rule: **the 90% confidence interval lies entirely inside \((-\Delta, +\Delta)\)**. We use 90% because each side only "spends" 5%.

**Example.** 100,000 users per group: the old page gets 10,000 orders (10.00%), the new page 9,950 orders (9.95%).

- \(\hat{\delta} = -0.0005\) (−0.05 points), \(SE = 0.00134\).
- Lower side: \(z_1 = (-0.0005 + 0.003)/0.00134 = 1.87\), p-value 0.031.
- Upper side: \(z_2 = (-0.0005 - 0.003)/0.00134 = -2.61\), p-value 0.0045.
- The TOST p-value is the larger one, 0.031 < 0.05: **equivalent**. The 90% confidence interval is **−0.27 to +0.17 points**, entirely inside ±0.3.

```
import numpy as np
from statistics import NormalDist
N = NormalDist()

n, xa, xb, margin = 100_000, 10_000, 9_950, 0.003
pa, pb = xa / n, xb / n
diff = pb - pa
se = np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)

p_lower = 1 - N.cdf((diff + margin) / se)   # H0: diff <= -margin
p_upper = N.cdf((diff - margin) / se)       # H0: diff >= +margin
lo, hi = diff - 1.645 * se, diff + 1.645 * se
print(f"diff = {diff:.2%}, 90% CI = [{lo:.2%}, {hi:.2%}]")
print(f"p_lower = {p_lower:.3f}, p_upper = {p_upper:.4f}, TOST p = {max(p_lower, p_upper):.3f}")
```

```
diff = -0.05%, 90% CI = [-0.27%, 0.17%]
p_lower = 0.031, p_upper = 0.0045, TOST p = 0.031
```

A standard difference test on the same data gives \(p = 0.71\), which only says "no difference was seen". TOST turns that into a conclusion with controlled error: "the difference, if any, is smaller than 0.3 points". Note that the sample size here is larger than in section IV: a narrow margin needs a narrow confidence interval.

![Five confidence intervals compared with an equivalence margin](assets/img/posts/a-b-testing/tost-ci.svg "Figure 3. Reading results with a 90% confidence interval and a ±Δ margin. A: equivalent. B: different from 0 yet equivalent. C: inconclusive. D: a significant drop, not equivalent. E: a difference beyond the margin.")

Case B is statistically significant yet equivalent, because the difference is too small to matter. Case C is not statistically significant but is **not** equivalent either: the data are not enough to say anything.

### 3. Non-inferiority

For the cheaper page, we do not mind if it is better; we only need it to be **no worse than Δ**. A **non-inferiority** test only tests \(H_{01}\), which means requiring the lower end of the 90% confidence interval to be above \(-\Delta\). In the example above, −0.27 > −0.3, so it passes.

### 4. A research example: a ±0.03 AUROC margin

In my study of sepsis mortality prediction models, I used exactly this logic to ask "is the model stable over time?". The equivalence margin was fixed in advance at ±0.03 AUROC, and the 90% confidence interval came from a patient-level bootstrap. In 2017–19, LightGBM's AUROC dropped by 0.026. The 95% confidence interval contained 0, so a difference test would say "no drop". But the 90% interval was −0.050 to −0.004: it crossed the −0.03 margin and lay entirely below 0. That is case D in Figure 3.

*See also:* TOST applied to a real study, in [How sepsis mortality models drift over 12 years: a temporal validation on MIMIC-IV](#post-mo-hinh-suy-giam)

---

## VII. From correlation to causation

Every example so far had random assignment. Without it, a correlation is easy to misread as a causal effect.

### 1. Confounding

Users of the "save cart" feature buy at twice the rate of users who do not. Does the feature increase purchases? Not necessarily: people who **already intend to buy** are both more likely to save their cart and more likely to buy. Purchase intent is a **confounder**: it affects both the "cause" and the "outcome", creating a correlation without any causal link.

### 2. Simpson's paradox

A company launches a new checkout design **without an A/B test**: the mobile app is updated first, desktop later. A month later:

| Device | Old design | New design | Difference |
| --- | --- | --- | --- |
| Desktop | 1,200 / 8,000 = 15.0% | 320 / 2,000 = 16.0% | +1.0 pt |
| Mobile | 100 / 2,000 = 5.0% | 480 / 8,000 = 6.0% | +1.0 pt |
| **Total** | 1,300 / 10,000 = 13.0% | 800 / 10,000 = 8.0% | **−5.0 pts** |

The new design is 1 point better on **both** desktop **and** mobile, yet 5 points worse when pooled. This is **Simpson's paradox**.

![Simpson's paradox: the new design wins on each device but loses overall](assets/img/posts/a-b-testing/simpson.svg "Figure 4. The new design is 1 point better on both desktop and mobile, but 5 points worse when pooled, because 80% of the users who saw the new design were on mobile.")

The answer lies in the **mix**: 80% of the people who saw the new design used mobile (low purchase rate), while 80% of those who saw the old design used desktop (high purchase rate). The pooled number mostly compares mobile users with desktop users. Device is the confounder: it decides who sees which design, and it also directly affects the chance of buying. The same thing is called **case-mix shift** in model evaluation.

*See also:* case-mix shift when monitoring models, in [Detecting data shift: domain classifiers, PSI and case-mix shift](#post-thay-doi-mo-hinh)

But do not take away "always trust the segmented numbers". You should adjust for a confounder, but not for a variable that lies **on the path** of the effect. If the new design makes users view more products and therefore buy more, splitting by "number of products viewed" would erase the very effect we want to measure.

### 3. Why randomization removes confounding

Draw the causal structure as a **DAG** (directed acyclic graph): each variable is a node, and an arrow from X to Y means X directly affects Y. The example above has three arrows: Device → Design, Device → Conversion, and Design → Conversion. The correlation between design and conversion flows through two paths: the causal path, and the **back-door** path Design ← Device → Conversion. The pooled numbers mix both.

With randomization, a **coin** decides the design. No other variable, measured or not, has an arrow into Design anymore. The back-door path is cut, and only the causal path remains. This is the real strength of an A/B test: it also removes confounders we **do not know about**, like purchase intent.

![Causal graphs: non-random rollout versus an A/B test](assets/img/posts/a-b-testing/confounding-dag.svg "Figure 5. Left: device decides who sees the new design and also affects conversion, creating a back-door path. Right: a coin flip decides the design, and the arrow from device into design disappears.")

### 4. When you cannot randomize: stratification

Sometimes an A/B test is not possible: the feature is already live, a price change must apply to everyone, or randomizing would be unethical. The simplest approach is **stratification**: compare within each level of the confounder, then average using a common mix. In the Simpson example, each device makes up 50% of the 20,000 users:

$$
\text{Old} = 0.5 \times 15\% + 0.5 \times 5\% = 10\%, \qquad \text{New} = 0.5 \times 16\% + 0.5 \times 6\% = 11\%
$$

The adjusted effect is **+1.0 point**, with the right sign. With many confounders, we use regression with control variables or propensity scores. But every adjustment method rests on two assumptions:

- **No unmeasured confounding.** If purchase intent affects both and cannot be measured, adjusting for device is not enough.
- **Overlap:** every stratum must contain people from both groups. If every mobile user saw the new design, there is nothing to compare within that stratum.

### 5. Difference-in-differences

From March, city A offers free shipping while city B does not:

| City | February | March | Change |
| --- | --- | --- | --- |
| A (free shipping) | 8.0% | 9.5% | +1.5 pts |
| B (no change) | 7.0% | 7.8% | +0.8 pts |

The before–after comparison in A (+1.5) includes the common trend, for example a nationwide sale in March. Comparing A with B in March (+1.7) includes the existing gap between the cities. **Difference-in-differences** (DiD) subtracts twice:

$$
\text{DiD} = (9.5 - 8.0) - (7.8 - 7.0) = 1.5 - 0.8 = 0.7 \text{ pp}
$$

The first subtraction removes the fixed gap between the cities, the second removes the common trend over time. The estimated effect is **+0.7 points**. The key assumption is **parallel trends**: without the policy, A would have changed the same way as B. It cannot be verified directly, but it can be checked indirectly by plotting both lines over several months **before** the policy. Also, no other event may happen only in A in March.

---

## VIII. Summary and interview questions

### 1. Common interview questions

1. **How do you compute the sample size for an A/B test?** Hint: you need α, power, the MDE and the variance. Sample size scales with \(1/\text{MDE}^2\).
2. **Why randomize by user rather than by session?** Hint: a consistent experience, sessions from one person are not independent, and the unit must match the metric.
3. **On day 3 of a 14-day test, p = 0.03. Do you stop?** Hint: no. Repeated looks inflate the type I error; stopping early requires a sequential test designed in advance.
4. **You track 20 metrics and 1 is significant. What do you conclude?** Hint: the chance of at least one false positive is 64%. Apply Bonferroni or BH, and prioritize the primary metric.
5. **The result is not statistically significant. Are the two versions the same?** Hint: not necessarily. Check the power, look at the confidence interval, and use TOST to show equivalence.
6. **You cannot run an A/B test. How do you estimate the effect?** Hint: stratification, regression, propensity scores, DiD, with their assumptions: no unmeasured confounding, overlap, parallel trends.

### 2. Summary

| Step | Question | Common mistake |
| --- | --- | --- |
| Design | Primary metric, guardrails, randomization unit | Choosing the metric after seeing the data |
| Sample size | Which MDE is worth shipping? | Underpowered tests |
| Checks | A/A test, SRM | Ignoring an unbalanced split |
| Analysis | How big is the difference? | Reporting only the p-value |
| Interpretation | Does the effect last? | Peeking, multiple testing, novelty |
| Equivalence | Is it "no worse"? | Treating "not significant" as "equal" |
| Causality | Are there confounders? | Mistaking correlation for causation |

An A/B test answers a causal question thanks to one simple idea: let a coin decide. But the coin only solves confounding; sample size, the number of looks, the number of metrics and how you read the confidence interval are still the analyst's job.
