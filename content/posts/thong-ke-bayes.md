---
category: "found"
date: { "vi": "10/12/2026", "en": "Dec 10, 2026" }
title: { "vi": "Thống kê Bayes trong thực hành", "en": "Bayesian statistics in practice" }
description: { "vi": "Từ định lý Bayes đến cách làm việc với phân phối của tham số: Beta–Binomial, credible interval, A/B test kiểu Bayes với P(B > A) và expected loss, shrinkage cho nhiều nhóm nhỏ, grid và Metropolis–Hastings tự viết bằng numpy, rồi L2 chính là prior Gaussian.", "en": "From Bayes' rule to working with distributions over parameters: Beta–Binomial, credible intervals, Bayesian A/B tests with P(B > A) and expected loss, shrinkage for many small groups, a grid and a hand-written Metropolis–Hastings sampler in numpy, and why L2 is a Gaussian prior." }
tags: { "vi": ["Thống kê Bayes", "Xác suất thống kê", "A/B testing", "Nền tảng"], "en": ["Bayesian statistics", "Statistics", "A/B testing", "Foundations"] }
views: 2
---

## I. Cùng một kết quả xét nghiệm, bốn câu trả lời khác nhau

Bài này dành cho bạn đã biết công thức Bayes và muốn dùng nó trên dữ liệu thật. Ý chính của thống kê Bayes là coi tham số chưa biết (một tỷ lệ chuyển đổi, một hệ số hồi quy) là một phân phối, rồi cập nhật phân phối đó khi có thêm dữ liệu. Bài đi qua cách cập nhật Beta–Binomial bằng tay, credible interval, A/B test với P(B > A) và expected loss, shrinkage khi có nhiều nhóm nhỏ, lấy mẫu posterior bằng Metropolis–Hastings tự viết, và vì sao ridge regression chính là một prior Gaussian. Mình bắt đầu từ ví dụ xét nghiệm quen thuộc để thấy prior nặng ký đến đâu.

### 1. Prior quyết định nhiều hơn ta nghĩ

Ở bài [Xác suất và suy luận thống kê](#post-xac-suat-va-suy-luan), mình đã tính: với tỷ lệ mắc bệnh 1%, độ nhạy 99% và tỷ lệ dương tính giả 5%, một người dương tính chỉ có 16,7% khả năng mắc bệnh. Bài đó đã đi qua công thức Bayes, bảng đếm 10.000 người và base rate fallacy, nên ở đây mình không chứng minh lại.

Thay vào đó, hãy giữ nguyên xét nghiệm và chỉ đổi **người được xét nghiệm**: người khám định kỳ khác người đến phòng khám vì đã có triệu chứng. Bằng chứng giống nhau, chỉ có tỷ lệ nền (prior) khác:

```
def posterior(prior, sens=0.99, fpr=0.05):
    return sens * prior / (sens * prior + fpr * (1 - prior))

for prior in [0.001, 0.01, 0.10, 0.30]:
    print(f"prior = {prior:>5.1%}  ->  P(sick | +) = {posterior(prior):.1%}")
```

```text
prior =  0.1%  ->  P(sick | +) = 1.9%
prior =  1.0%  ->  P(sick | +) = 16.7%
prior = 10.0%  ->  P(sick | +) = 68.8%
prior = 30.0%  ->  P(sick | +) = 89.5%
```

Cùng một kết quả "dương tính", xác suất mắc bệnh đi từ 1,9% đến 89,5%. Đây không phải điểm yếu của Bayes: bằng chứng chỉ có nghĩa khi đặt cạnh điều ta đã biết trước đó. Thống kê Bayes viết điều đó ra thành công thức.

### 2. Tham số cũng là một phân phối

Ví dụ xét nghiệm có một ẩn số rời rạc: bệnh hoặc không bệnh. Trong Data Science, ẩn số thường là một **tham số liên tục**: tỷ lệ chuyển đổi của trang mới, tỷ lệ click của một shop, hệ số của mô hình hồi quy.

Hai trường phái nhìn tham số rất khác nhau:

| Khía cạnh | Frequentist | Bayesian |
| --- | --- | --- |
| Tham số \(\theta\) | Một hằng số cố định, chưa biết | Một biến ngẫu nhiên, mô tả mức độ ta chưa chắc chắn |
| Cái ngẫu nhiên | Dữ liệu (nếu lấy mẫu lại) | Niềm tin về \(\theta\), với dữ liệu đã quan sát |
| Kết quả | Ước lượng điểm, khoảng tin cậy, p-value | Cả một phân phối posterior |
| Câu hỏi trả lời trực tiếp | "Nếu \(H_0\) đúng, dữ liệu này hiếm đến đâu?" | "Với dữ liệu này, \(\theta\) nằm ở đâu?" |

Định lý Bayes cho tham số liên tục có cùng dạng với bài xét nghiệm, chỉ thay xác suất bằng mật độ:

$$
p(\theta \mid D) = \frac{p(D \mid \theta)\, p(\theta)}{p(D)} \propto p(D \mid \theta)\, p(\theta)
$$

Mẫu số \(p(D) = \int p(D \mid \theta)\, p(\theta)\, d\theta\) chỉ làm cho posterior có tổng bằng 1. Khó khăn tính toán của Bayes nằm ở tích phân này; phần V chỉ cách né nó.

---

## II. Beta–Binomial: trường hợp tính được bằng tay

### 1. Prior, likelihood, posterior

Có một trường hợp không cần tính tích phân đó: khi prior và likelihood có cùng dạng. Một shop online mới mở có 60 lượt truy cập và 9 đơn hàng. Tỷ lệ chuyển đổi \(\theta\) là bao nhiêu?

**Prior.** Từ dữ liệu của các shop tương tự, ta biết tỷ lệ chuyển đổi thường quanh 10%. Phân phối Beta rất hợp để mô tả một tỷ lệ vì nó sống trên đoạn \([0, 1]\):

$$
\theta \sim \text{Beta}(a_0, b_0), \qquad p(\theta) \propto \theta^{a_0 - 1}(1 - \theta)^{b_0 - 1}
$$

Chọn \(\text{Beta}(2, 18)\): trung bình \(2 / 20 = 10\%\). Có một cách đọc rất dễ nhớ: prior này "nặng" như thể ta đã thấy 20 lượt truy cập với 2 đơn hàng.

**Likelihood.** Với \(k\) đơn hàng trong \(n\) lượt truy cập độc lập:

$$
p(D \mid \theta) \propto \theta^{k}(1 - \theta)^{n - k}
$$

**Posterior.** Nhân hai biểu thức, số mũ cộng lại:

$$
p(\theta \mid D) \propto \theta^{a_0 + k - 1}(1 - \theta)^{b_0 + n - k - 1} \quad \Rightarrow \quad \theta \mid D \sim \text{Beta}(a_0 + k,\; b_0 + n - k)
$$

Prior Beta đi vào, posterior Beta đi ra. Cặp prior–likelihood có tính chất này gọi là **liên hợp** (conjugate). Cập nhật chỉ là cộng: số đơn hàng vào \(a\), số lượt không mua vào \(b\). Với shop của ta: \(\text{Beta}(2 + 9,\ 18 + 51) = \text{Beta}(11, 69)\).

Trung bình posterior là một **trung bình có trọng số** giữa prior và dữ liệu:

$$
E[\theta \mid D] = \frac{a_0 + k}{a_0 + b_0 + n} = \frac{20}{80} \cdot \underbrace{0.10}_{\text{prior}} + \frac{60}{80} \cdot \underbrace{0.15}_{k/n} = 0.1375
$$

Prior nặng 20, dữ liệu nặng 60, nên kết quả nằm gần dữ liệu hơn. Không cần scipy, numpy rút mẫu Beta trực tiếp:

```
import numpy as np

rng = np.random.default_rng(0)
a0, b0 = 2, 18            # prior: trung bình 10%, nặng bằng 20 lượt truy cập
k, n = 9, 60              # dữ liệu: 9 đơn hàng trên 60 lượt truy cập
a, b = a0 + k, b0 + n - k

draws = rng.beta(a, b, 1_000_000)
lo, hi = np.percentile(draws, [2.5, 97.5])
print(f"posterior Beta({a}, {b}), mean = {a / (a + b):.4f}")
print(f"95% credible interval = [{lo:.4f}, {hi:.4f}]")
print(f"P(rate > 10%) = {(draws > 0.10).mean():.3f}")

p = k / n
se = np.sqrt(p * (1 - p) / n)
print(f"MLE = {p:.4f}, 95% Wald CI = [{p - 1.96 * se:.4f}, {p + 1.96 * se:.4f}]")
```

```text
posterior Beta(11, 69), mean = 0.1375
95% credible interval = [0.0716, 0.2206]
P(rate > 10%) = 0.837
MLE = 0.1500, 95% Wald CI = [0.0596, 0.2404]
```

![Prior Beta(2, 18), likelihood và posterior Beta(11, 69) của shop có 9 đơn trên 60 lượt](assets/img/posts/thong-ke-bayes/prior-posterior.svg "Hình 1. Posterior nằm giữa prior (10%) và dữ liệu (15%), gần dữ liệu hơn vì 60 lượt truy cập nặng hơn 20 lượt giả định của prior. Vùng tô là credible interval 95%.")

Khoảng Bayes hẹp hơn khoảng Wald vì prior đóng góp thêm thông tin. Ta cũng có những câu trả lời mà frequentist không cho trực tiếp, như "xác suất tỷ lệ chuyển đổi trên 10% là 83,7%".

### 2. Credible interval và confidence interval

Hai khoảng trông giống nhau nhưng trả lời hai câu hỏi khác nhau:

- **Credible interval 95%** \([7,2\%;\ 22,1\%]\): với prior và dữ liệu này, xác suất \(\theta\) nằm trong khoảng là 95%. Đây là câu mà hầu hết mọi người **muốn** nói khi đọc một khoảng tin cậy.
- **Confidence interval 95%** \([6,0\%;\ 24,0\%]\): quy trình tạo khoảng này, nếu lặp lại trên rất nhiều mẫu, sẽ chứa \(\theta\) thật 95% số lần. Với **một** khoảng cụ thể, \(\theta\) hoặc nằm trong, hoặc không.

Cái giá là phải khai báo prior: credible interval đúng **theo prior**, prior lệch thì "95%" cũng lệch. Khi prior gần phẳng và dữ liệu nhiều, hai khoảng gần trùng về con số. Ở phần III, khoảng Bayes với prior phẳng cho đúng −0,69 đến +1,69 điểm như công thức frequentist trong bài A/B testing.

### 3. Prior quan trọng đến đâu?

"Chọn prior khác thì kết quả khác, vậy có chủ quan không?" Cách trả lời tốt nhất là thử: mô phỏng một dòng dữ liệu với tỷ lệ thật 14%, rồi xem posterior của ba prior khác nhau:

```
import numpy as np

rng = np.random.default_rng(21)
buys = rng.random(5_000) < 0.14       # tỷ lệ thật 14%, xem dữ liệu dần dần
priors = [(1, 1), (2, 18), (60, 140)]  # phẳng, thận trọng, sai mà tự tin (30%)

print("     n     k   flat  skept  wrong")
for n in [10, 60, 500, 5_000]:
    k = buys[:n].sum()
    means = [(a0 + k) / (a0 + b0 + n) for a0, b0 in priors]
    print(f"{n:>6} {k:>5}  " + "  ".join(f"{m:.3f}" for m in means))
```

```text
     n     k   flat  skept  wrong
    10     2  0.250  0.133  0.295
    60     9  0.161  0.138  0.265
   500    68  0.137  0.135  0.183
  5000   700  0.140  0.140  0.146
```

(60 lượt đầu tiên tình cờ có đúng 9 đơn, nên cột "skept" ở \(n = 60\) chính là shop ở mục 1.)

![Posterior của ba prior hội tụ về tỷ lệ thật khi n tăng](assets/img/posts/thong-ke-bayes/prior-washout.svg "Hình 2. Cùng một dòng dữ liệu, ba prior. Sau 10 lượt, ba người bất đồng; sau 5.000 lượt, cả ba gần 14%. Prior sai mà tự tin cần nhiều dữ liệu nhất để bị kéo về.")

Quy luật rút ra từ công thức trọng số ở trên: prior có "trọng lượng" \(a_0 + b_0\), dữ liệu có trọng lượng \(n\). Khi \(n \gg a_0 + b_0\), prior gần như biến mất. Prior phẳng nặng 2, gần như không còn ảnh hưởng gì sau vài chục quan sát. Prior "sai mà tự tin" nặng 200, nên ở \(n = 500\) vẫn kéo ước lượng lên 18,3%.

Prior quan trọng nhất đúng ở chỗ dữ liệu ít, cũng là chỗ ta cần nó nhất (phần IV). Với nhiều dữ liệu, tranh luận về prior không còn quan trọng.

---

## III. A/B testing kiểu Bayes

### 1. P(B > A) bằng Monte Carlo

Cách cập nhật Beta ở phần II dùng được ngay cho bài toán hay gặp nhất trong sản phẩm: A/B test. Bài [A/B testing và suy luận nhân quả](#post-a-b-testing) phân tích trang thanh toán mới với tỷ lệ nền 10% và mức tăng mong muốn lên 10,5%, bằng z-test và khoảng tin cậy. Mình dùng lại đúng bối cảnh đó, nhưng với dữ liệu tự mô phỏng: 20.000 người mỗi nhóm, tỷ lệ thật 10% và 10,5%.

Với prior \(\text{Beta}(1, 1)\) cho mỗi nhóm, posterior của \(p_A\) và \(p_B\) là hai phân phối Beta độc lập. Câu hỏi "B có tốt hơn A không?" trở thành \(P(p_B > p_A \mid D)\). Không cần công thức đóng: rút một triệu mẫu từ mỗi posterior và đếm.

Nhưng xác suất thắng chưa đủ để ra quyết định. B có thể thắng với xác suất 80% nhưng nếu thua thì thua rất đậm. Vì vậy ta tính thêm **expected loss**: nếu chọn B mà thật ra A tốt hơn, ta mất trung bình bao nhiêu điểm chuyển đổi?

$$
\text{Loss}(B) = E\left[\max(p_A - p_B,\ 0) \mid D\right], \qquad \text{Loss}(A) = E\left[\max(p_B - p_A,\ 0) \mid D\right]
$$

```
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(2028)
n = 20_000                                   # mỗi nhóm
xa = rng.binomial(n, 0.100)                  # A: tỷ lệ thật 10%
xb = rng.binomial(n, 0.105)                  # B: tỷ lệ thật 10.5%

def bayes_ab(xa, na, xb, nb, draws=1_000_000):
    pa = rng.beta(1 + xa, 1 + na - xa, draws)   # prior Beta(1, 1) cho mỗi nhóm
    pb = rng.beta(1 + xb, 1 + nb - xb, draws)
    return ((pb > pa).mean(),
            np.maximum(pa - pb, 0).mean(),      # mất mát kỳ vọng nếu chọn B
            np.maximum(pb - pa, 0).mean(),      # mất mát kỳ vọng nếu chọn A
            np.percentile(pb - pa, [2.5, 97.5]))

def z_test(xa, na, xb, nb):
    pa, pb = xa / na, xb / nb
    pool = (xa + xb) / (na + nb)
    z = (pb - pa) / np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    return 2 * (1 - NormalDist().cdf(abs(z)))

for xa_, na, xb_, nb in [(500, 5_000, 525, 5_000), (xa, n, xb, n)]:
    prob, loss_b, loss_a, ci = bayes_ab(xa_, na, xb_, nb)
    print(f"A {xa_}/{na}, B {xb_}/{nb}: p = {z_test(xa_, na, xb_, nb):.3f}, "
          f"P(B > A) = {prob:.3f}")
    print(f"   loss(B) = {loss_b:.3%}, loss(A) = {loss_a:.3%}, "
          f"95% CrI of B - A = [{ci[0]:.2%}, {ci[1]:.2%}]")
```

```text
A 500/5000, B 525/5000: p = 0.410, P(B > A) = 0.795
   loss(B) = 0.070%, loss(A) = 0.571%, 95% CrI of B - A = [-0.69%, 1.69%]
A 1994/20000, B 2101/20000: p = 0.078, P(B > A) = 0.961
   loss(B) = 0.005%, loss(A) = 0.540%, 95% CrI of B - A = [-0.06%, 1.13%]
```

Dòng đầu là thử nghiệm nhỏ 5.000 người của bài A/B testing. Dòng sau là dữ liệu mô phỏng 20.000 người.

### 2. So sánh với kết quả frequentist

**Thử nghiệm 5.000 người.** Bài A/B testing kết luận \(p = 0.41\), "gần như không cho biết gì". Bayes nói \(P(B > A) = 79,5\%\), nghe có vẻ mạnh. Nhưng credible interval từ −0,69 đến +1,69 điểm, trùng với confidence interval của bài trước, và expected loss nếu chọn B là 0,07 điểm, lớn hơn một ngưỡng "không đáng bận tâm" như 0,05 điểm. Hai trường phái đồng ý: dữ liệu chưa đủ.

**Thử nghiệm 20.000 người.** z-test cho \(p = 0.078\), không đạt ngưỡng 0,05. Bayes cho \(P(B > A) = 96,1\%\). Hai con số này thực ra là cùng một bằng chứng, diễn đạt theo hai cách: với prior phẳng và \(n\) lớn, \(P(B > A) \approx 1 - p_{\text{một phía}}\), và \(p_{\text{một phía}} = 0.078 / 2 = 0.039\).

Chỗ khác biệt thật nằm ở **cách ra quyết định**:

- Frequentist hỏi: "Có đủ bằng chứng để bác bỏ 'không có khác biệt' không?" Câu trả lời là chưa, nên ta không tuyên bố B thắng.
- Bayes theo expected loss hỏi: "Nếu chọn B và sai, ta mất bao nhiêu?" Câu trả lời là 0,005 điểm, nhỏ hơn rất nhiều so với ngưỡng 0,05. Chọn A mà sai thì mất 0,54 điểm. Quyết định hợp lý là triển khai B.

Expected loss hợp với thay đổi rẻ và dễ đảo ngược, như màu nút hay tiêu đề email. Với thay đổi đắt tiền hoặc khó quay lại, kiểm soát lỗi loại I kiểu frequentist vẫn an toàn hơn.

### 3. Peeking: điều gì thay đổi, điều gì không

Bài A/B testing cho thấy nhìn p-value 20 lần làm tỷ lệ dương tính giả tăng từ 5% lên gần 25%. Một lời quảng cáo hay gặp: "Bayes miễn nhiễm với peeking." Câu này đúng một nửa.

**Điều không thay đổi.** Posterior chỉ phụ thuộc vào dữ liệu đã thấy, không phụ thuộc vào việc ta định dừng khi nào. Hai người cùng thấy 1.994/20.000 và 2.101/20.000 sẽ có cùng posterior, dù một người định trước 20.000, người kia nhìn mỗi ngày. p-value thì khác, vì nó tính trên những dữ liệu "có thể đã xảy ra" theo kế hoạch lấy mẫu.

**Điều thay đổi.** Nếu dùng luật "dừng ngay khi \(P(B > A) > 0.95\)" thì tần suất tuyên bố sai vẫn tăng theo số lần nhìn. Mô phỏng hai kịch bản, mỗi kịch bản 10.000 thử nghiệm, nhìn 20 lần:

```
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(5)
Phi = np.vectorize(NormalDist().cdf)
sims, n_total, looks = 10_000, 20_000, 20
a0, b0 = 100, 900                      # prior cho mỗi nhóm: quanh 10%, độ lệch chuẩn ~1 điểm

def run(pa, pb):
    """Nhìn 20 lần, dừng ngay khi P(B > A) > 0.95."""
    step = n_total // looks
    xa = rng.binomial(step, pa[:, None], (sims, looks)).cumsum(axis=1)
    xb = rng.binomial(step, pb[:, None], (sims, looks)).cumsum(axis=1)
    n = step * np.arange(1, looks + 1)
    ma, mb = (a0 + xa) / (a0 + b0 + n), (a0 + xb) / (a0 + b0 + n)
    va = ma * (1 - ma) / (a0 + b0 + n + 1)
    vb = mb * (1 - mb) / (a0 + b0 + n + 1)
    prob = Phi((mb - ma) / np.sqrt(va + vb))     # xấp xỉ chuẩn của P(B > A)
    return (prob > 0.95).any(axis=1)

# 1) A/A test: hai nhóm giống hệt nhau
p = np.full(sims, 0.10)
print(f"A/A test:          B declared better in {run(p, p).mean():.1%} of tests")

# 2) Tỷ lệ thật của mỗi nhóm được rút từ đúng prior dùng để phân tích
pa, pb = rng.beta(a0, b0, sims), rng.beta(a0, b0, sims)
stopped = run(pa, pb)
print(f"effects ~ prior:   stopped in {stopped.mean():.1%}, "
      f"B truly better in {(pb > pa)[stopped].mean():.1%} of them")
```

```text
A/A test:          B declared better in 15.5% of tests
effects ~ prior:   stopped in 38.8%, B truly better in 97.0% of them
```

(Với \(n\) hàng nghìn, posterior Beta gần như chuẩn, nên mình dùng xấp xỉ chuẩn cho \(P(B > A)\) để mô phỏng 200.000 lần nhìn cho nhanh.)

Hai kết quả này không mâu thuẫn:

- **A/A test:** khi hai nhóm giống hệt nhau, nhìn một lần cho 4,7% tuyên bố sai (mình chạy lại code với `looks = 1`), nhìn 20 lần cho 15,5%. Bayes không cứu được tỷ lệ lỗi loại I.
- **Hiệu ứng rút từ prior:** khi thế giới thật đúng như prior mô tả, trong số các thử nghiệm dừng sớm, 97,0% có B thật sự tốt hơn. Con số "95%" vẫn giữ nguyên ý nghĩa dù ta peeking.

Prior liên tục gán xác suất 0 cho "hai nhóm giống hệt nhau". Nếu thực tế có nhiều thay đổi không có tác dụng, prior đó sai, và đảm bảo của Bayes mất theo. Muốn nhìn kết quả thường xuyên, hãy dừng khi \(\min(\text{Loss}(A), \text{Loss}(B))\) nhỏ hơn ngưỡng, chứ đừng dừng theo \(P(B > A)\). Khi đó những lần chọn nhầm chủ yếu là giữa hai phương án gần bằng nhau, nên cái giá rất nhỏ.

---

## IV. Shrinkage: nhiều nhóm nhỏ

### 1. Bài toán 30 shop

Phần II cho thấy prior có ích nhất khi dữ liệu ít. Bài toán sau có rất nhiều nhóm ít dữ liệu cùng lúc. Một sàn thương mại điện tử muốn xếp hạng 30 shop mới theo tỷ lệ click. Mỗi shop chỉ có 5 đến 80 lượt xem. Có ba cách ước lượng:

- **Tách riêng (no pooling):** mỗi shop dùng \(k_i / n_i\) của nó. Shop có 1 click trên 5 lượt xem được 20%, xếp gần đầu bảng, chỉ vì may mắn.
- **Gộp hết (complete pooling):** mọi shop dùng tỷ lệ chung. Ổn định nhưng xóa mất khác biệt thật giữa các shop.
- **Gộp một phần (partial pooling):** mỗi shop bắt đầu từ mức chung, rồi được dữ liệu của chính nó kéo đi. Shop nhiều dữ liệu được kéo xa, shop ít dữ liệu ở gần mức chung.

Cách thứ ba chính là mô hình Beta–Binomial ở phần II, với một thay đổi: prior \(\text{Beta}(a, b)\) không do ta tự chọn mà được **học từ chính 30 shop**. Cách làm này gọi là **empirical Bayes**.

### 2. Empirical Bayes bằng numpy

Nếu mỗi shop có \(\theta_i \sim \text{Beta}(a, b)\) và \(k_i \sim \text{Binomial}(n_i, \theta_i)\), thì xác suất quan sát \(k_i\) sau khi lấy tích phân theo \(\theta_i\) có dạng đóng:

$$
P(k_i \mid a, b) = \binom{n_i}{k_i} \frac{B(a + k_i,\ b + n_i - k_i)}{B(a, b)}, \qquad B(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a + b)}
$$

Ta chọn \((a, b)\) làm tích các xác suất này lớn nhất, bằng một lưới đơn giản trên trung bình \(a/(a+b)\) và "độ mạnh" \(a + b\). `math.lgamma` là đủ, không cần scipy:

```
import numpy as np
from math import lgamma

rng = np.random.default_rng(30)
true = rng.beta(8, 72, 30)              # tỷ lệ click thật của 30 shop, quanh 10%
n = rng.integers(5, 81, 30)             # mỗi shop chỉ có 5-80 lượt xem
k = rng.binomial(n, true)

def log_marginal(a, b):
    """log P(dữ liệu | a, b) của mô hình Beta-Binomial (bỏ hằng số tổ hợp)."""
    return sum(lgamma(a + ki) + lgamma(b + ni - ki) - lgamma(a + b + ni)
               for ki, ni in zip(k, n)) + 30 * (lgamma(a + b) - lgamma(a) - lgamma(b))

# empirical Bayes: chọn (a, b) làm dữ liệu có khả năng xảy ra cao nhất
grid = [(m * s, (1 - m) * s) for m in np.arange(0.02, 0.30, 0.0025)
        for s in np.exp(np.arange(0, 7, 0.05))]
a, b = max(grid, key=lambda ab: log_marginal(*ab))
print(f"fitted prior: Beta({a:.1f}, {b:.1f}), mean = {a / (a + b):.3f}, strength a + b = {a + b:.0f}")

raw = k / n
shrunk = (a + k) / (a + b + n)
pooled = k.sum() / n.sum()
for name, est in [("raw k/n", raw), ("pooled", np.full(30, pooled)), ("shrunk", shrunk)]:
    print(f"{name:>8}: mean abs error = {np.abs(est - true).mean():.4f}")

i = np.argmax(raw)
print(f"top raw shop: {k[i]}/{n[i]} = {raw[i]:.3f} -> shrunk {shrunk[i]:.3f} (true {true[i]:.3f})")
```

```text
fitted prior: Beta(9.4, 72.1), mean = 0.115, strength a + b = 81
 raw k/n: mean abs error = 0.0470
  pooled: mean abs error = 0.0292
  shrunk: mean abs error = 0.0235
top raw shop: 8/32 = 0.250 -> shrunk 0.153 (true 0.131)
```

Ước lượng co lại có sai số trung bình bằng một nửa ước lượng thô. Nó còn tốt hơn cả cách gộp hết, vì vẫn giữ được khác biệt thật giữa các shop. Shop "số một" với 8/32 = 25% bị kéo xuống 15,3%, gần tỷ lệ thật 13,1% hơn nhiều.

![Tỷ lệ click thô và tỷ lệ sau shrinkage của 30 shop](assets/img/posts/thong-ke-bayes/shrinkage.svg "Hình 3. Mỗi shop là một đoạn nối từ ước lượng thô (vòng đỏ) đến ước lượng co lại (chấm xanh). Shop càng ít lượt xem càng bị kéo mạnh về trung bình chung.")

### 3. Vì sao co lại lại tốt hơn

Công thức co lại vẫn là trung bình có trọng số ở phần II:

$$
\hat{\theta}_i = w_i \cdot \frac{k_i}{n_i} + (1 - w_i) \cdot \frac{a}{a + b}, \qquad w_i = \frac{n_i}{n_i + a + b}
$$

Với \(a + b = 81\), một shop 20 lượt xem chỉ tin dữ liệu của mình 20%, còn shop 80 lượt xem tin 50%. Ước lượng co lại chấp nhận một chút **bias** (bị kéo về trung bình) để đổi lấy **variance** thấp hơn rất nhiều. Với nhóm nhỏ, variance của \(k/n\) lớn đến mức trao đổi này luôn có lợi. Đây là đánh đổi bias–variance; phần VI cho thấy regularization làm đúng việc này.

Ứng dụng: xếp hạng sản phẩm có ít đánh giá, tỷ lệ chuyển đổi theo từ khóa quảng cáo, target encoding cho biến phân loại có nhiều giá trị hiếm.

### 4. Từ empirical Bayes đến mô hình phân cấp

Empirical Bayes dùng **một** giá trị \((a, b)\), như thể ta biết chắc prior. Một **mô hình phân cấp** (hierarchical model) đặt prior lên chính \((a, b)\) và suy luận tất cả cùng lúc, nên khoảng ước lượng trung thực hơn khi có ít nhóm. Mô hình này cần MCMC, thường qua thư viện như PyMC. Đoạn dưới đây là **minh họa PyMC, không chạy** trong bài (môi trường của mình không cài PyMC):

```
import pymc as pm

with pm.Model() as shops:
    mean = pm.Beta("mean", 2, 18)                      # trung bình chung của các shop
    strength = pm.Exponential("strength", 1 / 50)      # a + b: các shop giống nhau đến đâu
    rate = pm.Beta("rate", alpha=mean * strength,
                   beta=(1 - mean) * strength, shape=30)
    pm.Binomial("clicks", n=n, p=rate, observed=k)
    idata = pm.sample(2_000, tune=1_000, chains=4)
```

Bên trong `pm.sample` là một thuật toán MCMC. Phần tiếp theo tự viết phiên bản đơn giản nhất của nó.

---

## V. Khi không có prior liên hợp

### 1. Grid approximation

Beta–Binomial đẹp vì liên hợp. Nhưng giả sử ta muốn đặt prior lên **log-odds** \(\eta = \log\frac{\theta}{1 - \theta}\) thay vì lên \(\theta\), ví dụ \(\eta \sim \mathcal{N}(-2.2,\ 0.5^2)\), tức tỷ lệ quanh 10%. Prior chuẩn trên log-odds là cách làm quen thuộc trong hồi quy logistic, nhưng nó **không** liên hợp với Binomial. Posterior không còn là một phân phối có tên.

Với một hoặc hai tham số, cách đơn giản nhất là **lưới**: tính \(\log p(D \mid \eta) + \log p(\eta)\) trên vài nghìn điểm, lấy mũ, chia cho tổng. Tích phân khó ở mẫu số trở thành một phép cộng.

### 2. Metropolis–Hastings tự viết

Lưới không mở rộng được: 4.000 điểm cho mỗi chiều, 10 tham số là \(4000^{10}\) điểm. **MCMC** (Markov chain Monte Carlo) giải quyết bằng cách đi lang thang trong không gian tham số sao cho thời gian ở mỗi vùng tỷ lệ với posterior. Thuật toán đơn giản nhất là **Metropolis–Hastings** với bước nhảy ngẫu nhiên:

1. Đang ở \(\eta\), đề xuất \(\eta' = \eta + \text{step} \cdot \varepsilon\), với \(\varepsilon \sim \mathcal{N}(0, 1)\).
2. Chấp nhận \(\eta'\) với xác suất \(\min\left(1,\ \frac{p(\eta' \mid D)}{p(\eta \mid D)}\right)\). Nếu không chấp nhận, ở lại \(\eta\).
3. Ghi lại vị trí hiện tại, lặp lại.

Điểm mấu chốt là bước 2 chỉ cần **tỷ số** hai posterior, nên mẫu số \(p(D)\) triệt tiêu. Ta không bao giờ phải tính tích phân.

```
import numpy as np

k, n = 9, 60
mu, sd = -2.2, 0.5                       # prior: log-odds ~ Normal(-2.2, 0.5), tức quanh 10%

def log_post(eta):                       # eta = log(theta / (1 - theta))
    theta = 1 / (1 + np.exp(-eta))
    return (k * np.log(theta) + (n - k) * np.log(1 - theta)
            - 0.5 * ((eta - mu) / sd) ** 2)

# 1) Grid: tính trên 4001 điểm rồi chuẩn hóa
eta = np.linspace(-6, 2, 4001)
w = np.exp(log_post(eta) - log_post(eta).max())
w /= w.sum()
theta = 1 / (1 + np.exp(-eta))
cdf = np.cumsum(w)
print(f"grid: mean = {(w * theta).sum():.4f}, "
      f"95% interval = [{theta[np.searchsorted(cdf, 0.025)]:.4f}, "
      f"{theta[np.searchsorted(cdf, 0.975)]:.4f}]")

# 2) Metropolis-Hastings với bước nhảy ngẫu nhiên đối xứng
def metropolis(start, step, iters, rng):
    chain, cur, lp, acc = np.empty(iters), start, log_post(start), 0
    for t in range(iters):
        prop = cur + step * rng.normal()
        lp_prop = log_post(prop)
        if np.log(rng.random()) < lp_prop - lp:     # chấp nhận với xác suất min(1, tỷ số)
            cur, lp, acc = prop, lp_prop, acc + 1
        chain[t] = cur
    return chain, acc / iters

rng = np.random.default_rng(7)
chain, rate = metropolis(start=0.0, step=0.8, iters=20_000, rng=rng)
th = 1 / (1 + np.exp(-chain[2_000:]))               # bỏ 2,000 bước đầu (burn-in)
print(f"MH:   mean = {th.mean():.4f}, "
      f"95% interval = [{np.percentile(th, 2.5):.4f}, {np.percentile(th, 97.5):.4f}], "
      f"acceptance = {rate:.2f}")
```

```text
grid: mean = 0.1315, 95% interval = [0.0730, 0.2072]
MH:   mean = 0.1322, 95% interval = [0.0735, 0.2104], acceptance = 0.42
```

Metropolis–Hastings khớp với lưới tới chữ số thứ ba. Kết quả cũng gần posterior Beta(11, 69) ở phần II (trung bình 13,75%), vì hai prior mô tả cùng một niềm tin "quanh 10%" theo hai cách khác nhau.

Prior ở đây khai báo trên \(\eta\) và ta lấy mẫu trên \(\eta\), nên không cần điều chỉnh. Nếu prior khai báo trên \(\theta\) mà lấy mẫu trên \(\eta\), phải cộng thêm log Jacobian \(\log \theta(1 - \theta)\). Quên khoản này thì sampler vẫn chạy, chỉ có kết quả là sai.

### 3. Chuỗi đã hội tụ chưa?

MCMC luôn trả về **một con số**, kể cả khi chuỗi chưa khám phá hết posterior. Vì vậy phải kiểm tra:

- **Trace plot:** vẽ giá trị theo vòng lặp. Chuỗi tốt trông như "con sâu lông" nằm ngang, không có xu hướng.
- **Tỷ lệ chấp nhận:** bước quá nhỏ thì gần như luôn chấp nhận nhưng đi rất chậm. Bước quá lớn thì gần như luôn bị từ chối và đứng yên. Với một chiều, khoảng 40–50% là hợp lý.
- **R-hat:** chạy nhiều chuỗi từ các điểm xuất phát cách xa nhau, rồi so phương sai giữa các chuỗi với phương sai trong từng chuỗi. Nếu các chuỗi đã hội tụ về cùng một phân phối, R-hat gần 1. Ngưỡng hay dùng là 1,01.
- **ESS** (effective sample size): các mẫu liên tiếp trong chuỗi tương quan với nhau, nên 1.000 mẫu có thể chỉ chứa thông tin của vài chục mẫu độc lập.

```
import numpy as np
# dùng lại log_post() và metropolis() ở khối code trước

def r_hat(chains):
    """Gelman-Rubin: so phương sai giữa các chuỗi với phương sai trong từng chuỗi."""
    m, t = chains.shape
    W = chains.var(axis=1, ddof=1).mean()
    B = t * chains.mean(axis=1).var(ddof=1)
    return np.sqrt(((t - 1) / t * W + B / t) / W)

def ess(x):
    """Số mẫu hiệu dụng: cộng tự tương quan cho tới khi nó rơi xuống dưới 0.05."""
    x = x - x.mean()
    rho = np.correlate(x, x, "full")[len(x) - 1:] / (x @ x)
    cut = np.argmax(rho < 0.05)
    return len(x) / (1 + 2 * rho[1:cut].sum())

rng = np.random.default_rng(8)
starts = [-6.0, -4.0, 0.0, 2.0]                      # 4 điểm xuất phát cách xa nhau
for step in [0.05, 0.8, 8.0]:
    runs = [metropolis(s, step, 2_000, rng) for s in starts]
    chains = np.array([c[1_000:] for c, _ in runs])  # giữ nửa sau mỗi chuỗi
    acc = np.mean([a for _, a in runs])
    total_ess = sum(ess(c) for c in chains)
    print(f"step = {step:>4}: acceptance = {acc:.2f}, R-hat = {r_hat(chains):.3f}, "
          f"ESS = {total_ess:.0f} / {chains.size}")
```

```text
step = 0.05: acceptance = 0.93, R-hat = 1.060, ESS = 52 / 4000
step =  0.8: acceptance = 0.41, R-hat = 1.001, ESS = 944 / 4000
step =  8.0: acceptance = 0.05, R-hat = 1.005, ESS = 166 / 4000
```

![Trace plot của bốn chuỗi với hai bước nhảy và histogram so với lưới](assets/img/posts/thong-ke-bayes/mh-trace.svg "Hình 4. Trái: với bước 0,05, bốn chuỗi trôi rất chậm, mất hàng trăm vòng mới tới vùng posterior cao; với bước 0,8, chúng trộn vào nhau sau vài chục vòng. Phải: histogram của 18.000 mẫu khớp với posterior tính bằng lưới.")

Bước 0,05 được chấp nhận 93% nhưng R-hat 1,06 và chỉ có 52 mẫu hiệu dụng trên 4.000: chuỗi chưa hội tụ. Bước 8 có R-hat đạt yêu cầu, nhưng 95% đề xuất bị từ chối nên ESS chỉ 166. Bước 0,8 tốt nhất trên cả ba chỉ số. Hàm `ess` ở trên là bản đơn giản hóa; ArviZ dùng cách chặt chẽ hơn. Các thư viện hiện đại lấy mẫu bằng **HMC/NUTS**, dùng gradient của log posterior để đi những bước dài, hiệu quả hơn nhiều khi có hàng trăm tham số. Các kiểm tra hội tụ thì giữ nguyên.

---

## VI. Góc nhìn Bayes về Machine Learning

### 1. L2 regularization chính là prior Gaussian

Prior và posterior cũng nằm sẵn trong những mô hình Machine Learning quen thuộc, chỉ là dưới tên khác. Bài [Từ hồi quy đến mạng nơ-ron nhiều lớp](#post-hoi-quy-den-mlp) đã chỉ ra rằng tối thiểu MSE tương đương với tối đa likelihood khi nhiễu có phân phối chuẩn. Giờ thêm một prior lên trọng số:

$$
y_i = x_i^\top w + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma^2), \qquad w \sim \mathcal{N}(0, \tau^2 I)
$$

Lấy log của posterior \(p(w \mid D) \propto p(D \mid w)\, p(w)\) và đổi dấu:

$$
-\log p(w \mid D) = \frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - x_i^\top w)^2 + \frac{1}{2\tau^2} \lVert w \rVert^2 + \text{const}
$$

Nhân cả hai vế với \(2\sigma^2\), một hằng số dương nên không đổi điểm cực tiểu:

$$
\hat{w}_{\text{MAP}} = \arg\min_w \sum_{i=1}^{n} (y_i - x_i^\top w)^2 + \lambda \lVert w \rVert^2, \qquad \lambda = \frac{\sigma^2}{\tau^2}
$$

Đó chính là **ridge regression**. Điểm có posterior cao nhất gọi là **MAP** (maximum a posteriori). Công thức \(\lambda = \sigma^2 / \tau^2\) cho một cách đọc trực quan: dữ liệu càng nhiễu (\(\sigma\) lớn) hoặc prior càng chặt (\(\tau\) nhỏ) thì regularization càng mạnh. Thay prior Gaussian bằng prior Laplace thì được L1 (Lasso). Bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau) đã nhắc đến điều này trong một câu. Đây là phần chứng minh.

Kiểm tra bằng numpy theo ba cách: nghiệm dạng đóng của ridge, gradient descent trên \(-\log\) posterior, và trung bình posterior của Bayesian linear regression:

```
import numpy as np

rng = np.random.default_rng(9)
n, d, sigma, tau = 30, 5, 1.0, 0.5
X = rng.normal(size=(n, d))
y = X @ rng.normal(0, tau, d) + rng.normal(0, sigma, n)
lam = sigma**2 / tau**2                              # lambda = 4

# 1) Ridge: nghiệm dạng đóng
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)

# 2) MAP: gradient descent trên -log posterior
w = np.zeros(d)
for _ in range(5_000):
    grad = -X.T @ (y - X @ w) / sigma**2 + w / tau**2
    w -= 0.01 * grad

# 3) Trung bình posterior (Bayesian linear regression)
Sigma = np.linalg.inv(X.T @ X / sigma**2 + np.eye(d) / tau**2)
w_mean = Sigma @ X.T @ y / sigma**2

w_ols = np.linalg.solve(X.T @ X, X.T @ y)
print("OLS:   ", w_ols.round(3))
print("ridge: ", w_ridge.round(3))
print("MAP:   ", w.round(3))
print("ridge == MAP:", np.allclose(w_ridge, w),
      "| ridge == posterior mean:", np.allclose(w_ridge, w_mean))
```

```text
OLS:    [-0.923  0.203 -0.698 -0.189  0.683]
ridge:  [-0.791  0.253 -0.587 -0.101  0.562]
MAP:    [-0.791  0.253 -0.587 -0.101  0.562]
ridge == MAP: True | ridge == posterior mean: True
```

Ridge và MAP trùng nhau. Vector hệ số ridge ngắn hơn OLS (độ dài giảm từ 1,37 xuống 1,17): prior kéo nó về 0, giống như shrinkage ở phần IV kéo các shop về trung bình chung. Từng hệ số riêng lẻ thì không nhất thiết nhỏ đi; ở đây hệ số thứ hai còn tăng nhẹ, vì các cột của X không trực giao với nhau. Với mô hình tuyến tính và prior Gaussian, posterior cũng là Gaussian, nên trung bình và mode trùng nhau. Với mạng nơ-ron thì không, và MAP chỉ là một điểm trong một posterior phức tạp hơn nhiều.

### 2. Từ một điểm đến cả phân phối: posterior predictive

MAP vứt đi phần quý nhất của Bayes: độ bất định. Với Bayesian linear regression, posterior của \(w\) là \(\mathcal{N}(\mu, \Sigma)\) với \(\Sigma = (X^\top X / \sigma^2 + I / \tau^2)^{-1}\) và \(\mu = \Sigma X^\top y / \sigma^2\) (chính là `Sigma` và `w_mean` ở trên). Dự đoán cho một điểm mới \(x_*\) lấy trung bình trên mọi \(w\) có thể:

$$
p(y_* \mid x_*, D) = \int p(y_* \mid x_*, w)\, p(w \mid D)\, dw = \mathcal{N}\left(x_*^\top \mu,\ \sigma^2 + x_*^\top \Sigma\, x_*\right)
$$

Phương sai dự đoán có hai phần: \(\sigma^2\) là nhiễu của dữ liệu, không bao giờ giảm; \(x_*^\top \Sigma x_*\) là độ bất định về tham số, giảm khi có thêm dữ liệu và **tăng khi \(x_*\) đi xa vùng có dữ liệu**:

```
import numpy as np

rng = np.random.default_rng(10)
sigma, tau = 0.5, 2.0
x = rng.uniform(0, 3, 12)                            # chỉ có dữ liệu trong [0, 3]
y = 1 + 0.8 * x + rng.normal(0, sigma, 12)
Phi = np.column_stack([np.ones_like(x), x])          # đặc trưng: [1, x]

Sigma = np.linalg.inv(Phi.T @ Phi / sigma**2 + np.eye(2) / tau**2)
mu = Sigma @ Phi.T @ y / sigma**2

for x_new in [1.5, 3.0, 6.0, 10.0]:
    phi = np.array([1.0, x_new])
    mean = phi @ mu
    sd_w = np.sqrt(phi @ Sigma @ phi)                # độ bất định của tham số
    sd = np.sqrt(sigma**2 + sd_w**2)                 # cộng thêm nhiễu của dữ liệu
    print(f"x = {x_new:>4}: mean = {mean:.2f}, sd from w = {sd_w:.2f}, predictive sd = {sd:.2f}")
```

```text
x =  1.5: mean = 1.93, sd from w = 0.15, predictive sd = 0.52
x =  3.0: mean = 3.22, sd from w = 0.25, predictive sd = 0.56
x =  6.0: mean = 5.80, sd from w = 0.69, predictive sd = 0.85
x = 10.0: mean = 9.23, sd from w = 1.31, predictive sd = 1.41
```

![Dải dự đoán của Bayesian linear regression mở rộng khi ra xa vùng dữ liệu](assets/img/posts/thong-ke-bayes/posterior-predictive.svg "Hình 5. Trong vùng có dữ liệu, độ lệch chuẩn dự đoán gần bằng nhiễu 0,5. Ra tới x = 10, nó gần gấp ba, vì mô hình không chắc về độ dốc.")

Mô hình chỉ dùng MAP sẽ báo độ lệch chuẩn 0,5 ở mọi nơi, kể cả ở \(x = 10\), nơi nó chưa từng thấy dữ liệu. Mô hình Bayes "biết rằng mình không biết". Đây là ý tưởng phía sau Gaussian process, Bayesian neural network, MC dropout và deep ensemble. Với mạng nơ-ron, tích phân trên chỉ xấp xỉ được, nên độ bất định báo ra vẫn cần kiểm tra trên dữ liệu thật.

---

## VII. Những cái bẫy, câu hỏi phỏng vấn và tổng kết

### 1. Chọn prior và phân tích độ nhạy

Vài nguyên tắc:

- **Dùng prior có thông tin yếu** (weakly informative): loại bỏ giá trị vô lý, như tỷ lệ click 90%, nhưng không ép kết quả. Prior \(\text{Beta}(2, 18)\) nặng 20 quan sát là một ví dụ.
- **Viết prior ra theo đơn vị dễ hiểu:** "nặng bằng 20 lượt truy cập" dễ kiểm tra hơn "a = 2, b = 18".
- **Phân tích độ nhạy:** chạy lại với vài prior khác nhau và báo cáo cả bảng. Ở phần II, sau 60 lượt truy cập, ba prior cho 16,1%, 13,8% và 26,5%. Khác nhau nhiều như vậy nghĩa là kết luận phụ thuộc vào prior, và ta phải nói rõ điều đó. Sau 5.000 lượt, ba prior cho 14,0%, 14,0% và 14,6%, và lúc đó không còn gì để tranh luận.
- **Prior predictive check:** sinh dữ liệu giả từ prior. Nếu nó tạo ra shop có tỷ lệ chuyển đổi 70%, prior đó sai.

### 2. Báo cáo kết quả Bayes

Một báo cáo đầy đủ nên có:

1. Mô hình và prior, kèm lý do chọn.
2. Trung bình hoặc trung vị posterior, cùng credible interval (nói rõ 90% hay 95%).
3. Xác suất của điều kinh doanh quan tâm, ví dụ \(P(\text{lift} > 0.2 \text{ pp})\), chứ không chỉ \(P(B > A)\).
4. Expected loss nếu có quyết định cần đưa ra.
5. Chẩn đoán MCMC: R-hat, ESS, số chuỗi.
6. Phân tích độ nhạy theo prior.

Và đừng quên: mọi xác suất posterior chỉ đúng **khi mô hình đúng**. Nếu giả định độc lập bị vi phạm, ví dụ mỗi người dùng được đếm nhiều lần, posterior sẽ tự tin quá mức, giống hệt z-test.

### 3. Câu hỏi phỏng vấn thường gặp

1. **Credible interval và confidence interval khác nhau thế nào?** Gợi ý: credible interval là phát biểu xác suất về tham số, với điều kiện prior và dữ liệu. Confidence interval là tính chất của quy trình khi lặp lại lấy mẫu.
2. **Trong A/B test, P(B > A) = 0,96 có nghĩa là gì? Có nên triển khai không?** Gợi ý: xác suất B tốt hơn, với prior đã chọn. Cần xem thêm mức tăng và expected loss. Với prior phẳng, con số này xấp xỉ 1 trừ p-value một phía.
3. **Bayes có miễn nhiễm với peeking không?** Gợi ý: posterior không phụ thuộc vào luật dừng. Nhưng tỷ lệ tuyên bố sai khi không có hiệu ứng thật vẫn tăng. Nên dừng theo expected loss.
4. **L2 regularization liên quan gì đến Bayes?** Gợi ý: ridge là MAP với prior Gaussian, \(\lambda = \sigma^2 / \tau^2\). L1 ứng với prior Laplace.
5. **Xếp hạng sản phẩm theo đánh giá khi nhiều sản phẩm chỉ có vài lượt đánh giá?** Gợi ý: shrinkage, dùng empirical Bayes hoặc mô hình phân cấp, chứ không xếp theo trung bình thô.

### 4. Bảng tổng kết

| Khái niệm | Ý chính | Lỗi thường gặp |
| --- | --- | --- |
| Định lý Bayes | Posterior tỷ lệ với likelihood nhân prior | Bỏ qua prior (base rate) |
| Prior liên hợp | Beta + Binomial cho Beta, cập nhật bằng phép cộng | Prior quá nặng so với dữ liệu |
| Credible interval | Xác suất tham số nằm trong khoảng | Diễn giải như confidence interval hoặc ngược lại |
| P(B > A) | Rút mẫu từ hai posterior và đếm | Bỏ qua độ lớn của hiệu ứng |
| Expected loss | Mất mát trung bình nếu chọn sai | Không đặt ngưỡng trước |
| Peeking | Posterior không đổi, tỷ lệ lỗi thì có | Tin rằng Bayes miễn nhiễm hoàn toàn |
| Shrinkage | Nhóm nhỏ được kéo về trung bình chung | Xếp hạng theo \(k/n\) thô |
| Grid | Chính xác với 1–2 tham số | Dùng cho nhiều chiều |
| Metropolis–Hastings | Chỉ cần tỷ số posterior | Không kiểm tra R-hat và ESS |
| MAP và ridge | L2 là prior Gaussian, \(\lambda = \sigma^2 / \tau^2\) | Coi MAP là toàn bộ posterior |
| Posterior predictive | Phương sai bằng nhiễu cộng bất định tham số | Báo cùng một độ bất định ở mọi nơi |

Thống kê Bayes không thay thế frequentist: với prior phẳng và nhiều dữ liệu, hai cách thường cho cùng con số. Giá trị của Bayes là trả lời đúng câu người ra quyết định hay hỏi ("xác suất B tốt hơn là bao nhiêu?"), dùng được kiến thức sẵn có khi dữ liệu ít, và giữ lại độ bất định. Cái giá là phải nói rõ prior và kiểm tra nó ảnh hưởng kết luận đến đâu.

<!-- EN -->

## I. One test result, four different answers

This post is for readers who already know Bayes' formula and want to use it on real data. The core idea of Bayesian statistics is to treat an unknown parameter (a conversion rate, a regression coefficient) as a distribution, and to update that distribution as more data comes in. The post covers updating a Beta–Binomial by hand, credible intervals, A/B tests with P(B > A) and expected loss, shrinkage when there are many small groups, sampling the posterior with a hand-written Metropolis–Hastings sampler, and why ridge regression is a Gaussian prior. I start from the familiar test example to show how much weight the prior carries.

### 1. The prior matters more than we think

In [Probability and statistical inference](#post-xac-suat-va-suy-luan), I worked out that with a 1% disease rate, 99% sensitivity and a 5% false positive rate, a person who tests positive has only a 16.7% chance of being sick. That post already covered Bayes' formula, the 10,000-person count table and the base rate fallacy, so I will not derive them again here.

Instead, keep the test the same and change only **who is being tested**: someone at a routine check-up is not the same as someone who walks into a clinic with symptoms. Same evidence; only the base rate (the prior) is different:

```
def posterior(prior, sens=0.99, fpr=0.05):
    return sens * prior / (sens * prior + fpr * (1 - prior))

for prior in [0.001, 0.01, 0.10, 0.30]:
    print(f"prior = {prior:>5.1%}  ->  P(sick | +) = {posterior(prior):.1%}")
```

```text
prior =  0.1%  ->  P(sick | +) = 1.9%
prior =  1.0%  ->  P(sick | +) = 16.7%
prior = 10.0%  ->  P(sick | +) = 68.8%
prior = 30.0%  ->  P(sick | +) = 89.5%
```

The same "positive" result gives a probability of disease anywhere from 1.9% to 89.5%. This is not a weakness of Bayes: evidence only means something next to what we knew before. Bayesian statistics writes that down as a formula.

### 2. Parameters are distributions too

The test example has a discrete unknown: sick or not sick. In data science, the unknown is usually a **continuous parameter**: the conversion rate of a new page, the click rate of a shop, a coefficient in a regression model.

The two schools see parameters very differently:

| Aspect | Frequentist | Bayesian |
| --- | --- | --- |
| Parameter \(\theta\) | A fixed, unknown constant | A random variable that describes how unsure we are |
| What is random | The data (if we sampled again) | Our belief about \(\theta\), given the observed data |
| Output | Point estimate, confidence interval, p-value | A whole posterior distribution |
| Question answered directly | "If \(H_0\) were true, how unusual is this data?" | "Given this data, where is \(\theta\)?" |

Bayes' rule for a continuous parameter has the same form as in the test example, with densities in place of probabilities:

$$
p(\theta \mid D) = \frac{p(D \mid \theta)\, p(\theta)}{p(D)} \propto p(D \mid \theta)\, p(\theta)
$$

The denominator \(p(D) = \int p(D \mid \theta)\, p(\theta)\, d\theta\) only makes the posterior integrate to 1. The computational difficulty of Bayes lives in this integral; Part V shows how to avoid it.

---

## II. Beta–Binomial: the case you can do by hand

### 1. Prior, likelihood, posterior

There is one case where that integral does not need computing: when the prior and the likelihood have the same form. A new online shop has 60 visits and 9 orders. What is its conversion rate \(\theta\)?

**Prior.** From similar shops, we know conversion rates are usually around 10%. The Beta distribution is a natural fit for a rate because it lives on \([0, 1]\):

$$
\theta \sim \text{Beta}(a_0, b_0), \qquad p(\theta) \propto \theta^{a_0 - 1}(1 - \theta)^{b_0 - 1}
$$

Pick \(\text{Beta}(2, 18)\): mean \(2 / 20 = 10\%\). There is an easy way to read it: this prior "weighs" as much as having already seen 20 visits with 2 orders.

**Likelihood.** With \(k\) orders out of \(n\) independent visits:

$$
p(D \mid \theta) \propto \theta^{k}(1 - \theta)^{n - k}
$$

**Posterior.** Multiply the two and the exponents add up:

$$
p(\theta \mid D) \propto \theta^{a_0 + k - 1}(1 - \theta)^{b_0 + n - k - 1} \quad \Rightarrow \quad \theta \mid D \sim \text{Beta}(a_0 + k,\; b_0 + n - k)
$$

A Beta prior goes in and a Beta posterior comes out. A prior–likelihood pair with this property is called **conjugate**. Updating is just addition: orders go into \(a\), visits without a purchase go into \(b\). For our shop: \(\text{Beta}(2 + 9,\ 18 + 51) = \text{Beta}(11, 69)\).

The posterior mean is a **weighted average** of the prior and the data:

$$
E[\theta \mid D] = \frac{a_0 + k}{a_0 + b_0 + n} = \frac{20}{80} \cdot \underbrace{0.10}_{\text{prior}} + \frac{60}{80} \cdot \underbrace{0.15}_{k/n} = 0.1375
$$

The prior weighs 20 and the data weighs 60, so the result sits closer to the data. No scipy needed: numpy samples from a Beta directly:

```
import numpy as np

rng = np.random.default_rng(0)
a0, b0 = 2, 18            # prior: mean 10%, weighs as much as 20 visits
k, n = 9, 60              # data: 9 orders in 60 visits
a, b = a0 + k, b0 + n - k

draws = rng.beta(a, b, 1_000_000)
lo, hi = np.percentile(draws, [2.5, 97.5])
print(f"posterior Beta({a}, {b}), mean = {a / (a + b):.4f}")
print(f"95% credible interval = [{lo:.4f}, {hi:.4f}]")
print(f"P(rate > 10%) = {(draws > 0.10).mean():.3f}")

p = k / n
se = np.sqrt(p * (1 - p) / n)
print(f"MLE = {p:.4f}, 95% Wald CI = [{p - 1.96 * se:.4f}, {p + 1.96 * se:.4f}]")
```

```text
posterior Beta(11, 69), mean = 0.1375
95% credible interval = [0.0716, 0.2206]
P(rate > 10%) = 0.837
MLE = 0.1500, 95% Wald CI = [0.0596, 0.2404]
```

![Beta(2, 18) prior, likelihood and Beta(11, 69) posterior for a shop with 9 orders in 60 visits](assets/img/posts/thong-ke-bayes/prior-posterior.svg "Figure 1. The posterior sits between the prior (10%) and the data (15%), closer to the data because 60 visits weigh more than the prior's 20 pseudo-visits. The shaded area is the 95% credible interval.")

The Bayesian interval is narrower than the Wald interval because the prior adds information. We also get answers that the frequentist approach does not give directly, such as "the probability that the conversion rate is above 10% is 83.7%".

### 2. Credible intervals and confidence intervals

The two intervals look alike but answer different questions:

- **95% credible interval** \([7.2\%,\ 22.1\%]\): given this prior and this data, the probability that \(\theta\) lies in the interval is 95%. This is what most people **want** to say when they read a confidence interval.
- **95% confidence interval** \([6.0\%,\ 24.0\%]\): the procedure that builds this interval, repeated over many samples, would contain the true \(\theta\) 95% of the time. For **one** specific interval, \(\theta\) is either inside or not.

The price is that you must state a prior: a credible interval is correct **under the prior**, and if the prior is off, the "95%" is off too. When the prior is close to flat and there is a lot of data, the two intervals nearly match in numbers. In Part III, the Bayesian interval with a flat prior gives exactly the −0.69 to +1.69 points of the frequentist formula in the A/B testing post.

### 3. How much does the prior matter?

"A different prior gives a different result, so isn't it subjective?" The best answer is to try it: simulate one data stream with a true rate of 14%, then look at the posteriors under three different priors:

```
import numpy as np

rng = np.random.default_rng(21)
buys = rng.random(5_000) < 0.14       # true rate 14%, look at the data gradually
priors = [(1, 1), (2, 18), (60, 140)]  # flat, skeptical, wrong and confident (30%)

print("     n     k   flat  skept  wrong")
for n in [10, 60, 500, 5_000]:
    k = buys[:n].sum()
    means = [(a0 + k) / (a0 + b0 + n) for a0, b0 in priors]
    print(f"{n:>6} {k:>5}  " + "  ".join(f"{m:.3f}" for m in means))
```

```text
     n     k   flat  skept  wrong
    10     2  0.250  0.133  0.295
    60     9  0.161  0.138  0.265
   500    68  0.137  0.135  0.183
  5000   700  0.140  0.140  0.146
```

(The first 60 visits happen to contain exactly 9 orders, so the "skept" column at \(n = 60\) is the shop from Section 1.)

![Posteriors from three priors converge to the true rate as n grows](assets/img/posts/thong-ke-bayes/prior-washout.svg "Figure 2. One data stream, three priors. After 10 visits, the three disagree; after 5,000 visits, all three are near 14%. The wrong but confident prior needs the most data to be pulled back.")

The rule follows from the weighted average above: the prior has a "weight" of \(a_0 + b_0\), and the data has a weight of \(n\). When \(n \gg a_0 + b_0\), the prior almost disappears. The flat prior weighs 2 and has almost no effect after a few dozen observations. The "wrong and confident" prior weighs 200, so at \(n = 500\) it still pulls the estimate up to 18.3%.

The prior matters most exactly where data is scarce, which is also where we need it most (Part IV). With a lot of data, arguing about the prior no longer matters.

---

## III. Bayesian A/B testing

### 1. P(B > A) by Monte Carlo

The Beta update from Part II applies directly to the most common problem in products: the A/B test. The post [A/B testing and causal inference](#post-a-b-testing) analyzed a new checkout page with a 10% baseline and a hoped-for lift to 10.5%, using a z-test and confidence intervals. I reuse exactly that setting, but with my own simulated data: 20,000 users per group, true rates of 10% and 10.5%.

With a \(\text{Beta}(1, 1)\) prior for each group, the posteriors of \(p_A\) and \(p_B\) are two independent Beta distributions. The question "is B better than A?" becomes \(P(p_B > p_A \mid D)\). No closed form is needed: draw a million samples from each posterior and count.

But the probability of winning is not enough to make a decision. B might win with probability 80%, yet lose badly when it loses. So we also compute the **expected loss**: if we choose B and A is actually better, how many conversion points do we lose on average?

$$
\text{Loss}(B) = E\left[\max(p_A - p_B,\ 0) \mid D\right], \qquad \text{Loss}(A) = E\left[\max(p_B - p_A,\ 0) \mid D\right]
$$

```
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(2028)
n = 20_000                                   # per group
xa = rng.binomial(n, 0.100)                  # A: true rate 10%
xb = rng.binomial(n, 0.105)                  # B: true rate 10.5%

def bayes_ab(xa, na, xb, nb, draws=1_000_000):
    pa = rng.beta(1 + xa, 1 + na - xa, draws)   # Beta(1, 1) prior for each group
    pb = rng.beta(1 + xb, 1 + nb - xb, draws)
    return ((pb > pa).mean(),
            np.maximum(pa - pb, 0).mean(),      # expected loss if we choose B
            np.maximum(pb - pa, 0).mean(),      # expected loss if we choose A
            np.percentile(pb - pa, [2.5, 97.5]))

def z_test(xa, na, xb, nb):
    pa, pb = xa / na, xb / nb
    pool = (xa + xb) / (na + nb)
    z = (pb - pa) / np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    return 2 * (1 - NormalDist().cdf(abs(z)))

for xa_, na, xb_, nb in [(500, 5_000, 525, 5_000), (xa, n, xb, n)]:
    prob, loss_b, loss_a, ci = bayes_ab(xa_, na, xb_, nb)
    print(f"A {xa_}/{na}, B {xb_}/{nb}: p = {z_test(xa_, na, xb_, nb):.3f}, "
          f"P(B > A) = {prob:.3f}")
    print(f"   loss(B) = {loss_b:.3%}, loss(A) = {loss_a:.3%}, "
          f"95% CrI of B - A = [{ci[0]:.2%}, {ci[1]:.2%}]")
```

```text
A 500/5000, B 525/5000: p = 0.410, P(B > A) = 0.795
   loss(B) = 0.070%, loss(A) = 0.571%, 95% CrI of B - A = [-0.69%, 1.69%]
A 1994/20000, B 2101/20000: p = 0.078, P(B > A) = 0.961
   loss(B) = 0.005%, loss(A) = 0.540%, 95% CrI of B - A = [-0.06%, 1.13%]
```

The first line is the small 5,000-user test from the A/B testing post. The second is the simulated 20,000-user data.

### 2. Comparison with the frequentist result

**The 5,000-user test.** The A/B testing post concluded \(p = 0.41\), "it tells us almost nothing". Bayes says \(P(B > A) = 79.5\%\), which sounds strong. But the credible interval runs from −0.69 to +1.69 points, the same as the confidence interval in the earlier post, and the expected loss of choosing B is 0.07 points, above a "not worth worrying about" threshold such as 0.05 points. The two schools agree: there is not enough data.

**The 20,000-user test.** The z-test gives \(p = 0.078\), which misses the 0.05 threshold. Bayes gives \(P(B > A) = 96.1\%\). These two numbers are really the same evidence, said two ways: with a flat prior and large \(n\), \(P(B > A) \approx 1 - p_{\text{one-sided}}\), and \(p_{\text{one-sided}} = 0.078 / 2 = 0.039\).

The real difference is in **how the decision is made**:

- The frequentist asks: "Is there enough evidence to reject 'no difference'?" The answer is not yet, so we do not declare B the winner.
- Bayes with expected loss asks: "If we choose B and are wrong, how much do we lose?" The answer is 0.005 points, far below the 0.05 threshold. Choosing A and being wrong would cost 0.54 points. The sensible decision is to ship B.

Expected loss suits changes that are cheap and easy to reverse, such as a button color or an email subject line. For expensive or hard-to-undo changes, frequentist control of the type I error is still safer.

### 3. Peeking: what changes and what does not

The A/B testing post showed that checking the p-value 20 times raises the false positive rate from 5% to almost 25%. A common sales pitch says "Bayes is immune to peeking." That is half true.

**What does not change.** The posterior depends only on the data you have seen, not on when you planned to stop. Two people who both see 1,994/20,000 and 2,101/20,000 have the same posterior, even if one planned for 20,000 users and the other checked every day. The p-value is different, because it is computed over data that "could have happened" under the sampling plan.

**What does change.** If you use the rule "stop as soon as \(P(B > A) > 0.95\)", the rate of wrong claims still grows with the number of looks. Here are two scenarios, each with 10,000 tests and 20 looks:

```
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(5)
Phi = np.vectorize(NormalDist().cdf)
sims, n_total, looks = 10_000, 20_000, 20
a0, b0 = 100, 900                      # prior per group: around 10%, standard deviation ~1 point

def run(pa, pb):
    """Look 20 times, stop as soon as P(B > A) > 0.95."""
    step = n_total // looks
    xa = rng.binomial(step, pa[:, None], (sims, looks)).cumsum(axis=1)
    xb = rng.binomial(step, pb[:, None], (sims, looks)).cumsum(axis=1)
    n = step * np.arange(1, looks + 1)
    ma, mb = (a0 + xa) / (a0 + b0 + n), (a0 + xb) / (a0 + b0 + n)
    va = ma * (1 - ma) / (a0 + b0 + n + 1)
    vb = mb * (1 - mb) / (a0 + b0 + n + 1)
    prob = Phi((mb - ma) / np.sqrt(va + vb))     # normal approximation of P(B > A)
    return (prob > 0.95).any(axis=1)

# 1) A/A test: two identical groups
p = np.full(sims, 0.10)
print(f"A/A test:          B declared better in {run(p, p).mean():.1%} of tests")

# 2) The true rate of each group is drawn from the same prior used in the analysis
pa, pb = rng.beta(a0, b0, sims), rng.beta(a0, b0, sims)
stopped = run(pa, pb)
print(f"effects ~ prior:   stopped in {stopped.mean():.1%}, "
      f"B truly better in {(pb > pa)[stopped].mean():.1%} of them")
```

```text
A/A test:          B declared better in 15.5% of tests
effects ~ prior:   stopped in 38.8%, B truly better in 97.0% of them
```

(With \(n\) in the thousands, the Beta posteriors are almost normal, so I use a normal approximation of \(P(B > A)\) to simulate 200,000 looks quickly.)

These two results do not contradict each other:

- **A/A test:** when the two groups are identical, one look gives 4.7% wrong claims (I reran the code with `looks = 1`), and 20 looks give 15.5%. Bayes does not rescue the type I error rate.
- **Effects drawn from the prior:** when the real world matches what the prior describes, 97.0% of the tests that stopped early really had B better. The "95%" keeps its meaning even with peeking.

A continuous prior gives probability 0 to "the two groups are exactly identical". If in practice many changes have no effect, that prior is wrong, and the Bayesian guarantee goes with it. To look at results often, stop when \(\min(\text{Loss}(A), \text{Loss}(B))\) falls below a threshold, not on \(P(B > A)\). Then the wrong choices are mostly between two nearly equal options, so they cost very little.

---

## IV. Shrinkage: many small groups

### 1. The 30-shop problem

Part II showed that the prior helps most when data is scarce. The next problem has many groups with little data at once. An e-commerce marketplace wants to rank 30 new shops by click rate. Each shop has only 5 to 80 views. There are three ways to estimate:

- **No pooling:** each shop uses its own \(k_i / n_i\). A shop with 1 click in 5 views gets 20% and lands near the top of the list, purely by luck.
- **Complete pooling:** every shop uses the shared rate. Stable, but it erases the real differences between shops.
- **Partial pooling:** each shop starts from the shared level and is pulled away by its own data. Shops with a lot of data move far; shops with little data stay near the shared level.

The third option is exactly the Beta–Binomial model from Part II, with one change: the prior \(\text{Beta}(a, b)\) is not chosen by us but **learned from the 30 shops themselves**. This is called **empirical Bayes**.

### 2. Empirical Bayes in numpy

If each shop has \(\theta_i \sim \text{Beta}(a, b)\) and \(k_i \sim \text{Binomial}(n_i, \theta_i)\), then the probability of observing \(k_i\), after integrating out \(\theta_i\), has a closed form:

$$
P(k_i \mid a, b) = \binom{n_i}{k_i} \frac{B(a + k_i,\ b + n_i - k_i)}{B(a, b)}, \qquad B(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a + b)}
$$

We choose \((a, b)\) to maximize the product of these probabilities, with a simple grid over the mean \(a/(a+b)\) and the "strength" \(a + b\). `math.lgamma` is enough; no scipy needed:

```
import numpy as np
from math import lgamma

rng = np.random.default_rng(30)
true = rng.beta(8, 72, 30)              # true click rates of 30 shops, around 10%
n = rng.integers(5, 81, 30)             # each shop has only 5-80 views
k = rng.binomial(n, true)

def log_marginal(a, b):
    """log P(data | a, b) for the Beta-Binomial model (combinatorial constant dropped)."""
    return sum(lgamma(a + ki) + lgamma(b + ni - ki) - lgamma(a + b + ni)
               for ki, ni in zip(k, n)) + 30 * (lgamma(a + b) - lgamma(a) - lgamma(b))

# empirical Bayes: choose the (a, b) that makes the data most likely
grid = [(m * s, (1 - m) * s) for m in np.arange(0.02, 0.30, 0.0025)
        for s in np.exp(np.arange(0, 7, 0.05))]
a, b = max(grid, key=lambda ab: log_marginal(*ab))
print(f"fitted prior: Beta({a:.1f}, {b:.1f}), mean = {a / (a + b):.3f}, strength a + b = {a + b:.0f}")

raw = k / n
shrunk = (a + k) / (a + b + n)
pooled = k.sum() / n.sum()
for name, est in [("raw k/n", raw), ("pooled", np.full(30, pooled)), ("shrunk", shrunk)]:
    print(f"{name:>8}: mean abs error = {np.abs(est - true).mean():.4f}")

i = np.argmax(raw)
print(f"top raw shop: {k[i]}/{n[i]} = {raw[i]:.3f} -> shrunk {shrunk[i]:.3f} (true {true[i]:.3f})")
```

```text
fitted prior: Beta(9.4, 72.1), mean = 0.115, strength a + b = 81
 raw k/n: mean abs error = 0.0470
  pooled: mean abs error = 0.0292
  shrunk: mean abs error = 0.0235
top raw shop: 8/32 = 0.250 -> shrunk 0.153 (true 0.131)
```

The shrunk estimates have half the average error of the raw ones. They even beat complete pooling, because they keep the real differences between shops. The "number one" shop with 8/32 = 25% is pulled down to 15.3%, much closer to its true rate of 13.1%.

![Raw and shrunk click rates of 30 shops](assets/img/posts/thong-ke-bayes/shrinkage.svg "Figure 3. Each shop is a segment from the raw estimate (red ring) to the shrunk estimate (blue dot). The fewer views a shop has, the harder it is pulled toward the shared mean.")

### 3. Why shrinking works better

The shrinkage formula is still the weighted average from Part II:

$$
\hat{\theta}_i = w_i \cdot \frac{k_i}{n_i} + (1 - w_i) \cdot \frac{a}{a + b}, \qquad w_i = \frac{n_i}{n_i + a + b}
$$

With \(a + b = 81\), a shop with 20 views trusts its own data only 20%, while a shop with 80 views trusts it 50%. The shrunk estimate accepts a little **bias** (being pulled toward the mean) in exchange for much lower **variance**. For small groups, the variance of \(k/n\) is so large that this trade always pays off. This is the bias–variance trade-off; Part VI shows that regularization does exactly this.

Uses include ranking products with few ratings, conversion rates per ad keyword, and target encoding for categorical variables with many rare values.

### 4. From empirical Bayes to hierarchical models

Empirical Bayes uses **one** value of \((a, b)\), as if we knew the prior for sure. A **hierarchical model** puts a prior on \((a, b)\) itself and infers everything at once, so its intervals are more honest when there are few groups. It needs MCMC, usually through a library such as PyMC. The snippet below is a **PyMC illustration that was not run** for this post (PyMC is not installed in my environment):

```
import pymc as pm

with pm.Model() as shops:
    mean = pm.Beta("mean", 2, 18)                      # shared mean of the shops
    strength = pm.Exponential("strength", 1 / 50)      # a + b: how similar the shops are
    rate = pm.Beta("rate", alpha=mean * strength,
                   beta=(1 - mean) * strength, shape=30)
    pm.Binomial("clicks", n=n, p=rate, observed=k)
    idata = pm.sample(2_000, tune=1_000, chains=4)
```

Inside `pm.sample` is an MCMC algorithm. The next part writes the simplest version of one by hand.

---

## V. When there is no conjugate prior

### 1. Grid approximation

Beta–Binomial is neat because it is conjugate. But suppose we want to put the prior on the **log-odds** \(\eta = \log\frac{\theta}{1 - \theta}\) instead of on \(\theta\), for example \(\eta \sim \mathcal{N}(-2.2,\ 0.5^2)\), which means a rate around 10%. A normal prior on the log-odds is the usual choice in logistic regression, but it is **not** conjugate to the Binomial. The posterior is no longer a named distribution.

With one or two parameters, the simplest approach is a **grid**: compute \(\log p(D \mid \eta) + \log p(\eta)\) at a few thousand points, exponentiate, and divide by the sum. The hard integral in the denominator becomes a sum.

### 2. A hand-written Metropolis–Hastings sampler

A grid does not scale: 4,000 points per dimension means \(4000^{10}\) points for 10 parameters. **MCMC** (Markov chain Monte Carlo) solves this by wandering through parameter space so that the time spent in each region is proportional to the posterior. The simplest algorithm is random-walk **Metropolis–Hastings**:

1. At \(\eta\), propose \(\eta' = \eta + \text{step} \cdot \varepsilon\), with \(\varepsilon \sim \mathcal{N}(0, 1)\).
2. Accept \(\eta'\) with probability \(\min\left(1,\ \frac{p(\eta' \mid D)}{p(\eta \mid D)}\right)\). If not accepted, stay at \(\eta\).
3. Record the current position and repeat.

The key point is that step 2 only needs the **ratio** of two posteriors, so the denominator \(p(D)\) cancels. We never have to compute the integral.

```
import numpy as np

k, n = 9, 60
mu, sd = -2.2, 0.5                       # prior: log-odds ~ Normal(-2.2, 0.5), i.e. around 10%

def log_post(eta):                       # eta = log(theta / (1 - theta))
    theta = 1 / (1 + np.exp(-eta))
    return (k * np.log(theta) + (n - k) * np.log(1 - theta)
            - 0.5 * ((eta - mu) / sd) ** 2)

# 1) Grid: evaluate at 4001 points, then normalize
eta = np.linspace(-6, 2, 4001)
w = np.exp(log_post(eta) - log_post(eta).max())
w /= w.sum()
theta = 1 / (1 + np.exp(-eta))
cdf = np.cumsum(w)
print(f"grid: mean = {(w * theta).sum():.4f}, "
      f"95% interval = [{theta[np.searchsorted(cdf, 0.025)]:.4f}, "
      f"{theta[np.searchsorted(cdf, 0.975)]:.4f}]")

# 2) Metropolis-Hastings with a symmetric random-walk proposal
def metropolis(start, step, iters, rng):
    chain, cur, lp, acc = np.empty(iters), start, log_post(start), 0
    for t in range(iters):
        prop = cur + step * rng.normal()
        lp_prop = log_post(prop)
        if np.log(rng.random()) < lp_prop - lp:     # accept with probability min(1, ratio)
            cur, lp, acc = prop, lp_prop, acc + 1
        chain[t] = cur
    return chain, acc / iters

rng = np.random.default_rng(7)
chain, rate = metropolis(start=0.0, step=0.8, iters=20_000, rng=rng)
th = 1 / (1 + np.exp(-chain[2_000:]))               # drop the first 2,000 steps (burn-in)
print(f"MH:   mean = {th.mean():.4f}, "
      f"95% interval = [{np.percentile(th, 2.5):.4f}, {np.percentile(th, 97.5):.4f}], "
      f"acceptance = {rate:.2f}")
```

```text
grid: mean = 0.1315, 95% interval = [0.0730, 0.2072]
MH:   mean = 0.1322, 95% interval = [0.0735, 0.2104], acceptance = 0.42
```

Metropolis–Hastings matches the grid to the third decimal. The result is also close to the Beta(11, 69) posterior from Part II (mean 13.75%), because both priors describe the same "around 10%" belief in two different ways.

Here the prior is stated on \(\eta\) and we sample on \(\eta\), so no adjustment is needed. If the prior were stated on \(\theta\) while we sample on \(\eta\), we would have to add the log Jacobian \(\log \theta(1 - \theta)\). Forget it and the sampler still runs; the results are just wrong.

### 3. Has the chain converged?

MCMC always returns **a number**, even when the chain has not explored the whole posterior. So we must check:

- **Trace plot:** plot the value against the iteration. A good chain looks like a flat "hairy caterpillar" with no trend.
- **Acceptance rate:** a step that is too small is almost always accepted but moves very slowly. A step that is too large is almost always rejected and stands still. In one dimension, about 40–50% is reasonable.
- **R-hat:** run several chains from starting points far apart, then compare the variance between chains with the variance within each chain. If the chains have converged to the same distribution, R-hat is close to 1. The usual threshold is 1.01.
- **ESS** (effective sample size): consecutive draws in a chain are correlated, so 1,000 draws may carry the information of only a few dozen independent ones.

```
import numpy as np
# reuse log_post() and metropolis() from the previous code block

def r_hat(chains):
    """Gelman-Rubin: compare the variance between chains with the variance within each chain."""
    m, t = chains.shape
    W = chains.var(axis=1, ddof=1).mean()
    B = t * chains.mean(axis=1).var(ddof=1)
    return np.sqrt(((t - 1) / t * W + B / t) / W)

def ess(x):
    """Effective sample size: add up autocorrelations until they drop below 0.05."""
    x = x - x.mean()
    rho = np.correlate(x, x, "full")[len(x) - 1:] / (x @ x)
    cut = np.argmax(rho < 0.05)
    return len(x) / (1 + 2 * rho[1:cut].sum())

rng = np.random.default_rng(8)
starts = [-6.0, -4.0, 0.0, 2.0]                      # 4 starting points far apart
for step in [0.05, 0.8, 8.0]:
    runs = [metropolis(s, step, 2_000, rng) for s in starts]
    chains = np.array([c[1_000:] for c, _ in runs])  # keep the second half of each chain
    acc = np.mean([a for _, a in runs])
    total_ess = sum(ess(c) for c in chains)
    print(f"step = {step:>4}: acceptance = {acc:.2f}, R-hat = {r_hat(chains):.3f}, "
          f"ESS = {total_ess:.0f} / {chains.size}")
```

```text
step = 0.05: acceptance = 0.93, R-hat = 1.060, ESS = 52 / 4000
step =  0.8: acceptance = 0.41, R-hat = 1.001, ESS = 944 / 4000
step =  8.0: acceptance = 0.05, R-hat = 1.005, ESS = 166 / 4000
```

![Trace plots of four chains with two step sizes and a histogram compared with the grid](assets/img/posts/thong-ke-bayes/mh-trace.svg "Figure 4. Left: with step 0.05, the four chains drift very slowly and take hundreds of iterations to reach the high-posterior region; with step 0.8, they mix within a few dozen iterations. Right: a histogram of 18,000 draws matches the grid posterior.")

Step 0.05 is accepted 93% of the time, but R-hat is 1.06 and there are only 52 effective draws out of 4,000: the chain has not converged. Step 8 passes the R-hat check, but 95% of proposals are rejected, so the ESS is only 166. Step 0.8 is best on all three measures. The `ess` function above is simplified; ArviZ uses a stricter method. Modern libraries sample with **HMC/NUTS**, which uses the gradient of the log posterior to take long steps and is much more efficient with hundreds of parameters. The convergence checks stay the same.

---

## VI. The Bayesian view of machine learning

### 1. L2 regularization is a Gaussian prior

Priors and posteriors also sit inside familiar machine learning models, under other names. The post [From regression to multi-layer neural networks](#post-hoi-quy-den-mlp) showed that minimizing MSE is the same as maximizing the likelihood when the noise is normal. Now add a prior on the weights:

$$
y_i = x_i^\top w + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma^2), \qquad w \sim \mathcal{N}(0, \tau^2 I)
$$

Take the log of the posterior \(p(w \mid D) \propto p(D \mid w)\, p(w)\) and flip the sign:

$$
-\log p(w \mid D) = \frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - x_i^\top w)^2 + \frac{1}{2\tau^2} \lVert w \rVert^2 + \text{const}
$$

Multiply both sides by \(2\sigma^2\), a positive constant that does not move the minimum:

$$
\hat{w}_{\text{MAP}} = \arg\min_w \sum_{i=1}^{n} (y_i - x_i^\top w)^2 + \lambda \lVert w \rVert^2, \qquad \lambda = \frac{\sigma^2}{\tau^2}
$$

That is **ridge regression**. The point with the highest posterior is called the **MAP** (maximum a posteriori) estimate. The formula \(\lambda = \sigma^2 / \tau^2\) gives an intuitive reading: the noisier the data (large \(\sigma\)) or the tighter the prior (small \(\tau\)), the stronger the regularization. Replace the Gaussian prior with a Laplace prior and you get L1 (Lasso). The post [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau) mentioned this in one sentence. Here is the derivation.

A numpy check in three ways: the closed-form ridge solution, gradient descent on the negative log posterior, and the posterior mean of Bayesian linear regression:

```
import numpy as np

rng = np.random.default_rng(9)
n, d, sigma, tau = 30, 5, 1.0, 0.5
X = rng.normal(size=(n, d))
y = X @ rng.normal(0, tau, d) + rng.normal(0, sigma, n)
lam = sigma**2 / tau**2                              # lambda = 4

# 1) Ridge: closed-form solution
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)

# 2) MAP: gradient descent on -log posterior
w = np.zeros(d)
for _ in range(5_000):
    grad = -X.T @ (y - X @ w) / sigma**2 + w / tau**2
    w -= 0.01 * grad

# 3) Posterior mean (Bayesian linear regression)
Sigma = np.linalg.inv(X.T @ X / sigma**2 + np.eye(d) / tau**2)
w_mean = Sigma @ X.T @ y / sigma**2

w_ols = np.linalg.solve(X.T @ X, X.T @ y)
print("OLS:   ", w_ols.round(3))
print("ridge: ", w_ridge.round(3))
print("MAP:   ", w.round(3))
print("ridge == MAP:", np.allclose(w_ridge, w),
      "| ridge == posterior mean:", np.allclose(w_ridge, w_mean))
```

```text
OLS:    [-0.923  0.203 -0.698 -0.189  0.683]
ridge:  [-0.791  0.253 -0.587 -0.101  0.562]
MAP:    [-0.791  0.253 -0.587 -0.101  0.562]
ridge == MAP: True | ridge == posterior mean: True
```

Ridge and MAP coincide. The ridge coefficient vector is shorter than the OLS one (its length drops from 1.37 to 1.17): the prior pulls it toward 0, just as the shrinkage in Part IV pulls shops toward the shared mean. Individual coefficients do not have to shrink; here the second one even grows slightly, because the columns of X are not orthogonal. With a linear model and a Gaussian prior, the posterior is also Gaussian, so its mean and mode coincide. For a neural network they do not, and MAP is just one point in a much more complicated posterior.

### 2. From a point to a whole distribution: the posterior predictive

MAP throws away the most valuable part of Bayes: the uncertainty. For Bayesian linear regression, the posterior of \(w\) is \(\mathcal{N}(\mu, \Sigma)\) with \(\Sigma = (X^\top X / \sigma^2 + I / \tau^2)^{-1}\) and \(\mu = \Sigma X^\top y / \sigma^2\) (exactly `Sigma` and `w_mean` above). The prediction for a new point \(x_*\) averages over every possible \(w\):

$$
p(y_* \mid x_*, D) = \int p(y_* \mid x_*, w)\, p(w \mid D)\, dw = \mathcal{N}\left(x_*^\top \mu,\ \sigma^2 + x_*^\top \Sigma\, x_*\right)
$$

The predictive variance has two parts: \(\sigma^2\) is the noise in the data and never shrinks; \(x_*^\top \Sigma x_*\) is the uncertainty about the parameters, which shrinks with more data and **grows as \(x_*\) moves away from the data**:

```
import numpy as np

rng = np.random.default_rng(10)
sigma, tau = 0.5, 2.0
x = rng.uniform(0, 3, 12)                            # data only in [0, 3]
y = 1 + 0.8 * x + rng.normal(0, sigma, 12)
Phi = np.column_stack([np.ones_like(x), x])          # features: [1, x]

Sigma = np.linalg.inv(Phi.T @ Phi / sigma**2 + np.eye(2) / tau**2)
mu = Sigma @ Phi.T @ y / sigma**2

for x_new in [1.5, 3.0, 6.0, 10.0]:
    phi = np.array([1.0, x_new])
    mean = phi @ mu
    sd_w = np.sqrt(phi @ Sigma @ phi)                # uncertainty about the parameters
    sd = np.sqrt(sigma**2 + sd_w**2)                 # plus the noise in the data
    print(f"x = {x_new:>4}: mean = {mean:.2f}, sd from w = {sd_w:.2f}, predictive sd = {sd:.2f}")
```

```text
x =  1.5: mean = 1.93, sd from w = 0.15, predictive sd = 0.52
x =  3.0: mean = 3.22, sd from w = 0.25, predictive sd = 0.56
x =  6.0: mean = 5.80, sd from w = 0.69, predictive sd = 0.85
x = 10.0: mean = 9.23, sd from w = 1.31, predictive sd = 1.41
```

![The predictive band of Bayesian linear regression widens away from the data](assets/img/posts/thong-ke-bayes/posterior-predictive.svg "Figure 5. Inside the data range, the predictive standard deviation is close to the noise of 0.5. At x = 10 it is almost three times larger, because the model is unsure about the slope.")

A MAP-only model would report a standard deviation of 0.5 everywhere, even at \(x = 10\), where it has never seen data. The Bayesian model "knows that it does not know". This is the idea behind Gaussian processes, Bayesian neural networks, MC dropout and deep ensembles. For neural networks, the integral above can only be approximated, so the reported uncertainty still needs checking on real data.

---

## VII. Pitfalls, interview questions and summary

### 1. Choosing a prior and sensitivity analysis

A few principles:

- **Use weakly informative priors:** rule out absurd values, such as a 90% click rate, without forcing the result. The \(\text{Beta}(2, 18)\) prior, which weighs 20 observations, is an example.
- **State the prior in units people understand:** "weighs as much as 20 visits" is easier to check than "a = 2, b = 18".
- **Run a sensitivity analysis:** rerun with a few different priors and report the whole table. In Part II, after 60 visits, the three priors gave 16.1%, 13.8% and 26.5%. A spread that large means the conclusion depends on the prior, and we must say so. After 5,000 visits, the three priors gave 14.0%, 14.0% and 14.6%, and there was nothing left to argue about.
- **Prior predictive check:** generate fake data from the prior. If it produces shops with 70% conversion rates, the prior is wrong.

### 2. Reporting Bayesian results

A complete report should include:

1. The model and the prior, with the reason for choosing them.
2. The posterior mean or median, with a credible interval (say whether it is 90% or 95%).
3. The probability of what the business cares about, such as \(P(\text{lift} > 0.2 \text{ pp})\), not just \(P(B > A)\).
4. The expected loss, if there is a decision to make.
5. MCMC diagnostics: R-hat, ESS, number of chains.
6. A sensitivity analysis over priors.

And do not forget: every posterior probability holds **only if the model is right**. If the independence assumption is broken, for example when each user is counted many times, the posterior will be overconfident, exactly like the z-test.

### 3. Common interview questions

1. **How do credible intervals and confidence intervals differ?** Hint: a credible interval is a probability statement about the parameter, given the prior and the data. A confidence interval is a property of the procedure under repeated sampling.
2. **In an A/B test, what does P(B > A) = 0.96 mean? Should we ship?** Hint: the probability that B is better, under the chosen prior. Also look at the size of the lift and the expected loss. With a flat prior, this number is roughly 1 minus the one-sided p-value.
3. **Is Bayes immune to peeking?** Hint: the posterior does not depend on the stopping rule. But the rate of wrong claims when there is no real effect still grows. Stop on expected loss instead.
4. **How is L2 regularization related to Bayes?** Hint: ridge is the MAP estimate under a Gaussian prior, \(\lambda = \sigma^2 / \tau^2\). L1 corresponds to a Laplace prior.
5. **How do you rank products by rating when many products have only a few ratings?** Hint: shrinkage, with empirical Bayes or a hierarchical model, not ranking by the raw average.

### 4. Summary table

| Concept | Key idea | Common mistake |
| --- | --- | --- |
| Bayes' rule | Posterior is proportional to likelihood times prior | Ignoring the prior (base rate) |
| Conjugate prior | Beta + Binomial gives Beta, updated by addition | A prior far heavier than the data |
| Credible interval | Probability that the parameter is in the interval | Reading it as a confidence interval, or the reverse |
| P(B > A) | Sample from both posteriors and count | Ignoring the size of the effect |
| Expected loss | Average loss if we choose wrong | Not setting the threshold in advance |
| Peeking | The posterior does not change; the error rate does | Believing Bayes is fully immune |
| Shrinkage | Small groups are pulled toward the shared mean | Ranking by raw \(k/n\) |
| Grid | Exact for 1–2 parameters | Using it in many dimensions |
| Metropolis–Hastings | Only needs the posterior ratio | Not checking R-hat and ESS |
| MAP and ridge | L2 is a Gaussian prior, \(\lambda = \sigma^2 / \tau^2\) | Treating MAP as the whole posterior |
| Posterior predictive | Variance is noise plus parameter uncertainty | Reporting the same uncertainty everywhere |

Bayesian statistics does not replace frequentist statistics: with a flat prior and plenty of data, the two often give the same numbers. The value of Bayes is that it answers the question decision makers actually ask ("what is the probability that B is better?"), uses existing knowledge when data is scarce, and keeps the uncertainty. The price is that we must state the prior and check how much it affects the conclusion.
