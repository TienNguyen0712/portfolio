---
category: "dl"
date: { "vi": "08/12/2026", "en": "Dec 8, 2026" }
title: { "vi": "Mô hình sinh: VAE, GAN và diffusion", "en": "Generative models: VAEs, GANs and diffusion" }
description: { "vi": "Mô hình sinh học p(x) để tạo dữ liệu mới: autoencoder và VAE với reparameterization và ELBO, GAN với trò chơi minimax và mode collapse, diffusion với lịch nhiễu, đoán nhiễu và classifier-free guidance, so sánh ba họ, FID và giới hạn của nó, kèm code numpy trên dữ liệu đồ chơi.", "en": "Generative models learn p(x) to create new data: autoencoders and VAEs with reparameterization and the ELBO, GANs with the minimax game and mode collapse, diffusion with noise schedules, noise prediction and classifier-free guidance, a comparison of the three, FID and its limits, with numpy code on toy data." }
tags: { "vi": ["Học sâu", "Mô hình sinh", "VAE", "GAN", "Diffusion", "FID"], "en": ["Deep learning", "Generative models", "VAE", "GAN", "Diffusion", "FID"] }
views: 2
---

## Tổng quan

Hầu hết các bài trước trên blog nói về mô hình phân biệt: cho một bức ảnh, đoán nhãn. Bài này đi theo chiều ngược lại, sang mô hình sinh: mô hình tạo ra dữ liệu mới trông như dữ liệu thật, từ ảnh vẽ theo câu mô tả đến một đoạn văn do LLM viết. Câu hỏi chính của bài là các mô hình này học phân phối dữ liệu bằng cách nào, và vì sao mỗi cách học lại kéo theo một điểm yếu riêng: ảnh mờ, mode collapse hay sinh chậm.

Nếu bạn đã từng huấn luyện mạng nơ-ron cho bài toán phân loại, bài này cho bạn thấy phía bên kia hoạt động ra sao. Mình đi qua ba họ nổi tiếng nhất là VAE, GAN và diffusion, rồi so sánh chúng, xem cách đánh giá bằng FID và các rủi ro khi dùng. Thay vì chạy mạng lớn, mình dựng trực giác bằng dữ liệu đồ chơi một và hai chiều, và tự tính mọi con số bằng numpy. Các đoạn PyTorch chỉ để minh họa và được ghi rõ là không chạy.

---

## I. Mô hình sinh là gì

### 1. Phân biệt và sinh

Một mô hình **phân biệt** (discriminative) học \(p(y \mid x)\): biết \(x\), đoán \(y\). Nó chỉ cần biết ranh giới giữa các lớp. Một mô hình **sinh** (generative) học chính phân phối của dữ liệu, \(p(x)\), hoặc \(p(x \mid y)\) nếu có điều kiện. Phân biệt chó với mèo chỉ cần để ý tai và mõm; vẽ được một con mèo chưa từng tồn tại thì phải biết cả lông, mắt, ánh sáng và nền.

### 2. "Học p(x)" nghĩa là gì

Ta thường muốn một hoặc nhiều trong ba khả năng:

- **Lấy mẫu** (sampling): tạo \(x\) mới có cùng phân phối với dữ liệu thật.
- **Tính likelihood**: cho một \(x\), tính \(p(x)\), ví dụ để so sánh mô hình hay phát hiện điểm bất thường.
- **Biểu diễn**: một không gian ẩn (latent) gọn, nơi các điểm gần nhau là dữ liệu giống nhau.

Một Gaussian có đủ cả ba, nhưng ảnh 256 × 256 có gần 200.000 chiều, và ảnh thật nằm trên một "đa tạp" mỏng và cong trong không gian đó. Ta cần mạng nơ-ron để mô tả nó.

### 3. Ý tưởng chung: biến nhiễu thành dữ liệu

Cả ba họ cùng một mẹo: lấy mẫu từ một phân phối dễ, thường là \(\mathcal{N}(0, I)\), rồi dùng mạng nơ-ron biến nó thành dữ liệu. Chúng khác nhau ở **cách huấn luyện** mạng đó.

![Sơ đồ ba họ mô hình sinh](assets/img/posts/mo-hinh-sinh/families.svg "Hình 1. VAE nén x thành phân phối trên z rồi giải nén; GAN cho generator và discriminator đấu với nhau; diffusion thêm nhiễu từng bước rồi học cách gỡ nhiễu từng bước.")

LLM cũng là mô hình sinh, theo kiểu sinh từng token một. Mình quay lại chuyện này ở phần VII.

---

## II. Từ autoencoder đến VAE

Họ đầu tiên, VAE, xuất phát từ một mô hình quen thuộc hơn: autoencoder.

### 1. Autoencoder: nén tốt nhưng không sinh được

Một **autoencoder** gồm encoder nén \(x\) thành vector ngắn \(z\) và decoder dựng lại \(\hat{x}\) từ \(z\), huấn luyện bằng lỗi tái tạo \(\lVert x - \hat{x} \rVert^2\).

Không có gì ép các \(z\) nằm gọn gàng. Encoder có thể đặt ảnh số 1 ở một góc, số 7 ở góc xa, và giữa chúng là vùng trống decoder chưa từng thấy. Lấy ngẫu nhiên một \(z\) rồi giải mã thường ra rác. Autoencoder là bộ nén, chưa phải mô hình sinh.

### 2. VAE: encoder trả ra một phân phối

**Variational Autoencoder** (VAE, 2013) sửa hai chỗ:

- Encoder trả ra một phân phối \(q(z \mid x) = \mathcal{N}(\mu(x), \operatorname{diag}\sigma^2(x))\) thay vì một điểm. Mỗi ảnh chiếm một "đám mây" nhỏ trong không gian ẩn.
- Có một **phân phối tiên nghiệm** \(p(z) = \mathcal{N}(0, I)\), và loss phạt khi \(q(z \mid x)\) đi xa nó. Các đám mây bị kéo về gần gốc và chồng lên nhau, nên vùng trống biến mất.

Sinh dữ liệu mới: lấy \(z \sim \mathcal{N}(0, I)\) rồi chạy decoder.

### 3. Mẹo reparameterization

Muốn huấn luyện encoder bằng gradient descent, ta phải đạo hàm qua bước "lấy mẫu \(z\) từ \(\mathcal{N}(\mu, \sigma^2)\)". Lấy mẫu là phép ngẫu nhiên, không có đạo hàm theo \(\mu\) hay \(\sigma\).

Mẹo là viết lại: \(z = \mu + \sigma \cdot \varepsilon\) với \(\varepsilon \sim \mathcal{N}(0, 1)\). Phần ngẫu nhiên \(\varepsilon\) nằm ngoài, không phụ thuộc tham số. Còn \(z\) là hàm tất định, khả vi của \(\mu\) và \(\sigma\), nên backpropagation chạy qua được.

Code dưới kiểm tra mẹo này trên một bài toán có đáp án: \(z \sim \mathcal{N}(\mu, \sigma^2)\) và \(f(z) = z^2\), nên \(\mathbb{E}[f] = \mu^2 + \sigma^2\) và gradient đúng là \((2\mu, 2\sigma)\). Ta so với cách ước lượng không cần mẹo, gọi là **score function** hay REINFORCE.

```
import numpy as np

rng = np.random.default_rng(0)
mu, sigma = 1.5, 0.8          # tham số của q(z) = N(mu, sigma^2)
f = lambda z: z**2            # E[z^2] = mu^2 + sigma^2, nên gradient đúng là (2 mu, 2 sigma)

eps = rng.standard_normal(100_000)
z = mu + sigma * eps          # reparameterization: nhiễu nằm ngoài tham số

# Cách 1: đạo hàm xuyên qua z = mu + sigma * eps
g_mu_rep = 2 * z              # df/dz * dz/dmu
g_sig_rep = 2 * z * eps       # df/dz * dz/dsigma
# Cách 2: score function (REINFORCE), không cần đạo hàm f
g_mu_sf = f(z) * (z - mu) / sigma**2
g_sig_sf = f(z) * ((z - mu)**2 - sigma**2) / sigma**3

print(f"true gradient       : d/dmu = {2*mu:.3f}   d/dsigma = {2*sigma:.3f}")
for name, gm, gs in [("reparameterization", g_mu_rep, g_sig_rep), ("score function", g_mu_sf, g_sig_sf)]:
    print(f"{name:20s}: d/dmu = {gm.mean():.3f}   d/dsigma = {gs.mean():.3f}"
          f"   std per sample = ({gm.std():.2f}, {gs.std():.2f})")
```

```text
true gradient       : d/dmu = 3.000   d/dsigma = 1.600
reparameterization  : d/dmu = 2.999   d/dsigma = 1.598   std per sample = (1.60, 3.76)
score function      : d/dmu = 2.992   d/dsigma = 1.601   std per sample = (7.03, 14.36)
```

Cả hai cách đều ra trung bình đúng: 3,000 và 1,600. Khác biệt nằm ở **phương sai**: mỗi mẫu của score function dao động gấp khoảng 4 lần. Với mini-batch nhỏ, gradient nhiễu như vậy làm huấn luyện chậm và chập chờn. Score function vẫn có chỗ dùng khi \(z\) rời rạc và không viết lại được như trên, ví dụ trong học tăng cường.

### 4. ELBO = tái tạo − KL

Ta muốn cực đại \(\log p(x)\), nhưng \(p(x) = \int p(x \mid z) p(z) \, dz\) là tích phân trên mọi \(z\), không tính được. VAE cực đại một **cận dưới** của nó, gọi là ELBO (evidence lower bound):

$$
\log p(x) \ge \underbrace{\mathbb{E}_{q(z \mid x)}\left[\log p(x \mid z)\right]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\left(q(z \mid x) \,\Vert\, p(z)\right)}_{\text{regularization}}
$$

Khoảng cách giữa hai vế đúng bằng \(\mathrm{KL}(q(z \mid x) \Vert p(z \mid x))\), luôn không âm. Encoder càng xấp xỉ tốt posterior thật thì cận càng chặt.

Hai số hạng kéo về hai phía. Số hạng tái tạo muốn mỗi \(x\) có một \(z\) riêng, rõ ràng. Số hạng KL muốn mọi \(q(z \mid x)\) giống \(\mathcal{N}(0, I)\). Nếu decoder là Gaussian thì số hạng tái tạo chính là lỗi bình phương.

KL giữa hai Gaussian có **công thức đóng**. Với một chiều:

$$
\mathrm{KL}\left(\mathcal{N}(\mu_1, \sigma_1^2) \,\Vert\, \mathcal{N}(\mu_2, \sigma_2^2)\right) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$

Khi \(\mu_2 = 0, \sigma_2 = 1\) và cộng trên \(d\) chiều độc lập, ta được biểu thức quen thuộc của VAE: \(\frac{1}{2}\sum_j (\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1)\). Code dưới đối chiếu công thức với Monte Carlo, tức lấy trung bình \(\log q(x) - \log p(x)\) trên một triệu mẫu từ \(q\).

```
import numpy as np

rng = np.random.default_rng(1)

def kl_normal(mu1, s1, mu2=0.0, s2=1.0):
    # KL(N(mu1, s1^2) || N(mu2, s2^2)) theo công thức đóng
    return np.log(s2 / s1) + (s1**2 + (mu1 - mu2)**2) / (2 * s2**2) - 0.5

def log_pdf(x, mu, s):
    return -0.5 * np.log(2 * np.pi * s**2) - (x - mu)**2 / (2 * s**2)

for mu, s in [(0.0, 1.0), (1.0, 1.0), (0.0, 0.5), (2.0, 0.3)]:
    x = mu + s * rng.standard_normal(1_000_000)            # mẫu từ q
    mc = np.mean(log_pdf(x, mu, s) - log_pdf(x, 0.0, 1.0))  # E_q[log q(x) - log p(x)]
    print(f"q = N({mu}, {s}^2): closed form = {kl_normal(mu, s):.4f}   Monte Carlo = {mc:.4f}")

# Latent 3 chiều, posterior chéo: KL cộng theo từng chiều
mu = np.array([0.5, -1.0, 0.0])
log_var = np.array([-0.2, 0.3, -1.5])
kl_vae = 0.5 * np.sum(mu**2 + np.exp(log_var) - log_var - 1)
print(f"VAE KL term (3-D): {kl_vae:.4f} = sum of {kl_normal(mu, np.exp(0.5 * log_var)).round(4)}")
```

```text
q = N(0.0, 1.0^2): closed form = 0.0000   Monte Carlo = 0.0000
q = N(1.0, 1.0^2): closed form = 0.5000   Monte Carlo = 0.5017
q = N(0.0, 0.5^2): closed form = 0.3181   Monte Carlo = 0.3179
q = N(2.0, 0.3^2): closed form = 2.7490   Monte Carlo = 2.7493
VAE KL term (3-D): 1.0209 = sum of [0.1344 0.5249 0.3616]
```

Công thức và Monte Carlo khớp tới chữ số thứ ba. KL bằng 0 chỉ khi \(q\) trùng \(p\). Dời trung bình 1 đơn vị tốn 0,5; thu hẹp \(\sigma\) về 0,5 tốn 0,318 dù trung bình không đổi; \(\mathcal{N}(2;\, 0{,}3^2)\) tốn 2,749. Đó là cái giá encoder phải trả khi muốn "ghi nhớ" chính xác vị trí một ảnh: đám mây càng nhỏ và càng xa gốc thì càng đắt.

Đoạn dưới là **minh họa PyTorch, không chạy trong bài**: toàn bộ loss VAE chỉ vài dòng.

```
# minh họa PyTorch, không chạy trong bài
import torch
import torch.nn.functional as F

def vae_loss(x, encoder, decoder):
    mu, log_var = encoder(x)                           # mỗi cái có shape (batch, d)
    eps = torch.randn_like(mu)
    z = mu + torch.exp(0.5 * log_var) * eps            # reparameterization trick
    x_hat = decoder(z)
    recon = F.mse_loss(x_hat, x, reduction="sum") / x.shape[0]
    kl = 0.5 * torch.sum(mu**2 + log_var.exp() - log_var - 1) / x.shape[0]
    return recon + kl                                  # = -ELBO (tới một hằng số)
```

### 5. Vì sao ảnh từ VAE hay bị mờ

- **Decoder Gaussian lấy trung bình.** Lỗi bình phương nhỏ nhất khi \(\hat{x}\) là trung bình của mọi ảnh có thể ứng với \(z\), và trung bình của nhiều ảnh hơi lệch nhau là một ảnh nhòe.
- **Hợp lý cực đại phủ mọi mode.** Cực đại likelihood tương đương cực tiểu \(\mathrm{KL}(p_{\text{data}} \Vert p_{\text{model}})\), phạt rất nặng khi mô hình cho xác suất gần 0 ở chỗ có dữ liệu. Mô hình thà rải xác suất ra cả vùng giữa các mode. Phần III đo hiện tượng này bằng số.

*Xem thêm:* cross-entropy, hợp lý cực đại và vì sao chúng là một, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

---

## III. GAN: hai mạng đấu nhau

VAE sinh được dữ liệu nhưng ảnh hay bị mờ, như mục trên vừa giải thích. GAN đi theo một hướng khác hẳn.

### 1. Trò chơi minimax

**GAN** (Generative Adversarial Network, 2014) bỏ hẳn likelihood. **Generator** \(G\) biến nhiễu \(z\) thành mẫu giả \(G(z)\). **Discriminator** \(D\) nhận một mẫu và trả xác suất nó là thật. \(D\) muốn phân biệt đúng; \(G\) muốn lừa \(D\):

$$
\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}\left[\log D(x)\right] + \mathbb{E}_{z \sim p(z)}\left[\log\left(1 - D(G(z))\right)\right]
$$

Với \(G\) cố định, discriminator tốt nhất là \(D^*(x) = p_{\text{data}}(x) / (p_{\text{data}}(x) + p_g(x))\). Thay vào, phần của \(G\) bằng \(2 \cdot \mathrm{JS}(p_{\text{data}}, p_g) - \log 4\), với JS là Jensen–Shannon divergence. Về lý thuyết, GAN cực tiểu khoảng cách JS.

Ở đầu huấn luyện \(D\) thắng dễ, \(\log(1 - D(G(z)))\) bão hòa và gradient cho \(G\) gần bằng 0. Người ta cho \(G\) **cực đại \(\log D(G(z))\)** thay thế (non-saturating loss): cùng điểm cân bằng, gradient lúc đầu lớn hơn nhiều.

GAN không lấy trung bình như decoder Gaussian, nên ảnh thường sắc nét. Cái giá là hai vấn đề dưới đây.

### 2. Mode collapse

**Mode collapse** là khi generator chỉ sinh ra một vài kiểu mẫu, bỏ qua phần còn lại của dữ liệu, ví dụ huấn luyện trên chữ số viết tay mà chỉ ra số 1.

Để thấy độ đo khoảng cách quan trọng thế nào, mình làm một thí nghiệm nhỏ. Dữ liệu thật có hai mode hẹp ở −2 và +2. Mô hình chỉ là **một** Gaussian \(\mathcal{N}(m, s^2)\), nên không thể khớp hoàn hảo. Ta tìm \((m, s)\) tốt nhất theo ba độ đo: KL thuận \(\mathrm{KL}(p \Vert q)\) (chính là hợp lý cực đại, như VAE), KL ngược \(\mathrm{KL}(q \Vert p)\), và JS (như GAN lý tưởng). Mọi tích phân tính trên lưới điểm.

```
import numpy as np

x = np.linspace(-10, 10, 4001)
dx = x[1] - x[0]
normal = lambda x, m, s: np.exp(-(x - m)**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)
p = 0.5 * normal(x, -2, 0.3) + 0.5 * normal(x, 2, 0.3)     # dữ liệu thật: hai mode

def kl(a, b):
    return np.sum(a * (np.log(a + 1e-300) - np.log(b + 1e-300))) * dx

divs = {
    "forward KL(p||q)": lambda q: kl(p, q),
    "reverse KL(q||p)": lambda q: kl(q, p),
    "JS(p, q)": lambda q: 0.5 * kl(p, (p + q) / 2) + 0.5 * kl(q, (p + q) / 2),
}
# Mô hình chỉ có một Gaussian N(m, s^2): tìm (m, s) tốt nhất theo từng độ đo
ms, ss = np.linspace(-3, 3, 121), np.linspace(0.2, 3, 141)
for name, d in divs.items():
    vals = np.array([[d(normal(x, m, s)) for s in ss] for m in ms])
    i, j = np.unravel_index(vals.argmin(), vals.shape)
    q = normal(x, ms[i], ss[j])
    gap = np.sum(q[np.abs(x) < 1]) * dx                       # khối lượng q đặt vào vùng trống giữa hai mode
    print(f"{name:17s}: m = {ms[i]:+.2f}, s = {ss[j]:.2f}, value = {vals[i, j]:.3f}, mass in |x|<1 = {gap:.2f}")
print(f"real data mass in |x|<1 = {np.sum(p[np.abs(x) < 1]) * dx:.4f}")
```

```text
forward KL(p||q) : m = +0.00, s = 2.02, value = 1.215, mass in |x|<1 = 0.38
reverse KL(q||p) : m = +2.00, s = 0.30, value = 0.693, mass in |x|<1 = 0.00
JS(p, q)         : m = +2.00, s = 0.30, value = 0.216, mass in |x|<1 = 0.00
real data mass in |x|<1 = 0.0004
```

![Ba độ đo chọn ba cách khớp khác nhau](assets/img/posts/mo-hinh-sinh/divergences.svg "Hình 2. Khớp một Gaussian vào dữ liệu hai mode. KL thuận chọn N(0; 2,02²), phủ cả hai mode nhưng đặt 38% xác suất vào vùng trống. KL ngược và JS chọn N(2; 0,3²), khớp hoàn hảo một mode và bỏ mode kia.")

- **KL thuận phủ mode** (mode-covering): \(m = 0, s = 2{,}02\). Mô hình đặt 38% xác suất vào khoảng \((-1, 1)\), nơi dữ liệu thật chỉ có 0,04%. Đây là ảnh mờ của VAE: an toàn nhưng sinh nhiều mẫu "lưng chừng".
- **KL ngược và JS tìm mode** (mode-seeking): \(m = 2, s = 0{,}3\). Mẫu nào cũng trông thật, nhưng nửa dữ liệu bị bỏ. Đây là mode collapse thu nhỏ.

JS thật ra nằm giữa hai loại KL: khi mình nới độ lệch chuẩn mỗi mode từ 0,3 lên 0,5, JS chuyển sang phủ cả hai (\(m = 0\), \(s \approx 2{,}04\)). Nên đừng nói "GAN mode collapse vì JS". Nguyên nhân thường gặp hơn nằm ở **quá trình huấn luyện**: generator tìm được một kiểu mẫu lừa được \(D\) hiện tại và dồn hết vào đó; \(D\) học chặn kiểu đó; generator nhảy sang mode khác, và cứ thế đuổi nhau.

### 3. Vì sao huấn luyện GAN không ổn định

Huấn luyện thường là **cực tiểu** một hàm loss: đi xuống dốc rồi dừng ở đáy. GAN là tìm **điểm yên ngựa** của một trò chơi hai người, và gradient descent không được thiết kế cho việc đó.

Trò chơi nhỏ nhất cho thấy vấn đề: \(V(x, y) = x \cdot y\). Người thứ nhất chỉnh \(x\) để giảm \(V\), người thứ hai chỉnh \(y\) để tăng \(V\). Cân bằng duy nhất là \((0, 0)\). Cả hai cùng bước gradient với learning rate 0,1, xuất phát từ \((1, 1)\).

```
import numpy as np

# Trò chơi nhỏ nhất: G chỉnh x để giảm V = x*y, D chỉnh y để tăng V. Điểm cân bằng là (0, 0).
lr = 0.1
for mode in ("simultaneous", "alternating"):
    x, y = 1.0, 1.0
    radius = {}
    for t in range(1, 501):
        if mode == "simultaneous":
            x, y = x - lr * y, y + lr * x          # cả hai dùng giá trị cũ
        else:
            x = x - lr * y
            y = y + lr * x                         # D thấy x mới
        if t in (100, 200, 500):
            radius[t] = np.hypot(x, y)
    print(f"{mode:12s}: distance to equilibrium after 100/200/500 steps = "
          + ", ".join(f"{r:.2f}" for r in radius.values()))
print(f"start distance = {np.hypot(1, 1):.2f}, growth per simultaneous step = sqrt(1 + lr^2) = {np.sqrt(1 + lr**2):.5f}")
```

```text
simultaneous: distance to equilibrium after 100/200/500 steps = 2.33, 3.83, 17.02
alternating : distance to equilibrium after 100/200/500 steps = 1.39, 1.36, 1.41
start distance = 1.41, growth per simultaneous step = sqrt(1 + lr^2) = 1.00499
```

Khi cập nhật **đồng thời**, hai người xoay vòng quanh cân bằng và mỗi bước bị đẩy ra xa thêm hệ số \(\sqrt{1 + \eta^2}\): sau 500 bước, khoảng cách tăng từ 1,41 lên 17,02. Khi cập nhật **luân phiên**, quỹ đạo không nổ nhưng xoay mãi ở khoảng cách 1,4 và không bao giờ hội tụ. Generator và discriminator thật gặp đúng kiểu dao động này, trong không gian hàng triệu chiều.

Các mẹo giữ GAN ổn định gồm Wasserstein GAN (2017) với phạt gradient, spectral normalization để giới hạn độ dốc của \(D\), learning rate riêng cho \(G\) và \(D\), và lưu trung bình trượt (EMA) của trọng số generator.

---

## IV. Diffusion: thêm nhiễu rồi học cách gỡ

GAN cho ảnh sắc nét nhưng khó huấn luyện. Diffusion giữ được độ sắc nét mà vẫn huấn luyện ổn định, bằng cách biến việc sinh dữ liệu thành nhiều bước gỡ nhiễu nhỏ.

### 1. Quá trình thuận: biến dữ liệu thành nhiễu

Diffusion (dạng DDPM, 2020) bắt đầu từ một quá trình **cố định**, không có gì để học. Ở mỗi bước \(t = 1, \dots, T\), ta co dữ liệu lại một chút và cộng một chút nhiễu Gaussian:

$$
x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, I)
$$

\(\beta_t\) là **lịch nhiễu** (noise schedule), ví dụ tăng tuyến tính từ 0,0001 lên 0,02 qua \(T = 1000\) bước. Đặt \(\alpha_t = 1 - \beta_t\) và \(\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s\). Vì tổng các Gaussian độc lập vẫn là Gaussian, ta nhảy thẳng tới bước \(t\) được:

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
$$

\(\sqrt{\bar{\alpha}_t}\) là phần tín hiệu còn lại, \(\sqrt{1 - \bar{\alpha}_t}\) là phần nhiễu. Hai bình phương cộng lại bằng 1, nên dữ liệu đã chuẩn hóa về phương sai 1 thì \(x_t\) cũng giữ phương sai khoảng 1. Code dưới tính \(\bar{\alpha}_t\) và áp lên 4.000 điểm "hai mặt trăng" (two moons) đã chuẩn hóa.

```
import numpy as np

rng = np.random.default_rng(2)

def two_moons(n, noise=0.08):
    a = rng.uniform(0, np.pi, n)
    upper = rng.random(n) < 0.5
    pts = np.where(upper[:, None], np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)])
    pts = pts + noise * rng.standard_normal((n, 2))
    return (pts - pts.mean(0)) / pts.std(0)               # chuẩn hóa: trung bình 0, phương sai 1

T = 1000
betas = np.linspace(1e-4, 0.02, T)                        # lịch beta tuyến tính
alpha_bar = np.cumprod(1 - betas)                         # alpha_bar[t-1] ứng với bước t

x0 = two_moons(4000)
print("   t  alpha_bar  sqrt(ab)  sqrt(1-ab)    SNR    cov(x_t)")
for t in (1, 50, 100, 250, 500, 1000):
    ab = alpha_bar[t - 1]
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * rng.standard_normal(x0.shape)   # nhảy thẳng tới bước t
    c = np.cov(xt.T)
    print(f"{t:4d}  {ab:9.5f}  {np.sqrt(ab):8.4f}  {np.sqrt(1 - ab):10.4f}  {ab / (1 - ab):7.3g}"
          f"   [{c[0, 0]:.2f} {c[0, 1]:+.2f}; {c[1, 1]:.2f}]")
```

```text
   t  alpha_bar  sqrt(ab)  sqrt(1-ab)    SNR    cov(x_t)
   1    0.99990    0.9999      0.0100    1e+04   [1.00 -0.43; 1.00]
  50    0.97102    0.9854      0.1702     33.5   [1.00 -0.42; 1.00]
 100    0.89702    0.9471      0.3209     8.71   [1.03 -0.38; 1.01]
 250    0.52409    0.7239      0.6899      1.1   [0.97 -0.23; 0.99]
 500    0.07859    0.2803      0.9599   0.0853   [0.99 -0.05; 0.99]
1000    0.00004    0.0064      1.0000  4.04e-05   [0.99 -0.01; 0.99]
```

![Hai mặt trăng tan dần thành nhiễu](assets/img/posts/mo-hinh-sinh/forward-noise.svg "Hình 3. Cùng 500 điểm hai mặt trăng ở các bước t = 0, 100, 250, 500 và 1000. Ở t = 250 tín hiệu và nhiễu ngang nhau; ở t = 1000, ᾱ chỉ còn 4·10⁻⁵ và đám điểm là nhiễu Gaussian thuần.")

- Ở \(t = 100\), hệ số tín hiệu vẫn là 0,95 và hình hai mặt trăng còn rõ. Tỉ số tín hiệu trên nhiễu (SNR) \(\bar{\alpha}_t / (1 - \bar{\alpha}_t)\) là 8,7.
- Ở \(t = 250\), SNR khoảng 1: tín hiệu và nhiễu ngang nhau.
- Ở \(t = 1000\), \(\bar{\alpha}_t = 0{,}00004\). Hiệp phương sai giữa hai trục đi từ −0,43 (hình mặt trăng tạo tương quan) về −0,01: đám điểm đã thành \(\mathcal{N}(0, I)\).

Lịch tuyến tính làm tín hiệu biến mất khá sớm: ở \(t = 600\), hệ số tín hiệu chỉ còn 0,16. Lịch cosine giữ tín hiệu lâu hơn để các bước giữa có ích hơn.

### 2. Quá trình ngược: đoán nhiễu

Nếu đi ngược được từ \(x_T\) về \(x_0\), ta có mô hình sinh: lấy nhiễu thuần, gỡ dần. Với \(\beta_t\) nhỏ, mỗi bước ngược cũng xấp xỉ một Gaussian, và ta chỉ cần học **trung bình** của nó.

DDPM tham số hóa rất gọn: một mạng \(\varepsilon_\theta(x_t, t)\) nhìn \(x_t\) và đoán **nhiễu \(\varepsilon\)** đã được thêm vào. Loss chỉ là lỗi bình phương:

$$
\mathcal{L} = \mathbb{E}_{x_0, t, \varepsilon}\left[\lVert \varepsilon - \varepsilon_\theta(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \; t) \rVert^2\right]
$$

Biết nhiễu thì suy ra được bước lùi:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \varepsilon_\theta(x_t, t)\right) + \sqrt{\beta_t}\, z, \qquad z \sim \mathcal{N}(0, I)
$$

Đây là hồi quy có giám sát bình thường, không có trò chơi đối kháng nào, và đó là lý do chính khiến diffusion huấn luyện **ổn định** hơn GAN. Mạng thường là U-Net hoặc Transformer nhận thêm \(t\) làm đầu vào.

Đoán nhiễu cũng tương đương đoán **score**, tức gradient của log mật độ \(\nabla_x \log q_t(x)\), hướng về phía dữ liệu dày đặc hơn: \(\varepsilon_\theta \approx -\sqrt{1 - \bar{\alpha}_t}\, \nabla_x \log q_t(x)\).

Đoạn dưới là **minh họa PyTorch, không chạy trong bài**: một bước huấn luyện DDPM.

```
# minh họa PyTorch, không chạy trong bài
import torch
import torch.nn.functional as F

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alpha_bar = torch.cumprod(1 - betas, dim=0)

def train_step(model, x0, optimizer):
    t = torch.randint(0, T, (x0.shape[0],))                    # mỗi ảnh một bước t ngẫu nhiên
    eps = torch.randn_like(x0)
    ab = alpha_bar[t].view(-1, *[1] * (x0.dim() - 1))
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps                # nhảy thẳng tới bước t
    loss = F.mse_loss(model(xt, t), eps)                       # đoán lại nhiễu đã thêm
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

### 3. Thử quá trình ngược với "mạng" hoàn hảo

Để thấy quá trình ngược hoạt động mà không cần huấn luyện mạng, mình dùng dữ liệu một chiều là hỗn hợp hai Gaussian: 30% quanh −2 (độ lệch chuẩn 0,3) và 70% quanh 1,5 (độ lệch chuẩn 0,5). Thêm nhiễu vào hỗn hợp Gaussian vẫn ra hỗn hợp Gaussian:

$$
q_t(x) = \sum_k \pi_k \, \mathcal{N}\left(x;\; \sqrt{\bar{\alpha}_t}\,\mu_k,\; \bar{\alpha}_t s_k^2 + 1 - \bar{\alpha}_t\right)
$$

Nên ta tính được score **chính xác**, và từ đó \(\varepsilon\) chính xác: đúng thứ một mạng huấn luyện hoàn hảo sẽ học được. Ta bắt đầu từ 10.000 điểm nhiễu thuần và chạy 1000 bước ngược.

```
import numpy as np

rng = np.random.default_rng(3)
w, mu, sd = np.array([0.3, 0.7]), np.array([-2.0, 1.5]), np.array([0.3, 0.5])   # dữ liệu thật: hỗn hợp 2 Gaussian

T = 1000
betas = np.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alpha_bar = np.cumprod(alphas)

def eps_hat(x, t, comps=(0, 1)):
    # "Mạng" dự đoán nhiễu hoàn hảo: eps = -sqrt(1 - ab) * score của q_t(x)
    ab = alpha_bar[t]
    k = list(comps)
    m, v = np.sqrt(ab) * mu[k], ab * sd[k]**2 + (1 - ab)            # q_t vẫn là hỗn hợp Gaussian
    logr = np.log(w[k]) - 0.5 * np.log(v) - (x[:, None] - m)**2 / (2 * v)
    r = np.exp(logr - logr.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)                                     # xác suất hậu nghiệm của từng thành phần
    score = np.sum(r * -(x[:, None] - m) / v, axis=1)
    return -np.sqrt(1 - ab) * score

def sample(n, eps_fn=eps_hat):
    x = rng.standard_normal(n)                                       # bắt đầu từ nhiễu thuần
    for t in range(T - 1, -1, -1):
        mean = (x - betas[t] / np.sqrt(1 - alpha_bar[t]) * eps_fn(x, t)) / np.sqrt(alphas[t])
        x = mean + (np.sqrt(betas[t]) * rng.standard_normal(n) if t > 0 else 0)
    return x

x = sample(10_000)
for name, sel in [("left mode ", x < 0), ("right mode", x >= 0)]:
    print(f"{name}: share = {sel.mean():.3f}  mean = {x[sel].mean():+.3f}  std = {x[sel].std():.3f}")
print("target    : share = 0.300 / 0.700, mean = -2.000 / +1.500, std = 0.300 / 0.500")
```

```text
left mode : share = 0.305  mean = -2.002  std = 0.310
right mode: share = 0.695  mean = +1.516  std = 0.498
target    : share = 0.300 / 0.700, mean = -2.000 / +1.500, std = 0.300 / 0.500
```

Từ nhiễu thuần, 1000 bước gỡ nhiễu dựng lại đúng hỗn hợp: tỉ lệ 0,305/0,695 so với 0,3/0,7, trung bình và độ lệch chuẩn sai chưa tới 0,02. Cả hai mode đều có mặt, với đúng tỉ lệ. Diffusion kế thừa tính phủ mode của hợp lý cực đại (loss của nó là một ELBO được đánh trọng số lại), nhưng không mờ như VAE, vì mỗi bước chỉ cần gỡ một chút nhiễu.

![Quá trình ngược tái tạo hỗn hợp và tác dụng của guidance](assets/img/posts/mo-hinh-sinh/reverse-1d.svg "Hình 4. Trái: histogram 10.000 mẫu từ quá trình ngược khớp mật độ thật của hỗn hợp. Phải: mẫu có điều kiện lớp bên phải; guidance scale 7 đẩy mẫu xa lớp bên trái và thu hẹp nhẹ.")

Với mạng thật, \(\varepsilon_\theta\) chỉ xấp xỉ và sai số tích lũy qua các bước. Phần lớn công sức thiết kế diffusion nằm ở chỗ làm mạng đoán nhiễu tốt và giảm số bước.

### 4. Classifier-free guidance

Mô hình text-to-image cần sinh có điều kiện \(p(x \mid c)\), với \(c\) là câu mô tả. Ta đưa \(c\) vào mạng, \(\varepsilon_\theta(x_t, t, c)\). Khi huấn luyện, thỉnh thoảng (ví dụ 10% số lần) thay \(c\) bằng "rỗng" \(\varnothing\), để **cùng một mạng** biết cả dự đoán có điều kiện lẫn không điều kiện.

Khi sinh, **classifier-free guidance** (CFG) trộn hai dự đoán với hệ số \(w\):

$$
\tilde{\varepsilon} = \varepsilon_\theta(x_t, t, \varnothing) + w \left(\varepsilon_\theta(x_t, t, c) - \varepsilon_\theta(x_t, t, \varnothing)\right)
$$

\(w = 0\) là không điều kiện, \(w = 1\) là có điều kiện thường, \(w > 1\) là **đẩy quá đà** theo hướng "giống \(c\) hơn, khác phần còn lại hơn". Về mặt score, \(w > 1\) tương đương lấy mẫu từ \(p(x) \, p(c \mid x)^w\): làm sắc thêm xác suất mà một bộ phân loại ngầm nhận ra \(c\).

Thử trên hỗn hợp trên, coi mỗi thành phần là một lớp, điều kiện là "lớp bên phải". Vì biết chính xác cả hai score, CFG chỉ thêm vài dòng.

```
# tiếp nối đoạn code trên: dùng lại eps_hat và sample
# Điều kiện c = "lớp phải": mô hình có điều kiện chỉ thấy thành phần thứ 2
def guided(scale):
    def eps_fn(x, t):
        e_uncond, e_cond = eps_hat(x, t), eps_hat(x, t, comps=(1,))
        return e_uncond + scale * (e_cond - e_uncond)   # scale 0: không điều kiện, scale 1: có điều kiện thường
    return eps_fn

for scale in (1.0, 3.0, 7.0):
    x = sample(10_000, guided(scale))
    print(f"guidance scale {scale:3.1f}: mean = {x.mean():+.3f}  std = {x.std():.3f}  "
          f"in left mode = {np.mean(x < 0):.4f}")
```

```text
guidance scale 1.0: mean = +1.505  std = 0.500  in left mode = 0.0011
guidance scale 3.0: mean = +1.597  std = 0.476  in left mode = 0.0003
guidance scale 7.0: mean = +1.662  std = 0.477  in left mode = 0.0000
```

Với \(w = 1\), mẫu khớp đúng lớp bên phải: trung bình 1,505, độ lệch chuẩn 0,500, như \(\mathcal{N}(1{,}5;\, 0{,}5^2)\). Tăng \(w\) lên 3 rồi 7, trung bình bị đẩy tới 1,597 rồi 1,662, ra xa lớp bên trái, và độ lệch chuẩn giảm còn khoảng 0,48. Với ảnh cũng vậy: guidance cao cho ảnh **bám prompt hơn, "điển hình" hơn**, nhưng kém đa dạng và dễ bão hòa màu. Guidance là núm vặn đổi đa dạng lấy độ bám điều kiện.

### 5. Sinh nhanh hơn

Nhược điểm lớn nhất của diffusion là phải chạy mạng hàng trăm đến hàng nghìn lần cho một mẫu. Có ba hướng chính để giảm số lần chạy đó. Bộ lấy mẫu ít bước như **DDIM** (2020) đi theo quỹ đạo tất định và nhảy cách bước. **Latent diffusion** (2022) chạy diffusion trong không gian ẩn nhỏ của một autoencoder thay vì trên pixel; đây là ý tưởng nền của Stable Diffusion. Còn **chưng cất** (distillation) dạy một mạng học trò đi trong vài bước những gì mạng thầy đi trong nhiều bước.

---

## V. So sánh ba họ

Bảng dưới là xu hướng chung trên dữ liệu ảnh, không phải kết quả đo của bài này. Mỗi họ đều có biến thể vá điểm yếu của nó.

| Tiêu chí | VAE | GAN | Diffusion |
| --- | --- | --- | --- |
| Chất lượng mẫu | Thường mờ | Sắc nét | Sắc nét |
| Đa dạng, phủ mode | Tốt | Dễ mode collapse | Tốt |
| Ổn định khi huấn luyện | Ổn định, một loss | Khó, trò chơi hai người | Ổn định, hồi quy nhiễu |
| Tốc độ sinh | Một lần chạy decoder | Một lần chạy generator | Nhiều bước, chậm nhất |
| Likelihood | Cận dưới (ELBO) | Không có | Cận dưới, tính được |
| Không gian ẩn | Gọn, có nghĩa | Có, khó suy ngược từ x | Nhiễu cùng chiều với dữ liệu |

Diffusion hiện thống trị sinh ảnh và video chất lượng cao. GAN vẫn hữu ích khi cần sinh **rất nhanh**, ví dụ tăng độ phân giải theo thời gian thực. VAE ít khi dùng một mình để sinh ảnh, nhưng hay làm **bộ nén** cho latent diffusion.

---

## VI. Đánh giá mô hình sinh

Bảng trên chỉ là xu hướng chung. Muốn so hai mô hình cụ thể bằng con số, ta cần một cách đo.

### 1. Vì sao khó

Mô hình phân loại có nhãn để so; mô hình sinh thì không có "đáp án đúng" cho một con mèo mới. Ta phải so **hai tập mẫu**, thật và sinh. Một độ đo tốt phải bắt được cả **chất lượng** (từng mẫu trông thật không) lẫn **đa dạng** (tập mẫu có phủ đủ dữ liệu không).

### 2. FID

**Fréchet Inception Distance** (FID, 2017) đưa ảnh thật và ảnh sinh qua một mạng phân loại đã huấn luyện sẵn (Inception-v3), lấy vector đặc trưng ở tầng gần cuối, coi mỗi tập là một Gaussian và đo khoảng cách Fréchet giữa hai Gaussian:

$$
d^2 = \lVert \mu_r - \mu_g \rVert^2 + \operatorname{Tr}\left(\Sigma_r + \Sigma_g - 2\left(\Sigma_r^{1/2}\, \Sigma_g\, \Sigma_r^{1/2}\right)^{1/2}\right)
$$

Càng thấp càng tốt. Không có scipy, mình tính căn bậc hai ma trận bằng phân rã trị riêng. Để dễ nhìn, "đặc trưng" ở đây là chính tọa độ 2-D của hai mặt trăng, thay cho vector 2048 chiều của Inception.

```
import numpy as np

rng = np.random.default_rng(4)

def sqrtm_psd(S):
    vals, vecs = np.linalg.eigh(S)
    return (vecs * np.sqrt(np.clip(vals, 0, None))) @ vecs.T

def frechet(X, Y):
    # ||m1 - m2||^2 + Tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2)
    m1, m2 = X.mean(0), Y.mean(0)
    S1, S2 = np.atleast_2d(np.cov(X.T)), np.atleast_2d(np.cov(Y.T))
    r1 = sqrtm_psd(S1)
    return np.sum((m1 - m2)**2) + np.trace(S1 + S2 - 2 * sqrtm_psd(r1 @ S2 @ r1))

# Kiểm tra với 1 chiều: khoảng cách = (m1 - m2)^2 + (s1 - s2)^2
a, b = rng.normal(1, 2, (1_000_000, 1)), rng.normal(3, 0.5, (1_000_000, 1))
print(f"1-D check: {frechet(a, b):.3f} vs (1-3)^2 + (2-0.5)^2 = {4 + 1.5**2:.3f}")

def two_moons(n, noise=0.08, upper_only=False):
    t = rng.uniform(0, np.pi, n)
    upper = np.ones(n, bool) if upper_only else rng.random(n) < 0.5
    pts = np.where(upper[:, None], np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return pts + noise * rng.standard_normal((n, 2))

real = two_moons(5000)        # coi như "đặc trưng" của ảnh thật
fakes = {
    "good generator": two_moons(5000),
    "one moon only": two_moons(5000, upper_only=True),             # mode collapse
    "Gaussian, same moments": rng.multivariate_normal(real.mean(0), np.cov(real.T), 5000),
}
for name, F in fakes.items():
    print(f"{name:22s}: FD = {frechet(real, F):.4f}")

# Cùng một generator tốt, chỉ đổi số mẫu sinh ra
for n in (50, 500, 5000):
    fd = [frechet(real, two_moons(n)) for _ in range(100)]
    print(f"good generator, n = {n:4d}: mean FD over 100 runs = {np.mean(fd):.4f}")
```

```text
1-D check: 6.244 vs (1-3)^2 + (2-0.5)^2 = 6.250
good generator        : FD = 0.0001
one moon only         : FD = 0.5125
Gaussian, same moments: FD = 0.0001
good generator, n =   50: mean FD over 100 runs = 0.0248
good generator, n =  500: mean FD over 100 runs = 0.0029
good generator, n = 5000: mean FD over 100 runs = 0.0004
```

Kiểm tra một chiều khớp công thức \((m_1 - m_2)^2 + (s_1 - s_2)^2\) tới sai số lấy mẫu. Generator tốt cho khoảng cách gần 0; generator chỉ sinh một mặt trăng bị phạt rõ (0,5125).

![FID chỉ thấy trung bình và hiệp phương sai](assets/img/posts/mo-hinh-sinh/fid.svg "Hình 5. Trái: đặc trưng thật. Giữa: generator chỉ sinh một mặt trăng, khoảng cách 0,5125. Phải: một đám Gaussian có cùng trung bình và hiệp phương sai với dữ liệu thật, khoảng cách 0,0001, ngang generator hoàn hảo dù không có hình mặt trăng nào.")

### 3. Giới hạn của FID

- **Chỉ thấy hai moment.** Một đám Gaussian không có chút hình mặt trăng nào được 0,0001, ngang generator hoàn hảo. Đặc trưng Inception nhiều chiều làm vấn đề nhẹ hơn, nhưng bản chất vẫn vậy.
- **Phụ thuộc số mẫu.** Cùng một generator tốt, FID trung bình là 0,0248 với 50 mẫu, 0,0029 với 500 và 0,0004 với 5.000. FID bị chệch lên khi ít mẫu, nên chỉ so hai mô hình khi dùng **cùng số mẫu** và cùng tiền xử lý.
- **Phụ thuộc mạng đặc trưng.** Inception học trên ImageNet; với ảnh y tế hay vệ tinh, nó có thể bỏ qua chi tiết quan trọng.
- **Gộp chất lượng và đa dạng vào một số.** Các độ đo **precision và recall cho mô hình sinh** tách hai thứ này: precision hỏi bao nhiêu mẫu sinh nằm trong vùng dữ liệu thật, recall hỏi bao nhiêu dữ liệu thật được mẫu sinh phủ tới.
- **Không phát hiện học thuộc.** Mô hình chép y nguyên tập huấn luyện sẽ có FID rất đẹp.

### 4. Đánh giá bởi con người

Câu hỏi "ảnh có đẹp và đúng prompt không" vẫn cần người. Cách phổ biến là **so sánh cặp**: cùng một prompt, cho xem ảnh của hai mô hình, hỏi ảnh nào tốt hơn, rồi tính tỉ lệ thắng kèm khoảng tin cậy. Cần đủ nhiều prompt và trộn thứ tự trái phải.

---

## VII. LLM cũng là mô hình sinh

Một LLM là mô hình sinh **tự hồi quy** (autoregressive). Nó phân rã xác suất cả chuỗi bằng quy tắc nhân:

$$
p(x_1, \dots, x_n) = \prod_{i=1}^{n} p(x_i \mid x_1, \dots, x_{i-1})
$$

Mỗi thừa số là một softmax trên từ vựng, do một Transformer tính. So với ba họ trên:

- **Likelihood chính xác**, không phải cận dưới: huấn luyện bằng cross-entropy token kế tiếp chính là hợp lý cực đại, nên LLM cũng có xu hướng phủ mode.
- **Lấy mẫu tuần tự**: mỗi token một lần chạy mạng, chậm như diffusion. Temperature và top-p là núm vặn chất lượng và đa dạng, tương tự guidance.

*Xem thêm:* self-attention, mask nhân quả và cách Transformer sinh từng token, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

Mô hình text-to-image nối hai thế giới. Prompt đi qua một **text encoder** (thường là text encoder của CLIP, hoặc một mô hình ngôn ngữ như T5) thành chuỗi vector. Mạng khử nhiễu nhìn chuỗi đó qua cross-attention ở mỗi bước, và classifier-free guidance quyết định ảnh bám prompt chặt đến đâu.

*Xem thêm:* CLIP, học tương phản ảnh–chữ và zero-shot, trong bài [Thị giác máy tính sau CNN: detection, segmentation, ViT và CLIP](#post-thi-giac-may-tinh)

---

## VIII. Rủi ro

**Deepfake.** Ảnh, giọng nói và video giả người thật đã đủ tốt để lừa người xem. Các biện pháp gồm watermark ẩn trong mẫu sinh, chữ ký nguồn gốc nội dung gắn vào file, và bộ phát hiện ảnh giả. Không biện pháp nào kín: watermark có thể mất khi ảnh bị cắt hoặc nén, bộ phát hiện tụt hiệu năng khi gặp mô hình mới.

**Học thuộc dữ liệu huấn luyện.** Mô hình sinh có thể tái tạo gần y nguyên một số mẫu huấn luyện, nhất là mẫu **bị lặp nhiều lần** trong dữ liệu, gây rủi ro về quyền riêng tư và bản quyền. Cách giảm: khử trùng lặp dữ liệu trước khi huấn luyện, và kiểm tra mẫu sinh bằng cách tìm láng giềng gần nhất trong tập huấn luyện. FID không bắt được lỗi này.

**Thiên lệch.** Mô hình sinh tái tạo, đôi khi phóng đại, thiên lệch của dữ liệu web. Hãy đo trên các nhóm prompt có chủ đích trước khi đưa vào sản phẩm.

---

## IX. Câu hỏi phỏng vấn

**Vì sao VAE cần mẹo reparameterization?** Gợi ý: không đạo hàm được qua phép lấy mẫu; viết \(z = \mu + \sigma\varepsilon\) đưa phần ngẫu nhiên ra ngoài. Gradient có phương sai thấp hơn hẳn score function.

**ELBO gồm những gì, và hai số hạng kéo về đâu?** Gợi ý: tái tạo trừ KL tới prior. Tái tạo muốn \(z\) riêng cho từng \(x\); KL kéo mọi posterior về \(\mathcal{N}(0, I)\) để lấy mẫu từ prior có nghĩa.

**Mode collapse là gì, và vì sao huấn luyện GAN không ổn định?** Gợi ý: generator chỉ sinh vài kiểu mẫu. GAN tìm điểm yên ngựa chứ không cực tiểu một loss; gradient đồng thời có thể xoay vòng hoặc phân kỳ, như trò chơi \(x \cdot y\).

**Trong diffusion, vì sao nhảy thẳng tới \(x_t\) được, và mạng học gì?** Gợi ý: tổng Gaussian là Gaussian, \(x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\varepsilon\). Mạng đoán \(\varepsilon\), tương đương đoán score.

**Classifier-free guidance làm gì, tăng scale có hại gì?** Gợi ý: trộn dự đoán có và không điều kiện, \(w > 1\) đẩy về phía điều kiện. Bám prompt hơn nhưng kém đa dạng.

**FID đo gì và có giới hạn nào?** Gợi ý: khoảng cách Fréchet giữa hai Gaussian khớp trên đặc trưng Inception. Chỉ thấy hai moment, chệch theo số mẫu, không phát hiện học thuộc.

---

## X. Tóm tắt

| Chủ đề | Ý chính | Con số trong bài |
| --- | --- | --- |
| Reparameterization | z = μ + σε, gradient đi qua được | Độ lệch chuẩn mỗi mẫu 1,60 so với 7,03 của score function |
| ELBO, KL | Tái tạo trừ KL; KL hai Gaussian có công thức đóng | KL(N(2; 0,3²) ‖ N(0; 1)) = 2,749; Monte Carlo 2,7493 |
| Độ đo khoảng cách | KL thuận phủ mode; KL ngược và JS tìm mode | KL thuận đặt 38% xác suất vào vùng trống |
| GAN | Trò chơi minimax, dễ dao động | Cập nhật đồng thời: khoảng cách 1,41 thành 17,02 sau 500 bước |
| Diffusion thuận | x_t = √ᾱ · x₀ + √(1 − ᾱ) · ε | ᾱ ở t = 1000 là 0,00004 |
| Diffusion ngược | Đoán nhiễu, gỡ dần từ nhiễu thuần | Tỉ lệ hai mode 0,305/0,695 so với 0,3/0,7 |
| Guidance | Đẩy dự đoán về phía điều kiện | w = 7: trung bình 1,662, độ lệch chuẩn 0,477 |
| FID | Khoảng cách Fréchet giữa hai Gaussian đặc trưng | Gaussian cùng moment: 0,0001; thiếu một mode: 0,5125 |

<!-- EN -->

## Overview

Most earlier posts on this blog are about discriminative models: given an image, predict a label. This post goes the other way, to generative models: models that create new data that looks like real data, from images drawn from a text description to a paragraph written by an LLM. The main question is how these models learn the data distribution, and why each way of learning it comes with its own weakness: blurry images, mode collapse or slow sampling.

If you have trained neural networks for classification, this post shows you how the other side works. I walk through the three best-known families, VAEs, GANs and diffusion, then compare them and look at evaluation with FID and at the risks of using them. Instead of running large networks, I build intuition with one- and two-dimensional toy data and compute every number myself in numpy. The PyTorch snippets are illustrations only and are marked as not run.

---

## I. What is a generative model?

### 1. Discriminative and generative

A **discriminative** model learns \(p(y \mid x)\): given \(x\), predict \(y\). It only needs the boundary between classes. A **generative** model learns the distribution of the data itself, \(p(x)\), or \(p(x \mid y)\) if it is conditional. Telling dogs from cats only takes attention to ears and snouts; drawing a cat that never existed takes knowing fur, eyes, lighting and background too.

### 2. What "learning p(x)" means

We usually want one or more of three abilities:

- **Sampling**: create a new \(x\) with the same distribution as the real data.
- **Likelihood**: given an \(x\), compute \(p(x)\), for example to compare models or flag anomalies.
- **Representation**: a compact latent space where nearby points are similar data.

A Gaussian gives all three, but a 256 × 256 image has almost 200,000 dimensions, and real images lie on a thin, curved "manifold" inside that space. We need a neural network to describe it.

### 3. The shared idea: turn noise into data

All three families use the same trick: sample from an easy distribution, usually \(\mathcal{N}(0, I)\), and let a neural network turn it into data. They differ in **how that network is trained**.

![Diagram of the three generative model families](assets/img/posts/mo-hinh-sinh/families.svg "Figure 1. A VAE compresses x into a distribution over z and decodes it; a GAN pits a generator against a discriminator; diffusion adds noise step by step and learns to remove it step by step.")

LLMs are generative models too, of a different kind: they generate one token at a time. I come back to this in section VII.

---

## II. From autoencoders to VAEs

The first family, the VAE, grows out of a more familiar model: the autoencoder.

### 1. Autoencoders: good compression, no generation

An **autoencoder** has an encoder that compresses \(x\) into a short vector \(z\) and a decoder that rebuilds \(\hat{x}\) from \(z\), trained with the reconstruction error \(\lVert x - \hat{x} \rVert^2\).

Nothing forces the codes \(z\) to be tidy. The encoder may put images of the digit 1 in one corner and 7s in a far corner, with empty space between them that the decoder has never seen. Decoding a random \(z\) usually gives garbage. An autoencoder is a compressor, not yet a generative model.

### 2. VAE: the encoder outputs a distribution

The **Variational Autoencoder** (VAE, 2013) fixes two things:

- The encoder outputs a distribution \(q(z \mid x) = \mathcal{N}(\mu(x), \operatorname{diag}\sigma^2(x))\) instead of a point. Each image occupies a small "cloud" in latent space.
- There is a **prior** \(p(z) = \mathcal{N}(0, I)\), and the loss penalizes \(q(z \mid x)\) for drifting away from it. The clouds are pulled toward the origin and overlap, so the empty gaps disappear.

To generate new data: sample \(z \sim \mathcal{N}(0, I)\) and run the decoder.

### 3. The reparameterization trick

To train the encoder with gradient descent, we must differentiate through the step "sample \(z\) from \(\mathcal{N}(\mu, \sigma^2)\)". Sampling is random and has no derivative with respect to \(\mu\) or \(\sigma\).

The trick is to rewrite it: \(z = \mu + \sigma \cdot \varepsilon\) with \(\varepsilon \sim \mathcal{N}(0, 1)\). The randomness \(\varepsilon\) now sits outside and does not depend on the parameters. And \(z\) is a deterministic, differentiable function of \(\mu\) and \(\sigma\), so backpropagation can pass through.

The code below checks the trick on a problem with a known answer: \(z \sim \mathcal{N}(\mu, \sigma^2)\) and \(f(z) = z^2\), so \(\mathbb{E}[f] = \mu^2 + \sigma^2\) and the true gradient is \((2\mu, 2\sigma)\). We compare it with the estimator that needs no trick, called the **score function** estimator or REINFORCE.

```
import numpy as np

rng = np.random.default_rng(0)
mu, sigma = 1.5, 0.8          # parameters of q(z) = N(mu, sigma^2)
f = lambda z: z**2            # E[z^2] = mu^2 + sigma^2, so the true gradient is (2 mu, 2 sigma)

eps = rng.standard_normal(100_000)
z = mu + sigma * eps          # reparameterization: the noise sits outside the parameters

# Way 1: differentiate through z = mu + sigma * eps
g_mu_rep = 2 * z              # df/dz * dz/dmu
g_sig_rep = 2 * z * eps       # df/dz * dz/dsigma
# Way 2: score function (REINFORCE), no derivative of f needed
g_mu_sf = f(z) * (z - mu) / sigma**2
g_sig_sf = f(z) * ((z - mu)**2 - sigma**2) / sigma**3

print(f"true gradient       : d/dmu = {2*mu:.3f}   d/dsigma = {2*sigma:.3f}")
for name, gm, gs in [("reparameterization", g_mu_rep, g_sig_rep), ("score function", g_mu_sf, g_sig_sf)]:
    print(f"{name:20s}: d/dmu = {gm.mean():.3f}   d/dsigma = {gs.mean():.3f}"
          f"   std per sample = ({gm.std():.2f}, {gs.std():.2f})")
```

```text
true gradient       : d/dmu = 3.000   d/dsigma = 1.600
reparameterization  : d/dmu = 2.999   d/dsigma = 1.598   std per sample = (1.60, 3.76)
score function      : d/dmu = 2.992   d/dsigma = 1.601   std per sample = (7.03, 14.36)
```

Both give the right mean: 3.000 and 1.600. The difference is the **variance**: each score-function sample swings about 4 times as much. With small mini-batches, gradients that noisy make training slow and erratic. The score function still has its place when \(z\) is discrete and cannot be rewritten like this, for example in reinforcement learning.

### 4. ELBO = reconstruction − KL

We want to maximize \(\log p(x)\), but \(p(x) = \int p(x \mid z) p(z) \, dz\) is an integral over every \(z\) and cannot be computed. A VAE maximizes a **lower bound** on it, the ELBO (evidence lower bound):

$$
\log p(x) \ge \underbrace{\mathbb{E}_{q(z \mid x)}\left[\log p(x \mid z)\right]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\left(q(z \mid x) \,\Vert\, p(z)\right)}_{\text{regularization}}
$$

The gap between the two sides is exactly \(\mathrm{KL}(q(z \mid x) \Vert p(z \mid x))\), which is never negative. The better the encoder approximates the true posterior, the tighter the bound.

The two terms pull in opposite directions. The reconstruction term wants each \(x\) to have its own distinct \(z\). The KL term wants every \(q(z \mid x)\) to look like \(\mathcal{N}(0, I)\). With a Gaussian decoder, the reconstruction term is just the squared error.

The KL between two Gaussians has a **closed form**. In one dimension:

$$
\mathrm{KL}\left(\mathcal{N}(\mu_1, \sigma_1^2) \,\Vert\, \mathcal{N}(\mu_2, \sigma_2^2)\right) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$

With \(\mu_2 = 0, \sigma_2 = 1\) and a sum over \(d\) independent dimensions, we get the familiar VAE expression \(\frac{1}{2}\sum_j (\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1)\). The code below checks the formula against Monte Carlo, that is, the average of \(\log q(x) - \log p(x)\) over one million samples from \(q\).

```
import numpy as np

rng = np.random.default_rng(1)

def kl_normal(mu1, s1, mu2=0.0, s2=1.0):
    # KL(N(mu1, s1^2) || N(mu2, s2^2)) in closed form
    return np.log(s2 / s1) + (s1**2 + (mu1 - mu2)**2) / (2 * s2**2) - 0.5

def log_pdf(x, mu, s):
    return -0.5 * np.log(2 * np.pi * s**2) - (x - mu)**2 / (2 * s**2)

for mu, s in [(0.0, 1.0), (1.0, 1.0), (0.0, 0.5), (2.0, 0.3)]:
    x = mu + s * rng.standard_normal(1_000_000)            # samples from q
    mc = np.mean(log_pdf(x, mu, s) - log_pdf(x, 0.0, 1.0))  # E_q[log q(x) - log p(x)]
    print(f"q = N({mu}, {s}^2): closed form = {kl_normal(mu, s):.4f}   Monte Carlo = {mc:.4f}")

# 3-D latent, diagonal posterior: KL adds up over dimensions
mu = np.array([0.5, -1.0, 0.0])
log_var = np.array([-0.2, 0.3, -1.5])
kl_vae = 0.5 * np.sum(mu**2 + np.exp(log_var) - log_var - 1)
print(f"VAE KL term (3-D): {kl_vae:.4f} = sum of {kl_normal(mu, np.exp(0.5 * log_var)).round(4)}")
```

```text
q = N(0.0, 1.0^2): closed form = 0.0000   Monte Carlo = 0.0000
q = N(1.0, 1.0^2): closed form = 0.5000   Monte Carlo = 0.5017
q = N(0.0, 0.5^2): closed form = 0.3181   Monte Carlo = 0.3179
q = N(2.0, 0.3^2): closed form = 2.7490   Monte Carlo = 2.7493
VAE KL term (3-D): 1.0209 = sum of [0.1344 0.5249 0.3616]
```

The formula and Monte Carlo agree to the third digit. The KL is 0 only when \(q\) equals \(p\). Shifting the mean by 1 costs 0.5; shrinking \(\sigma\) to 0.5 costs 0.318 even with the mean unchanged; \(\mathcal{N}(2,\, 0.3^2)\) costs 2.749. That is the price the encoder pays to "remember" exactly where an image sits: the smaller the cloud and the farther from the origin, the more it costs.

Below is a **PyTorch illustration, not run in this post**: the whole VAE loss fits in a few lines.

```
# PyTorch illustration, not run in this post
import torch
import torch.nn.functional as F

def vae_loss(x, encoder, decoder):
    mu, log_var = encoder(x)                           # each has shape (batch, d)
    eps = torch.randn_like(mu)
    z = mu + torch.exp(0.5 * log_var) * eps            # reparameterization trick
    x_hat = decoder(z)
    recon = F.mse_loss(x_hat, x, reduction="sum") / x.shape[0]
    kl = 0.5 * torch.sum(mu**2 + log_var.exp() - log_var - 1) / x.shape[0]
    return recon + kl                                  # = -ELBO (up to a constant)
```

### 5. Why VAE samples are often blurry

- **A Gaussian decoder averages.** The squared error is smallest when \(\hat{x}\) is the average of all images that could match \(z\), and the average of many slightly shifted images is a blurry image.
- **Maximum likelihood covers every mode.** Maximizing likelihood is the same as minimizing \(\mathrm{KL}(p_{\text{data}} \Vert p_{\text{model}})\), which punishes the model hard for giving near-zero probability where data exists. The model would rather spread probability over the space between modes. Section III measures this with numbers.

*See also:* cross-entropy, maximum likelihood and why they are the same thing, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

---

## III. GANs: two networks in a contest

A VAE can generate data, but its images tend to be blurry, as the previous section explained. GANs take a completely different route.

### 1. The minimax game

A **GAN** (Generative Adversarial Network, 2014) drops likelihood altogether. A **generator** \(G\) turns noise \(z\) into a fake sample \(G(z)\). A **discriminator** \(D\) takes a sample and returns the probability that it is real. \(D\) wants to tell them apart; \(G\) wants to fool \(D\):

$$
\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}\left[\log D(x)\right] + \mathbb{E}_{z \sim p(z)}\left[\log\left(1 - D(G(z))\right)\right]
$$

For a fixed \(G\), the best discriminator is \(D^*(x) = p_{\text{data}}(x) / (p_{\text{data}}(x) + p_g(x))\). Plugging it in, the generator's objective becomes \(2 \cdot \mathrm{JS}(p_{\text{data}}, p_g) - \log 4\), where JS is the Jensen–Shannon divergence. In theory, a GAN minimizes the JS distance.

Early in training \(D\) wins easily, \(\log(1 - D(G(z)))\) saturates and the gradient for \(G\) is close to 0. In practice \(G\) **maximizes \(\log D(G(z))\)** instead (the non-saturating loss): same equilibrium, much larger gradients at the start.

A GAN does not average like a Gaussian decoder, so its images are usually sharp. The price is the two problems below.

### 2. Mode collapse

**Mode collapse** is when the generator produces only a few kinds of samples and ignores the rest of the data, for example a model trained on handwritten digits that only outputs 1s.

To see how much the choice of distance matters, I ran a small experiment. The real data has two narrow modes at −2 and +2. The model is a **single** Gaussian \(\mathcal{N}(m, s^2)\), so it cannot fit perfectly. We find the best \((m, s)\) under three measures: forward KL \(\mathrm{KL}(p \Vert q)\) (which is maximum likelihood, as in a VAE), reverse KL \(\mathrm{KL}(q \Vert p)\), and JS (as in an ideal GAN). All integrals are computed on a grid.

```
import numpy as np

x = np.linspace(-10, 10, 4001)
dx = x[1] - x[0]
normal = lambda x, m, s: np.exp(-(x - m)**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)
p = 0.5 * normal(x, -2, 0.3) + 0.5 * normal(x, 2, 0.3)     # real data: two modes

def kl(a, b):
    return np.sum(a * (np.log(a + 1e-300) - np.log(b + 1e-300))) * dx

divs = {
    "forward KL(p||q)": lambda q: kl(p, q),
    "reverse KL(q||p)": lambda q: kl(q, p),
    "JS(p, q)": lambda q: 0.5 * kl(p, (p + q) / 2) + 0.5 * kl(q, (p + q) / 2),
}
# The model is a single Gaussian N(m, s^2): find the best (m, s) under each divergence
ms, ss = np.linspace(-3, 3, 121), np.linspace(0.2, 3, 141)
for name, d in divs.items():
    vals = np.array([[d(normal(x, m, s)) for s in ss] for m in ms])
    i, j = np.unravel_index(vals.argmin(), vals.shape)
    q = normal(x, ms[i], ss[j])
    gap = np.sum(q[np.abs(x) < 1]) * dx                       # mass q puts in the empty gap between the modes
    print(f"{name:17s}: m = {ms[i]:+.2f}, s = {ss[j]:.2f}, value = {vals[i, j]:.3f}, mass in |x|<1 = {gap:.2f}")
print(f"real data mass in |x|<1 = {np.sum(p[np.abs(x) < 1]) * dx:.4f}")
```

```text
forward KL(p||q) : m = +0.00, s = 2.02, value = 1.215, mass in |x|<1 = 0.38
reverse KL(q||p) : m = +2.00, s = 0.30, value = 0.693, mass in |x|<1 = 0.00
JS(p, q)         : m = +2.00, s = 0.30, value = 0.216, mass in |x|<1 = 0.00
real data mass in |x|<1 = 0.0004
```

![Three divergences pick three different fits](assets/img/posts/mo-hinh-sinh/divergences.svg "Figure 2. Fitting one Gaussian to data with two modes. Forward KL picks N(0, 2.02²), covering both modes but putting 38% of its mass in the empty gap. Reverse KL and JS pick N(2, 0.3²), fitting one mode perfectly and dropping the other.")

- **Forward KL covers modes** (mode-covering): \(m = 0, s = 2.02\). The model puts 38% of its probability in \((-1, 1)\), where the real data has only 0.04%. This is the blurry VAE picture: safe, but many samples land "in between".
- **Reverse KL and JS seek a mode** (mode-seeking): \(m = 2, s = 0.3\). Every sample looks real, but half the data is dropped. This is mode collapse in miniature.

JS actually sits between the two KLs: when I widen each mode's standard deviation from 0.3 to 0.5, JS switches to covering both (\(m = 0\), \(s \approx 2.04\)). So do not say "GANs collapse because of JS". The more common cause is the **training process**: the generator finds one kind of sample that fools the current \(D\) and piles everything there; \(D\) learns to block it; the generator jumps to another mode, and the chase goes on.

### 3. Why GAN training is unstable

Ordinary training **minimizes** a loss: walk downhill and stop at the bottom. A GAN looks for a **saddle point** of a two-player game, and gradient descent was not designed for that.

The smallest game shows the problem: \(V(x, y) = x \cdot y\). Player one moves \(x\) to lower \(V\), player two moves \(y\) to raise \(V\). The only equilibrium is \((0, 0)\). Both take gradient steps with learning rate 0.1, starting from \((1, 1)\).

```
import numpy as np

# The smallest game: G moves x to lower V = x*y, D moves y to raise V. The equilibrium is (0, 0).
lr = 0.1
for mode in ("simultaneous", "alternating"):
    x, y = 1.0, 1.0
    radius = {}
    for t in range(1, 501):
        if mode == "simultaneous":
            x, y = x - lr * y, y + lr * x          # both use the old values
        else:
            x = x - lr * y
            y = y + lr * x                         # D sees the new x
        if t in (100, 200, 500):
            radius[t] = np.hypot(x, y)
    print(f"{mode:12s}: distance to equilibrium after 100/200/500 steps = "
          + ", ".join(f"{r:.2f}" for r in radius.values()))
print(f"start distance = {np.hypot(1, 1):.2f}, growth per simultaneous step = sqrt(1 + lr^2) = {np.sqrt(1 + lr**2):.5f}")
```

```text
simultaneous: distance to equilibrium after 100/200/500 steps = 2.33, 3.83, 17.02
alternating : distance to equilibrium after 100/200/500 steps = 1.39, 1.36, 1.41
start distance = 1.41, growth per simultaneous step = sqrt(1 + lr^2) = 1.00499
```

With **simultaneous** updates, the players circle the equilibrium and every step pushes them out by a factor of \(\sqrt{1 + \eta^2}\): after 500 steps the distance grows from 1.41 to 17.02. With **alternating** updates the orbit does not blow up, but it keeps circling at distance 1.4 and never converges. Real generators and discriminators hit exactly this kind of oscillation, in millions of dimensions.

Common ways to keep GANs stable include the Wasserstein GAN (2017) with a gradient penalty, spectral normalization to limit how steep \(D\) can be, separate learning rates for \(G\) and \(D\), and keeping an exponential moving average (EMA) of the generator weights.

---

## IV. Diffusion: add noise, then learn to remove it

GANs give sharp images but are hard to train. Diffusion keeps the sharpness and still trains stably, by turning generation into many small denoising steps.

### 1. The forward process: turning data into noise

Diffusion (in the DDPM form, 2020) starts from a **fixed** process with nothing to learn. At each step \(t = 1, \dots, T\), we shrink the data a little and add a little Gaussian noise:

$$
x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, I)
$$

\(\beta_t\) is the **noise schedule**, for example rising linearly from 0.0001 to 0.02 over \(T = 1000\) steps. Let \(\alpha_t = 1 - \beta_t\) and \(\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s\). Because a sum of independent Gaussians is still Gaussian, we can jump straight to step \(t\):

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
$$

\(\sqrt{\bar{\alpha}_t}\) is the signal that remains and \(\sqrt{1 - \bar{\alpha}_t}\) is the noise. Their squares add up to 1, so if the data is standardized to variance 1, \(x_t\) keeps a variance of about 1 too. The code below computes \(\bar{\alpha}_t\) and applies it to 4,000 standardized "two moons" points.

```
import numpy as np

rng = np.random.default_rng(2)

def two_moons(n, noise=0.08):
    a = rng.uniform(0, np.pi, n)
    upper = rng.random(n) < 0.5
    pts = np.where(upper[:, None], np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)])
    pts = pts + noise * rng.standard_normal((n, 2))
    return (pts - pts.mean(0)) / pts.std(0)               # standardize: mean 0, variance 1

T = 1000
betas = np.linspace(1e-4, 0.02, T)                        # linear beta schedule
alpha_bar = np.cumprod(1 - betas)                         # alpha_bar[t-1] belongs to step t

x0 = two_moons(4000)
print("   t  alpha_bar  sqrt(ab)  sqrt(1-ab)    SNR    cov(x_t)")
for t in (1, 50, 100, 250, 500, 1000):
    ab = alpha_bar[t - 1]
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * rng.standard_normal(x0.shape)   # jump straight to step t
    c = np.cov(xt.T)
    print(f"{t:4d}  {ab:9.5f}  {np.sqrt(ab):8.4f}  {np.sqrt(1 - ab):10.4f}  {ab / (1 - ab):7.3g}"
          f"   [{c[0, 0]:.2f} {c[0, 1]:+.2f}; {c[1, 1]:.2f}]")
```

```text
   t  alpha_bar  sqrt(ab)  sqrt(1-ab)    SNR    cov(x_t)
   1    0.99990    0.9999      0.0100    1e+04   [1.00 -0.43; 1.00]
  50    0.97102    0.9854      0.1702     33.5   [1.00 -0.42; 1.00]
 100    0.89702    0.9471      0.3209     8.71   [1.03 -0.38; 1.01]
 250    0.52409    0.7239      0.6899      1.1   [0.97 -0.23; 0.99]
 500    0.07859    0.2803      0.9599   0.0853   [0.99 -0.05; 0.99]
1000    0.00004    0.0064      1.0000  4.04e-05   [0.99 -0.01; 0.99]
```

![Two moons dissolving into noise](assets/img/posts/mo-hinh-sinh/forward-noise.svg "Figure 3. The same 500 two-moons points at steps t = 0, 100, 250, 500 and 1000. At t = 250 signal and noise are equal; at t = 1000, ᾱ is only 4·10⁻⁵ and the cloud is pure Gaussian noise.")

- At \(t = 100\), the signal factor is still 0.95 and the two moons are clearly visible. The signal-to-noise ratio (SNR) \(\bar{\alpha}_t / (1 - \bar{\alpha}_t)\) is 8.7.
- At \(t = 250\), the SNR is about 1: signal and noise are equal.
- At \(t = 1000\), \(\bar{\alpha}_t = 0.00004\). The covariance between the two axes goes from −0.43 (the moon shape creates correlation) to −0.01: the cloud has become \(\mathcal{N}(0, I)\).

The linear schedule destroys the signal fairly early: at \(t = 600\) the signal factor is only 0.16. A cosine schedule keeps the signal longer so the middle steps are more useful.

### 2. The reverse process: predicting the noise

If we could go backward from \(x_T\) to \(x_0\), we would have a generative model: take pure noise and remove it gradually. With small \(\beta_t\), each reverse step is also close to a Gaussian, and we only need to learn its **mean**.

DDPM uses a very compact parameterization: a network \(\varepsilon_\theta(x_t, t)\) looks at \(x_t\) and predicts the **noise \(\varepsilon\)** that was added. The loss is just a squared error:

$$
\mathcal{L} = \mathbb{E}_{x_0, t, \varepsilon}\left[\lVert \varepsilon - \varepsilon_\theta(\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon, \; t) \rVert^2\right]
$$

Knowing the noise gives the backward step:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \varepsilon_\theta(x_t, t)\right) + \sqrt{\beta_t}\, z, \qquad z \sim \mathcal{N}(0, I)
$$

This is ordinary supervised regression with no adversarial game, and that is the main reason diffusion trains more **stably** than a GAN. The network is usually a U-Net or a Transformer that also takes \(t\) as input.

Predicting the noise is also equivalent to predicting the **score**, the gradient of the log density \(\nabla_x \log q_t(x)\), which points toward denser data: \(\varepsilon_\theta \approx -\sqrt{1 - \bar{\alpha}_t}\, \nabla_x \log q_t(x)\).

Below is a **PyTorch illustration, not run in this post**: one DDPM training step.

```
# PyTorch illustration, not run in this post
import torch
import torch.nn.functional as F

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alpha_bar = torch.cumprod(1 - betas, dim=0)

def train_step(model, x0, optimizer):
    t = torch.randint(0, T, (x0.shape[0],))                    # a random step t per image
    eps = torch.randn_like(x0)
    ab = alpha_bar[t].view(-1, *[1] * (x0.dim() - 1))
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps                # jump straight to step t
    loss = F.mse_loss(model(xt, t), eps)                       # predict the noise that was added
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

### 3. Running the reverse process with a perfect "network"

To see the reverse process work without training a network, I use one-dimensional data from a mixture of two Gaussians: 30% around −2 (standard deviation 0.3) and 70% around 1.5 (standard deviation 0.5). Adding noise to a Gaussian mixture still gives a Gaussian mixture:

$$
q_t(x) = \sum_k \pi_k \, \mathcal{N}\left(x;\; \sqrt{\bar{\alpha}_t}\,\mu_k,\; \bar{\alpha}_t s_k^2 + 1 - \bar{\alpha}_t\right)
$$

So we can compute the score **exactly**, and from it the exact \(\varepsilon\): exactly what a perfectly trained network would learn. We start from 10,000 points of pure noise and run 1000 reverse steps.

```
import numpy as np

rng = np.random.default_rng(3)
w, mu, sd = np.array([0.3, 0.7]), np.array([-2.0, 1.5]), np.array([0.3, 0.5])   # real data: a mixture of 2 Gaussians

T = 1000
betas = np.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alpha_bar = np.cumprod(alphas)

def eps_hat(x, t, comps=(0, 1)):
    # A perfect noise "network": eps = -sqrt(1 - ab) * score of q_t(x)
    ab = alpha_bar[t]
    k = list(comps)
    m, v = np.sqrt(ab) * mu[k], ab * sd[k]**2 + (1 - ab)            # q_t is still a Gaussian mixture
    logr = np.log(w[k]) - 0.5 * np.log(v) - (x[:, None] - m)**2 / (2 * v)
    r = np.exp(logr - logr.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)                                     # posterior weight of each component
    score = np.sum(r * -(x[:, None] - m) / v, axis=1)
    return -np.sqrt(1 - ab) * score

def sample(n, eps_fn=eps_hat):
    x = rng.standard_normal(n)                                       # start from pure noise
    for t in range(T - 1, -1, -1):
        mean = (x - betas[t] / np.sqrt(1 - alpha_bar[t]) * eps_fn(x, t)) / np.sqrt(alphas[t])
        x = mean + (np.sqrt(betas[t]) * rng.standard_normal(n) if t > 0 else 0)
    return x

x = sample(10_000)
for name, sel in [("left mode ", x < 0), ("right mode", x >= 0)]:
    print(f"{name}: share = {sel.mean():.3f}  mean = {x[sel].mean():+.3f}  std = {x[sel].std():.3f}")
print("target    : share = 0.300 / 0.700, mean = -2.000 / +1.500, std = 0.300 / 0.500")
```

```text
left mode : share = 0.305  mean = -2.002  std = 0.310
right mode: share = 0.695  mean = +1.516  std = 0.498
target    : share = 0.300 / 0.700, mean = -2.000 / +1.500, std = 0.300 / 0.500
```

Starting from pure noise, 1000 denoising steps rebuild the mixture: shares of 0.305/0.695 against 0.3/0.7, with means and standard deviations off by less than 0.02. Both modes are present, in the right proportions. Diffusion inherits the mode covering of maximum likelihood (its loss is a reweighted ELBO), but it is not blurry like a VAE, because each step only has to remove a little noise.

![The reverse process rebuilds the mixture, and the effect of guidance](assets/img/posts/mo-hinh-sinh/reverse-1d.svg "Figure 4. Left: a histogram of 10,000 samples from the reverse process matches the true mixture density. Right: samples conditioned on the right class; guidance scale 7 pushes samples away from the left class and narrows them slightly.")

With a real network, \(\varepsilon_\theta\) is only approximate and errors build up over the steps. Most of the design effort in diffusion goes into making the network predict noise well and into cutting the number of steps.

### 4. Classifier-free guidance

A text-to-image model needs conditional generation \(p(x \mid c)\), where \(c\) is the text description. We feed \(c\) into the network, \(\varepsilon_\theta(x_t, t, c)\). During training, we sometimes (for example 10% of the time) replace \(c\) with an "empty" \(\varnothing\), so the **same network** learns both the conditional and the unconditional prediction.

At sampling time, **classifier-free guidance** (CFG) mixes the two predictions with a weight \(w\):

$$
\tilde{\varepsilon} = \varepsilon_\theta(x_t, t, \varnothing) + w \left(\varepsilon_\theta(x_t, t, c) - \varepsilon_\theta(x_t, t, \varnothing)\right)
$$

\(w = 0\) is unconditional, \(w = 1\) is plain conditional, and \(w > 1\) **overshoots** in the direction "more like \(c\), less like everything else". In terms of scores, \(w > 1\) amounts to sampling from \(p(x) \, p(c \mid x)^w\): it sharpens the probability that an implicit classifier recognizes \(c\).

Let us try it on the mixture above, treating each component as a class, with the condition "right class". Because both scores are known exactly, CFG takes only a few lines.

```
# continues the previous block: reuses eps_hat and sample
# Condition c = "right class": the conditional model only sees component 2
def guided(scale):
    def eps_fn(x, t):
        e_uncond, e_cond = eps_hat(x, t), eps_hat(x, t, comps=(1,))
        return e_uncond + scale * (e_cond - e_uncond)   # scale 0: unconditional, scale 1: plain conditional
    return eps_fn

for scale in (1.0, 3.0, 7.0):
    x = sample(10_000, guided(scale))
    print(f"guidance scale {scale:3.1f}: mean = {x.mean():+.3f}  std = {x.std():.3f}  "
          f"in left mode = {np.mean(x < 0):.4f}")
```

```text
guidance scale 1.0: mean = +1.505  std = 0.500  in left mode = 0.0011
guidance scale 3.0: mean = +1.597  std = 0.476  in left mode = 0.0003
guidance scale 7.0: mean = +1.662  std = 0.477  in left mode = 0.0000
```

With \(w = 1\), the samples match the right class: mean 1.505, standard deviation 0.500, like \(\mathcal{N}(1.5,\, 0.5^2)\). Raising \(w\) to 3 and then 7 pushes the mean to 1.597 and then 1.662, away from the left class, and the standard deviation drops to about 0.48. Images behave the same way: high guidance gives images that **follow the prompt more closely and look more "typical"**, but with less diversity and a tendency to oversaturated colors. Guidance is a dial that trades diversity for faithfulness to the condition.

### 5. Faster sampling

The biggest drawback of diffusion is running the network hundreds to thousands of times per sample. There are three main ways to cut that down. Samplers with fewer steps such as **DDIM** (2020) follow a deterministic path and can skip steps. **Latent diffusion** (2022) runs diffusion in the small latent space of an autoencoder instead of on pixels; this is the idea behind Stable Diffusion. **Distillation** trains a student network to cover in a few steps what the teacher covers in many.

---

## V. Comparing the three families

The table shows general trends on image data, not results measured in this post. Each family has variants that patch its weak spots.

| Criterion | VAE | GAN | Diffusion |
| --- | --- | --- | --- |
| Sample quality | Often blurry | Sharp | Sharp |
| Diversity, mode coverage | Good | Prone to mode collapse | Good |
| Training stability | Stable, one loss | Hard, two-player game | Stable, noise regression |
| Sampling speed | One decoder pass | One generator pass | Many steps, slowest |
| Likelihood | Lower bound (ELBO) | None | Lower bound, computable |
| Latent space | Compact, meaningful | Yes, hard to invert from x | Noise with the same size as the data |

Diffusion currently dominates high-quality image and video generation. GANs are still useful when generation must be **very fast**, for example real-time upscaling. VAEs are rarely used alone to generate images, but they often serve as the **compressor** for latent diffusion.

---

## VI. Evaluating generative models

The table above only shows general trends. To compare two specific models with numbers, we need a way to measure them.

### 1. Why it is hard

A classifier has labels to compare against; a generative model has no "right answer" for a new cat. We have to compare **two sets of samples**, real and generated. A good measure must capture both **quality** (does each sample look real?) and **diversity** (does the set cover the data?).

### 2. FID

The **Fréchet Inception Distance** (FID, 2017) passes real and generated images through a pretrained classifier (Inception-v3), takes the feature vector from a layer near the end, treats each set as a Gaussian and measures the Fréchet distance between the two Gaussians:

$$
d^2 = \lVert \mu_r - \mu_g \rVert^2 + \operatorname{Tr}\left(\Sigma_r + \Sigma_g - 2\left(\Sigma_r^{1/2}\, \Sigma_g\, \Sigma_r^{1/2}\right)^{1/2}\right)
$$

Lower is better. Without scipy, I compute the matrix square root with an eigendecomposition. To keep it visual, the "features" here are the 2-D two-moons coordinates themselves, standing in for Inception's 2048-dimensional vectors.

```
import numpy as np

rng = np.random.default_rng(4)

def sqrtm_psd(S):
    vals, vecs = np.linalg.eigh(S)
    return (vecs * np.sqrt(np.clip(vals, 0, None))) @ vecs.T

def frechet(X, Y):
    # ||m1 - m2||^2 + Tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2)
    m1, m2 = X.mean(0), Y.mean(0)
    S1, S2 = np.atleast_2d(np.cov(X.T)), np.atleast_2d(np.cov(Y.T))
    r1 = sqrtm_psd(S1)
    return np.sum((m1 - m2)**2) + np.trace(S1 + S2 - 2 * sqrtm_psd(r1 @ S2 @ r1))

# 1-D check: distance = (m1 - m2)^2 + (s1 - s2)^2
a, b = rng.normal(1, 2, (1_000_000, 1)), rng.normal(3, 0.5, (1_000_000, 1))
print(f"1-D check: {frechet(a, b):.3f} vs (1-3)^2 + (2-0.5)^2 = {4 + 1.5**2:.3f}")

def two_moons(n, noise=0.08, upper_only=False):
    t = rng.uniform(0, np.pi, n)
    upper = np.ones(n, bool) if upper_only else rng.random(n) < 0.5
    pts = np.where(upper[:, None], np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return pts + noise * rng.standard_normal((n, 2))

real = two_moons(5000)        # treat these as "features" of real images
fakes = {
    "good generator": two_moons(5000),
    "one moon only": two_moons(5000, upper_only=True),             # mode collapse
    "Gaussian, same moments": rng.multivariate_normal(real.mean(0), np.cov(real.T), 5000),
}
for name, F in fakes.items():
    print(f"{name:22s}: FD = {frechet(real, F):.4f}")

# The same good generator, only the number of generated samples changes
for n in (50, 500, 5000):
    fd = [frechet(real, two_moons(n)) for _ in range(100)]
    print(f"good generator, n = {n:4d}: mean FD over 100 runs = {np.mean(fd):.4f}")
```

```text
1-D check: 6.244 vs (1-3)^2 + (2-0.5)^2 = 6.250
good generator        : FD = 0.0001
one moon only         : FD = 0.5125
Gaussian, same moments: FD = 0.0001
good generator, n =   50: mean FD over 100 runs = 0.0248
good generator, n =  500: mean FD over 100 runs = 0.0029
good generator, n = 5000: mean FD over 100 runs = 0.0004
```

The one-dimensional check matches the formula \((m_1 - m_2)^2 + (s_1 - s_2)^2\) up to sampling error. A good generator gets a distance near 0; a generator that only produces one moon is clearly penalized (0.5125).

![FID only sees the mean and covariance](assets/img/posts/mo-hinh-sinh/fid.svg "Figure 5. Left: real features. Middle: a generator that only produces one moon, distance 0.5125. Right: a Gaussian blob with the same mean and covariance as the real data, distance 0.0001, as good as a perfect generator even though it has no moon shape at all.")

### 3. Limits of FID

- **It only sees two moments.** A Gaussian blob with no moon shape at all scores 0.0001, as well as a perfect generator. High-dimensional Inception features soften the problem, but the principle is the same.
- **It depends on the sample size.** For the same good generator, the average FID is 0.0248 with 50 samples, 0.0029 with 500 and 0.0004 with 5,000. FID is biased upward with few samples, so only compare two models with **the same number of samples** and the same preprocessing.
- **It depends on the feature network.** Inception was trained on ImageNet; for medical or satellite images it may ignore important details.
- **It folds quality and diversity into one number.** **Precision and recall for generative models** separate the two: precision asks how many generated samples fall in the region of real data, recall asks how much of the real data is covered by generated samples.
- **It does not detect memorization.** A model that copies the training set verbatim gets a very good FID.

### 4. Human evaluation

The question "is this image good, and does it match the prompt?" still needs people. A common approach is **pairwise comparison**: for the same prompt, show images from two models, ask which is better, and report the win rate with a confidence interval. Use enough prompts and randomize the left-right order.

---

## VII. LLMs are generative models too

An LLM is an **autoregressive** generative model. It factors the probability of a whole sequence with the chain rule:

$$
p(x_1, \dots, x_n) = \prod_{i=1}^{n} p(x_i \mid x_1, \dots, x_{i-1})
$$

Each factor is a softmax over the vocabulary, computed by a Transformer. Compared with the three families above:

- **Exact likelihood**, not a lower bound: training with next-token cross-entropy is maximum likelihood, so LLMs also tend to cover modes.
- **Sequential sampling**: one network pass per token, slow like diffusion. Temperature and top-p are dials for quality and diversity, similar to guidance.

*See also:* self-attention, causal masks and how a Transformer generates one token at a time, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

Text-to-image models connect the two worlds. The prompt goes through a **text encoder** (often CLIP's text encoder, or a language model such as T5) and becomes a sequence of vectors. The denoising network looks at that sequence through cross-attention at every step, and classifier-free guidance decides how closely the image follows the prompt.

*See also:* CLIP, contrastive image–text training and zero-shot, in [Computer vision after CNNs: detection, segmentation, ViT and CLIP](#post-thi-giac-may-tinh)

---

## VIII. Risks

**Deepfakes.** Fake images, voices and videos of real people are already good enough to fool viewers. Countermeasures include invisible watermarks in generated samples, content provenance signatures attached to files, and fake-image detectors. None is airtight: watermarks can be lost when an image is cropped or compressed, and detectors degrade on new generative models.

**Memorizing training data.** Generative models can reproduce some training samples almost verbatim, especially samples that are **duplicated many times** in the data, which creates privacy and copyright risks. To reduce it: deduplicate the data before training, and check generated samples by searching for their nearest neighbors in the training set. FID does not catch this.

**Bias.** Generative models reproduce, and sometimes amplify, the biases of web data. Measure on deliberately chosen groups of prompts before shipping to a product.

---

## IX. Interview questions

**Why does a VAE need the reparameterization trick?** Hint: you cannot differentiate through sampling; writing \(z = \mu + \sigma\varepsilon\) moves the randomness outside. The gradient has much lower variance than the score function estimator.

**What is in the ELBO, and where do its two terms pull?** Hint: reconstruction minus KL to the prior. Reconstruction wants a distinct \(z\) for each \(x\); the KL pulls every posterior toward \(\mathcal{N}(0, I)\) so that sampling from the prior makes sense.

**What is mode collapse, and why is GAN training unstable?** Hint: the generator only produces a few kinds of samples. A GAN looks for a saddle point instead of minimizing a loss; simultaneous gradient steps can circle or diverge, as in the game \(x \cdot y\).

**In diffusion, why can we jump straight to \(x_t\), and what does the network learn?** Hint: a sum of Gaussians is Gaussian, \(x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\varepsilon\). The network predicts \(\varepsilon\), which is equivalent to predicting the score.

**What does classifier-free guidance do, and what is the downside of a high scale?** Hint: it mixes the conditional and unconditional predictions, and \(w > 1\) pushes toward the condition. Better prompt adherence, less diversity.

**What does FID measure, and what are its limits?** Hint: the Fréchet distance between two Gaussians fitted to Inception features. It only sees two moments, is biased by sample size and does not detect memorization.

---

## X. Summary

| Topic | Key idea | Numbers in this post |
| --- | --- | --- |
| Reparameterization | z = μ + σε, gradients can pass through | Per-sample standard deviation 1.60 vs 7.03 for the score function |
| ELBO, KL | Reconstruction minus KL; KL between Gaussians has a closed form | KL(N(2, 0.3²) ‖ N(0, 1)) = 2.749; Monte Carlo 2.7493 |
| Divergences | Forward KL covers modes; reverse KL and JS seek a mode | Forward KL puts 38% of its mass in the empty gap |
| GAN | Minimax game, prone to oscillation | Simultaneous updates: distance 1.41 grows to 17.02 after 500 steps |
| Forward diffusion | x_t = √ᾱ · x₀ + √(1 − ᾱ) · ε | ᾱ at t = 1000 is 0.00004 |
| Reverse diffusion | Predict the noise, remove it gradually from pure noise | Mode shares 0.305/0.695 vs 0.3/0.7 |
| Guidance | Push the prediction toward the condition | w = 7: mean 1.662, standard deviation 0.477 |
| FID | Fréchet distance between two Gaussians of features | Gaussian with the same moments: 0.0001; one mode missing: 0.5125 |
