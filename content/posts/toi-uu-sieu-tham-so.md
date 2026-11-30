---
category: "ml"
date: { "vi": "05/12/2026", "en": "Dec 5, 2026" }
title: { "vi": "Tối ưu siêu tham số và theo dõi thí nghiệm", "en": "Hyperparameter tuning and experiment tracking" }
description: { "vi": "Tham số và siêu tham số, thiết kế validation và nested CV, grid search và random search, Bayesian optimization và TPE, không gian tìm kiếm, nhiễu khi chọn cấu hình tốt nhất và quy tắc một sai số chuẩn, rồi theo dõi thí nghiệm bằng sqlite3 và MLflow để kết quả tái lập được.", "en": "Parameters and hyperparameters, validation design and nested CV, grid and random search, Bayesian optimization and TPE, search spaces, selection noise and the one-standard-error rule, then experiment tracking with sqlite3 and MLflow so results can be reproduced." }
tags: { "vi": ["Học máy", "Siêu tham số", "Cross-validation", "MLOps"], "en": ["Machine learning", "Hyperparameters", "Cross-validation", "MLOps"] }
views: 2
---

## I. Tham số và siêu tham số

Gần như mô hình nào cũng có vài con số ta phải tự chọn trước khi huấn luyện, như độ mạnh regularization, learning rate hay số mẫu tối thiểu ở lá. Chọn sai thì mô hình kém, còn chọn "đúng" theo cách sai thì con số báo cáo đẹp hơn thực tế. Bài này đi qua cách chọn chúng mà không tự lừa mình: thiết kế validation và nested CV, grid search và random search, Bayesian optimization và TPE, không gian tìm kiếm, nhiễu khi chọn cấu hình tốt nhất, rồi cách ghi lại thí nghiệm để người khác chạy lại được.

Ví dụ xuyên suốt bài: một ứng dụng nghe nhạc theo gói tháng muốn biết khách nào sắp hủy gói (churn). Mình tự tạo dữ liệu cho bài này: 600 khách, 30 đặc trưng hành vi đã chuẩn hóa, khoảng 31% khách hủy. Chỉ 5 đặc trưng đầu có tín hiệu, 25 cột còn lại là nhiễu, và ta không biết trước cột nào có ích.

Mô hình đầu tiên là hồi quy logistic có phạt L2. Khi huấn luyện, ta tìm trọng số \(w\) bằng cách tối thiểu:

$$
\sum_{i=1}^{n} \ell\big(y_i, \sigma(w^\top x_i)\big) + \frac{\lambda}{2} \lVert w \rVert^2
$$

Ở đây có hai loại con số rất khác nhau:

- **Tham số** (parameter) là 31 trọng số trong \(w\). Thuật toán tối ưu tự tìm chúng từ dữ liệu huấn luyện.
- **Siêu tham số** (hyperparameter) là \(\lambda\). Ta phải chọn nó **trước** khi huấn luyện, và nó quyết định cách mô hình học.

| Mô hình | Tham số (học từ dữ liệu) | Siêu tham số (ta chọn) |
| --- | --- | --- |
| Logistic + L2 | Trọng số, hệ số chặn | Độ mạnh λ |
| Boosting cây | Ngưỡng chia và giá trị ở mỗi lá | Learning rate, số vòng, số mẫu tối thiểu ở lá, tỷ lệ lấy mẫu |
| Mạng nơ-ron | Trọng số các lớp | Learning rate, batch size, số lớp, dropout, weight decay |

Vì sao không học luôn \(\lambda\) trên tập huấn luyện? Vì trên dữ liệu đã thấy, mô hình ít bị ràng buộc nhất luôn có loss thấp nhất, nên tập huấn luyện luôn "chọn" \(\lambda = 0\). Ta cần dữ liệu mô hình **chưa thấy**, và cả bài xoay quanh việc dùng dữ liệu đó mà không tự lừa mình.

Đoạn code dưới tạo dữ liệu, cài hồi quy logistic bằng numpy (giải bằng phương pháp Newton), chia 360/120/120 cho train/validation/test và thử 17 giá trị \(\lambda\) trên thang log. Vì dữ liệu là giả lập, mình tạo thêm 50.000 khách "tương lai" để biết **điểm thật** của mỗi mô hình, thứ ngoài đời không bao giờ có.

```python
import numpy as np

def make_churn(n, seed):
    # 30 đặc trưng đã chuẩn hóa, chỉ 5 cột đầu có tín hiệu
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 30))
    logit = (-1.0 + 1.2 * X[:, 0] - 1.0 * X[:, 1] + 0.7 * X[:, 2]
             + 1.5 * (X[:, 3] > 0.5) - 0.8 * np.abs(X[:, 4]))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return X, y

def fit_logreg(X, y, lam):
    # hồi quy logistic + phạt L2, giải bằng Newton
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    R = lam * np.eye(len(w)); R[0, 0] = 0          # không phạt hệ số chặn
    for _ in range(20):
        p = 1 / (1 + np.exp(-Xb @ w))
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, Xb.T @ (p - y) + R @ w)
    return w

def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))

def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

X, y = make_churn(600, seed=4)
X_pop, y_pop = make_churn(50_000, seed=999)        # khách "tương lai"
tr, va, te = np.arange(360), np.arange(360, 480), np.arange(480, 600)
lams = np.logspace(-1, 3, 17)                       # 0.1 đến 1000

val = [log_loss(y[va], predict(fit_logreg(X[tr], y[tr], l), X[va])) for l in lams]
best = lams[np.argmin(val)]
w = fit_logreg(X[:480], y[:480], best)              # học lại trên train + val
print(f"churn rate = {y.mean():.3f}, best lam = {best:.1f}, val = {min(val):.3f}")
print(f"test = {log_loss(y[te], predict(w, X[te])):.3f}, true = {log_loss(y_pop, predict(w, X_pop)):.3f}")
```

```text
churn rate = 0.313, best lam = 10.0, val = 0.489
test = 0.517, true = 0.491
```

Validation chọn \(\lambda = 10\). Log-loss trên tập test là 0.517, còn điểm thật trên 50.000 khách là 0.491. Chênh 0.026 không phải lỗi: 120 khách là quá ít để đo log-loss chính xác. Điều cần nhớ suốt bài: **mọi điểm validation và test đều có nhiễu**, và nhiễu đó thường lớn hơn khác biệt giữa hai cấu hình tốt.

---

## II. Thiết kế validation

Phần I cho thấy siêu tham số phải được chọn trên dữ liệu mô hình chưa thấy. Phần này bàn cách tách ra phần dữ liệu đó, và điều gì xảy ra khi tách sai.

### 1. Ba tập, ba vai trò

Train để học tham số, validation để chọn siêu tham số, test để báo cáo **một lần**. Tỷ lệ chia và cách chia theo nhóm, theo thời gian đã có trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau). Mình chỉ nhấn mạnh: chọn xong thì **học lại trên train + validation** rồi mới chạm vào test, như đoạn code trên.

### 2. Chỉnh trên tập test: con số đẹp hơn, mô hình không tốt hơn

Nếu chọn \(\lambda\) theo điểm test rồi báo cáo luôn điểm đó thì sao? Mình lặp lại quy trình trên 200 bộ dữ liệu cùng quy luật, mỗi lần chọn \(\lambda\) theo validation (đúng) và theo test (sai), rồi ghi lại điểm test được báo cáo và điểm thật của mô hình đã chọn.

```python
res = {"val": [], "test": []}
for s in range(200):
    Xr, yr = make_churn(600, seed=100 + s)
    W = [fit_logreg(Xr[tr], yr[tr], l) for l in lams]
    v = [log_loss(yr[va], predict(w, Xr[va])) for w in W]
    t = [log_loss(yr[te], predict(w, Xr[te])) for w in W]
    for rule, i in [("val", np.argmin(v)), ("test", np.argmin(t))]:
        res[rule].append((t[i], log_loss(y_pop, predict(W[i], X_pop))))
for rule, r in res.items():
    rep, true = np.mean(r, axis=0)
    print(f"tune on {rule:4}: reported test = {rep:.4f}, true = {true:.4f}")
```

```text
tune on val : reported test = 0.5022, true = 0.4985
tune on test: reported test = 0.4942, true = 0.4988
```

Điểm thật của hai cách gần như bằng nhau (0.4985 và 0.4988): chọn theo test **không** cho mô hình tốt hơn. Cách đúng báo cáo 0.5022, lệch khỏi điểm thật chỉ vì nhiễu, lúc cao lúc thấp. Cách sai báo cáo 0.4942, thấp hơn điểm thật của chính nó một cách **có hệ thống**: ta đã nhặt phần may mắn của tập test vào kết quả.

Độ lạc quan ở đây chỉ khoảng 0.005 vì ta thử 17 giá trị gần nhau của **một** siêu tham số. Thử càng nhiều cấu hình khác nhau thì càng lạc quan; phần VI đo điều này với 150 cấu hình.

### 3. K-fold và nested cross-validation

Với 600 dòng, giữ riêng 120 dòng cho validation vừa phí vừa nhiễu. K-fold CV dùng mọi dòng để đánh giá: chia 5 phần, học trên 4 phần, chấm trên phần còn lại, rồi lấy trung bình.

*Xem thêm:* k-fold, stratified và group k-fold, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

Nhưng nếu dùng CV để **chọn** \(\lambda\), điểm CV của \(\lambda\) tốt nhất cũng là con số đã được chọn. Muốn vừa chọn vừa ước lượng trung thực mà không có tập test riêng, ta dùng **nested CV** (CV lồng nhau):

- **Vòng ngoài** chia dữ liệu thành 5 fold để ước lượng hiệu năng.
- Trong mỗi fold ngoài, **vòng trong** chạy CV 5-fold chỉ trên phần huấn luyện để chọn \(\lambda\), học lại với \(\lambda\) đó, rồi chấm **một lần** trên fold ngoài.

![Sơ đồ nested cross-validation](assets/img/posts/toi-uu-sieu-tham-so/nested-cv.svg "Hình 1. Nested CV: vòng trong chọn λ chỉ trên phần huấn luyện của mỗi fold ngoài, nên fold ngoài không bao giờ tham gia vào việc chọn")

Điểm nested CV ước lượng hiệu năng của **cả quy trình** "chọn \(\lambda\) bằng CV rồi học lại", không phải của một \(\lambda\) cụ thể. Mô hình đem dùng vẫn là mô hình chọn bằng CV thường trên toàn bộ dữ liệu.

```python
def kfold(n, k, seed):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)

def cv_loss(X, y, lam, k=5, seed=0):
    out = []
    for f in kfold(len(y), k, seed):
        m = np.ones(len(y), bool); m[f] = False
        out.append(log_loss(y[f], predict(fit_logreg(X[m], y[m], lam), X[f])))
    return np.array(out)

def tune(X, y):
    scores = [cv_loss(X, y, l).mean() for l in lams]
    return lams[np.argmin(scores)], min(scores)

def nested_cv(X, y, k=5, seed=1):
    out = []
    for f in kfold(len(y), k, seed):
        m = np.ones(len(y), bool); m[f] = False
        lam, _ = tune(X[m], y[m])                   # vòng trong chỉ thấy phần huấn luyện
        out.append(log_loss(y[f], predict(fit_logreg(X[m], y[m], lam), X[f])))
    return np.mean(out)

rows = []
for s in range(30):
    Xr, yr = make_churn(600, seed=500 + s)
    lam, flat = tune(Xr, yr)
    true = log_loss(y_pop, predict(fit_logreg(Xr, yr, lam), X_pop))
    rows.append((flat, nested_cv(Xr, yr), true))
flat, nest, true = np.mean(rows, axis=0)
print(f"flat CV = {flat:.4f}, nested CV = {nest:.4f}, true = {true:.4f}")
```

```text
flat CV = 0.4834, nested CV = 0.4837, true = 0.4830
```

Trung bình trên 30 bộ dữ liệu, ba con số gần như trùng nhau, khác với điều hay được khẳng định. Lý do: 17 giá trị của một siêu tham số trơn là cuộc tìm kiếm rất nhỏ, nên điểm CV tốt nhất gần như không bị thổi phồng. Thêm nữa, mô hình trong CV chỉ học trên 480 dòng nên hơi kém mô hình cuối học trên 600 dòng, và độ bi quan này bù cho chút lạc quan còn lại.

Nested CV cần thiết khi cuộc tìm kiếm lớn: nhiều siêu tham số, hàng trăm lần thử, hoặc có cả bước chọn đặc trưng bên trong, như phần VI sẽ cho thấy. Nó tốn khoảng 5 lần thời gian, nên quy tắc thực tế là: dữ liệu đủ lớn thì giữ tập test riêng, dữ liệu nhỏ mà tìm kiếm lớn thì dùng nested CV.

---

## III. Grid search và random search

Khi đã biết chấm điểm một cấu hình cho trung thực, câu hỏi tiếp theo là nên thử những cấu hình nào.

### 1. Mô hình thứ hai: boosting trên các cây một tầng

Hồi quy logistic chỉ có một siêu tham số. Để có bài toán khó hơn, mình cài thêm gradient boosting nhỏ: mỗi vòng thêm một cây một tầng (stump), khớp theo gradient và hessian của log-loss. Các siêu tham số là `lr` (learning rate), `min_leaf` (số mẫu tối thiểu ở lá), `subsample` (tỷ lệ dòng dùng mỗi vòng) và số vòng, cố định 150.

*Xem thêm:* boosting và các mô hình cây, trong bài [Từ một cây quyết định đến cả khu rừng: Decision Tree, Ensemble và SHAP](#post-ensemble-shap)

```python
def fit_stumps(X, y, lr, min_leaf, n_rounds=150, subsample=1.0, seed=0):
    rng = np.random.default_rng(seed)
    order = np.argsort(X.T, axis=1)                 # mỗi hàng: thứ tự sắp xếp một đặc trưng
    Xs = np.take_along_axis(X.T, order, 1)
    base = np.log(y.mean() / (1 - y.mean()))
    F, stumps = np.full(len(y), base), []
    for _ in range(n_rounds):
        p = 1 / (1 + np.exp(-F))
        m = (rng.random(len(y)) < subsample).astype(float)
        g, h = (p - y) * m, p * (1 - p) * m
        G, H, C = g[order].cumsum(1), h[order].cumsum(1), m[order].cumsum(1)
        Gt, Ht, Ct = G[:, -1:], H[:, -1:], C[:, -1:]
        gain = G**2 / (H + 1) + (Gt - G)**2 / (Ht - H + 1)
        gain[(C < min_leaf) | (Ct - C < min_leaf)] = -np.inf
        gain[:, -1] = -np.inf
        j, i = np.unravel_index(np.argmax(gain), gain.shape)
        thr = (Xs[j, i] + Xs[j, i + 1]) / 2
        a = -lr * G[j, i] / (H[j, i] + 1)
        b = -lr * (Gt[j, 0] - G[j, i]) / (Ht[j, 0] - H[j, i] + 1)
        stumps.append((j, thr, a, b))
        F += np.where(X[:, j] <= thr, a, b)
    return base, stumps

def predict_stumps(model, X):
    base, stumps = model
    F = np.full(len(X), base)
    for j, thr, a, b in stumps:
        F += np.where(X[:, j] <= thr, a, b)
    return 1 / (1 + np.exp(-F))
```

### 2. Cùng 9 lần thử, hai cách đặt điểm

**Grid search** chọn vài giá trị cho mỗi siêu tham số rồi thử mọi tổ hợp. **Random search** rút ngẫu nhiên mỗi siêu tham số từ một phân phối. Mình cho cả hai 9 lần thử trên `lr` và `min_leaf`, chấm trên tập validation:

- Grid: `lr` ∈ {0.01, 0.1, 1}, `min_leaf` ∈ {5, 20, 50}.
- Random: `lr` rút đều trên thang log từ 0.003 đến 1, `min_leaf` rút đều từ 1 đến 60. Lặp lại 30 lần với 30 seed để thấy random search dao động thế nào.

```python
def val_loss(p):
    return log_loss(y[va], predict_stumps(fit_stumps(X[tr], y[tr], **p), X[va]))

grid = [dict(lr=lr, min_leaf=ml) for lr in (0.01, 0.1, 1.0) for ml in (5, 20, 50)]
grid_best = min(val_loss(p) for p in grid)

rand_best = []
for s in range(30):
    rng = np.random.default_rng(s)
    trials = [dict(lr=10 ** rng.uniform(-2.5, 0), min_leaf=int(rng.integers(1, 61)))
              for _ in range(9)]
    rand_best.append(min(val_loss(p) for p in trials))
rand_best = np.array(rand_best)
print(f"grid 3x3       : best val = {grid_best:.4f}")
print(f"random 9 (x30) : median best = {np.median(rand_best):.4f}, "
      f"beats grid in {(rand_best < grid_best).sum()}/30")
print(f"random, seed 0 : best val = {rand_best[0]:.4f}")
```

```text
grid 3x3       : best val = 0.4929
random 9 (x30) : median best = 0.4902, beats grid in 25/30
random, seed 0 : best val = 0.4827
```

Random search thắng grid ở 25/30 lần, nhưng khoảng cách nhỏ: trung vị 0.4902 so với 0.4929. Grid ở đây khá may vì 0.1 nằm gần vùng tốt nhất của `lr`. Một grid trông cũng hợp lý như {0.003, 0.03, 0.3} thì không có điểm nào rơi vào vùng đó.

### 3. Vì sao random search thường thắng

Quét dày cả hai chiều cho thấy lý do. Trong vùng `lr` hợp lý (0.03 đến 0.2), đổi `min_leaf` từ 1 đến 60 chỉ làm validation loss đổi tối đa khoảng 0.02. Đổi `lr` từ 0.003 đến 1 làm loss đổi từ 0.17 đến 0.31 tùy `min_leaf`, lớn hơn khoảng 10 lần.

![Grid search và random search với 9 lần thử](assets/img/posts/toi-uu-sieu-tham-so/grid-vs-random.svg "Hình 2. Grid 3×3 chỉ thử 3 giá trị learning rate, chiều quan trọng nhất. Random search với cùng 9 lần thử chạm 9 giá trị khác nhau")

Đây là lập luận của Bergstra và Bengio (2012): trong nhiều bài toán, chỉ vài siêu tham số thật sự quan trọng, nhưng ta không biết trước là cái nào. Grid \(k \times k\) tốn \(k^2\) lần thử mà mỗi chiều chỉ được thử \(k\) giá trị. Random search với cùng số lần thử cho **mỗi** chiều \(k^2\) giá trị khác nhau. Chiều nào quan trọng, random search cũng phủ nó dày hơn. Với 4 hay 5 siêu tham số, khoảng cách càng rõ: grid 3 giá trị mỗi chiều cần \(3^5 = 243\) lần thử mà vẫn chỉ thử 3 giá trị `lr`.

Grid search vẫn có chỗ dùng: khi chỉ có một hoặc hai siêu tham số và mỗi lần thử rẻ, hoặc khi muốn vẽ cả bề mặt loss.

---

## IV. Bayesian optimization và TPE

### 1. Dùng kết quả cũ để chọn lần thử mới

Random search không học gì từ các lần thử trước: lần thứ 50 vẫn có thể rơi vào `lr` = 0.003 dù vùng đó đã tỏ ra tệ. **Bayesian optimization** lặp ba bước:

1. Xây một **mô hình thay thế** (surrogate) dự đoán điểm của cấu hình chưa thử, kèm độ bất định.
2. Chọn cấu hình tiếp theo bằng một **hàm thu nhận** (acquisition function), cân bằng giữa khai thác vùng đang tốt và khám phá vùng chưa biết. Phổ biến nhất là Expected Improvement: kỳ vọng cấu hình mới tốt hơn mức hiện tại bao nhiêu.
3. Chạy cấu hình đó, thêm kết quả vào lịch sử, lặp lại.

Bản kinh điển dùng Gaussian process làm mô hình thay thế, hợp với không gian liên tục ít chiều nhưng khó xử lý biến rời rạc và không gian có điều kiện.

### 2. TPE: so sánh vùng tốt và vùng xấu

TPE (Tree-structured Parzen Estimator, Bergstra và cộng sự, 2011) lật ngược câu hỏi. Nó chia các lần thử đã có thành nhóm **tốt** (ví dụ 25% điểm tốt nhất) và nhóm **còn lại**, rồi ước lượng hai mật độ:

- \(l(x)\): siêu tham số \(x\) thường nằm ở đâu trong nhóm tốt.
- \(g(x)\): siêu tham số \(x\) thường nằm ở đâu trong nhóm còn lại.

Cấu hình tiếp theo là nơi \(l(x)/g(x)\) lớn nhất: nơi lần thử tốt hay xuất hiện còn lần thử xấu thì hiếm. Mỗi siêu tham số có mật độ riêng nên TPE xử lý tự nhiên biến rời rạc, biến phân loại và không gian có điều kiện.

![Mật độ l(x) và g(x) của TPE theo learning rate](assets/img/posts/toi-uu-sieu-tham-so/tpe-densities.svg "Hình 3. Từ 40 lần thử ngẫu nhiên đầu tiên, TPE ước lượng mật độ learning rate của nhóm tốt và nhóm còn lại, rồi đề xuất nơi tỷ số l/g lớn nhất")

Hình 3 dùng 40 lần thử ngẫu nhiên đầu tiên ở phần VI. Nhóm tốt (10 lần thử) nằm trong khoảng `lr` từ 0.027 đến 0.16, nên TPE sẽ đề xuất các lần thử tiếp theo quanh đó.

### 3. Optuna, pruning và early stopping

Thực tế ta không tự cài TPE. Optuna là một thư viện phổ biến cho việc này và dùng TPE làm sampler mặc định. Đoạn dưới là **minh họa, mình không chạy** (môi trường của bài không có Optuna), dùng lại các hàm ở trên:

```python
import optuna

def objective(trial):
    params = {
        "lr": trial.suggest_float("lr", 1e-3, 1.0, log=True),
        "min_leaf": trial.suggest_int("min_leaf", 1, 60),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    }
    losses = []
    for step, f in enumerate(kfold(len(y), 5, seed=0)):
        m = np.ones(len(y), bool); m[f] = False
        model = fit_stumps(X[m], y[m], **params)
        losses.append(log_loss(y[f], predict_stumps(model, X[f])))
        trial.report(np.mean(losses), step)         # báo điểm trung gian sau mỗi fold
        if trial.should_prune():                    # tệ hơn trung vị các lần thử khác?
            raise optuna.TrialPruned()
    return np.mean(losses)

study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=0),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
)
study.optimize(objective, n_trials=100)
print(study.best_params, study.best_value)
```

Hai cơ chế tiết kiệm thời gian hay bị nhầm với nhau:

- **Early stopping** hoạt động **trong một lần thử**: dừng huấn luyện khi validation loss không còn giảm. Số vòng boosting hay số epoch nhờ đó được chọn tự động thay vì phải tìm.
- **Pruning** hoạt động **giữa các lần thử**: nếu điểm trung gian của một lần thử đã tệ hơn trung vị các lần thử trước ở cùng bước, bỏ luôn để dành tài nguyên. Successive halving và Hyperband là các phiên bản có hệ thống hơn.

*Xem thêm:* early stopping và lịch learning rate, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

Trong nghiên cứu sepsis trên MIMIC-IV, mình dùng Optuna với 40 lần thử, tối thiểu log-loss trong CV 5-fold trên giai đoạn 2008–10, rồi học lại và đóng băng mô hình.

*Xem thêm:* [Mô hình dự đoán tử vong sepsis suy giảm ra sao sau 12 năm? Kiểm định theo thời gian trên MIMIC-IV](#post-mo-hinh-suy-giam)

---

## V. Không gian tìm kiếm

Thuật toán tìm kiếm nào cũng chỉ tìm bên trong không gian ta đưa cho nó. Không gian đặt sai thang đo hoặc quá hẹp thì tìm kỹ đến đâu cũng bỏ lỡ vùng tốt.

### 1. Thang log cho learning rate và độ mạnh regularization

Learning rate 0.001 và 0.01 khác nhau nhiều như 0.1 và 1, vì thứ đáng so là tỷ lệ giữa hai giá trị. Rút đều `lr` trên [0.001, 1] thì xác suất rơi vào [0.1, 1] là \(0.9 / 0.999 \approx 90\%\), và chưa tới 1% rơi vào [0.001, 0.01]. Rút đều trên thang log thì mỗi bậc thập phân nhận 1/3 số lần thử. Vì vậy:

- Thang log: learning rate, \(\lambda\) của L1/L2, weight decay. Trong Optuna là `log=True`, trong numpy là `10 ** rng.uniform(a, b)` như ở trên.
- Thang tuyến tính: `subsample`, dropout, những thứ nằm trong khoảng hẹp như [0.5, 1].
- Số nguyên: `min_leaf`, độ sâu cây. Khoảng rộng như số nút ẩn 16 đến 1024 thì dùng thang log.

Tìm xong, hãy xem cấu hình tốt nhất có nằm sát biên không gian không. Nếu `lr` tốt nhất đúng bằng cận dưới, không gian quá hẹp và cần mở rộng.

### 2. Không gian có điều kiện

Một số siêu tham số chỉ có nghĩa khi siêu tham số khác nhận một giá trị nhất định: `momentum` chỉ dùng với SGD, không dùng với Adam. Ba cái bẫy thường gặp:

- **Tìm trên không gian phẳng.** Rút `momentum` cho cả lần thử dùng Adam thì phí lần thử, và thuật toán tưởng `momentum` có ảnh hưởng trong khi nó bị bỏ qua.
- **Chia lần thử không công bằng.** Nhánh SGD có 3 siêu tham số, nhánh Adam có 2. Chia đều số lần thử theo nhánh thì nhánh nhiều chiều hơn bị tìm thưa hơn.
- **Tìm riêng rẽ các siêu tham số phụ thuộc nhau.** `lr` tốt nhất phụ thuộc số vòng boosting và batch size. Cố định cái này rồi tìm cái kia dễ bỏ lỡ vùng tốt nằm chéo.

Trong Optuna, không gian có điều kiện viết bằng `if` trong hàm `objective`: chỉ gọi `trial.suggest_float("momentum", ...)` khi optimizer là SGD.

### 3. Bao nhiêu lần thử là đủ?

Với random search có một phép tính đơn giản. Gọi "vùng tốt" là 5% không gian có điểm tốt nhất. Xác suất **không** lần thử nào trong \(n\) lần rơi vào đó là \(0.95^n\). Muốn trúng ít nhất một lần với xác suất 95%, cần \(0.95^n \le 0.05\), tức \(n \ge 59\): gốc của lời khuyên "khoảng 60 lần thử ngẫu nhiên". Con số này không phụ thuộc số chiều, nhưng nhiều chiều thì vùng tốt thường chiếm tỷ lệ nhỏ hơn 5%.

Thực tế, mình đặt ngân sách theo thời gian và nhìn đường "điểm tốt nhất sau \(n\) lần thử". Khi đường này phẳng ra, thêm lần thử chủ yếu làm tăng một rủi ro khác: chọn nhầm nhờ may mắn.

---

## VI. Nhiễu khi chọn cấu hình tốt nhất

Phần V kết thúc ở rủi ro chọn nhầm một cấu hình chỉ vì nó gặp may. Phần này đo rủi ro đó.

### 1. Thử càng nhiều, điểm tốt nhất càng lạc quan

Mình chạy 150 lần thử ngẫu nhiên cho mô hình boosting trên 3 siêu tham số (`lr`, `min_leaf`, `subsample`), chấm bằng CV 5-fold trên toàn bộ 600 dòng. Mỗi lần thử còn được đo **điểm thật**: log-loss trung bình của 5 mô hình trong CV trên 50.000 khách tương lai, đúng đại lượng mà điểm CV ước lượng.

Sau đó giả lập "nếu chỉ chạy \(n\) lần thử": rút ngẫu nhiên \(n\) trong 150 lần, lấy lần có điểm CV tốt nhất, ghi lại điểm CV và điểm thật của nó. Lặp lại 2.000 lần cho mỗi \(n\).

```python
rng = np.random.default_rng(42)
trials = []
for t in range(150):
    p = dict(lr=10 ** rng.uniform(-2.5, 0), min_leaf=int(rng.integers(1, 61)),
             subsample=rng.uniform(0.5, 1.0))
    cv, true = [], []
    for f in kfold(len(y), 5, seed=0):              # mọi lần thử dùng cùng 5 fold
        m = np.ones(len(y), bool); m[f] = False
        model = fit_stumps(X[m], y[m], **p)
        cv.append(log_loss(y[f], predict_stumps(model, X[f])))
        true.append(log_loss(y_pop, predict_stumps(model, X_pop)))
    trials.append((np.mean(cv), np.mean(true)))
trials = np.array(trials)

rng = np.random.default_rng(1)
for n in [1, 5, 10, 30, 100, 150]:
    picks = [rng.choice(150, n, replace=False) for _ in range(2000)]
    best = np.array([p[np.argmin(trials[p, 0])] for p in picks])
    cv_b, true_b = trials[best, 0].mean(), trials[best, 1].mean()
    print(f"n = {n:>3}: best CV = {cv_b:.4f}, true = {true_b:.4f}, optimism = {true_b - cv_b:.4f}")
```

```text
n =   1: best CV = 0.5515, true = 0.5533, optimism = 0.0018
n =   5: best CV = 0.4914, true = 0.4968, optimism = 0.0054
n =  10: best CV = 0.4837, true = 0.4901, optimism = 0.0064
n =  30: best CV = 0.4789, true = 0.4863, optimism = 0.0074
n = 100: best CV = 0.4764, true = 0.4850, optimism = 0.0085
n = 150: best CV = 0.4756, true = 0.4844, optimism = 0.0088
```

Với \(n = 1\), điểm CV và điểm thật chênh 0.0018. Đó chỉ là may rủi của chính bộ 600 dòng này, chung cho mọi cấu hình. Khi \(n\) tăng, khoảng chênh tăng dần đến 0.0088 ở \(n = 150\). Phần tăng thêm đó đến từ việc **chọn**: cấu hình đứng đầu thường là cấu hình được các fold "ưu ái".

Điểm thật của cấu hình được chọn vẫn giảm khi thử thêm, nên thử thêm vẫn có ích, chỉ ít hơn mức điểm CV cho thấy. Từ 10 lên 150 lần thử, điểm CV tốt nhất giảm 0.0081 nhưng điểm thật chỉ giảm 0.0057: khoảng 30% phần cải thiện nhìn thấy là ảo.

![Điểm CV tốt nhất và điểm thật theo số lần thử](assets/img/posts/toi-uu-sieu-tham-so/winners-curse.svg "Hình 4. Điểm CV tốt nhất tiếp tục giảm khi thử thêm, còn điểm thật của cấu hình được chọn thì phẳng ra. Khoảng cách giữa hai đường là độ lạc quan do chọn lựa")

Hiện tượng này được gọi là "lời nguyền người thắng cuộc" (winner's curse): cấu hình đứng đầu thường vừa tốt **vừa** may trên đúng 5 fold này. Hệ quả thực tế:

- Điểm CV tốt nhất sau một cuộc tìm kiếm dài **không phải** con số để báo cáo. Hãy báo cáo trên tập test chưa chạm, hoặc bằng nested CV.
- Hai cấu hình chênh nhau ít hơn độ nhiễu của CV thì chưa có cơ sở nói cái nào tốt hơn.
- Dùng **cùng các fold** cho mọi lần thử, như code trên, để khác biệt giữa hai cấu hình không lẫn với khác biệt do cách chia dữ liệu.

### 2. Quy tắc một sai số chuẩn

Nếu nhiều cấu hình gần bằng nhau trong phạm vi nhiễu, nên chọn cái nào? **Quy tắc một sai số chuẩn** (one-standard-error rule, có từ sách CART của Breiman và cộng sự): tìm cấu hình có điểm CV trung bình tốt nhất, tính sai số chuẩn (SE) của nó qua các fold, rồi chọn cấu hình **đơn giản nhất** có điểm nằm trong khoảng một SE so với mức tốt nhất. Với L2, "đơn giản nhất" là \(\lambda\) lớn nhất.

```python
cv = np.array([cv_loss(X, y, l) for l in lams])     # 17 x 5
mean, se = cv.mean(1), cv.std(1, ddof=1) / np.sqrt(cv.shape[1])
i = int(mean.argmin())
j = max(k for k in range(len(lams)) if mean[k] <= mean[i] + se[i])
for name, k in [("min", i), ("1-SE", j)]:
    w = fit_logreg(X, y, lams[k])
    print(f"{name:4}: lam = {lams[k]:6.1f}, CV = {mean[k]:.4f} ± {se[k]:.4f}, "
          f"|w| = {np.abs(w[1:]).sum():.2f}, true = {log_loss(y_pop, predict(w, X_pop)):.4f}")
```

```text
min : lam =   17.8, CV = 0.4905 ± 0.0272, |w| = 4.29, true = 0.4820
1-SE: lam =   56.2, CV = 0.5051 ± 0.0226, |w| = 2.96, true = 0.4976
```

![Quy tắc một sai số chuẩn trên đường CV của λ](assets/img/posts/toi-uu-sieu-tham-so/one-se-rule.svg "Hình 5. Điểm CV thấp nhất ở λ = 17.8. Quy tắc một sai số chuẩn chọn λ = 56.2, giá trị lớn nhất còn nằm dưới đường min + 1 SE")

Sai số chuẩn ở đây khoảng 0.027, lớn hơn mọi khác biệt giữa các \(\lambda\) từ 0.1 đến 31.6. Quy tắc 1-SE chọn \(\lambda = 56.2\): tổng độ lớn trọng số giảm từ 4.29 xuống 2.96, đổi lại điểm thật kém hơn 0.016. Quy tắc này **không miễn phí**: nó đổi một chút hiệu năng kỳ vọng lấy mô hình đơn giản hơn và ít phụ thuộc may rủi của các fold. Mình dùng nó khi mô hình cần giải thích được hoặc dữ liệu triển khai có thể lệch khỏi dữ liệu huấn luyện; khi chỉ cần điểm tốt nhất thì chọn cực tiểu.

---

## VII. Theo dõi thí nghiệm

Sau ba tuần tìm siêu tham số, câu hỏi khó nhất thường là "con số 0.4905 hôm trước được tạo ra **như thế nào**?". Notebook đã bị sửa, dữ liệu đã cập nhật, không ai nhớ seed. Theo dõi thí nghiệm (experiment tracking) là ghi đủ thông tin để trả lời câu hỏi đó.

### 1. Cần ghi lại những gì

| Mục | Ví dụ | Vì sao cần |
| --- | --- | --- |
| Siêu tham số | `lam`, `lr`, `min_leaf` | Biết đã thử gì |
| Metric | CV trung bình, SE, điểm từng fold | So sánh có tính đến nhiễu |
| Phiên bản dữ liệu | Hash của dữ liệu, câu truy vấn, khoảng thời gian | Dữ liệu đổi thì điểm đổi |
| Phiên bản code | Commit git, có thay đổi chưa commit không | Code đổi thì điểm đổi |
| Seed | Seed chia fold, seed của mô hình | Tái lập đúng từng con số |
| Môi trường | Phiên bản Python, numpy, thư viện, phần cứng | Thư viện đổi có thể làm đổi kết quả |
| Artifact | File mô hình, biểu đồ | Dùng lại mà không phải huấn luyện lại |

### 2. Một tracker tối giản bằng sqlite3

Không cần công cụ lớn để bắt đầu: một bảng SQLite và một hàm `log_run` đã giải quyết phần lớn vấn đề. Đoạn dưới ghi 17 lần chạy CV ở mục VI.2 vào file `runs.db` mới, truy vấn 3 lần chạy tốt nhất, rồi chạy lại lần tốt nhất từ đúng tham số và seed đã ghi.

```python
import sqlite3, json, hashlib, platform, subprocess, datetime

def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-git"

db = sqlite3.connect("runs.db")
db.execute("""CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY, started TEXT, model TEXT, params TEXT,
    cv_mean REAL, cv_se REAL, data_sha TEXT, code TEXT, seed INTEGER, env TEXT)""")

def log_run(model, params, scores, seed):
    db.execute("INSERT INTO runs VALUES (NULL,?,?,?,?,?,?,?,?,?)", (
        datetime.datetime.now().isoformat(timespec="seconds"), model,
        json.dumps(params), float(scores.mean()), float(scores.std(ddof=1) / len(scores) ** 0.5),
        hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:12],
        code_version(), seed,
        json.dumps({"python": platform.python_version(), "numpy": np.__version__})))
    db.commit()

for lam, scores in zip(lams, cv):
    log_run("logreg_l2", {"lam": round(float(lam), 4)}, scores, seed=0)

rows = db.execute("""SELECT run_id, params, round(cv_mean, 4), data_sha, seed
                     FROM runs ORDER BY cv_mean LIMIT 3""").fetchall()
for r in rows:
    print(r)

params, seed = json.loads(rows[0][1]), rows[0][4]
print("same seed :", cv_loss(X, y, params["lam"], seed=seed).mean().round(4))
print("other seed:", cv_loss(X, y, params["lam"], seed=7).mean().round(4))
```

```text
(10, '{"lam": 17.7828}', 0.4905, '803fbad73f00', 0)
(9, '{"lam": 10.0}', 0.4907, '803fbad73f00', 0)
(8, '{"lam": 5.6234}', 0.4933, '803fbad73f00', 0)
same seed : 0.4905
other seed: 0.4834
```

Chạy lại với đúng seed đã ghi cho đúng 0.4905. Đổi seed chia fold thì được 0.4834: chênh 0.007, gấp nhiều lần khoảng cách giữa \(\lambda = 17.8\) và \(\lambda = 10\) (0.0002). Không ghi seed thì không biết một "cải thiện" đến từ mô hình hay từ cách chia dữ liệu. Cột `data_sha` cũng vậy: hai lần chạy có hash khác nhau thì không được đặt điểm cạnh nhau. Và vì log nằm trong SQL, mọi câu hỏi về lịch sử thí nghiệm đều là một truy vấn.

*Xem thêm:* GROUP BY, window function và truy vấn trên sqlite3, trong bài [SQL cho Data Science](#post-sql-data-science)

### 3. MLflow

Khi làm nhóm, cần giao diện để so sánh, nơi lưu artifact và registry cho mô hình, thì nên dùng công cụ có sẵn như MLflow (mã nguồn mở, tự host được) hoặc Weights & Biases. Ý tưởng giống hệt tracker trên. Đoạn sau là **minh họa, mình không chạy**:

```python
import mlflow

mlflow.set_experiment("churn-hpo")
for lam, scores in zip(lams, cv):
    with mlflow.start_run(run_name=f"logreg-lam-{lam:.3g}"):
        mlflow.log_params({"model": "logreg_l2", "lam": float(lam), "cv_seed": 0})
        mlflow.log_metrics({"cv_mean": float(scores.mean()),
                            "cv_se": float(scores.std(ddof=1) / len(scores) ** 0.5)})
        mlflow.set_tags({"data_sha": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:12],
                         "code": code_version()})
```

Optuna và MLflow ghép được với nhau: mỗi trial của Optuna ghi thành một run của MLflow.

### 4. Tái lập kết quả và seed

- **Truyền seed rõ ràng**, như `np.random.default_rng(seed)` trong mọi hàm ở bài này, thay vì đặt một seed toàn cục rồi hy vọng thứ tự gọi hàm không đổi.
- **Tách các nguồn ngẫu nhiên**: seed chia fold, seed của mô hình (`subsample`), seed của sampler. Ghi cả ba.
- **Báo cáo trên nhiều seed** khi khác biệt nhỏ. Cải thiện biến mất khi đổi seed thì chưa phải cải thiện.
- **Ghim phiên bản thư viện** (file lock của môi trường) và lưu kèm hash dữ liệu.
- Trên GPU, một số phép tính song song không tất định, nên cùng seed vẫn có thể cho số hơi khác.

---

## VIII. Câu hỏi phỏng vấn và tóm tắt

### 1. Câu hỏi phỏng vấn thường gặp

1. **Tham số khác siêu tham số thế nào?** Gợi ý: tham số học từ dữ liệu huấn luyện; siêu tham số chọn bên ngoài, trên dữ liệu chưa thấy, vì trên tập huấn luyện mô hình phức tạp nhất luôn thắng.
2. **Vì sao không chọn siêu tham số trên tập test?** Gợi ý: điểm test của cấu hình được chọn bị lạc quan có hệ thống; mô hình không tốt hơn, chỉ con số đẹp hơn.
3. **Nested CV là gì, khi nào cần?** Gợi ý: vòng trong chọn siêu tham số, vòng ngoài ước lượng cả quy trình. Cần khi dữ liệu nhỏ và cuộc tìm kiếm lớn.
4. **Vì sao random search thường tốt hơn grid search?** Gợi ý: thường chỉ vài siêu tham số quan trọng; cùng số lần thử, random search thử nhiều giá trị hơn trên mỗi chiều.
5. **Sau 300 lần thử, CV tốt nhất là 0.85 AUC. Có báo cáo con số này không?** Gợi ý: không, đó là cực đại của 300 ước lượng có nhiễu. Báo cáo trên test chưa chạm hoặc bằng nested CV.
6. **Làm sao để kết quả tái lập được?** Gợi ý: ghi siêu tham số, metric, hash dữ liệu, commit, seed, phiên bản thư viện; truyền seed rõ ràng; dùng cùng các fold cho mọi lần thử.

### 2. Tóm tắt

| Bước | Cách làm | Lỗi thường gặp |
| --- | --- | --- |
| Validation | Train/validation/test hoặc k-fold; nested CV khi dữ liệu nhỏ | Chọn trên test rồi báo cáo luôn điểm test |
| Phương pháp tìm | Random search làm mốc, TPE khi mỗi lần thử đắt | Grid nhiều chiều |
| Không gian | Thang log cho learning rate và λ; nhánh điều kiện | Rút đều trên [0.001, 1]; tốt nhất nằm ở biên |
| Tiết kiệm | Early stopping trong lần thử, pruning giữa các lần thử | Coi số vòng là một siêu tham số phải tìm |
| Chọn cấu hình | Cùng fold cho mọi lần thử; quy tắc 1-SE khi cần ổn định | Báo cáo điểm CV tốt nhất sau hàng trăm lần thử |
| Theo dõi | Siêu tham số, metric, hash dữ liệu, commit, seed, môi trường | Không ghi seed và phiên bản dữ liệu |

Thuật toán tìm kiếm là phần dễ của việc tìm siêu tham số. Phần khó là kỷ luật: tách dữ liệu dùng để chọn khỏi dữ liệu dùng để báo cáo, nhớ rằng mọi điểm số đều có nhiễu, và ghi đủ để người khác (hoặc chính mình ba tháng sau) chạy lại được.

<!-- EN -->

## I. Parameters and hyperparameters

Almost every model has a few numbers we must choose ourselves before training, such as the regularization strength, the learning rate or the minimum samples per leaf. Choose badly and the model is worse; choose "well" in the wrong way and the reported score looks better than reality. This post covers how to choose them without fooling yourself: validation design and nested CV, grid and random search, Bayesian optimization and TPE, search spaces, the noise in picking the best configuration, and then logging experiments so someone else can rerun them.

The running example: a music streaming app with monthly plans wants to know which customers are about to cancel (churn). I invented the data for this post: 600 customers, 30 standardized behavioral features, and about 31% of customers cancel. Only the first 5 features carry signal. The other 25 are noise, and we do not know in advance which columns are useful.

The first model is logistic regression with an L2 penalty. Training finds the weights \(w\) by minimizing:

$$
\sum_{i=1}^{n} \ell\big(y_i, \sigma(w^\top x_i)\big) + \frac{\lambda}{2} \lVert w \rVert^2
$$

There are two very different kinds of numbers here:

- **Parameters** are the 31 weights in \(w\). The optimizer finds them from the training data.
- The **hyperparameter** is \(\lambda\). We must choose it **before** training, and it controls how the model learns.

| Model | Parameters (learned from data) | Hyperparameters (chosen by us) |
| --- | --- | --- |
| Logistic + L2 | Weights, intercept | Strength λ |
| Boosted trees | Split thresholds and leaf values | Learning rate, number of rounds, minimum samples per leaf, subsampling rate |
| Neural network | Layer weights | Learning rate, batch size, number of layers, dropout, weight decay |

Why not learn \(\lambda\) on the training set too? Because on data it has already seen, the least constrained model always has the lowest loss, so the training set always "chooses" \(\lambda = 0\). We need data the model has **not seen**, and this whole post is about using that data without fooling ourselves.

The code below creates the data, implements logistic regression in numpy (solved with Newton's method), splits 360/120/120 into train/validation/test, and tries 17 values of \(\lambda\) on a log scale. Because the data is simulated, I also generate 50,000 "future" customers to know the **true score** of each model, something we never have in real life.

```python
import numpy as np

def make_churn(n, seed):
    # 30 standardized features, only the first 5 carry signal
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 30))
    logit = (-1.0 + 1.2 * X[:, 0] - 1.0 * X[:, 1] + 0.7 * X[:, 2]
             + 1.5 * (X[:, 3] > 0.5) - 0.8 * np.abs(X[:, 4]))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return X, y

def fit_logreg(X, y, lam):
    # logistic regression + L2 penalty, solved with Newton's method
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    R = lam * np.eye(len(w)); R[0, 0] = 0          # do not penalize the intercept
    for _ in range(20):
        p = 1 / (1 + np.exp(-Xb @ w))
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, Xb.T @ (p - y) + R @ w)
    return w

def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))

def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

X, y = make_churn(600, seed=4)
X_pop, y_pop = make_churn(50_000, seed=999)        # "future" customers
tr, va, te = np.arange(360), np.arange(360, 480), np.arange(480, 600)
lams = np.logspace(-1, 3, 17)                       # 0.1 to 1000

val = [log_loss(y[va], predict(fit_logreg(X[tr], y[tr], l), X[va])) for l in lams]
best = lams[np.argmin(val)]
w = fit_logreg(X[:480], y[:480], best)              # refit on train + val
print(f"churn rate = {y.mean():.3f}, best lam = {best:.1f}, val = {min(val):.3f}")
print(f"test = {log_loss(y[te], predict(w, X[te])):.3f}, true = {log_loss(y_pop, predict(w, X_pop)):.3f}")
```

```text
churn rate = 0.313, best lam = 10.0, val = 0.489
test = 0.517, true = 0.491
```

Validation picks \(\lambda = 10\). The test log-loss is 0.517, while the true score on 50,000 customers is 0.491. The 0.026 gap is not a bug: 120 customers are too few to measure log-loss precisely. Keep this in mind for the whole post: **every validation and test score is noisy**, and that noise is often larger than the difference between two good configurations.

---

## II. Validation design

Part I showed that hyperparameters must be chosen on data the model has not seen. This part covers how to set that data aside, and what happens when it is done wrong.

### 1. Three sets, three roles

Train to learn parameters, validation to choose hyperparameters, test to report **once**. Split ratios and splitting by group or by time are covered in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau). I only want to stress one point: once you have chosen, **refit on train + validation** before touching the test set, as the code above does.

### 2. Tuning on the test set: a nicer number, not a better model

What happens if we choose \(\lambda\) by its test score and then report that same test score? I repeated the procedure on 200 datasets drawn from the same process. Each time I chose \(\lambda\) by validation (correct) and by test (wrong), and recorded the reported test score and the true score of the chosen model.

```python
res = {"val": [], "test": []}
for s in range(200):
    Xr, yr = make_churn(600, seed=100 + s)
    W = [fit_logreg(Xr[tr], yr[tr], l) for l in lams]
    v = [log_loss(yr[va], predict(w, Xr[va])) for w in W]
    t = [log_loss(yr[te], predict(w, Xr[te])) for w in W]
    for rule, i in [("val", np.argmin(v)), ("test", np.argmin(t))]:
        res[rule].append((t[i], log_loss(y_pop, predict(W[i], X_pop))))
for rule, r in res.items():
    rep, true = np.mean(r, axis=0)
    print(f"tune on {rule:4}: reported test = {rep:.4f}, true = {true:.4f}")
```

```text
tune on val : reported test = 0.5022, true = 0.4985
tune on test: reported test = 0.4942, true = 0.4988
```

The true scores of the two approaches are almost equal (0.4985 and 0.4988): choosing by test does **not** give a better model. The correct approach reports 0.5022, which differs from the truth only through noise, sometimes higher, sometimes lower. The wrong approach reports 0.4942, **systematically** lower than its own true score: we have folded the test set's luck into the result.

The optimism here is only about 0.005 because we tried 17 nearby values of **one** hyperparameter. The more distinct configurations you try, the larger it gets; part VI measures this with 150 configurations.

### 3. K-fold and nested cross-validation

With 600 rows, holding out 120 rows for validation is both wasteful and noisy. K-fold CV uses every row for evaluation: split into 5 parts, train on 4, score on the remaining one, then average.

*See also:* k-fold, stratified and group k-fold, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

But if we use CV to **choose** \(\lambda\), the CV score of the best \(\lambda\) is also a selected number. To choose and still estimate honestly without a separate test set, we use **nested CV**:

- The **outer loop** splits the data into 5 folds to estimate performance.
- Inside each outer fold, the **inner loop** runs 5-fold CV on the training part only to choose \(\lambda\), refits with that \(\lambda\), then scores **once** on the outer fold.

![Nested cross-validation diagram](assets/img/posts/toi-uu-sieu-tham-so/nested-cv.svg "Figure 1. Nested CV: the inner loop chooses λ using only the training part of each outer fold, so the outer fold never takes part in the choice")

The nested CV score estimates the performance of the **whole procedure** "choose \(\lambda\) by CV, then refit", not of one particular \(\lambda\). The model you deploy is still the one chosen by ordinary CV on all the data.

```python
def kfold(n, k, seed):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)

def cv_loss(X, y, lam, k=5, seed=0):
    out = []
    for f in kfold(len(y), k, seed):
        m = np.ones(len(y), bool); m[f] = False
        out.append(log_loss(y[f], predict(fit_logreg(X[m], y[m], lam), X[f])))
    return np.array(out)

def tune(X, y):
    scores = [cv_loss(X, y, l).mean() for l in lams]
    return lams[np.argmin(scores)], min(scores)

def nested_cv(X, y, k=5, seed=1):
    out = []
    for f in kfold(len(y), k, seed):
        m = np.ones(len(y), bool); m[f] = False
        lam, _ = tune(X[m], y[m])                   # the inner loop sees only the training part
        out.append(log_loss(y[f], predict(fit_logreg(X[m], y[m], lam), X[f])))
    return np.mean(out)

rows = []
for s in range(30):
    Xr, yr = make_churn(600, seed=500 + s)
    lam, flat = tune(Xr, yr)
    true = log_loss(y_pop, predict(fit_logreg(Xr, yr, lam), X_pop))
    rows.append((flat, nested_cv(Xr, yr), true))
flat, nest, true = np.mean(rows, axis=0)
print(f"flat CV = {flat:.4f}, nested CV = {nest:.4f}, true = {true:.4f}")
```

```text
flat CV = 0.4834, nested CV = 0.4837, true = 0.4830
```

Averaged over 30 datasets, the three numbers almost coincide, which is not what you often hear. The reason: 17 values of one smooth hyperparameter is a very small search, so the best CV score is barely inflated. On top of that, each model inside CV trains on only 480 rows and is slightly worse than the final model trained on 600, and this pessimism cancels the little optimism that remains.

Nested CV becomes necessary when the search is large: many hyperparameters, hundreds of trials, or a feature selection step inside, as part VI will show. It costs about 5 times as much compute, so the practical rule is: with enough data, keep a separate test set; with little data and a big search, use nested CV.

---

## III. Grid search and random search

Once we know how to score a configuration honestly, the next question is which configurations to try.

### 1. A second model: boosting with one-level trees

Logistic regression has only one hyperparameter. To get a harder problem, I also implemented a small gradient boosting model: each round adds a one-level tree (a stump), fitted with the gradient and hessian of the log-loss. Its hyperparameters are `lr` (learning rate), `min_leaf` (minimum samples per leaf), `subsample` (fraction of rows used per round) and the number of rounds, fixed at 150.

*See also:* boosting and tree models, in [From one decision tree to a forest: decision trees, ensembles and SHAP](#post-ensemble-shap)

```python
def fit_stumps(X, y, lr, min_leaf, n_rounds=150, subsample=1.0, seed=0):
    rng = np.random.default_rng(seed)
    order = np.argsort(X.T, axis=1)                 # each row: the sort order of one feature
    Xs = np.take_along_axis(X.T, order, 1)
    base = np.log(y.mean() / (1 - y.mean()))
    F, stumps = np.full(len(y), base), []
    for _ in range(n_rounds):
        p = 1 / (1 + np.exp(-F))
        m = (rng.random(len(y)) < subsample).astype(float)
        g, h = (p - y) * m, p * (1 - p) * m
        G, H, C = g[order].cumsum(1), h[order].cumsum(1), m[order].cumsum(1)
        Gt, Ht, Ct = G[:, -1:], H[:, -1:], C[:, -1:]
        gain = G**2 / (H + 1) + (Gt - G)**2 / (Ht - H + 1)
        gain[(C < min_leaf) | (Ct - C < min_leaf)] = -np.inf
        gain[:, -1] = -np.inf
        j, i = np.unravel_index(np.argmax(gain), gain.shape)
        thr = (Xs[j, i] + Xs[j, i + 1]) / 2
        a = -lr * G[j, i] / (H[j, i] + 1)
        b = -lr * (Gt[j, 0] - G[j, i]) / (Ht[j, 0] - H[j, i] + 1)
        stumps.append((j, thr, a, b))
        F += np.where(X[:, j] <= thr, a, b)
    return base, stumps

def predict_stumps(model, X):
    base, stumps = model
    F = np.full(len(X), base)
    for j, thr, a, b in stumps:
        F += np.where(X[:, j] <= thr, a, b)
    return 1 / (1 + np.exp(-F))
```

### 2. The same 9 trials, placed two ways

**Grid search** picks a few values for each hyperparameter and tries every combination. **Random search** draws each hyperparameter from a distribution. I gave both 9 trials on `lr` and `min_leaf`, scored on the validation set:

- Grid: `lr` ∈ {0.01, 0.1, 1}, `min_leaf` ∈ {5, 20, 50}.
- Random: `lr` drawn uniformly on a log scale from 0.003 to 1, `min_leaf` drawn uniformly from 1 to 60. Repeated 30 times with 30 seeds to see how much random search varies.

```python
def val_loss(p):
    return log_loss(y[va], predict_stumps(fit_stumps(X[tr], y[tr], **p), X[va]))

grid = [dict(lr=lr, min_leaf=ml) for lr in (0.01, 0.1, 1.0) for ml in (5, 20, 50)]
grid_best = min(val_loss(p) for p in grid)

rand_best = []
for s in range(30):
    rng = np.random.default_rng(s)
    trials = [dict(lr=10 ** rng.uniform(-2.5, 0), min_leaf=int(rng.integers(1, 61)))
              for _ in range(9)]
    rand_best.append(min(val_loss(p) for p in trials))
rand_best = np.array(rand_best)
print(f"grid 3x3       : best val = {grid_best:.4f}")
print(f"random 9 (x30) : median best = {np.median(rand_best):.4f}, "
      f"beats grid in {(rand_best < grid_best).sum()}/30")
print(f"random, seed 0 : best val = {rand_best[0]:.4f}")
```

```text
grid 3x3       : best val = 0.4929
random 9 (x30) : median best = 0.4902, beats grid in 25/30
random, seed 0 : best val = 0.4827
```

Random search beats the grid in 25 of 30 runs, but the margin is small: a median of 0.4902 against 0.4929. The grid is lucky here because 0.1 sits close to the best region for `lr`. A grid that looks just as reasonable, such as {0.003, 0.03, 0.3}, would put no point in that region.

### 3. Why random search usually wins

A dense sweep over both dimensions shows why. In the sensible range of `lr` (0.03 to 0.2), changing `min_leaf` from 1 to 60 changes the validation loss by at most about 0.02. Changing `lr` from 0.003 to 1 changes the loss by 0.17 to 0.31 depending on `min_leaf`, roughly 10 times more.

![Grid search and random search with 9 trials](assets/img/posts/toi-uu-sieu-tham-so/grid-vs-random.svg "Figure 2. The 3×3 grid tries only 3 values of the learning rate, the dimension that matters most. Random search with the same 9 trials hits 9 different values")

This is the argument of Bergstra and Bengio (2012): in many problems only a few hyperparameters really matter, but we do not know in advance which ones. A \(k \times k\) grid spends \(k^2\) trials yet tries only \(k\) values in each dimension. Random search with the same budget tries \(k^2\) distinct values in **every** dimension. Whichever dimension matters, random search covers it more densely. With 4 or 5 hyperparameters the gap grows: a grid with 3 values per dimension needs \(3^5 = 243\) trials and still tries only 3 values of `lr`.

Grid search still has its uses: when there are only one or two hyperparameters and each trial is cheap, or when you want to draw the whole loss surface.

---

## IV. Bayesian optimization and TPE

### 1. Using past results to choose the next trial

Random search learns nothing from earlier trials: trial 50 can still land at `lr` = 0.003 even though that region has already proved bad. **Bayesian optimization** repeats three steps:

1. Build a **surrogate model** that predicts the score of an untried configuration, with its uncertainty.
2. Choose the next configuration with an **acquisition function** that balances exploiting regions that look good and exploring regions we know little about. The most common one is Expected Improvement: how much better than the current best we expect the new configuration to be.
3. Run that configuration, add the result to the history, repeat.

The classic version uses a Gaussian process as the surrogate. It suits continuous, low-dimensional spaces but struggles with discrete variables and conditional spaces.

### 2. TPE: comparing good and bad regions

TPE (Tree-structured Parzen Estimator, Bergstra et al., 2011) turns the question around. It splits the trials so far into a **good** group (for example the best 25%) and **the rest**, then estimates two densities:

- \(l(x)\): where hyperparameter \(x\) tends to lie in the good group.
- \(g(x)\): where hyperparameter \(x\) tends to lie in the rest.

The next configuration is where \(l(x)/g(x)\) is largest: where good trials are common and bad trials are rare. Each hyperparameter gets its own density, so TPE handles discrete variables, categorical variables and conditional spaces naturally.

![TPE densities l(x) and g(x) over the learning rate](assets/img/posts/toi-uu-sieu-tham-so/tpe-densities.svg "Figure 3. From the first 40 random trials, TPE estimates the density of the learning rate in the good group and in the rest, then proposes where the ratio l/g is largest")

Figure 3 uses the first 40 random trials from part VI. The good group (10 trials) has `lr` between 0.027 and 0.16, so TPE would propose the next trials around there.

### 3. Optuna, pruning and early stopping

In practice we do not implement TPE ourselves. Optuna is a popular library for this and uses TPE as its default sampler. The snippet below is **an illustration that I did not run** (Optuna is not installed in this post's environment), reusing the functions above:

```python
import optuna

def objective(trial):
    params = {
        "lr": trial.suggest_float("lr", 1e-3, 1.0, log=True),
        "min_leaf": trial.suggest_int("min_leaf", 1, 60),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    }
    losses = []
    for step, f in enumerate(kfold(len(y), 5, seed=0)):
        m = np.ones(len(y), bool); m[f] = False
        model = fit_stumps(X[m], y[m], **params)
        losses.append(log_loss(y[f], predict_stumps(model, X[f])))
        trial.report(np.mean(losses), step)         # report an intermediate score after each fold
        if trial.should_prune():                    # worse than the median of other trials?
            raise optuna.TrialPruned()
    return np.mean(losses)

study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=0),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
)
study.optimize(objective, n_trials=100)
print(study.best_params, study.best_value)
```

Two time-saving mechanisms are often confused:

- **Early stopping** works **within one trial**: stop training when the validation loss stops improving. The number of boosting rounds or epochs is then chosen automatically instead of searched.
- **Pruning** works **across trials**: if a trial's intermediate score is already worse than the median of earlier trials at the same step, drop it and save the compute. Successive halving and Hyperband are more systematic versions of this idea.

*See also:* early stopping and learning rate schedules, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)

In my sepsis study on MIMIC-IV, I used Optuna with 40 trials, minimizing log-loss in 5-fold CV on the 2008–10 window, then refitted and froze the model.

*See also:* [How sepsis mortality models drift over 12 years: a temporal validation on MIMIC-IV](#post-mo-hinh-suy-giam)

---

## V. Search spaces

Any search algorithm only looks inside the space we give it. If the space has the wrong scale or is too narrow, even a thorough search misses the good region.

### 1. Log scale for the learning rate and regularization strength

A learning rate of 0.001 versus 0.01 is as different as 0.1 versus 1, because what counts is the ratio between the two values. Drawing `lr` uniformly on [0.001, 1] puts it in [0.1, 1] with probability \(0.9 / 0.999 \approx 90\%\), and less than 1% of draws land in [0.001, 0.01]. Drawing uniformly on a log scale gives each decade 1/3 of the trials. So:

- Log scale: learning rate, the \(\lambda\) of L1/L2, weight decay. In Optuna this is `log=True`; in numpy it is `10 ** rng.uniform(a, b)` as above.
- Linear scale: `subsample`, dropout, anything in a narrow range like [0.5, 1].
- Integers: `min_leaf`, tree depth. For a wide range such as 16 to 1024 hidden units, use a log scale.

After the search, check whether the best configuration sits at the edge of the space. If the best `lr` equals the lower bound, the space is too narrow and should be widened.

### 2. Conditional spaces

Some hyperparameters only mean something when another hyperparameter takes a certain value: `momentum` is used with SGD, not with Adam. Three common traps:

- **Searching a flat space.** Drawing `momentum` for trials that use Adam wastes trials, and the algorithm believes `momentum` has an effect when it is simply ignored.
- **Splitting trials unfairly.** The SGD branch has 3 hyperparameters, the Adam branch has 2. Splitting trials evenly between branches searches the higher-dimensional branch more sparsely.
- **Searching dependent hyperparameters separately.** The best `lr` depends on the number of boosting rounds and the batch size. Fixing one and then searching the other can miss a good region that lies on the diagonal.

In Optuna a conditional space is written with an `if` inside `objective`: call `trial.suggest_float("momentum", ...)` only when the optimizer is SGD.

### 3. How many trials are enough?

For random search there is a simple calculation. Call the best 5% of the space the "good region". The probability that **none** of \(n\) trials lands there is \(0.95^n\). To hit it at least once with probability 95%, we need \(0.95^n \le 0.05\), so \(n \ge 59\): the origin of the advice "about 60 random trials". This number does not depend on the number of dimensions, but in more dimensions the good region usually covers less than 5%.

In practice I set a time budget and watch the curve "best score after \(n\) trials". Once it flattens, more trials mostly increase a different risk: picking a configuration because it got lucky.

---

## VI. Noise when picking the best configuration

Part V ended on the risk of picking a configuration just because it got lucky. This part measures that risk.

### 1. The more you try, the more optimistic the best score

I ran 150 random trials of the boosting model over 3 hyperparameters (`lr`, `min_leaf`, `subsample`), scored by 5-fold CV on all 600 rows. Each trial also gets a **true score**: the average log-loss of its 5 CV models on the 50,000 future customers, which is exactly the quantity the CV score estimates.

Then I simulated "what if we had run only \(n\) trials": draw \(n\) of the 150 at random, take the one with the best CV score, and record its CV score and true score. This is repeated 2,000 times for each \(n\).

```python
rng = np.random.default_rng(42)
trials = []
for t in range(150):
    p = dict(lr=10 ** rng.uniform(-2.5, 0), min_leaf=int(rng.integers(1, 61)),
             subsample=rng.uniform(0.5, 1.0))
    cv, true = [], []
    for f in kfold(len(y), 5, seed=0):              # every trial uses the same 5 folds
        m = np.ones(len(y), bool); m[f] = False
        model = fit_stumps(X[m], y[m], **p)
        cv.append(log_loss(y[f], predict_stumps(model, X[f])))
        true.append(log_loss(y_pop, predict_stumps(model, X_pop)))
    trials.append((np.mean(cv), np.mean(true)))
trials = np.array(trials)

rng = np.random.default_rng(1)
for n in [1, 5, 10, 30, 100, 150]:
    picks = [rng.choice(150, n, replace=False) for _ in range(2000)]
    best = np.array([p[np.argmin(trials[p, 0])] for p in picks])
    cv_b, true_b = trials[best, 0].mean(), trials[best, 1].mean()
    print(f"n = {n:>3}: best CV = {cv_b:.4f}, true = {true_b:.4f}, optimism = {true_b - cv_b:.4f}")
```

```text
n =   1: best CV = 0.5515, true = 0.5533, optimism = 0.0018
n =   5: best CV = 0.4914, true = 0.4968, optimism = 0.0054
n =  10: best CV = 0.4837, true = 0.4901, optimism = 0.0064
n =  30: best CV = 0.4789, true = 0.4863, optimism = 0.0074
n = 100: best CV = 0.4764, true = 0.4850, optimism = 0.0085
n = 150: best CV = 0.4756, true = 0.4844, optimism = 0.0088
```

With \(n = 1\), the CV score and the true score differ by 0.0018. That is just the luck of this particular 600-row dataset, shared by every configuration. As \(n\) grows, the gap widens to 0.0088 at \(n = 150\). The extra part comes from **selection**: the top configuration tends to be one the folds happened to "favor".

The true score of the chosen configuration still improves with more trials, so more trials still help, just less than the CV score suggests. Going from 10 to 150 trials, the best CV score drops by 0.0081 but the true score drops by only 0.0057: about 30% of the visible improvement is illusory.

![Best CV score and true score against the number of trials](assets/img/posts/toi-uu-sieu-tham-so/winners-curse.svg "Figure 4. The best CV score keeps falling as more trials are added, while the true score of the chosen configuration levels off. The gap between the two lines is the optimism from selection")

This is called the "winner's curse": the configuration at the top is usually both good **and** lucky on these particular 5 folds. In practice:

- The best CV score after a long search is **not** the number to report. Report on an untouched test set, or with nested CV.
- If two configurations differ by less than the CV noise, there is no basis yet for calling one better.
- Use **the same folds** for every trial, as the code above does, so that differences between configurations are not mixed with differences in how the data was split.

### 2. The one-standard-error rule

If several configurations are equal within the noise, which one should we pick? The **one-standard-error rule** (from the CART book by Breiman et al.): find the configuration with the best mean CV score, compute its standard error (SE) across folds, then pick the **simplest** configuration whose score is within one SE of the best. For L2, "simplest" means the largest \(\lambda\).

```python
cv = np.array([cv_loss(X, y, l) for l in lams])     # 17 x 5
mean, se = cv.mean(1), cv.std(1, ddof=1) / np.sqrt(cv.shape[1])
i = int(mean.argmin())
j = max(k for k in range(len(lams)) if mean[k] <= mean[i] + se[i])
for name, k in [("min", i), ("1-SE", j)]:
    w = fit_logreg(X, y, lams[k])
    print(f"{name:4}: lam = {lams[k]:6.1f}, CV = {mean[k]:.4f} ± {se[k]:.4f}, "
          f"|w| = {np.abs(w[1:]).sum():.2f}, true = {log_loss(y_pop, predict(w, X_pop)):.4f}")
```

```text
min : lam =   17.8, CV = 0.4905 ± 0.0272, |w| = 4.29, true = 0.4820
1-SE: lam =   56.2, CV = 0.5051 ± 0.0226, |w| = 2.96, true = 0.4976
```

![The one-standard-error rule on the CV curve of λ](assets/img/posts/toi-uu-sieu-tham-so/one-se-rule.svg "Figure 5. The lowest CV score is at λ = 17.8. The one-standard-error rule picks λ = 56.2, the largest value still below the min + 1 SE line")

The standard error here is about 0.027, larger than any difference between the values of \(\lambda\) from 0.1 to 31.6. The 1-SE rule picks \(\lambda = 56.2\): the total weight magnitude drops from 4.29 to 2.96, at the cost of a true score that is 0.016 worse. The rule is **not free**: it trades a little expected performance for a simpler model that depends less on the luck of the folds. I use it when the model has to be explainable or when deployment data may drift away from the training data; when I only need the best score, I take the minimum.

---

## VII. Experiment tracking

After three weeks of tuning, the hardest question is often "how exactly was that 0.4905 from the other day **produced**?". The notebook has been edited, the data has been refreshed, and nobody remembers the seed. Experiment tracking means recording enough information to answer that question.

### 1. What to log

| Item | Example | Why |
| --- | --- | --- |
| Hyperparameters | `lam`, `lr`, `min_leaf` | Know what was tried |
| Metrics | Mean CV, SE, per-fold scores | Compare while accounting for noise |
| Data version | Data hash, query, time window | Different data, different score |
| Code version | Git commit, whether there are uncommitted changes | Different code, different score |
| Seeds | Fold split seed, model seed | Reproduce every number exactly |
| Environment | Python, numpy and library versions, hardware | A library update can change results |
| Artifacts | Model file, plots | Reuse without retraining |

### 2. A minimal tracker with sqlite3

You do not need a big tool to start: one SQLite table and one `log_run` function solve most of the problem. The code below logs the 17 CV runs from section VI.2 into a new `runs.db` file, queries the 3 best runs, then reruns the best one from exactly the logged parameters and seed.

```python
import sqlite3, json, hashlib, platform, subprocess, datetime

def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-git"

db = sqlite3.connect("runs.db")
db.execute("""CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY, started TEXT, model TEXT, params TEXT,
    cv_mean REAL, cv_se REAL, data_sha TEXT, code TEXT, seed INTEGER, env TEXT)""")

def log_run(model, params, scores, seed):
    db.execute("INSERT INTO runs VALUES (NULL,?,?,?,?,?,?,?,?,?)", (
        datetime.datetime.now().isoformat(timespec="seconds"), model,
        json.dumps(params), float(scores.mean()), float(scores.std(ddof=1) / len(scores) ** 0.5),
        hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:12],
        code_version(), seed,
        json.dumps({"python": platform.python_version(), "numpy": np.__version__})))
    db.commit()

for lam, scores in zip(lams, cv):
    log_run("logreg_l2", {"lam": round(float(lam), 4)}, scores, seed=0)

rows = db.execute("""SELECT run_id, params, round(cv_mean, 4), data_sha, seed
                     FROM runs ORDER BY cv_mean LIMIT 3""").fetchall()
for r in rows:
    print(r)

params, seed = json.loads(rows[0][1]), rows[0][4]
print("same seed :", cv_loss(X, y, params["lam"], seed=seed).mean().round(4))
print("other seed:", cv_loss(X, y, params["lam"], seed=7).mean().round(4))
```

```text
(10, '{"lam": 17.7828}', 0.4905, '803fbad73f00', 0)
(9, '{"lam": 10.0}', 0.4907, '803fbad73f00', 0)
(8, '{"lam": 5.6234}', 0.4933, '803fbad73f00', 0)
same seed : 0.4905
other seed: 0.4834
```

Rerunning with the logged seed gives exactly 0.4905. Changing the fold seed gives 0.4834: a difference of 0.007, many times the gap between \(\lambda = 17.8\) and \(\lambda = 10\) (0.0002). Without the seed, you cannot tell whether an "improvement" came from the model or from the split. The `data_sha` column matters just as much: never put the scores of two runs with different hashes side by side. And because the log lives in SQL, every question about the experiment history is a query.

*See also:* GROUP BY, window functions and queries on sqlite3, in [SQL for data science](#post-sql-data-science)

### 3. MLflow

When you work in a team and need a UI for comparing runs, a place for artifacts and a model registry, use an existing tool such as MLflow (open source and self-hostable) or Weights & Biases. The idea is the same as the tracker above. The snippet below is **an illustration that I did not run**:

```python
import mlflow

mlflow.set_experiment("churn-hpo")
for lam, scores in zip(lams, cv):
    with mlflow.start_run(run_name=f"logreg-lam-{lam:.3g}"):
        mlflow.log_params({"model": "logreg_l2", "lam": float(lam), "cv_seed": 0})
        mlflow.log_metrics({"cv_mean": float(scores.mean()),
                            "cv_se": float(scores.std(ddof=1) / len(scores) ** 0.5)})
        mlflow.set_tags({"data_sha": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:12],
                         "code": code_version()})
```

Optuna and MLflow work together: each Optuna trial can be logged as an MLflow run.

### 4. Reproducibility and seeds

- **Pass seeds explicitly**, like `np.random.default_rng(seed)` in every function in this post, instead of setting one global seed and hoping the call order never changes.
- **Separate the sources of randomness**: the fold split seed, the model seed (`subsample`), the sampler seed. Log all three.
- **Report over several seeds** when differences are small. An improvement that disappears when the seed changes is not an improvement yet.
- **Pin library versions** (an environment lock file) and store the data hash with every run.
- On GPUs, some parallel operations are not deterministic, so the same seed can still give slightly different numbers.

---

## VIII. Interview questions and summary

### 1. Common interview questions

1. **How do parameters differ from hyperparameters?** Hint: parameters are learned from training data; hyperparameters are chosen outside, on unseen data, because on the training set the most complex model always wins.
2. **Why not choose hyperparameters on the test set?** Hint: the test score of the chosen configuration is systematically optimistic; the model is not better, only the number looks nicer.
3. **What is nested CV and when do you need it?** Hint: the inner loop chooses hyperparameters, the outer loop estimates the whole procedure. You need it when data is small and the search is large.
4. **Why does random search usually beat grid search?** Hint: often only a few hyperparameters matter; with the same number of trials, random search tries more values in each dimension.
5. **After 300 trials the best CV score is 0.85 AUC. Do you report this number?** Hint: no, it is the maximum of 300 noisy estimates. Report on an untouched test set or with nested CV.
6. **How do you make a result reproducible?** Hint: log hyperparameters, metrics, data hash, commit, seeds and library versions; pass seeds explicitly; use the same folds for every trial.

### 2. Summary

| Step | What to do | Common mistake |
| --- | --- | --- |
| Validation | Train/validation/test or k-fold; nested CV when data is small | Choosing on the test set and reporting that test score |
| Search method | Random search as a baseline, TPE when each trial is expensive | High-dimensional grids |
| Search space | Log scale for learning rate and λ; conditional branches | Uniform draws on [0.001, 1]; best value at the edge |
| Saving compute | Early stopping within a trial, pruning across trials | Treating the number of rounds as a hyperparameter to search |
| Choosing a configuration | Same folds for every trial; the 1-SE rule when stability matters | Reporting the best CV score after hundreds of trials |
| Tracking | Hyperparameters, metrics, data hash, commit, seed, environment | Not logging the seed and data version |

The search algorithm is the easy part of hyperparameter tuning. The hard part is discipline: keep the data used for choosing apart from the data used for reporting, remember that every score is noisy, and log enough for someone else (or yourself in three months) to run it again.
