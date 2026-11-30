---
category: "ml"
date: { "vi": "04/12/2026", "en": "Dec 4, 2026" }
title: { "vi": "Dữ liệu mất cân bằng: khi lớp cần tìm chỉ chiếm 1%", "en": "Imbalanced data: when the class you care about is 1%" }
description: { "vi": "Một bộ dữ liệu gian lận 1% tự tạo bằng numpy và cả quy trình xử lý: vì sao accuracy đánh lừa, ROC-AUC so với PR-AUC, chọn ngưỡng theo ma trận chi phí, class weight, oversampling, undersampling và SMOTE, hiệu chỉnh prior sau khi resample, bẫy khi đánh giá và bootstrap, rồi góc nhìn phát hiện bất thường.", "en": "One invented 1% fraud dataset built with numpy and the whole workflow: why accuracy misleads, ROC-AUC versus PR-AUC, choosing a threshold from a cost matrix, class weights, oversampling, undersampling and SMOTE, prior correction after resampling, evaluation traps and the bootstrap, then the anomaly-detection view." }
tags: { "vi": ["Dữ liệu mất cân bằng", "Đánh giá mô hình", "SMOTE", "Phát hiện gian lận"], "en": ["Imbalanced data", "Model evaluation", "SMOTE", "Fraud detection"] }
views: 2
---

## I. Mô hình đúng 99% mà không bắt được vụ gian lận nào

Giả sử bạn được giao xây mô hình phát hiện giao dịch thẻ gian lận. Sau một buổi chiều, bạn báo cáo: "Accuracy trên tập test là 99%." Nghe rất ổn. Nhưng nếu cứ 100 giao dịch chỉ có 1 vụ gian lận, một "mô hình" luôn trả lời "không gian lận" cũng đạt đúng 99%. Nó không bắt được vụ nào.

Đây là bài toán **dữ liệu mất cân bằng** (imbalanced data): lớp ta cần tìm (gian lận, bệnh hiếm, máy sắp hỏng, khách sắp rời bỏ) chỉ chiếm một phần rất nhỏ. Bài này đi qua toàn bộ quy trình trên một bộ dữ liệu tự tạo: đo bằng metric nào, chọn ngưỡng ra sao, có nên resample hay SMOTE không, resample làm hỏng xác suất thế nào, đánh giá sao cho khỏi tự lừa mình, và khi nào nên chuyển sang phát hiện bất thường.

### 1. Bộ dữ liệu giao dịch tự tạo

Mình sinh dữ liệu bằng numpy để biết chắc "sự thật" là gì. Mỗi giao dịch có 6 đặc trưng: log số tiền, có diễn ra lúc nửa đêm không, khoảng cách tới nơi quen thuộc, thiết bị mới, số giao dịch trong 24 giờ qua, và thẻ hoặc IP nước ngoài. Nhãn gian lận được sinh từ một hàm logistic của các đặc trưng này, với hệ số chặn chọn sao cho tỷ lệ gian lận khoảng 1%.

```
import numpy as np

def make_data(n, rng):
    log_amount = rng.normal(3.5, 1.0, n)        # log số tiền giao dịch
    night = rng.random(n) < 0.25                 # giao dịch từ 0h đến 6h
    log_dist = np.log1p(rng.exponential(5, n))   # log khoảng cách tới nơi quen (km)
    new_device = rng.random(n) < 0.05            # thiết bị lần đầu xuất hiện
    tx_24h = rng.poisson(2, n)                   # số giao dịch trong 24 giờ qua
    foreign = rng.random(n) < 0.03               # thẻ hoặc IP nước ngoài
    X = np.c_[log_amount, night, log_dist, new_device, tx_24h, foreign].astype(float)
    z = (-10.6 + 1.6 * (log_amount - 3.5) + 1.8 * night + 1.1 * log_dist
         + 2.9 * new_device + 0.6 * tx_24h + 2.5 * foreign)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

rng = np.random.default_rng(2026)
X_tr, y_tr = make_data(30_000, rng)
X_va, y_va = make_data(15_000, rng)
X_te, y_te = make_data(15_000, rng)
for name, y in [("train", y_tr), ("val", y_va), ("test", y_te)]:
    print(f"{name:5}: {len(y):,} transactions, {y.sum()} fraud ({y.mean():.2%})")
print(f"Always predict 'not fraud' on test: accuracy = {1 - y_te.mean():.2%}")
```

```text
train: 30,000 transactions, 294 fraud (0.98%)
val  : 15,000 transactions, 162 fraud (1.08%)
test : 15,000 transactions, 153 fraud (1.02%)
Always predict 'not fraud' on test: accuracy = 98.98%
```

Ba tập độc lập: train 30.000 giao dịch (294 vụ gian lận), validation 15.000 (162 vụ) và test 15.000 (153 vụ). Tập validation dùng để chọn ngưỡng, tập test chỉ dùng để báo cáo cuối.

### 2. Accuracy đo sai thứ cần đo

Với tỷ lệ gian lận \(\pi\), mô hình luôn đoán "không" có:

$$
\text{accuracy} = 1 - \pi
$$

Trên tập test, \(\pi = 1.02\%\) nên accuracy là 98,98%. Một mô hình thật phải vượt con số này mới có ích, và khoảng trống để vượt chỉ còn 1,02 điểm phần trăm. Accuracy gần như chỉ đo lớp đa số. Định nghĩa confusion matrix, precision, recall, F1 đã có trong bài về đánh giá mô hình, nên ở đây mình không nhắc lại mà đi thẳng vào những gì đặc biệt khi lớp dương chỉ chiếm 1%.

*Xem thêm:* confusion matrix, precision, recall, ROC và PR, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## II. ROC-AUC đẹp, PR-AUC thấp: cùng một mô hình

Bỏ accuracy thì hai metric hay được dùng thay là ROC-AUC và PR-AUC. Trên cùng một mô hình, hai con số này có thể kể hai câu chuyện rất khác nhau.

### 1. Logistic regression viết bằng numpy

Mô hình xuyên suốt bài là logistic regression, huấn luyện bằng phương pháp Newton (IRLS). Hàm nhận thêm trọng số từng mẫu `w` để dùng lại ở phần IV. Hai metric được viết trực tiếp: ROC-AUC theo công thức Mann–Whitney, tức xác suất một giao dịch gian lận ngẫu nhiên có điểm cao hơn một giao dịch bình thường ngẫu nhiên; PR-AUC theo average precision, tức precision trung bình tại vị trí của từng vụ gian lận khi xếp các giao dịch theo điểm giảm dần.

```
def fit_logreg(X, y, w=None, l2=1e-3, iters=30):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.ones(len(y)) if w is None else w      # trọng số từng mẫu
    beta = np.zeros(Xb.shape[1])
    for _ in range(iters):                        # Newton (IRLS)
        p = 1 / (1 + np.exp(-Xb @ beta))
        grad = Xb.T @ (w * (p - y)) + l2 * beta
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + l2 * np.eye(len(beta))
        beta -= np.linalg.solve(H, grad)
    return beta

def predict(beta, X):
    return 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))

def roc_auc(y, s):                                # Mann-Whitney: P(s+ > s-)
    r = s.argsort().argsort() + 1
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def pr_auc(y, s):                                 # average precision
    yy = y[np.argsort(-s)]
    precision = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return precision[yy == 1].mean()

beta = fit_logreg(X_tr, y_tr)
p_te = predict(beta, X_te)
print(f"ROC-AUC = {roc_auc(y_te, p_te):.3f}")
print(f"PR-AUC  = {pr_auc(y_te, p_te):.3f}  (random model: {y_te.mean():.3f})")
```

```text
ROC-AUC = 0.949
PR-AUC  = 0.347  (random model: 0.010)
```

ROC-AUC 0,949 nghe như một mô hình xuất sắc. PR-AUC 0,347 nghe như một mô hình tầm thường. Cả hai đều đúng, vì chúng trả lời hai câu hỏi khác nhau.

### 2. Vì sao hai con số lệch nhau

Hãy nhìn vài ngưỡng cụ thể trên tập test:

```
def confusion(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn

for t in [0.5, 0.2, 0.05, 0.02]:
    tp, fp, fn, tn = confusion(y_te, p_te, t)
    print(f"t={t:<4}  TP={tp:3}  FP={fp:4}  recall={tp/(tp+fn):.2f}  "
          f"FPR={fp/(fp+tn):.3f}  precision={tp/(tp+fp):.2f}")
```

```text
t=0.5   TP= 24  FP=   7  recall=0.16  FPR=0.000  precision=0.77
t=0.2   TP= 51  FP=  91  recall=0.33  FPR=0.006  precision=0.36
t=0.05  TP=104  FP= 475  recall=0.68  FPR=0.032  precision=0.18
t=0.02  TP=127  FP=1083  recall=0.83  FPR=0.073  precision=0.10
```

Ở ngưỡng 0,05, mô hình bắt được 104 trên 153 vụ (recall 0,68) và chỉ báo nhầm 3,2% giao dịch bình thường. Trên đường ROC, đó là một điểm rất đẹp: gần góc trên bên trái. Nhưng 3,2% của gần 15.000 giao dịch bình thường là 475 cảnh báo sai, gấp 4,6 lần số vụ bắt đúng. Đội xác minh gọi điện 579 cuộc thì 475 cuộc là làm phiền khách hàng vô tội. Precision chỉ 0,18.

Mẫu số của FPR là toàn bộ lớp âm. Khi lớp âm đông gấp 99 lần lớp dương, một FPR nhỏ vẫn là một số lượng cảnh báo sai lớn. ROC "pha loãng" lỗi FP vào một mẫu số khổng lồ, còn precision đặt FP cạnh TP để so trực tiếp.

![Đường ROC và đường precision-recall của cùng một mô hình](assets/img/posts/du-lieu-mat-can-bang/roc-vs-pr.svg "Hình 1. Cùng một mô hình trên tập test. Bên trái, đường ROC gần góc trên với AUC 0,949. Bên phải, precision tụt nhanh khi recall tăng, PR-AUC chỉ 0,347. Chấm đỏ là ngưỡng 0,05 trên cả hai đường.")

### 3. Đọc PR-AUC thế nào cho đúng

Ba điều cần nhớ:

- **Mốc của PR-AUC là tỷ lệ dương, không phải 0,5.** Mô hình đoán ngẫu nhiên có precision bằng \(\pi\) ở mọi mức recall, nên PR-AUC của nó bằng 0,010. Con số 0,347 là gấp 34 lần ngẫu nhiên.
- **ROC-AUC không phụ thuộc tỷ lệ dương, PR-AUC thì có.** Cùng một mô hình, nếu tỷ lệ gian lận tăng từ 1% lên 5%, ROC-AUC giữ nguyên còn PR-AUC tăng. Vì thế không so PR-AUC giữa hai tập dữ liệu có tỷ lệ dương khác nhau. Phần VI sẽ cho thấy cái bẫy này nguy hiểm thế nào.
- **Dùng ROC-AUC để so khả năng xếp hạng, dùng PR-AUC để hình dung chi phí vận hành.** Khi người dùng cuối là một đội phải xử lý từng cảnh báo, precision là thứ họ cảm nhận mỗi ngày.

---

## III. Chọn ngưỡng theo chi phí

Logistic regression cho ra xác suất. Biến xác suất thành quyết định "chặn hay cho qua" cần một ngưỡng. Mặc định 0,5 chỉ hợp lý khi hai loại lỗi tốn như nhau, điều gần như không bao giờ đúng với gian lận.

### 1. Ma trận chi phí

Mình gán chi phí (đơn vị nghìn đồng) cho từng ô:

| | Dự đoán: bình thường | Dự đoán: gian lận |
| --- | --- | --- |
| Thực tế: bình thường | 0 | 50 (gọi xác minh, khách khó chịu) |
| Thực tế: gian lận | 2.000 (tiền mất trung bình một vụ) | 0 |

Bỏ lọt một vụ đắt gấp 40 lần một cảnh báo sai. Đây là con số do nghiệp vụ quyết định, không phải do data scientist tự chọn. Việc của ta là hỏi cho ra con số đó, kể cả khi chỉ ước lượng thô.

### 2. Ngưỡng tối ưu từ lý thuyết

Với một giao dịch có xác suất gian lận \(p\) (giả sử xác suất này đã đúng), chặn nó tốn kỳ vọng \((1-p)\,C_{FP}\), cho qua tốn kỳ vọng \(p\,C_{FN}\). Chặn khi chi phí chặn nhỏ hơn:

$$
(1-p)\,C_{FP} < p\,C_{FN} \iff p > t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}
$$

Với \(C_{FP} = 50\) và \(C_{FN} = 2000\), ta có \(t^* = 50/2050 \approx 0.0244\). Ngưỡng tối ưu thấp hơn 0,5 tới 20 lần. Công thức này chỉ dùng được khi xác suất đã được calibrate. Phần V sẽ quay lại điều kiện này.

### 3. Kiểm chứng trên dữ liệu

Mình tính chi phí trung bình mỗi giao dịch theo từng ngưỡng, chọn ngưỡng tốt nhất trên validation, rồi so trên test:

```
C_FP, C_FN = 50, 2000                  # nghìn đồng: một cảnh báo sai, một vụ lọt lưới

def cost_per_tx(y, p, t):
    tp, fp, fn, tn = confusion(y, p, t)
    return (C_FP * fp + C_FN * fn) / len(y)

p_va = predict(beta, X_va)
grid = np.arange(0.001, 1, 0.001)
t_best = grid[np.argmin([cost_per_tx(y_va, p_va, t) for t in grid])]
t_bayes = C_FP / (C_FP + C_FN)

print(f"Flag nothing : {C_FN * y_te.mean():.2f} per transaction")
for name, t in [("t = 0.5", 0.5), ("t from costs", t_bayes), ("t tuned on val", t_best)]:
    print(f"{name:14}: t = {t:.4f}, test cost = {cost_per_tx(y_te, p_te, t):.2f}")
```

```text
Flag nothing : 20.40 per transaction
t = 0.5       : t = 0.5000, test cost = 17.22
t from costs  : t = 0.0244, test cost = 7.11
t tuned on val: t = 0.0200, test cost = 7.08
```

Không làm gì (không chặn giao dịch nào) tốn 20,40 nghìn đồng mỗi giao dịch. Ngưỡng 0,5 chỉ giảm xuống 17,22, vì nó chỉ bắt được 16% số vụ. Ngưỡng 0,0244 suy từ ma trận chi phí giảm xuống 7,11, thấp hơn ngưỡng 0,5 gần 60%. Ngưỡng dò trên validation (0,020) cho 7,08, gần như trùng. Khi xác suất đáng tin, ta không cần dò: công thức cho luôn đáp án.

![Chi phí kỳ vọng mỗi giao dịch theo ngưỡng](assets/img/posts/du-lieu-mat-can-bang/cost-threshold.svg "Hình 2. Chi phí trung bình mỗi giao dịch theo ngưỡng (trục log). Đáy của đường cong nằm quanh ngưỡng 0,0244 suy từ chi phí. Ngưỡng 0,5 tốn gần bằng việc không chặn gì.")

Đáy đường cong khá bằng phẳng trong khoảng 0,01 đến 0,05. Đây là tin tốt: ước lượng chi phí lệch đôi chút cũng không làm quyết định tệ đi nhiều. Ngưỡng là một siêu tham số như mọi siêu tham số khác: chọn trên validation, không bao giờ chọn trên test.

*Xem thêm:* chọn siêu tham số trên validation và ghi lại thí nghiệm, trong bài [Tối ưu siêu tham số và theo dõi thí nghiệm](#post-toi-uu-sieu-tham-so)

---

## IV. Class weight, oversampling, undersampling và SMOTE

Phần III xử lý mất cân bằng chỉ bằng cách dời ngưỡng, không đụng vào dữ liệu. Trong khi đó, lời khuyên phổ biến nhất cho dữ liệu mất cân bằng là "cân bằng lại dữ liệu". Có bốn cách hay gặp:

- **Class weight**: giữ nguyên dữ liệu, nhưng nhân loss của mỗi mẫu dương với \(n_0/n_1\) (ở đây khoảng 101).
- **Random oversampling**: nhân bản ngẫu nhiên các mẫu dương đến khi hai lớp bằng nhau.
- **Random undersampling**: bỏ ngẫu nhiên mẫu âm đến khi hai lớp bằng nhau. Ở đây chỉ còn 294 mẫu âm trên gần 30.000.
- **SMOTE**: tạo mẫu dương nhân tạo bằng cách nội suy giữa một mẫu dương và một trong \(k\) láng giềng dương gần nhất của nó.

### 1. SMOTE viết bằng numpy

Với mỗi mẫu dương \(x_i\), SMOTE chọn ngẫu nhiên một láng giềng \(x_j\) trong \(k = 5\) láng giềng dương gần nhất, rồi tạo điểm mới \(x_i + \lambda (x_j - x_i)\) với \(\lambda\) ngẫu nhiên trong \([0, 1]\). Điểm mới nằm trên đoạn thẳng nối hai mẫu dương. Khoảng cách phải đo sau khi chuẩn hóa, nếu không đặc trưng có thang lớn sẽ áp đảo.

```
def oversample(X, y, rng):                       # nhân bản positive đến khi 1:1
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.r_[neg, pos, rng.choice(pos, len(neg) - len(pos))]
    return X[idx], y[idx]

def undersample(X, y, rng):                      # bỏ bớt negative đến khi 1:1
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.r_[rng.choice(neg, len(pos), replace=False), pos]
    return X[idx], y[idx]

def smote(X, y, rng, k=5):                       # nội suy giữa positive và láng giềng
    P = X[y == 1]
    Z = (P - X.mean(0)) / X.std(0)               # chuẩn hóa trước khi đo khoảng cách
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    n_new = (y == 0).sum() - len(P)
    i = rng.integers(0, len(P), n_new)
    j = nn[i, rng.integers(0, k, n_new)]
    lam = rng.random((n_new, 1))
    S = P[i] + lam * (P[j] - P[i])
    return np.r_[X, S], np.r_[y, np.ones(n_new, dtype=int)]

def tune(p_va):
    return grid[np.argmin([cost_per_tx(y_va, p_va, t) for t in grid])]

rng = np.random.default_rng(7)
w_bal = np.where(y_tr == 1, (y_tr == 0).sum() / y_tr.sum(), 1.0)
models = {
    "baseline": fit_logreg(X_tr, y_tr),
    "class weight": fit_logreg(X_tr, y_tr, w=w_bal),
    "oversample": fit_logreg(*oversample(X_tr, y_tr, rng)),
    "undersample": fit_logreg(*undersample(X_tr, y_tr, rng)),
    "SMOTE": fit_logreg(*smote(X_tr, y_tr, rng)),
}
print("method        ROC-AUC  PR-AUC  cost@0.5  t_tuned  cost@t  mean p")
for name, b in models.items():
    p, t = predict(b, X_te), tune(predict(b, X_va))
    print(f"{name:13} {roc_auc(y_te, p):7.3f} {pr_auc(y_te, p):7.3f} "
          f"{cost_per_tx(y_te, p, 0.5):9.2f} {t:8.3f} {cost_per_tx(y_te, p, t):7.2f} {p.mean():7.3f}")
```

```text
method        ROC-AUC  PR-AUC  cost@0.5  t_tuned  cost@t  mean p
baseline        0.949   0.347     17.22    0.020    7.08   0.010
class weight    0.948   0.341      8.69    0.739    7.26   0.184
oversample      0.948   0.342      8.71    0.739    7.38   0.184
undersample     0.946   0.328      8.60    0.779    7.34   0.178
SMOTE           0.947   0.334      8.56    0.704    7.31   0.169
```

Hai điểm yếu của SMOTE thấy ngay trong code. Thứ nhất, nó nội suy cả đặc trưng nhị phân: `night` hay `new_device` của điểm nhân tạo có thể là 0,37, một giá trị không tồn tại ngoài đời. Biến thể SMOTE-NC xử lý riêng đặc trưng phân loại vì lý do này. Thứ hai, nếu một mẫu dương nằm lẫn giữa vùng âm (nhãn nhiễu, hoặc vụ gian lận trông rất bình thường), SMOTE sẽ rải thêm điểm dương vào chính vùng đó.

### 2. So sánh công bằng

Đọc bảng kết quả theo từng cột:

- **ROC-AUC và PR-AUC gần như không đổi.** Không phương pháp nào xếp hạng tốt hơn mô hình gốc. Với logistic regression, cân bằng lại dữ liệu chủ yếu dời hệ số chặn, còn hướng của đường phân tách gần như giữ nguyên.
- **Ở ngưỡng 0,5, resampling trông thắng lớn**: chi phí 8,56–8,71 so với 17,22. Đây là lý do nhiều bài hướng dẫn kết luận "SMOTE giúp ích".
- **Khi mỗi mô hình được chọn ngưỡng riêng trên validation, khoảng cách biến mất.** Mô hình gốc với ngưỡng 0,020 tốn 7,08; các phương pháp còn lại tốn 7,26–7,38.
- **Xác suất trung bình nhảy từ 0,010 lên 0,17–0,18.** Mô hình đã học một thế giới mà gian lận chiếm một nửa. Phần V sẽ xử lý chuyện này.

![Chi phí trên test của năm cách huấn luyện ở ngưỡng 0,5 và ngưỡng đã chọn](assets/img/posts/du-lieu-mat-can-bang/methods.svg "Hình 3. Chi phí mỗi giao dịch trên test. Cột nhạt: ngưỡng 0,5. Cột đậm: ngưỡng chọn trên validation. Resampling chủ yếu làm việc của một ngưỡng thấp hơn.")

Ngưỡng tối ưu của các mô hình đã cân bằng rơi vào 0,70–0,78. Con số này không ngẫu nhiên. Nếu đổi ngưỡng 0,0244 của thế giới 1% sang thế giới 50/50 bằng công thức ở phần V, ta được khoảng 0,72. Vậy resampling và dời ngưỡng là hai cách làm cùng một việc. Cách thứ hai rẻ hơn, giữ nguyên xác suất, và không phải sinh thêm 29.000 điểm giả.

### 3. Khi nào cân bằng lại thật sự có ích

Kết luận trên đúng cho mô hình tuyến tính trên bộ dữ liệu này. Cân bằng lại vẫn có chỗ dùng:

- **Mô hình mà quá trình học bị lớp đa số lấn át.** Cây quyết định với ràng buộc số mẫu tối thiểu ở lá có thể không bao giờ tách ra một lá chứa toàn gian lận. Mạng nơ-ron huấn luyện bằng mini-batch có thể gặp nhiều batch không có mẫu dương nào. Class weight hoặc lấy mẫu cân bằng theo batch giúp gradient có tín hiệu.
- **Dữ liệu quá lớn.** Undersampling lớp âm làm huấn luyện nhanh hơn nhiều lần. Ở đây mô hình học từ 588 dòng vẫn đạt ROC-AUC 0,946 so với 0,949. Sau đó chỉ cần hiệu chỉnh xác suất như phần V.
- **Ngưỡng không chỉnh được.** Nếu hệ thống phía sau cố định ngưỡng 0,5 mà bạn không sửa được, class weight là cách gián tiếp để dời ngưỡng.

Thứ tự mình hay thử: mô hình gốc với ngưỡng theo chi phí trước, rồi mới đến class weight, cuối cùng mới đến SMOTE. Mỗi bước phải thắng bước trước trên validation sau khi đã chọn ngưỡng, nếu không thì giữ bước đơn giản hơn.

---

## V. Resampling làm hỏng calibration

### 1. Xác suất bị thổi phồng 17 lần

Mô hình undersample dự đoán xác suất gian lận trung bình 0,178 trên tập test, trong khi tỷ lệ thật là 0,0102. Nếu đội rủi ro dùng con số này để ước tính tổn thất, họ sẽ thấy gian lận nhiều gấp 17 lần thực tế. Xếp hạng vẫn đúng (AUC không đổi), nhưng thang xác suất thì sai. Đó là lỗi calibration theo đúng nghĩa trong bài về xác suất dự đoán.

*Xem thêm:* calibration curve, CITL và ECE, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### 2. Công thức hiệu chỉnh prior

Theo định lý Bayes, \(P(y=1 \mid x)\) tỷ lệ với \(P(x \mid y=1)\,\pi\). Resampling thay đổi tỷ lệ lớp \(\pi\) thành \(\pi_s\) (ở đây là 0,5) nhưng, về lý tưởng, không đổi phân phối \(P(x \mid y)\) của từng lớp. Vì thế ta chỉ cần đổi lại phần prior trong odds:

$$
\operatorname{logit} p = \operatorname{logit} p_s - \log\frac{\pi_s}{1-\pi_s} + \log\frac{\pi}{1-\pi}
$$

trong đó \(p_s\) là xác suất của mô hình đã huấn luyện trên dữ liệu cân bằng, \(\pi\) là tỷ lệ dương thật trong tập train gốc. Với undersampling giữ lại tỷ lệ \(\beta\) của lớp âm, công thức trên tương đương dạng hay gặp:

$$
p = \frac{\beta\, p_s}{\beta\, p_s - p_s + 1}
$$

Class weight \(w\) cho lớp dương tương đương prior \(\pi_s = w n_1 / (w n_1 + n_0)\), ở đây cũng bằng 0,5.

```
def prior_correct(p_s, pi_s, pi):               # đổi từ prior lúc train về prior thật
    odds = p_s / (1 - p_s) * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    return odds / (1 + odds)

def brier(y, p):
    return np.mean((p - y) ** 2)

pi = y_tr.mean()
print(f"true fraud rate on test: {y_te.mean():.4f}")
print("method        mean p -> corrected  Brier  -> corrected  cost@t_bayes")
for name in models:
    p = predict(models[name], X_te)
    q = prior_correct(p, pi if name == "baseline" else 0.5, pi)
    print(f"{name:13} {p.mean():.4f} -> {q.mean():.4f}     {brier(y_te, p):.4f} -> {brier(y_te, q):.4f}"
          f"  {cost_per_tx(y_te, q, t_bayes):8.2f}")
```

```text
true fraud rate on test: 0.0102
method        mean p -> corrected  Brier  -> corrected  cost@t_bayes
baseline      0.0097 -> 0.0097     0.0081 -> 0.0081      7.11
class weight  0.1839 -> 0.0104     0.0923 -> 0.0081      7.40
oversample    0.1835 -> 0.0104     0.0921 -> 0.0081      7.43
undersample   0.1779 -> 0.0095     0.0875 -> 0.0082      7.42
SMOTE         0.1687 -> 0.0107     0.0865 -> 0.0082      7.18
```

Sau hiệu chỉnh, xác suất trung bình của cả bốn mô hình về lại 0,0095–0,0107, sát tỷ lệ thật 0,0102. Brier score (sai số bình phương của xác suất) giảm từ khoảng 0,09 về 0,0081–0,0082, bằng mô hình gốc. Và ngưỡng 0,0244 suy từ chi phí lại dùng được trực tiếp, không cần dò: chi phí 7,18–7,43.

![Biểu đồ calibration của mô hình undersample trước và sau hiệu chỉnh prior](assets/img/posts/du-lieu-mat-can-bang/calibration-shift.svg "Hình 4. Mô hình undersample trên tập test, 10 nhóm có số mẫu bằng nhau, hai trục log. Trước hiệu chỉnh (đỏ), mọi điểm nằm xa bên phải đường chéo. Sau hiệu chỉnh (xanh), các điểm về gần đường chéo.")

SMOTE thay đổi cả \(P(x \mid y=1)\) vì nó tạo ra điểm mới, nên với SMOTE công thức chỉ là xấp xỉ. Trên dữ liệu này xấp xỉ khá tốt (0,0107), nhưng nên kiểm tra lại bằng calibration curve. Nói chung, đã resample thì phải hiệu chỉnh lại xác suất, hoặc calibrate trên một tập validation giữ nguyên tỷ lệ thật.

---

## VI. Những cái bẫy khi đánh giá

Mọi so sánh ở các phần trước đều chấm trên một tập test giữ nguyên tỷ lệ gian lận thật. Khi chuyển sang cross-validation hoặc so hai mô hình với nhau, có ba chỗ dễ làm sai mà kết quả vẫn trông hợp lý.

### 1. Chỉ resample bên trong phần train

Lỗi kinh điển là cân bằng toàn bộ dữ liệu trước, rồi mới chia fold cross-validation. Mình gộp train và validation (45.000 giao dịch, 456 vụ gian lận) và thử cả hai cách:

```
X_all, y_all = np.r_[X_tr, X_va], np.r_[y_tr, y_va]
rng = np.random.default_rng(11)

def stratified_folds(y, k, rng):
    fold = np.empty(len(y), dtype=int)
    for c in (0, 1):                              # chia riêng từng lớp
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % k
    return fold

def cv_pr_auc(X, y, fold, resample_train):
    scores = []
    for f in range(fold.max() + 1):
        Xa, ya = X[fold != f], y[fold != f]
        if resample_train:
            Xa, ya = oversample(Xa, ya, rng)
        scores.append(pr_auc(y[fold == f], predict(fit_logreg(Xa, ya), X[fold == f])))
    return np.mean(scores)

# Sai: oversample cả bộ dữ liệu rồi mới chia fold
X_big, y_big = oversample(X_all, y_all, rng)
wrong = cv_pr_auc(X_big, y_big, stratified_folds(y_big, 5, rng), False)
# Đúng: chia fold trước, chỉ oversample phần train của từng fold
right = cv_pr_auc(X_all, y_all, stratified_folds(y_all, 5, rng), True)
print(f"oversample before split: PR-AUC = {wrong:.3f}")
print(f"oversample inside folds: PR-AUC = {right:.3f}")

random_fold = rng.permutation(len(y_all)) % 5
strat_fold = stratified_folds(y_all, 5, rng)
print("fraud per fold, random    :", [int(y_all[random_fold == f].sum()) for f in range(5)])
print("fraud per fold, stratified:", [int(y_all[strat_fold == f].sum()) for f in range(5)])
```

```text
oversample before split: PR-AUC = 0.953
oversample inside folds: PR-AUC = 0.381
fraud per fold, random    : [98, 95, 85, 80, 98]
fraud per fold, stratified: [92, 91, 91, 91, 91]
```

Cách sai cho PR-AUC 0,953, cách đúng cho 0,381. Có hai nguyên nhân chồng lên nhau. Một: bản sao của cùng một vụ gian lận nằm ở cả fold train lẫn fold đánh giá, nên mô hình được chấm trên chính dữ liệu nó đã thấy. Hai: fold đánh giá giờ có 50% gian lận, nên mốc ngẫu nhiên của PR-AUC nhảy từ 0,01 lên 0,5, như đã nói ở phần II. Với SMOTE, rò rỉ khó thấy hơn: điểm nhân tạo nằm giữa hai mẫu dương thật, và một trong hai có thể nằm trong fold đánh giá.

Quy tắc: tập đánh giá phải giữ nguyên phân phối thật. Mọi bước "học từ dữ liệu", gồm resample, SMOTE, chuẩn hóa, chọn đặc trưng, đều chỉ được fit trên phần train của từng fold, tốt nhất là gói chung trong một pipeline.

*Xem thêm:* rò rỉ dữ liệu khi tiền xử lý và cách gói pipeline, trong bài [Làm sạch dữ liệu và feature engineering](#post-feature-engineering)

### 2. Chia fold phân tầng

Dòng cuối của output trên so hai cách chia 5 fold. Chia ngẫu nhiên cho số vụ gian lận mỗi fold từ 80 đến 98. Chia phân tầng (stratified), tức xáo và chia riêng từng lớp, cho 91–92 ở mọi fold. Với 45.000 dòng thì chênh lệch chưa lớn, nhưng với 2.000 dòng và 20 vụ gian lận, một fold ngẫu nhiên có thể chỉ có 1–2 vụ, và PR-AUC của fold đó gần như vô nghĩa. Luôn chia phân tầng khi lớp dương hiếm. Nếu gian lận thay đổi theo thời gian, cần chia theo thời gian thay vì xáo ngẫu nhiên, và vẫn kiểm tra số vụ trong mỗi khoảng.

### 3. Ít mẫu dương thì phương sai lớn

Tập test có 15.000 giao dịch, nghe nhiều, nhưng PR-AUC chỉ phụ thuộc vào 153 vụ gian lận. Bootstrap cho biết con số 0,347 dao động bao nhiêu:

```
rng = np.random.default_rng(5)
p_base, p_smote = predict(models["baseline"], X_te), predict(models["SMOTE"], X_te)
boot, diff = [], []
for _ in range(2000):
    i = rng.integers(0, len(y_te), len(y_te))   # lấy mẫu có hoàn lại trên tập test
    a, b = pr_auc(y_te[i], p_base[i]), pr_auc(y_te[i], p_smote[i])
    boot.append(a); diff.append(a - b)
lo, hi = np.percentile(boot, [2.5, 97.5])
dlo, dhi = np.percentile(diff, [2.5, 97.5])
print(f"baseline PR-AUC = {pr_auc(y_te, p_base):.3f}, 95% CI [{lo:.3f}, {hi:.3f}]")
print(f"baseline - SMOTE = {pr_auc(y_te, p_base) - pr_auc(y_te, p_smote):+.3f}, 95% CI [{dlo:+.3f}, {dhi:+.3f}]")
```

```text
baseline PR-AUC = 0.347, 95% CI [0.268, 0.425]
baseline - SMOTE = +0.013, 95% CI [-0.001, +0.029]
```

Khoảng tin cậy 95% của PR-AUC mô hình gốc là [0,268; 0,425], rộng gần 0,16. Trong khi đó, chênh lệch lớn nhất giữa năm phương pháp ở phần IV chỉ là 0,019. Nếu chỉ nhìn bảng kết quả mà không có khoảng tin cậy, rất dễ tuyên bố "mô hình gốc thắng SMOTE" hay ngược lại.

Cách so đúng là **bootstrap theo cặp**: dùng cùng một mẫu bootstrap cho cả hai mô hình rồi lấy hiệu. Vì hai mô hình cùng gặp may hoặc gặp xui trên cùng một mẫu, phần nhiễu chung bị trừ đi. Khoảng tin cậy của hiệu chỉ còn [−0,001; +0,029], hẹp hơn nhiều, nhưng vẫn chạm 0. Kết luận trung thực: trên dữ liệu này, chưa đủ bằng chứng để nói phương pháp nào xếp hạng tốt hơn.

![Phân phối bootstrap của PR-AUC và của chênh lệch theo cặp](assets/img/posts/du-lieu-mat-can-bang/bootstrap.svg "Hình 5. 2.000 mẫu bootstrap của tập test. Trái: PR-AUC của mô hình gốc trải rộng từ 0,27 đến 0,43. Phải: hiệu PR-AUC theo cặp giữa mô hình gốc và SMOTE, hẹp hơn nhiều nhưng khoảng tin cậy vẫn chạm 0.")

*Xem thêm:* bootstrap và khoảng tin cậy, trong bài [Xác suất và suy luận thống kê](#post-xac-suat-va-suy-luan)

---

## VII. Khi mẫu dương cực hiếm: góc nhìn phát hiện bất thường

Nếu chỉ có vài vụ gian lận được gán nhãn, hoặc không có vụ nào, có thể đổi cách đặt bài toán: học xem "bình thường" trông thế nào, rồi đánh dấu những gì lệch xa bình thường. Đó là **phát hiện bất thường** (anomaly detection). Cách đơn giản nhất là khoảng cách Mahalanobis tới trung tâm của các giao dịch bình thường, có tính đến phương sai và tương quan giữa các đặc trưng. Các phương pháp như Isolation Forest hay autoencoder theo cùng tinh thần, chỉ khác cách đo "lệch".

```
N = X_tr[y_tr == 0]                              # chỉ học từ giao dịch bình thường
mu, inv_cov = N.mean(0), np.linalg.inv(np.cov(N, rowvar=False))

def maha(X):                                     # khoảng cách Mahalanobis bình phương
    D = X - mu
    return np.einsum("ij,jk,ik->i", D, inv_cov, D)

print(f"Mahalanobis, no labels    : PR-AUC = {pr_auc(y_te, maha(X_te)):.3f}")
rng = np.random.default_rng(3)
pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
for k in [3, 10, 30, 294]:
    s = [pr_auc(y_te, predict(fit_logreg(X_tr[idx], y_tr[idx]), X_te))
         for idx in (np.r_[neg, rng.choice(pos, k, replace=False)] for _ in range(10))]
    print(f"logistic, {k:3} fraud labels: PR-AUC = {np.mean(s):.3f}")

# Kiểu gian lận mới: thử thẻ bằng nhiều giao dịch rất nhỏ liên tiếp
m = 40
X_new = np.c_[rng.normal(0.5, 0.4, m), rng.random(m) < 0.25, np.log1p(rng.exponential(5, m)),
              np.zeros(m), rng.poisson(15, m), np.zeros(m)].astype(float)
X_mix = np.r_[X_te[y_te == 0], X_new]
y_mix = np.r_[np.zeros((y_te == 0).sum(), dtype=int), np.ones(m, dtype=int)]
for name, s in [("logistic", predict(models["baseline"], X_mix)), ("Mahalanobis", maha(X_mix))]:
    top = np.argsort(-s)[: len(s) // 100]        # ngân sách: xem xét 1% giao dịch
    print(f"new pattern, {name:11}: PR-AUC = {pr_auc(y_mix, s):.3f}, caught {y_mix[top].sum()}/{m} in top 1%")
```

```text
Mahalanobis, no labels    : PR-AUC = 0.109
logistic,   3 fraud labels: PR-AUC = 0.149
logistic,  10 fraud labels: PR-AUC = 0.296
logistic,  30 fraud labels: PR-AUC = 0.326
logistic, 294 fraud labels: PR-AUC = 0.347
new pattern, logistic   : PR-AUC = 0.010, caught 1/40 in top 1%
new pattern, Mahalanobis: PR-AUC = 0.877, caught 36/40 in top 1%
```

Kết quả có hai mặt.

**Mặt thứ nhất: bất thường không đồng nghĩa với gian lận.** Không cần nhãn nào, Mahalanobis đạt PR-AUC 0,109, gấp 11 lần ngẫu nhiên. Nhưng logistic regression chỉ với 3 vụ gian lận có nhãn (trung bình 10 lần lấy mẫu) đã đạt 0,149, và với 10 vụ đạt 0,296. Mahalanobis đánh dấu mọi thứ lạ theo bất kỳ hướng nào, kể cả những giao dịch nhỏ bất thường, vốn lạ nhưng vô hại. Một ít nhãn cho mô hình biết **hướng** nào là đáng ngờ.

**Mặt thứ hai: mô hình có giám sát chỉ bắt được kiểu gian lận nó đã thấy.** Mình chèn 40 giao dịch theo một kiểu mới: thử thẻ bằng hàng loạt giao dịch rất nhỏ liên tiếp. Mô hình logistic học rằng số tiền lớn mới đáng ngờ, nên chấm các giao dịch này rất thấp: PR-AUC 0,010, chỉ 1 trên 40 vụ lọt vào 1% giao dịch bị xem xét. Mahalanobis không có định kiến về hướng, chỉ thấy chúng rất lạ: PR-AUC 0,877, bắt 36 trên 40 vụ.

Trong thực tế, hai cách này bổ sung cho nhau. Mô hình có giám sát xử lý các kiểu gian lận đã biết. Điểm bất thường được dùng làm thêm một đặc trưng, hoặc đưa top bất thường vào một hàng đợi riêng cho người xem xét. Các vụ được xác nhận trở thành nhãn mới cho lần huấn luyện sau.

---

## VIII. Câu hỏi phỏng vấn và tóm tắt

### 1. Câu hỏi thường gặp

1. **Mô hình đạt accuracy 99% trên dữ liệu 1% dương. Bạn nhận xét gì?** Gợi ý: mô hình luôn đoán "âm" cũng đạt \(1 - \pi\). Hỏi confusion matrix, recall, precision, PR-AUC.
2. **Khi nào dùng PR-AUC thay cho ROC-AUC?** Gợi ý: khi lớp dương hiếm và chi phí cảnh báo sai quan trọng. ROC dùng FPR với mẫu số là cả lớp âm nên che mất số lượng FP. Mốc PR-AUC là tỷ lệ dương, và PR-AUC phụ thuộc tỷ lệ dương.
3. **Chọn ngưỡng thế nào?** Gợi ý: từ ma trận chi phí, \(t^* = C_{FP}/(C_{FP}+C_{FN})\) nếu xác suất đã calibrate. Nếu không, dò trên validation. Không bao giờ chọn trên test.
4. **SMOTE hoạt động ra sao, có nhược điểm gì?** Gợi ý: nội suy giữa mẫu dương và láng giềng dương. Nhược điểm: sinh giá trị vô nghĩa cho đặc trưng phân loại, khuếch đại nhãn nhiễu, làm lệch calibration, dễ rò rỉ nếu làm trước khi chia dữ liệu.
5. **Class weight và đổi ngưỡng khác nhau thế nào?** Gợi ý: với mô hình tuyến tính, gần như tương đương; class weight dời hệ số chặn. Đổi ngưỡng rẻ hơn và giữ nguyên xác suất.
6. **Sau khi undersample, xác suất dự đoán bị sai. Sửa thế nào?** Gợi ý: hiệu chỉnh prior bằng cách cộng \(\log\frac{\pi}{1-\pi} - \log\frac{\pi_s}{1-\pi_s}\) vào logit, hoặc calibrate trên validation giữ tỷ lệ thật.
7. **Resample trước hay sau khi chia cross-validation?** Gợi ý: sau, và chỉ trên phần train của từng fold. Tập đánh giá giữ phân phối thật. Chia phân tầng.
8. **Tập test chỉ có 150 mẫu dương. Mô hình A hơn B 0,01 PR-AUC. Có kết luận được không?** Gợi ý: dùng bootstrap theo cặp để lấy khoảng tin cậy của hiệu. Thường là chưa đủ.

### 2. Tóm tắt

| Chủ đề | Ý chính | Bẫy thường gặp |
| --- | --- | --- |
| Accuracy | Đoán toàn "âm" đạt \(1-\pi\) | Báo cáo 99% như một thành tích |
| ROC-AUC | Khả năng xếp hạng, không phụ thuộc \(\pi\) | Che mất số lượng cảnh báo sai |
| PR-AUC | Mốc bằng \(\pi\), gần với chi phí vận hành | So giữa hai tập có \(\pi\) khác nhau |
| Ngưỡng | \(t^* = C_{FP}/(C_{FP}+C_{FN})\) | Dùng 0,5 mặc định; chọn ngưỡng trên test |
| Resampling, SMOTE | Chủ yếu dời ngưỡng | So ở ngưỡng 0,5 rồi kết luận "SMOTE thắng" |
| Calibration | Hiệu chỉnh prior sau khi resample | Dùng xác suất đã bị thổi phồng |
| Đánh giá | Resample trong fold, chia phân tầng | Resample trước khi chia dữ liệu |
| Phương sai | Bootstrap theo cặp | Tin chênh lệch 0,01 với 150 mẫu dương |
| Bất thường | Bắt kiểu gian lận mới | Coi "lạ" là "gian lận" |

Khi lớp cần tìm chỉ chiếm 1%, thuật toán cân bằng dữ liệu chỉ là phần nhỏ của công việc. Phần lớn là trả lời ba câu hỏi: đang đo bằng thước nào, mỗi loại lỗi tốn bao nhiêu, và con số mình thấy sẽ dao động bao nhiêu nếu làm lại với dữ liệu khác.

<!-- EN -->

## I. A 99% accurate model that catches no fraud at all

Say you are asked to build a model that detects fraudulent card transactions. After an afternoon of work you report: "Accuracy on the test set is 99%." That sounds good. But if only 1 in 100 transactions is fraud, a "model" that always answers "not fraud" also scores exactly 99%. It catches nothing.

This is the **imbalanced data** problem: the class you are looking for (fraud, a rare disease, a machine about to fail, a customer about to churn) makes up a tiny share of the data. This post walks through the whole workflow on one invented dataset: which metric to use, how to pick a threshold, whether to resample or use SMOTE, how resampling breaks probabilities, how to evaluate without fooling yourself, and when to switch to anomaly detection.

### 1. An invented transaction dataset

I generate the data with numpy so I know the "truth" for certain. Each transaction has 6 features: log amount, whether it happened late at night, distance from the usual location, a new device, the number of transactions in the past 24 hours, and a foreign card or IP. The fraud label comes from a logistic function of these features, with the intercept chosen so the fraud rate is about 1%.

```
import numpy as np

def make_data(n, rng):
    log_amount = rng.normal(3.5, 1.0, n)        # log of the transaction amount
    night = rng.random(n) < 0.25                 # transaction between 0:00 and 6:00
    log_dist = np.log1p(rng.exponential(5, n))   # log distance from usual location (km)
    new_device = rng.random(n) < 0.05            # device seen for the first time
    tx_24h = rng.poisson(2, n)                   # transactions in the past 24 hours
    foreign = rng.random(n) < 0.03               # foreign card or IP
    X = np.c_[log_amount, night, log_dist, new_device, tx_24h, foreign].astype(float)
    z = (-10.6 + 1.6 * (log_amount - 3.5) + 1.8 * night + 1.1 * log_dist
         + 2.9 * new_device + 0.6 * tx_24h + 2.5 * foreign)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y

rng = np.random.default_rng(2026)
X_tr, y_tr = make_data(30_000, rng)
X_va, y_va = make_data(15_000, rng)
X_te, y_te = make_data(15_000, rng)
for name, y in [("train", y_tr), ("val", y_va), ("test", y_te)]:
    print(f"{name:5}: {len(y):,} transactions, {y.sum()} fraud ({y.mean():.2%})")
print(f"Always predict 'not fraud' on test: accuracy = {1 - y_te.mean():.2%}")
```

```text
train: 30,000 transactions, 294 fraud (0.98%)
val  : 15,000 transactions, 162 fraud (1.08%)
test : 15,000 transactions, 153 fraud (1.02%)
Always predict 'not fraud' on test: accuracy = 98.98%
```

Three independent sets: train has 30,000 transactions (294 frauds), validation 15,000 (162) and test 15,000 (153). Validation is for choosing the threshold. Test is only for the final report.

### 2. Accuracy measures the wrong thing

With a fraud rate \(\pi\), the model that always says "no" has:

$$
\text{accuracy} = 1 - \pi
$$

On the test set \(\pi = 1.02\%\), so accuracy is 98.98%. A real model has to beat this to be useful, and there are only 1.02 percentage points of room left. Accuracy mostly measures the majority class. The confusion matrix, precision, recall and F1 are defined in the evaluation post, so I will not repeat them here. Instead I go straight to what is special when the positive class is only 1%.

*See also:* confusion matrix, precision, recall, ROC and PR, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## II. Great ROC-AUC, low PR-AUC: the same model

Once accuracy is out, the two metrics usually used instead are ROC-AUC and PR-AUC. On the same model, these two numbers can tell very different stories.

### 1. Logistic regression in numpy

The model used throughout the post is logistic regression, trained with Newton's method (IRLS). The function also takes per-sample weights `w`, which I reuse in section IV. The two metrics are written out directly. ROC-AUC uses the Mann–Whitney formula: the probability that a random fraud scores higher than a random normal transaction. PR-AUC uses average precision: the mean precision at the position of each fraud when transactions are sorted by score, highest first.

```
def fit_logreg(X, y, w=None, l2=1e-3, iters=30):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.ones(len(y)) if w is None else w      # per-sample weights
    beta = np.zeros(Xb.shape[1])
    for _ in range(iters):                        # Newton (IRLS)
        p = 1 / (1 + np.exp(-Xb @ beta))
        grad = Xb.T @ (w * (p - y)) + l2 * beta
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + l2 * np.eye(len(beta))
        beta -= np.linalg.solve(H, grad)
    return beta

def predict(beta, X):
    return 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))

def roc_auc(y, s):                                # Mann-Whitney: P(s+ > s-)
    r = s.argsort().argsort() + 1
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def pr_auc(y, s):                                 # average precision
    yy = y[np.argsort(-s)]
    precision = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return precision[yy == 1].mean()

beta = fit_logreg(X_tr, y_tr)
p_te = predict(beta, X_te)
print(f"ROC-AUC = {roc_auc(y_te, p_te):.3f}")
print(f"PR-AUC  = {pr_auc(y_te, p_te):.3f}  (random model: {y_te.mean():.3f})")
```

```text
ROC-AUC = 0.949
PR-AUC  = 0.347  (random model: 0.010)
```

A ROC-AUC of 0.949 sounds like an excellent model. A PR-AUC of 0.347 sounds mediocre. Both are correct, because they answer two different questions.

### 2. Why the two numbers disagree

Look at a few concrete thresholds on the test set:

```
def confusion(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn

for t in [0.5, 0.2, 0.05, 0.02]:
    tp, fp, fn, tn = confusion(y_te, p_te, t)
    print(f"t={t:<4}  TP={tp:3}  FP={fp:4}  recall={tp/(tp+fn):.2f}  "
          f"FPR={fp/(fp+tn):.3f}  precision={tp/(tp+fp):.2f}")
```

```text
t=0.5   TP= 24  FP=   7  recall=0.16  FPR=0.000  precision=0.77
t=0.2   TP= 51  FP=  91  recall=0.33  FPR=0.006  precision=0.36
t=0.05  TP=104  FP= 475  recall=0.68  FPR=0.032  precision=0.18
t=0.02  TP=127  FP=1083  recall=0.83  FPR=0.073  precision=0.10
```

At threshold 0.05 the model catches 104 of 153 frauds (recall 0.68) and flags only 3.2% of normal transactions. On the ROC curve that is a very nice point, close to the top-left corner. But 3.2% of almost 15,000 normal transactions is 475 false alarms, 4.6 times the number of frauds caught. If the review team makes 579 calls, 475 of them bother innocent customers. Precision is only 0.18.

The denominator of the FPR is the whole negative class. When negatives outnumber positives 99 to 1, a small FPR is still a large number of false alarms. ROC "dilutes" false positives into a huge denominator, while precision puts FP right next to TP.

![ROC curve and precision-recall curve of the same model](assets/img/posts/du-lieu-mat-can-bang/roc-vs-pr.svg "Figure 1. The same model on the test set. Left: the ROC curve hugs the top corner, AUC 0.949. Right: precision drops quickly as recall rises, PR-AUC only 0.347. The red dot is threshold 0.05 on both curves.")

### 3. How to read PR-AUC

Three things to remember:

- **The PR-AUC baseline is the positive rate, not 0.5.** A random model has precision \(\pi\) at every recall level, so its PR-AUC is 0.010. A score of 0.347 is 34 times random.
- **ROC-AUC does not depend on the positive rate. PR-AUC does.** For the same model, if fraud rises from 1% to 5%, ROC-AUC stays the same and PR-AUC goes up. So never compare PR-AUC across datasets with different positive rates. Section VI shows how dangerous this trap is.
- **Use ROC-AUC to compare ranking ability, and PR-AUC to picture the operational cost.** When the end user is a team that handles every alert, precision is what they feel every day.

---

## III. Choosing the threshold from costs

Logistic regression outputs a probability. Turning it into a "block or allow" decision needs a threshold. The default of 0.5 only makes sense when both kinds of error cost the same, which is almost never true for fraud.

### 1. The cost matrix

I assign a cost (in thousand VND) to each cell:

| | Predicted: normal | Predicted: fraud |
| --- | --- | --- |
| Actual: normal | 0 | 50 (verification call, annoyed customer) |
| Actual: fraud | 2,000 (average loss per fraud) | 0 |

Missing a fraud costs 40 times as much as a false alarm. This number is a business decision, not something the data scientist picks. Our job is to ask until we get it, even if it is only a rough estimate.

### 2. The optimal threshold in theory

For a transaction with fraud probability \(p\) (assuming the probability is correct), blocking it has expected cost \((1-p)\,C_{FP}\) and allowing it has expected cost \(p\,C_{FN}\). Block when blocking is cheaper:

$$
(1-p)\,C_{FP} < p\,C_{FN} \iff p > t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}
$$

With \(C_{FP} = 50\) and \(C_{FN} = 2000\), we get \(t^* = 50/2050 \approx 0.0244\). The optimal threshold is 20 times lower than 0.5. The formula only works when the probabilities are calibrated. Section V comes back to this condition.

### 3. Checking it on data

I compute the average cost per transaction for each threshold, pick the best threshold on validation, then compare on test:

```
C_FP, C_FN = 50, 2000                  # thousand VND: one false alarm, one missed fraud

def cost_per_tx(y, p, t):
    tp, fp, fn, tn = confusion(y, p, t)
    return (C_FP * fp + C_FN * fn) / len(y)

p_va = predict(beta, X_va)
grid = np.arange(0.001, 1, 0.001)
t_best = grid[np.argmin([cost_per_tx(y_va, p_va, t) for t in grid])]
t_bayes = C_FP / (C_FP + C_FN)

print(f"Flag nothing : {C_FN * y_te.mean():.2f} per transaction")
for name, t in [("t = 0.5", 0.5), ("t from costs", t_bayes), ("t tuned on val", t_best)]:
    print(f"{name:14}: t = {t:.4f}, test cost = {cost_per_tx(y_te, p_te, t):.2f}")
```

```text
Flag nothing : 20.40 per transaction
t = 0.5       : t = 0.5000, test cost = 17.22
t from costs  : t = 0.0244, test cost = 7.11
t tuned on val: t = 0.0200, test cost = 7.08
```

Doing nothing (blocking no transaction) costs 20.40 thousand VND per transaction. Threshold 0.5 only brings that down to 17.22, because it catches just 16% of frauds. The threshold of 0.0244 derived from the cost matrix brings it down to 7.11, almost 60% below threshold 0.5. The threshold tuned on validation (0.020) gives 7.08, nearly the same. When the probabilities can be trusted, there is no need to search: the formula gives the answer directly.

![Expected cost per transaction as a function of the threshold](assets/img/posts/du-lieu-mat-can-bang/cost-threshold.svg "Figure 2. Average cost per transaction by threshold (log axis). The bottom of the curve sits around the cost-derived threshold of 0.0244. Threshold 0.5 costs almost as much as blocking nothing.")

The bottom of the curve is fairly flat between 0.01 and 0.05. That is good news: if the cost estimates are a little off, the decision does not get much worse. The threshold is a hyperparameter like any other: choose it on validation, never on test.

*See also:* choosing hyperparameters on validation and logging experiments, in [Hyperparameter tuning and experiment tracking](#post-toi-uu-sieu-tham-so)

---

## IV. Class weights, oversampling, undersampling and SMOTE

Section III handled the imbalance only by moving the threshold, without touching the data. The most common advice for imbalanced data, though, is "rebalance the data". There are four usual ways:

- **Class weights**: keep the data, but multiply the loss of each positive by \(n_0/n_1\) (about 101 here).
- **Random oversampling**: duplicate random positives until the two classes are equal.
- **Random undersampling**: drop random negatives until the two classes are equal. Here only 294 of almost 30,000 negatives remain.
- **SMOTE**: create synthetic positives by interpolating between a positive and one of its \(k\) nearest positive neighbors.

### 1. SMOTE in numpy

For each positive \(x_i\), SMOTE picks a random neighbor \(x_j\) among its \(k = 5\) nearest positive neighbors and creates a new point \(x_i + \lambda (x_j - x_i)\) with \(\lambda\) random in \([0, 1]\). The new point lies on the segment between two positives. Distances must be measured after standardizing, otherwise features on a large scale dominate.

```
def oversample(X, y, rng):                       # duplicate positives until 1:1
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.r_[neg, pos, rng.choice(pos, len(neg) - len(pos))]
    return X[idx], y[idx]

def undersample(X, y, rng):                      # drop negatives until 1:1
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.r_[rng.choice(neg, len(pos), replace=False), pos]
    return X[idx], y[idx]

def smote(X, y, rng, k=5):                       # interpolate between a positive and a neighbor
    P = X[y == 1]
    Z = (P - X.mean(0)) / X.std(0)               # standardize before measuring distance
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    n_new = (y == 0).sum() - len(P)
    i = rng.integers(0, len(P), n_new)
    j = nn[i, rng.integers(0, k, n_new)]
    lam = rng.random((n_new, 1))
    S = P[i] + lam * (P[j] - P[i])
    return np.r_[X, S], np.r_[y, np.ones(n_new, dtype=int)]

def tune(p_va):
    return grid[np.argmin([cost_per_tx(y_va, p_va, t) for t in grid])]

rng = np.random.default_rng(7)
w_bal = np.where(y_tr == 1, (y_tr == 0).sum() / y_tr.sum(), 1.0)
models = {
    "baseline": fit_logreg(X_tr, y_tr),
    "class weight": fit_logreg(X_tr, y_tr, w=w_bal),
    "oversample": fit_logreg(*oversample(X_tr, y_tr, rng)),
    "undersample": fit_logreg(*undersample(X_tr, y_tr, rng)),
    "SMOTE": fit_logreg(*smote(X_tr, y_tr, rng)),
}
print("method        ROC-AUC  PR-AUC  cost@0.5  t_tuned  cost@t  mean p")
for name, b in models.items():
    p, t = predict(b, X_te), tune(predict(b, X_va))
    print(f"{name:13} {roc_auc(y_te, p):7.3f} {pr_auc(y_te, p):7.3f} "
          f"{cost_per_tx(y_te, p, 0.5):9.2f} {t:8.3f} {cost_per_tx(y_te, p, t):7.2f} {p.mean():7.3f}")
```

```text
method        ROC-AUC  PR-AUC  cost@0.5  t_tuned  cost@t  mean p
baseline        0.949   0.347     17.22    0.020    7.08   0.010
class weight    0.948   0.341      8.69    0.739    7.26   0.184
oversample      0.948   0.342      8.71    0.739    7.38   0.184
undersample     0.946   0.328      8.60    0.779    7.34   0.178
SMOTE           0.947   0.334      8.56    0.704    7.31   0.169
```

Two weaknesses of SMOTE are visible in the code. First, it interpolates binary features too: the `night` or `new_device` value of a synthetic point can be 0.37, a value that does not exist in real life. The SMOTE-NC variant handles categorical features separately for this reason. Second, if a positive sits in the middle of the negative region (a noisy label, or a fraud that looks completely normal), SMOTE scatters more positives into that very region.

### 2. A fair comparison

Read the results column by column:

- **ROC-AUC and PR-AUC barely move.** No method ranks better than the baseline model. For logistic regression, rebalancing the data mostly shifts the intercept, while the direction of the decision boundary stays almost the same.
- **At threshold 0.5, resampling looks like a big win**: a cost of 8.56–8.71 against 17.22. This is why many tutorials conclude that "SMOTE helps".
- **Once each model gets its own threshold on validation, the gap disappears.** The baseline with threshold 0.020 costs 7.08; the other methods cost 7.26–7.38.
- **The mean probability jumps from 0.010 to 0.17–0.18.** The model has learned a world where half the transactions are fraud. Section V deals with this.

![Test cost of five training strategies at threshold 0.5 and at the tuned threshold](assets/img/posts/du-lieu-mat-can-bang/methods.svg "Figure 3. Cost per transaction on test. Light bars: threshold 0.5. Dark bars: threshold chosen on validation. Resampling mostly does the job of a lower threshold.")

The optimal thresholds of the rebalanced models fall between 0.70 and 0.78. That is not a coincidence. If you map the threshold of 0.0244 from the 1% world into the 50/50 world with the formula in section V, you get about 0.72. So resampling and moving the threshold are two ways of doing the same thing. The second is cheaper, keeps the probabilities intact, and does not need 29,000 fake points.

### 3. When rebalancing really helps

The conclusion above holds for a linear model on this dataset. Rebalancing still has its uses:

- **Models whose training is swamped by the majority class.** A decision tree with a minimum number of samples per leaf may never split off a leaf that is all fraud. A neural network trained on mini-batches may see many batches with no positives at all. Class weights or class-balanced batch sampling give the gradient a signal.
- **Very large data.** Undersampling the negatives makes training many times faster. Here a model trained on 588 rows still reaches a ROC-AUC of 0.946 against 0.949. Afterwards, just correct the probabilities as in section V.
- **A threshold you cannot change.** If a downstream system hard-codes 0.5 and you cannot change it, class weights are an indirect way to move the threshold.

The order I usually try: the baseline model with a cost-based threshold first, then class weights, and SMOTE last. Each step has to beat the previous one on validation after the threshold has been chosen. Otherwise, keep the simpler step.

---

## V. Resampling breaks calibration

### 1. Probabilities inflated 17 times

The undersampled model predicts an average fraud probability of 0.178 on the test set, while the true rate is 0.0102. If the risk team used this number to estimate losses, they would see 17 times more fraud than there is. The ranking is still right (AUC does not change), but the probability scale is wrong. This is a calibration error in exactly the sense of the post on predicted probabilities.

*See also:* calibration curves, CITL and ECE, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### 2. The prior-correction formula

By Bayes' theorem, \(P(y=1 \mid x)\) is proportional to \(P(x \mid y=1)\,\pi\). Resampling changes the class rate \(\pi\) to \(\pi_s\) (0.5 here) but, ideally, leaves the per-class distribution \(P(x \mid y)\) unchanged. So we only need to swap the prior part of the odds back:

$$
\operatorname{logit} p = \operatorname{logit} p_s - \log\frac{\pi_s}{1-\pi_s} + \log\frac{\pi}{1-\pi}
$$

where \(p_s\) is the probability from the model trained on balanced data and \(\pi\) is the true positive rate in the original training set. For undersampling that keeps a fraction \(\beta\) of the negatives, the formula is equivalent to the commonly quoted form:

$$
p = \frac{\beta\, p_s}{\beta\, p_s - p_s + 1}
$$

A class weight \(w\) on the positives is equivalent to a prior \(\pi_s = w n_1 / (w n_1 + n_0)\), which is also 0.5 here.

```
def prior_correct(p_s, pi_s, pi):               # map the training prior back to the true prior
    odds = p_s / (1 - p_s) * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    return odds / (1 + odds)

def brier(y, p):
    return np.mean((p - y) ** 2)

pi = y_tr.mean()
print(f"true fraud rate on test: {y_te.mean():.4f}")
print("method        mean p -> corrected  Brier  -> corrected  cost@t_bayes")
for name in models:
    p = predict(models[name], X_te)
    q = prior_correct(p, pi if name == "baseline" else 0.5, pi)
    print(f"{name:13} {p.mean():.4f} -> {q.mean():.4f}     {brier(y_te, p):.4f} -> {brier(y_te, q):.4f}"
          f"  {cost_per_tx(y_te, q, t_bayes):8.2f}")
```

```text
true fraud rate on test: 0.0102
method        mean p -> corrected  Brier  -> corrected  cost@t_bayes
baseline      0.0097 -> 0.0097     0.0081 -> 0.0081      7.11
class weight  0.1839 -> 0.0104     0.0923 -> 0.0081      7.40
oversample    0.1835 -> 0.0104     0.0921 -> 0.0081      7.43
undersample   0.1779 -> 0.0095     0.0875 -> 0.0082      7.42
SMOTE         0.1687 -> 0.0107     0.0865 -> 0.0082      7.18
```

After correction, the mean probability of all four models is back to 0.0095–0.0107, close to the true rate of 0.0102. The Brier score (the squared error of the probabilities) drops from about 0.09 to 0.0081–0.0082, the same as the baseline. And the cost-derived threshold of 0.0244 works directly again, with no search: a cost of 7.18–7.43.

![Calibration plot of the undersampled model before and after prior correction](assets/img/posts/du-lieu-mat-can-bang/calibration-shift.svg "Figure 4. The undersampled model on the test set, 10 equal-count bins, both axes on a log scale. Before correction (red), every point is far to the right of the diagonal. After correction (blue), the points move close to the diagonal.")

SMOTE also changes \(P(x \mid y=1)\) because it creates new points, so for SMOTE the formula is only an approximation. On this data the approximation is quite good (0.0107), but you should check it with a calibration curve. In general, if you resample, correct the probabilities afterwards, or calibrate on a validation set that keeps the true class rate.

---

## VI. Evaluation traps

Every comparison in the earlier sections scored models on a test set that keeps the true fraud rate. When you move to cross-validation or compare two models, there are three places where it is easy to go wrong while the results still look reasonable.

### 1. Resample only inside the training part

The classic mistake is to rebalance the whole dataset first and split it into cross-validation folds afterwards. I merge train and validation (45,000 transactions, 456 frauds) and try both ways:

```
X_all, y_all = np.r_[X_tr, X_va], np.r_[y_tr, y_va]
rng = np.random.default_rng(11)

def stratified_folds(y, k, rng):
    fold = np.empty(len(y), dtype=int)
    for c in (0, 1):                              # split each class separately
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % k
    return fold

def cv_pr_auc(X, y, fold, resample_train):
    scores = []
    for f in range(fold.max() + 1):
        Xa, ya = X[fold != f], y[fold != f]
        if resample_train:
            Xa, ya = oversample(Xa, ya, rng)
        scores.append(pr_auc(y[fold == f], predict(fit_logreg(Xa, ya), X[fold == f])))
    return np.mean(scores)

# Wrong: oversample the whole dataset, then split into folds
X_big, y_big = oversample(X_all, y_all, rng)
wrong = cv_pr_auc(X_big, y_big, stratified_folds(y_big, 5, rng), False)
# Right: split first, oversample only the training part of each fold
right = cv_pr_auc(X_all, y_all, stratified_folds(y_all, 5, rng), True)
print(f"oversample before split: PR-AUC = {wrong:.3f}")
print(f"oversample inside folds: PR-AUC = {right:.3f}")

random_fold = rng.permutation(len(y_all)) % 5
strat_fold = stratified_folds(y_all, 5, rng)
print("fraud per fold, random    :", [int(y_all[random_fold == f].sum()) for f in range(5)])
print("fraud per fold, stratified:", [int(y_all[strat_fold == f].sum()) for f in range(5)])
```

```text
oversample before split: PR-AUC = 0.953
oversample inside folds: PR-AUC = 0.381
fraud per fold, random    : [98, 95, 85, 80, 98]
fraud per fold, stratified: [92, 91, 91, 91, 91]
```

The wrong way gives a PR-AUC of 0.953, the right way 0.381. Two causes stack up. One: copies of the same fraud sit in both the training fold and the evaluation fold, so the model is scored on data it has already seen. Two: the evaluation fold is now 50% fraud, so the random baseline of PR-AUC jumps from 0.01 to 0.5, as discussed in section II. With SMOTE the leak is harder to spot: a synthetic point lies between two real positives, and one of them may be in the evaluation fold.

The rule: the evaluation set must keep the true distribution. Every step that "learns from data", including resampling, SMOTE, scaling and feature selection, must be fit only on the training part of each fold, ideally wrapped together in one pipeline.

*See also:* leakage during preprocessing and how to wrap a pipeline, in [Data cleaning and feature engineering](#post-feature-engineering)

### 2. Stratified folds

The last lines of the output above compare two ways of making 5 folds. A random split gives between 80 and 98 frauds per fold. A stratified split, which shuffles and splits each class separately, gives 91–92 in every fold. With 45,000 rows the difference is still small, but with 2,000 rows and 20 frauds a random fold may hold only 1–2 frauds, and the PR-AUC of that fold is close to meaningless. Always stratify when positives are rare. If fraud changes over time, split by time instead of shuffling, and still check the number of frauds in each period.

### 3. Few positives means high variance

The test set has 15,000 transactions, which sounds like a lot, but PR-AUC depends only on the 153 frauds. The bootstrap shows how much the 0.347 moves around:

```
rng = np.random.default_rng(5)
p_base, p_smote = predict(models["baseline"], X_te), predict(models["SMOTE"], X_te)
boot, diff = [], []
for _ in range(2000):
    i = rng.integers(0, len(y_te), len(y_te))   # resample the test set with replacement
    a, b = pr_auc(y_te[i], p_base[i]), pr_auc(y_te[i], p_smote[i])
    boot.append(a); diff.append(a - b)
lo, hi = np.percentile(boot, [2.5, 97.5])
dlo, dhi = np.percentile(diff, [2.5, 97.5])
print(f"baseline PR-AUC = {pr_auc(y_te, p_base):.3f}, 95% CI [{lo:.3f}, {hi:.3f}]")
print(f"baseline - SMOTE = {pr_auc(y_te, p_base) - pr_auc(y_te, p_smote):+.3f}, 95% CI [{dlo:+.3f}, {dhi:+.3f}]")
```

```text
baseline PR-AUC = 0.347, 95% CI [0.268, 0.425]
baseline - SMOTE = +0.013, 95% CI [-0.001, +0.029]
```

The 95% confidence interval of the baseline PR-AUC is [0.268, 0.425], almost 0.16 wide. Meanwhile, the largest gap between the five methods in section IV is only 0.019. Looking at a results table without confidence intervals, it is easy to declare that "the baseline beats SMOTE", or the reverse.

The right way to compare is the **paired bootstrap**: use the same bootstrap sample for both models and take the difference. Since both models get lucky or unlucky on the same sample, the shared noise cancels out. The interval for the difference is only [−0.001, +0.029], much narrower, but it still touches 0. The honest conclusion: on this data there is not enough evidence to say which method ranks better.

![Bootstrap distributions of PR-AUC and of the paired difference](assets/img/posts/du-lieu-mat-can-bang/bootstrap.svg "Figure 5. 2,000 bootstrap samples of the test set. Left: baseline PR-AUC spreads from 0.27 to 0.43. Right: the paired PR-AUC difference between the baseline and SMOTE is much narrower, but its confidence interval still touches 0.")

*See also:* the bootstrap and confidence intervals, in [Probability and statistical inference](#post-xac-suat-va-suy-luan)

---

## VII. When positives are extremely rare: the anomaly-detection view

If only a handful of frauds are labeled, or none at all, you can reframe the problem: learn what "normal" looks like and flag whatever is far from normal. That is **anomaly detection**. The simplest version is the Mahalanobis distance to the center of normal transactions, which accounts for the variance of each feature and the correlations between them. Methods such as Isolation Forest or autoencoders follow the same idea and only differ in how they measure "far".

```
N = X_tr[y_tr == 0]                              # learn from normal transactions only
mu, inv_cov = N.mean(0), np.linalg.inv(np.cov(N, rowvar=False))

def maha(X):                                     # squared Mahalanobis distance
    D = X - mu
    return np.einsum("ij,jk,ik->i", D, inv_cov, D)

print(f"Mahalanobis, no labels    : PR-AUC = {pr_auc(y_te, maha(X_te)):.3f}")
rng = np.random.default_rng(3)
pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
for k in [3, 10, 30, 294]:
    s = [pr_auc(y_te, predict(fit_logreg(X_tr[idx], y_tr[idx]), X_te))
         for idx in (np.r_[neg, rng.choice(pos, k, replace=False)] for _ in range(10))]
    print(f"logistic, {k:3} fraud labels: PR-AUC = {np.mean(s):.3f}")

# New kind of fraud: card testing with many tiny transactions in a row
m = 40
X_new = np.c_[rng.normal(0.5, 0.4, m), rng.random(m) < 0.25, np.log1p(rng.exponential(5, m)),
              np.zeros(m), rng.poisson(15, m), np.zeros(m)].astype(float)
X_mix = np.r_[X_te[y_te == 0], X_new]
y_mix = np.r_[np.zeros((y_te == 0).sum(), dtype=int), np.ones(m, dtype=int)]
for name, s in [("logistic", predict(models["baseline"], X_mix)), ("Mahalanobis", maha(X_mix))]:
    top = np.argsort(-s)[: len(s) // 100]        # budget: review 1% of transactions
    print(f"new pattern, {name:11}: PR-AUC = {pr_auc(y_mix, s):.3f}, caught {y_mix[top].sum()}/{m} in top 1%")
```

```text
Mahalanobis, no labels    : PR-AUC = 0.109
logistic,   3 fraud labels: PR-AUC = 0.149
logistic,  10 fraud labels: PR-AUC = 0.296
logistic,  30 fraud labels: PR-AUC = 0.326
logistic, 294 fraud labels: PR-AUC = 0.347
new pattern, logistic   : PR-AUC = 0.010, caught 1/40 in top 1%
new pattern, Mahalanobis: PR-AUC = 0.877, caught 36/40 in top 1%
```

The result has two sides.

**Side one: unusual does not mean fraudulent.** With no labels at all, Mahalanobis reaches a PR-AUC of 0.109, 11 times random. But logistic regression with only 3 labeled frauds (averaged over 10 draws) already reaches 0.149, and with 10 frauds it reaches 0.296. Mahalanobis flags anything unusual in any direction, including unusually small transactions, which are odd but harmless. A few labels tell the model which **direction** is suspicious.

**Side two: a supervised model only catches the kinds of fraud it has seen.** I inject 40 transactions of a new kind: card testing with a burst of very small transactions. The logistic model has learned that large amounts are what is suspicious, so it scores these very low: a PR-AUC of 0.010, and only 1 of the 40 lands in the 1% of transactions that get reviewed. Mahalanobis has no preferred direction and simply sees them as very unusual: a PR-AUC of 0.877, catching 36 of 40.

In practice the two approaches complement each other. The supervised model handles known kinds of fraud. The anomaly score is added as an extra feature, or the top anomalies go into a separate queue for human review. Confirmed cases become new labels for the next round of training.

---

## VIII. Interview questions and summary

### 1. Common questions

1. **A model reaches 99% accuracy on data with 1% positives. What do you make of it?** Hint: a model that always predicts "negative" also gets \(1 - \pi\). Ask for the confusion matrix, recall, precision and PR-AUC.
2. **When should you use PR-AUC instead of ROC-AUC?** Hint: when positives are rare and the cost of false alarms matters. ROC uses the FPR, whose denominator is the whole negative class, so it hides the number of FPs. The PR-AUC baseline is the positive rate, and PR-AUC depends on that rate.
3. **How do you choose the threshold?** Hint: from the cost matrix, \(t^* = C_{FP}/(C_{FP}+C_{FN})\) if the probabilities are calibrated. Otherwise search on validation. Never choose it on test.
4. **How does SMOTE work, and what are its drawbacks?** Hint: it interpolates between a positive and a positive neighbor. Drawbacks: meaningless values for categorical features, amplified label noise, broken calibration, and leakage if done before splitting the data.
5. **How do class weights differ from moving the threshold?** Hint: for a linear model they are nearly equivalent; class weights shift the intercept. Moving the threshold is cheaper and keeps the probabilities intact.
6. **After undersampling, the predicted probabilities are wrong. How do you fix them?** Hint: prior correction, adding \(\log\frac{\pi}{1-\pi} - \log\frac{\pi_s}{1-\pi_s}\) to the logit, or calibrate on a validation set that keeps the true rate.
7. **Do you resample before or after splitting for cross-validation?** Hint: after, and only on the training part of each fold. The evaluation set keeps the true distribution. Use stratified splits.
8. **The test set has only 150 positives. Model A beats B by 0.01 PR-AUC. Can you conclude anything?** Hint: use a paired bootstrap to get a confidence interval for the difference. Usually it is not enough.

### 2. Summary

| Topic | Key idea | Common trap |
| --- | --- | --- |
| Accuracy | Predicting all "negative" gets \(1-\pi\) | Reporting 99% as an achievement |
| ROC-AUC | Ranking ability, independent of \(\pi\) | Hides the number of false alarms |
| PR-AUC | Baseline equals \(\pi\), close to operational cost | Comparing datasets with different \(\pi\) |
| Threshold | \(t^* = C_{FP}/(C_{FP}+C_{FN})\) | Using the default 0.5; choosing the threshold on test |
| Resampling, SMOTE | Mostly moves the threshold | Comparing at 0.5 and concluding "SMOTE wins" |
| Calibration | Prior correction after resampling | Using inflated probabilities |
| Evaluation | Resample inside folds, stratify | Resampling before splitting the data |
| Variance | Paired bootstrap | Trusting a 0.01 gap with 150 positives |
| Anomalies | Catch new kinds of fraud | Treating "unusual" as "fraud" |

When the class you care about is 1%, the rebalancing algorithm is a small part of the work. Most of it is answering three questions: which ruler am I measuring with, how much does each kind of error cost, and how much would the number I see move if I did this again on different data.
