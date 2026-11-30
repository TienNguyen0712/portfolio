---
category: "ml"
date: { "vi": "09/12/2026", "en": "Dec 9, 2026" }
title: { "vi": "Hệ gợi ý: từ collaborative filtering đến two-tower", "en": "Recommender systems: from collaborative filtering to two-tower models" }
description: { "vi": "Một nhà sách online tự tạo bằng numpy, có gu ẩn và độ lệch phổ biến: implicit feedback, độ thưa và long tail, baseline sách phổ biến và item-CF, matrix factorization bằng ALS, negative sampling và BPR, đánh giá bằng Precision@K, Recall@K, NDCG, MAP và coverage, two-tower và kiến trúc retrieve-then-rank, cold start và vòng lặp phản hồi.", "en": "An invented online bookstore built with numpy, with hidden tastes and popularity skew: implicit feedback, sparsity and the long tail, most-popular and item-CF baselines, matrix factorization with ALS, negative sampling and BPR, evaluation with Precision@K, Recall@K, NDCG, MAP and coverage, two-tower models and the retrieve-then-rank architecture, cold start and feedback loops." }
tags: { "vi": ["Hệ gợi ý", "Matrix factorization", "Đánh giá xếp hạng", "Two-tower"], "en": ["Recommender systems", "Matrix factorization", "Ranking metrics", "Two-tower"] }
views: 2
---

## I. Bài toán: chọn 10 cuốn sách cho một người

Mở app của một nhà sách online, mục "Dành cho bạn" hiện 10 cuốn sách. Kho có hàng nghìn đầu sách, màn hình chỉ có 10 ô. Chọn 10 cuốn nào cho từng người là việc của **hệ gợi ý** (recommender system).

Bài này dành cho bạn muốn hiểu một hệ gợi ý từ đầu đến cuối qua một ví dụ cụ thể. Mình đi từ baseline đơn giản đến matrix factorization, BPR, two-tower và kiến trúc hai tầng, và dành nhiều chỗ cho câu hỏi khó nhất: đánh giá thế nào để khỏi tự lừa mình. Mọi con số đều tính bằng numpy trên một nhà sách online tự tạo.

### 1. Một nhà sách online tự tạo

Mình sinh dữ liệu để biết chắc "sự thật" nằm ở đâu: 2.000 người dùng, 1.000 đầu sách thuộc 12 thể loại, 180 ngày lịch sử. Mỗi cuốn sách và mỗi người dùng có một vector "gu" ẩn 8 chiều. Xác suất một người mở xem một cuốn tăng theo hai thứ: tích vô hướng của hai vector (hợp gu) và độ phổ biến kiểu Zipf của cuốn đó (cuốn đứng thứ \(r\) có trọng số tỷ lệ với \(r^{-1.1}\)). Khoảng 20% số sách ra mắt rải rác trong 180 ngày và được đẩy mạnh vài tuần đầu. Số lượt xem mỗi người theo phân phối log-normal: đa số xem vài cuốn, số ít xem rất nhiều. Lượt xem có thể dẫn tới mua, và hợp gu thì dễ mua hơn.

```
import numpy as np

rng = np.random.default_rng(2026)
n_users, n_items, n_genres, k_true = 2000, 1000, 12, 8
genre = rng.integers(0, n_genres, n_items)                   # mỗi cuốn thuộc một thể loại
V = rng.normal(0, 1, (n_genres, k_true))[genre] + 0.7 * rng.normal(0, 1, (n_items, k_true))
U = rng.normal(0, 1, (n_users, k_true)) / np.sqrt(k_true)    # gu ẩn của người dùng
pop = -1.1 * np.log(rng.permutation(n_items) + 1)             # độ phổ biến kiểu Zipf
release = np.where(rng.random(n_items) < 0.8, 0, rng.integers(1, 180, n_items))
n_events = np.clip(rng.lognormal(2.8, 0.9, n_users).astype(int), 2, 300)

rows = []
for u in range(n_users):
    base = 1.3 * V @ U[u] + pop                                # hợp gu + độ phổ biến
    seen = np.zeros(n_items, bool)
    for t in np.sort(rng.uniform(0, 180, n_events[u])):      # 180 ngày lịch sử
        age = t - release
        p = np.exp(base + 1.5 * np.exp(-age.clip(0) / 20)) * ((age >= 0) & ~seen)  # sách mới được đẩy
        i = np.searchsorted(np.cumsum(p), rng.random() * p.sum())
        seen[i] = True
        buy = rng.random() < 1 / (1 + np.exp(-(V[i] @ U[u] - 3.5)))
        rows.append((u, i, t, buy))
ev = np.array(rows)
user, item, day, buy = ev[:, 0].astype(int), ev[:, 1].astype(int), ev[:, 2], ev[:, 3].astype(bool)

cnt = np.bincount(item, minlength=n_items)
top10 = np.sort(cnt)[::-1][: n_items // 10].sum() / cnt.sum()
print(f"{len(ev):,} events, {buy.mean():.1%} are purchases")
print(f"density = {len(ev) / (n_users * n_items):.2%}")
print(f"top 10% of books get {top10:.1%} of events")
print(f"books with fewer than 5 events: {(cnt < 5).mean():.1%}")
```

```text
47,100 events, 18.4% are purchases
density = 2.35%
top 10% of books get 52.9% of events
books with fewer than 5 events: 3.6%
```

### 2. Explicit và implicit feedback

- **Explicit feedback**: người dùng tự nói, ví dụ chấm 1–5 sao. Rõ nghĩa nhưng hiếm, và người chấm thường là người rất thích hoặc rất ghét.
- **Implicit feedback**: suy ra từ hành vi như xem, mua, nghe hết bài. Dồi dào nhưng mơ hồ, vì **không xem không có nghĩa là ghét**: rất có thể người đó chưa từng thấy cuốn sách.

Nhà sách của ta chỉ có implicit feedback. Mình mã hóa xem = 1, mua = 3, như **mức độ tin cậy** chứ không phải điểm số. Ta có tín hiệu dương nhưng không có tín hiệu âm thật sự. Phần III và IV là hai cách xử lý điều đó.

### 3. Độ thưa và long tail

Ma trận người dùng × sách có 2 triệu ô, chỉ 2,35% có tương tác. Ở hệ thống thật với hàng triệu sản phẩm, ma trận còn thưa hơn rất nhiều. Sự chú ý cũng rất lệch: 10% sách phổ biến nhất nhận 52,9% lượt xem, còn cuốn ở giữa (median) chỉ có 20 lượt.

![Số lượt xem của từng cuốn sách, xếp theo độ phổ biến](assets/img/posts/he-goi-y/long-tail.svg "Hình 1. Số lượt xem của 1.000 cuốn sách, xếp từ phổ biến nhất đến ít nhất. Vùng tô nhạt là 10% sách đầu, chiếm 52,9% lượt xem.")

Hình dạng **long tail** này kéo theo ba hệ quả ta sẽ gặp lại: gợi ý sách bán chạy đã đúng khá nhiều; sách ở phần đuôi ít dữ liệu nên ít được gợi ý, rồi càng ít dữ liệu hơn; và metric dễ thưởng cho mô hình thiên về sách phổ biến.

---

## II. Baseline: sách phổ biến nhất và item–item CF

Trước khi thử mô hình nào, ta cần hai thứ: một cách chia dữ liệu để đo, và một mốc đơn giản để so.

### 1. Chia dữ liệu theo thời gian

Mình lấy 150 ngày đầu làm train, 30 ngày cuối làm test. Để chọn siêu tham số, phần train được chia tiếp: 120 ngày đầu để huấn luyện, ngày 120 đến 150 làm validation. Lý do chia theo thời gian nằm ở phần V.

Những cuốn một người xem trong 30 ngày test là các cuốn "đúng" (relevant). Mô hình gợi ý 10 cuốn họ **chưa từng xem**. Hàm `evaluate` tính sáu con số, định nghĩa ở phần V: bốn cột đầu càng cao càng tốt; `coverage` là tỷ lệ kho sách từng được gợi ý; `head` là tỷ lệ ô gợi ý thuộc 10% sách phổ biến nhất.

```
def matrix(mask):                               # người dùng x sách: xem = 1, mua = 3
    R = np.zeros((n_users, n_items))
    R[user[mask], item[mask]] = np.where(buy[mask], 3.0, 1.0)
    return R

R_fit, R_val = matrix(day < 120), matrix((day >= 120) & (day < 150))   # để chọn siêu tham số
R_train, R_test = matrix(day < 150), matrix(day >= 150)                # để báo cáo cuối

def evaluate(scores, R_seen, R_truth, K=10):
    users = np.flatnonzero((R_truth > 0).any(1) & (R_seen > 0).any(1))
    s = np.where(R_seen[users] > 0, -np.inf, scores[users])     # không gợi ý lại sách đã xem
    rec = np.argsort(-s, axis=1)[:, :K]
    hit = np.take_along_axis(R_truth[users] > 0, rec, axis=1)   # người dùng x K, True = đúng
    n_rel = (R_truth[users] > 0).sum(1)
    disc = 1 / np.log2(np.arange(2, K + 2))
    idcg = np.cumsum(disc)[np.minimum(n_rel, K) - 1]
    prec_at = np.cumsum(hit, 1) / np.arange(1, K + 1)
    head = np.argsort(-(R_seen > 0).sum(0))[: n_items // 10]    # 10% sách phổ biến nhất trong train
    return {"P@10": hit.mean(1).mean(), "R@10": (hit.sum(1) / n_rel).mean(),
            "NDCG@10": ((hit * disc).sum(1) / idcg).mean(),
            "MAP@10": ((prec_at * hit).sum(1) / np.minimum(n_rel, K)).mean(),
            "coverage": len(np.unique(rec)) / n_items, "head": np.isin(rec, head).mean()}

def show(name, m):
    print(f"{name:12}" + "".join(f"{v:9.3f}" for v in m.values()))

ev_users = (R_test > 0).any(1) & (R_train > 0).any(1)          # người dùng đánh giá được
print(f"train events: {(R_train > 0).sum():,}, test events: {(R_test > 0).sum():,}")
print(f"test users: {ev_users.sum()}, relevant books per test user: {(R_test[ev_users] > 0).sum(1).mean():.2f}")
```

```text
train events: 39,343, test events: 7,757
test users: 1740, relevant books per test user: 4.46
```

### 2. Gợi ý sách phổ biến nhất

Baseline đầu tiên đưa cho mọi người cùng một danh sách: những cuốn nhiều lượt xem nhất trong train. Mình đặt cạnh một mô hình ngẫu nhiên để có mốc.

```
S = {}                                          # điểm trên test của mọi mô hình
rng = np.random.default_rng(0)
S["random"] = rng.random((n_users, n_items))
S["popular"] = np.tile((R_train > 0).sum(0), (n_users, 1)).astype(float)
print(f"{'':12}" + "".join(f"{c:>9}" for c in ["P@10", "R@10", "NDCG@10", "MAP@10", "coverage", "head"]))
for name in S:
    show(name, evaluate(S[name], R_train, R_test))
```

```text
                 P@10     R@10  NDCG@10   MAP@10 coverage     head
random          0.004    0.009    0.006    0.003    1.000    0.086
popular         0.055    0.166    0.127    0.074    0.042    1.000
```

Một danh sách giống hệt nhau cho cả 1.740 người đạt Recall@10 0,166, gấp 18 lần ngẫu nhiên. Baseline này khó thắng vì độ phổ biến là tín hiệu thật, vì nhiều người có quá ít lịch sử để cá nhân hóa, và vì dữ liệu test cũng tập trung ở nhóm đầu. Cái giá là coverage 4,2%: cả hệ thống chỉ gợi ý 42 trên 1.000 cuốn. Một mô hình phức tạp chỉ hơn baseline này một chút thường không đáng công vận hành.

### 3. Item–item collaborative filtering

Collaborative filtering dùng hành vi của những người khác. Bản item–item dựa trên câu "người xem cuốn này cũng xem cuốn kia". Mỗi cuốn sách là một cột của ma trận nhị phân \(B\) (người dùng × sách), và độ giống giữa hai cuốn là cosine giữa hai cột:

$$
\text{sim}(i, j) = \frac{b_i^\top b_j}{\lVert b_i \rVert \, \lVert b_j \rVert}
$$

Tử số là số người đã xem cả hai cuốn. Điểm của cuốn \(i\) với người dùng \(u\) là tổng độ giống giữa \(i\) và các cuốn \(u\) đã xem.

```
def item_cf(R):
    B = (R > 0).astype(float)
    norm = np.sqrt(B.sum(0)) + 1e-9
    sim = (B.T @ B) / np.outer(norm, norm)      # cosine giữa các cột sách
    np.fill_diagonal(sim, 0)
    return B @ sim                              # tổng độ giống với các cuốn đã xem

S["item-CF"] = item_cf(R_train)
show("item-CF", evaluate(S["item-CF"], R_train, R_test))
```

```text
item-CF         0.082    0.235    0.182    0.108    0.195    0.979
```

Item-CF đạt NDCG@10 0,182, hơn baseline phổ biến 43%, và coverage lên 19,5%. Nhưng 97,9% ô gợi ý vẫn thuộc nhóm đầu, vì cuốn phổ biến có nhiều "láng giềng" nên tổng độ giống lớn.

Item-CF vẫn phổ biến vì giải thích được ("vì bạn đã xem X") và cập nhật ngay khi người dùng xem thêm. Nhược điểm: ma trận độ giống lớn bằng bình phương số sản phẩm, và nó bất lực với cuốn chưa ai xem.

---

## III. Matrix factorization

Item-CF chỉ dựa vào việc hai cuốn có chung người xem. Matrix factorization thử tìm thẳng các vector gu ẩn đứng sau những lượt xem đó.

### 1. Nén ma trận tương tác thành hai ma trận nhỏ

Matrix factorization giả định ma trận tương tác \(R\) xấp xỉ được bằng tích của hai ma trận mỏng:

$$
R \approx X Y^\top, \quad X \in \mathbb{R}^{n_u \times k}, \quad Y \in \mathbb{R}^{n_i \times k}
$$

Mỗi người dùng và mỗi cuốn sách là một vector \(k\) chiều, điểm dự đoán là tích vô hướng \(x_u^\top y_i\). Đây đúng là cơ chế sinh dữ liệu, nên mô hình có cơ hội tìm lại các vector gu ẩn. Với \(k\) nhỏ, mô hình buộc phải tìm vài hướng chung (gu trinh thám, gu sách thiếu nhi) thay vì nhớ từng ô.

Nếu \(R\) đầy đủ, SVD cắt cụt cho xấp xỉ hạng \(k\) tốt nhất. Vấn đề là SVD coi mọi ô trống là số 0 chắc chắn, tức "chưa xem" bằng "chắc chắn không thích". Ta cần một hàm mục tiêu có trọng số.

*Xem thêm:* SVD và xấp xỉ hạng thấp, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 2. Implicit ALS: mọi ô đều được tính, với độ tin cậy khác nhau

Công thức implicit ALS (iALS) của Hu, Koren và Volinsky tách tương tác thành **sở thích** \(p_{ui}\) (1 nếu có tương tác, 0 nếu không) và **độ tin cậy** \(c_{ui} = 1 + \alpha r_{ui}\):

$$
\min_{X, Y} \sum_{u, i} c_{ui} \left( p_{ui} - x_u^\top y_i \right)^2 + \lambda \left( \sum_u \lVert x_u \rVert^2 + \sum_i \lVert y_i \rVert^2 \right)
$$

Tổng chạy qua **mọi** ô. Ô trống có \(p = 0\), \(c = 1\): "có lẽ không thích, nhưng chỉ tin một chút". Với \(\alpha = 10\), một lượt xem có \(c = 11\), một lần mua có \(c = 31\).

Nếu cố định \(Y\), mỗi \(x_u\) là nghiệm của một bài ridge regression có trọng số, với công thức đóng:

$$
x_u = \left( Y^\top C_u Y + \lambda I \right)^{-1} Y^\top C_u p_u
$$

**ALS** (alternating least squares) luân phiên: cố định \(Y\) giải mọi \(x_u\), rồi cố định \(X\) giải mọi \(y_i\). Mẹo giúp nó nhanh: \(Y^\top C_u Y = Y^\top Y + Y^\top (C_u - I) Y\). Phần đầu tính một lần cho mọi người dùng, phần sau chỉ khác 0 ở những cuốn người đó đã xem. Chi phí mỗi người tỷ lệ với số tương tác của họ, dù hàm mục tiêu tính cả 1.000 ô.

```
def ials(R, k=32, lam=10.0, alpha=10.0, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.1, (R.shape[0], k))
    Y = rng.normal(0, 0.1, (R.shape[1], k))
    def solve(R, Y):                            # mỗi dòng là một bài ridge regression
        A0 = Y.T @ Y + lam * np.eye(k)          # phần chung: mọi ô đều có c >= 1
        out = np.zeros((R.shape[0], k))
        for r in range(R.shape[0]):
            idx = np.flatnonzero(R[r])
            if len(idx) == 0:
                continue
            Yi, c = Y[idx], 1 + alpha * R[r, idx]
            out[r] = np.linalg.solve(A0 + (Yi.T * (c - 1)) @ Yi, Yi.T @ c)
        return out
    for _ in range(iters):
        X = solve(R, Y)                         # cố định Y, giải cho người dùng
        Y = solve(R.T, X)                       # cố định X, giải cho sách
    return X, Y
```

### 3. Regularization làm gì

\(\lambda\) phạt độ dài các vector. Không có nó, với \(k\) lớn, người chỉ xem 3 cuốn nhận một vector khớp hoàn hảo 3 cuốn đó và vô nghĩa với mọi cuốn khác. \(\lambda\) được cộng vào \(Y^\top C_u Y\), một ma trận lớn dần theo số tương tác của người dùng. Vì vậy phần phạt này gần như không ảnh hưởng tới người xem nhiều, nhưng kéo vector của người xem ít về gần 0.

### 4. Chọn k và λ trên validation

Mình huấn luyện trên 120 ngày đầu và đo NDCG@10 trên validation với 6 giá trị \(k\) và 3 giá trị \(\lambda\):

```
ks = [2, 4, 8, 16, 32, 64]
print("k     " + "".join(f"{k:>7}" for k in ks))
for lam in [1, 10, 100]:
    row = [evaluate(X @ Y.T, R_fit, R_val)["NDCG@10"]
           for X, Y in (ials(R_fit, k=k, lam=lam) for k in ks)]
    print(f"lam={lam:<3}" + "".join(f"{v:7.3f}" for v in row))
print(f"val NDCG@10: popular {evaluate(np.tile((R_fit > 0).sum(0), (n_users, 1)), R_fit, R_val)['NDCG@10']:.3f}, "
      f"item-CF {evaluate(item_cf(R_fit), R_fit, R_val)['NDCG@10']:.3f}")
```

```text
k           2      4      8     16     32     64
lam=1    0.147  0.175  0.203  0.186  0.157  0.105
lam=10   0.148  0.175  0.205  0.190  0.163  0.117
lam=100  0.147  0.182  0.205  0.213  0.213  0.212
val NDCG@10: popular 0.137, item-CF 0.201
```

![NDCG@10 trên validation theo số chiều k với ba mức regularization](assets/img/posts/he-goi-y/choose-k.svg "Hình 2. NDCG@10 trên validation của iALS. Với λ nhỏ, đường cong đạt đỉnh ở k = 8 rồi tụt mạnh. Với λ = 100, k lớn không còn gây hại. Hai đường nét đứt là item-CF và baseline phổ biến.")

- **\(k\) quá nhỏ thì thiếu.** Với \(k = 2\), NDCG 0,147, chỉ nhỉnh hơn baseline phổ biến (0,137).
- **\(k\) lớn với \(\lambda\) nhỏ thì học vẹt.** Với \(\lambda = 1\), NDCG đạt đỉnh 0,203 ở \(k = 8\), đúng số chiều thật, rồi tụt còn 0,105 ở \(k = 64\), thua cả baseline phổ biến.
- **\(\lambda\) đủ lớn thì \(k\) lớn không còn nguy hiểm.** Với \(\lambda = 100\), NDCG lên 0,213 ở \(k = 16\) và giữ nguyên tới \(k = 64\).

\(k\) và \(\lambda\) phải chọn cùng nhau. Mình chọn \(k = 16\), \(\lambda = 100\), giá trị \(k\) nhỏ nhất đạt mức cao nhất. Trên validation, iALS hơn item-CF (0,201) khoảng 6%.

---

## IV. Implicit feedback: negative sampling và BPR

### 1. Không có mẫu âm thì lấy ở đâu

iALS coi **mọi** ô trống là mẫu âm yếu. Cách thứ hai là **negative sampling**: với mỗi cặp dương \((u, i)\), chọn ngẫu nhiên một cuốn \(j\) mà \(u\) chưa tương tác làm mẫu âm. Cách này rẻ và hợp với SGD, nhưng cần cân nhắc ba điều:

- **Mẫu âm giả**: \(j\) có thể là cuốn người dùng sẽ thích nhưng chưa thấy.
- **Mẫu âm quá dễ**: lấy mẫu đều thì phần lớn \(j\) là sách ở phần đuôi, mô hình phân biệt được ngay và không học thêm gì. Lấy mẫu theo độ phổ biến hoặc chọn "hard negative" (cuốn mô hình đang chấm cao) giúp học nhanh hơn.
- **Chỉ lấy mẫu từ sách đã tồn tại**: code dưới đây chỉ lấy mẫu âm từ sách có trong train. Nếu lấy cả sách chưa ra mắt, mô hình học đẩy chúng xuống chỉ vì chúng chưa tồn tại.

### 2. BPR: học thứ tự thay vì học điểm

BPR (Bayesian Personalized Ranking, Rendle và cộng sự) chỉ giả định người dùng thích cuốn đã xem \(i\) hơn cuốn chưa xem \(j\). Với điểm \(\hat{s}_{ui} = x_u^\top y_i + b_i\), trong đó bias \(b_i\) hấp thụ độ phổ biến, BPR tối thiểu:

$$
L = -\sum_{(u, i, j)} \log \sigma\left( \hat{s}_{ui} - \hat{s}_{uj} \right) + \text{reg} \cdot \lVert \Theta \rVert^2
$$

Tối ưu loss theo cặp này gần giống tối ưu AUC cho từng người dùng. Gradient theo hiệu điểm \(x_{uij} = \hat{s}_{ui} - \hat{s}_{uj}\) là \(1 - \sigma(x_{uij})\): khi mô hình đã xếp \(i\) cao hơn \(j\) rất xa, gradient gần 0. Đó là lý do mẫu âm dễ không dạy được gì.

```
def bpr(R, k=32, lr=0.05, reg=0.01, epochs=80, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    u_all, i_all = np.nonzero(R)                # mọi cặp (người dùng, sách) dương
    known = np.flatnonzero((R > 0).any(0))      # chỉ lấy mẫu âm từ sách đã có trong train
    X = rng.normal(0, 0.1, (R.shape[0], k))
    Y = rng.normal(0, 0.1, (R.shape[1], k))
    b = np.zeros(R.shape[1])                    # bias của sách
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(u_all)), len(u_all) // batch):
            u, i = u_all[idx], i_all[idx]
            j = rng.choice(known, len(idx))     # mỗi mẫu dương một mẫu âm ngẫu nhiên
            xu, yi, yj = X[u], Y[i], Y[j]
            x_uij = (xu * (yi - yj)).sum(1) + b[i] - b[j]
            g = 1 / (1 + np.exp(x_uij))         # = 1 - sigmoid(x_uij)
            np.add.at(X, u, lr * (g[:, None] * (yi - yj) - reg * xu))
            np.add.at(Y, i, lr * (g[:, None] * xu - reg * yi))
            np.add.at(Y, j, lr * (-g[:, None] * xu - reg * yj))
            np.add.at(b, i, lr * g)
            np.add.at(b, j, -lr * g)
    return X, Y, b

Xb, Yb, bb = bpr(R_fit)
print(f"BPR val NDCG@10: {evaluate(Xb @ Yb.T + bb, R_fit, R_val)['NDCG@10']:.3f}")
```

```text
BPR val NDCG@10: 0.188
```

### 3. Vì sao BPR thua iALS ở đây

Sau 80 epoch, BPR đạt 0,188 trên validation, thấp hơn iALS (0,213) và item-CF (0,201). BPR tối ưu AUC, coi mọi vị trí như nhau, còn NDCG@10 chỉ quan tâm 10 vị trí đầu. Mỗi mẫu dương chỉ có một mẫu âm, thường là mẫu dễ, trong khi iALS dùng mọi ô trống ở mỗi bước. Hard negative và sampled softmax (cách huấn luyện two-tower ở phần VI) nhắm vào đúng điểm yếu này. Trong thực tế, một iALS được tinh chỉnh kỹ là baseline rất mạnh.

---

## V. Đánh giá: đo sao cho đúng

Định nghĩa cơ bản của Precision@K, Recall@K, MAP và NDCG đã có trong bài về đánh giá mô hình. Phần này đi vào những gì riêng của hệ gợi ý.

*Xem thêm:* các metric xếp hạng cơ bản, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

### 1. Chia theo thời gian, không chia ngẫu nhiên

- **Chia ngẫu nhiên các tương tác**: train chứa sự kiện xảy ra sau sự kiện trong test, mô hình "biết trước" cuốn nào sắp nổi. Điểm số bị thổi phồng.
- **Leave-last-out**: lấy tương tác cuối của mỗi người làm test. Nhưng "cuối" của mỗi người rơi vào thời điểm khác nhau, nên train của người A vẫn chứa những ngày sau test của người B.
- **Chia theo một mốc thời gian chung** (cách bài này dùng): mọi thứ trong train xảy ra trước mọi thứ trong test, giống lúc triển khai thật. Người dùng và sách mới sau mốc không có dữ liệu train, nhưng đó chính là bài toán cold start hệ thống thật phải đối mặt.

Ngoài ra, hãy xếp hạng trên **toàn bộ** kho thay vì trên 100 mẫu âm ngẫu nhiên: metric tính trên mẫu có thể đảo thứ tự các mô hình.

### 2. Bốn metric xếp hạng trong numpy

Gọi \(\text{rel}_k \in \{0, 1\}\) là cuốn ở vị trí \(k\) có đúng không, \(n_u\) là số cuốn đúng của người dùng \(u\), \(K = 10\):

$$
\text{P@}K = \frac{1}{K} \sum_{k=1}^{K} \text{rel}_k, \qquad \text{R@}K = \frac{1}{n_u} \sum_{k=1}^{K} \text{rel}_k
$$

$$
\text{DCG@}K = \sum_{k=1}^{K} \frac{\text{rel}_k}{\log_2(k + 1)}, \qquad \text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}
$$

$$
\text{AP@}K = \frac{1}{\min(n_u, K)} \sum_{k=1}^{K} \text{P@}k \cdot \text{rel}_k
$$

IDCG là DCG của danh sách lý tưởng, với \(\min(n_u, K)\) cuốn đúng xếp ở đầu. MAP là trung bình AP qua mọi người dùng. Ví dụ một người có 3 cuốn đúng, mô hình xếp hai cuốn trong số đó ở vị trí 2 và 5:

```
hit = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0])  # top 10 của một người, 1 = đúng
n_rel, K = 3, 10                                # người này có 3 cuốn đúng
disc = 1 / np.log2(np.arange(2, K + 2))
prec_at = np.cumsum(hit) / np.arange(1, K + 1)
print(f"P@10 = {hit.mean():.3f}, R@10 = {hit.sum() / n_rel:.3f}")
print(f"DCG = {(hit * disc).sum():.3f}, IDCG = {disc[:n_rel].sum():.3f}, "
      f"NDCG@10 = {(hit * disc).sum() / disc[:n_rel].sum():.3f}")
print(f"AP@10 = ({prec_at[1]:.3f} + {prec_at[4]:.3f}) / {n_rel} = {(prec_at * hit).sum() / n_rel:.3f}")
```

```text
P@10 = 0.200, R@10 = 0.667
DCG = 1.018, IDCG = 2.131, NDCG@10 = 0.478
AP@10 = (0.500 + 0.400) / 3 = 0.300
```

- **P@K bị chặn bởi số cuốn đúng.** Người có 3 cuốn đúng thì P@10 tối đa 0,3. Mỗi người ở đây có trung bình 4,46 cuốn đúng, nên P@10 dưới 0,1 không có nghĩa là mô hình tệ.
- **NDCG và MAP quan tâm thứ tự**, P@K và R@K thì không.
- **Các thư viện chia mẫu số khác nhau.** AP có thể chia cho \(n_u\) hoặc \(\min(n_u, K)\). Luôn ghi rõ công thức khi so với một bài báo.

### 3. So sánh trên cùng một tập test

Mình huấn luyện lại iALS (\(k = 16\), \(\lambda = 100\)) và BPR trên toàn bộ 150 ngày train, rồi đặt mọi mô hình lên cùng một tập test:

```
X, Y = ials(R_train, k=16, lam=100)
S["iALS"] = X @ Y.T
Xb, Yb, bb = bpr(R_train)
S["BPR"] = Xb @ Yb.T + bb
print(f"{'':12}" + "".join(f"{c:>9}" for c in ["P@10", "R@10", "NDCG@10", "MAP@10", "coverage", "head"]))
for name in S:
    show(name, evaluate(S[name], R_train, R_test))
head = np.argsort(-(R_train > 0).sum(0))[: n_items // 10]
print(f"share of real test events on head books: {(R_test[:, head] > 0).sum() / (R_test > 0).sum():.3f}")
```

```text
                 P@10     R@10  NDCG@10   MAP@10 coverage     head
random          0.004    0.009    0.006    0.003    1.000    0.086
popular         0.055    0.166    0.127    0.074    0.042    1.000
item-CF         0.082    0.235    0.182    0.108    0.195    0.979
iALS            0.092    0.254    0.204    0.125    0.213    0.957
BPR             0.080    0.225    0.173    0.101    0.384    0.916
share of real test events on head books: 0.413
```

| Mô hình | NDCG@10 | So với phổ biến | Coverage | Ô thuộc nhóm đầu |
| --- | --- | --- | --- | --- |
| Ngẫu nhiên | 0,006 | −95% | 100% | 8,6% |
| Phổ biến nhất | 0,127 | mốc | 4,2% | 100% |
| Item-CF | 0,182 | +43% | 19,5% | 97,9% |
| iALS | 0,204 | +61% | 21,3% | 95,7% |
| BPR | 0,173 | +36% | 38,4% | 91,6% |

Thứ tự trên test khớp với validation: iALS dẫn đầu cả bốn metric độ chính xác, rồi tới item-CF và BPR. Vậy các siêu tham số chọn trên validation vẫn đứng vững khi sang test.

![NDCG@10, coverage và tỷ lệ ô thuộc nhóm đầu của bốn mô hình](assets/img/posts/he-goi-y/models.svg "Hình 3. Bốn mô hình trên cùng tập test. Trái: NDCG@10. Giữa: coverage của kho sách. Phải: tỷ lệ ô gợi ý thuộc 10% sách phổ biến nhất, so với tỷ lệ thật trong test (đường nét đứt).")

### 4. Coverage và popularity bias

Hai cột cuối kể một câu chuyện khác. Trong 30 ngày test, người dùng thật chỉ dành 41,3% lượt xem cho nhóm 10% sách đầu, nhưng mọi mô hình dành cho nhóm này từ 91,6% (BPR) đến 100% số ô. Đây là **popularity bias**. Nó đến từ dữ liệu (sách phổ biến có nhiều tín hiệu hơn) và từ cách đánh giá: ngoài đời, dữ liệu test được ghi lại dưới một hệ thống vốn đã ưu tiên sách phổ biến, nên đẩy sách phổ biến lên luôn được điểm.

BPR thua item-CF 0,009 NDCG nhưng phủ gấp đôi kho sách (38,4% so với 19,5%). Với nhà sách muốn bán cả sách ở phần đuôi, đó có thể là lựa chọn tốt hơn, và NDCG không nói được điều này. Vì vậy nên theo dõi thêm coverage, recall trên riêng phần đuôi, và độ đa dạng trong từng danh sách.

Cuối cùng, với 1.740 người dùng, hiệu 0,009 NDCG có thể chỉ là nhiễu. Muốn biết chắc, hãy bootstrap theo cặp trên người dùng để có khoảng tin cậy cho hiệu này.

---

## VI. Two-tower và kiến trúc hai tầng

iALS là mô hình tốt nhất đến giờ, nhưng nó chỉ biết ID người dùng và ID sách. Two-tower giữ cách chấm điểm bằng tích vô hướng và cho phép đưa thêm đặc trưng vào.

### 1. Từ matrix factorization đến two-tower

Matrix factorization có thể nhìn như hai "tháp": một tháp biến ID người dùng thành \(x_u\), một tháp biến ID sách thành \(y_i\), điểm là tích vô hướng. Mỗi tháp chỉ là một bảng tra.

**Two-tower** tổng quát hóa điều đó: mỗi tháp là một mạng nơ-ron nhận bất kỳ đặc trưng nào. Tháp người dùng nhận ID, các cuốn vừa xem, thời điểm, thiết bị. Tháp sách nhận ID, thể loại, tác giả, giá, embedding của tiêu đề. Hai tháp cho ra hai vector cùng số chiều.

![Mô hình two-tower](assets/img/posts/he-goi-y/two-tower.svg "Hình 4. Two-tower: tháp người dùng và tháp sách biến đặc trưng thành hai vector, chỉ gặp nhau ở tích vô hướng. Vector sách được tính trước cho cả kho và lưu trong chỉ mục ANN.")

Hai tháp **không nhìn thấy nhau** cho tới tích vô hướng cuối cùng, nên vector của mọi cuốn sách tính trước offline được. Khi có yêu cầu, hệ thống chỉ chạy tháp người dùng một lần rồi tìm những vector sách có tích vô hướng lớn nhất.

*Xem thêm:* embedding và cách biến văn bản thành vector, trong bài [NLP: từ embedding đến BERT](#post-nlp-embedding-bert)

### 2. Huấn luyện bằng in-batch softmax

Lấy một batch \(B\) cặp dương \((u_b, i_b)\) và tính ma trận điểm \(S = P Q^\top\) cỡ \(B \times B\). Ở dòng \(b\), cuốn đúng nằm trên đường chéo, còn \(B - 1\) cuốn của các dòng khác đóng vai mẫu âm. Loss là softmax cross-entropy trên từng dòng:

$$
L = -\sum_{b=1}^{B} \log \frac{\exp(s_{bb})}{\sum_{b'=1}^{B} \exp(s_{bb'})}
$$

Mẫu âm có sẵn, nhưng sách phổ biến xuất hiện trong batch nhiều hơn nên bị đẩy xuống quá tay. **Hiệu chỉnh logQ** trừ \(\log q_j\) khỏi logit khi huấn luyện, với \(q_j\) là tần suất của cuốn \(j\) trong train. Khi gợi ý thì không trừ.

Trong bản numpy dưới đây, tháp người dùng chỉ là embedding của ID, tháp sách là embedding của ID cộng embedding của thể loại. Gradient của softmax cross-entropy theo logit là softmax trừ one-hot, nên lan truyền ngược chỉ cần vài phép nhân ma trận.

```
def two_tower(R, k=16, lr=0.02, wd=1e-4, epochs=10, batch=512, logq=True, seed=0):
    rng = np.random.default_rng(seed)
    u_all, i_all = np.nonzero(R)
    log_q = np.log(np.bincount(i_all, minlength=R.shape[1]) / len(i_all) + 1e-12)
    Eu = rng.normal(0, 0.1, (R.shape[0], k))    # tháp người dùng: embedding của ID
    Ei = np.zeros((R.shape[1], k))              # tháp sách: embedding của ID sách ...
    Eg = rng.normal(0, 0.1, (n_genres, k))      # ... cộng embedding thể loại
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(u_all)), len(u_all) // batch):
            u, i = u_all[idx], i_all[idx]
            p, q = Eu[u], Ei[i] + Eg[genre[i]]
            logits = p @ q.T - (log_q[i] if logq else 0)  # sách của các dòng khác là mẫu âm
            A = np.exp(logits - logits.max(1, keepdims=True))
            A /= A.sum(1, keepdims=True)
            dL = A - np.eye(len(idx))           # softmax cross-entropy, nhãn trên đường chéo
            dp, dq = dL @ q, dL.T @ p
            np.add.at(Eu, u, -lr * (dp + wd * p))
            np.add.at(Ei, i, -lr * (dq + wd * Ei[i]))
            np.add.at(Eg, genre[i], -lr * dq)
    return Eu, Ei + Eg[genre]                   # vector người dùng, vector mọi cuốn sách

P, Q = two_tower(R_train, logq=False)
show("2T no logQ", evaluate(P @ Q.T, R_train, R_test))
P, Q = two_tower(R_train)
S["two-tower"] = P @ Q.T
show("two-tower", evaluate(S["two-tower"], R_train, R_test))
```

```text
2T no logQ      0.034    0.081    0.067    0.035    0.792    0.158
two-tower       0.090    0.248    0.193    0.114    0.342    0.854
```

Không có logQ, NDCG@10 chỉ còn 0,067 và tỷ lệ ô thuộc nhóm đầu rơi xuống 15,8%, thấp xa hành vi thật (41,3%). Có logQ, two-tower đạt 0,193, nằm giữa item-CF và iALS, với coverage 34,2%. Nó không thắng iALS vì tháp người dùng chỉ có ID, nên về cơ bản vẫn là matrix factorization với loss khác. Sức mạnh của two-tower đến từ đặc trưng, như phần VII sẽ cho thấy.

### 3. Tìm láng giềng gần đúng (ANN)

Với hàng triệu sản phẩm, tính tích vô hướng với mọi vector cho mỗi yêu cầu là quá chậm. Hệ thống dùng chỉ mục **approximate nearest neighbor** như HNSW hay IVF, chấp nhận bỏ sót một ít láng giềng thật để nhanh hơn nhiều bậc, giống vector database trong RAG. Lưu ý chọn chỉ mục hỗ trợ tích vô hướng, hoặc chuẩn hóa vector khi huấn luyện.

*Xem thêm:* vector database và HNSW, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

### 4. Retrieve rồi mới rank

Hệ gợi ý lớn là một cái phễu nhiều tầng:

![Kiến trúc gợi ý hai tầng](assets/img/posts/he-goi-y/two-stage.svg "Hình 5. Phễu gợi ý: tầng retrieval thu hẹp hàng triệu sản phẩm xuống khoảng một nghìn ứng viên, tầng ranking chấm điểm chúng, tầng re-ranking áp dụng quy tắc kinh doanh để chọn 10 cuốn cuối cùng.")

- **Retrieval**: nhiều nguồn chạy song song (two-tower qua ANN, item-CF, sách thịnh hành, sách mới), gộp lại khoảng một nghìn ứng viên. Mục tiêu là **recall**: cuốn đúng phải lọt vào tập ứng viên, nên đo bằng Recall@1000 chứ không phải NDCG@10.
- **Ranking**: một mô hình nặng hơn (gradient boosting hoặc mạng sâu) chấm từng ứng viên với **đặc trưng chéo** giữa người dùng và sách, ví dụ người này đã mua sách của tác giả này chưa. Two-tower không dùng được đặc trưng chéo vì hai tháp tách nhau; ranker thì được, vì nó chỉ phải chấm một nghìn ứng viên.
- **Re-ranking**: bỏ sách hết hàng, không để 10 cuốn cùng một bộ truyện, chừa chỗ cho sách mới.

---

## VII. Những vấn đề khi đưa vào thực tế

Các mô hình ở trên đều được đo trên những người dùng và cuốn sách đã có trong train. Khi chạy thật, hệ thống còn phải xử lý sách mới, người dùng mới, và ảnh hưởng của chính nó lên dữ liệu.

### 1. Cold start

Trong 30 ngày test có 36 cuốn sách mới, chiếm 3,6% kho nhưng nhận 5,8% lượt xem. Item-CF và iALS không biết gì về chúng; iALS cho mọi cuốn mới vector 0. Có hai cách dùng đặc trưng nội dung: gán cho cuốn mới vector iALS trung bình của các cuốn cùng thể loại, hoặc dùng two-tower vốn có embedding thể loại. Mình đo tỷ lệ ô top 10 dành cho sách mới, và nếu chỉ xếp hạng 36 cuốn mới thì 3 cuốn đầu bắt được bao nhiêu cuốn người dùng thực sự mở.

```
new = release >= 150                            # sách ra mắt trong 30 ngày test
print(f"new books: {new.sum()}, share of test events on them: "
      f"{(R_test[:, new] > 0).sum() / (R_test > 0).sum():.1%}")
Y_genre = Y.copy()                              # iALS + dùng thể loại cho sách mới
for g in range(n_genres):
    Y_genre[new & (genre == g)] = Y[~new & (genre == g)].mean(0)
S["iALS+genre"] = X @ Y_genre.T

users = np.flatnonzero((R_test[:, new] > 0).any(1) & (R_train > 0).any(1))
truth = R_test[users][:, new] > 0               # which new books each user opened
for name in ["random", "iALS", "iALS+genre", "two-tower"]:
    top10 = np.argsort(-np.where(R_train[users] > 0, -np.inf, S[name][users]), 1)[:, :10]
    top3_new = np.argsort(-S[name][users][:, new], axis=1)[:, :3]
    hit = np.take_along_axis(truth, top3_new, axis=1)
    print(f"{name:11} new books in top 10: {new[top10].mean():5.1%}   "
          f"recall@3 among new books: {(hit.sum(1) / truth.sum(1)).mean():.3f}")
```

```text
new books: 36, share of test events on them: 5.8%
random      new books in top 10:  4.0%   recall@3 among new books: 0.064
iALS        new books in top 10:  0.0%   recall@3 among new books: 0.003
iALS+genre  new books in top 10:  0.1%   recall@3 among new books: 0.337
two-tower   new books in top 10:  0.2%   recall@3 among new books: 0.336
```

Xếp ngẫu nhiên thì 3 cuốn đầu bắt được 6,4%. iALS thuần cho mọi cuốn mới điểm 0, nên thứ tự là tùy ý. Chỉ cần thêm thể loại, cả iALS lẫn two-tower lên khoảng 0,34, gấp hơn 5 lần ngẫu nhiên: đặc trưng nội dung mang tín hiệu thật.

Nhưng gần như không cuốn mới nào lọt vào top 10 chung (0,1% đến 0,2% số ô). Điểm của sách mới chỉ dựa vào thể loại, còn sách cũ có thêm phần riêng học từ hàng chục lượt xem. Mô hình cũng không biết sách mới đang được quảng bá. Vì vậy hệ thống thật thường có một nguồn ứng viên riêng cho sách mới, đưa số ngày từ khi ra mắt vào làm đặc trưng cho ranker, và chừa vài ô ở tầng re-ranking.

Với **người dùng mới**: gợi ý sách phổ biến, hỏi vài câu khi đăng ký, và dùng một tháp người dùng nhận các cuốn vừa xem làm đặc trưng để cập nhật ngay.

### 2. Vòng lặp phản hồi

Dữ liệu huấn luyện mô hình ngày mai sinh ra từ những gì mô hình hôm nay cho người dùng thấy. Cuốn không được gợi ý thì không có lượt xem, trông như không ai thích, nên tiếp tục không được gợi ý. Thêm vào đó là **position bias**: ô đầu được bấm nhiều hơn chỉ vì nó ở đầu. Cách giảm thiểu hay dùng: dành một phần nhỏ số ô để khám phá (exploration, kiểu multi-armed bandit); ghi lại xác suất hiển thị rồi dùng inverse propensity weighting khi huấn luyện và đánh giá; đưa vị trí vào làm đặc trưng khi huấn luyện; và theo dõi coverage theo thời gian.

### 3. Metric offline và metric online

Mọi con số trong bài đều là offline: mô hình có đoán đúng những gì người dùng **đã** xem dưới hệ thống cũ không. Doanh nghiệp quan tâm online: tỷ lệ bấm, tỷ lệ mua, người dùng có quay lại không. Hai thứ thường lệch nhau. Một mô hình chỉ gợi ý những cuốn người dùng đằng nào cũng tự tìm thấy có thể đạt NDCG cao mà không tạo thêm đơn hàng nào.

Hãy dùng metric offline để loại ý tưởng tệ, rồi để A/B test quyết định, cẩn thận với hiệu ứng mới lạ và tác động dài hạn. Interleaving, tức trộn kết quả của hai mô hình vào một danh sách, thường nhạy hơn A/B test khi so hai mô hình xếp hạng.

*Xem thêm:* thiết kế thí nghiệm và hiệu ứng mới lạ, trong bài [A/B testing và suy luận nhân quả](#post-a-b-testing)

---

## VIII. Câu hỏi phỏng vấn và tóm tắt

### 1. Câu hỏi thường gặp

1. **Ô trống trong ma trận implicit feedback nghĩa là gì?** Gợi ý: "chưa thấy hoặc không quan tâm", không phải "ghét". Xử lý bằng trọng số tin cậy (iALS) hoặc negative sampling.
2. **Viết công thức cập nhật ALS. Vì sao nó nhanh với dữ liệu thưa?** Gợi ý: \(x_u = (Y^\top C_u Y + \lambda I)^{-1} Y^\top C_u p_u\); \(Y^\top Y\) dùng chung, phần còn lại chỉ tính trên tương tác của người dùng.
3. **Chọn số chiều latent thế nào?** Gợi ý: chọn cùng \(\lambda\) trên validation chia theo thời gian; \(k\) lớn với \(\lambda\) nhỏ thì học vẹt.
4. **BPR tối ưu cái gì?** Gợi ý: \(-\log \sigma(\hat{s}_{ui} - \hat{s}_{uj})\), gần với AUC; mẫu âm dễ cho gradient gần 0.
5. **Two-tower là gì, vì sao cần kiến trúc hai tầng?** Gợi ý: hai tháp độc lập, vector sách tính trước, tìm bằng ANN, nhớ hiệu chỉnh logQ. Không có đặc trưng chéo nên cần ranker phía sau.
6. **Xử lý cold start và vòng lặp phản hồi thế nào?** Gợi ý: đặc trưng nội dung, nguồn ứng viên riêng, chừa ô; exploration, propensity, theo dõi coverage, quyết định bằng A/B test.

### 2. Tóm tắt

| Chủ đề | Ý chính | Bẫy thường gặp |
| --- | --- | --- |
| Dữ liệu | Implicit, thưa, long tail | Coi ô trống là "không thích" chắc chắn |
| Baseline | Sách phổ biến, item-CF | Không so với baseline phổ biến |
| Matrix factorization | iALS: trọng số tin cậy, nghiệm đóng | Chọn \(k\) mà không chọn \(\lambda\) |
| BPR | Loss theo cặp, gần với AUC | Mẫu âm quá dễ |
| Đánh giá | Mốc thời gian chung, NDCG, MAP | Chia ngẫu nhiên; so số khác công thức |
| Ngoài độ chính xác | Coverage, popularity bias | Chỉ nhìn NDCG |
| Two-tower | In-batch softmax, ANN | Quên hiệu chỉnh logQ |
| Thực tế | Cold start, vòng lặp, A/B test | Tin metric offline thay cho A/B test |

Nên bắt đầu một hệ gợi ý từ một baseline sách phổ biến được đo đúng, một cách chia dữ liệu không rò rỉ, và vài con số ngoài độ chính xác để biết mô hình đang đẩy người dùng về đâu. Mô hình phức tạp hơn chỉ đáng thêm vào khi nó thắng rõ baseline đó.

<!-- EN -->

## I. The problem: choosing 10 books for one person

Open an online bookstore's app, and the "For you" section shows 10 books. The catalog holds thousands of titles; the screen has 10 slots. Picking those 10 for each person is the job of a **recommender system**.

This post is for readers who want to see a recommender system end to end on one concrete example. It goes from simple baselines to matrix factorization, BPR, two-tower models and the two-stage architecture, with plenty of room for the hardest question: how to evaluate without fooling yourself. Every number is computed with numpy on an invented online bookstore.

### 1. An invented online bookstore

I generate the data so that I know exactly where the "truth" lies: 2,000 users, 1,000 books in 12 genres, 180 days of history. Every book and every user has a hidden 8-dimensional "taste" vector. The probability that a user opens a book grows with two things: the dot product of the two vectors (taste match) and the book's Zipf-like popularity (the book ranked \(r\) gets a weight proportional to \(r^{-1.1}\)). About 20% of the books are released at random points during the 180 days and get a boost in their first few weeks. The number of views per user follows a log-normal distribution: most people view a few books, a few people view a lot. A view can lead to a purchase, and a good taste match makes a purchase more likely.

```
import numpy as np

rng = np.random.default_rng(2026)
n_users, n_items, n_genres, k_true = 2000, 1000, 12, 8
genre = rng.integers(0, n_genres, n_items)                   # one genre per book
V = rng.normal(0, 1, (n_genres, k_true))[genre] + 0.7 * rng.normal(0, 1, (n_items, k_true))
U = rng.normal(0, 1, (n_users, k_true)) / np.sqrt(k_true)    # hidden user taste
pop = -1.1 * np.log(rng.permutation(n_items) + 1)             # Zipf-like popularity
release = np.where(rng.random(n_items) < 0.8, 0, rng.integers(1, 180, n_items))
n_events = np.clip(rng.lognormal(2.8, 0.9, n_users).astype(int), 2, 300)

rows = []
for u in range(n_users):
    base = 1.3 * V @ U[u] + pop                                # taste + popularity
    seen = np.zeros(n_items, bool)
    for t in np.sort(rng.uniform(0, 180, n_events[u])):      # 180 days of history
        age = t - release
        p = np.exp(base + 1.5 * np.exp(-age.clip(0) / 20)) * ((age >= 0) & ~seen)  # launch boost
        i = np.searchsorted(np.cumsum(p), rng.random() * p.sum())
        seen[i] = True
        buy = rng.random() < 1 / (1 + np.exp(-(V[i] @ U[u] - 3.5)))
        rows.append((u, i, t, buy))
ev = np.array(rows)
user, item, day, buy = ev[:, 0].astype(int), ev[:, 1].astype(int), ev[:, 2], ev[:, 3].astype(bool)

cnt = np.bincount(item, minlength=n_items)
top10 = np.sort(cnt)[::-1][: n_items // 10].sum() / cnt.sum()
print(f"{len(ev):,} events, {buy.mean():.1%} are purchases")
print(f"density = {len(ev) / (n_users * n_items):.2%}")
print(f"top 10% of books get {top10:.1%} of events")
print(f"books with fewer than 5 events: {(cnt < 5).mean():.1%}")
```

```text
47,100 events, 18.4% are purchases
density = 2.35%
top 10% of books get 52.9% of events
books with fewer than 5 events: 3.6%
```

### 2. Explicit and implicit feedback

- **Explicit feedback**: users tell you directly, for example with 1–5 stars. Clear but rare, and the people who rate tend to either love or hate the item.
- **Implicit feedback**: inferred from behavior such as views, purchases, songs played to the end. Plentiful but ambiguous, because **not viewing does not mean disliking**: the person may simply never have seen the book.

Our bookstore only has implicit feedback. I encode a view as 1 and a purchase as 3, as a **confidence level** rather than a rating. We have positive signals but no real negative ones. Sections III and IV show two ways to deal with that.

### 3. Sparsity and the long tail

The user × book matrix has 2 million cells, and only 2.35% of them hold an interaction. In real systems with millions of products, the matrix is far sparser. Attention is also very skewed: the 10% most popular books receive 52.9% of all views, while the median book has only 20.

![Views per book, sorted by popularity](assets/img/posts/he-goi-y/long-tail.svg "Figure 1. Views for each of the 1,000 books, sorted from most to least popular. The shaded area is the top 10% of books, which take 52.9% of all views.")

This **long tail** shape has three consequences we will meet again: recommending best sellers is already right fairly often; books in the tail have little data, so they are rarely recommended, so they get even less data; and metrics tend to reward models that lean toward popular books.

---

## II. Baselines: most popular and item–item CF

Before trying any model, we need two things: a way to split the data for measurement, and a simple baseline to compare against.

### 1. A time-based split

I use the first 150 days as train and the last 30 days as test. To tune hyperparameters, I split train again: the first 120 days for fitting, days 120 to 150 for validation. Section V explains why the split is by time.

The books a person views during the 30 test days are their "relevant" books. The model recommends 10 books they have **never viewed**. The `evaluate` function computes six numbers, defined in section V: higher is better for the first four columns; `coverage` is the share of the catalog that is ever recommended; `head` is the share of recommendation slots that go to the 10% most popular books.

```
def matrix(mask):                               # users x books: view = 1, purchase = 3
    R = np.zeros((n_users, n_items))
    R[user[mask], item[mask]] = np.where(buy[mask], 3.0, 1.0)
    return R

R_fit, R_val = matrix(day < 120), matrix((day >= 120) & (day < 150))   # for tuning
R_train, R_test = matrix(day < 150), matrix(day >= 150)                # for the final report

def evaluate(scores, R_seen, R_truth, K=10):
    users = np.flatnonzero((R_truth > 0).any(1) & (R_seen > 0).any(1))
    s = np.where(R_seen[users] > 0, -np.inf, scores[users])     # never re-recommend
    rec = np.argsort(-s, axis=1)[:, :K]
    hit = np.take_along_axis(R_truth[users] > 0, rec, axis=1)   # users x K, True = relevant
    n_rel = (R_truth[users] > 0).sum(1)
    disc = 1 / np.log2(np.arange(2, K + 2))
    idcg = np.cumsum(disc)[np.minimum(n_rel, K) - 1]
    prec_at = np.cumsum(hit, 1) / np.arange(1, K + 1)
    head = np.argsort(-(R_seen > 0).sum(0))[: n_items // 10]    # top 10% books in train
    return {"P@10": hit.mean(1).mean(), "R@10": (hit.sum(1) / n_rel).mean(),
            "NDCG@10": ((hit * disc).sum(1) / idcg).mean(),
            "MAP@10": ((prec_at * hit).sum(1) / np.minimum(n_rel, K)).mean(),
            "coverage": len(np.unique(rec)) / n_items, "head": np.isin(rec, head).mean()}

def show(name, m):
    print(f"{name:12}" + "".join(f"{v:9.3f}" for v in m.values()))

ev_users = (R_test > 0).any(1) & (R_train > 0).any(1)          # users we can evaluate
print(f"train events: {(R_train > 0).sum():,}, test events: {(R_test > 0).sum():,}")
print(f"test users: {ev_users.sum()}, relevant books per test user: {(R_test[ev_users] > 0).sum(1).mean():.2f}")
```

```text
train events: 39,343, test events: 7,757
test users: 1740, relevant books per test user: 4.46
```

### 2. Recommending the most popular books

The first baseline gives everyone the same list: the books with the most views in train. I put a random recommender next to it as a reference point.

```
S = {}                                          # test scores of every model
rng = np.random.default_rng(0)
S["random"] = rng.random((n_users, n_items))
S["popular"] = np.tile((R_train > 0).sum(0), (n_users, 1)).astype(float)
print(f"{'':12}" + "".join(f"{c:>9}" for c in ["P@10", "R@10", "NDCG@10", "MAP@10", "coverage", "head"]))
for name in S:
    show(name, evaluate(S[name], R_train, R_test))
```

```text
                 P@10     R@10  NDCG@10   MAP@10 coverage     head
random          0.004    0.009    0.006    0.003    1.000    0.086
popular         0.055    0.166    0.127    0.074    0.042    1.000
```

One identical list for all 1,740 users reaches a Recall@10 of 0.166, 18 times the random model. This baseline is hard to beat because popularity is a real signal, because many people have too little history to personalize, and because the test data is also concentrated in the head. The price is a coverage of 4.2%: the whole system only ever recommends 42 of the 1,000 books. A complex model that beats this baseline by only a little is often not worth running.

### 3. Item–item collaborative filtering

Collaborative filtering uses the behavior of other people. The item–item version is built on "people who viewed this book also viewed that one". Each book is a column of the binary matrix \(B\) (users × books), and the similarity between two books is the cosine between their columns:

$$
\text{sim}(i, j) = \frac{b_i^\top b_j}{\lVert b_i \rVert \, \lVert b_j \rVert}
$$

The numerator is the number of people who viewed both books. The score of book \(i\) for user \(u\) is the sum of the similarities between \(i\) and the books \(u\) has viewed.

```
def item_cf(R):
    B = (R > 0).astype(float)
    norm = np.sqrt(B.sum(0)) + 1e-9
    sim = (B.T @ B) / np.outer(norm, norm)      # cosine between book columns
    np.fill_diagonal(sim, 0)
    return B @ sim                              # sum of similarities to books already read

S["item-CF"] = item_cf(R_train)
show("item-CF", evaluate(S["item-CF"], R_train, R_test))
```

```text
item-CF         0.082    0.235    0.182    0.108    0.195    0.979
```

Item-CF reaches an NDCG@10 of 0.182, 43% above the popularity baseline, and coverage rises to 19.5%. But 97.9% of the slots still go to head books, because a popular book has many "neighbors", so its summed similarity is large.

Item-CF remains popular because it is explainable ("because you viewed X") and updates instantly when a user views another book. The downsides: the similarity matrix grows with the square of the number of products, and it is helpless with a book nobody has viewed.

---

## III. Matrix factorization

Item-CF only uses the fact that two books share viewers. Matrix factorization tries to recover the hidden taste vectors behind those views directly.

### 1. Compressing the interaction matrix into two small matrices

Matrix factorization assumes the interaction matrix \(R\) can be approximated by the product of two thin matrices:

$$
R \approx X Y^\top, \quad X \in \mathbb{R}^{n_u \times k}, \quad Y \in \mathbb{R}^{n_i \times k}
$$

Every user and every book is a \(k\)-dimensional vector, and the predicted score is the dot product \(x_u^\top y_i\). This is exactly how the data was generated, so the model has a chance to recover the hidden taste vectors. With a small \(k\), the model is forced to find a few shared directions (a taste for crime novels, a taste for children's books) instead of memorizing individual cells.

If \(R\) were complete, a truncated SVD would give the best rank-\(k\) approximation. The problem is that SVD treats every empty cell as a confident 0, so "not viewed yet" means "definitely not interested". We need a weighted objective.

*See also:* SVD and low-rank approximation, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 2. Implicit ALS: every cell counts, with different confidence

The implicit ALS (iALS) formulation of Hu, Koren and Volinsky splits an interaction into a **preference** \(p_{ui}\) (1 if there is an interaction, 0 otherwise) and a **confidence** \(c_{ui} = 1 + \alpha r_{ui}\):

$$
\min_{X, Y} \sum_{u, i} c_{ui} \left( p_{ui} - x_u^\top y_i \right)^2 + \lambda \left( \sum_u \lVert x_u \rVert^2 + \sum_i \lVert y_i \rVert^2 \right)
$$

The sum runs over **every** cell. An empty cell has \(p = 0\) and \(c = 1\): "probably not interested, but only a little confident". With \(\alpha = 10\), a view has \(c = 11\) and a purchase has \(c = 31\).

If \(Y\) is fixed, each \(x_u\) is the solution of a weighted ridge regression, with a closed form:

$$
x_u = \left( Y^\top C_u Y + \lambda I \right)^{-1} Y^\top C_u p_u
$$

**ALS** (alternating least squares) alternates: fix \(Y\) and solve every \(x_u\), then fix \(X\) and solve every \(y_i\). The trick that makes it fast: \(Y^\top C_u Y = Y^\top Y + Y^\top (C_u - I) Y\). The first part is computed once for all users, and the second part is nonzero only for the books that user has viewed. The cost per user grows with their number of interactions, even though the objective covers all 1,000 cells.

```
def ials(R, k=32, lam=10.0, alpha=10.0, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.1, (R.shape[0], k))
    Y = rng.normal(0, 0.1, (R.shape[1], k))
    def solve(R, Y):                            # one ridge regression per row
        A0 = Y.T @ Y + lam * np.eye(k)          # shared part: every cell has c >= 1
        out = np.zeros((R.shape[0], k))
        for r in range(R.shape[0]):
            idx = np.flatnonzero(R[r])
            if len(idx) == 0:
                continue
            Yi, c = Y[idx], 1 + alpha * R[r, idx]
            out[r] = np.linalg.solve(A0 + (Yi.T * (c - 1)) @ Yi, Yi.T @ c)
        return out
    for _ in range(iters):
        X = solve(R, Y)                         # fix Y, solve for users
        Y = solve(R.T, X)                       # fix X, solve for books
    return X, Y
```

### 3. What regularization does

\(\lambda\) penalizes the length of the vectors. Without it, with a large \(k\), a user who viewed only 3 books gets a vector that fits those 3 perfectly and means nothing for any other book. Because \(\lambda\) is added to \(Y^\top C_u Y\), a matrix that grows with the number of interactions, it barely affects heavy users but pulls the vectors of light users toward 0.

### 4. Choosing k and λ on validation

I train on the first 120 days and measure NDCG@10 on validation for 6 values of \(k\) and 3 values of \(\lambda\):

```
ks = [2, 4, 8, 16, 32, 64]
print("k     " + "".join(f"{k:>7}" for k in ks))
for lam in [1, 10, 100]:
    row = [evaluate(X @ Y.T, R_fit, R_val)["NDCG@10"]
           for X, Y in (ials(R_fit, k=k, lam=lam) for k in ks)]
    print(f"lam={lam:<3}" + "".join(f"{v:7.3f}" for v in row))
print(f"val NDCG@10: popular {evaluate(np.tile((R_fit > 0).sum(0), (n_users, 1)), R_fit, R_val)['NDCG@10']:.3f}, "
      f"item-CF {evaluate(item_cf(R_fit), R_fit, R_val)['NDCG@10']:.3f}")
```

```text
k           2      4      8     16     32     64
lam=1    0.147  0.175  0.203  0.186  0.157  0.105
lam=10   0.148  0.175  0.205  0.190  0.163  0.117
lam=100  0.147  0.182  0.205  0.213  0.213  0.212
val NDCG@10: popular 0.137, item-CF 0.201
```

![Validation NDCG@10 by latent dimension k for three regularization strengths](assets/img/posts/he-goi-y/choose-k.svg "Figure 2. Validation NDCG@10 of iALS. With a small λ, the curve peaks at k = 8 and then drops sharply. With λ = 100, a large k no longer hurts. The two dashed lines are item-CF and the popularity baseline.")

- **Too small a \(k\) underfits.** With \(k = 2\), NDCG is 0.147, only slightly above the popularity baseline (0.137).
- **A large \(k\) with a small \(\lambda\) overfits.** With \(\lambda = 1\), NDCG peaks at 0.203 at \(k = 8\), the true dimension, then drops to 0.105 at \(k = 64\), below even the popularity baseline.
- **With a large enough \(\lambda\), a large \(k\) is no longer dangerous.** With \(\lambda = 100\), NDCG reaches 0.213 at \(k = 16\) and stays there up to \(k = 64\).

\(k\) and \(\lambda\) must be chosen together. I pick \(k = 16\), \(\lambda = 100\), the smallest \(k\) that reaches the top score. On validation, iALS beats item-CF (0.201) by about 6%.

---

## IV. Implicit feedback: negative sampling and BPR

### 1. Where do negatives come from?

iALS treats **every** empty cell as a weak negative. The second approach is **negative sampling**: for each positive pair \((u, i)\), pick a random book \(j\) that \(u\) has not interacted with and use it as a negative. It is cheap and fits SGD well, but three things need care:

- **False negatives**: \(j\) may be a book the user would like but has not seen.
- **Negatives that are too easy**: with uniform sampling, most \(j\) are tail books that the model separates immediately, so it learns nothing more from them. Sampling by popularity, or picking "hard negatives" (books the model currently scores high), speeds up learning.
- **Only sample books that exist**: the code below only draws negatives from books present in train. If it also drew unreleased books, the model would learn to push them down just because they did not exist yet.

### 2. BPR: learning an order instead of a score

BPR (Bayesian Personalized Ranking, Rendle et al.) only assumes that a user prefers a viewed book \(i\) to an unviewed book \(j\). With the score \(\hat{s}_{ui} = x_u^\top y_i + b_i\), where the bias \(b_i\) absorbs popularity, BPR minimizes:

$$
L = -\sum_{(u, i, j)} \log \sigma\left( \hat{s}_{ui} - \hat{s}_{uj} \right) + \text{reg} \cdot \lVert \Theta \rVert^2
$$

Optimizing this pairwise loss is close to optimizing the AUC for each user. The gradient with respect to the score difference \(x_{uij} = \hat{s}_{ui} - \hat{s}_{uj}\) is \(1 - \sigma(x_{uij})\): once the model ranks \(i\) far above \(j\), the gradient is close to 0. That is why easy negatives teach nothing.

```
def bpr(R, k=32, lr=0.05, reg=0.01, epochs=80, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    u_all, i_all = np.nonzero(R)                # every (user, book) positive
    known = np.flatnonzero((R > 0).any(0))      # sample negatives only from books seen in train
    X = rng.normal(0, 0.1, (R.shape[0], k))
    Y = rng.normal(0, 0.1, (R.shape[1], k))
    b = np.zeros(R.shape[1])                    # book bias
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(u_all)), len(u_all) // batch):
            u, i = u_all[idx], i_all[idx]
            j = rng.choice(known, len(idx))     # one random negative per positive
            xu, yi, yj = X[u], Y[i], Y[j]
            x_uij = (xu * (yi - yj)).sum(1) + b[i] - b[j]
            g = 1 / (1 + np.exp(x_uij))         # = 1 - sigmoid(x_uij)
            np.add.at(X, u, lr * (g[:, None] * (yi - yj) - reg * xu))
            np.add.at(Y, i, lr * (g[:, None] * xu - reg * yi))
            np.add.at(Y, j, lr * (-g[:, None] * xu - reg * yj))
            np.add.at(b, i, lr * g)
            np.add.at(b, j, -lr * g)
    return X, Y, b

Xb, Yb, bb = bpr(R_fit)
print(f"BPR val NDCG@10: {evaluate(Xb @ Yb.T + bb, R_fit, R_val)['NDCG@10']:.3f}")
```

```text
BPR val NDCG@10: 0.188
```

### 3. Why BPR loses to iALS here

After 80 epochs, BPR reaches 0.188 on validation, below iALS (0.213) and item-CF (0.201). BPR optimizes AUC and treats every position the same, while NDCG@10 only cares about the top 10. Each positive gets a single negative, usually an easy one, while iALS uses every empty cell at every step. Hard negatives and sampled softmax (the way two-tower models are trained in section VI) target exactly this weakness. In practice, a well-tuned iALS is a very strong baseline.

---

## V. Evaluation: measuring it right

The basic definitions of Precision@K, Recall@K, MAP and NDCG are in the post on model evaluation. This section covers what is specific to recommender systems.

*See also:* basic ranking metrics, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

### 1. Split by time, not at random

- **Random split of interactions**: train contains events that happen after events in test, so the model "knows in advance" which books are about to take off. Scores are inflated.
- **Leave-last-out**: each user's last interaction goes to test. But each user's "last" falls on a different date, so user A's training data still contains days after user B's test event.
- **One global cutoff date** (what this post uses): everything in train happens before everything in test, just like a real deployment. Users and books that appear after the cutoff have no training data, but that is exactly the cold-start problem a real system faces.

Also, rank against the **whole** catalog rather than 100 random negatives: sampled metrics can flip the order of models.

### 2. Four ranking metrics in numpy

Let \(\text{rel}_k \in \{0, 1\}\) say whether the book at position \(k\) is relevant, \(n_u\) be the number of relevant books for user \(u\), and \(K = 10\):

$$
\text{P@}K = \frac{1}{K} \sum_{k=1}^{K} \text{rel}_k, \qquad \text{R@}K = \frac{1}{n_u} \sum_{k=1}^{K} \text{rel}_k
$$

$$
\text{DCG@}K = \sum_{k=1}^{K} \frac{\text{rel}_k}{\log_2(k + 1)}, \qquad \text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}
$$

$$
\text{AP@}K = \frac{1}{\min(n_u, K)} \sum_{k=1}^{K} \text{P@}k \cdot \text{rel}_k
$$

IDCG is the DCG of the ideal list, with \(\min(n_u, K)\) relevant books at the top. MAP is the mean AP over all users. An example: a user has 3 relevant books, and the model places two of them at positions 2 and 5:

```
hit = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0])  # one user's top 10, 1 = relevant
n_rel, K = 3, 10                                # this user has 3 relevant books
disc = 1 / np.log2(np.arange(2, K + 2))
prec_at = np.cumsum(hit) / np.arange(1, K + 1)
print(f"P@10 = {hit.mean():.3f}, R@10 = {hit.sum() / n_rel:.3f}")
print(f"DCG = {(hit * disc).sum():.3f}, IDCG = {disc[:n_rel].sum():.3f}, "
      f"NDCG@10 = {(hit * disc).sum() / disc[:n_rel].sum():.3f}")
print(f"AP@10 = ({prec_at[1]:.3f} + {prec_at[4]:.3f}) / {n_rel} = {(prec_at * hit).sum() / n_rel:.3f}")
```

```text
P@10 = 0.200, R@10 = 0.667
DCG = 1.018, IDCG = 2.131, NDCG@10 = 0.478
AP@10 = (0.500 + 0.400) / 3 = 0.300
```

- **P@K is capped by the number of relevant books.** A user with 3 relevant books can reach at most 0.3 in P@10. Users here have 4.46 relevant books on average, so a P@10 below 0.1 does not mean the model is bad.
- **NDCG and MAP care about order**; P@K and R@K do not.
- **Libraries use different denominators.** AP can be divided by \(n_u\) or by \(\min(n_u, K)\). Always state the formula when comparing with a paper.

### 3. Comparing on the same test set

I retrain iALS (\(k = 16\), \(\lambda = 100\)) and BPR on the full 150 days of train, then put every model on the same test set:

```
X, Y = ials(R_train, k=16, lam=100)
S["iALS"] = X @ Y.T
Xb, Yb, bb = bpr(R_train)
S["BPR"] = Xb @ Yb.T + bb
print(f"{'':12}" + "".join(f"{c:>9}" for c in ["P@10", "R@10", "NDCG@10", "MAP@10", "coverage", "head"]))
for name in S:
    show(name, evaluate(S[name], R_train, R_test))
head = np.argsort(-(R_train > 0).sum(0))[: n_items // 10]
print(f"share of real test events on head books: {(R_test[:, head] > 0).sum() / (R_test > 0).sum():.3f}")
```

```text
                 P@10     R@10  NDCG@10   MAP@10 coverage     head
random          0.004    0.009    0.006    0.003    1.000    0.086
popular         0.055    0.166    0.127    0.074    0.042    1.000
item-CF         0.082    0.235    0.182    0.108    0.195    0.979
iALS            0.092    0.254    0.204    0.125    0.213    0.957
BPR             0.080    0.225    0.173    0.101    0.384    0.916
share of real test events on head books: 0.413
```

| Model | NDCG@10 | vs. popular | Coverage | Slots on head books |
| --- | --- | --- | --- | --- |
| Random | 0.006 | −95% | 100% | 8.6% |
| Most popular | 0.127 | reference | 4.2% | 100% |
| Item-CF | 0.182 | +43% | 19.5% | 97.9% |
| iALS | 0.204 | +61% | 21.3% | 95.7% |
| BPR | 0.173 | +36% | 38.4% | 91.6% |

The order on test matches validation: iALS leads on all four accuracy metrics, followed by item-CF and BPR. So the hyperparameters picked on validation hold up on test.

![NDCG@10, coverage and share of slots on head books for four models](assets/img/posts/he-goi-y/models.svg "Figure 3. Four models on the same test set. Left: NDCG@10. Middle: catalog coverage. Right: share of recommendation slots that go to the 10% most popular books, compared with the real share in test (dashed line).")

### 4. Coverage and popularity bias

The last two columns tell a different story. During the 30 test days, real users give only 41.3% of their views to the top 10% of books, yet every model gives this group between 91.6% (BPR) and 100% of its slots. This is **popularity bias**. It comes from the data (popular books have more signal) and from the evaluation: in real life, test data is logged under a system that already favored popular books, so pushing popular books up always scores.

BPR trails item-CF by 0.009 NDCG but covers twice as much of the catalog (38.4% versus 19.5%). For a bookstore that wants to sell tail books too, it may be the better choice, and NDCG cannot tell you that. So also track coverage, recall on tail books alone, and diversity within each list.

Finally, with 1,740 users, a gap of 0.009 NDCG may be just noise. To find out, run a paired bootstrap over users to get a confidence interval for the gap.

---

## VI. Two-tower models and the two-stage architecture

iALS is the best model so far, but it only knows user IDs and book IDs. A two-tower model keeps the dot-product score and lets us add features.

### 1. From matrix factorization to two towers

Matrix factorization can be seen as two "towers": one turns a user ID into \(x_u\), the other turns a book ID into \(y_i\), and the score is their dot product. Each tower is just a lookup table.

A **two-tower** model generalizes this: each tower is a neural network that takes any features. The user tower takes the ID, recently viewed books, time and device. The item tower takes the ID, genre, author, price and an embedding of the title. Both towers output vectors of the same dimension.

![Two-tower model](assets/img/posts/he-goi-y/two-tower.svg "Figure 4. Two-tower model: the user tower and the item tower turn features into two vectors that meet only at the dot product. Item vectors are precomputed for the whole catalog and stored in an ANN index.")

The two towers **never see each other** until the final dot product, so the vector of every book can be computed offline. At request time, the system runs the user tower once and looks up the book vectors with the largest dot products.

*See also:* embeddings and how text becomes a vector, in [NLP: from embeddings to BERT](#post-nlp-embedding-bert)

### 2. Training with in-batch softmax

Take a batch of \(B\) positive pairs \((u_b, i_b)\) and compute the score matrix \(S = P Q^\top\) of size \(B \times B\). In row \(b\), the correct book sits on the diagonal, and the \(B - 1\) books of the other rows act as negatives. The loss is a softmax cross-entropy over each row:

$$
L = -\sum_{b=1}^{B} \log \frac{\exp(s_{bb})}{\sum_{b'=1}^{B} \exp(s_{bb'})}
$$

The negatives come for free, but popular books show up in batches more often, so they get pushed down too hard. The **logQ correction** subtracts \(\log q_j\) from the logits during training, where \(q_j\) is the frequency of book \(j\) in train. Nothing is subtracted at recommendation time.

In the numpy version below, the user tower is just a user ID embedding, and the item tower is a book ID embedding plus a genre embedding. The gradient of softmax cross-entropy with respect to the logits is softmax minus one-hot, so backpropagation takes only a few matrix products.

```
def two_tower(R, k=16, lr=0.02, wd=1e-4, epochs=10, batch=512, logq=True, seed=0):
    rng = np.random.default_rng(seed)
    u_all, i_all = np.nonzero(R)
    log_q = np.log(np.bincount(i_all, minlength=R.shape[1]) / len(i_all) + 1e-12)
    Eu = rng.normal(0, 0.1, (R.shape[0], k))    # user tower: user ID embedding
    Ei = np.zeros((R.shape[1], k))              # item tower: book ID embedding ...
    Eg = rng.normal(0, 0.1, (n_genres, k))      # ... plus genre embedding
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(u_all)), len(u_all) // batch):
            u, i = u_all[idx], i_all[idx]
            p, q = Eu[u], Ei[i] + Eg[genre[i]]
            logits = p @ q.T - (log_q[i] if logq else 0)  # other rows' books are negatives
            A = np.exp(logits - logits.max(1, keepdims=True))
            A /= A.sum(1, keepdims=True)
            dL = A - np.eye(len(idx))           # softmax cross-entropy, label on the diagonal
            dp, dq = dL @ q, dL.T @ p
            np.add.at(Eu, u, -lr * (dp + wd * p))
            np.add.at(Ei, i, -lr * (dq + wd * Ei[i]))
            np.add.at(Eg, genre[i], -lr * dq)
    return Eu, Ei + Eg[genre]                   # user vectors, vectors for every book

P, Q = two_tower(R_train, logq=False)
show("2T no logQ", evaluate(P @ Q.T, R_train, R_test))
P, Q = two_tower(R_train)
S["two-tower"] = P @ Q.T
show("two-tower", evaluate(S["two-tower"], R_train, R_test))
```

```text
2T no logQ      0.034    0.081    0.067    0.035    0.792    0.158
two-tower       0.090    0.248    0.193    0.114    0.342    0.854
```

Without logQ, NDCG@10 falls to 0.067 and the share of slots on head books drops to 15.8%, far below real behavior (41.3%). With logQ, the two-tower model reaches 0.193, between item-CF and iALS, with 34.2% coverage. It does not beat iALS because the user tower only has the ID, so it is essentially matrix factorization with a different loss. The strength of two-tower models comes from features, as section VII will show.

### 3. Approximate nearest neighbor search (ANN)

With millions of products, computing a dot product with every vector for each request is too slow. Systems use an **approximate nearest neighbor** index such as HNSW or IVF, accepting a few missed true neighbors in exchange for orders-of-magnitude speedups, just like a vector database in RAG. Make sure the index supports inner-product search, or normalize the vectors during training.

*See also:* vector databases and HNSW, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

### 4. Retrieve, then rank

A large recommender is a multi-stage funnel:

![Two-stage recommendation architecture](assets/img/posts/he-goi-y/two-stage.svg "Figure 5. The recommendation funnel: retrieval narrows millions of products down to about a thousand candidates, ranking scores them, and re-ranking applies business rules to pick the final 10 books.")

- **Retrieval**: several sources run in parallel (two-tower through ANN, item-CF, trending books, new releases) and are merged into about a thousand candidates. The goal is **recall**: the right book must make it into the candidate set, so it is measured with Recall@1000, not NDCG@10.
- **Ranking**: a heavier model (gradient boosting or a deep network) scores each candidate with **cross features** between user and book, for example whether this user has bought this author before. A two-tower model cannot use cross features because its towers are separate; a ranker can, because it only scores a thousand candidates.
- **Re-ranking**: drop out-of-stock books, avoid 10 books from the same series, keep room for new releases.

---

## VII. Practical issues

The models above were all measured on users and books that already appear in train. In production, the system also has to handle new books, new users, and its own effect on the data.

### 1. Cold start

During the 30 test days there are 36 new books, 3.6% of the catalog but 5.8% of the views. Item-CF and iALS know nothing about them; iALS gives every new book a zero vector. There are two ways to use content features: give each new book the average iALS vector of the books in its genre, or use the two-tower model, which already has a genre embedding in its item tower. I measure the share of top-10 slots that go to new books, and, ranking only the 36 new books, how many of the ones users actually opened land in the top 3.

```
new = release >= 150                            # books released during the test window
print(f"new books: {new.sum()}, share of test events on them: "
      f"{(R_test[:, new] > 0).sum() / (R_test > 0).sum():.1%}")
Y_genre = Y.copy()                              # iALS + content fallback for new books
for g in range(n_genres):
    Y_genre[new & (genre == g)] = Y[~new & (genre == g)].mean(0)
S["iALS+genre"] = X @ Y_genre.T

users = np.flatnonzero((R_test[:, new] > 0).any(1) & (R_train > 0).any(1))
truth = R_test[users][:, new] > 0               # which new books each user opened
for name in ["random", "iALS", "iALS+genre", "two-tower"]:
    top10 = np.argsort(-np.where(R_train[users] > 0, -np.inf, S[name][users]), 1)[:, :10]
    top3_new = np.argsort(-S[name][users][:, new], axis=1)[:, :3]
    hit = np.take_along_axis(truth, top3_new, axis=1)
    print(f"{name:11} new books in top 10: {new[top10].mean():5.1%}   "
          f"recall@3 among new books: {(hit.sum(1) / truth.sum(1)).mean():.3f}")
```

```text
new books: 36, share of test events on them: 5.8%
random      new books in top 10:  4.0%   recall@3 among new books: 0.064
iALS        new books in top 10:  0.0%   recall@3 among new books: 0.003
iALS+genre  new books in top 10:  0.1%   recall@3 among new books: 0.337
two-tower   new books in top 10:  0.2%   recall@3 among new books: 0.336
```

A random order puts 6.4% of them in the top 3. Plain iALS scores every new book 0, so their order is arbitrary. Just adding the genre lifts both iALS and the two-tower model to about 0.34, more than 5 times random: content features carry real signal.

But almost no new book makes it into the overall top 10 (0.1% to 0.2% of slots). A new book's score rests on its genre alone, while older books also have a part learned from dozens of views. The model also does not know that new books are being promoted. That is why real systems usually have a separate candidate source for new books, give the ranker the number of days since release as a feature, and reserve a few slots at the re-ranking stage.

For **new users**: recommend popular books, ask a few questions at sign-up, and use a user tower that takes recently viewed books as features so it updates right away.

### 2. Feedback loops

The data that trains tomorrow's model is generated by what today's model shows. A book that is not recommended gets no views, looks unpopular, and keeps not being recommended. On top of that comes **position bias**: the first slot gets more clicks just because it is first. Common mitigations: reserve a small share of slots for exploration (multi-armed bandit style); log the probability that each item was shown and use inverse propensity weighting in training and evaluation; add the position as a training feature; and track coverage over time.

### 3. Offline and online metrics

Every number in this post is offline: does the model predict what users **already** viewed under the old system? The business cares about online metrics: click rate, purchase rate, whether users come back. The two often disagree. A model that only recommends books users would have found anyway can score a high NDCG without creating a single extra order.

Use offline metrics to weed out bad ideas, then let an A/B test decide, watching out for novelty effects and long-term impact. Interleaving, which mixes the results of two models into one list, is often more sensitive than a standard A/B test when comparing two ranking models.

*See also:* experiment design and novelty effects, in [A/B testing and causal inference](#post-a-b-testing)

---

## VIII. Interview questions and summary

### 1. Common questions

1. **What does an empty cell in an implicit-feedback matrix mean?** Hint: "not seen or not interested", not "disliked". Handle it with confidence weights (iALS) or negative sampling.
2. **Write the ALS update. Why is it fast on sparse data?** Hint: \(x_u = (Y^\top C_u Y + \lambda I)^{-1} Y^\top C_u p_u\); \(Y^\top Y\) is shared, and the rest only involves the user's own interactions.
3. **How do you choose the latent dimension?** Hint: choose it together with \(\lambda\) on a time-based validation split; a large \(k\) with a small \(\lambda\) overfits.
4. **What does BPR optimize?** Hint: \(-\log \sigma(\hat{s}_{ui} - \hat{s}_{uj})\), close to AUC; easy negatives give a near-zero gradient.
5. **What is a two-tower model, and why do you need a two-stage architecture?** Hint: two independent towers, precomputed item vectors, ANN lookup, and the logQ correction. No cross features, so a ranker is needed afterwards.
6. **How do you handle cold start and feedback loops?** Hint: content features, a separate candidate source, reserved slots; exploration, propensities, tracking coverage, and an A/B test for the final decision.

### 2. Summary

| Topic | Key idea | Common trap |
| --- | --- | --- |
| Data | Implicit, sparse, long tail | Treating empty cells as a confident "dislike" |
| Baselines | Most popular, item-CF | Not comparing against the popularity baseline |
| Matrix factorization | iALS: confidence weights, closed form | Choosing \(k\) without choosing \(\lambda\) |
| BPR | Pairwise loss, close to AUC | Negatives that are too easy |
| Evaluation | Global cutoff date, NDCG, MAP | Random splits; comparing numbers from different formulas |
| Beyond accuracy | Coverage, popularity bias | Looking only at NDCG |
| Two-tower | In-batch softmax, ANN | Forgetting the logQ correction |
| In practice | Cold start, feedback loops, A/B tests | Trusting offline metrics instead of an A/B test |

Start a recommender with a popularity baseline measured correctly, a split that does not leak, and a few numbers beyond accuracy that show where the model is pushing users. A more complex model is worth adding only when it clearly beats that baseline.
