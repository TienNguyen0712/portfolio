---
category: "ml"
date: { "vi": "03/12/2026", "en": "Dec 3, 2026" }
title: { "vi": "Làm sạch dữ liệu và feature engineering", "en": "Data cleaning and feature engineering" }
description: { "vi": "Từ một bộ hồ sơ vay bừa bộn tự tạo bằng numpy: checklist kiểm tra dữ liệu, ba cơ chế thiếu dữ liệu và cột cờ thiếu, outlier và phân phối lệch, one-hot và target encoding (kèm con số rò rỉ), chuẩn hóa thang đo, feature từ ngày tháng và văn bản, quy tắc chỉ fit trên train và chọn feature không rò rỉ.", "en": "Working through a messy loan dataset generated with numpy: a profiling checklist, the three missing-data mechanisms and missing-indicator columns, outliers and skew, one-hot and target encoding (with the leak measured), scaling, date and text features, the fit-on-train-only rule and leak-free feature selection." }
tags: { "vi": ["Feature engineering", "Làm sạch dữ liệu", "Học máy", "Phỏng vấn"], "en": ["Feature engineering", "Data cleaning", "Machine learning", "Interviews"] }
views: 2
---

## I. Dữ liệu thật không bao giờ sạch

Trong phỏng vấn intern Data Science, câu "bạn sẽ làm gì với dữ liệu này?" thường đến trước câu hỏi về mô hình. Lý do đơn giản: phần lớn thời gian của một dự án nằm ở khâu làm sạch và tạo feature, và phần lớn lỗi nghiêm trọng cũng nằm ở đó. Một mô hình tốt trên dữ liệu bẩn vẫn cho kết quả sai, chỉ là sai một cách tự tin.

Bài này đi qua toàn bộ khâu đó trên **một** bộ dữ liệu: kiểm tra dữ liệu, xử lý dữ liệu thiếu và outlier, mã hóa biến phân loại, chuẩn hóa thang đo, tạo feature mới và chọn feature, kèm những chỗ dễ rò rỉ nhãn. Mỗi kỹ thuật đi kèm một con số đo được, để bạn trả lời phỏng vấn bằng bằng chứng thay vì bằng khẩu hiệu.

### 1. Bộ hồ sơ vay dùng xuyên suốt bài

Mình tự tạo 5.000 hồ sơ vay tiêu dùng bằng numpy. Mỗi hồ sơ có tuổi, thu nhập tháng (triệu đồng), nghề nghiệp, học vấn, số tiền vay, kỳ hạn, lịch sử tín dụng, quận, mục đích vay viết tự do, và nhãn `default` (có vỡ nợ hay không). Xác suất vỡ nợ được sinh từ một công thức mình biết trước, nên ta kiểm tra được kỹ thuật nào thật sự giúp mô hình.

Sau đó mình cố tình làm bẩn dữ liệu giống một file CSV ghép từ nhiều hệ thống: thiếu dữ liệu theo nhiều kiểu, giá trị canh gác, lỗi đơn vị, chữ hoa thường lẫn lộn, hai định dạng ngày, hồ sơ nộp trùng, và một cột `collection_calls` (số cuộc gọi đòi nợ) chỉ có **sau khi** khách đã vỡ nợ.

```python
import csv, io
import numpy as np
from datetime import date, timedelta

rng = np.random.default_rng(2026)
n = 5000
emp = rng.choice(["salaried", "self_employed", "contract", "unemployed"], n, p=[0.55, 0.25, 0.15, 0.05])
edu = rng.choice(["high_school", "bachelor", "master"], n, p=[0.40, 0.45, 0.15])
age = rng.integers(21, 66, n)
income = np.round(np.exp(2.3 + 0.3 * (edu == "bachelor") + 0.6 * (edu == "master")
                         + 0.01 * (age - 40) - 0.4 * (emp == "unemployed") + rng.normal(0, 0.55, n)), 1)
term = rng.choice([12, 24, 36], n)
loan = np.round(np.exp(rng.normal(np.log(income * 6), 0.6)), 1)
no_hist = rng.random(n) < np.clip(0.45 - 0.01 * (age - 21), 0.05, 0.45)   # young people: thin file
history = rng.integers(3, 240, n)
late = rng.poisson(0.6, n)
app_day = rng.integers(0, 546, n)                                       # 2025-01-01 .. 2026-06-30
tenure = rng.integers(0, 1500, n)                                       # days as a customer
dist_w = 1 / np.arange(1, 301) ** 0.9                                   # 300 districts, a few big ones
district = rng.choice(300, n, p=dist_w / dist_w.sum())
dist_eff = rng.normal(0, 0.5, 300)
purpose = rng.choice(["car", "home repair", "education", "debt consolidation", "medical", "business"], n)
urgent = rng.random(n) < 0.12
pti = loan / (term * income)                                            # payment-to-income
logit = (-2.4 - 1.2 * (np.log(income) - 2.6) + 3.0 * np.maximum(pti - 0.3, 0)
         + 0.7 * no_hist - 0.003 * history * ~no_hist + 0.3 * late + dist_eff[district]
         + 0.6 * urgent + 0.5 * (emp == "unemployed") + 0.3 * (emp == "contract") - 0.0004 * tenure)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

# --- make it messy, the way a CSV export from three systems looks ---
def fmt_date(d, alt):
    return d.strftime("%d/%m/%Y") if alt else d.isoformat()

rows = []
for i in range(n):
    d = date(2025, 1, 1) + timedelta(days=int(app_day[i]))
    inc = str(income[i])
    if rng.random() < 0.03: inc = ""                                     # MCAR
    elif emp[i] == "self_employed" and rng.random() < 0.25: inc = "N/A"  # MAR
    elif income[i] < 7 and rng.random() < 0.30: inc = ""                 # MNAR
    elif rng.random() < 0.01: inc = str(income[i] * 1000)                # typed in thousands
    e = emp[i]
    if rng.random() < 0.1: e = rng.choice([e.upper(), e.title(), e + " "])
    text = purpose[i] if rng.random() < 0.5 else rng.choice(["need money for ", "loan for "]) + purpose[i]
    if urgent[i]: text = rng.choice(["URGENT ", "urgent!! ", "asap "]) + text
    rows.append({
        "app_id": f"A{i:05d}", "app_date": fmt_date(d, rng.random() < 0.08),
        "customer_since": (d - timedelta(days=int(tenure[i]))).isoformat(),
        "age": "-1" if rng.random() < 0.03 else str(age[i]), "income": inc,
        "employment": e, "education": edu[i], "loan_amount": str(loan[i]), "term": str(term[i]),
        "credit_history_months": "" if no_hist[i] else str(history[i]),
        "late_payments": str(late[i]), "district": f"D{district[i]:03d}", "purpose": text,
        "collection_calls": str(rng.poisson(3.0 if y[i] else 0.05)), "default": str(y[i])})
rows += [rows[j] for j in rng.choice(n, 150, replace=False)]            # resubmitted forms

buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
buf.seek(0)
raw = list(csv.DictReader(buf))                                         # every value is a string
print(len(raw), "rows,", len(raw[0]), "columns")
print(raw[0])
```

```text
5150 rows, 15 columns
{'app_id': 'A00000', 'app_date': '2025-03-21', 'customer_since': '2025-01-17', 'age': '58', 'income': '21.7', 'employment': 'salaried', 'education': 'master', 'loan_amount': '70.1', 'term': '12', 'credit_history_months': '165', 'late_payments': '1', 'district': 'D001', 'purpose': 'home repair', 'collection_calls': '0', 'default': '0'}
```

Mọi giá trị đọc từ CSV đều là chuỗi. Đó là vấn đề đầu tiên: `"21.7"` chưa phải là số.

### 2. Kiểm tra trước, sửa sau

Trước khi viết bất kỳ dòng code xử lý nào, mình chạy một vòng kiểm tra (profiling). Với mỗi cột: bao nhiêu ô trống, bao nhiêu giá trị "giả trống" như `N/A` hay `-1`, bao nhiêu giá trị khác nhau, và một ví dụ.

```python
cols = list(raw[0])
print(f"{'column':22} {'blank':>6} {'N/A':>5} {'-1':>5} {'unique':>7}  example")
for c in cols:
    v = [r[c] for r in raw]
    print(f"{c:22} {v.count(''):6} {v.count('N/A'):5} {v.count('-1'):5} {len(set(v)):7}  {v[7]!r}")
print("duplicate rows:", len(raw) - len({tuple(r.values()) for r in raw}))
print("employment values:", sorted({r["employment"] for r in raw}))
print("date formats:", sum("/" in r["app_date"] for r in raw), "rows use dd/mm/yyyy")
```

```text
column                  blank   N/A    -1  unique  example
app_id                      0     0     0    5000  'A00007'
app_date                    0     0     0     841  '31/12/2025'
customer_since              0     0     0    1688  '2024-12-03'
age                         0     0   165      46  '52'
income                    366   326     0     515  '5.4'
employment                  0     0     0      16  'salaried'
education                   0     0     0       3  'high_school'
loan_amount                 0     0     0    2142  '31.5'
term                        0     0     0       3  '36'
credit_history_months    1204     0     0     238  ''
late_payments               0     0     0       6  '1'
district                    0     0     0     299  'D029'
purpose                     0     0     0      72  'asap need money for education'
collection_calls            0     0     0      10  '6'
default                     0     0     0       2  '1'
duplicate rows: 150
employment values: ['CONTRACT', 'Contract', 'SALARIED', 'SELF_EMPLOYED', 'Salaried', 'Self_Employed', 'UNEMPLOYED', 'Unemployed', 'contract', 'contract ', 'salaried', 'salaried ', 'self_employed', 'self_employed ', 'unemployed', 'unemployed ']
date formats: 435 rows use dd/mm/yyyy
```

Bảng này đã kể gần hết câu chuyện:

- `income` có 366 ô trống và 326 ô `N/A`: hai cách ghi thiếu thường đến từ hai nguồn khác nhau.
- `age` có 165 giá trị `-1`. Nếu không để ý, `-1` sẽ vào mô hình như một tuổi thật.
- `credit_history_months` trống 1.204 dòng: người chưa từng vay, nên "trống" mang thông tin.
- `employment` có 16 cách viết cho 4 nhóm. `district` có 299 mức (high-cardinality). `purpose` là văn bản tự do.
- 150 dòng trùng hoàn toàn, 435 ngày theo định dạng `dd/mm/yyyy`.

Checklist mình dùng cho mọi bộ dữ liệu mới:

1. **Một dòng là gì?** Khóa nào phải duy nhất?
2. **Kiểu dữ liệu**: số, ngày, phân loại hay văn bản.
3. **Thiếu dữ liệu**, gồm cả dạng ngụy trang: `""`, `N/A`, `-1`, `999`, `1900-01-01`.
4. **Miền giá trị**: min, max, phân vị. Tuổi âm là lỗi nhập liệu.
5. **Số mức** của biến phân loại và các cách viết của cùng một mức.
6. **Trùng lặp**: trùng toàn bộ dòng và trùng khóa.
7. **Tỷ lệ nhãn**, và nhãn thay đổi thế nào theo thời gian.
8. **Thời điểm biết được** của từng cột: giá trị này có sẵn lúc ra quyết định không?

### 3. Làm sạch: kiểu dữ liệu, giá trị canh gác, trùng lặp

```python
from datetime import datetime

def to_float(s):
    return float(s) if s not in ("", "N/A") else np.nan

def to_date(s):
    return datetime.strptime(s, "%d/%m/%Y").date() if "/" in s else date.fromisoformat(s)

seen, clean = set(), []
for r in raw:                                       # 1. drop exact duplicates, keep first
    key = tuple(r.values())
    if key not in seen:
        seen.add(key); clean.append(r)

col = lambda c, f=to_float: np.array([f(r[c]) for r in clean])
D = {"app_date": col("app_date", to_date), "customer_since": col("customer_since", to_date)}
for c in ["age", "income", "loan_amount", "term", "credit_history_months", "late_payments",
          "collection_calls", "default"]:
    D[c] = col(c)
D["age"][D["age"] < 0] = np.nan                     # 2. sentinel -1 means missing
typo = D["income"] > 1000                           # 3. income typed in thousands
D["income"][typo] /= 1000
for c in ["employment", "education", "district", "purpose"]:
    D[c] = col(c, lambda s: s.strip().lower())      # 4. one spelling per category
print("rows after dedup:", len(clean), "| income typos fixed:", typo.sum())
print("employment:", sorted(set(D["employment"].tolist())))
```

```text
rows after dedup: 5000 | income typos fixed: 56
employment: ['contract', 'salaried', 'self_employed', 'unemployed']
```

Bốn quyết định, mỗi cái có lý do:

- **Bỏ trùng trước khi chia tập.** Nếu một hồ sơ và bản sao của nó rơi vào cả train và test, mô hình được kiểm tra trên chính dữ liệu nó đã học.
- **`-1` thành NaN**, để giá trị canh gác không vào mô hình như một tuổi thật.
- **Sửa lỗi đơn vị.** Thu nhập trên 1.000 triệu đồng một tháng gần như chắc chắn là gõ theo nghìn đồng, nên mình chia lại cho 1.000. Nếu không chắc nguyên nhân, an toàn hơn là đặt thành NaN.
- **Chuẩn hóa chuỗi**: bỏ khoảng trắng, đưa về chữ thường. 16 cách viết còn 4 nhóm.

### 4. Cột tốt đến khó tin

Mục cuối của checklist thường bị bỏ qua. Một cách kiểm tra nhanh là tính AUC của từng cột khi dùng riêng nó làm điểm dự đoán:

```python
def auc(y, s):
    """Probability that a random positive scores higher than a random negative (ties count 1/2)."""
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    first = np.cumsum(cnt) - cnt                    # rank of the first item in each tie group
    r = (first + (cnt + 1) / 2)[inv]                # average rank, 1-based
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

y = D["default"].astype(int)
print("default rate:", round(y.mean(), 3))
for c in ["age", "income", "loan_amount", "late_payments", "collection_calls"]:
    s = np.nan_to_num(D[c], nan=-1)
    print(f"{c:18} AUC {max(auc(y, s), 1 - auc(y, s)):.3f}")
```

```text
default rate: 0.164
age                AUC 0.557
income             AUC 0.606
loan_amount        AUC 0.506
late_payments      AUC 0.549
collection_calls   AUC 0.970
```

Các cột bình thường có AUC từ 0,51 đến 0,61. `collection_calls` đạt 0,970, một mình nó gần như đoán đúng nhãn. Lý do là cột này được ghi **sau** kết quả: chỉ khách đã vỡ nợ mới bị gọi đòi nợ. Lúc duyệt hồ sơ, cột này chưa tồn tại. Một feature tốt đến mức khó tin thì gần như luôn là rò rỉ (leakage). Mình loại cột này khỏi mọi mô hình bên dưới.

---

## II. Dữ liệu thiếu

### 1. Ba cơ chế: MCAR, MAR, MNAR

Bảng kiểm tra ở mục I cho thấy `income` và `credit_history_months` thiếu khá nhiều. Cách xử lý đúng phụ thuộc vào việc dữ liệu thiếu **vì sao**, nhiều hơn là thiếu bao nhiêu. Có ba cơ chế:

- **MCAR** (Missing Completely At Random): việc thiếu hoàn toàn ngẫu nhiên, như một đồng xu quyết định ô nào bị mất. Phần còn lại vẫn đại diện cho toàn bộ.
- **MAR** (Missing At Random): việc thiếu phụ thuộc vào một cột **ta có quan sát**. Ví dụ người tự kinh doanh hay bỏ trống thu nhập. Trong từng nhóm nghề nghiệp, phần còn lại vẫn đại diện, nên điều chỉnh theo cột đó là sửa được.
- **MNAR** (Missing Not At Random): việc thiếu phụ thuộc vào **chính giá trị bị thiếu**. Người thu nhập thấp ngại khai thu nhập. Không cột nào khác cứu được hoàn toàn.

![Ba histogram thu nhập minh họa MCAR, MAR và MNAR](assets/img/posts/feature-engineering/missing-mechanisms.svg "Hình 1. Cùng một cột thu nhập, mất khoảng 30% theo ba cơ chế. MCAR giữ nguyên trung vị (12,9 so với 12,8). MAR theo học vấn và MNAR theo chính thu nhập đều đẩy trung vị quan sát được lên cao hơn thật.")

Với MAR và MNAR, phần còn lại lệch về phía thu nhập cao, nên điền bằng trung vị quan sát được sẽ sai một cách có hệ thống.

Trong bộ dữ liệu của mình, thu nhập thiếu theo cả ba kiểu: 3% ngẫu nhiên, người tự kinh doanh hay ghi `N/A` (MAR), người thu nhập dưới 7 triệu hay bỏ trống (MNAR). Lịch sử tín dụng thì thiếu vì lý do cấu trúc: người chưa từng vay không có gì để ghi. Thực tế ta không biết chắc cơ chế, nhưng có thể kiểm tra gián tiếp: nếu nhóm thiếu khác rõ nhóm không thiếu ở các cột khác hoặc ở nhãn, đó không phải MCAR.

### 2. Mô hình dùng xuyên suốt và cách chia tập

Để đo tác dụng của từng kỹ thuật, mình dùng một mô hình logistic regression có L2, tự viết bằng numpy và tối ưu bằng phương pháp Newton. Dữ liệu được chia **theo thời gian**: hồ sơ năm 2025 để huấn luyện, hồ sơ nửa đầu 2026 để kiểm tra, giống cách mô hình được dùng thật. Thước đo là AUC trên tập test.

```python
train = np.array([d < date(2026, 1, 1) for d in D["app_date"]])
test = ~train
print("train:", train.sum(), "rows, default", round(y[train].mean(), 3))
print("test: ", test.sum(), "rows, default", round(y[test].mean(), 3))

def fit_logreg(X, y, lam=1.0, iters=30):
    """L2-regularized logistic regression fitted by Newton's method. X must be scaled."""
    X1 = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X1.shape[1])
    R = lam * np.eye(len(w)); R[0, 0] = 0           # do not penalize the intercept
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, X1.T @ (p - y) + R @ w)
    return w

def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))

def evaluate(Xtr, Xte, lam=1.0, n_raw=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12        # scaler fitted on train only
    if n_raw: mu[-n_raw:], sd[-n_raw:] = 0, 1       # keep the last n_raw columns as 0/1
    w = fit_logreg((Xtr - mu) / sd, y[train], lam)
    return auc(y[train], predict(w, (Xtr - mu) / sd)), auc(y[test], predict(w, (Xte - mu) / sd))
```

```text
train: 3388 rows, default 0.159
test:  1612 rows, default 0.174
```

Hàm `evaluate` chuẩn hóa từng cột bằng trung bình và độ lệch chuẩn **của tập train**, rồi áp dụng chính các con số đó cho test. Mục VII sẽ giải thích vì sao.

*Xem thêm:* AUC, chia tập theo thời gian và cross-validation, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

### 3. Điền giá trị và cột cờ thiếu

```python
inc, hist = D["income"], D["credit_history_months"]
print(f"income missing: {np.isnan(inc).mean():.1%} | history missing: {np.isnan(hist).mean():.1%}")
print("default rate, income missing vs present:",
      round(y[np.isnan(inc)].mean(), 3), round(y[~np.isnan(inc)].mean(), 3))
cc = ~np.isnan(inc) & ~np.isnan(hist) & ~np.isnan(D["age"])
print(f"complete cases: {cc.mean():.1%} of rows, default {y[cc].mean():.3f} vs {y.mean():.3f} overall")

def impute(x, add_flag, fit=None):
    med = np.nanmedian(x[train if fit is None else fit])   # learned on train only (by default)
    out = [np.where(np.isnan(x), med, x)]
    return out + [np.isnan(x).astype(float)] if add_flag else out

for flag in [False, True]:
    X = np.column_stack(impute(np.log(inc), flag) + impute(hist, flag) + impute(D["age"], False)
                        + [D["late_payments"]])
    print("with missing flags" if flag else "median only       ", "-> test AUC %.3f" % evaluate(X[train], X[test])[1])
```

```text
income missing: 13.6% | history missing: 23.4%
default rate, income missing vs present: 0.198 0.158
complete cases: 64.4% of rows, default 0.131 vs 0.164 overall
median only        -> test AUC 0.625
with missing flags -> test AUC 0.664
```

Ba điều rút ra:

1. **Bỏ dòng thiếu làm lệch dữ liệu.** Chỉ còn 64,4% số dòng, với tỷ lệ vỡ nợ 13,1% thay vì 16,4%: người bị bỏ đi chính là nhóm rủi ro hơn. Lúc triển khai, mô hình vẫn phải chấm điểm cả hồ sơ thiếu.
2. **Điền trung vị đơn thuần xóa mất thông tin.** Người chưa có lịch sử tín dụng trông y như một người bình thường.
3. **Thêm cột cờ thiếu** (missing indicator), một cột 0/1 cho biết ô đó ban đầu có trống không, để mô hình học được rằng "không có lịch sử" là tín hiệu rủi ro. AUC tăng từ 0,625 lên 0,664.

Các lựa chọn khác: **điền theo nhóm** (với MAR, trung vị thu nhập theo nghề nghiệp sát hơn trung vị chung), **điền bằng mô hình** (KNN imputer, iterative imputer), hoặc **để mô hình tự xử lý** như XGBoost và LightGBM, vốn học một hướng rẽ riêng cho giá trị thiếu ở mỗi lần chia nhánh. Dù chọn cách nào, giá trị dùng để điền phải được tính trên tập train.

---

## III. Outlier và phân phối lệch

Cột thu nhập còn một vấn đề nữa: vài giá trị rất lớn. Có hai loại giá trị cực trị. **Lỗi**, như thu nhập gõ theo nghìn đồng, cần sửa hoặc đặt thành NaN như mục I.3. **Giá trị thật nhưng hiếm**, như thu nhập 80 triệu một tháng, thì đúng, chỉ nằm ở đuôi dài. Với loại thứ hai có ba cách phổ biến:

- **Clip** (winsorize): chặn ở phân vị 1 và 99 của tập train. Giữ thứ tự, chỉ kéo đuôi vào.
- **Log**: biến tỷ lệ thành hiệu số. Từ 5 lên 10 triệu hay từ 40 lên 80 triệu đều là cùng một bước.
- **Rank**: thay giá trị bằng phân vị của nó trong tập train. Kết quả phân bố đều và miễn nhiễm với outlier.

![Histogram thu nhập trước và sau khi biến đổi](assets/img/posts/feature-engineering/skew-transforms.svg "Hình 2. Thu nhập gốc lệch phải (skew 2,0). Clip ở p1 và p99 chặn đuôi, log gần như đối xứng, rank thì phân bố đều.")

Mình thử từng phiên bản của cột thu nhập trong cùng một mô hình:

```python
inc_typo = inc.copy(); inc_typo[typo] *= 1000
lo, hi = np.nanpercentile(inc[train], [1, 99])
def rank_pct(x):                                    # percentile of each value inside the train set
    ref = np.sort(x[train & ~np.isnan(x)])
    return np.searchsorted(ref, x, side="right") / len(ref)
versions = {"raw, with typos": inc_typo, "raw": inc, "clipped 1-99%": np.clip(inc, lo, hi),
            "log": np.log(inc), "rank": np.where(np.isnan(inc), np.nan, rank_pct(inc))}
base = impute(hist, True) + impute(D["age"], False) + [D["late_payments"]]
for name, v in versions.items():
    X = np.column_stack(impute(v, True) + base)
    skew = round(np.nanmean(((v - np.nanmean(v)) / np.nanstd(v)) ** 3), 1) + 0.0
    print(f"{name:16} skew {skew:5.1f}"
          f"   test AUC {evaluate(X[train], X[test])[1]:.3f}")
```

```text
raw, with typos  skew  14.9   test AUC 0.631
raw              skew   2.0   test AUC 0.662
clipped 1-99%    skew   1.4   test AUC 0.662
log              skew   0.0   test AUC 0.664
rank             skew   0.0   test AUC 0.660
```

Kết quả này hơi khác điều nhiều người chờ đợi:

- **Lỗi nhập liệu mới là thứ gây hại.** 56 giá trị gõ nhầm đẩy độ lệch lên 14,9, độ lệch chuẩn bị thổi phồng, gần như mọi người bị ép về một giá trị, và AUC giảm từ 0,662 xuống 0,631.
- **Sau khi sửa lỗi, cả bốn cách cho AUC gần như nhau** (0,660 đến 0,664). Log nhỉnh hơn một chút vì trong công thức sinh dữ liệu, rủi ro phụ thuộc log thu nhập.

Vậy vì sao vẫn nên log hay clip? Vì mô hình tuyến tính, mạng nơ-ron và phương pháp dựa trên khoảng cách đều nhạy với đuôi dài: vài điểm cực trị có thể kéo hệ số hoặc chiếm hết khoảng cách. Mô hình cây chỉ quan tâm thứ tự, nên các phép biến đổi đơn điệu không đổi kết quả của cây. Phân vị để clip và bảng xếp hạng để tính rank phải lấy từ **tập train**.

---

## IV. Mã hóa biến phân loại

### 1. One-hot và ordinal

Mô hình chỉ hiểu số, nên biến phân loại phải được mã hóa:

- **One-hot**: mỗi mức thành một cột 0/1. Phù hợp với biến không có thứ tự như nghề nghiệp. Với mô hình tuyến tính có hệ số chặn, bỏ một mức làm mốc để tránh các cột cộng lại luôn bằng 1 (dummy variable trap).
- **Ordinal**: gán số theo thứ tự tự nhiên, như học vấn: phổ thông 0, cử nhân 1, thạc sĩ 2. Chỉ dùng khi thứ tự có ý nghĩa. Gán số cho nghề nghiệp thì mô hình sẽ hiểu "thất nghiệp" lớn hơn "làm công ăn lương".

Với `district` 299 mức, one-hot cho 298 cột (bỏ một mức làm mốc), nhiều cột chỉ có vài dòng. Đây là lúc target encoding xuất hiện.

### 2. Target encoding và vì sao nó rò rỉ

**Target encoding** thay mỗi mức bằng tỷ lệ vỡ nợ trung bình của mức đó: một cột duy nhất, mang trực tiếp thông tin rủi ro. Nhưng cách làm ngây thơ dùng **cả nhãn của chính dòng đang được mã hóa**. Với quận chỉ có 2 hồ sơ, giá trị mã hóa gần như là nhãn của chính hồ sơ đó, và mô hình học thuộc lòng.

Hai cách sửa thường dùng cùng nhau:

- **Out-of-fold**: chia train thành 5 fold. Mỗi dòng được mã hóa bằng tỷ lệ tính trên 4 fold còn lại, nên nhãn của nó không bao giờ tham gia vào giá trị của chính nó. Test được mã hóa bằng toàn bộ train.
- **Smoothing**: kéo tỷ lệ của các quận ít dữ liệu về tỷ lệ chung:

$$
\text{enc}(d) = \frac{\sum_{i \in d} y_i + m \cdot \bar{y}}{n_d + m}
$$

trong đó \(n_d\) là số hồ sơ của quận \(d\), \(\bar{y}\) là tỷ lệ vỡ nợ chung, và \(m\) (ở đây là 20) quyết định cần bao nhiêu dữ liệu để tin vào tỷ lệ riêng của quận.

```python
def one_hot(x, levels):
    return [(x == lv).astype(float) for lv in levels[1:]]     # drop the first level
EDU_ORDER = {"high_school": 0, "bachelor": 1, "master": 2}
cat = one_hot(D["employment"], ["salaried", "self_employed", "contract", "unemployed"]) \
      + [np.array([EDU_ORDER[e] for e in D["education"]], float)]
num = impute(np.log(inc), True) + base + [np.log(D["loan_amount"]), D["term"]]
dist = D["district"]
print("districts:", len(set(dist)), "| seen in train <5 times:",
      sum(np.sum(dist[train] == d) < 5 for d in set(dist)), "| only in test:", len(set(dist[test]) - set(dist[train])))

def te_naive(fit_mask):
    prior = y[fit_mask].mean()
    m = {d: y[fit_mask & (dist == d)].mean() for d in set(dist[fit_mask])}
    return np.array([m.get(d, prior) for d in dist])

def te_oof(k=5, smooth=20):
    def enc(fit_rows, apply_rows, out):
        prior = y[fit_rows].mean()
        for d in set(dist[apply_rows]):
            hit = fit_rows & (dist == d)
            out[apply_rows & (dist == d)] = (y[hit].sum() + smooth * prior) / (hit.sum() + smooth)
    out = np.zeros(len(y))
    fold = np.random.default_rng(0).integers(0, k, len(y))
    for f in range(k):                              # train rows: encoded by the other folds
        enc(train & (fold != f), train & (fold == f), out)
    enc(train, test, out)                           # test rows: encoded by the whole train set
    return out

dh = one_hot(dist, sorted(set(dist)))
for name, extra, n_raw in [("no district", [], 0), ("one-hot, standardized", dh, 0),
                           ("one-hot, kept 0/1", dh, len(dh)), ("target enc, naive", [te_naive(train)], 0),
                           ("target enc, out-of-fold", [te_oof()], 0)]:
    X = np.column_stack(num + cat + extra)
    tr, te = evaluate(X[train], X[test], lam=10.0 if extra is dh else 1.0, n_raw=n_raw)
    print(f"{name:24} train AUC {tr:.3f}   test AUC {te:.3f}")
```

```text
districts: 299 | seen in train <5 times: 130 | only in test: 8
no district              train AUC 0.744   test AUC 0.728
one-hot, standardized    train AUC 0.844   test AUC 0.670
one-hot, kept 0/1        train AUC 0.769   test AUC 0.734
target enc, naive        train AUC 0.829   test AUC 0.700
target enc, out-of-fold  train AUC 0.756   test AUC 0.733
```

![Train và test AUC của năm cách mã hóa quận](assets/img/posts/feature-engineering/target-encoding.svg "Hình 3. Target encoding ngây thơ đạt AUC train 0,829 nhưng test chỉ 0,700, còn tệ hơn không dùng quận (0,728). Bản out-of-fold có train và test gần nhau và cho test tốt nhất trong nhóm target encoding.")

Đọc kết quả:

- **Target encoding ngây thơ**: AUC train 0,829 nhưng test 0,700, **tệ hơn cả không dùng quận** (0,728). Khoảng cách lớn giữa train và test là dấu hiệu rò rỉ. Nếu chỉ nhìn train, hoặc dùng cross-validation mà mã hóa trước khi chia fold, ta sẽ tưởng feature này rất tốt.
- **Target encoding out-of-fold**: train 0,756, test 0,733. Train và test gần nhau, và quận giờ có ích thật.
- **One-hot giữ nguyên 0/1** với L2 (\(\lambda = 10\)) cho test 0,734, ngang target encoding out-of-fold. Nhưng **chuẩn hóa** các cột one-hot thì test rơi xuống 0,670. Một quận có 3 hồ sơ trong 3.388 dòng có độ lệch chuẩn khoảng 0,03, nên sau chuẩn hóa giá trị 1 thành khoảng 34. Hệ số cần để tạo cùng tác động nhỏ hơn 34 lần, và phạt L2 nhỏ hơn khoảng 1.000 lần. Quận hiếm nhất gần như không bị phạt, và mô hình học thuộc chúng.

Vậy với mô hình tuyến tính có regularization, one-hot vẫn tốt, miễn là không chuẩn hóa cột 0/1. Target encoding hữu ích hơn khi số mức lên hàng nghìn, hoặc với mô hình cây, vốn tốn rất nhiều lần chia nhánh để dùng hết hàng trăm cột one-hot. Cách khác: gộp các mức hiếm thành nhóm "khác", hoặc hashing.

---

## V. Chuẩn hóa thang đo: khi nào cần

Chuẩn hóa (standardization) đưa mỗi cột về trung bình 0, độ lệch chuẩn 1. Nó quan trọng với các mô hình mà thang đo ảnh hưởng đến kết quả:

- **Dựa trên khoảng cách** (kNN, k-means, SVM kernel RBF): cột có đơn vị lớn chiếm hết khoảng cách.
- **Có regularization** (Ridge, Lasso): mức phạt phụ thuộc độ lớn hệ số, mà độ lớn hệ số phụ thuộc đơn vị.
- **Tối ưu bằng gradient** (mạng nơ-ron): thang đo lệch nhau làm bề mặt loss méo, hội tụ chậm.
- **PCA**: cột có đơn vị lớn chiếm hướng phương sai lớn nhất.

Mô hình cây thì không cần, vì chia nhánh chỉ dựa vào thứ tự.

Để thấy tác động rõ nhất, mình dùng kNN với \(k = 25\) trên sáu cột số:

```python
def knn_scores(Xtr, ytr, Xte, k=25):
    d2 = (Xte ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * Xte @ Xtr.T
    nearest = np.argpartition(d2, k, axis=1)[:, :k]
    return ytr[nearest].mean(1)

tenure_days = np.array([(a - b).days for a, b in zip(D["app_date"], D["customer_since"])], float)
X = np.column_stack(impute(inc, False) + impute(hist, False) + impute(D["age"], False)
                    + [D["late_payments"], D["loan_amount"], tenure_days])
print("column std (train):", np.round(X[train].std(0), 1))
mu, sd = X[train].mean(0), X[train].std(0)
print("kNN raw units   test AUC %.3f" % auc(y[test], knn_scores(X[train], y[train], X[test])))
print("kNN standardized test AUC %.3f" % auc(y[test], knn_scores((X[train] - mu) / sd, y[train], (X[test] - mu) / sd)))
```

```text
column std (train): [  9.2  61.   12.7   0.8 113.1 434.7]
kNN raw units   test AUC 0.556
kNN standardized test AUC 0.628
```

Độ lệch chuẩn của các cột chênh nhau hơn 500 lần: số lần trễ hạn khoảng 0,8, thời gian là khách hàng khoảng 435 ngày. Với đơn vị gốc, khoảng cách giữa hai hồ sơ gần như chỉ là chênh lệch số ngày và số tiền vay, và AUC chỉ đạt 0,556. Sau khi chuẩn hóa, mọi cột đóng góp ngang nhau, AUC lên 0,628.

Ngoài standardization \((x - \mu)/\sigma\) còn có min-max về đoạn [0, 1], dễ bị một outlier ép mọi giá trị khác vào khoảng hẹp, và robust scaling \((x - \text{median})/\text{IQR}\), ít bị outlier ảnh hưởng. Và như mục IV cho thấy, cột one-hot 0/1 nên giữ nguyên khi dùng regularization.

*Xem thêm:* vì sao chuẩn hóa đầu vào làm gradient descent hội tụ nhanh hơn, trong bài [Từ hồi quy đến mạng nơ-ron nhiều lớp](#post-hoi-quy-den-mlp)

---

## VI. Feature từ ngày tháng, văn bản và tương tác

Bước tiếp theo là tạo feature mới từ hiểu biết về bài toán:

- **Ngày tháng**: bản thân một ngày không phải là số có ý nghĩa. Thứ có ích là **khoảng thời gian** (số ngày đã là khách hàng) và **chu kỳ** (tháng, cuối tuần).
- **Văn bản**: trước khi nghĩ đến embedding, thử feature đơn giản: từ khóa, độ dài, tỷ lệ chữ in hoa. Mình gắn cờ hồ sơ có "urgent" hoặc "asap", và tách mục đích vay bằng cách khớp từ khóa.
- **Tương tác và tỷ lệ**: mô hình tuyến tính chỉ cộng các feature, nên không tự học được rằng rủi ro đến từ **tỷ lệ** tiền trả hằng tháng trên thu nhập. Mình tạo feature payment-to-income (PTI) = khoản vay / (kỳ hạn × thu nhập). Mình thêm cả feature \(\max(\text{PTI} - 0.3, 0)\), dựa trên quy tắc kinh nghiệm của bộ phận tín dụng (trong câu chuyện giả định của bài): trả quá 30% thu nhập mỗi tháng thì bắt đầu khó khăn.

```python
app_month = np.array([d.month for d in D["app_date"]], float)
weekend = np.array([d.weekday() >= 5 for d in D["app_date"]], float)
PURPOSES = ["car", "home repair", "education", "debt consolidation", "medical", "business"]
text = D["purpose"]
is_urgent = np.array([("urgent" in t) or ("asap" in t) for t in text], float)
purpose_cat = np.array([next(p for p in PURPOSES if p in t) for t in text])   # keyword match
pti_feat = D["loan_amount"] / (D["term"] * np.where(np.isnan(inc), np.nanmedian(inc[train]), inc))
steps = [("base (sections II-IV)", num + cat + [te_oof()]),
         ("+ tenure, month, weekend", [np.log1p(tenure_days), app_month, weekend]),
         ("+ urgent flag, purpose", [is_urgent] + one_hot(purpose_cat, PURPOSES)),
         ("+ payment-to-income", [pti_feat, np.maximum(pti_feat - 0.3, 0)])]
feats = []
for name, f in steps:
    feats += f
    X = np.column_stack(feats)
    print(f"{name:26} {X.shape[1]:3} features   test AUC {evaluate(X[train], X[test])[1]:.3f}")
```

```text
base (sections II-IV)       13 features   test AUC 0.733
+ tenure, month, weekend    16 features   test AUC 0.732
+ urgent flag, purpose      22 features   test AUC 0.738
+ payment-to-income         24 features   test AUC 0.757
```

Mỗi nhóm feature được thêm dần vào mô hình:

- **Ngày tháng không giúp gì** (0,733 xuống 0,732): dữ liệu không có mùa vụ, và tác động của thời gian là khách hàng rất nhỏ. Feature không có cơ chế đằng sau chỉ thêm nhiễu.
- **Văn bản giúp một chút** (lên 0,738): cờ "urgent" mang tín hiệu thật.
- **Tỷ lệ PTI giúp nhiều nhất** (lên 0,757). Đây là kiểu feature mà kiến thức nghiệp vụ mang lại và mô hình tuyến tính không tự tìm ra.

Với dữ liệu có yếu tố thời gian, còn một câu hỏi quan trọng hơn: feature có được tính **tại thời điểm ra quyết định** không? "Tổng số lần trễ hạn" phải chỉ đếm những lần xảy ra trước ngày nộp hồ sơ. Dùng dữ liệu xảy ra sau thời điểm đó là rò rỉ, giống cột `collection_calls` ở mục I.

*Xem thêm:* dựng feature theo thời điểm (point-in-time) bằng SQL và cái giá của việc dùng dữ liệu tương lai, trong bài [SQL cho Data Science](#post-sql-data-science)

---

## VII. Quy tắc vàng: mọi phép biến đổi chỉ fit trên train

Mọi phép biến đổi ở trên đều học vài con số từ dữ liệu: trung vị, độ lệch chuẩn, phân vị, tỷ lệ vỡ nợ từng quận. Quy tắc là: **học các con số đó trên tập train, rồi áp dụng nguyên cho validation và test**. Test đóng vai dữ liệu tương lai, nên không được góp phần vào con số nào.

![Sơ đồ fit phép biến đổi trên toàn bộ dữ liệu và chỉ trên train](assets/img/posts/feature-engineering/pipeline.svg "Hình 4. Trên: fit trên toàn bộ dữ liệu rồi mới chia, nên tập test đã ảnh hưởng đến feature dùng để huấn luyện. Dưới: chia trước, fit trên train, áp dụng các tham số đã cố định cho test.")

Rò rỉ lớn đến đâu? Mình đo trực tiếp:

```python
def test_auc(X, fit_rows):
    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0)        # scaler fitted on fit_rows
    w = fit_logreg((X[train] - mu) / sd, y[train])          # the model itself only sees train
    return auc(y[test], predict(w, (X[test] - mu) / sd))

everything = np.ones(len(y), bool)
print("median income, train vs all rows:", np.nanmedian(inc[train]), np.nanmedian(inc))
def features(fit, te):
    return np.column_stack(impute(np.log(inc), True, fit) + impute(hist, True, fit)
                           + impute(D["age"], False, fit) + [D["late_payments"]] + cat
                           + [np.log(D["loan_amount"]), D["term"], te, pti_feat])
print("imputer + scaler fit on train     test AUC %.4f" % test_auc(features(train, te_oof()), train))
print("imputer + scaler fit on all rows  test AUC %.4f" % test_auc(features(everything, te_oof()), everything))
print("target encoding fit on all rows   test AUC %.4f" % test_auc(features(train, te_naive(everything)), train))
```

```text
median income, train vs all rows: 13.2 13.2
imputer + scaler fit on train     test AUC 0.7503
imputer + scaler fit on all rows  test AUC 0.7503
target encoding fit on all rows   test AUC 0.8008
```

- **Imputer và scaler fit trên toàn bộ dữ liệu**: AUC test giống hệt đến 4 chữ số thập phân. Trung vị thu nhập trên train và trên toàn bộ dữ liệu đều là 13,2 triệu. Với vài nghìn dòng và thống kê không dùng nhãn, rò rỉ này gần như bằng 0.
- **Target encoding fit trên toàn bộ dữ liệu**: AUC test nhảy từ 0,750 lên 0,801. Tỷ lệ vỡ nợ của mỗi quận giờ chứa chính nhãn của các hồ sơ test.

Vậy vì sao vẫn tuân thủ quy tắc với scaler? Vì với tập nhỏ hoặc dữ liệu thay đổi theo thời gian, thống kê của test có thể khác train đáng kể. Vì thói quen fit trên toàn bộ dữ liệu sẽ lan sang target encoding và chọn feature. Và vì quy tắc này mô phỏng đúng lúc triển khai: hồ sơ mới đến thì ta chỉ có các con số học từ quá khứ.

Mức độ rò rỉ tăng theo lượng thông tin về **nhãn** mà phép biến đổi nhìn thấy. Thống kê không dùng nhãn (trung vị, độ lệch chuẩn) rò rỉ ít. Phép biến đổi dùng nhãn (target encoding, chọn feature theo tương quan với nhãn) rò rỉ nhiều.

Trong thực tế, cách đơn giản nhất để không phạm lỗi là gói toàn bộ tiền xử lý và mô hình vào một **pipeline**, để cross-validation tự fit lại mọi bước trong từng fold. Đoạn dưới đây là minh họa bằng scikit-learn, **không chạy trong bài** vì môi trường của mình không có sklearn:

```python
# scikit-learn illustration (not run here)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
prep = ColumnTransformer([
    ("num", numeric, ["income_log", "credit_history_months", "age", "late_payments", "pti"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["employment"]),
    ("district", TargetEncoder(smooth=20.0), ["district"]),   # cross-fitted inside fit_transform
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(C=1.0))])
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
```

Mỗi lần `cross_val_score` gọi `fit` trên 4 fold, mọi bước, kể cả trung vị, độ lệch chuẩn và bảng mã hóa quận, được học lại chỉ từ 4 fold đó.

---

## VIII. Chọn feature

Thêm feature không phải lúc nào cũng tốt, như feature ngày tháng ở mục VI. Chọn feature giúp mô hình đơn giản, nhanh và dễ giải thích hơn. Ba nhóm phương pháp:

- **Filter**: đánh giá từng cột độc lập với mô hình. Loại cột gần như hằng số, thiếu quá nhiều, hoặc trùng với cột khác; giữ các cột tương quan mạnh nhất với nhãn. Nhanh, nhưng bỏ qua tương tác.
- **Wrapper**: thử các tập feature với chính mô hình, như forward selection hay recursive feature elimination. Chính xác hơn nhưng tốn kém, và dễ overfit tập validation.
- **Embedded**: để mô hình tự chọn trong lúc huấn luyện. L1 (Lasso) đẩy hệ số của cột vô ích về đúng 0. Mô hình cây cho feature importance.

Sau khi huấn luyện, **permutation importance** cho một cách đo trực quan: xáo trộn một cột trên tập validation và xem hiệu năng giảm bao nhiêu.

*Xem thêm:* permutation importance, SHAP và vì sao importance mặc định của cây dễ gây hiểu lầm, trong bài [Từ một cây quyết định đến cả khu rừng: Decision Tree, Ensemble và SHAP](#post-ensemble-shap)

Cái bẫy lớn nhất ở đây là **chọn feature trên toàn bộ dữ liệu rồi mới cross-validation**. Mình dựng một ví dụ cực đoan: 200 dòng, 1.000 cột hoàn toàn ngẫu nhiên, nhãn cũng ngẫu nhiên. Không có tín hiệu nào cả, nên AUC trung thực phải quanh 0,5.

```python
r = np.random.default_rng(1)
Xn = r.normal(size=(200, 1000))                     # 1000 columns of pure noise
yn = r.integers(0, 2, 200)                          # labels unrelated to X
folds = np.arange(200) % 5

def top_k(X, y, k):
    Xc, yc = X - X.mean(0), y - y.mean()
    corr = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()))
    return np.argsort(corr)[-k:]

def cv_auc(k, select_inside):
    scores = np.zeros(200)
    cols_all = top_k(Xn, yn, k)                     # leaky: looks at every label once
    for f in range(5):
        tr, va = folds != f, folds == f
        cols = top_k(Xn[tr], yn[tr], k) if select_inside else cols_all
        mu, sd = Xn[tr][:, cols].mean(0), Xn[tr][:, cols].std(0)
        w = fit_logreg((Xn[tr][:, cols] - mu) / sd, yn[tr], lam=1.0)
        scores[va] = predict(w, (Xn[va][:, cols] - mu) / sd)
    return auc(yn, scores)

for k in [5, 10, 20, 50]:
    print(f"k={k:3}  select on all data: CV AUC {cv_auc(k, False):.3f}   select inside folds: {cv_auc(k, True):.3f}")
```

```text
k=  5  select on all data: CV AUC 0.729   select inside folds: 0.525
k= 10  select on all data: CV AUC 0.802   select inside folds: 0.568
k= 20  select on all data: CV AUC 0.847   select inside folds: 0.522
k= 50  select on all data: CV AUC 0.899   select inside folds: 0.497
```

![CV AUC trên dữ liệu nhiễu theo số cột được giữ](assets/img/posts/feature-engineering/selection-leak.svg "Hình 5. Trên dữ liệu thuần nhiễu, chọn cột trên toàn bộ dữ liệu cho CV AUC từ 0,63 đến 0,95. Chọn cột bên trong từng fold thì AUC quanh 0,5, đúng như phải thế.")

Chọn 50 cột "tốt nhất" trên toàn bộ dữ liệu cho CV AUC 0,899 trên dữ liệu không có chút tín hiệu nào. Với 1.000 cột ngẫu nhiên, luôn có vài chục cột tình cờ tương quan với nhãn **trong mẫu này**. Khi chọn chúng bằng toàn bộ nhãn, các fold validation đã tham gia vào việc chọn, nên không còn là dữ liệu chưa thấy. Chọn lại bên trong từng fold thì AUC về quanh 0,5. Với dữ liệu ít dòng nhiều cột như gen hay văn bản, lỗi này có thể biến một mô hình vô dụng thành một kết quả "đột phá".

---

## IX. Câu hỏi phỏng vấn và tóm tắt

### 1. Câu hỏi phỏng vấn thường gặp

1. **Bạn làm gì đầu tiên với một bộ dữ liệu mới?** Gợi ý: đi theo checklist ở mục I, đặc biệt là thiếu dữ liệu ngụy trang và thời điểm biết được của từng cột.
2. **Phân biệt MCAR, MAR và MNAR.** Gợi ý: thiếu ngẫu nhiên; thiếu phụ thuộc cột quan sát được; thiếu phụ thuộc chính giá trị bị thiếu. Chỉ MCAR mới làm việc bỏ dòng không gây lệch.
3. **Điền trung vị có vấn đề gì?** Gợi ý: làm giảm phương sai, xóa thông tin "đã từng thiếu". Thêm cột cờ thiếu, điền theo nhóm, và tính trung vị trên train.
4. **Một feature có AUC 0,97 một mình. Bạn nghĩ gì?** Gợi ý: nghi rò rỉ trước. Kiểm tra feature được ghi khi nào so với nhãn.
5. **Target encoding rò rỉ thế nào và sửa ra sao?** Gợi ý: giá trị mã hóa chứa nhãn của chính dòng đó, nặng nhất ở mức hiếm. Dùng out-of-fold và smoothing.
6. **Mô hình nào cần chuẩn hóa?** Gợi ý: mô hình dựa trên khoảng cách, có regularization, tối ưu bằng gradient, PCA. Cây thì không. Đừng chuẩn hóa cột one-hot khi dùng L2.
7. **Fit scaler trên toàn bộ dữ liệu có sao không?** Gợi ý: với scaler, rò rỉ thường nhỏ; với phép biến đổi dùng nhãn thì lớn. Dù sao cũng fit trên train, và dùng pipeline để cross-validation fit lại trong từng fold.
8. **Chọn feature trước hay sau khi chia fold?** Gợi ý: bên trong từng fold. Chọn trên toàn bộ dữ liệu có thể cho AUC 0,9 trên dữ liệu thuần nhiễu.

### 2. Tóm tắt

| Bước | Làm gì | Lỗi thường gặp |
| --- | --- | --- |
| Kiểm tra | Checklist: kiểu, thiếu, miền giá trị, trùng, thời điểm | Bỏ qua `-1`, `N/A`, cột ghi sau kết quả |
| Làm sạch | Ép kiểu, chuẩn hóa chuỗi, bỏ trùng trước khi chia | Bản sao rơi vào cả train và test |
| Dữ liệu thiếu | Điền trên train, thêm cột cờ thiếu | Bỏ dòng thiếu khi thiếu không ngẫu nhiên |
| Outlier, lệch | Sửa lỗi; clip, log hoặc rank cho giá trị thật | Coi lỗi nhập liệu là outlier thật |
| Phân loại | One-hot, ordinal, target encoding out-of-fold | Target encoding ngây thơ; chuẩn hóa cột one-hot |
| Chuẩn hóa | Cho kNN, mô hình có phạt, gradient, PCA | Fit scaler trên toàn bộ dữ liệu |
| Tạo feature | Khoảng thời gian, từ khóa, tỷ lệ theo nghiệp vụ | Dùng dữ liệu sau thời điểm quyết định |
| Chọn feature | Filter, wrapper, embedded, permutation importance | Chọn trên toàn bộ dữ liệu rồi mới CV |

Với từng cột, hãy hỏi hai câu: giá trị này có đúng không, và nó có sẵn tại thời điểm dự đoán không. Trong bài này, phần cải thiện lớn nhất đến từ một cột cờ thiếu, một cách mã hóa quận đúng và một tỷ lệ mà ai làm tín dụng cũng biết, với cùng một mô hình logistic từ đầu đến cuối.

<!-- EN -->

## I. Real data is never clean

In a Data Science intern interview, "what would you do with this data?" often comes before any question about models. The reason is simple: most of a project's time goes into cleaning and building features, and so do most of its serious mistakes. A good model on dirty data still gives wrong answers, only it gives them confidently.

This post walks through that whole stage on **one** dataset: profiling the data, handling missing values and outliers, encoding categoricals, scaling, building new features and selecting them, along with the places where the label tends to leak. Every technique comes with a measured number, so you can answer interview questions with evidence rather than slogans.

### 1. The loan dataset used throughout

I generated 5,000 consumer loan applications with numpy. Each one has an age, monthly income (million VND), employment type, education, loan amount, term, credit history, district, a free-text loan purpose, and the label `default` (whether the borrower defaulted). The default probability comes from a formula I know in advance, so we can check which techniques actually help the model.

Then I deliberately made the data dirty, like a CSV stitched together from several systems: several kinds of missing values, sentinel values, unit errors, mixed letter case, two date formats, resubmitted applications, and a `collection_calls` column (calls from the collections team) that only exists **after** a borrower has defaulted.

```python
import csv, io
import numpy as np
from datetime import date, timedelta

rng = np.random.default_rng(2026)
n = 5000
emp = rng.choice(["salaried", "self_employed", "contract", "unemployed"], n, p=[0.55, 0.25, 0.15, 0.05])
edu = rng.choice(["high_school", "bachelor", "master"], n, p=[0.40, 0.45, 0.15])
age = rng.integers(21, 66, n)
income = np.round(np.exp(2.3 + 0.3 * (edu == "bachelor") + 0.6 * (edu == "master")
                         + 0.01 * (age - 40) - 0.4 * (emp == "unemployed") + rng.normal(0, 0.55, n)), 1)
term = rng.choice([12, 24, 36], n)
loan = np.round(np.exp(rng.normal(np.log(income * 6), 0.6)), 1)
no_hist = rng.random(n) < np.clip(0.45 - 0.01 * (age - 21), 0.05, 0.45)   # young people: thin file
history = rng.integers(3, 240, n)
late = rng.poisson(0.6, n)
app_day = rng.integers(0, 546, n)                                       # 2025-01-01 .. 2026-06-30
tenure = rng.integers(0, 1500, n)                                       # days as a customer
dist_w = 1 / np.arange(1, 301) ** 0.9                                   # 300 districts, a few big ones
district = rng.choice(300, n, p=dist_w / dist_w.sum())
dist_eff = rng.normal(0, 0.5, 300)
purpose = rng.choice(["car", "home repair", "education", "debt consolidation", "medical", "business"], n)
urgent = rng.random(n) < 0.12
pti = loan / (term * income)                                            # payment-to-income
logit = (-2.4 - 1.2 * (np.log(income) - 2.6) + 3.0 * np.maximum(pti - 0.3, 0)
         + 0.7 * no_hist - 0.003 * history * ~no_hist + 0.3 * late + dist_eff[district]
         + 0.6 * urgent + 0.5 * (emp == "unemployed") + 0.3 * (emp == "contract") - 0.0004 * tenure)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

# --- make it messy, the way a CSV export from three systems looks ---
def fmt_date(d, alt):
    return d.strftime("%d/%m/%Y") if alt else d.isoformat()

rows = []
for i in range(n):
    d = date(2025, 1, 1) + timedelta(days=int(app_day[i]))
    inc = str(income[i])
    if rng.random() < 0.03: inc = ""                                     # MCAR
    elif emp[i] == "self_employed" and rng.random() < 0.25: inc = "N/A"  # MAR
    elif income[i] < 7 and rng.random() < 0.30: inc = ""                 # MNAR
    elif rng.random() < 0.01: inc = str(income[i] * 1000)                # typed in thousands
    e = emp[i]
    if rng.random() < 0.1: e = rng.choice([e.upper(), e.title(), e + " "])
    text = purpose[i] if rng.random() < 0.5 else rng.choice(["need money for ", "loan for "]) + purpose[i]
    if urgent[i]: text = rng.choice(["URGENT ", "urgent!! ", "asap "]) + text
    rows.append({
        "app_id": f"A{i:05d}", "app_date": fmt_date(d, rng.random() < 0.08),
        "customer_since": (d - timedelta(days=int(tenure[i]))).isoformat(),
        "age": "-1" if rng.random() < 0.03 else str(age[i]), "income": inc,
        "employment": e, "education": edu[i], "loan_amount": str(loan[i]), "term": str(term[i]),
        "credit_history_months": "" if no_hist[i] else str(history[i]),
        "late_payments": str(late[i]), "district": f"D{district[i]:03d}", "purpose": text,
        "collection_calls": str(rng.poisson(3.0 if y[i] else 0.05)), "default": str(y[i])})
rows += [rows[j] for j in rng.choice(n, 150, replace=False)]            # resubmitted forms

buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
buf.seek(0)
raw = list(csv.DictReader(buf))                                         # every value is a string
print(len(raw), "rows,", len(raw[0]), "columns")
print(raw[0])
```

```text
5150 rows, 15 columns
{'app_id': 'A00000', 'app_date': '2025-03-21', 'customer_since': '2025-01-17', 'age': '58', 'income': '21.7', 'employment': 'salaried', 'education': 'master', 'loan_amount': '70.1', 'term': '12', 'credit_history_months': '165', 'late_payments': '1', 'district': 'D001', 'purpose': 'home repair', 'collection_calls': '0', 'default': '0'}
```

Every value read from a CSV is a string. That is the first problem: `"21.7"` is not a number yet.

### 2. Inspect first, fix later

Before writing any processing code, I run a profiling pass. For each column: how many blanks, how many "fake blanks" such as `N/A` or `-1`, how many distinct values, and one example.

```python
cols = list(raw[0])
print(f"{'column':22} {'blank':>6} {'N/A':>5} {'-1':>5} {'unique':>7}  example")
for c in cols:
    v = [r[c] for r in raw]
    print(f"{c:22} {v.count(''):6} {v.count('N/A'):5} {v.count('-1'):5} {len(set(v)):7}  {v[7]!r}")
print("duplicate rows:", len(raw) - len({tuple(r.values()) for r in raw}))
print("employment values:", sorted({r["employment"] for r in raw}))
print("date formats:", sum("/" in r["app_date"] for r in raw), "rows use dd/mm/yyyy")
```

```text
column                  blank   N/A    -1  unique  example
app_id                      0     0     0    5000  'A00007'
app_date                    0     0     0     841  '31/12/2025'
customer_since              0     0     0    1688  '2024-12-03'
age                         0     0   165      46  '52'
income                    366   326     0     515  '5.4'
employment                  0     0     0      16  'salaried'
education                   0     0     0       3  'high_school'
loan_amount                 0     0     0    2142  '31.5'
term                        0     0     0       3  '36'
credit_history_months    1204     0     0     238  ''
late_payments               0     0     0       6  '1'
district                    0     0     0     299  'D029'
purpose                     0     0     0      72  'asap need money for education'
collection_calls            0     0     0      10  '6'
default                     0     0     0       2  '1'
duplicate rows: 150
employment values: ['CONTRACT', 'Contract', 'SALARIED', 'SELF_EMPLOYED', 'Salaried', 'Self_Employed', 'UNEMPLOYED', 'Unemployed', 'contract', 'contract ', 'salaried', 'salaried ', 'self_employed', 'self_employed ', 'unemployed', 'unemployed ']
date formats: 435 rows use dd/mm/yyyy
```

This table already tells most of the story:

- `income` has 366 blanks and 326 `N/A` values: two ways of recording "missing" usually come from two different sources.
- `age` has 165 values of `-1`. If nobody notices, `-1` enters the model as a real age.
- `credit_history_months` is blank in 1,204 rows: people who have never borrowed, so "blank" carries information.
- `employment` has 16 spellings for 4 groups. `district` has 299 levels (high cardinality). `purpose` is free text.
- 150 rows are exact duplicates, and 435 dates use the `dd/mm/yyyy` format.

The checklist I use for every new dataset:

1. **What is one row?** Which key must be unique?
2. **Data types**: number, date, category or text.
3. **Missing values**, including disguised ones: `""`, `N/A`, `-1`, `999`, `1900-01-01`.
4. **Value ranges**: min, max, percentiles. A negative age is a data-entry error.
5. **Number of levels** of each categorical and the different spellings of the same level.
6. **Duplicates**: whole-row duplicates and duplicate keys.
7. **Label rate**, and how the label changes over time.
8. **When each column becomes known**: is this value available at decision time?

### 3. Cleaning: types, sentinels, duplicates

```python
from datetime import datetime

def to_float(s):
    return float(s) if s not in ("", "N/A") else np.nan

def to_date(s):
    return datetime.strptime(s, "%d/%m/%Y").date() if "/" in s else date.fromisoformat(s)

seen, clean = set(), []
for r in raw:                                       # 1. drop exact duplicates, keep first
    key = tuple(r.values())
    if key not in seen:
        seen.add(key); clean.append(r)

col = lambda c, f=to_float: np.array([f(r[c]) for r in clean])
D = {"app_date": col("app_date", to_date), "customer_since": col("customer_since", to_date)}
for c in ["age", "income", "loan_amount", "term", "credit_history_months", "late_payments",
          "collection_calls", "default"]:
    D[c] = col(c)
D["age"][D["age"] < 0] = np.nan                     # 2. sentinel -1 means missing
typo = D["income"] > 1000                           # 3. income typed in thousands
D["income"][typo] /= 1000
for c in ["employment", "education", "district", "purpose"]:
    D[c] = col(c, lambda s: s.strip().lower())      # 4. one spelling per category
print("rows after dedup:", len(clean), "| income typos fixed:", typo.sum())
print("employment:", sorted(set(D["employment"].tolist())))
```

```text
rows after dedup: 5000 | income typos fixed: 56
employment: ['contract', 'salaried', 'self_employed', 'unemployed']
```

Four decisions, each with a reason:

- **Drop duplicates before splitting.** If an application and its copy land in both train and test, the model is tested on data it has already learned.
- **`-1` becomes NaN**, so the sentinel does not enter the model as a real age.
- **Fix the unit error.** An income above 1,000 million VND a month was almost certainly typed in thousands, so I divide it by 1,000. If the cause is unclear, setting it to NaN is safer.
- **Normalize strings**: strip spaces, lowercase. 16 spellings become 4 groups.

### 4. A column that is too good to be true

The last checklist item is often skipped. A quick check is the AUC of each column used on its own as a score:

```python
def auc(y, s):
    """Probability that a random positive scores higher than a random negative (ties count 1/2)."""
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    first = np.cumsum(cnt) - cnt                    # rank of the first item in each tie group
    r = (first + (cnt + 1) / 2)[inv]                # average rank, 1-based
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

y = D["default"].astype(int)
print("default rate:", round(y.mean(), 3))
for c in ["age", "income", "loan_amount", "late_payments", "collection_calls"]:
    s = np.nan_to_num(D[c], nan=-1)
    print(f"{c:18} AUC {max(auc(y, s), 1 - auc(y, s)):.3f}")
```

```text
default rate: 0.164
age                AUC 0.557
income             AUC 0.606
loan_amount        AUC 0.506
late_payments      AUC 0.549
collection_calls   AUC 0.970
```

The normal columns have AUCs between 0.51 and 0.61. `collection_calls` reaches 0.970 and almost predicts the label by itself. The reason is that this column is recorded **after** the outcome: only borrowers who defaulted get collection calls. When an application is reviewed, this column does not exist yet. A feature that is too good to be true is almost always leakage. I drop it from every model below.

---

## II. Missing data

### 1. Three mechanisms: MCAR, MAR, MNAR

The profiling table in Section I shows a lot of gaps in `income` and `credit_history_months`. The right way to handle them depends more on **why** the data is missing than on how much is missing. There are three mechanisms:

- **MCAR** (Missing Completely At Random): missingness is pure chance, as if a coin decided which cells to lose. The rest still represents the whole.
- **MAR** (Missing At Random): missingness depends on a column **we observe**. For example, self-employed applicants often leave income blank. Within each employment group the rest is still representative, so adjusting for that column fixes the problem.
- **MNAR** (Missing Not At Random): missingness depends on **the missing value itself**. Low earners are reluctant to state their income. No other column fully saves you.

![Three income histograms illustrating MCAR, MAR and MNAR](assets/img/posts/feature-engineering/missing-mechanisms.svg "Figure 1. The same income column loses about 30% under three mechanisms. MCAR keeps the median (12.9 vs 12.8). MAR driven by education and MNAR driven by income itself both push the observed median above the true one.")

Under MAR and MNAR, the values that survive lean toward higher incomes, so filling in with the observed median is systematically wrong.

In my dataset, income is missing in all three ways: 3% at random, self-employed applicants often writing `N/A` (MAR), and people earning under 7 million often leaving it blank (MNAR). Credit history is missing for a structural reason: people who have never borrowed have nothing to record. In practice we never know the mechanism for sure, but we can check indirectly: if the missing group differs clearly from the rest on other columns or on the label, it is not MCAR.

### 2. The model used throughout, and the split

To measure each technique, I use an L2-regularized logistic regression written in numpy and fitted with Newton's method. The data is split **by time**: 2025 applications for training, the first half of 2026 for testing, the way the model would be used for real. The metric is test AUC.

```python
train = np.array([d < date(2026, 1, 1) for d in D["app_date"]])
test = ~train
print("train:", train.sum(), "rows, default", round(y[train].mean(), 3))
print("test: ", test.sum(), "rows, default", round(y[test].mean(), 3))

def fit_logreg(X, y, lam=1.0, iters=30):
    """L2-regularized logistic regression fitted by Newton's method. X must be scaled."""
    X1 = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X1.shape[1])
    R = lam * np.eye(len(w)); R[0, 0] = 0           # do not penalize the intercept
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + R
        w -= np.linalg.solve(H, X1.T @ (p - y) + R @ w)
    return w

def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))

def evaluate(Xtr, Xte, lam=1.0, n_raw=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12        # scaler fitted on train only
    if n_raw: mu[-n_raw:], sd[-n_raw:] = 0, 1       # keep the last n_raw columns as 0/1
    w = fit_logreg((Xtr - mu) / sd, y[train], lam)
    return auc(y[train], predict(w, (Xtr - mu) / sd)), auc(y[test], predict(w, (Xte - mu) / sd))
```

```text
train: 3388 rows, default 0.159
test:  1612 rows, default 0.174
```

The `evaluate` function scales each column with the mean and standard deviation **of the training set**, then applies those same numbers to the test set. Section VII explains why.

*See also:* AUC, time-based splits and cross-validation, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

### 3. Imputation and missing-indicator columns

```python
inc, hist = D["income"], D["credit_history_months"]
print(f"income missing: {np.isnan(inc).mean():.1%} | history missing: {np.isnan(hist).mean():.1%}")
print("default rate, income missing vs present:",
      round(y[np.isnan(inc)].mean(), 3), round(y[~np.isnan(inc)].mean(), 3))
cc = ~np.isnan(inc) & ~np.isnan(hist) & ~np.isnan(D["age"])
print(f"complete cases: {cc.mean():.1%} of rows, default {y[cc].mean():.3f} vs {y.mean():.3f} overall")

def impute(x, add_flag, fit=None):
    med = np.nanmedian(x[train if fit is None else fit])   # learned on train only (by default)
    out = [np.where(np.isnan(x), med, x)]
    return out + [np.isnan(x).astype(float)] if add_flag else out

for flag in [False, True]:
    X = np.column_stack(impute(np.log(inc), flag) + impute(hist, flag) + impute(D["age"], False)
                        + [D["late_payments"]])
    print("with missing flags" if flag else "median only       ", "-> test AUC %.3f" % evaluate(X[train], X[test])[1])
```

```text
income missing: 13.6% | history missing: 23.4%
default rate, income missing vs present: 0.198 0.158
complete cases: 64.4% of rows, default 0.131 vs 0.164 overall
median only        -> test AUC 0.625
with missing flags -> test AUC 0.664
```

Three takeaways:

1. **Dropping incomplete rows biases the data.** Only 64.4% of rows remain, with a default rate of 13.1% instead of 16.4%: the people dropped are exactly the riskier group. At deployment the model still has to score incomplete applications.
2. **Plain median imputation erases information.** Someone with no credit history looks exactly like an average applicant.
3. **Adding a missing indicator**, a 0/1 column that says whether the cell was originally blank, lets the model learn that "no history" is a risk signal. AUC rises from 0.625 to 0.664.

Other options: **group-wise imputation** (under MAR, the median income per employment type is closer than the overall median), **model-based imputation** (KNN imputer, iterative imputer), or **letting the model handle it**, as XGBoost and LightGBM do by learning a default branch for missing values at each split. Whichever you choose, the fill values must be computed on the training set.

---

## III. Outliers and skew

The income column has one more problem: a few very large values. There are two kinds of extreme values. **Errors**, such as income typed in thousands, need fixing or setting to NaN as in Section I.3. **Real but rare values**, such as an income of 80 million a month, are correct; they just sit in the long tail. For the second kind there are three common approaches:

- **Clip** (winsorize): cap at the 1st and 99th percentiles of the training set. The order is kept; only the tail is pulled in.
- **Log**: turns ratios into differences. Going from 5 to 10 million or from 40 to 80 million is the same step.
- **Rank**: replace each value with its percentile in the training set. The result is uniform and immune to outliers.

![Income histograms before and after transformation](assets/img/posts/feature-engineering/skew-transforms.svg "Figure 2. Raw income is right-skewed (skew 2.0). Clipping at p1 and p99 caps the tail, log is nearly symmetric, and rank is uniform.")

I tried each version of the income column in the same model:

```python
inc_typo = inc.copy(); inc_typo[typo] *= 1000
lo, hi = np.nanpercentile(inc[train], [1, 99])
def rank_pct(x):                                    # percentile of each value inside the train set
    ref = np.sort(x[train & ~np.isnan(x)])
    return np.searchsorted(ref, x, side="right") / len(ref)
versions = {"raw, with typos": inc_typo, "raw": inc, "clipped 1-99%": np.clip(inc, lo, hi),
            "log": np.log(inc), "rank": np.where(np.isnan(inc), np.nan, rank_pct(inc))}
base = impute(hist, True) + impute(D["age"], False) + [D["late_payments"]]
for name, v in versions.items():
    X = np.column_stack(impute(v, True) + base)
    skew = round(np.nanmean(((v - np.nanmean(v)) / np.nanstd(v)) ** 3), 1) + 0.0
    print(f"{name:16} skew {skew:5.1f}"
          f"   test AUC {evaluate(X[train], X[test])[1]:.3f}")
```

```text
raw, with typos  skew  14.9   test AUC 0.631
raw              skew   2.0   test AUC 0.662
clipped 1-99%    skew   1.4   test AUC 0.662
log              skew   0.0   test AUC 0.664
rank             skew   0.0   test AUC 0.660
```

The result is a little different from what many people expect:

- **The data-entry errors are what hurt.** 56 mistyped values push the skew to 14.9, inflate the standard deviation, squeeze almost everyone onto one value, and AUC drops from 0.662 to 0.631.
- **After fixing the errors, all four versions give nearly the same AUC** (0.660 to 0.664). Log is slightly ahead because, in the generating formula, risk depends on log income.

So why still use log or clipping? Linear models, neural networks and distance-based methods are all sensitive to long tails: a few extreme points can drag coefficients or dominate distances. Tree models only care about order, so monotonic transforms do not change a tree's result. The clip percentiles and the ranking table must come from the **training set**.

---

## IV. Encoding categoricals

### 1. One-hot and ordinal

Models only understand numbers, so categoricals must be encoded:

- **One-hot**: each level becomes a 0/1 column. Suited to unordered variables such as employment type. In a linear model with an intercept, drop one level as the baseline so the columns do not always sum to 1 (the dummy variable trap).
- **Ordinal**: assign numbers in a natural order, as with education: high school 0, bachelor 1, master 2. Use it only when the order means something. Numbering employment types would tell the model that "unemployed" is greater than "salaried".

With 299 levels, one-hot turns `district` into 298 columns (one level dropped as the baseline), many of them with only a few rows. This is where target encoding comes in.

### 2. Target encoding and why it leaks

**Target encoding** replaces each level with the average default rate of that level: one column that carries risk information directly. But the naive version uses **the label of the very row being encoded**. For a district with only 2 applications, the encoded value is almost that application's own label, and the model memorizes it.

Two fixes, usually used together:

- **Out-of-fold**: split train into 5 folds. Each row is encoded with the rate computed on the other 4 folds, so its own label never enters its own value. Test rows are encoded with the whole training set.
- **Smoothing**: pull the rates of small districts toward the overall rate:

$$
\text{enc}(d) = \frac{\sum_{i \in d} y_i + m \cdot \bar{y}}{n_d + m}
$$

where \(n_d\) is the number of applications in district \(d\), \(\bar{y}\) is the overall default rate, and \(m\) (20 here) sets how much data a district needs before we trust its own rate.

```python
def one_hot(x, levels):
    return [(x == lv).astype(float) for lv in levels[1:]]     # drop the first level
EDU_ORDER = {"high_school": 0, "bachelor": 1, "master": 2}
cat = one_hot(D["employment"], ["salaried", "self_employed", "contract", "unemployed"]) \
      + [np.array([EDU_ORDER[e] for e in D["education"]], float)]
num = impute(np.log(inc), True) + base + [np.log(D["loan_amount"]), D["term"]]
dist = D["district"]
print("districts:", len(set(dist)), "| seen in train <5 times:",
      sum(np.sum(dist[train] == d) < 5 for d in set(dist)), "| only in test:", len(set(dist[test]) - set(dist[train])))

def te_naive(fit_mask):
    prior = y[fit_mask].mean()
    m = {d: y[fit_mask & (dist == d)].mean() for d in set(dist[fit_mask])}
    return np.array([m.get(d, prior) for d in dist])

def te_oof(k=5, smooth=20):
    def enc(fit_rows, apply_rows, out):
        prior = y[fit_rows].mean()
        for d in set(dist[apply_rows]):
            hit = fit_rows & (dist == d)
            out[apply_rows & (dist == d)] = (y[hit].sum() + smooth * prior) / (hit.sum() + smooth)
    out = np.zeros(len(y))
    fold = np.random.default_rng(0).integers(0, k, len(y))
    for f in range(k):                              # train rows: encoded by the other folds
        enc(train & (fold != f), train & (fold == f), out)
    enc(train, test, out)                           # test rows: encoded by the whole train set
    return out

dh = one_hot(dist, sorted(set(dist)))
for name, extra, n_raw in [("no district", [], 0), ("one-hot, standardized", dh, 0),
                           ("one-hot, kept 0/1", dh, len(dh)), ("target enc, naive", [te_naive(train)], 0),
                           ("target enc, out-of-fold", [te_oof()], 0)]:
    X = np.column_stack(num + cat + extra)
    tr, te = evaluate(X[train], X[test], lam=10.0 if extra is dh else 1.0, n_raw=n_raw)
    print(f"{name:24} train AUC {tr:.3f}   test AUC {te:.3f}")
```

```text
districts: 299 | seen in train <5 times: 130 | only in test: 8
no district              train AUC 0.744   test AUC 0.728
one-hot, standardized    train AUC 0.844   test AUC 0.670
one-hot, kept 0/1        train AUC 0.769   test AUC 0.734
target enc, naive        train AUC 0.829   test AUC 0.700
target enc, out-of-fold  train AUC 0.756   test AUC 0.733
```

![Train and test AUC for five ways to encode the district](assets/img/posts/feature-engineering/target-encoding.svg "Figure 3. Naive target encoding reaches a train AUC of 0.829 but only 0.700 on test, worse than leaving the district out (0.728). The out-of-fold version keeps train and test close and gives the best test AUC among the target encodings.")

Reading the results:

- **Naive target encoding**: train AUC 0.829 but test 0.700, **worse than not using the district at all** (0.728). A large gap between train and test is the sign of leakage. If you only look at train, or run cross-validation after encoding the whole set, you would think this feature is excellent.
- **Out-of-fold target encoding**: train 0.756, test 0.733. Train and test are close, and the district now genuinely helps.
- **One-hot kept as 0/1** with L2 (\(\lambda = 10\)) gives test 0.734, on par with out-of-fold target encoding. But **standardizing** the one-hot columns drops test to 0.670. A district with 3 applications out of 3,388 rows has a standard deviation of about 0.03, so after standardization its 1 becomes about 34. The coefficient needed for the same effect is 34 times smaller, and the L2 penalty about 1,000 times smaller. The rarest districts are barely penalized, and the model memorizes them.

So for a regularized linear model, one-hot is still fine, as long as you do not standardize the 0/1 columns. Target encoding is more useful when the levels run into the thousands, or with tree models, which need a great many splits to use hundreds of one-hot columns. Other options: group rare levels into "other", or use hashing.

---

## V. Scaling: when it matters

Standardization brings each column to mean 0 and standard deviation 1. It matters for models where scale affects the result:

- **Distance-based** (kNN, k-means, SVM with an RBF kernel): the column with the largest units takes over the distance.
- **Regularized** (Ridge, Lasso): the penalty depends on coefficient size, and coefficient size depends on units.
- **Gradient-based optimization** (neural networks): mismatched scales distort the loss surface and slow convergence.
- **PCA**: the column with the largest units takes the direction of largest variance.

Tree models do not need it, because splits only depend on order.

To see the effect most clearly, I use kNN with \(k = 25\) on six numeric columns:

```python
def knn_scores(Xtr, ytr, Xte, k=25):
    d2 = (Xte ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * Xte @ Xtr.T
    nearest = np.argpartition(d2, k, axis=1)[:, :k]
    return ytr[nearest].mean(1)

tenure_days = np.array([(a - b).days for a, b in zip(D["app_date"], D["customer_since"])], float)
X = np.column_stack(impute(inc, False) + impute(hist, False) + impute(D["age"], False)
                    + [D["late_payments"], D["loan_amount"], tenure_days])
print("column std (train):", np.round(X[train].std(0), 1))
mu, sd = X[train].mean(0), X[train].std(0)
print("kNN raw units   test AUC %.3f" % auc(y[test], knn_scores(X[train], y[train], X[test])))
print("kNN standardized test AUC %.3f" % auc(y[test], knn_scores((X[train] - mu) / sd, y[train], (X[test] - mu) / sd)))
```

```text
column std (train): [  9.2  61.   12.7   0.8 113.1 434.7]
kNN raw units   test AUC 0.556
kNN standardized test AUC 0.628
```

The column standard deviations differ by more than 500 times: about 0.8 for late payments, about 435 days for customer tenure. In raw units, the distance between two applications is almost entirely the difference in days and loan amount, and AUC is only 0.556. After standardization every column contributes equally, and AUC rises to 0.628.

Besides standardization \((x - \mu)/\sigma\) there is min-max scaling to [0, 1], where a single outlier can squeeze every other value into a narrow band, and robust scaling \((x - \text{median})/\text{IQR}\), which outliers affect less. And as Section IV showed, 0/1 one-hot columns should be left as they are when you use regularization.

*See also:* why scaling inputs makes gradient descent converge faster, in [From regression to multi-layer neural networks](#post-hoi-quy-den-mlp)

---

## VI. Features from dates, text and interactions

The next step is to build new features from what we know about the problem:

- **Dates**: a date by itself is not a meaningful number. What helps are **durations** (days as a customer) and **cycles** (month, weekend).
- **Text**: before reaching for embeddings, try simple features: keywords, length, share of capital letters. I flag applications containing "urgent" or "asap", and extract the loan purpose by keyword matching.
- **Interactions and ratios**: a linear model only adds features up, so it cannot learn by itself that risk comes from the **ratio** of the monthly payment to income. I build payment-to-income (PTI) = loan / (term × income). I also add a feature \(\max(\text{PTI} - 0.3, 0)\), based on the credit team's rule of thumb (in this post's invented story): paying more than 30% of income each month is where trouble starts.

```python
app_month = np.array([d.month for d in D["app_date"]], float)
weekend = np.array([d.weekday() >= 5 for d in D["app_date"]], float)
PURPOSES = ["car", "home repair", "education", "debt consolidation", "medical", "business"]
text = D["purpose"]
is_urgent = np.array([("urgent" in t) or ("asap" in t) for t in text], float)
purpose_cat = np.array([next(p for p in PURPOSES if p in t) for t in text])   # keyword match
pti_feat = D["loan_amount"] / (D["term"] * np.where(np.isnan(inc), np.nanmedian(inc[train]), inc))
steps = [("base (sections II-IV)", num + cat + [te_oof()]),
         ("+ tenure, month, weekend", [np.log1p(tenure_days), app_month, weekend]),
         ("+ urgent flag, purpose", [is_urgent] + one_hot(purpose_cat, PURPOSES)),
         ("+ payment-to-income", [pti_feat, np.maximum(pti_feat - 0.3, 0)])]
feats = []
for name, f in steps:
    feats += f
    X = np.column_stack(feats)
    print(f"{name:26} {X.shape[1]:3} features   test AUC {evaluate(X[train], X[test])[1]:.3f}")
```

```text
base (sections II-IV)       13 features   test AUC 0.733
+ tenure, month, weekend    16 features   test AUC 0.732
+ urgent flag, purpose      22 features   test AUC 0.738
+ payment-to-income         24 features   test AUC 0.757
```

Each group of features is added in turn:

- **Dates do not help** (0.733 down to 0.732): the data has no seasonality, and the effect of customer tenure is very small. Features with no mechanism behind them only add noise.
- **Text helps a little** (up to 0.738): the "urgent" flag carries a real signal.
- **The PTI ratio helps most** (up to 0.757). This is the kind of feature that domain knowledge brings and a linear model does not find on its own.

With time-stamped data there is an even more important question: is the feature computed **as of decision time**? "Total late payments" must only count those that happened before the application date. Using data from after that moment is leakage, just like the `collection_calls` column in Section I.

*See also:* building point-in-time features in SQL and the cost of using future data, in [SQL for data science](#post-sql-data-science)

---

## VII. The golden rule: fit every transform on train only

Every transform above learns a few numbers from data: medians, standard deviations, percentiles, per-district default rates. The rule: **learn those numbers on the training set, then apply them unchanged to validation and test**. The test set plays the role of future data, so it must not contribute to any of them.

![Diagram of fitting transforms on all data versus on train only](assets/img/posts/feature-engineering/pipeline.svg "Figure 4. Top: fitting on all data and splitting afterwards, so the test set has already shaped the training features. Bottom: split first, fit on train, and apply the frozen parameters to test.")

How big is the leak? I measured it directly:

```python
def test_auc(X, fit_rows):
    mu, sd = X[fit_rows].mean(0), X[fit_rows].std(0)        # scaler fitted on fit_rows
    w = fit_logreg((X[train] - mu) / sd, y[train])          # the model itself only sees train
    return auc(y[test], predict(w, (X[test] - mu) / sd))

everything = np.ones(len(y), bool)
print("median income, train vs all rows:", np.nanmedian(inc[train]), np.nanmedian(inc))
def features(fit, te):
    return np.column_stack(impute(np.log(inc), True, fit) + impute(hist, True, fit)
                           + impute(D["age"], False, fit) + [D["late_payments"]] + cat
                           + [np.log(D["loan_amount"]), D["term"], te, pti_feat])
print("imputer + scaler fit on train     test AUC %.4f" % test_auc(features(train, te_oof()), train))
print("imputer + scaler fit on all rows  test AUC %.4f" % test_auc(features(everything, te_oof()), everything))
print("target encoding fit on all rows   test AUC %.4f" % test_auc(features(train, te_naive(everything)), train))
```

```text
median income, train vs all rows: 13.2 13.2
imputer + scaler fit on train     test AUC 0.7503
imputer + scaler fit on all rows  test AUC 0.7503
target encoding fit on all rows   test AUC 0.8008
```

- **Imputer and scaler fitted on all rows**: test AUC is identical to 4 decimal places. The median income is 13.2 million both on train and on all rows. With a few thousand rows and statistics that do not use the label, this leak is close to zero.
- **Target encoding fitted on all rows**: test AUC jumps from 0.750 to 0.801. Each district's default rate now contains the labels of the test applications themselves.

So why keep the rule for the scaler? Because with small datasets or data that changes over time, test statistics can differ noticeably from train. Because the habit of fitting on everything spreads to target encoding and feature selection. And because the rule mirrors deployment: when a new application arrives, we only have the numbers learned from the past.

The size of the leak grows with how much the transform sees of the **label**. Statistics that ignore the label (median, standard deviation) leak little. Transforms that use the label (target encoding, selecting features by correlation with the label) leak a lot.

In practice, the simplest way to avoid the mistake is to wrap all preprocessing and the model in one **pipeline**, so cross-validation refits every step inside each fold. The snippet below is a scikit-learn illustration, **not run in this post** because my environment does not have sklearn:

```python
# scikit-learn illustration (not run here)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
prep = ColumnTransformer([
    ("num", numeric, ["income_log", "credit_history_months", "age", "late_payments", "pti"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["employment"]),
    ("district", TargetEncoder(smooth=20.0), ["district"]),   # cross-fitted inside fit_transform
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(C=1.0))])
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
```

Each time `cross_val_score` calls `fit` on 4 folds, every step, including the medians, standard deviations and the district encoding table, is learned again from those 4 folds only.

---

## VIII. Feature selection

More features are not always better, as the date features in Section VI showed. Selection makes a model simpler, faster and easier to explain. Three families of methods:

- **Filter**: score each column independently of the model. Drop near-constant columns, columns with too many missing values, or duplicates of other columns; keep the columns most correlated with the label. Fast, but blind to interactions.
- **Wrapper**: try feature subsets with the model itself, such as forward selection or recursive feature elimination. More accurate but expensive, and prone to overfitting the validation set.
- **Embedded**: let the model choose during training. L1 (Lasso) pushes the coefficients of useless columns to exactly 0. Tree models give feature importances.

After training, **permutation importance** gives an intuitive measure: shuffle one column in the validation set and see how much performance drops.

*See also:* permutation importance, SHAP and why a tree's default importance can mislead, in [From one decision tree to a forest: decision trees, ensembles and SHAP](#post-ensemble-shap)

The biggest trap here is **selecting features on all the data and only then cross-validating**. I built an extreme example: 200 rows, 1,000 completely random columns, and random labels. There is no signal at all, so an honest AUC should be around 0.5.

```python
r = np.random.default_rng(1)
Xn = r.normal(size=(200, 1000))                     # 1000 columns of pure noise
yn = r.integers(0, 2, 200)                          # labels unrelated to X
folds = np.arange(200) % 5

def top_k(X, y, k):
    Xc, yc = X - X.mean(0), y - y.mean()
    corr = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()))
    return np.argsort(corr)[-k:]

def cv_auc(k, select_inside):
    scores = np.zeros(200)
    cols_all = top_k(Xn, yn, k)                     # leaky: looks at every label once
    for f in range(5):
        tr, va = folds != f, folds == f
        cols = top_k(Xn[tr], yn[tr], k) if select_inside else cols_all
        mu, sd = Xn[tr][:, cols].mean(0), Xn[tr][:, cols].std(0)
        w = fit_logreg((Xn[tr][:, cols] - mu) / sd, yn[tr], lam=1.0)
        scores[va] = predict(w, (Xn[va][:, cols] - mu) / sd)
    return auc(yn, scores)

for k in [5, 10, 20, 50]:
    print(f"k={k:3}  select on all data: CV AUC {cv_auc(k, False):.3f}   select inside folds: {cv_auc(k, True):.3f}")
```

```text
k=  5  select on all data: CV AUC 0.729   select inside folds: 0.525
k= 10  select on all data: CV AUC 0.802   select inside folds: 0.568
k= 20  select on all data: CV AUC 0.847   select inside folds: 0.522
k= 50  select on all data: CV AUC 0.899   select inside folds: 0.497
```

![CV AUC on noise data versus number of columns kept](assets/img/posts/feature-engineering/selection-leak.svg "Figure 5. On pure noise, selecting columns on all rows gives CV AUC from 0.63 to 0.95. Selecting inside each fold keeps AUC around 0.5, as it should.")

Choosing the 50 "best" columns on all the data gives a CV AUC of 0.899 on data with no signal whatsoever. With 1,000 random columns, a few dozen always correlate with the label by chance **in this sample**. When they are chosen using all labels, the validation folds have taken part in the choice, so they are no longer unseen data. Selecting again inside each fold brings AUC back to about 0.5. With few rows and many columns, as in genomics or text, this mistake can turn a useless model into a "breakthrough".

---

## IX. Interview questions and summary

### 1. Common interview questions

1. **What do you do first with a new dataset?** Hint: follow the checklist in Section I, especially disguised missing values and when each column becomes known.
2. **Explain MCAR, MAR and MNAR.** Hint: missing by chance; missing depending on an observed column; missing depending on the missing value itself. Only under MCAR does dropping rows not bias the data.
3. **What is wrong with median imputation?** Hint: it shrinks variance and erases the "was missing" information. Add a missing indicator, impute by group, and compute the median on train.
4. **One feature has an AUC of 0.97 on its own. What do you think?** Hint: suspect leakage first. Check when the feature is recorded relative to the label.
5. **How does target encoding leak, and how do you fix it?** Hint: the encoded value contains the row's own label, worst for rare levels. Use out-of-fold encoding and smoothing.
6. **Which models need scaling?** Hint: distance-based, regularized, gradient-based models and PCA. Trees do not. Do not standardize one-hot columns when using L2.
7. **Is fitting the scaler on all the data a problem?** Hint: for a scaler the leak is usually small; for label-based transforms it is large. Fit on train anyway, and use a pipeline so cross-validation refits inside each fold.
8. **Select features before or after splitting into folds?** Hint: inside each fold. Selecting on all the data can give an AUC of 0.9 on pure noise.

### 2. Summary

| Step | What to do | Common mistake |
| --- | --- | --- |
| Inspect | Checklist: types, missing, ranges, duplicates, timing | Missing `-1`, `N/A`, columns recorded after the outcome |
| Clean | Cast types, normalize strings, dedupe before splitting | Copies landing in both train and test |
| Missing data | Impute on train, add missing indicators | Dropping rows when missingness is not random |
| Outliers, skew | Fix errors; clip, log or rank real values | Treating entry errors as real outliers |
| Categoricals | One-hot, ordinal, out-of-fold target encoding | Naive target encoding; standardizing one-hot columns |
| Scaling | For kNN, penalized models, gradients, PCA | Fitting the scaler on all the data |
| New features | Durations, keywords, domain ratios | Using data from after decision time |
| Selection | Filter, wrapper, embedded, permutation importance | Selecting on all the data before CV |

For each column, ask two questions: is this value correct, and is it available at prediction time? In this post, the biggest gains came from a missing indicator, a correct district encoding and a ratio that anyone in lending knows, with the same logistic model from start to finish.
