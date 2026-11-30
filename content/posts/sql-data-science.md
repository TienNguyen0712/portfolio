---
category: "found"
date: { "vi": "02/12/2026", "en": "Dec 2, 2026" }
title: { "vi": "SQL cho Data Science", "en": "SQL for data science" }
description: { "vi": "Học SQL qua một câu chuyện trên một cơ sở dữ liệu thương mại điện tử tự tạo: thứ tự thực thi, GROUP BY và NULL, JOIN và bẫy nhân dòng, CTE, window function, funnel và cohort retention, dựng feature không rò rỉ cho mô hình, index và câu hỏi phỏng vấn.", "en": "Learning SQL through one story on a small invented e-commerce database: execution order, GROUP BY and NULL, JOINs and the fan-out trap, CTEs, window functions, funnels and cohort retention, leak-free feature building for models, indexes and interview questions." }
tags: { "vi": ["SQL", "Phân tích dữ liệu", "Feature engineering", "Phỏng vấn"], "en": ["SQL", "Data analysis", "Feature engineering", "Interviews"] }
views: 2
---

## I. Vì sao Data Scientist vẫn phải giỏi SQL

Tuần đầu thực tập ở một cửa hàng online nhỏ, mình nhận được một loạt câu hỏi từ quản lý: khách nào mua nhiều nhất, kênh nào mang về khách tốt, bao nhiêu người quay lại, và có dự đoán được ai sẽ mua trong quý tới không. Không câu nào cần deep learning. Tất cả bắt đầu bằng SQL.

Dữ liệu của công ty nằm trong cơ sở dữ liệu hoặc data warehouse (PostgreSQL, BigQuery, Snowflake...), có thể hàng trăm triệu dòng. Kéo hết về laptop rồi `groupby` bằng pandas thì chậm, tốn bộ nhớ, và đôi khi không được phép. Cách làm đúng là **tính toán ở nơi dữ liệu nằm**, chỉ kéo về kết quả đã tổng hợp. Vì vậy, gần như mọi vòng phỏng vấn intern/fresher DS, DA hay ML đều có một phần SQL.

Bài này không phải bảng tra cú pháp. Mình trả lời lần lượt các câu hỏi của quản lý trên **một** bộ dữ liệu, và chỉ ra những cái bẫy mà truy vấn sai vẫn chạy, vẫn trả ra số, chỉ là số sai.

### 1. Bộ dữ liệu dùng xuyên suốt bài

Mình tự tạo một cửa hàng giả lập bằng `sqlite3` có sẵn trong Python. Có 500 người dùng đăng ký từ tháng 1 đến tháng 6 năm 2026, hành vi được theo dõi đến hết 30/9/2026. Mọi số tiền tính bằng **nghìn đồng**.

| Bảng | Một dòng là | Các cột |
| --- | --- | --- |
| `users` | một người dùng | `user_id`, `signup_date`, `channel` (organic, ads, referral), `city` (có thể NULL) |
| `orders` | một đơn hàng | `order_id`, `user_id`, `order_date`, `status` (completed, cancelled, returned), `amount` (NULL nếu đơn bị hủy) |
| `order_items` | một dòng sản phẩm trong đơn | `order_id`, `product`, `category`, `qty`, `price` |
| `events` | một hành vi trên web | `user_id` (NULL với khách vãng lai), `event_date`, `event_type` (page_view, add_to_cart, purchase) |

Cột "một dòng là" quan trọng hơn vẻ ngoài của nó. Người ta gọi đó là **grain** (độ hạt) của bảng. Phần lớn lỗi JOIN ở mục IV đến từ việc quên grain.

Đoạn code dưới đây dựng lại toàn bộ dữ liệu. Mỗi lần ghé, người dùng có 50% khả năng thêm hàng vào giỏ, rồi 60% khả năng đặt hàng. Xác suất quay lại phụ thuộc kênh, nên khách được giới thiệu (referral) trung thành hơn khách đến từ quảng cáo.

```python
import random, sqlite3
from datetime import date, timedelta

rng = random.Random(2026)
START, END = date(2026, 1, 1), date(2026, 9, 30)
CATALOG = [("t-shirt", "fashion", 150), ("sneakers", "fashion", 900),
           ("rice cooker", "home", 700), ("towel set", "home", 120),
           ("earbuds", "electronics", 450), ("power bank", "electronics", 350)]

con = sqlite3.connect("shop.db")
con.executescript("""
DROP TABLE IF EXISTS users; DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS order_items; DROP TABLE IF EXISTS events;
CREATE TABLE users (user_id INTEGER PRIMARY KEY, signup_date TEXT, channel TEXT, city TEXT);
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, user_id INTEGER, order_date TEXT,
                     status TEXT, amount REAL);
CREATE TABLE order_items (order_id INTEGER, product TEXT, category TEXT, qty INTEGER, price REAL);
CREATE TABLE events (user_id INTEGER, event_date TEXT, event_type TEXT);
""")

order_id = 0
for user_id in range(1, 501):
    signup = START + timedelta(days=rng.randrange(181))          # 1/1 .. 30/6
    channel = rng.choices(["organic", "ads", "referral"], [5, 3, 2])[0]
    city = rng.choices(["Hanoi", "HCMC", "Da Nang", None], [40, 40, 12, 8])[0]
    con.execute("INSERT INTO users VALUES (?,?,?,?)", (user_id, str(signup), channel, city))
    stay = {"organic": 0.88, "ads": 0.75, "referral": 0.92}[channel]  # xác suất quay lại
    day = signup
    while day <= END:
        con.execute("INSERT INTO events VALUES (?,?,?)", (user_id, str(day), "page_view"))
        if rng.random() < 0.5:
            con.execute("INSERT INTO events VALUES (?,?,?)", (user_id, str(day), "add_to_cart"))
            if rng.random() < 0.6:
                order_id += 1
                items = [(order_id, *rng.choice(CATALOG)) for _ in range(rng.randint(1, 3))]
                items = [(o, p, c, rng.randint(1, 2), price) for o, p, c, price in items]
                status = rng.choices(["completed", "cancelled", "returned"], [85, 10, 5])[0]
                amount = None if status == "cancelled" else sum(q * p for *_, q, p in items)
                con.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                            (order_id, user_id, str(day), status, amount))
                con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
                con.execute("INSERT INTO events VALUES (?,?,?)", (user_id, str(day), "purchase"))
        if rng.random() > stay:
            break                                                # rời bỏ cửa hàng
        day += timedelta(days=1 + int(rng.expovariate(1 / 15)))  # lần ghé tiếp theo

for _ in range(300):                                             # khách vãng lai: không có user_id
    day = START + timedelta(days=rng.randrange(273))
    con.execute("INSERT INTO events VALUES (?,?,?)", (None, str(day), "page_view"))
con.commit()

for t in ["users", "orders", "order_items", "events"]:
    print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
```

```text
users 500
orders 911
order_items 1796
events 5821
```

Mọi truy vấn trong bài đều chạy trên cơ sở dữ liệu này bằng SQLite, và bảng bên dưới mỗi truy vấn là kết quả thật. Cú pháp gần giống PostgreSQL, khác chủ yếu ở hàm ngày tháng (`date()`, `julianday()`, `strftime()` thay cho `DATE_TRUNC` hay `DATEDIFF`).

---

## II. Thứ tự thực thi: vì sao WHERE không thấy được COUNT

Câu hỏi đầu tiên: **khách nào có hơn 5 đơn hàng hoàn tất?** Cách viết tự nhiên nhất lại báo lỗi:

```sql
SELECT user_id, COUNT(*) AS n_orders
FROM orders
WHERE status = 'completed' AND COUNT(*) > 5
GROUP BY user_id;
```

```text
Error: misuse of aggregate: COUNT()
```

Lý do nằm ở chỗ SQL được **viết** theo một thứ tự nhưng được **thực thi logic** theo thứ tự khác:

![Thứ tự viết và thứ tự thực thi logic của một câu SELECT](assets/img/posts/sql-data-science/execution-order.svg "Hình 1. Ta viết SELECT đầu tiên, nhưng về mặt logic nó chạy gần cuối. WHERE lọc từng dòng trước khi nhóm, nên chưa có COUNT; HAVING lọc nhóm sau khi đã tổng hợp.")

1. `FROM` và `JOIN`: lấy các bảng, ghép lại thành một tập dòng.
2. `WHERE`: lọc **từng dòng**. Lúc này chưa có nhóm nào, nên chưa có `COUNT`.
3. `GROUP BY`: gom dòng thành nhóm.
4. `HAVING`: lọc **từng nhóm**, dùng được hàm tổng hợp.
5. `SELECT`: tính các cột đầu ra và đặt alias.
6. `ORDER BY`: sắp xếp, dùng được alias vì `SELECT` đã chạy xong.
7. `LIMIT`: cắt số dòng.

Điều kiện trên từng đơn hàng (`status = 'completed'`) đặt ở `WHERE`. Điều kiện trên cả nhóm (số đơn lớn hơn 5) đặt ở `HAVING`:

```sql
SELECT user_id, COUNT(*) AS n_orders
FROM orders
WHERE status = 'completed'
GROUP BY user_id
HAVING COUNT(*) > 5
ORDER BY n_orders DESC, user_id
LIMIT 5;
```

```text
user_id  n_orders
-------  --------
    313         7
    407         7
    144         6
    149         6
    219         6
```

Hai chi tiết nhỏ. `ORDER BY` có thêm `user_id` để thứ tự cố định khi hai người cùng số đơn. Và theo chuẩn SQL, alias đặt ở `SELECT` không dùng được trong `WHERE`: PostgreSQL báo lỗi, SQLite thì dễ dãi cho qua, nhưng đừng dựa vào điều đó.

---

## III. Tổng hợp và NULL

### 1. COUNT, SUM, AVG gặp NULL

Câu hỏi thứ hai: **doanh thu và giá trị đơn trung bình theo trạng thái đơn**.

```sql
SELECT status,
       COUNT(*)              AS n_orders,
       COUNT(amount)         AS n_with_amount,
       SUM(amount)           AS revenue,
       ROUND(AVG(amount), 1) AS avg_amount
FROM orders
GROUP BY status
ORDER BY n_orders DESC;
```

```text
status     n_orders  n_with_amount  revenue  avg_amount
---------  --------  -------------  -------  ----------
completed       769            769   989750      1287.1
cancelled       103              0     NULL        NULL
returned         39             39    43900      1125.6
```

Dòng `cancelled` cho thấy gần hết các quy tắc về NULL:

- `COUNT(*)` đếm **dòng**. `COUNT(amount)` chỉ đếm dòng có `amount` khác NULL. Đơn hủy có 103 dòng nhưng 0 giá trị.
- `SUM` của toàn NULL là **NULL**, không phải 0. Nếu cần số 0 trên báo cáo, viết `COALESCE(SUM(amount), 0)`.
- `AVG` **bỏ qua** NULL. Đây là chỗ dễ sai nhất, vì kết quả phụ thuộc câu hỏi:

```sql
SELECT ROUND(AVG(amount), 1)              AS avg_ignore_null,
       ROUND(AVG(COALESCE(amount, 0)), 1) AS avg_null_as_zero
FROM orders;
```

```text
avg_ignore_null  avg_null_as_zero
---------------  ----------------
         1279.3            1134.6
```

Hai con số đều đúng, cho hai câu hỏi khác nhau. Số thứ nhất là giá trị trung bình của một đơn **có thanh toán**. Số thứ hai là doanh thu trung bình trên mỗi **lượt đặt hàng**, kể cả đơn hủy. Khi báo cáo "giá trị đơn trung bình", hãy nói rõ mẫu số.

### 2. So sánh với NULL: ba giá trị logic

Trong SQL, một phép so sánh có thể ra `TRUE`, `FALSE` hoặc `UNKNOWN`. So sánh bất cứ thứ gì với NULL đều ra `UNKNOWN`, và `WHERE` chỉ giữ dòng có điều kiện là `TRUE`.

```sql
SELECT (SELECT COUNT(*) FROM users WHERE city = NULL)     AS eq_null,
       (SELECT COUNT(*) FROM users WHERE city IS NULL)    AS is_null,
       (SELECT COUNT(*) FROM users WHERE city = 'Hanoi')  AS hanoi,
       (SELECT COUNT(*) FROM users WHERE city <> 'Hanoi') AS not_hanoi;
```

```text
eq_null  is_null  hanoi  not_hanoi
-------  -------  -----  ---------
      0       52    195        253
```

`city = NULL` luôn ra 0 dòng: phải dùng `IS NULL`. Đáng chú ý hơn, `hanoi` cộng `not_hanoi` không bằng 500. 52 người không khai thành phố không thuộc nhóm nào, vì `NULL <> 'Hanoi'` cũng là `UNKNOWN`. Nếu muốn tính họ vào nhóm "không phải Hà Nội", phải viết rõ `city <> 'Hanoi' OR city IS NULL`. Ngược lại, `GROUP BY city` lại gom mọi NULL vào **một** nhóm riêng. Quy tắc NULL không hoàn toàn nhất quán, nên hãy luôn so `COUNT(*)` với `COUNT(cot)` trước khi tin một con số.

---

## IV. JOIN: ghép bảng mà không làm sai số

### 1. INNER JOIN và LEFT JOIN

Câu hỏi thứ ba: **mỗi kênh có bao nhiêu phần trăm người dùng từng có đơn hoàn tất?** Mẫu số là toàn bộ người dùng, kể cả người chưa mua, nên cần `LEFT JOIN`: giữ mọi dòng của bảng bên trái, điền NULL khi bên phải không có dòng khớp.

```sql
SELECT u.channel,
       COUNT(DISTINCT u.user_id) AS users,
       COUNT(DISTINCT o.user_id) AS buyers,
       ROUND(100.0 * COUNT(DISTINCT o.user_id) / COUNT(DISTINCT u.user_id), 1) AS buyer_pct
FROM users u
LEFT JOIN orders o
       ON o.user_id = u.user_id
      AND o.status = 'completed'
GROUP BY u.channel
ORDER BY buyer_pct DESC;
```

```text
channel   users  buyers  buyer_pct
--------  -----  ------  ---------
referral    112      87       77.7
organic     248     180       72.6
ads         140      89       63.6
```

Điều kiện `o.status = 'completed'` nằm trong `ON`, không nằm trong `WHERE`. Nếu chuyển xuống `WHERE`, người chưa mua có `o.status` là NULL, điều kiện ra `UNKNOWN`, và họ bị loại. `LEFT JOIN` âm thầm thành `INNER JOIN`, cột `users` bằng đúng `buyers`, mọi kênh đạt 100%.

Lưu ý `100.0 *` ở đầu phép chia. Nhiều hệ (SQLite, PostgreSQL) chia hai số nguyên sẽ ra số nguyên, nên `89 / 140` cho 0.

### 2. Bẫy nhân dòng (fan-out)

Câu hỏi thứ tư nghe đơn giản: **tổng doanh thu đơn hoàn tất là bao nhiêu?** Một bạn thực tập muốn sau đó tách theo danh mục, nên ghép luôn `orders` với `order_items` rồi cộng `amount`:

```sql
SELECT COUNT(*) AS n_rows, SUM(o.amount) AS revenue
FROM orders o
JOIN order_items i ON i.order_id = o.order_id
WHERE o.status = 'completed';
```

```text
n_rows  revenue
------  -------
  1531  2295810
```

```sql
SELECT COUNT(*) AS n_rows, SUM(amount) AS revenue
FROM orders
WHERE status = 'completed';
```

```text
n_rows  revenue
------  -------
   769   989750
```

Doanh thu bị **thổi phồng hơn gấp đôi**. `orders` có grain là một đơn, `order_items` có grain là một dòng sản phẩm. Sau khi JOIN, một đơn có ba sản phẩm xuất hiện ba lần, và `amount` của đơn đó bị cộng ba lần.

![Một đơn hàng ba sản phẩm bị nhân thành ba dòng sau JOIN](assets/img/posts/sql-data-science/fan-out.svg "Hình 2. Bảng orders có một dòng cho mỗi đơn. Sau khi ghép với order_items, đơn có ba sản phẩm thành ba dòng, và SUM(amount) cộng cùng một số tiền ba lần.")

Có ba cách tránh:

- Cộng ở đúng grain: doanh thu theo danh mục thì cộng `qty * price` trên `order_items`, không cộng `orders.amount`.
- Gom bảng "nhiều" về grain của bảng "một" trước khi JOIN (mục V).
- Chỉ cần lọc thì dùng `EXISTS` thay cho JOIN, vì `EXISTS` không nhân dòng:

```sql
SELECT COUNT(*) AS n_orders, SUM(amount) AS revenue
FROM orders o
WHERE o.status = 'completed'
  AND EXISTS (SELECT 1 FROM order_items i
              WHERE i.order_id = o.order_id AND i.category = 'electronics');
```

```text
n_orders  revenue
--------  -------
     416   588490
```

Đây là doanh thu của các đơn hoàn tất **có ít nhất một** sản phẩm điện tử. Thói quen nên có: sau mỗi JOIN, so `COUNT(*)` với `COUNT(DISTINCT khóa)`. Hai số khác nhau nghĩa là dòng đã bị nhân.

### 3. Anti-join và cái bẫy NOT IN

Câu hỏi thứ năm: **ai đăng ký nhưng chưa từng đặt đơn nào?** Đây là anti-join: giữ những dòng bên trái **không** có dòng khớp bên phải. Cách quen thuộc là `LEFT JOIN` rồi giữ dòng mà khóa bên phải là NULL:

```sql
SELECT COUNT(*) AS never_ordered
FROM users u
LEFT JOIN orders o ON o.user_id = u.user_id
WHERE o.order_id IS NULL;
```

```text
never_ordered
-------------
          127
```

Cách thứ hai là `NOT IN`, và đây là nơi NULL gây hại nhiều nhất. Thử hỏi: **bao nhiêu người dùng không ghé web trong tháng 9?**

```sql
SELECT
  (SELECT COUNT(*) FROM users
   WHERE user_id NOT IN (SELECT user_id FROM events
                         WHERE event_date >= '2026-09-01')) AS with_not_in,
  (SELECT COUNT(*) FROM users u
   WHERE NOT EXISTS (SELECT 1 FROM events e
                     WHERE e.user_id = u.user_id
                       AND e.event_date >= '2026-09-01')) AS with_not_exists;
```

```text
with_not_in  with_not_exists
-----------  ---------------
          0              374
```

`NOT IN` trả về 0, như thể ai cũng đã ghé. Thủ phạm là khách vãng lai, có `user_id` là NULL. `x NOT IN (a, b, NULL)` nghĩa là `x <> a AND x <> b AND x <> NULL`; vế cuối luôn `UNKNOWN`, nên cả biểu thức không bao giờ `TRUE`. Chỉ **một** NULL trong danh sách con là đủ. Hãy mặc định dùng `NOT EXISTS` hoặc `LEFT JOIN ... IS NULL` cho anti-join.

---

## V. CTE: chia truy vấn dài thành từng bước

Câu hỏi thứ sáu cần nhiều bước: **người dùng từ kênh nào chi tiêu nhiều nhất trong 120 ngày đầu sau khi đăng ký?**

Có một cái bẫy về thời gian. Người đăng ký ngày 30/6 mới được quan sát 92 ngày, còn người đăng ký đầu tháng 1 được quan sát gần chín tháng. Nếu so tổng chi tiêu, người đến sớm luôn thắng. Ta phải cho mọi người **cùng một cửa sổ quan sát**: chỉ tính 120 ngày đầu, và chỉ lấy người đã đăng ký đủ 120 ngày trước khi dữ liệu kết thúc.

CTE (`WITH ... AS`) cho phép đặt tên từng bước như đặt tên biến:

```sql
WITH eligible AS (           -- người đã có đủ 120 ngày quan sát
  SELECT user_id, channel, signup_date
  FROM users
  WHERE signup_date <= date('2026-09-30', '-120 days')
),
spend120 AS (                -- chi tiêu trong 120 ngày đầu, gom về grain một người
  SELECT e.user_id, e.channel, COALESCE(SUM(o.amount), 0) AS spend
  FROM eligible e
  LEFT JOIN orders o
         ON o.user_id = e.user_id
        AND o.status = 'completed'
        AND o.order_date < date(e.signup_date, '+120 days')
  GROUP BY e.user_id, e.channel
)
SELECT channel, COUNT(*) AS users, ROUND(AVG(spend), 1) AS avg_spend_120d
FROM spend120
GROUP BY channel
ORDER BY avg_spend_120d DESC;
```

```text
channel   users  avg_spend_120d
--------  -----  --------------
referral     87          2141.5
organic     202          1719.5
ads         116          1300.5
```

Bước lọc `eligible` giữ lại 405 người: những ai đăng ký sau ngày 2/6 chưa đủ 120 ngày và bị loại. Phần còn lại của truy vấn gom ba ý của các mục trước. `COALESCE(..., 0)` đặt trước `AVG`, nên người chưa mua được tính là 0 chứ không bị bỏ qua. Điều kiện ngày nằm trong `ON` để giữ `LEFT JOIN`. Và bước `spend120` gom đơn hàng về grain một người trước khi lấy trung bình, nên không có nhân dòng.

Subquery (truy vấn con trong `FROM`) làm được cùng việc, nhưng CTE đọc từ trên xuống như một chuỗi bước, và kiểm tra được từng bước bằng `SELECT * FROM eligible LIMIT 5`. Truy vấn dài hơn khoảng 20 dòng thì mình tách thành CTE.

---

## VI. Window function: tính trên nhóm mà không gộp dòng

`GROUP BY` gộp mỗi nhóm thành một dòng. Nhiều câu hỏi lại cần **giữ nguyên từng dòng** và thêm một cột tính từ các dòng liên quan: đơn này là đơn thứ mấy của khách, cách đơn trước bao nhiêu ngày. Đó là việc của window function:

```text
func() OVER (PARTITION BY ... ORDER BY ... [ROWS BETWEEN ...])
```

`PARTITION BY` chia dòng thành từng nhóm (giống `GROUP BY` nhưng không gộp), `ORDER BY` sắp thứ tự trong nhóm, và khung `ROWS BETWEEN` chọn những dòng nào được đưa vào phép tính.

![PARTITION BY chia đơn hàng theo khách, ORDER BY sắp theo ngày, ROW_NUMBER và LAG tính trong từng nhóm](assets/img/posts/sql-data-science/window.svg "Hình 3. Mỗi khách là một partition, sắp theo ngày đặt. ROW_NUMBER đánh số lại từ 1 trong mỗi partition; LAG lấy ngày của dòng ngay trước, nên dòng đầu tiên của mỗi khách nhận NULL.")

### 1. ROW_NUMBER: đơn gần nhất của mỗi khách

Câu hỏi: **đơn gần nhất của mỗi khách là đơn nào?** Đánh số đơn của từng khách từ mới đến cũ, rồi giữ số 1:

```sql
WITH ranked AS (
  SELECT user_id, order_id, order_date, amount,
         ROW_NUMBER() OVER (PARTITION BY user_id
                            ORDER BY order_date DESC, order_id DESC) AS rn
  FROM orders
)
SELECT user_id, order_id, order_date, amount
FROM ranked
WHERE rn = 1
ORDER BY user_id
LIMIT 5;
```

```text
user_id  order_id  order_date  amount
-------  --------  ----------  ------
      2         4  2026-08-27     300
      4         5  2026-06-05    2400
      5         6  2026-06-14    1500
      6         7  2026-09-20     900
      7        11  2026-08-24     900
```

Đây cũng là mẫu chuẩn để **khử trùng lặp**: bảng log ghi một bản ghi nhiều lần thì đánh `ROW_NUMBER` theo khóa và giữ `rn = 1`. `order_id DESC` dùng để phá hòa khi một khách có hai đơn cùng ngày. Lọc `rn = 1` phải đặt ở truy vấn ngoài, vì window function chạy ở bước `SELECT`, sau `WHERE`.

### 2. LAG: khoảng cách giữa hai lần mua

`LAG(cot)` lấy giá trị của dòng ngay trước trong cùng partition. Khoảng cách giữa hai đơn liên tiếp của hai khách đầu tiên:

```sql
SELECT user_id, order_date,
       julianday(order_date)
         - julianday(LAG(order_date) OVER (PARTITION BY user_id
                                           ORDER BY order_date, order_id)) AS days_since_prev
FROM orders
WHERE user_id IN (2, 4)
ORDER BY user_id, order_date;
```

```text
user_id  order_date  days_since_prev
-------  ----------  ---------------
      2  2026-02-27             NULL
      2  2026-03-26               27
      2  2026-06-19               85
      2  2026-08-27               69
      4  2026-06-05             NULL
```

Đơn đầu tiên của mỗi khách không có đơn trước, nên nhận NULL. Trên toàn bộ dữ liệu, khoảng cách này là một feature tốt cho mô hình dự đoán khách quay lại (mục VIII):

```sql
WITH gaps AS (
  SELECT julianday(order_date)
           - julianday(LAG(order_date) OVER (PARTITION BY user_id
                                             ORDER BY order_date, order_id)) AS gap
  FROM orders
)
SELECT COUNT(gap) AS n_repeat_orders, ROUND(AVG(gap), 1) AS avg_gap_days
FROM gaps;
```

```text
n_repeat_orders  avg_gap_days
---------------  ------------
            538          31.8
```

Một lần nữa `COUNT(gap)` khác `COUNT(*)`: chỉ những đơn lặp lại mới có khoảng cách.

### 3. Tổng cộng dồn và trung bình trượt

Câu hỏi: **doanh thu từng tháng, cộng dồn từ đầu năm, và trung bình trượt 3 tháng**.

```sql
WITH monthly AS (
  SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) AS revenue
  FROM orders
  WHERE status = 'completed'
  GROUP BY month
)
SELECT month, revenue,
       SUM(revenue) OVER (ORDER BY month) AS running_total,
       ROUND(AVG(revenue) OVER (ORDER BY month
                                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 0) AS avg_3m
FROM monthly
ORDER BY month;
```

```text
month    revenue  running_total  avg_3m
-------  -------  -------------  ------
2026-01    32940          32940   32940
2026-02    73470         106410   53205
2026-03    99650         206060   68687
2026-04   124320         330380   99147
2026-05   154120         484500  126030
2026-06   201990         686490  160143
2026-07   127500         813990  161203
2026-08    94860         908850  141450
2026-09    80900         989750  101087
```

Window function chạy trên kết quả đã `GROUP BY`: mỗi tháng là một dòng. Khung `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` lấy tháng hiện tại và hai tháng trước, nên hai tháng đầu chỉ trung bình trên một và hai giá trị.

Một chi tiết hay bị hỏi: chỉ ghi `ORDER BY` mà không ghi khung thì khung mặc định là `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`. Với `RANGE`, các dòng **bằng nhau** về giá trị sắp xếp nhận cùng một tổng cộng dồn. Muốn cộng từng dòng một, hãy ghi rõ `ROWS`.

Doanh thu đạt đỉnh tháng 6 rồi giảm, đơn giản vì dữ liệu không có người đăng ký mới sau tháng 6. Một con số tổng cần được tách theo nhóm trước khi kết luận, việc mục VII làm với cohort.

### 4. ROW_NUMBER, RANK và DENSE_RANK

Ba hàm này khác nhau ở cách xử lý hòa. Xếp hạng khách theo số đơn hoàn tất:

```sql
WITH c AS (
  SELECT user_id, COUNT(*) AS n
  FROM orders
  WHERE status = 'completed'
  GROUP BY user_id
)
SELECT user_id, n,
       ROW_NUMBER() OVER (ORDER BY n DESC, user_id) AS row_num,
       RANK()       OVER (ORDER BY n DESC)          AS rnk,
       DENSE_RANK() OVER (ORDER BY n DESC)          AS dense_rnk
FROM c
ORDER BY n DESC, user_id
LIMIT 5;
```

```text
user_id  n  row_num  rnk  dense_rnk
-------  -  -------  ---  ---------
    313  7        1    1          1
    407  7        2    1          1
    144  6        3    3          2
    149  6        4    3          2
    219  6        5    3          2
```

Hai khách cùng 7 đơn. `ROW_NUMBER` vẫn đánh 1 và 2. `RANK` cho cả hai hạng 1 rồi **nhảy** sang hạng 3. `DENSE_RANK` cho hạng 1 rồi đến hạng 2, không nhảy. Câu phỏng vấn kinh điển "tìm giá trị lớn thứ hai" cần `DENSE_RANK`: với `RANK` thì không có ai hạng 2.

---

## VII. Những truy vấn phân tích kinh điển

Đến đây đã có đủ công cụ: đúng grain, JOIN không nhân dòng, CTE và window function. Mục này ghép chúng lại cho những câu hỏi phân tích quen thuộc nhất: funnel chuyển đổi, retention theo cohort và DAU/MAU.

### 1. Funnel chuyển đổi

Câu hỏi: **trong tháng 6, bao nhiêu phần trăm người xem trang thêm hàng vào giỏ, và bao nhiêu phần trăm trong số đó mua?** Mẹo là đưa dữ liệu sự kiện về grain một người, mỗi bước một cờ 0/1. Trong SQLite, phép so sánh trả về 1 hoặc 0, nên `MAX(event_type = 'purchase')` là "người này có mua hay không".

```sql
WITH flags AS (
  SELECT user_id,
         MAX(event_type = 'page_view')   AS viewed,
         MAX(event_type = 'add_to_cart') AS carted,
         MAX(event_type = 'purchase')    AS bought
  FROM events
  WHERE user_id IS NOT NULL
    AND event_date BETWEEN '2026-06-01' AND '2026-06-30'
  GROUP BY user_id
)
SELECT SUM(viewed)                       AS viewed,
       SUM(viewed AND carted)            AS carted,
       SUM(viewed AND carted AND bought) AS bought,
       ROUND(100.0 * SUM(viewed AND carted) / SUM(viewed), 1)                       AS view_to_cart_pct,
       ROUND(100.0 * SUM(viewed AND carted AND bought) / SUM(viewed AND carted), 1) AS cart_to_buy_pct
FROM flags;
```

```text
viewed  carted  bought  view_to_cart_pct  cart_to_buy_pct
------  ------  ------  ----------------  ---------------
   272     181     136              66.5             75.1
```

Đếm "có làm bước trước và bước này" bảo đảm funnel không tăng ở bước sau. Funnel này chưa xét thứ tự thời gian trong tháng; muốn chặt hơn phải so mốc thời gian từng bước. Tách funnel theo nhóm thử nghiệm là có ngay metric của một A/B test.

*Xem thêm:* đọc chênh lệch tỷ lệ chuyển đổi giữa hai nhóm, trong bài [A/B testing và suy luận nhân quả](#post-a-b-testing)

### 2. Cohort retention

Câu hỏi khó nhất của quản lý: **người dùng có quay lại không, và người đăng ký sau có tốt hơn người đăng ký trước không?** Doanh thu tổng không trả lời được, vì nó trộn người mới và người cũ. Ta chia người dùng thành **cohort** theo tháng đăng ký, rồi với mỗi cohort tính tỷ lệ người còn hoạt động (có ít nhất một sự kiện) ở tháng thứ \(k\) sau khi đăng ký.

```sql
WITH m AS (
  SELECT u.user_id,
         strftime('%Y-%m', u.signup_date) AS cohort,
         (CAST(strftime('%Y', e.event_date) AS INT) - CAST(strftime('%Y', u.signup_date) AS INT)) * 12
           + CAST(strftime('%m', e.event_date) AS INT)
           - CAST(strftime('%m', u.signup_date) AS INT) AS k
  FROM users u
  JOIN events e ON e.user_id = u.user_id
)
SELECT cohort,
       COUNT(DISTINCT user_id) AS size,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN k = 1 THEN user_id END) / COUNT(DISTINCT user_id), 1) AS m1_pct,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN k = 2 THEN user_id END) / COUNT(DISTINCT user_id), 1) AS m2_pct,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN k = 3 THEN user_id END) / COUNT(DISTINCT user_id), 1) AS m3_pct
FROM m
GROUP BY cohort
ORDER BY cohort;
```

```text
cohort   size  m1_pct  m2_pct  m3_pct
-------  ----  ------  ------  ------
2026-01    71    67.6    49.3    43.7
2026-02    73    65.8    47.9    37.0
2026-03    85    62.4    43.5    29.4
2026-04    84    71.4    53.6    51.2
2026-05    89    71.9    48.3    41.6
2026-06    98    68.4    57.1    35.7
```

`CASE WHEN k = 1 THEN user_id END` trả về NULL khi điều kiện sai, và `COUNT(DISTINCT ...)` bỏ qua NULL. Đây là mẫu "đếm có điều kiện" dùng rất nhiều. Mọi người dùng đều có sự kiện vào ngày đăng ký (\(k = 0\)), nên `COUNT(DISTINCT user_id)` chính là cỡ cohort.

Kéo tất cả \(k\) về Python và tô màu, ta có bảng retention quen thuộc. Tam giác bị cắt ở góc phải dưới vì cohort tháng 6 mới được quan sát đến tháng thứ 3.

![Bảng nhiệt retention theo cohort tháng đăng ký](assets/img/posts/sql-data-science/cohort-retention.svg "Hình 4. Mỗi hàng là một cohort tháng đăng ký, mỗi cột là số tháng sau khi đăng ký. Ô càng đậm, tỷ lệ người còn hoạt động càng cao. Ô trống là những tháng chưa quan sát được.")

Sau một tháng còn 62–72% người dùng hoạt động, đến tháng thứ ba còn 29–51%. Cohort tháng 4 trông tốt nhất (51,2% ở tháng thứ ba), cohort tháng 3 tệ nhất (29,4%). Có nên đi tìm xem tháng 4 đã làm gì khác?

Chưa nên. Trong dữ liệu giả lập, hành vi người dùng **không** phụ thuộc tháng đăng ký, và tỷ lệ các kênh ở hai cohort này gần nhau. Chênh lệch 22 điểm chủ yếu là nhiễu: với 85 người, một tỷ lệ quanh 30–50% có khoảng tin cậy 95% rộng khoảng ±10 điểm, và trong 18 ô của bảng luôn có vài ô trông nổi bật. Hãy đặt khoảng tin cậy quanh mỗi tỷ lệ trước khi kết luận.

*Xem thêm:* khoảng tin cậy cho một tỷ lệ và vì sao mẫu nhỏ dao động mạnh, trong bài [Xác suất và suy luận thống kê](#post-xac-suat-va-suy-luan)

### 3. DAU, MAU và độ "dính"

Một metric phổ biến khác là tỷ lệ DAU/MAU: trung bình số người dùng hoạt động mỗi ngày chia cho số người hoạt động trong tháng. Tỷ lệ cao nghĩa là người dùng quay lại thường xuyên.

```sql
WITH sep AS (
  SELECT DISTINCT user_id, event_date
  FROM events
  WHERE user_id IS NOT NULL
    AND event_date BETWEEN '2026-09-01' AND '2026-09-30'
)
SELECT COUNT(DISTINCT event_date)                 AS days_with_activity,
       ROUND(COUNT(*) / 30.0, 2)                  AS avg_dau,
       COUNT(DISTINCT user_id)                    AS mau,
       ROUND(100.0 * COUNT(*) / 30.0 / COUNT(DISTINCT user_id), 1) AS dau_mau_pct
FROM sep;
```

```text
days_with_activity  avg_dau  mau  dau_mau_pct
------------------  -------  ---  -----------
                30     8.77  126            7
```

Bảng `sep` có grain một người một ngày, nên `COUNT(*)` là tổng số "người-ngày". Mình chia cho **30** thay vì lấy `AVG` theo ngày: ngày không ai hoạt động sẽ không có dòng nào, và `AVG` theo ngày sẽ bỏ qua nó, làm DAU bị thổi phồng. Tháng 9 ở đây ngày nào cũng có hoạt động, nhưng truy vấn không nên dựa vào may mắn đó. Mỗi ngày chỉ khoảng 9 trong 126 người dùng của tháng ghé web, DAU/MAU 7%: khách của một cửa hàng ghé theo đợt mua sắm, không phải mỗi ngày như với một mạng xã hội.

---

## VIII. SQL cho Machine Learning: dựng feature không rò rỉ

### 1. Bài toán

Câu hỏi cuối cùng: **dự đoán ai sẽ có đơn hoàn tất trong quý 3 (1/7 đến 30/9)**, để gửi mã giảm giá cho người ít khả năng quay lại. Mỗi người dùng là một dòng, label là họ có mua trong quý 3 hay không.

Nguyên tắc quan trọng nhất là **point-in-time correctness**: chọn một mốc cắt (cutoff), ở đây là 1/7/2026. Feature chỉ được tính từ dữ liệu **trước** mốc cắt. Label chỉ được tính từ dữ liệu **sau** mốc cắt. Khi triển khai thật, vào ngày 1/7 mô hình không thể biết chuyện xảy ra sau ngày đó.

![Dòng thời gian của feature và label quanh mốc cắt](assets/img/posts/sql-data-science/point-in-time.svg "Hình 5. Feature được tính trong cửa sổ trước mốc cắt 1/7, label trong cửa sổ sau. Feature rò rỉ đếm cả đơn hàng sau mốc cắt, tức là nhìn thấy một phần label.")

### 2. Bảng huấn luyện đúng

```sql
WITH feats AS (
  SELECT u.user_id, u.channel,
         COUNT(o.order_id)                                       AS n_orders,
         COALESCE(SUM(o.amount), 0)                              AS spend,
         julianday('2026-07-01') - julianday(MAX(o.order_date))  AS days_since_last
  FROM users u
  LEFT JOIN orders o
         ON o.user_id = u.user_id
        AND o.status = 'completed'
        AND o.order_date < '2026-07-01'                          -- chỉ nhìn quá khứ
  GROUP BY u.user_id, u.channel
),
labels AS (
  SELECT DISTINCT user_id, 1 AS bought_q3
  FROM orders
  WHERE status = 'completed'
    AND order_date >= '2026-07-01' AND order_date < '2026-10-01'
)
SELECT f.*, COALESCE(l.bought_q3, 0) AS label
FROM feats f
LEFT JOIN labels l ON l.user_id = f.user_id
ORDER BY f.user_id
LIMIT 5;
```

```text
user_id  channel   n_orders  spend  days_since_last  label
-------  --------  --------  -----  ---------------  -----
      1  organic          0      0             NULL      0
      2  referral         3   2080               12      1
      3  organic          0      0             NULL      0
      4  referral         1   2400               26      0
      5  referral         1   1500               17      0
```

`days_since_last` là NULL với người chưa từng mua trước mốc cắt. Đó là thông tin có ích, nên khi đưa vào mô hình, hãy thay bằng một giá trị lớn kèm một cờ "chưa từng mua", đừng điền trung bình.

### 3. Phiên bản rò rỉ và cái giá của nó

Phiên bản rò rỉ thường không cố ý: đếm **mọi** đơn của khách, và tính `days_since_last` từ ngày chạy truy vấn (30/9) thay vì từ mốc cắt. Chỉ thiếu một dòng điều kiện ngày. Để thấy cái giá, mình đo AUC của từng feature khi dùng riêng nó để xếp hạng người dùng (0,5 là đoán mò, 1,0 là hoàn hảo).

```python
TEMPLATE = """
SELECT COUNT(o.order_id) AS n_orders,
       julianday('{today}') - julianday(MAX(o.order_date)) AS days_since_last,
       u.user_id IN (SELECT user_id FROM orders
                     WHERE status = 'completed' AND order_date >= '2026-07-01') AS label
FROM users u
LEFT JOIN orders o ON o.user_id = u.user_id AND o.status = 'completed' {past_only}
GROUP BY u.user_id
"""
VERSIONS = {
    "leaky":         dict(today="2026-09-30", past_only=""),
    "point-in-time": dict(today="2026-07-01", past_only="AND o.order_date < '2026-07-01'"),
}

def auc(scores, labels):
    """Xác suất một người có label 1 được chấm điểm cao hơn một người có label 0."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

for name, params in VERSIONS.items():
    rows = con.execute(TEMPLATE.format(**params)).fetchall()
    n_orders = [r[0] for r in rows]
    recency = [-(r[1] if r[1] is not None else 999) for r in rows]  # gần đây hơn = điểm cao hơn
    labels = [r[2] for r in rows]
    print(f"{name:>13}: AUC(n_orders) = {auc(n_orders, labels):.3f}, "
          f"AUC(recency) = {auc(recency, labels):.3f}, positives = {sum(labels)}")
```

```text
        leaky: AUC(n_orders) = 0.840, AUC(recency) = 1.000, positives = 159
point-in-time: AUC(n_orders) = 0.566, AUC(recency) = 0.661, positives = 159
```

Recency rò rỉ đạt AUC 1,000, tức xếp hạng hoàn hảo, còn `n_orders` tăng từ 0,566 lên 0,840. Lý do đơn giản: ai mua trong quý 3 thì lần mua gần nhất của họ chắc chắn nằm sau 1/7, và `n_orders` rò rỉ đã đếm luôn đơn đó. Feature đang đọc trộm label. Trên tập kiểm tra cắt ngẫu nhiên từ cùng bảng, mô hình sẽ trông xuất sắc. Ngày triển khai, hiệu năng rơi về mức của phiên bản point-in-time.

Ba thói quen giúp tránh lỗi này:

- Mọi bảng feature đều có tham số `cutoff_date`, và mọi JOIN vào bảng sự kiện đều có điều kiện `< cutoff_date`.
- Lặp lại cùng truy vấn với nhiều mốc cắt (1/4, 1/5, 1/6...), rồi huấn luyện trên mốc cũ, kiểm tra trên mốc mới.
- Nghi ngờ mọi feature có AUC đơn lẻ quá cao: nó thường đang nhìn thấy tương lai.

*Xem thêm:* rò rỉ dữ liệu và cách chia tập theo thời gian khi đánh giá mô hình, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

*Xem thêm:* khi phân phối feature thay đổi giữa các mốc cắt, trong bài [Nhận biết dữ liệu thay đổi: Domain Classifier, PSI và Case-mix shift](#post-thay-doi-mo-hinh)

---

## IX. Hiệu năng: vài điều cơ bản

Truy vấn đúng rồi thì trên dữ liệu thật còn phải chạy đủ nhanh. SQLite chạy trên một file, còn data warehouse chạy trên hàng trăm máy, nhưng vài nguyên tắc đúng ở cả hai. `EXPLAIN QUERY PLAN` cho biết SQLite định đọc dữ liệu thế nào:

```sql
EXPLAIN QUERY PLAN
SELECT order_date, amount FROM orders WHERE user_id = 42;
```

```text
SCAN orders
```

`SCAN` nghĩa là đọc toàn bộ bảng để tìm đơn của một khách. Tạo index trên cột lọc:

```sql
CREATE INDEX idx_orders_user ON orders(user_id);

EXPLAIN QUERY PLAN
SELECT order_date, amount FROM orders WHERE user_id = 42;
```

```text
SEARCH orders USING INDEX idx_orders_user (user_id=?)
```

`SEARCH ... USING INDEX` nghĩa là SQLite nhảy thẳng đến các dòng cần thiết, giống tra mục lục cuối sách. Nhưng index chỉ giúp được khi điều kiện dùng **chính cột đó**. Bọc cột trong một hàm thì index trở nên vô dụng:

```sql
CREATE INDEX idx_orders_date ON orders(order_date);

EXPLAIN QUERY PLAN
SELECT COUNT(*) FROM orders WHERE strftime('%Y-%m', order_date) = '2026-06';
```

```text
SCAN orders USING COVERING INDEX idx_orders_date
```

```sql
EXPLAIN QUERY PLAN
SELECT COUNT(*) FROM orders WHERE order_date >= '2026-06-01' AND order_date < '2026-07-01';
```

```text
SEARCH orders USING COVERING INDEX idx_orders_date (order_date>? AND order_date<?)
```

Cả hai đều đọc index thay vì bảng, vì `COUNT` chỉ cần cột `order_date` có sẵn trong index (covering index). Nhưng cách thứ nhất là `SCAN`: đọc **mọi** dòng của index và gọi `strftime` cho từng dòng. Cách thứ hai là `SEARCH`: nhảy thẳng tới đầu khoảng ngày. Vì vậy cả bài mình viết điều kiện ngày dạng khoảng `>= ... AND < ...`.

Với warehouse dạng cột như BigQuery hay Snowflake, index truyền thống ít quan trọng hơn, nhưng tinh thần giống nhau:

- **Lọc sớm**, nhất là theo cột phân vùng (thường là ngày), để không đọc cả bảng.
- **Tránh `SELECT *`**: warehouse dạng cột chỉ đọc cột được nhắc tới, và thường tính phí theo số byte quét.
- **Gom trước, JOIN sau**: gom từng bảng về grain cần thiết rồi mới JOIN, rẻ hơn nhiều so với JOIN hai bảng lớn rồi mới gom.

Với chưa tới một nghìn đơn hàng, mọi truy vấn ở đây đều chạy tức thì, có index hay không. Đo thời gian chỉ có ý nghĩa trên dữ liệu thật, nên mình không đo.

---

## X. Câu hỏi phỏng vấn và tóm tắt

### 1. Câu hỏi thường gặp

1. **Thứ tự thực thi logic của một câu SELECT? WHERE khác HAVING thế nào?** Gợi ý: FROM/JOIN, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT. `WHERE` lọc dòng trước khi nhóm nên không dùng được hàm tổng hợp; `HAVING` lọc nhóm.
2. **`COUNT(*)`, `COUNT(cot)` và `COUNT(DISTINCT cot)` khác nhau ra sao?** Gợi ý: đếm dòng, đếm giá trị khác NULL, đếm giá trị khác nhau và khác NULL.
3. **Tìm đơn mới nhất của mỗi khách, hoặc lương cao thứ hai.** Gợi ý: `ROW_NUMBER` rồi lọc `rn = 1` ở truy vấn ngoài; giá trị lớn thứ N dùng `DENSE_RANK`.
4. **Tìm người dùng chưa từng mua. Vì sao `NOT IN` nguy hiểm?** Gợi ý: anti-join bằng `NOT EXISTS` hoặc `LEFT JOIN ... IS NULL`. Một NULL trong danh sách con làm `NOT IN` trả về rỗng.
5. **Sau khi JOIN, doanh thu tăng gấp đôi. Vì sao?** Gợi ý: fan-out khi JOIN bảng "một" với bảng "nhiều". Gom về đúng grain trước khi JOIN.
6. **Đặt điều kiện của bảng bên phải ở ON hay WHERE trong LEFT JOIN?** Gợi ý: ở `ON`. Đặt ở `WHERE` sẽ loại các dòng NULL và biến LEFT JOIN thành INNER JOIN.
7. **Tính retention theo cohort.** Gợi ý: số tháng lệch so với tháng đăng ký, đếm có điều kiện bằng `COUNT(DISTINCT CASE WHEN ...)`.
8. **Dựng bảng feature cho mô hình dự đoán khách rời bỏ.** Gợi ý: feature chỉ dùng dữ liệu trước mốc cắt, label lấy từ cửa sổ sau mốc.

### 2. Tóm tắt

| Chủ đề | Ý chính | Bẫy thường gặp |
| --- | --- | --- |
| Thứ tự thực thi | WHERE trước GROUP BY, SELECT gần cuối | Hàm tổng hợp trong WHERE |
| NULL | So sánh với NULL ra UNKNOWN | `= NULL`; mẫu số của AVG |
| LEFT JOIN | Giữ mọi dòng bên trái | Lọc bảng bên phải trong WHERE |
| Fan-out | JOIN một-nhiều nhân dòng | SUM cột bảng "một" sau JOIN |
| Anti-join | NOT EXISTS | NOT IN gặp NULL |
| CTE | Mỗi bước một tên | Cửa sổ quan sát không bằng nhau |
| Window function | Tính trên nhóm, giữ dòng | Thiếu khóa phá hòa |
| Cohort, funnel | Grain một người, đếm có điều kiện | Tin chênh lệch trên cohort nhỏ |
| Feature cho ML | Feature trước mốc, label sau mốc | Feature nhìn thấy tương lai |
| Hiệu năng | Index, lọc sớm, chọn ít cột | Bọc cột lọc trong hàm |

SQL trông dễ: vài từ khóa tiếng Anh, chạy là ra bảng. Cái khó là truy vấn sai cũng ra bảng. Trước khi tin một con số, mình hỏi ba câu: grain của bảng là gì, NULL đi đâu, và dữ liệu này có được phép biết tại thời điểm đó không.

<!-- EN -->

## I. Why data scientists still need to be good at SQL

In my first week as an intern at a small online shop, my manager sent me a list of questions: who buys the most, which channel brings in good customers, how many people come back, and can we predict who will buy next quarter. None of them needs deep learning. All of them start with SQL.

The company's data lives in a database or a data warehouse (PostgreSQL, BigQuery, Snowflake...), often hundreds of millions of rows. Pulling all of it onto a laptop and running a pandas `groupby` is slow, eats memory, and is sometimes not allowed. The right approach is to **compute where the data lives** and pull back only the aggregated result. That is why almost every intern or junior interview for DS, DA or ML roles has a SQL round.

This post is not a syntax reference. I answer the manager's questions one by one on **one** dataset, and point out the traps where a wrong query still runs and still returns numbers, only the wrong ones.

### 1. The dataset used throughout the post

I built a simulated shop with the `sqlite3` module that ships with Python. 500 users sign up between January and June 2026, and their behavior is tracked until September 30, 2026. All amounts are in **thousand VND**.

| Table | One row is | Columns |
| --- | --- | --- |
| `users` | one user | `user_id`, `signup_date`, `channel` (organic, ads, referral), `city` (may be NULL) |
| `orders` | one order | `order_id`, `user_id`, `order_date`, `status` (completed, cancelled, returned), `amount` (NULL if the order was cancelled) |
| `order_items` | one product line in an order | `order_id`, `product`, `category`, `qty`, `price` |
| `events` | one action on the website | `user_id` (NULL for guests), `event_date`, `event_type` (page_view, add_to_cart, purchase) |

The "one row is" column matters more than it looks. It is called the **grain** of the table. Most JOIN mistakes in section IV come from forgetting the grain.

The code below rebuilds the whole dataset. On each visit, a user has a 50% chance to add something to the cart, then a 60% chance to place an order. The chance of coming back depends on the channel, so referred users are more loyal than users who came from ads.

```python
import random, sqlite3
from datetime import date, timedelta

rng = random.Random(2026)
START, END = date(2026, 1, 1), date(2026, 9, 30)
CATALOG = [("t-shirt", "fashion", 150), ("sneakers", "fashion", 900),
           ("rice cooker", "home", 700), ("towel set", "home", 120),
           ("earbuds", "electronics", 450), ("power bank", "electronics", 350)]

con = sqlite3.connect("shop.db")
con.executescript("""
DROP TABLE IF EXISTS users; DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS order_items; DROP TABLE IF EXISTS events;
CREATE TABLE users (user_id INTEGER PRIMARY KEY, signup_date TEXT, channel TEXT, city TEXT);
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, user_id INTEGER, order_date TEXT,
                     status TEXT, amount REAL);
CREATE TABLE order_items (order_id INTEGER, product TEXT, category TEXT, qty INTEGER, price REAL);
CREATE TABLE events (user_id INTEGER, event_date TEXT, event_type TEXT);
""")

order_id = 0
for user_id in range(1, 501):
    signup = START + timedelta(days=rng.randrange(181))          # Jan 1 .. Jun 30
    channel = rng.choices(["organic", "ads", "referral"], [5, 3, 2])[0]
    city = rng.choices(["Hanoi", "HCMC", "Da Nang", None], [40, 40, 12, 8])[0]
    con.execute("INSERT INTO users VALUES (?,?,?,?)", (user_id, str(signup), channel, city))
    stay = {"organic": 0.88, "ads": 0.75, "referral": 0.92}[channel]  # chance to come back
    day = signup
    while day <= END:
        con.execute("INSERT INTO events VALUES (?,?,?)", (user_id, str(day), "page_view"))
        if rng.random() < 0.5:
            con.execute("INSERT INTO events VALUES (?,?,?)", (user_id, str(day), "add_to_cart"))
            if rng.random() < 0.6:
                order_id += 1
                items = [(order_id, *rng.choice(CATALOG)) for _ in range(rng.randint(1, 3))]
                items = [(o, p, c, rng.randint(1, 2), price) for o, p, c, price in items]
                status = rng.choices(["completed", "cancelled", "returned"], [85, 10, 5])[0]
                amount = None if status == "cancelled" else sum(q * p for *_, q, p in items)
                con.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                            (order_id, user_id, str(day), status, amount))
                con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)
                con.execute("INSERT INTO events VALUES (?,?,?)", (user_id, str(day), "purchase"))
        if rng.random() > stay:
            break                                                # user churns
        day += timedelta(days=1 + int(rng.expovariate(1 / 15)))  # next visit

for _ in range(300):                                             # guests: no user_id
    day = START + timedelta(days=rng.randrange(273))
    con.execute("INSERT INTO events VALUES (?,?,?)", (None, str(day), "page_view"))
con.commit()

for t in ["users", "orders", "order_items", "events"]:
    print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
```

```text
users 500
orders 911
order_items 1796
events 5821
```

Every query in this post runs on this database with SQLite, and the table under each query is its real output. The syntax is close to PostgreSQL. The main difference is the date functions (`date()`, `julianday()`, `strftime()` instead of `DATE_TRUNC` or `DATEDIFF`).

---

## II. Execution order: why WHERE cannot see COUNT

The first question: **which customers have more than 5 completed orders?** The most natural way to write it throws an error:

```sql
SELECT user_id, COUNT(*) AS n_orders
FROM orders
WHERE status = 'completed' AND COUNT(*) > 5
GROUP BY user_id;
```

```text
Error: misuse of aggregate: COUNT()
```

The reason is that SQL is **written** in one order but **logically evaluated** in another:

![The written order and the logical execution order of a SELECT statement](assets/img/posts/sql-data-science/execution-order.svg "Figure 1. We write SELECT first, but logically it runs near the end. WHERE filters single rows before grouping, so COUNT does not exist yet; HAVING filters groups after aggregation.")

1. `FROM` and `JOIN`: take the tables and combine them into one set of rows.
2. `WHERE`: filter **single rows**. No groups exist yet, so there is no `COUNT`.
3. `GROUP BY`: collect rows into groups.
4. `HAVING`: filter **groups**; aggregate functions are allowed.
5. `SELECT`: compute the output columns and assign aliases.
6. `ORDER BY`: sort; aliases work because `SELECT` has already run.
7. `LIMIT`: cut the number of rows.

A condition on each order (`status = 'completed'`) goes in `WHERE`. A condition on the whole group (more than 5 orders) goes in `HAVING`:

```sql
SELECT user_id, COUNT(*) AS n_orders
FROM orders
WHERE status = 'completed'
GROUP BY user_id
HAVING COUNT(*) > 5
ORDER BY n_orders DESC, user_id
LIMIT 5;
```

```text
user_id  n_orders
-------  --------
    313         7
    407         7
    144         6
    149         6
    219         6
```

Two small details. `ORDER BY` also sorts by `user_id` so the order is stable when two people have the same number of orders. And in standard SQL, an alias defined in `SELECT` cannot be used in `WHERE`: PostgreSQL raises an error, SQLite lets it pass, but don't rely on that.

---

## III. Aggregation and NULL

### 1. COUNT, SUM and AVG meet NULL

The second question: **revenue and average order value by order status**.

```sql
SELECT status,
       COUNT(*)              AS n_orders,
       COUNT(amount)         AS n_with_amount,
       SUM(amount)           AS revenue,
       ROUND(AVG(amount), 1) AS avg_amount
FROM orders
GROUP BY status
ORDER BY n_orders DESC;
```

```text
status     n_orders  n_with_amount  revenue  avg_amount
---------  --------  -------------  -------  ----------
completed       769            769   989750      1287.1
cancelled       103              0     NULL        NULL
returned         39             39    43900      1125.6
```

The `cancelled` row shows almost every NULL rule:

- `COUNT(*)` counts **rows**. `COUNT(amount)` counts only rows where `amount` is not NULL. Cancelled orders have 103 rows but 0 values.
- The `SUM` of only NULLs is **NULL**, not 0. If the report needs a 0, write `COALESCE(SUM(amount), 0)`.
- `AVG` **ignores** NULL. This is the easiest place to go wrong, because the right answer depends on the question:

```sql
SELECT ROUND(AVG(amount), 1)              AS avg_ignore_null,
       ROUND(AVG(COALESCE(amount, 0)), 1) AS avg_null_as_zero
FROM orders;
```

```text
avg_ignore_null  avg_null_as_zero
---------------  ----------------
         1279.3            1134.6
```

Both numbers are correct, for two different questions. The first is the average value of a **paid** order. The second is the average revenue per **order placed**, cancelled ones included. When you report "average order value", state the denominator.

### 2. Comparing with NULL: three-valued logic

In SQL, a comparison can be `TRUE`, `FALSE` or `UNKNOWN`. Comparing anything with NULL gives `UNKNOWN`, and `WHERE` keeps only rows where the condition is `TRUE`.

```sql
SELECT (SELECT COUNT(*) FROM users WHERE city = NULL)     AS eq_null,
       (SELECT COUNT(*) FROM users WHERE city IS NULL)    AS is_null,
       (SELECT COUNT(*) FROM users WHERE city = 'Hanoi')  AS hanoi,
       (SELECT COUNT(*) FROM users WHERE city <> 'Hanoi') AS not_hanoi;
```

```text
eq_null  is_null  hanoi  not_hanoi
-------  -------  -----  ---------
      0       52    195        253
```

`city = NULL` always returns 0 rows: you need `IS NULL`. More interestingly, `hanoi` plus `not_hanoi` is not 500. The 52 users with no city are in neither group, because `NULL <> 'Hanoi'` is also `UNKNOWN`. To count them as "not Hanoi", write `city <> 'Hanoi' OR city IS NULL` explicitly. On the other hand, `GROUP BY city` puts all NULLs into **one** group of their own. The NULL rules are not fully consistent, so always compare `COUNT(*)` with `COUNT(col)` before trusting a number.

---

## IV. JOINs: combining tables without breaking the numbers

### 1. INNER JOIN and LEFT JOIN

The third question: **in each channel, what percentage of users ever had a completed order?** The denominator is all users, including those who never bought, so we need a `LEFT JOIN`: keep every row of the left table and fill in NULL when the right table has no match.

```sql
SELECT u.channel,
       COUNT(DISTINCT u.user_id) AS users,
       COUNT(DISTINCT o.user_id) AS buyers,
       ROUND(100.0 * COUNT(DISTINCT o.user_id) / COUNT(DISTINCT u.user_id), 1) AS buyer_pct
FROM users u
LEFT JOIN orders o
       ON o.user_id = u.user_id
      AND o.status = 'completed'
GROUP BY u.channel
ORDER BY buyer_pct DESC;
```

```text
channel   users  buyers  buyer_pct
--------  -----  ------  ---------
referral    112      87       77.7
organic     248     180       72.6
ads         140      89       63.6
```

The condition `o.status = 'completed'` sits in `ON`, not in `WHERE`. If you move it to `WHERE`, users who never bought have `o.status` equal to NULL, the condition is `UNKNOWN`, and they are dropped. The `LEFT JOIN` silently becomes an `INNER JOIN`, the `users` column equals `buyers`, and every channel reaches 100%.

Note the `100.0 *` at the start of the division. Many systems (SQLite, PostgreSQL) return an integer when you divide two integers, so `89 / 140` gives 0.

### 2. The fan-out trap

The fourth question sounds simple: **what is the total revenue of completed orders?** An intern who wants to split it by category later joins `orders` with `order_items` right away and sums `amount`:

```sql
SELECT COUNT(*) AS n_rows, SUM(o.amount) AS revenue
FROM orders o
JOIN order_items i ON i.order_id = o.order_id
WHERE o.status = 'completed';
```

```text
n_rows  revenue
------  -------
  1531  2295810
```

```sql
SELECT COUNT(*) AS n_rows, SUM(amount) AS revenue
FROM orders
WHERE status = 'completed';
```

```text
n_rows  revenue
------  -------
   769   989750
```

Revenue is **inflated more than twofold**. The grain of `orders` is one order; the grain of `order_items` is one product line. After the JOIN, an order with three products appears three times, and its `amount` is added three times.

![An order with three products becomes three rows after the JOIN](assets/img/posts/sql-data-science/fan-out.svg "Figure 2. The orders table has one row per order. After joining with order_items, an order with three products becomes three rows, and SUM(amount) adds the same amount three times.")

There are three ways to avoid it:

- Sum at the right grain: for revenue by category, sum `qty * price` over `order_items`, not `orders.amount`.
- Aggregate the "many" table to the grain of the "one" table before the JOIN (section V).
- If you only need a filter, use `EXISTS` instead of a JOIN, because `EXISTS` does not multiply rows:

```sql
SELECT COUNT(*) AS n_orders, SUM(amount) AS revenue
FROM orders o
WHERE o.status = 'completed'
  AND EXISTS (SELECT 1 FROM order_items i
              WHERE i.order_id = o.order_id AND i.category = 'electronics');
```

```text
n_orders  revenue
--------  -------
     416   588490
```

This is the revenue of completed orders with **at least one** electronics item. A good habit: after every JOIN, compare `COUNT(*)` with `COUNT(DISTINCT key)`. If they differ, rows have been multiplied.

### 3. Anti-joins and the NOT IN trap

The fifth question: **who signed up but never placed an order?** This is an anti-join: keep rows on the left that have **no** match on the right. The familiar way is a `LEFT JOIN` that keeps rows where the right-hand key is NULL:

```sql
SELECT COUNT(*) AS never_ordered
FROM users u
LEFT JOIN orders o ON o.user_id = u.user_id
WHERE o.order_id IS NULL;
```

```text
never_ordered
-------------
          127
```

The second way is `NOT IN`, and this is where NULL does the most damage. Take this question: **how many users did not visit the website in September?**

```sql
SELECT
  (SELECT COUNT(*) FROM users
   WHERE user_id NOT IN (SELECT user_id FROM events
                         WHERE event_date >= '2026-09-01')) AS with_not_in,
  (SELECT COUNT(*) FROM users u
   WHERE NOT EXISTS (SELECT 1 FROM events e
                     WHERE e.user_id = u.user_id
                       AND e.event_date >= '2026-09-01')) AS with_not_exists;
```

```text
with_not_in  with_not_exists
-----------  ---------------
          0              374
```

`NOT IN` returns 0, as if everyone had visited. The culprit is the guests, whose `user_id` is NULL. `x NOT IN (a, b, NULL)` means `x <> a AND x <> b AND x <> NULL`; the last part is always `UNKNOWN`, so the whole expression is never `TRUE`. **One** NULL in the subquery is enough. Use `NOT EXISTS` or `LEFT JOIN ... IS NULL` for anti-joins by default.

---

## V. CTEs: splitting a long query into steps

The sixth question takes several steps: **users from which channel spend the most in their first 120 days after signing up?**

There is a time trap. A user who signed up on June 30 has been observed for only 92 days, while an early-January user has been observed for almost nine months. If we compare total spend, early users always win. Everyone needs **the same observation window**: count only the first 120 days, and keep only users who signed up at least 120 days before the data ends.

A CTE (`WITH ... AS`) lets you name each step like a variable:

```sql
WITH eligible AS (           -- users observed for at least 120 days
  SELECT user_id, channel, signup_date
  FROM users
  WHERE signup_date <= date('2026-09-30', '-120 days')
),
spend120 AS (                -- spend in the first 120 days, one row per user
  SELECT e.user_id, e.channel, COALESCE(SUM(o.amount), 0) AS spend
  FROM eligible e
  LEFT JOIN orders o
         ON o.user_id = e.user_id
        AND o.status = 'completed'
        AND o.order_date < date(e.signup_date, '+120 days')
  GROUP BY e.user_id, e.channel
)
SELECT channel, COUNT(*) AS users, ROUND(AVG(spend), 1) AS avg_spend_120d
FROM spend120
GROUP BY channel
ORDER BY avg_spend_120d DESC;
```

```text
channel   users  avg_spend_120d
--------  -----  --------------
referral     87          2141.5
organic     202          1719.5
ads         116          1300.5
```

The `eligible` step keeps 405 users: anyone who signed up after June 2 has not had 120 days yet and is dropped. The rest of the query combines three ideas from earlier sections. `COALESCE(..., 0)` comes before `AVG`, so users who never bought count as 0 instead of being ignored. The date condition sits in `ON` to keep the `LEFT JOIN`. And the `spend120` step aggregates orders to one row per user before averaging, so there is no fan-out.

A subquery (a query inside `FROM`) can do the same job, but a CTE reads from top to bottom like a sequence of steps, and you can check each step with `SELECT * FROM eligible LIMIT 5`. When a query grows past about 20 lines, I split it into CTEs.

---

## VI. Window functions: computing over groups without collapsing rows

`GROUP BY` collapses each group into one row. Many questions instead need to **keep every row** and add a column computed from related rows: which order of the customer this is, how many days since the previous one. That is what window functions do:

```text
func() OVER (PARTITION BY ... ORDER BY ... [ROWS BETWEEN ...])
```

`PARTITION BY` splits the rows into groups (like `GROUP BY`, but without collapsing them), `ORDER BY` sorts rows inside each group, and the `ROWS BETWEEN` frame chooses which rows go into the calculation.

![PARTITION BY splits orders by customer, ORDER BY sorts them by date, and ROW_NUMBER and LAG are computed inside each group](assets/img/posts/sql-data-science/window.svg "Figure 3. Each customer is one partition, sorted by order date. ROW_NUMBER restarts at 1 in each partition; LAG takes the date from the row just before, so the first row of each customer gets NULL.")

### 1. ROW_NUMBER: each customer's latest order

The question: **what is each customer's most recent order?** Number each customer's orders from newest to oldest, then keep number 1:

```sql
WITH ranked AS (
  SELECT user_id, order_id, order_date, amount,
         ROW_NUMBER() OVER (PARTITION BY user_id
                            ORDER BY order_date DESC, order_id DESC) AS rn
  FROM orders
)
SELECT user_id, order_id, order_date, amount
FROM ranked
WHERE rn = 1
ORDER BY user_id
LIMIT 5;
```

```text
user_id  order_id  order_date  amount
-------  --------  ----------  ------
      2         4  2026-08-27     300
      4         5  2026-06-05    2400
      5         6  2026-06-14    1500
      6         7  2026-09-20     900
      7        11  2026-08-24     900
```

This is also the standard **deduplication** pattern: if a log table records the same event several times, number the rows by key with `ROW_NUMBER` and keep `rn = 1`. `order_id DESC` breaks ties when a customer has two orders on the same day. The `rn = 1` filter must go in the outer query, because window functions run in the `SELECT` step, after `WHERE`.

### 2. LAG: the gap between two purchases

`LAG(col)` takes the value from the previous row in the same partition. The gap between consecutive orders for the first two customers:

```sql
SELECT user_id, order_date,
       julianday(order_date)
         - julianday(LAG(order_date) OVER (PARTITION BY user_id
                                           ORDER BY order_date, order_id)) AS days_since_prev
FROM orders
WHERE user_id IN (2, 4)
ORDER BY user_id, order_date;
```

```text
user_id  order_date  days_since_prev
-------  ----------  ---------------
      2  2026-02-27             NULL
      2  2026-03-26               27
      2  2026-06-19               85
      2  2026-08-27               69
      4  2026-06-05             NULL
```

Each customer's first order has no previous order, so it gets NULL. Across the whole dataset, this gap is a good feature for a model that predicts whether a customer comes back (section VIII):

```sql
WITH gaps AS (
  SELECT julianday(order_date)
           - julianday(LAG(order_date) OVER (PARTITION BY user_id
                                             ORDER BY order_date, order_id)) AS gap
  FROM orders
)
SELECT COUNT(gap) AS n_repeat_orders, ROUND(AVG(gap), 1) AS avg_gap_days
FROM gaps;
```

```text
n_repeat_orders  avg_gap_days
---------------  ------------
            538          31.8
```

Once again `COUNT(gap)` differs from `COUNT(*)`: only repeat orders have a gap.

### 3. Running totals and moving averages

The question: **monthly revenue, the running total since the start of the year, and a 3-month moving average**.

```sql
WITH monthly AS (
  SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) AS revenue
  FROM orders
  WHERE status = 'completed'
  GROUP BY month
)
SELECT month, revenue,
       SUM(revenue) OVER (ORDER BY month) AS running_total,
       ROUND(AVG(revenue) OVER (ORDER BY month
                                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 0) AS avg_3m
FROM monthly
ORDER BY month;
```

```text
month    revenue  running_total  avg_3m
-------  -------  -------------  ------
2026-01    32940          32940   32940
2026-02    73470         106410   53205
2026-03    99650         206060   68687
2026-04   124320         330380   99147
2026-05   154120         484500  126030
2026-06   201990         686490  160143
2026-07   127500         813990  161203
2026-08    94860         908850  141450
2026-09    80900         989750  101087
```

The window function runs on the result of `GROUP BY`: each month is one row. The frame `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` takes the current month and the two before it, so the first two months average only one and two values.

A detail interviewers like: with `ORDER BY` and no explicit frame, the default frame is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`. With `RANGE`, rows that are **equal** on the sort key get the same running total. To add rows one at a time, write `ROWS` explicitly.

Revenue peaks in June and then falls, simply because the data has no new signups after June. A total needs to be split into groups before drawing conclusions, which section VII does with cohorts.

### 4. ROW_NUMBER, RANK and DENSE_RANK

These three functions differ in how they handle ties. Ranking customers by number of completed orders:

```sql
WITH c AS (
  SELECT user_id, COUNT(*) AS n
  FROM orders
  WHERE status = 'completed'
  GROUP BY user_id
)
SELECT user_id, n,
       ROW_NUMBER() OVER (ORDER BY n DESC, user_id) AS row_num,
       RANK()       OVER (ORDER BY n DESC)          AS rnk,
       DENSE_RANK() OVER (ORDER BY n DESC)          AS dense_rnk
FROM c
ORDER BY n DESC, user_id
LIMIT 5;
```

```text
user_id  n  row_num  rnk  dense_rnk
-------  -  -------  ---  ---------
    313  7        1    1          1
    407  7        2    1          1
    144  6        3    3          2
    149  6        4    3          2
    219  6        5    3          2
```

Two customers tie with 7 orders. `ROW_NUMBER` still numbers them 1 and 2. `RANK` gives both rank 1 and then **jumps** to rank 3. `DENSE_RANK` gives rank 1 and then rank 2, with no gap. The classic interview question "find the second highest value" needs `DENSE_RANK`: with `RANK`, nobody has rank 2.

---

## VII. Classic analytics queries

By now all the tools are in place: the right grain, JOINs that do not multiply rows, CTEs and window functions. This section puts them together for the most familiar analytics questions: the conversion funnel, cohort retention and DAU/MAU.

### 1. Conversion funnel

The question: **in June, what percentage of users who viewed a page added something to the cart, and what percentage of those bought?** The trick is to bring the event data to one row per user, with a 0/1 flag for each step. In SQLite a comparison returns 1 or 0, so `MAX(event_type = 'purchase')` means "did this user buy".

```sql
WITH flags AS (
  SELECT user_id,
         MAX(event_type = 'page_view')   AS viewed,
         MAX(event_type = 'add_to_cart') AS carted,
         MAX(event_type = 'purchase')    AS bought
  FROM events
  WHERE user_id IS NOT NULL
    AND event_date BETWEEN '2026-06-01' AND '2026-06-30'
  GROUP BY user_id
)
SELECT SUM(viewed)                       AS viewed,
       SUM(viewed AND carted)            AS carted,
       SUM(viewed AND carted AND bought) AS bought,
       ROUND(100.0 * SUM(viewed AND carted) / SUM(viewed), 1)                       AS view_to_cart_pct,
       ROUND(100.0 * SUM(viewed AND carted AND bought) / SUM(viewed AND carted), 1) AS cart_to_buy_pct
FROM flags;
```

```text
viewed  carted  bought  view_to_cart_pct  cart_to_buy_pct
------  ------  ------  ----------------  ---------------
   272     181     136              66.5             75.1
```

Counting "did the previous step and this step" guarantees the funnel never grows at a later step. This funnel ignores the order of events within the month; a stricter one would compare the timestamps of each step. Split the funnel by experiment group and you have the metric of an A/B test.

*See also:* reading the difference in conversion between two groups, in [A/B testing and causal inference](#post-a-b-testing)

### 2. Cohort retention

The manager's hardest question: **do users come back, and are later signups better than earlier ones?** Total revenue cannot answer it, because it mixes new and old users. We split users into **cohorts** by signup month, then for each cohort compute the share of users still active (at least one event) in month \(k\) after signup.

```sql
WITH m AS (
  SELECT u.user_id,
         strftime('%Y-%m', u.signup_date) AS cohort,
         (CAST(strftime('%Y', e.event_date) AS INT) - CAST(strftime('%Y', u.signup_date) AS INT)) * 12
           + CAST(strftime('%m', e.event_date) AS INT)
           - CAST(strftime('%m', u.signup_date) AS INT) AS k
  FROM users u
  JOIN events e ON e.user_id = u.user_id
)
SELECT cohort,
       COUNT(DISTINCT user_id) AS size,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN k = 1 THEN user_id END) / COUNT(DISTINCT user_id), 1) AS m1_pct,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN k = 2 THEN user_id END) / COUNT(DISTINCT user_id), 1) AS m2_pct,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN k = 3 THEN user_id END) / COUNT(DISTINCT user_id), 1) AS m3_pct
FROM m
GROUP BY cohort
ORDER BY cohort;
```

```text
cohort   size  m1_pct  m2_pct  m3_pct
-------  ----  ------  ------  ------
2026-01    71    67.6    49.3    43.7
2026-02    73    65.8    47.9    37.0
2026-03    85    62.4    43.5    29.4
2026-04    84    71.4    53.6    51.2
2026-05    89    71.9    48.3    41.6
2026-06    98    68.4    57.1    35.7
```

`CASE WHEN k = 1 THEN user_id END` returns NULL when the condition is false, and `COUNT(DISTINCT ...)` ignores NULL. This "conditional count" pattern shows up everywhere. Every user has an event on signup day (\(k = 0\)), so `COUNT(DISTINCT user_id)` is the cohort size.

Pull every \(k\) into Python, color the cells, and you get the familiar retention table. The triangle is cut off at the bottom right because the June cohort has only been observed up to month 3.

![Retention heatmap by signup-month cohort](assets/img/posts/sql-data-science/cohort-retention.svg "Figure 4. Each row is a signup-month cohort, each column is the number of months since signup. Darker cells mean a higher share of users still active. Empty cells are months not observed yet.")

After one month, 62–72% of users are still active; by month three, 29–51%. The April cohort looks best (51.2% in month three), the March cohort worst (29.4%). Should we go find out what April did differently?

Not yet. In the simulated data, user behavior does **not** depend on the signup month, and the channel mix of these two cohorts is similar. The 22-point gap is mostly noise: with 85 users, a rate around 30–50% has a 95% confidence interval about ±10 points wide, and among the 18 cells of the table a few will always stand out. Put a confidence interval around each rate before drawing conclusions.

*See also:* confidence intervals for a proportion and why small samples swing so much, in [Probability and statistical inference](#post-xac-suat-va-suy-luan)

### 3. DAU, MAU and stickiness

Another common metric is DAU/MAU: average daily active users divided by the number of users active in the month. A high ratio means users come back often.

```sql
WITH sep AS (
  SELECT DISTINCT user_id, event_date
  FROM events
  WHERE user_id IS NOT NULL
    AND event_date BETWEEN '2026-09-01' AND '2026-09-30'
)
SELECT COUNT(DISTINCT event_date)                 AS days_with_activity,
       ROUND(COUNT(*) / 30.0, 2)                  AS avg_dau,
       COUNT(DISTINCT user_id)                    AS mau,
       ROUND(100.0 * COUNT(*) / 30.0 / COUNT(DISTINCT user_id), 1) AS dau_mau_pct
FROM sep;
```

```text
days_with_activity  avg_dau  mau  dau_mau_pct
------------------  -------  ---  -----------
                30     8.77  126            7
```

The `sep` table has a grain of one user per day, so `COUNT(*)` is the total number of "user-days". I divide by **30** instead of taking `AVG` per day: a day with no active users has no rows at all, and a per-day `AVG` would skip it and inflate DAU. Every day in September had some activity here, but a query should not rely on that luck. Only about 9 of the month's 126 users visit on a given day, a DAU/MAU of 7%: shop customers come in bursts when they want to buy, not every day as on a social network.

---

## VIII. SQL for machine learning: building leak-free features

### 1. The problem

The last question: **predict who will have a completed order in Q3 (July 1 to September 30)**, so we can send discount codes to users who are unlikely to come back. Each user is one row, and the label is whether they buy in Q3.

The most important rule is **point-in-time correctness**: pick a cutoff, here July 1, 2026. Features may only be computed from data **before** the cutoff. The label may only be computed from data **after** the cutoff. In production, on July 1 the model cannot know what happens after that day.

![Timeline of features and label around the cutoff](assets/img/posts/sql-data-science/point-in-time.svg "Figure 5. Features are computed in the window before the July 1 cutoff, the label in the window after it. A leaky feature also counts orders after the cutoff, so it sees part of the label.")

### 2. The correct training table

```sql
WITH feats AS (
  SELECT u.user_id, u.channel,
         COUNT(o.order_id)                                       AS n_orders,
         COALESCE(SUM(o.amount), 0)                              AS spend,
         julianday('2026-07-01') - julianday(MAX(o.order_date))  AS days_since_last
  FROM users u
  LEFT JOIN orders o
         ON o.user_id = u.user_id
        AND o.status = 'completed'
        AND o.order_date < '2026-07-01'                          -- look at the past only
  GROUP BY u.user_id, u.channel
),
labels AS (
  SELECT DISTINCT user_id, 1 AS bought_q3
  FROM orders
  WHERE status = 'completed'
    AND order_date >= '2026-07-01' AND order_date < '2026-10-01'
)
SELECT f.*, COALESCE(l.bought_q3, 0) AS label
FROM feats f
LEFT JOIN labels l ON l.user_id = f.user_id
ORDER BY f.user_id
LIMIT 5;
```

```text
user_id  channel   n_orders  spend  days_since_last  label
-------  --------  --------  -----  ---------------  -----
      1  organic          0      0             NULL      0
      2  referral         3   2080               12      1
      3  organic          0      0             NULL      0
      4  referral         1   2400               26      0
      5  referral         1   1500               17      0
```

`days_since_last` is NULL for users who never bought before the cutoff. That is useful information, so when you feed it to a model, replace it with a large value plus a "never bought" flag rather than the mean.

### 3. The leaky version and what it costs

The leaky version is usually an accident: count **all** of a customer's orders, and compute `days_since_last` from the day the query runs (September 30) instead of from the cutoff. It is just one missing date condition. To see the cost, I measure the AUC of each feature when it alone is used to rank users (0.5 is a coin flip, 1.0 is perfect).

```python
TEMPLATE = """
SELECT COUNT(o.order_id) AS n_orders,
       julianday('{today}') - julianday(MAX(o.order_date)) AS days_since_last,
       u.user_id IN (SELECT user_id FROM orders
                     WHERE status = 'completed' AND order_date >= '2026-07-01') AS label
FROM users u
LEFT JOIN orders o ON o.user_id = u.user_id AND o.status = 'completed' {past_only}
GROUP BY u.user_id
"""
VERSIONS = {
    "leaky":         dict(today="2026-09-30", past_only=""),
    "point-in-time": dict(today="2026-07-01", past_only="AND o.order_date < '2026-07-01'"),
}

def auc(scores, labels):
    """Probability that a user with label 1 scores higher than a user with label 0."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

for name, params in VERSIONS.items():
    rows = con.execute(TEMPLATE.format(**params)).fetchall()
    n_orders = [r[0] for r in rows]
    recency = [-(r[1] if r[1] is not None else 999) for r in rows]  # more recent = higher score
    labels = [r[2] for r in rows]
    print(f"{name:>13}: AUC(n_orders) = {auc(n_orders, labels):.3f}, "
          f"AUC(recency) = {auc(recency, labels):.3f}, positives = {sum(labels)}")
```

```text
        leaky: AUC(n_orders) = 0.840, AUC(recency) = 1.000, positives = 159
point-in-time: AUC(n_orders) = 0.566, AUC(recency) = 0.661, positives = 159
```

Leaky recency reaches an AUC of 1.000, a perfect ranking, and `n_orders` rises from 0.566 to 0.840. The reason is simple: anyone who bought in Q3 has their latest purchase after July 1, and the leaky `n_orders` already counts that order. The feature is peeking at the label. On a test set split at random from the same table, the model would look excellent. On launch day, performance drops to the level of the point-in-time version.

Three habits help avoid this:

- Every feature table takes a `cutoff_date` parameter, and every JOIN into an event table has a `< cutoff_date` condition.
- Run the same query at several cutoffs (April 1, May 1, June 1...), then train on older cutoffs and test on newer ones.
- Be suspicious of any feature with a very high AUC on its own: it is often seeing the future.

*See also:* data leakage and time-based splits when evaluating models, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

*See also:* when feature distributions change between cutoffs, in [Detecting data shift: domain classifiers, PSI and case-mix shift](#post-thay-doi-mo-hinh)

---

## IX. Performance: a few basics

Once a query is correct, on real data it also has to run fast enough. SQLite runs on a single file while a data warehouse runs on hundreds of machines, but a few principles hold for both. `EXPLAIN QUERY PLAN` shows how SQLite plans to read the data:

```sql
EXPLAIN QUERY PLAN
SELECT order_date, amount FROM orders WHERE user_id = 42;
```

```text
SCAN orders
```

`SCAN` means reading the whole table to find one customer's orders. Create an index on the filter column:

```sql
CREATE INDEX idx_orders_user ON orders(user_id);

EXPLAIN QUERY PLAN
SELECT order_date, amount FROM orders WHERE user_id = 42;
```

```text
SEARCH orders USING INDEX idx_orders_user (user_id=?)
```

`SEARCH ... USING INDEX` means SQLite jumps straight to the rows it needs, like looking up a word in the index at the back of a book. But an index only helps when the condition uses **the column itself**. Wrap the column in a function and the index loses its point:

```sql
CREATE INDEX idx_orders_date ON orders(order_date);

EXPLAIN QUERY PLAN
SELECT COUNT(*) FROM orders WHERE strftime('%Y-%m', order_date) = '2026-06';
```

```text
SCAN orders USING COVERING INDEX idx_orders_date
```

```sql
EXPLAIN QUERY PLAN
SELECT COUNT(*) FROM orders WHERE order_date >= '2026-06-01' AND order_date < '2026-07-01';
```

```text
SEARCH orders USING COVERING INDEX idx_orders_date (order_date>? AND order_date<?)
```

Both read the index instead of the table, because `COUNT` only needs the `order_date` column, which the index already holds (a covering index). But the first is a `SCAN`: it reads **every** entry of the index and calls `strftime` on each one. The second is a `SEARCH`: it jumps straight to the start of the date range. That is why every date condition in this post is written as a range, `>= ... AND < ...`.

In columnar warehouses such as BigQuery or Snowflake, classic indexes matter less, but the spirit is the same:

- **Filter early**, especially on the partition column (usually a date), so you don't read the whole table.
- **Avoid `SELECT *`**: a columnar warehouse reads only the columns you name, and often charges by bytes scanned.
- **Aggregate first, JOIN later**: bring each table to the grain you need before joining; that is much cheaper than joining two large tables and aggregating afterwards.

With fewer than a thousand orders, every query here runs instantly, index or not. Timings only mean something on real data, so I don't measure them.

---

## X. Interview questions and summary

### 1. Common questions

1. **What is the logical execution order of a SELECT? How is WHERE different from HAVING?** Hint: FROM/JOIN, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT. `WHERE` filters rows before grouping, so it cannot use aggregate functions; `HAVING` filters groups.
2. **How do `COUNT(*)`, `COUNT(col)` and `COUNT(DISTINCT col)` differ?** Hint: rows, non-NULL values, distinct non-NULL values.
3. **Find each customer's latest order, or the second highest salary.** Hint: `ROW_NUMBER`, then filter `rn = 1` in the outer query; for the Nth highest value use `DENSE_RANK`.
4. **Find users who never bought. Why is `NOT IN` dangerous?** Hint: anti-join with `NOT EXISTS` or `LEFT JOIN ... IS NULL`. One NULL in the subquery makes `NOT IN` return nothing.
5. **After a JOIN, revenue doubled. Why?** Hint: fan-out from joining a "one" table to a "many" table. Aggregate to the right grain before the JOIN.
6. **In a LEFT JOIN, does a condition on the right table go in ON or WHERE?** Hint: in `ON`. Putting it in `WHERE` drops the NULL rows and turns the LEFT JOIN into an INNER JOIN.
7. **Compute cohort retention.** Hint: months elapsed since the signup month, conditional counts with `COUNT(DISTINCT CASE WHEN ...)`.
8. **Build a feature table for a churn model.** Hint: features use only data before the cutoff; the label comes from the window after it.

### 2. Summary

| Topic | Key idea | Common trap |
| --- | --- | --- |
| Execution order | WHERE before GROUP BY, SELECT near the end | Aggregates in WHERE |
| NULL | Comparing with NULL gives UNKNOWN | `= NULL`; the denominator of AVG |
| LEFT JOIN | Keeps every left row | Filtering the right table in WHERE |
| Fan-out | One-to-many JOINs multiply rows | SUM of a "one"-table column after a JOIN |
| Anti-join | NOT EXISTS | NOT IN meets NULL |
| CTE | One name per step | Unequal observation windows |
| Window function | Computes over groups, keeps rows | No tie-breaker |
| Cohort, funnel | One row per user, conditional counts | Trusting gaps on small cohorts |
| ML features | Features before the cutoff, label after | Features that see the future |
| Performance | Indexes, filter early, select few columns | Wrapping the filter column in a function |

SQL looks easy: a few English keywords, run it, get a table. The hard part is that a wrong query also gives you a table. Before I trust a number, I ask three questions: what is the grain of the table, where did the NULLs go, and was this data actually available at that point in time.
