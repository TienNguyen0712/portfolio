---
category: "ml"
date: { "vi": "11/12/2026", "en": "Dec 11, 2026" }
title: { "vi": "Học tăng cường cơ bản: từ Q-learning đến RLHF", "en": "Reinforcement learning basics: from Q-learning to RLHF" }
description: { "vi": "Học RL bằng các môi trường nhỏ tự viết bằng numpy: bandit với ε-greedy, UCB và Thompson sampling, value iteration trên mê cung 5×5, Q-learning so với SARSA bên bờ sông, lịch khám phá, ý tưởng DQN, REINFORCE và vì sao baseline giảm phương sai, rồi RLHF: reward model Bradley–Terry, PPO với phạt KL, reward hacking và DPO.", "en": "Learning RL with small environments written in numpy: bandits with ε-greedy, UCB and Thompson sampling, value iteration on a 5×5 maze, Q-learning versus SARSA by a river, exploration schedules, the idea of DQN, REINFORCE and why a baseline cuts variance, then RLHF: a Bradley–Terry reward model, PPO with a KL penalty, reward hacking and DPO." }
tags: { "vi": ["Học tăng cường", "Bandit", "Q-learning", "RLHF"], "en": ["Reinforcement learning", "Bandits", "Q-learning", "RLHF"] }
views: 2
---

## I. Học tăng cường là gì

Học có giám sát có dữ liệu và nhãn. Học tăng cường (reinforcement learning, RL) thì không ai đưa đáp án đúng, chỉ có một con số cho biết việc vừa làm tốt hay dở, và con số đó nhiều khi đến rất muộn.

Bài này dành cho bạn đã quen học có giám sát và muốn hiểu RL qua code chạy được. Mình tự viết các môi trường nhỏ bằng numpy rồi chạy thử: chọn banner, một mê cung 5×5, một con đường men bờ sông. Mọi con số trong bài đều do code in ra. Phần cuối nối tất cả vào RLHF, kỹ thuật dùng để tinh chỉnh các mô hình ngôn ngữ lớn.

### 1. Agent, môi trường và phần thưởng

**Agent** là bên ra quyết định, **môi trường** (environment) là mọi thứ còn lại. Ở mỗi bước, agent quan sát **trạng thái** \(s_t\), chọn **hành động** \(a_t\), rồi nhận **phần thưởng** \(r_{t+1}\) và trạng thái mới \(s_{t+1}\). Quy tắc chọn hành động là **policy** \(\pi(a \mid s)\): xác suất chọn \(a\) khi ở \(s\). Mục tiêu là tổng thưởng về sau, gọi là **return**:

$$
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}
$$

Hệ số chiết khấu \(\gamma \in [0, 1]\) cho biết thưởng tương lai đáng giá bao nhiêu. Với \(\gamma = 0.95\), thưởng sau 20 bước chỉ còn \(0.95^{20} \approx 0.36\) giá trị. \(\gamma\) nhỏ làm agent thiển cận, \(\gamma\) gần 1 làm agent kiên nhẫn nhưng học chậm hơn.

### 2. Khác gì học có giám sát

**Thưởng đến muộn.** Một ván cờ dài 80 nước chỉ có một tín hiệu thắng hoặc thua ở cuối. Nước nào góp công, nước nào gây lỗi? Đó là bài toán **phân bổ công trạng** (credit assignment).

**Dữ liệu do chính agent tạo ra.** Hành động hôm nay quyết định dữ liệu ngày mai. Nếu luôn chọn thứ đang có vẻ tốt nhất, agent không bao giờ biết lựa chọn khác có tốt hơn không. Đây là thế giằng co giữa **khai thác** (exploitation) và **khám phá** (exploration), và nó xuất hiện ở mọi phần của bài.

---

## II. Bandit: bài toán RL nhỏ nhất

### 1. Năm banner, một ngân sách hiển thị

Một trang thương mại điện tử có 5 mẫu banner. Mỗi khách vào, ta chọn một banner để hiện, khách click hoặc không. Tỷ lệ click thật là 10%, 12%, 14%, 16% và 20%, nhưng agent không biết.

Đây là **multi-armed bandit**: một trạng thái duy nhất, mỗi "tay kéo" (arm) là một hành động, thưởng là 1 nếu click. Không có thưởng đến muộn, chỉ còn bài toán khám phá. Thước đo chuẩn là **regret**, tổng thưởng kỳ vọng bị mất so với luôn chọn tay tốt nhất có tỷ lệ \(p^*\):

$$
\text{Regret}(T) = \sum_{t=1}^{T} \left( p^* - p_{a_t} \right)
$$

### 2. Bốn chiến lược

- **ε-greedy:** 90% chọn tay có tỷ lệ click quan sát cao nhất, 10% chọn ngẫu nhiên.
- **UCB1:** chọn tay có giới hạn trên của khoảng tin cậy cao nhất. Tay ít được thử có khoảng rộng nên được ưu tiên. Đây là nguyên tắc "lạc quan khi chưa chắc chắn":

$$
a_t = \arg\max_a \left( \hat{p}_a + \sqrt{\frac{2 \ln t}{n_a}} \right)
$$

- **Thompson sampling:** giữ một phân phối Beta cho tỷ lệ click của mỗi tay. Mỗi lượt, rút một mẫu từ từng phân phối và chọn tay có mẫu lớn nhất. Tay càng có khả năng là tốt nhất càng hay được chọn.
- **A/B test rồi chốt:** chia đều 2.000 lượt đầu cho 5 banner, sau đó dùng mãi banner thắng.

Mỗi chiến lược chạy 10.000 lượt, lặp 300 lần, mô phỏng song song bằng mảng numpy:

```
import numpy as np

p = np.array([0.10, 0.12, 0.14, 0.16, 0.20])   # tỷ lệ click thật của 5 banner, agent không biết
K, T, R = len(p), 10000, 300                    # số tay, số lượt, số lần mô phỏng lặp lại

def eps_greedy(t, n, s, rng, eps=0.1):
    greedy = (s / np.maximum(n, 1)).argmax(1)
    explore = rng.random(R) < eps
    return np.where(explore, rng.integers(0, K, R), greedy)

def ucb(t, n, s, rng):
    if t < K:
        return np.full(R, t)                    # kéo mỗi tay một lần trước
    return (s / n + np.sqrt(2 * np.log(t) / n)).argmax(1)

def thompson(t, n, s, rng):
    return rng.beta(1 + s, 1 + n - s).argmax(1) # mẫu từ posterior Beta của từng tay

def ab_then_commit(t, n, s, rng, m=2000):
    if t < m:
        return np.full(R, t % K)                # A/B test chia đều 2.000 lượt đầu
    return (s / n).argmax(1)

def simulate(policy, seed=0):
    rng = np.random.default_rng(seed)
    n, s = np.zeros((R, K)), np.zeros((R, K))   # số lần kéo, tổng thưởng của từng tay
    regret, rows = np.zeros(T), np.arange(R)
    for t in range(T):
        a = policy(t, n, s, rng)
        n[rows, a] += 1
        s[rows, a] += rng.random(R) < p[a]
        regret[t] = (p.max() - p[a]).mean()     # thưởng kỳ vọng bị mất ở lượt t
    return regret.cumsum(), n[:, -1].sum() / (R * T)

curves = {}
for name, pol in [("eps-greedy 0.1", eps_greedy), ("UCB1", ucb),
                  ("Thompson", thompson), ("A/B then commit", ab_then_commit)]:
    curves[name], share = simulate(pol)
    print(f"{name:16}: regret@1000 = {curves[name][999]:5.1f}   "
          f"regret@10000 = {curves[name][-1]:5.1f}   best arm pulled {share:.0%}")
```

```text
eps-greedy 0.1  : regret@1000 =  37.2   regret@10000 = 133.1   best arm pulled 77%
UCB1            : regret@1000 =  47.0   regret@10000 = 300.4   best arm pulled 52%
Thompson        : regret@1000 =  29.3   regret@10000 =  65.1   best arm pulled 89%
A/B then commit : regret@1000 =  56.0   regret@10000 = 115.2   best arm pulled 83%
```

![Regret tích lũy của bốn chiến lược bandit](assets/img/posts/hoc-tang-cuong/bandit-regret.svg "Hình 1. Regret tích lũy trung bình của 300 lần chạy. Thompson sampling thấp nhất. A/B test trả một khoản cố định trong 2.000 lượt đầu rồi gần như đứng yên. ε-greedy tăng đều vì luôn khám phá 10%. UCB1 khám phá quá lâu.")

### 3. Đọc kết quả

**Thompson sampling thắng rõ:** regret 65, 89% lượt hiển thị rơi vào banner tốt nhất. Lúc đầu phân phối Beta của mọi tay đều rộng nên nó thử nhiều, sau đó các tay kém bị loại dần.

**ε-greedy tăng gần như tuyến tính** vì kể cả khi đã biết tay tốt nhất, nó vẫn dành 10% lượt cho chọn ngẫu nhiên.

**UCB1 kém nhất vì khám phá quá lâu.** Phần cộng thêm \(\sqrt{2 \ln t / n_a}\) được thiết kế cho trường hợp xấu nhất của thưởng trong \([0, 1]\). Với tỷ lệ click quanh 15%, nó quá rộng: ở lượt 10.000, một tay đã thử 1.000 lần vẫn được cộng \(\sqrt{2 \ln 10000 / 1000} \approx 0.136\), gấp ba khoảng cách 0,04 giữa hai tay tốt nhất. Regret của UCB1 chỉ tăng theo \(\log T\), nhưng hằng số đứng trước có thể rất lớn. Thompson sampling tránh được vì phân phối Beta tự co theo dữ liệu thật.

**A/B test rồi chốt trả một khoản cố định:** 2.000 lượt, mỗi lượt mất trung bình \(0.20 - 0.144 = 0.056\), tổng 112. Sau khi chốt, regret gần như không tăng vì hầu hết các lần chạy chọn đúng banner.

### 4. Bandit và A/B test

Hai công cụ trả lời hai câu hỏi khác nhau. A/B test hỏi "banner nào tốt hơn, và chắc chắn đến đâu": lưu lượng chia cố định nên ước lượng không lệch, có khoảng tin cậy sạch. Bandit hỏi "làm sao mất ít click nhất trong lúc học": nó dồn lưu lượng sang tay tốt sớm, đổi lại ước lượng cho các tay kém thô và bị lệch.

Quy tắc thực dụng: cần một quyết định có thể bảo vệ (đổi trang thanh toán, đổi giá) thì làm A/B test. Có nhiều lựa chọn ngắn hạn và hiển thị lựa chọn kém tốn tiền thật (tiêu đề bài báo, banner khuyến mãi một tuần) thì dùng bandit. Thompson sampling cũng chính là cập nhật Bayes: prior Beta, dữ liệu Bernoulli, posterior Beta.

*Xem thêm:* thiết kế thí nghiệm, cỡ mẫu và suy luận nhân quả, trong bài [A/B testing và suy luận nhân quả](#post-a-b-testing)

*Xem thêm:* prior, posterior và cặp Beta–Bernoulli, trong bài [Thống kê Bayes trong thực hành](#post-thong-ke-bayes)

---

## III. MDP và phương trình Bellman

### 1. Từ bandit đến MDP

Khi hành động làm thay đổi trạng thái, ta có **quá trình quyết định Markov** (MDP): tập trạng thái, tập hành động, xác suất chuyển \(P(s' \mid s, a)\), hàm thưởng \(R(s, a, s')\) và \(\gamma\). "Markov" nghĩa là tương lai chỉ phụ thuộc trạng thái hiện tại, không phụ thuộc đường đi đến đó.

Hai đại lượng trung tâm là **hàm giá trị** \(V^\pi(s)\), return kỳ vọng khi xuất phát từ \(s\) và đi theo \(\pi\), và **hàm giá trị hành động** \(Q^\pi(s, a)\), return kỳ vọng khi làm \(a\) ở \(s\) rồi đi theo \(\pi\). Giá trị tối ưu thỏa **phương trình Bellman tối ưu**:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma V^*(s') \right]
$$

Giá trị của một ô bằng thưởng của bước tốt nhất từ ô đó cộng giá trị đã chiết khấu của ô sẽ đến. Phương trình đệ quy này biến bài toán nhìn xa thành chuỗi bài toán nhìn một bước.

### 2. Value iteration trên mê cung 5×5

Khi biết \(P\) và \(R\), **value iteration** giải phương trình Bellman: bắt đầu từ \(V = 0\), áp vế phải cho mọi ô, lặp lại tới khi \(V\) không đổi. Với \(\gamma < 1\), phép lặp này là một ánh xạ co nên luôn hội tụ về \(V^*\).

Mê cung của mình: đích G ở góc trên phải (+1), bẫy T ngay bên dưới (−1), vài ô tường, mỗi bước tốn −0,04 để agent không đi lòng vòng. Sàn trơn: đi đúng hướng 80%, trượt sang trái hoặc phải mỗi bên 10%.

```
GRID = ["....G",
        ".#..T",
        ".#...",
        "...#.",
        "S...."]                                  # G: đích +1, T: bẫy -1, #: tường
H, W = 5, 5
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]     # lên, phải, xuống, trái
ARROW = "^>v<"
STEP, SLIP, gamma = -0.04, 0.1, 0.95

def move(r, c, a):
    r2, c2 = r + ACTIONS[a][0], c + ACTIONS[a][1]
    if 0 <= r2 < H and 0 <= c2 < W and GRID[r2][c2] != "#":
        return r2, c2
    return r, c                                  # đụng tường thì đứng yên

def outcomes(r, c, a):                           # 80% đi đúng hướng, 10% trượt sang mỗi bên
    for b, pr in [(a, 1 - 2 * SLIP), ((a + 1) % 4, SLIP), ((a + 3) % 4, SLIP)]:
        r2, c2 = move(r, c, b)
        cell = GRID[r2][c2]
        reward = STEP + (1 if cell == "G" else -1 if cell == "T" else 0)
        yield pr, r2, c2, reward, cell in "GT"

V = np.zeros((H, W))
for sweep in range(1, 1000):
    Q = np.zeros((H, W, 4))
    for r in range(H):
        for c in range(W):
            if GRID[r][c] in "GT#":
                continue
            for a in range(4):
                Q[r, c, a] = sum(pr * (rew + gamma * V[r2, c2] * (not done))
                                 for pr, r2, c2, rew, done in outcomes(r, c, a))
    delta = np.abs(Q.max(2) - V).max()
    V = Q.max(2)
    if delta < 1e-6:
        break

print(f"converged after {sweep} sweeps")
for r in range(H):
    vals = "  ".join(f"{V[r, c]:5.2f}" if GRID[r][c] not in "GT#" else f"{GRID[r][c]:>5}" for c in range(W))
    pol = " ".join(ARROW[Q[r, c].argmax()] if GRID[r][c] not in "GT#" else GRID[r][c] for c in range(W))
    print(vals, "   ", pol)
```

```text
converged after 30 sweeps
 0.59   0.69   0.79   0.90      G     > > > > G
 0.50      #   0.68   0.61      T     ^ # ^ ^ T
 0.42      #   0.58   0.51   0.26     ^ # ^ < <
 0.35   0.40   0.48      #   0.20     ^ > ^ # ^
 0.28   0.33   0.39   0.32   0.24     ^ ^ ^ < <
```

![Giá trị và policy tối ưu trên mê cung 5×5](assets/img/posts/hoc-tang-cuong/grid-values.svg "Hình 2. Giá trị V(s) và hành động tối ưu ở từng ô. Giá trị tăng dần về phía đích. Các ô cạnh bẫy chọn hướng tránh xa bẫy, chấp nhận đường dài hơn.")

Giá trị hội tụ sau 30 lượt quét. Điều thú vị nằm ở các mũi tên. Ô ngay dưới bẫy không đi thẳng lên vì đó là bước vào bẫy. Ô bên trái nó cũng không đi lên, vì từ hàng trên mỗi bước vẫn có 10% trượt phải vào bẫy. Thay vào đó, góc dưới phải quay sang trái và đi vòng lên qua cột giữa. Policy tối ưu đã tính cả rủi ro trượt chân, điều mà thuật toán tìm đường ngắn nhất không làm.

---

## IV. Học không cần mô hình: Q-learning và SARSA

### 1. Temporal difference

Trong thực tế, ta hiếm khi biết \(P\) và \(R\): không ai viết được xác suất chuyển của một robot hay của hành vi khách hàng. Các phương pháp **model-free** học trực tiếp từ trải nghiệm \((s, a, r, s')\) bằng **temporal difference** (TD): sau mỗi bước, dịch \(Q(s, a)\) về phía thưởng thật vừa nhận cộng ước lượng của bước sau, với tốc độ học \(\alpha\). **Q-learning** dùng hành động tốt nhất ở trạng thái sau:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]
$$

**SARSA** dùng hành động \(a'\) mà agent thực sự sẽ làm tiếp (tên gọi đến từ bộ năm \(s, a, r, s', a'\)):

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]
$$

Khác một ký hiệu nhưng ý nghĩa khác hẳn. Q-learning là **off-policy**: nó học giá trị của policy tham lam tối ưu, dù đang hành động có khám phá. SARSA là **on-policy**: nó học giá trị của chính policy đang chạy, kể cả các bước ngẫu nhiên.

### 2. Men theo bờ sông

Mình dựng một con đường 4×10. Agent xuất phát ở góc dưới trái, đích ở góc dưới phải, giữa hai điểm là mép sông: bước xuống đó bị phạt −100 và quay về vạch xuất phát. Mỗi bước khác tốn −1. Đường ngắn nhất đi sát mép sông, dài 11 bước. Cả hai thuật toán dùng ε = 0,1 cố định, \(\alpha = 0.5\), \(\gamma = 1\), 500 episode, lặp 30 lần. Code dùng lại `ACTIONS` từ phần trước:

```
RH, RW = 4, 10                                   # bờ sông 4 x 10, xuất phát góc dưới trái
START, GOAL = (3, 0), (3, 9)                     # các ô (3,1)...(3,8) là mép sông

def river_step(s, a):
    r, c = s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1]
    r, c = min(max(r, 0), RH - 1), min(max(c, 0), RW - 1)
    if r == 3 and 0 < c < RW - 1:
        return START, -100, False                # rơi xuống sông: phạt nặng, về lại vạch xuất phát
    return (r, c), -1, (r, c) == GOAL

def run_td(method, episodes=500, alpha=0.5, eps_fn=lambda k: 0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((RH, RW, 4))
    def act(s, eps):
        return rng.integers(4) if rng.random() < eps else int(Q[s].argmax())
    returns = []
    for k in range(episodes):
        eps = eps_fn(k)
        s, G, done = START, 0, False
        a = act(s, eps)
        while not done:
            s2, rew, done = river_step(s, a)
            a2 = act(s2, eps)
            if method == "sarsa":                # dùng hành động THẬT SỰ sẽ làm tiếp theo
                target = rew + (not done) * Q[s2][a2]
            else:                                # Q-learning: dùng hành động TỐT NHẤT ở s2
                target = rew + (not done) * Q[s2].max()
            Q[s][a] += alpha * (target - Q[s][a])
            s, a, G = s2, a2, G + rew
        returns.append(G)
    return Q, np.array(returns)

def greedy_path(Q):
    s, path = START, [START]
    while s != GOAL and len(path) < 50:
        s, _, _ = river_step(s, int(Q[s].argmax()))
        path.append(s)
    return path

def show(path):
    rows = [["."] * RW for _ in range(RH)]
    for c in range(1, RW - 1):
        rows[3][c] = "~"
    for r, c in path:
        rows[r][c] = "*"
    rows[3][0], rows[3][RW - 1] = "S", "G"
    return ["".join(row) for row in rows]

runs = {m: [run_td(m, seed=i) for i in range(30)] for m in ["q", "sarsa"]}
maps = {}
for m in runs:
    online = np.mean([ret[-100:].mean() for _, ret in runs[m]])
    path = greedy_path(runs[m][0][0])
    maps[m] = show(path)
    print(f"{m:5}: online return (last 100 episodes) = {online:6.1f}, greedy path = {len(path) - 1} steps")
for row_q, row_s in zip(maps["q"], maps["sarsa"]):
    print(f"   {row_q}      {row_s}")
```

```text
q    : online return (last 100 episodes) =  -40.5, greedy path = 11 steps
sarsa: online return (last 100 episodes) =  -25.1, greedy path = 15 steps
   ..........      ...*******
   ..........      ****.....*
   **********      *........*
   S~~~~~~~~G      S~~~~~~~~G
```

![Đường đi và đường học của Q-learning và SARSA](assets/img/posts/hoc-tang-cuong/river-walk.svg "Hình 3. Trên: đường đi tham lam sau khi học. Q-learning đi sát mép sông, SARSA giữ khoảng cách an toàn. Dưới: return mỗi episode trong lúc học. SARSA kiếm được nhiều hơn vì ít khi rơi xuống sông.")

- **Q-learning** tìm ra đường tối ưu 11 bước. Nhưng trong lúc học, 10% số bước là ngẫu nhiên, và sát mép sông thì một bước ngẫu nhiên xuống dưới là mất 100 điểm. Return trung bình 100 episode cuối chỉ −40,5.
- **SARSA** biết mình sẽ còn khám phá, nên đưa rủi ro đó vào giá trị và chọn đường vòng 15 bước. Return trong lúc học là −25,1.

Thuật toán nào tốt hơn phụ thuộc vào việc bạn có trả giá cho sai lầm trong lúc học hay không. Một robot thật học trực tuyến thì mỗi lần rơi xuống sông là thiệt hại thật, và sự thận trọng của SARSA có giá trị. Nếu học trong mô phỏng rồi mới triển khai policy tham lam, Q-learning cho lời giải tốt hơn.

### 3. Lịch khám phá

Khám phá cần nhiều lúc đầu, ít về sau. Cách phổ biến là cho ε giảm dần theo episode, với một mức sàn nhỏ để agent không ngừng thử hẳn:

```
decay = lambda k: max(0.01, 0.3 * 0.99 ** k)    # ε từ 0.3 giảm dần, sàn 0.01
for m in ["q", "sarsa"]:
    res = [run_td(m, eps_fn=decay, seed=i) for i in range(30)]
    online = np.mean([ret[-100:].mean() for _, ret in res])
    steps = np.mean([len(greedy_path(Q)) - 1 for Q, _ in res])
    print(f"{m:5} + decaying eps: online return (last 100 episodes) = {online:6.1f}, "
          f"mean greedy path = {steps:.1f} steps")
```

```text
q     + decaying eps: online return (last 100 episodes) =  -13.2, mean greedy path = 11.0 steps
sarsa + decaying eps: online return (last 100 episodes) =  -15.7, mean greedy path = 16.1 steps
```

Với ε giảm từ 0,3 xuống 0,01, Q-learning vừa học được đường 11 bước vừa đạt return trong lúc học −13,2, rất gần mức tốt nhất −11. SARSA cải thiện lên −15,7 nhưng vẫn giữ đường vòng khoảng 16 bước. Về lý thuyết, nếu ε giảm về 0 và tốc độ học cũng giảm đúng cách, SARSA sẽ hội tụ về cùng lời giải. Trong 500 episode với \(\alpha\) cố định, nó chưa kịp: các ô sát sông ít được ghé nên vẫn mang "ký ức" về những lần rơi xuống. Ngoài ε-greedy còn có khám phá kiểu softmax theo \(\exp(Q/\tau)\) và khởi tạo \(Q\) lạc quan để agent tự thử mọi hành động.

---

## V. Xấp xỉ hàm: DQN và policy gradient

### 1. DQN: khi bảng Q quá lớn

Bảng \(Q\) của đường bờ sông có \(4 \times 10 \times 4 = 160\) ô. Một trò chơi với đầu vào là ảnh thì có vô số trạng thái. Giải pháp là thay bảng bằng một mạng nơ-ron \(Q_\theta(s, a)\) huấn luyện để khớp mục tiêu TD. Đó là **DQN** (Deep Q-Network), nổi tiếng khi chơi được nhiều game Atari từ ảnh màn hình. Cài đặt ngây thơ thì không hội tụ, và DQN thêm hai mẹo:

- **Replay buffer.** Các bước liên tiếp tương quan rất mạnh, trong khi gradient descent giả định dữ liệu gần độc lập. DQN lưu trải nghiệm vào một bộ nhớ lớn và bốc ngẫu nhiên mini-batch từ đó. Mỗi trải nghiệm còn được dùng lại nhiều lần.
- **Target network.** Mục tiêu \(r + \gamma \max Q(s', a')\) tính bằng chính mạng đang học sẽ dịch theo mỗi lần cập nhật, như đuổi theo cái bóng của mình. DQN tính mục tiêu bằng một bản sao "đóng băng", chỉ chép trọng số mới sau vài nghìn bước.

Đoạn dưới là minh họa PyTorch, **không chạy** trong bài, chỉ để thấy hai mẹo nằm ở đâu:

```
# Minh họa PyTorch, không chạy trong bài: một bước cập nhật DQN
import random
import torch, torch.nn as nn

q_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2))
target_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2))
target_net.load_state_dict(q_net.state_dict())  # bản sao "đóng băng"
opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)
replay = []                                       # các bộ (s, a, r, s2, done) đã trải qua

def dqn_update(batch_size=64, gamma=0.99):
    s, a, r, s2, done = map(torch.tensor, zip(*random.sample(replay, batch_size)))
    q = q_net(s.float()).gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():                         # mục tiêu lấy từ target_net, không lan gradient
        target = r + gamma * (1 - done.float()) * target_net(s2.float()).max(1).values
    loss = nn.functional.smooth_l1_loss(q, target)
    opt.zero_grad(); loss.backward(); opt.step()

# trong vòng lặp chính: thêm trải nghiệm vào replay, gọi dqn_update(),
# và cứ vài nghìn bước lại chép q_net sang target_net
```

### 2. Policy gradient và REINFORCE

Hướng khác là tham số hóa thẳng policy \(\pi_\theta(a \mid s)\) và đi theo gradient của return kỳ vọng \(J(\theta)\):

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ (G - b) \, \nabla_\theta \log \pi_\theta(a \mid s) \right]
$$

Tức là tăng xác suất của hành động vừa làm nếu return \(G\) cao hơn mức kỳ vọng \(b\), giảm nếu thấp hơn. Dùng một mẫu để ước lượng gradient này là thuật toán **REINFORCE**, nền của PPO mà ta sẽ gặp trong RLHF. \(b\) gọi là **baseline**. Nó không làm lệch gradient, vì \(\mathbb{E}[\nabla_\theta \log \pi_\theta(a)] = \sum_a \nabla_\theta \pi_\theta(a) = \nabla_\theta 1 = 0\), nhưng nó thay đổi **phương sai** rất nhiều.

### 3. Baseline giảm phương sai bao nhiêu

Mình dùng lại 5 banner với policy \(\pi = \text{softmax}(\theta)\), khi đó \(\nabla_\theta \log \pi(a) = e_a - \pi\). Ở \(\theta = 0\), mình rút 200.000 mẫu gradient một bước và đo phương sai. Mình thử thêm trường hợp mỗi lượt hiển thị đều được cộng 1 điểm cố định (shift = 1), ví dụ doanh thu cơ bản banner nào cũng mang lại; khoản này không đổi policy tối ưu. Sau đó huấn luyện REINFORCE 3.000 bước, 200 lần chạy song song:

```
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def grad_samples(theta, shift, use_baseline, n, rng):
    pi = softmax(theta)
    a = rng.choice(K, n, p=pi)
    r = (rng.random(n) < p[a]) + shift           # shift: một khoản thưởng cố định cho mọi hành động
    b = pi @ p + shift if use_baseline else 0.0  # baseline = thưởng kỳ vọng của policy hiện tại
    return (r - b)[:, None] * (np.eye(K)[a] - pi)  # (r - b) * grad log pi(a)

rng = np.random.default_rng(1)
theta = np.zeros(K)
pi = softmax(theta)
print("true gradient      :", np.round(pi * (p - pi @ p), 4))
for shift in [0, 1]:
    for use_b in [False, True]:
        g = grad_samples(theta, shift, use_b, 200_000, rng)
        print(f"shift={shift}, baseline={str(use_b):5}: mean = {np.round(g.mean(0), 4)}, "
              f"total variance = {g.var(0).sum():.4f}")

def reinforce(shift, use_baseline, steps=3000, lr=0.1, runs=200, seed=0):
    rng = np.random.default_rng(seed)
    theta, b = np.zeros((runs, K)), np.zeros(runs)   # chạy song song 200 lần huấn luyện
    for t in range(steps):
        e = np.exp(theta - theta.max(1, keepdims=True))
        pi = e / e.sum(1, keepdims=True)
        a = (pi.cumsum(1) < rng.random((runs, 1))).sum(1)  # lấy mẫu a ~ pi cho từng lần chạy
        r = (rng.random(runs) < p[a]) + shift
        adv = r - b if use_baseline else r
        theta += lr * adv[:, None] * (np.eye(K)[a] - pi)
        b += 0.01 * (r - b)                      # baseline là trung bình trượt của thưởng
    e = np.exp(theta - theta.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True))[:, -1]

for shift in [0, 1]:
    for use_b in [False, True]:
        best = reinforce(shift, use_b)
        print(f"train, shift={shift}, baseline={str(use_b):5}: P(best arm) mean = {best.mean():.2f}, "
              f"runs below 0.2 = {(best < 0.2).mean():.0%}")
```

```text
true gradient      : [-0.0088 -0.0048 -0.0008  0.0032  0.0112]
shift=0, baseline=False: mean = [-0.0089 -0.0048 -0.0004  0.0028  0.0113], total variance = 0.1153
shift=0, baseline=True : mean = [-0.0089 -0.0046 -0.0012  0.0037  0.0111], total variance = 0.0986
shift=1, baseline=False: mean = [-0.0094 -0.0046 -0.002   0.0047  0.0114], total variance = 1.1450
shift=1, baseline=True : mean = [-0.0091 -0.0046 -0.0007  0.0034  0.0109], total variance = 0.0984
train, shift=0, baseline=False: P(best arm) mean = 0.85, runs below 0.2 = 4%
train, shift=0, baseline=True : P(best arm) mean = 0.88, runs below 0.2 = 2%
train, shift=1, baseline=False: P(best arm) mean = 0.50, runs below 0.2 = 44%
train, shift=1, baseline=True : P(best arm) mean = 0.84, runs below 0.2 = 4%
```

- **Cả bốn ước lượng đều không lệch:** trung bình mẫu khớp gradient thật tới khoảng 0,001.
- **Phương sai khác nhau rất xa.** Với thưởng 0 hoặc 1, baseline giảm tổng phương sai từ 0,1153 xuống 0,0986, khoảng 15%. Khi mọi hành động được cộng 1, không baseline thì phương sai lên 1,1450, gấp gần 12 lần. Mọi hành động đều nhận thưởng dương nên đều được "khen", gradient chỉ còn là hiệu nhỏ giữa những lời khen lớn. Có baseline, phương sai về 0,0984.
- **Phương sai quyết định việc học.** Shift = 1, không baseline: sau 3.000 bước, xác suất chọn banner tốt nhất trung bình chỉ 0,50 và 44% số lần chạy còn dưới 0,2. Có baseline: 0,84 và 4%.

Trong thực tế, baseline thường là một mạng học \(V(s)\) gọi là **critic**, và \(G - V(s)\) gọi là **advantage**. Kiến trúc có cả policy và critic gọi là **actor-critic**.

---

## VI. RLHF cho mô hình ngôn ngữ

### 1. Sinh văn bản như một bài toán RL

Bài về fine-tuning đã giới thiệu ba bước của RLHF. Ở đây mình đi vào cơ chế, dùng lại những gì các phần trước đã dựng: bandit, policy gradient và baseline. Agent là mô hình, trạng thái là prompt cộng phần đã sinh, hành động là token kế tiếp, policy là phân phối token. Thưởng chỉ đến khi cả câu trả lời được chấm. Nhìn ở mức cả câu, đây gần như một **contextual bandit**: nhận prompt \(x\), sinh \(y\), nhận một điểm. Không ai chấm tay được hàng triệu câu, nên RLHF học một hàm chấm điểm từ đánh giá của con người.

![Quy trình RLHF](assets/img/posts/hoc-tang-cuong/rlhf-pipeline.svg "Hình 4. RLHF: các cặp so sánh huấn luyện reward model, sau đó PPO tối ưu policy theo reward trừ phạt KL so với mô hình tham chiếu. DPO bỏ qua reward model và vòng lặp lấy mẫu.")

### 2. Reward model và Bradley–Terry

Người chấm không giỏi cho điểm tuyệt đối, nhưng khá giỏi so sánh "A tốt hơn B". Mô hình **Bradley–Terry** giả sử mỗi câu trả lời có một điểm ẩn \(r\), và:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$

Reward model được huấn luyện bằng cách tối thiểu hóa hàm loss:

$$
\mathcal{L}_{\text{RM}} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$

Đây chính là logistic regression trên **hiệu** điểm, nên reward chỉ xác định tới một hằng số cộng. Trong thực tế, \(r\) là một LLM thay lớp cuối bằng một đầu ra vô hướng.

Để chạy được trên máy, mình tóm mỗi câu trả lời bằng 3 đặc trưng giả lập: mức hữu ích, số lỗi sai sự thật và độ dài (đơn vị 100 token). "Khẩu vị" thật của người chấm thích hữu ích, ghét lỗi, và thích độ dài vừa phải: điểm tăng tới khoảng 200 token rồi giảm. Trong dữ liệu được chấm, hầu hết câu trả lời ngắn hơn mức đó. Mình sinh 3.000 cặp so sánh rồi học một reward model tuyến tính:

```
rng = np.random.default_rng(7)

def sample_answers(n):                           # mỗi câu trả lời tóm tắt bằng 3 đặc trưng
    helpful = rng.normal(0, 1, n)                # mức hữu ích (giả lập)
    errors = rng.poisson(0.5, n)                 # số lỗi sai sự thật
    length = 0.3 + rng.exponential(0.5, n)       # độ dài, đơn vị 100 token
    return np.c_[helpful, errors, length]

def true_reward(X):                              # "khẩu vị" thật của người chấm, không ai biết
    return 0.8 * X[:, 0] - 1.2 * X[:, 1] + 1.2 * X[:, 2] - 0.3 * X[:, 2] ** 2

N = 3000
A, B = sample_answers(N), sample_answers(N)
prefer_A = rng.random(N) < 1 / (1 + np.exp(-(true_reward(A) - true_reward(B))))
X_win = np.where(prefer_A[:, None], A, B)        # câu được chọn
X_lose = np.where(prefer_A[:, None], B, A)       # câu bị loại
tr, te = slice(0, 2400), slice(2400, N)

def bt_loss(w, Xw, Xl):                          # -log sigma(r_w - r_l), r(x) = w . x
    d = (Xw - Xl) @ w
    return np.mean(np.logaddexp(0, -d))

w = np.zeros(3)
print(f"loss at w = 0      : {bt_loss(w, X_win[tr], X_lose[tr]):.4f}  (= log 2)")
for it in range(2000):                           # gradient descent trên Bradley-Terry loss
    D = X_win[tr] - X_lose[tr]
    grad = -(D * (1 / (1 + np.exp(D @ w)))[:, None]).mean(0)
    w -= 0.5 * grad
print(f"loss after training: {bt_loss(w, X_win[tr], X_lose[tr]):.4f}")
print("learned weights    :", np.round(w, 2), "(helpful, errors, length)")
acc = np.mean((X_win[te] - X_lose[te]) @ w > 0)
ceiling = np.mean(true_reward(X_win[te]) > true_reward(X_lose[te]))
print(f"held-out pairwise accuracy: {acc:.3f}   (true reward itself: {ceiling:.3f})")
```

```text
loss at w = 0      : 0.6931  (= log 2)
loss after training: 0.5066
learned weights    : [ 0.82 -1.19  0.38] (helpful, errors, length)
held-out pairwise accuracy: 0.750   (true reward itself: 0.753)
```

Loss đi từ \(\log 2 \approx 0.6931\), mức đoán bừa, xuống 0,5066. Hai trọng số đầu gần trùng khẩu vị thật (0,8 và −1,2). Trên tập kiểm tra, reward model đúng 75,0% số cặp, trong khi chính khẩu vị thật cũng chỉ đúng 75,3% vì người chấm có nhiễu. Theo mọi thước đo offline, đây là reward model gần hoàn hảo. Nhưng trọng số độ dài là +0,38: "dài hơn thì tốt hơn". Điều đó đúng trong vùng dữ liệu nó thấy, và sai ở ngoài vùng đó.

### 3. PPO và khoản phạt KL

Nếu chỉ tối đa reward, policy sẽ trôi tới những vùng reward model chưa thấy và chấm bừa. Vì vậy RLHF thêm khoản phạt độ lệch so với mô hình tham chiếu \(\pi_{\text{ref}}\) (mô hình SFT):

$$
\max_\pi \; \mathbb{E}_{y \sim \pi} \big[ r(x, y) \big] - \beta \, \mathrm{KL}\big(\pi \,\Vert\, \pi_{\text{ref}}\big)
$$

Thuật toán thường dùng là **PPO** (Proximal Policy Optimization): một policy gradient có critic ước lượng advantage \(A\), cộng một cơ chế an toàn. Tỷ số \(\rho = \pi_\theta(a \mid s) / \pi_{\text{old}}(a \mid s)\) giữa policy mới và policy lúc lấy mẫu bị **cắt** trong \([1 - \epsilon, 1 + \epsilon]\):

$$
L^{\text{CLIP}} = \mathbb{E} \Big[ \min\big( \rho A, \; \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A \big) \Big]
$$

Khi một hành động có advantage dương, ta tăng xác suất của nó, nhưng chỉ tới khi gấp 1 + ε lần lúc lấy mẫu (thường ε = 0,2); vượt quá thì gradient bằng 0. Nhờ vậy một batch được dùng cho vài bước cập nhật mà policy không nhảy quá xa vì một batch may mắn. Có hai "dây cương": KL giữ policy gần mô hình SFT trong cả quá trình, clip giữ mỗi bước cập nhật nhỏ.

### 4. Reward hacking

Mục tiêu có phạt KL ở trên có lời giải đóng:

$$
\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp\big( r(x, y) / \beta \big)
$$

Policy tối ưu lấy mô hình tham chiếu rồi tăng trọng số các câu có reward cao, mạnh hay nhẹ tùy \(\beta\). Nhờ đó mình mô phỏng được RLHF mà không cần PPO: lấy 200.000 câu trả lời từ "mô hình tham chiếu", gán trọng số theo công thức, rồi đo reward của reward model (proxy), reward thật và KL:

```
pool = sample_answers(200_000)                   # câu trả lời mà mô hình tham chiếu (SFT) hay sinh ra
r_proxy, r_true = pool @ w, true_reward(pool)

print(" beta    KL   proxy reward   true reward   mean length")
for beta in [np.inf, 2, 1, 0.5, 0.3, 0.2, 0.1, 0.05]:
    logits = r_proxy / beta if np.isfinite(beta) else np.zeros(len(pool))
    q = np.exp(logits - logits.max())
    q /= q.sum()                                 # pi*(y) ~ pi_ref(y) * exp(r(y) / beta)
    kl = np.sum(q * np.log(q * len(pool) + 1e-300))
    print(f"{beta:5}  {kl:5.2f}  {q @ r_proxy:12.2f}  {q @ r_true:12.2f}  {q @ pool[:, 2]:12.2f}")
```

```text
 beta    KL   proxy reward   true reward   mean length
  inf   0.00         -0.29          0.10          0.80
    2   0.15          0.33          0.71          0.85
    1   0.52          0.84          1.20          0.91
  0.5   1.78          1.68          2.00          1.09
  0.3   4.32          2.64          2.76          1.50
  0.2   7.30          3.38          2.99          2.18
  0.1  10.10          3.81          2.40          3.22
 0.05  11.04          3.88          1.82          3.89
```

![Reward proxy và reward thật khi policy đi xa mô hình tham chiếu](assets/img/posts/hoc-tang-cuong/reward-hacking.svg "Hình 5. Khi β giảm, policy đi xa mô hình tham chiếu (KL tăng). Reward của reward model tăng mãi, còn reward thật đạt đỉnh rồi giảm: reward hacking.")

Ở \(\beta\) lớn, proxy và reward thật cùng tăng: policy chọn câu hữu ích hơn, ít lỗi hơn. Khoảng \(\beta = 0.2\), reward thật đạt đỉnh 2,99. Sau đó proxy vẫn tăng (3,38 lên 3,88) nhưng reward thật tụt còn 1,82. Độ dài trung bình đi từ 0,80 lên 3,89, gần 400 token, gấp đôi mức người chấm thích. Policy đã tìm ra cách "rẻ" để tăng điểm: viết dài hơn.

Đây là **reward hacking**, một dạng của định luật Goodhart: khi thước đo trở thành mục tiêu, nó không còn là thước đo tốt. Trong RLHF thật, nó hiện ra thành câu trả lời dài dòng, giọng tự tin quá mức hay nịnh người dùng. Cách phòng thủ: giữ \(\beta\) đủ lớn và theo dõi KL, đánh giá định kỳ bằng người hoặc bộ chấm độc lập, đưa câu trả lời của policy mới vào dữ liệu so sánh rồi huấn luyện lại reward model, và kiểm soát các đặc trưng dễ hack như độ dài.

### 5. DPO: bỏ qua reward model

Lời giải đóng còn mở ra một lối tắt. Đảo công thức, reward được viết qua policy: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)\). Thay vào loss Bradley–Terry, \(Z(x)\) triệt tiêu vì chỉ có hiệu điểm. Kết quả là một loss chỉ phụ thuộc policy, huấn luyện thẳng trên các cặp so sánh, không cần reward model và vòng lặp lấy mẫu của PPO. Đó là **DPO**, có công thức đầy đủ trong bài về fine-tuning. DPO vẫn tối ưu cùng mục tiêu có phạt KL, nên vẫn có thể khai thác thiên lệch sẵn có trong dữ liệu so sánh, như thiên lệch về độ dài.

*Xem thêm:* SFT, công thức DPO và LoRA, trong bài [Fine-tuning LLM: Cách biến một mô hình ngôn ngữ tổng quát thành chuyên gia trong một lĩnh vực](#post-fine-tuning-llm)

---

## VII. RL trong thực tế

### 1. Dùng ở đâu, và khi nào cách đơn giản thắng

RL tỏa sáng khi có **môi trường mô phỏng rẻ** hoặc **thưởng tính được tự động**: game (AlphaGo), robot học trong mô phỏng, tối ưu hệ thống như làm mát trung tâm dữ liệu, và tinh chỉnh LLM bằng RLHF hoặc thưởng kiểm chứng được (code qua test, bài toán có đáp án). Trong sản phẩm thông thường, dạng RL phổ biến nhất là bandit: chọn tiêu đề, banner, ảnh bìa, gợi ý bằng contextual bandit. Trước khi nghĩ đến RL đầy đủ, hãy hỏi:

- **Hành động có ảnh hưởng tới trạng thái sau không?** Nếu không, đó là bandit, hoặc chỉ là dự đoán cộng một quy tắc ra quyết định.
- **Có dữ liệu "hành động đúng" từ chuyên gia không?** Nếu có, học có giám sát (behavior cloning) thường nhanh và ổn định hơn.
- **Có môi trường để thử sai không?** Nếu mỗi lần thử là một khách hàng hay bệnh nhân thật, khám phá rất đắt.
- **Một A/B test có đủ không?** Với vài lựa chọn và một quyết định dài hạn, thường là có.

### 2. Cạm bẫy

**Thiết kế reward.** Agent tối ưu đúng thứ bạn viết ra, không phải thứ bạn muốn. Thưởng cho click thì được clickbait. Hãy liệt kê những cách gian lận rẻ nhất với reward của mình trước khi agent tìm ra.

**Tốn dữ liệu.** Đường bờ sông 40 ô đã cần hàng trăm episode. Bài toán thật cần hàng triệu bước trở lên, nên thường chỉ khả thi khi có mô phỏng.

**Đánh giá offline.** Muốn đánh giá policy mới mà không triển khai, ta chỉ có log của policy cũ. Cách chuẩn là **inverse propensity scoring**: lấy trung bình thưởng trên log, mỗi mẫu nhân với \(\pi_{\text{new}}(a \mid x) / \pi_{\text{old}}(a \mid x)\). Điều này đòi hỏi policy cũ ghi lại xác suất đã chọn mỗi hành động và cho xác suất dương với mọi hành động policy mới có thể chọn. Hệ thống luôn chọn tham lam không để lại dữ liệu để đánh giá lựa chọn khác, nên hãy giữ chút ngẫu nhiên và ghi log xác suất ngay từ đầu.

**Kết quả không ổn định.** Cùng thuật toán, khác seed, kết quả có thể chênh nhiều. Hãy báo cáo trung bình trên nhiều seed, như các mô phỏng bandit và bờ sông trong bài được lặp 30 đến 300 lần.

*Xem thêm:* cross-validation và đánh giá độ ổn định của kết quả, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## VIII. Câu hỏi phỏng vấn và tóm tắt

### 1. Câu hỏi thường gặp

1. **Q-learning và SARSA khác nhau thế nào?** Gợi ý: off-policy dùng \(\max_{a'} Q(s', a')\), on-policy dùng \(Q(s', a')\) của hành động thật. Ở bờ sông, Q-learning tìm đường tối ưu nhưng trả giá khi khám phá, SARSA chọn đường an toàn.
2. **Khi nào dùng bandit thay cho A/B test?** Gợi ý: khi chi phí cơ hội trong lúc thử đáng kể và không cần ước lượng hiệu ứng chính xác.
3. **Vì sao DQN cần replay buffer và target network?** Gợi ý: phá tương quan giữa các mẫu liên tiếp, giữ mục tiêu TD ổn định.
4. **Vì sao baseline không làm lệch policy gradient?** Gợi ý: \(\mathbb{E}[\nabla \log \pi] = 0\). Nó giảm phương sai, nhất là khi mọi thưởng cùng dấu.
5. **Reward model và khoản phạt KL trong RLHF để làm gì?** Gợi ý: Bradley–Terry trên cặp so sánh, loss \(-\log \sigma(r_w - r_l)\). KL giữ policy trong vùng reward model còn đáng tin.
6. **Reward hacking là gì, phát hiện thế nào?** Gợi ý: proxy tăng nhưng chất lượng thật giảm. Theo dõi KL, đánh giá độc lập, soi các đặc trưng như độ dài.

### 2. Tóm tắt

| Chủ đề | Ý chính | Bẫy thường gặp |
| --- | --- | --- |
| Bandit | Thompson sampling tự điều chỉnh, regret thấp | UCB1 nguyên bản với thưởng hiếm |
| Bandit và A/B test | Regret thấp so với suy luận sạch | Dùng tỷ lệ từ bandit như kết quả A/B test |
| Bellman | Bài toán nhiều bước thành đệ quy một bước | Cần biết mô hình môi trường |
| Q-learning, SARSA | Off-policy so với on-policy | Quên chi phí khám phá |
| Khám phá | Giảm ε dần, giữ mức sàn | ε cố định |
| Policy gradient | Baseline giảm phương sai, không gây lệch | Bỏ baseline khi thưởng luôn dương |
| Reward model | Bradley–Terry trên cặp so sánh | Tin độ chính xác offline là đủ |
| PPO và KL | KL toàn cục, clip từng bước | \(\beta\) quá nhỏ, reward hacking |
| Đánh giá offline | Inverse propensity scoring | Log không ghi xác suất hành động |

RL nghe như học từ thử và sai. Trong thực hành, phần lớn công việc là chọn đúng thứ để thưởng, quyết định khi nào trả giá cho việc thử, và kiểm tra xem agent đang tối ưu điều bạn muốn hay chỉ là con số bạn viết ra.

<!-- EN -->

## I. What reinforcement learning is

Supervised learning has data and labels. In reinforcement learning (RL), nobody gives you the right answer. You only get a number that says whether what you just did was good or bad, and that number often arrives much later.

This post is for readers who know supervised learning and want to understand RL through code that runs. I write small environments in numpy and run them: picking banners, a 5×5 maze, and a path along a riverbank. Every number in the post is printed by the code. The last part connects all of it to RLHF, the technique used to fine-tune large language models.

### 1. Agent, environment and reward

The **agent** makes decisions, and the **environment** is everything else. At each step, the agent observes a **state** \(s_t\), picks an **action** \(a_t\), then receives a **reward** \(r_{t+1}\) and a new state \(s_{t+1}\). The rule for picking actions is the **policy** \(\pi(a \mid s)\): the probability of choosing \(a\) in \(s\). The goal is the total future reward, called the **return**:

$$
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}
$$

The discount factor \(\gamma \in [0, 1]\) says how much a future reward is worth. With \(\gamma = 0.95\), a reward 20 steps away keeps only \(0.95^{20} \approx 0.36\) of its value. A small \(\gamma\) makes the agent short-sighted. A \(\gamma\) close to 1 makes it patient but slower to learn.

### 2. How it differs from supervised learning

**Rewards arrive late.** A chess game of 80 moves has a single win or loss signal at the end. Which moves deserve the credit, and which caused the loss? This is the **credit assignment** problem.

**The agent creates its own data.** Today's action decides tomorrow's data. If the agent always picks what currently looks best, it never learns whether another option is better. This is the tension between **exploitation** and **exploration**, and it shows up in every part of the post.

---

## II. Bandits: the smallest RL problem

### 1. Five banners, one display budget

An e-commerce site has 5 banner designs. For each visitor, we pick one banner to show, and the visitor clicks or does not. The true click rates are 10%, 12%, 14%, 16% and 20%, but the agent does not know them.

This is a **multi-armed bandit**: a single state, each "arm" is an action, and the reward is 1 for a click. There is no delayed reward, so only the exploration problem is left. The standard measure is **regret**, the expected reward lost compared with always choosing the best arm, whose rate is \(p^*\):

$$
\text{Regret}(T) = \sum_{t=1}^{T} \left( p^* - p_{a_t} \right)
$$

### 2. Four strategies

- **ε-greedy:** 90% of the time, choose the arm with the highest observed click rate. 10% of the time, choose at random.
- **UCB1:** choose the arm with the highest upper confidence bound. Arms tried less often have wider intervals, so they get priority. This is the principle of "optimism under uncertainty":

$$
a_t = \arg\max_a \left( \hat{p}_a + \sqrt{\frac{2 \ln t}{n_a}} \right)
$$

- **Thompson sampling:** keep a Beta distribution for each arm's click rate. Each round, draw one sample from each distribution and choose the arm with the largest sample. The more likely an arm is to be the best, the more often it is chosen.
- **A/B test, then commit:** split the first 2,000 rounds evenly across the 5 banners, then use the winning banner forever.

Each strategy runs for 10,000 rounds, repeated 300 times, simulated in parallel with numpy arrays:

```
import numpy as np

p = np.array([0.10, 0.12, 0.14, 0.16, 0.20])   # true click rates of the 5 banners, unknown to the agent
K, T, R = len(p), 10000, 300                    # arms, rounds, repeated simulations

def eps_greedy(t, n, s, rng, eps=0.1):
    greedy = (s / np.maximum(n, 1)).argmax(1)
    explore = rng.random(R) < eps
    return np.where(explore, rng.integers(0, K, R), greedy)

def ucb(t, n, s, rng):
    if t < K:
        return np.full(R, t)                    # pull each arm once first
    return (s / n + np.sqrt(2 * np.log(t) / n)).argmax(1)

def thompson(t, n, s, rng):
    return rng.beta(1 + s, 1 + n - s).argmax(1) # sample from each arm's Beta posterior

def ab_then_commit(t, n, s, rng, m=2000):
    if t < m:
        return np.full(R, t % K)                # A/B test: split the first 2,000 rounds evenly
    return (s / n).argmax(1)

def simulate(policy, seed=0):
    rng = np.random.default_rng(seed)
    n, s = np.zeros((R, K)), np.zeros((R, K))   # pulls and total reward per arm
    regret, rows = np.zeros(T), np.arange(R)
    for t in range(T):
        a = policy(t, n, s, rng)
        n[rows, a] += 1
        s[rows, a] += rng.random(R) < p[a]
        regret[t] = (p.max() - p[a]).mean()     # expected reward lost in round t
    return regret.cumsum(), n[:, -1].sum() / (R * T)

curves = {}
for name, pol in [("eps-greedy 0.1", eps_greedy), ("UCB1", ucb),
                  ("Thompson", thompson), ("A/B then commit", ab_then_commit)]:
    curves[name], share = simulate(pol)
    print(f"{name:16}: regret@1000 = {curves[name][999]:5.1f}   "
          f"regret@10000 = {curves[name][-1]:5.1f}   best arm pulled {share:.0%}")
```

```text
eps-greedy 0.1  : regret@1000 =  37.2   regret@10000 = 133.1   best arm pulled 77%
UCB1            : regret@1000 =  47.0   regret@10000 = 300.4   best arm pulled 52%
Thompson        : regret@1000 =  29.3   regret@10000 =  65.1   best arm pulled 89%
A/B then commit : regret@1000 =  56.0   regret@10000 = 115.2   best arm pulled 83%
```

![Cumulative regret of four bandit strategies](assets/img/posts/hoc-tang-cuong/bandit-regret.svg "Figure 1. Mean cumulative regret over 300 runs. Thompson sampling is lowest. The A/B test pays a fixed price in the first 2,000 rounds and then barely moves. ε-greedy grows steadily because it always explores 10%. UCB1 explores for too long.")

### 3. Reading the results

**Thompson sampling wins clearly:** a regret of 65, with 89% of impressions going to the best banner. At first every arm's Beta distribution is wide, so it tries a lot, and then the weak arms are phased out.

**ε-greedy grows almost linearly**, because even once it knows the best arm, it still spends 10% of rounds on random choices.

**UCB1 is the worst because it explores for too long.** The bonus \(\sqrt{2 \ln t / n_a}\) is designed for the worst case of rewards in \([0, 1]\). With click rates around 15%, it is far too wide: at round 10,000, an arm tried 1,000 times still gets \(\sqrt{2 \ln 10000 / 1000} \approx 0.136\), three times the gap of 0.04 between the two best arms. UCB1's regret grows only like \(\log T\), but the constant in front can be very large. Thompson sampling avoids this because the Beta distribution shrinks with the real data.

**The A/B test then commit pays a fixed price:** 2,000 rounds, each losing \(0.20 - 0.144 = 0.056\) on average, for 112 in total. After it commits, regret hardly grows, because almost every run picked the right banner.

### 4. Bandits and A/B tests

The two tools answer different questions. An A/B test asks "which banner is better, and how sure are we": traffic is split in fixed proportions, so the estimates are unbiased and the confidence intervals are clean. A bandit asks "how do we lose the fewest clicks while learning": it moves traffic to the good arm early, and in exchange its estimates for the weak arms are rough and biased.

A practical rule: when you need a decision you can defend (a new checkout page, a price change), run an A/B test. When there are many short-lived options and showing a weak one costs real money (news headlines, a one-week promotional banner), use a bandit. Thompson sampling is also plain Bayesian updating: a Beta prior, Bernoulli data, a Beta posterior.

*See also:* experiment design, sample size and causal inference, in [A/B testing and causal inference](#post-a-b-testing)

*See also:* priors, posteriors and the Beta–Bernoulli pair, in [Bayesian statistics in practice](#post-thong-ke-bayes)

---

## III. MDPs and the Bellman equation

### 1. From bandits to MDPs

When actions change the state, we have a **Markov decision process** (MDP): a set of states, a set of actions, transition probabilities \(P(s' \mid s, a)\), a reward function \(R(s, a, s')\) and \(\gamma\). "Markov" means the future depends only on the current state, not on the path that led there.

The two central quantities are the **value function** \(V^\pi(s)\), the expected return when starting from \(s\) and following \(\pi\), and the **action-value function** \(Q^\pi(s, a)\), the expected return when taking \(a\) in \(s\) and then following \(\pi\). The optimal values satisfy the **Bellman optimality equation**:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma V^*(s') \right]
$$

The value of a cell is the reward of the best step from that cell plus the discounted value of the cell it leads to. This recursive equation turns a long-horizon problem into a chain of one-step problems.

### 2. Value iteration on a 5×5 maze

When \(P\) and \(R\) are known, **value iteration** solves the Bellman equation: start from \(V = 0\), apply the right-hand side to every cell, and repeat until \(V\) stops changing. For \(\gamma < 1\) this update is a contraction, so it always converges to \(V^*\).

My maze: a goal G in the top-right corner (+1), a trap T right below it (−1), a few wall cells, and a cost of −0.04 per step so the agent does not wander. The floor is slippery: the agent moves as intended 80% of the time and slips left or right 10% each.

```
GRID = ["....G",
        ".#..T",
        ".#...",
        "...#.",
        "S...."]                                  # G: goal +1, T: trap -1, #: wall
H, W = 5, 5
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]     # up, right, down, left
ARROW = "^>v<"
STEP, SLIP, gamma = -0.04, 0.1, 0.95

def move(r, c, a):
    r2, c2 = r + ACTIONS[a][0], c + ACTIONS[a][1]
    if 0 <= r2 < H and 0 <= c2 < W and GRID[r2][c2] != "#":
        return r2, c2
    return r, c                                  # bumping into a wall means staying put

def outcomes(r, c, a):                           # 80% as intended, 10% slip to each side
    for b, pr in [(a, 1 - 2 * SLIP), ((a + 1) % 4, SLIP), ((a + 3) % 4, SLIP)]:
        r2, c2 = move(r, c, b)
        cell = GRID[r2][c2]
        reward = STEP + (1 if cell == "G" else -1 if cell == "T" else 0)
        yield pr, r2, c2, reward, cell in "GT"

V = np.zeros((H, W))
for sweep in range(1, 1000):
    Q = np.zeros((H, W, 4))
    for r in range(H):
        for c in range(W):
            if GRID[r][c] in "GT#":
                continue
            for a in range(4):
                Q[r, c, a] = sum(pr * (rew + gamma * V[r2, c2] * (not done))
                                 for pr, r2, c2, rew, done in outcomes(r, c, a))
    delta = np.abs(Q.max(2) - V).max()
    V = Q.max(2)
    if delta < 1e-6:
        break

print(f"converged after {sweep} sweeps")
for r in range(H):
    vals = "  ".join(f"{V[r, c]:5.2f}" if GRID[r][c] not in "GT#" else f"{GRID[r][c]:>5}" for c in range(W))
    pol = " ".join(ARROW[Q[r, c].argmax()] if GRID[r][c] not in "GT#" else GRID[r][c] for c in range(W))
    print(vals, "   ", pol)
```

```text
converged after 30 sweeps
 0.59   0.69   0.79   0.90      G     > > > > G
 0.50      #   0.68   0.61      T     ^ # ^ ^ T
 0.42      #   0.58   0.51   0.26     ^ # ^ < <
 0.35   0.40   0.48      #   0.20     ^ > ^ # ^
 0.28   0.33   0.39   0.32   0.24     ^ ^ ^ < <
```

![Values and the optimal policy on the 5×5 maze](assets/img/posts/hoc-tang-cuong/grid-values.svg "Figure 2. The value V(s) and the optimal action in each cell. Values rise toward the goal. Cells next to the trap pick directions away from it and accept a longer route.")

The values converge after 30 sweeps. The interesting part is the arrows. The cell right below the trap does not go straight up, because that is a step into the trap. The cell to its left does not go up either, because from the row above every step still has a 10% chance of slipping right into the trap. Instead, the bottom-right corner turns left and goes around through the middle column. The optimal policy has priced in the risk of slipping, which a shortest-path algorithm would not do.

---

## IV. Model-free learning: Q-learning and SARSA

### 1. Temporal difference

In practice we rarely know \(P\) and \(R\): nobody can write down the transition probabilities of a robot or of customer behavior. **Model-free** methods learn directly from experience \((s, a, r, s')\) with **temporal difference** (TD) learning: after each step, move \(Q(s, a)\) toward the real reward just received plus the estimate for the next step, with learning rate \(\alpha\). **Q-learning** uses the best action in the next state:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]
$$

**SARSA** uses the action \(a'\) that the agent will actually take next (the name comes from the five-tuple \(s, a, r, s', a'\)):

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]
$$

One symbol apart, but the meaning is quite different. Q-learning is **off-policy**: it learns the value of the optimal greedy policy, even while acting with exploration. SARSA is **on-policy**: it learns the value of the policy that is actually running, random steps included.

### 2. Walking along the river

I built a 4×10 path. The agent starts in the bottom-left corner and the goal is in the bottom-right corner, with the river edge in between: stepping there costs −100 and sends the agent back to the start. Every other step costs −1. The shortest path hugs the river edge and takes 11 steps. Both algorithms use a fixed ε = 0.1, \(\alpha = 0.5\), \(\gamma = 1\), 500 episodes, repeated 30 times. The code reuses `ACTIONS` from the previous part:

```
RH, RW = 4, 10                                   # 4 x 10 riverbank, start in the bottom-left corner
START, GOAL = (3, 0), (3, 9)                     # cells (3,1)...(3,8) are the river edge

def river_step(s, a):
    r, c = s[0] + ACTIONS[a][0], s[1] + ACTIONS[a][1]
    r, c = min(max(r, 0), RH - 1), min(max(c, 0), RW - 1)
    if r == 3 and 0 < c < RW - 1:
        return START, -100, False                # fell into the river: big penalty, back to the start
    return (r, c), -1, (r, c) == GOAL

def run_td(method, episodes=500, alpha=0.5, eps_fn=lambda k: 0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((RH, RW, 4))
    def act(s, eps):
        return rng.integers(4) if rng.random() < eps else int(Q[s].argmax())
    returns = []
    for k in range(episodes):
        eps = eps_fn(k)
        s, G, done = START, 0, False
        a = act(s, eps)
        while not done:
            s2, rew, done = river_step(s, a)
            a2 = act(s2, eps)
            if method == "sarsa":                # use the action that will ACTUALLY be taken next
                target = rew + (not done) * Q[s2][a2]
            else:                                # Q-learning: use the BEST action in s2
                target = rew + (not done) * Q[s2].max()
            Q[s][a] += alpha * (target - Q[s][a])
            s, a, G = s2, a2, G + rew
        returns.append(G)
    return Q, np.array(returns)

def greedy_path(Q):
    s, path = START, [START]
    while s != GOAL and len(path) < 50:
        s, _, _ = river_step(s, int(Q[s].argmax()))
        path.append(s)
    return path

def show(path):
    rows = [["."] * RW for _ in range(RH)]
    for c in range(1, RW - 1):
        rows[3][c] = "~"
    for r, c in path:
        rows[r][c] = "*"
    rows[3][0], rows[3][RW - 1] = "S", "G"
    return ["".join(row) for row in rows]

runs = {m: [run_td(m, seed=i) for i in range(30)] for m in ["q", "sarsa"]}
maps = {}
for m in runs:
    online = np.mean([ret[-100:].mean() for _, ret in runs[m]])
    path = greedy_path(runs[m][0][0])
    maps[m] = show(path)
    print(f"{m:5}: online return (last 100 episodes) = {online:6.1f}, greedy path = {len(path) - 1} steps")
for row_q, row_s in zip(maps["q"], maps["sarsa"]):
    print(f"   {row_q}      {row_s}")
```

```text
q    : online return (last 100 episodes) =  -40.5, greedy path = 11 steps
sarsa: online return (last 100 episodes) =  -25.1, greedy path = 15 steps
   ..........      ...*******
   ..........      ****.....*
   **********      *........*
   S~~~~~~~~G      S~~~~~~~~G
```

![Paths and learning curves of Q-learning and SARSA](assets/img/posts/hoc-tang-cuong/river-walk.svg "Figure 3. Top: the greedy paths after learning. Q-learning hugs the river edge, SARSA keeps a safety margin. Bottom: the return per episode during learning. SARSA earns more because it rarely falls into the river.")

- **Q-learning** finds the optimal 11-step path. But during learning, 10% of steps are random, and next to the river one random step down costs 100 points. Its mean return over the last 100 episodes is only −40.5.
- **SARSA** knows it will keep exploring, so it builds that risk into its values and chooses a 15-step detour. Its return during learning is −25.1.

Which algorithm is better depends on whether you pay for mistakes made while learning. A real robot learning online suffers real damage every time it falls in, and SARSA's caution has value. If you learn in simulation and only deploy the greedy policy afterwards, Q-learning gives the better solution.

### 3. Exploration schedules

Exploration is needed a lot at the start and little later on. The common fix is to let ε decay with the episode number, with a small floor so the agent never stops trying completely:

```
decay = lambda k: max(0.01, 0.3 * 0.99 ** k)    # ε decays from 0.3, floor 0.01
for m in ["q", "sarsa"]:
    res = [run_td(m, eps_fn=decay, seed=i) for i in range(30)]
    online = np.mean([ret[-100:].mean() for _, ret in res])
    steps = np.mean([len(greedy_path(Q)) - 1 for Q, _ in res])
    print(f"{m:5} + decaying eps: online return (last 100 episodes) = {online:6.1f}, "
          f"mean greedy path = {steps:.1f} steps")
```

```text
q     + decaying eps: online return (last 100 episodes) =  -13.2, mean greedy path = 11.0 steps
sarsa + decaying eps: online return (last 100 episodes) =  -15.7, mean greedy path = 16.1 steps
```

With ε decaying from 0.3 to 0.01, Q-learning both learns the 11-step path and reaches a return of −13.2 during learning, very close to the best possible −11. SARSA improves to −15.7 but keeps a detour of about 16 steps. In theory, if ε decays to 0 and the learning rate also decays properly, SARSA converges to the same solution. In 500 episodes with a fixed \(\alpha\), it has not had time: the cells next to the river are rarely visited, so they still carry the "memory" of falling in. Besides ε-greedy, there is softmax exploration with probabilities proportional to \(\exp(Q/\tau)\), and optimistic initialization of \(Q\), which makes the agent try every action on its own.

---

## V. Function approximation: DQN and policy gradients

### 1. DQN: when the Q-table is too big

The Q-table of the river path has \(4 \times 10 \times 4 = 160\) entries. A game with image input has a practically endless number of states. The solution is to replace the table with a neural network \(Q_\theta(s, a)\) trained to match the TD target. That is **DQN** (Deep Q-Network), famous for playing many Atari games from screen pixels. Done naively it does not converge, and DQN adds two tricks:

- **Replay buffer.** Consecutive steps are strongly correlated, while gradient descent assumes nearly independent data. DQN stores experience in a large memory and draws random mini-batches from it. Each experience is also reused many times.
- **Target network.** A target \(r + \gamma \max Q(s', a')\) computed with the network being trained moves with every update, like chasing your own shadow. DQN computes the target with a "frozen" copy and copies the new weights over only every few thousand steps.

The block below is a PyTorch illustration that is **not run** in this post. It only shows where the two tricks sit:

```
# PyTorch illustration, not run in this post: one DQN update step
import random
import torch, torch.nn as nn

q_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2))
target_net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2))
target_net.load_state_dict(q_net.state_dict())  # a "frozen" copy
opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)
replay = []                                       # experienced (s, a, r, s2, done) tuples

def dqn_update(batch_size=64, gamma=0.99):
    s, a, r, s2, done = map(torch.tensor, zip(*random.sample(replay, batch_size)))
    q = q_net(s.float()).gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():                         # target comes from target_net, no gradient flows
        target = r + gamma * (1 - done.float()) * target_net(s2.float()).max(1).values
    loss = nn.functional.smooth_l1_loss(q, target)
    opt.zero_grad(); loss.backward(); opt.step()

# in the main loop: add experience to replay, call dqn_update(),
# and every few thousand steps copy q_net into target_net
```

### 2. Policy gradients and REINFORCE

Another route is to parameterize the policy \(\pi_\theta(a \mid s)\) directly and follow the gradient of the expected return \(J(\theta)\):

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ (G - b) \, \nabla_\theta \log \pi_\theta(a \mid s) \right]
$$

That is: raise the probability of the action just taken if the return \(G\) is above the expected level \(b\), and lower it if it is below. Estimating this gradient from a single sample is the **REINFORCE** algorithm, the basis of the PPO we will meet in RLHF. \(b\) is called the **baseline**. It does not bias the gradient, because \(\mathbb{E}[\nabla_\theta \log \pi_\theta(a)] = \sum_a \nabla_\theta \pi_\theta(a) = \nabla_\theta 1 = 0\), but it changes the **variance** a lot.

### 3. How much a baseline reduces variance

I reuse the 5 banners with a policy \(\pi = \text{softmax}(\theta)\), for which \(\nabla_\theta \log \pi(a) = e_a - \pi\). At \(\theta = 0\), I draw 200,000 one-step gradient samples and measure the variance. I also try a case where every impression earns a fixed extra point (shift = 1), for example a base revenue every banner brings in; this does not change the optimal policy. Then I train REINFORCE for 3,000 steps, with 200 runs in parallel:

```
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def grad_samples(theta, shift, use_baseline, n, rng):
    pi = softmax(theta)
    a = rng.choice(K, n, p=pi)
    r = (rng.random(n) < p[a]) + shift           # shift: a fixed reward added to every action
    b = pi @ p + shift if use_baseline else 0.0  # baseline = expected reward of the current policy
    return (r - b)[:, None] * (np.eye(K)[a] - pi)  # (r - b) * grad log pi(a)

rng = np.random.default_rng(1)
theta = np.zeros(K)
pi = softmax(theta)
print("true gradient      :", np.round(pi * (p - pi @ p), 4))
for shift in [0, 1]:
    for use_b in [False, True]:
        g = grad_samples(theta, shift, use_b, 200_000, rng)
        print(f"shift={shift}, baseline={str(use_b):5}: mean = {np.round(g.mean(0), 4)}, "
              f"total variance = {g.var(0).sum():.4f}")

def reinforce(shift, use_baseline, steps=3000, lr=0.1, runs=200, seed=0):
    rng = np.random.default_rng(seed)
    theta, b = np.zeros((runs, K)), np.zeros(runs)   # 200 training runs in parallel
    for t in range(steps):
        e = np.exp(theta - theta.max(1, keepdims=True))
        pi = e / e.sum(1, keepdims=True)
        a = (pi.cumsum(1) < rng.random((runs, 1))).sum(1)  # sample a ~ pi for each run
        r = (rng.random(runs) < p[a]) + shift
        adv = r - b if use_baseline else r
        theta += lr * adv[:, None] * (np.eye(K)[a] - pi)
        b += 0.01 * (r - b)                      # baseline is a running average of the reward
    e = np.exp(theta - theta.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True))[:, -1]

for shift in [0, 1]:
    for use_b in [False, True]:
        best = reinforce(shift, use_b)
        print(f"train, shift={shift}, baseline={str(use_b):5}: P(best arm) mean = {best.mean():.2f}, "
              f"runs below 0.2 = {(best < 0.2).mean():.0%}")
```

```text
true gradient      : [-0.0088 -0.0048 -0.0008  0.0032  0.0112]
shift=0, baseline=False: mean = [-0.0089 -0.0048 -0.0004  0.0028  0.0113], total variance = 0.1153
shift=0, baseline=True : mean = [-0.0089 -0.0046 -0.0012  0.0037  0.0111], total variance = 0.0986
shift=1, baseline=False: mean = [-0.0094 -0.0046 -0.002   0.0047  0.0114], total variance = 1.1450
shift=1, baseline=True : mean = [-0.0091 -0.0046 -0.0007  0.0034  0.0109], total variance = 0.0984
train, shift=0, baseline=False: P(best arm) mean = 0.85, runs below 0.2 = 4%
train, shift=0, baseline=True : P(best arm) mean = 0.88, runs below 0.2 = 2%
train, shift=1, baseline=False: P(best arm) mean = 0.50, runs below 0.2 = 44%
train, shift=1, baseline=True : P(best arm) mean = 0.84, runs below 0.2 = 4%
```

- **All four estimates are unbiased:** the sample means match the true gradient to about 0.001.
- **The variances are very different.** With rewards of 0 or 1, the baseline lowers the total variance from 0.1153 to 0.0986, about 15%. When every action gets an extra 1, the variance without a baseline rises to 1.1450, almost 12 times higher. Every action gets a positive reward, so every action gets "praised", and the gradient is only a small difference between large amounts of praise. With a baseline, the variance goes back to 0.0984.
- **Variance decides learning.** Shift = 1, no baseline: after 3,000 steps, the probability of picking the best banner averages only 0.50, and 44% of runs are still below 0.2. With a baseline: 0.84 and 4%.

In practice, the baseline is usually a learned network \(V(s)\) called the **critic**, and \(G - V(s)\) is called the **advantage**. An architecture with both a policy and a critic is called **actor-critic**.

---

## VI. RLHF for language models

### 1. Text generation as an RL problem

The fine-tuning post introduced the three steps of RLHF. Here I go into the mechanics, reusing what the earlier parts built: bandits, policy gradients and baselines. The agent is the model, the state is the prompt plus the text generated so far, the action is the next token, and the policy is the token distribution. The reward arrives only when the whole answer is scored. Seen at the level of whole answers, this is almost a **contextual bandit**: receive a prompt \(x\), generate \(y\), receive a score. Nobody can score millions of answers by hand, so RLHF learns a scoring function from human judgements.

![The RLHF pipeline](assets/img/posts/hoc-tang-cuong/rlhf-pipeline.svg "Figure 4. RLHF: preference pairs train a reward model, then PPO optimizes the policy for the reward minus a KL penalty to the reference model. DPO skips the reward model and the sampling loop.")

### 2. The reward model and Bradley–Terry

Raters are not good at absolute scores, but they are fairly good at comparisons like "A is better than B". The **Bradley–Terry** model assumes each answer has a hidden score \(r\), and:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$

The reward model is trained by minimizing the loss:

$$
\mathcal{L}_{\text{RM}} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$

This is just logistic regression on the score **difference**, so the reward is identified only up to an additive constant. In practice, \(r\) is an LLM whose last layer is replaced by a single scalar output.

To make this runnable on a laptop, I summarize each answer with 3 simulated features: helpfulness, the number of factual errors, and length (in units of 100 tokens). The raters' true "taste" likes helpfulness, dislikes errors, and likes a moderate length: the score rises up to about 200 tokens and then falls. In the rated data, most answers are shorter than that. I generate 3,000 comparison pairs and learn a linear reward model:

```
rng = np.random.default_rng(7)

def sample_answers(n):                           # each answer summarized by 3 features
    helpful = rng.normal(0, 1, n)                # helpfulness (simulated)
    errors = rng.poisson(0.5, n)                 # number of factual errors
    length = 0.3 + rng.exponential(0.5, n)       # length, in units of 100 tokens
    return np.c_[helpful, errors, length]

def true_reward(X):                              # the raters' true "taste", unknown to everyone
    return 0.8 * X[:, 0] - 1.2 * X[:, 1] + 1.2 * X[:, 2] - 0.3 * X[:, 2] ** 2

N = 3000
A, B = sample_answers(N), sample_answers(N)
prefer_A = rng.random(N) < 1 / (1 + np.exp(-(true_reward(A) - true_reward(B))))
X_win = np.where(prefer_A[:, None], A, B)        # chosen answer
X_lose = np.where(prefer_A[:, None], B, A)       # rejected answer
tr, te = slice(0, 2400), slice(2400, N)

def bt_loss(w, Xw, Xl):                          # -log sigma(r_w - r_l), r(x) = w . x
    d = (Xw - Xl) @ w
    return np.mean(np.logaddexp(0, -d))

w = np.zeros(3)
print(f"loss at w = 0      : {bt_loss(w, X_win[tr], X_lose[tr]):.4f}  (= log 2)")
for it in range(2000):                           # gradient descent on the Bradley-Terry loss
    D = X_win[tr] - X_lose[tr]
    grad = -(D * (1 / (1 + np.exp(D @ w)))[:, None]).mean(0)
    w -= 0.5 * grad
print(f"loss after training: {bt_loss(w, X_win[tr], X_lose[tr]):.4f}")
print("learned weights    :", np.round(w, 2), "(helpful, errors, length)")
acc = np.mean((X_win[te] - X_lose[te]) @ w > 0)
ceiling = np.mean(true_reward(X_win[te]) > true_reward(X_lose[te]))
print(f"held-out pairwise accuracy: {acc:.3f}   (true reward itself: {ceiling:.3f})")
```

```text
loss at w = 0      : 0.6931  (= log 2)
loss after training: 0.5066
learned weights    : [ 0.82 -1.19  0.38] (helpful, errors, length)
held-out pairwise accuracy: 0.750   (true reward itself: 0.753)
```

The loss goes from \(\log 2 \approx 0.6931\), the level of random guessing, down to 0.5066. The first two weights almost match the true taste (0.8 and −1.2). On the held-out set, the reward model gets 75.0% of pairs right, while the true taste itself gets only 75.3%, because raters are noisy. By every offline measure, this is a nearly perfect reward model. But the length weight is +0.38: "longer is better". That is true in the region of data it has seen, and false outside it.

### 3. PPO and the KL penalty

If we only maximized the reward, the policy would drift into regions the reward model has never seen and scores at random. So RLHF adds a penalty for moving away from the reference model \(\pi_{\text{ref}}\) (the SFT model):

$$
\max_\pi \; \mathbb{E}_{y \sim \pi} \big[ r(x, y) \big] - \beta \, \mathrm{KL}\big(\pi \,\Vert\, \pi_{\text{ref}}\big)
$$

The usual algorithm is **PPO** (Proximal Policy Optimization): a policy gradient with a critic that estimates the advantage \(A\), plus a safety mechanism. The ratio \(\rho = \pi_\theta(a \mid s) / \pi_{\text{old}}(a \mid s)\) between the new policy and the policy that collected the samples is **clipped** to \([1 - \epsilon, 1 + \epsilon]\):

$$
L^{\text{CLIP}} = \mathbb{E} \Big[ \min\big( \rho A, \; \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A \big) \Big]
$$

When an action has a positive advantage, we raise its probability, but only until it is 1 + ε times what it was when sampled (usually ε = 0.2); beyond that, the gradient is 0. This way one batch can be used for several update steps without the policy jumping too far because of one lucky batch. There are two "reins": the KL term keeps the policy near the SFT model over the whole run, and the clip keeps each update small.

### 4. Reward hacking

The KL-penalized objective above has a closed-form solution:

$$
\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp\big( r(x, y) / \beta \big)
$$

The optimal policy takes the reference model and up-weights high-reward answers, more or less strongly depending on \(\beta\). This lets me simulate RLHF without PPO: take 200,000 answers from the "reference model", weight them by the formula, and measure the reward-model reward (the proxy), the true reward and the KL:

```
pool = sample_answers(200_000)                   # answers the reference (SFT) model tends to produce
r_proxy, r_true = pool @ w, true_reward(pool)

print(" beta    KL   proxy reward   true reward   mean length")
for beta in [np.inf, 2, 1, 0.5, 0.3, 0.2, 0.1, 0.05]:
    logits = r_proxy / beta if np.isfinite(beta) else np.zeros(len(pool))
    q = np.exp(logits - logits.max())
    q /= q.sum()                                 # pi*(y) ~ pi_ref(y) * exp(r(y) / beta)
    kl = np.sum(q * np.log(q * len(pool) + 1e-300))
    print(f"{beta:5}  {kl:5.2f}  {q @ r_proxy:12.2f}  {q @ r_true:12.2f}  {q @ pool[:, 2]:12.2f}")
```

```text
 beta    KL   proxy reward   true reward   mean length
  inf   0.00         -0.29          0.10          0.80
    2   0.15          0.33          0.71          0.85
    1   0.52          0.84          1.20          0.91
  0.5   1.78          1.68          2.00          1.09
  0.3   4.32          2.64          2.76          1.50
  0.2   7.30          3.38          2.99          2.18
  0.1  10.10          3.81          2.40          3.22
 0.05  11.04          3.88          1.82          3.89
```

![Proxy reward and true reward as the policy moves away from the reference model](assets/img/posts/hoc-tang-cuong/reward-hacking.svg "Figure 5. As β falls, the policy moves away from the reference model (KL rises). The reward model's reward keeps rising, while the true reward peaks and then falls: reward hacking.")

At large \(\beta\), the proxy and the true reward rise together: the policy picks answers that are more helpful and have fewer errors. Around \(\beta = 0.2\), the true reward peaks at 2.99. After that the proxy keeps rising (from 3.38 to 3.88) but the true reward drops to 1.82. The mean length goes from 0.80 to 3.89, close to 400 tokens, twice the length raters like. The policy has found a "cheap" way to raise its score: write longer.

This is **reward hacking**, a form of Goodhart's law: when a measure becomes a target, it stops being a good measure. In real RLHF it shows up as verbose answers, overconfident tone or flattering the user. Defenses: keep \(\beta\) large enough and monitor the KL, evaluate regularly with people or an independent grader, add the new policy's answers to the comparison data and retrain the reward model, and control easily hacked features such as length.

### 5. DPO: skipping the reward model

The closed-form solution also opens a shortcut. Inverting it writes the reward through the policy: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)\). Plugged into the Bradley–Terry loss, \(Z(x)\) cancels because only score differences appear. The result is a loss that depends only on the policy and is trained directly on the comparison pairs, with no reward model and no PPO sampling loop. That is **DPO**, whose full formula is in the fine-tuning post. DPO still optimizes the same KL-penalized objective, so it can still exploit biases already present in the comparison data, such as a bias toward length.

*See also:* SFT, the DPO formula and LoRA, in [Fine-tuning LLMs: turning a general language model into a domain specialist](#post-fine-tuning-llm)

---

## VII. RL in practice

### 1. Where it is used, and when simpler methods win

RL shines when there is a **cheap simulator** or **a reward that can be computed automatically**: games (AlphaGo), robots trained in simulation, system optimization such as data-center cooling, and fine-tuning LLMs with RLHF or verifiable rewards (code that passes tests, problems with a known answer). In ordinary products, the most common form of RL is the bandit: choosing headlines, banners, thumbnails, and recommendations with contextual bandits. Before reaching for full RL, ask:

- **Does the action affect the next state?** If not, it is a bandit, or just a prediction plus a decision rule.
- **Is there expert data on "the right action"?** If so, supervised learning (behavior cloning) is usually faster and more stable.
- **Is there an environment to experiment in?** If every try is a real customer or patient, exploration is very expensive.
- **Would an A/B test be enough?** With a few options and a long-term decision, it usually is.

### 2. Pitfalls

**Reward design.** The agent optimizes exactly what you wrote, not what you meant. Reward clicks and you get clickbait. List the cheapest ways to game your reward before the agent finds them.

**Sample inefficiency.** The 40-cell river path already needed hundreds of episodes. Real problems need millions of steps or more, so they are usually feasible only with a simulator.

**Offline evaluation.** To evaluate a new policy without deploying it, we only have logs from the old policy. The standard method is **inverse propensity scoring**: average the logged rewards, each multiplied by \(\pi_{\text{new}}(a \mid x) / \pi_{\text{old}}(a \mid x)\). This requires the old policy to log the probability with which it chose each action and to give positive probability to every action the new policy might take. A system that always acts greedily leaves no data for evaluating other choices, so keep a little randomness and log probabilities from day one.

**Unstable results.** Same algorithm, different seed, and the results can differ a lot. Report the mean over many seeds, the way the bandit and river simulations in this post were repeated 30 to 300 times.

*See also:* cross-validation and checking how stable results are, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## VIII. Interview questions and summary

### 1. Common questions

1. **How do Q-learning and SARSA differ?** Hint: off-policy uses \(\max_{a'} Q(s', a')\), on-policy uses \(Q(s', a')\) of the action actually taken. By the river, Q-learning finds the optimal path but pays while exploring, while SARSA picks a safe path.
2. **When would you use a bandit instead of an A/B test?** Hint: when the opportunity cost during the test is significant and you do not need a precise effect estimate.
3. **Why does DQN need a replay buffer and a target network?** Hint: to break the correlation between consecutive samples and keep the TD target stable.
4. **Why does a baseline not bias the policy gradient?** Hint: \(\mathbb{E}[\nabla \log \pi] = 0\). It reduces variance, especially when all rewards have the same sign.
5. **What are the reward model and the KL penalty in RLHF for?** Hint: Bradley–Terry on comparison pairs, loss \(-\log \sigma(r_w - r_l)\). The KL term keeps the policy in the region where the reward model can be trusted.
6. **What is reward hacking, and how do you detect it?** Hint: the proxy rises while real quality falls. Monitor the KL, evaluate independently, and inspect features such as length.

### 2. Summary

| Topic | Key idea | Common trap |
| --- | --- | --- |
| Bandits | Thompson sampling is self-tuning with low regret | Plain UCB1 with rare rewards |
| Bandits vs A/B tests | Low regret versus clean inference | Treating bandit rates as A/B test results |
| Bellman | A multi-step problem becomes a one-step recursion | Requires a model of the environment |
| Q-learning, SARSA | Off-policy versus on-policy | Forgetting the cost of exploration |
| Exploration | Decay ε gradually and keep a floor | A fixed ε |
| Policy gradients | A baseline reduces variance without bias | Dropping the baseline when rewards are always positive |
| Reward model | Bradley–Terry on comparison pairs | Trusting offline accuracy as enough |
| PPO and KL | Global KL, per-step clipping | A \(\beta\) that is too small, reward hacking |
| Offline evaluation | Inverse propensity scoring | Logs that do not record action probabilities |

RL sounds like learning by trial and error. In practice, most of the work is choosing the right thing to reward, deciding when to pay for trying, and checking whether the agent is optimizing what you want or just the number you wrote down.
