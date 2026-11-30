---
category: "llm"
date: { "vi": "06/12/2026", "en": "Dec 6, 2026" }
title: { "vi": "Tối ưu suy luận LLM: nhanh hơn và rẻ hơn", "en": "Optimizing LLM inference: faster and cheaper" }
description: { "vi": "Góc nhìn kỹ sư AI về phục vụ LLM, dựng trên các phép tính ước lượng bằng Python: prefill và decode, TTFT và throughput, bộ nhớ trọng số và KV cache, lượng tử hóa, continuous batching, speculative decoding, prompt caching, định tuyến mô hình và một bài toán chi phí trọn vẹn.", "en": "An AI engineer's view of serving LLMs, built on back-of-the-envelope arithmetic in Python: prefill and decode, TTFT and throughput, weight and KV-cache memory, quantization, continuous batching, speculative decoding, prompt caching, model routing and a full cost estimate." }
tags: { "vi": ["LLM", "Suy luận", "KV cache", "Lượng tử hóa", "Phỏng vấn"], "en": ["LLM", "Inference", "KV cache", "Quantization", "Interviews"] }
views: 2
---

## I. Hai pha của một lần gọi LLM: prefill và decode

Khi chatbot có hàng chục nghìn người dùng mỗi ngày, hóa đơn GPU và câu than "sao trả lời chậm thế" đến cùng lúc. Câu hỏi lúc đó là: **mỗi token tốn bao nhiêu thời gian, bao nhiêu tiền, và vì sao**.

Bài này trả lời bằng các phép tính "mặt sau phong bì": vài dòng Python, vài giả định ghi rõ, ra con số đủ tốt để quyết định. Mình dùng hai mô hình **giả định** 7 tỷ (7B) và 70 tỷ (70B) tham số, chạy trên một **GPU giả định**. Mọi thông số phần cứng và giá thuê dưới đây là giả định để minh họa, không phải của sản phẩm thật. Thứ đáng giữ lại là **tỷ lệ** và **cách lập luận**. Bài đi từ hai pha prefill và decode, qua bài toán bộ nhớ, lượng tử hóa, batching và các đòn bẩy khác, đến một bài toán chi phí trọn vẹn.

### 1. Thiết lập: một GPU giả định và hai mô hình giả định

| Thông số (giả định) | Giá trị |
| --- | --- |
| Bộ nhớ GPU | 80 GB |
| Băng thông bộ nhớ | 2 TB/s |
| Sức tính FP16 | 300 TFLOP/s |
| Giá thuê | 2,5 USD một giờ |

7B có 32 layer, 70B có 80 layer, mỗi head rộng 128, cả hai dùng GQA với 8 head K/V (giải thích ở mục III).

```python
import numpy as np

GB = 1e9
# Phần cứng GIẢ ĐỊNH, chỉ để minh họa, không phải thông số của GPU thật nào
GPU = dict(mem_gb=80, bw_gbs=2000, tflops=300, usd_per_hour=2.5)

# Hai mô hình giả định, cả hai dùng GQA: 8 head K/V dùng chung cho nhiều head Q
MODELS = {
    "7B":  dict(params=7e9,  layers=32, q_heads=32, kv_heads=8,  head_dim=128),
    "70B": dict(params=70e9, layers=80, q_heads=64, kv_heads=8,  head_dim=128),
}
BYTES = {"FP16": 2, "INT8": 1, "INT4": 0.5}

ridge = GPU["tflops"] * 1e12 / (GPU["bw_gbs"] * GB)
print(f"ridge point: {ridge:.0f} FLOP/byte")
for name, m in MODELS.items():
    print(name, "  ".join(f"{f}={m['params'] * b / GB:.1f} GB" for f, b in BYTES.items()))
```

```text
ridge point: 150 FLOP/byte
7B FP16=14.0 GB  INT8=7.0 GB  INT4=3.5 GB
70B FP16=140.0 GB  INT8=70.0 GB  INT4=35.0 GB
```

Mỗi tham số FP16 chiếm 2 byte, nên trọng số 7B là 14 GB, còn 70B là 140 GB, không vừa GPU 80 GB giả định. Con số ridge point 150 FLOP/byte sẽ quan trọng ngay sau đây.

### 2. Prefill và decode khác nhau ở đâu

- **Prefill:** mô hình đọc toàn bộ prompt (ví dụ 2.000 token) **trong một lượt**, mọi token đi qua mạng song song như lúc huấn luyện. Kết quả là token đầu tiên của câu trả lời, cùng Key và Value của mọi token prompt được lưu trong KV cache.
- **Decode:** sinh từng token một. Muốn 250 token thì chạy 250 bước nối tiếp, mỗi bước đưa **một** token mới qua toàn bộ các layer.

Hệ quả là ở **mỗi** bước decode, GPU phải đọc **toàn bộ** trọng số (14 GB với 7B FP16) chỉ để làm vài phép nhân cho một token.

### 3. Cường độ tính toán: vì sao decode nghẽn ở bộ nhớ

**Cường độ tính toán** (arithmetic intensity) là số phép tính trên mỗi byte đọc từ bộ nhớ. Với một lớp tuyến tính có ma trận trọng số \(d \times d\) và một batch \(B\) token:

$$
\text{intensity} = \frac{2 B d^2 \ \text{FLOP}}{2 d^2 \ \text{byte}} \approx B \ \text{FLOP/byte}
$$

Tức là cường độ xấp xỉ **số token xử lý cùng lúc**. GPU giả định đọc 2 TB/s và tính 300 TFLOP/s, nên muốn dùng hết sức tính thì mỗi byte phải "nuôi" ít nhất 300 / 2 = 150 phép tính. Đó là **ridge point**. Dưới mức đó lõi tính ngồi chờ dữ liệu: ta bị **memory-bound**. Trên mức đó ta bị **compute-bound**. Prefill 2.000 token có cường độ khoảng 2.000, chạy hết công suất. Decode một chuỗi có cường độ khoảng 1, chỉ dùng được khoảng 1/150 sức tính.

Hàm dưới ước lượng **cận dưới** thời gian một bước decode: cái chậm hơn giữa thời gian đọc bộ nhớ (trọng số và KV cache) và thời gian tính (khoảng \(2N\) FLOP mỗi token với \(N\) tham số, bỏ qua phần attention). Ở đây ngữ cảnh bằng 0 để chỉ nhìn trọng số.

```python
def kv_bytes_per_token(m, kv_heads=None, bytes_per_val=2):   # giải thích ở mục III
    kv = m["kv_heads"] if kv_heads is None else kv_heads
    return m["layers"] * 2 * kv * m["head_dim"] * bytes_per_val

def step_ms(m, batch, total_ctx, wbytes=2):
    """Cận dưới thời gian một bước decode: max(thời gian đọc bộ nhớ, thời gian tính)."""
    mem = m["params"] * wbytes + kv_bytes_per_token(m) * total_ctx
    t_mem = mem / (GPU["bw_gbs"] * GB)
    t_cmp = 2 * m["params"] * batch / (GPU["tflops"] * 1e12)
    return 1000 * max(t_mem, t_cmp)

def prefill_ms(m, n_tokens):
    return 1000 * 2 * m["params"] * n_tokens / (GPU["tflops"] * 1e12)

m7 = MODELS["7B"]
print(f"prefill 2,000 tokens: {prefill_ms(m7, 2000):.1f} ms")
for b in [1, 8, 64, 256]:
    t = step_ms(m7, b, 0)
    print(f"decode batch={b:>3}: {t:5.2f} ms/step, intensity~{b} FLOP/byte, "
          f"{b / t * 1000:7.0f} tokens/s")
```

```text
prefill 2,000 tokens: 93.3 ms
decode batch=  1:  7.00 ms/step, intensity~1 FLOP/byte,     143 tokens/s
decode batch=  8:  7.00 ms/step, intensity~8 FLOP/byte,    1143 tokens/s
decode batch= 64:  7.00 ms/step, intensity~64 FLOP/byte,    9143 tokens/s
decode batch=256: 11.95 ms/step, intensity~256 FLOP/byte,   21429 tokens/s
```

![Biểu đồ roofline của GPU giả định với vị trí của decode và prefill](assets/img/posts/toi-uu-suy-luan-llm/roofline.svg "Hình 1. Roofline của GPU giả định. Decode với batch 1 nằm sâu trong vùng memory-bound, chỉ dùng được khoảng 2 TFLOP/s. Batch 64 dùng được khoảng 128. Prefill 2.000 token chạm trần 300 TFLOP/s.")

Prefill tốn chưa tới 0,05 ms mỗi token, decode tốn 7 ms: chạy một mình, **một token sinh ra đắt hơn một token đọc vào khoảng 150 lần**. Từ batch 1 lên 64, mỗi bước vẫn 7 ms vì trọng số chỉ đọc một lần cho cả batch, nên throughput tăng 64 lần gần như miễn phí. Ở batch 256, phần tính (11,95 ms) vượt phần đọc (7 ms): đã sang compute-bound. Thực tế mỗi bước còn phải đọc KV cache, chủ đề của mục III.

---

## II. Đo cái gì: TTFT, TPOT, throughput và chi phí

Mục I cho thấy decode vừa chậm vừa đắt. Trước khi tối ưu, cần thống nhất "chậm" và "đắt" được đo bằng chỉ số nào.

| Chỉ số | Ý nghĩa | Phụ thuộc chủ yếu vào |
| --- | --- | --- |
| TTFT (time to first token) | Từ lúc gửi yêu cầu đến token đầu tiên | Thời gian chờ hàng đợi, độ dài prompt |
| TPOT (time per output token) | Khoảng cách trung bình giữa hai token sinh ra | Thời gian một bước decode, kích thước batch |
| Throughput | Tổng số token sinh ra mỗi giây trên cả hệ thống | Kích thước batch, mức tận dụng GPU |
| Chi phí trên 1 triệu token | Tiền GPU chia cho số token phục vụ được | Throughput và giá thuê |

Thời gian chờ trọn vẹn khi nhận \(n\) token là:

$$
T_{\text{e2e}} = \text{TTFT} + \text{TPOT} \times (n - 1)
$$

Với TTFT 0,3 giây, TPOT 30 ms và 250 token: 0,3 + 0,03 × 249 = 7,77 giây. Chat có streaming thì người dùng cảm nhận TTFT rõ nhất; một bước trong pipeline thì chỉ \(T_{\text{e2e}}\) quan trọng.

$$
\text{USD per 1M tokens} = \frac{\text{USD per GPU-hour}}{\text{tokens/s} \times 3600} \times 10^6
$$

Với giá giả định 2,5 USD mỗi giờ và 1.000 token/s, chi phí là khoảng 0,69 USD mỗi triệu token. Gấp đôi throughput thì chi phí giảm một nửa. Vậy **throughput là đòn bẩy chi phí**, còn **TTFT và TPOT là ràng buộc trải nghiệm**. Người ta còn đo **goodput**: số yêu cầu mỗi giây đạt cam kết độ trễ (SLO), ví dụ TTFT dưới 1 giây và TPOT dưới 50 ms.

---

## III. Bài toán bộ nhớ: trọng số và KV cache

Mục I tạm bỏ qua ngữ cảnh để chỉ nhìn trọng số. Khi phục vụ thật, bộ nhớ GPU phải chứa cả trọng số lẫn KV cache của mọi chuỗi đang chạy, và hai phần này giành nhau cùng một chỗ.

### 1. Trọng số ở FP16, INT8, INT4

Bộ nhớ trọng số bằng số tham số nhân số byte mỗi tham số: 7B cần 14, 7 và 3,5 GB ở FP16, INT8, INT4; 70B cần 140, 70 và 35 GB. Trên GPU 80 GB giả định, 70B FP16 phải chia ra ít nhất hai GPU, còn 70B INT4 vừa một GPU. Vì decode memory-bound, giảm từ 2 xuống 0,5 byte mỗi tham số vừa **tiết kiệm bộ nhớ** vừa **rút ngắn mỗi bước decode**.

### 2. KV cache lớn đến đâu

Ở mỗi layer, mỗi token của ngữ cảnh để lại một vector Key và một vector Value cho mỗi head K/V:

$$
\text{KV bytes} = n_{\text{layers}} \times 2 \times n_{\text{kv heads}} \times d_{\text{head}} \times L \times B \times \text{bytes per value}
$$

\(L\) là độ dài chuỗi, \(B\) là số chuỗi chạy cùng lúc, số 2 là cho K và V. Với 7B ở FP16 và 8 head K/V, mỗi token tốn 32 × 2 × 8 × 128 × 2 = 131.072 byte, tức 128 KiB.

Code dưới so sánh MHA (mỗi head Q có K/V riêng, 32 head K/V), GQA (8 head K/V) và MQA (1 head K/V) cho 16 chuỗi 4.096 token, và đếm số chuỗi 4.096 token chứa được trong 80 − 14 = 66 GB còn lại sau trọng số.

```python
def kv_cache_gb(m, seq_len, batch, kv_heads=None):
    return kv_bytes_per_token(m, kv_heads) * seq_len * batch / GB

for label, h in [("MHA", 32), ("GQA", 8), ("MQA", 1)]:
    per_tok = kv_bytes_per_token(m7, h)
    total = kv_cache_gb(m7, 4096, 16, h)
    free = GPU["mem_gb"] - m7["params"] * 2 / GB
    fit = int(free // kv_cache_gb(m7, 4096, 1, h))
    print(f"7B {label} kv_heads={h:>2}: {per_tok / 1024:5.0f} KiB/token, "
          f"4096 x 16 = {total:5.1f} GB, fits {fit:>3} seqs of 4096")
m70 = MODELS["70B"]
print(f"70B GQA: {kv_bytes_per_token(m70) / 1024:.0f} KiB/token; "
      f"if MHA (64 heads): {kv_bytes_per_token(m70, 64) / 1024:.0f} KiB/token")
```

```text
7B MHA kv_heads=32:   512 KiB/token, 4096 x 16 =  34.4 GB, fits  30 seqs of 4096
7B GQA kv_heads= 8:   128 KiB/token, 4096 x 16 =   8.6 GB, fits 122 seqs of 4096
7B MQA kv_heads= 1:    16 KiB/token, 4096 x 16 =   1.1 GB, fits 983 seqs of 4096
70B GQA: 320 KiB/token; if MHA (64 heads): 2560 KiB/token
```

![Biểu đồ cột chồng: bộ nhớ trọng số cộng KV cache cho các cấu hình 7B và 70B so với 80 GB](assets/img/posts/toi-uu-suy-luan-llm/memory-budget.svg "Hình 2. Bộ nhớ cho trọng số và KV cache của 16 chuỗi 4.096 token. Với MHA, KV cache của 7B lớn gấp hơn hai lần chính trọng số. 70B INT4 cùng KV cache GQA vừa GPU 80 GB giả định; 70B INT8 và FP16 thì không.")

Với MHA, KV cache của 16 chuỗi (34,4 GB) **lớn gấp 2,5 lần trọng số**. Ở ứng dụng ngữ cảnh dài như RAG hay agent, KV cache mới là thứ quyết định chạy được bao nhiêu người dùng cùng lúc.

### 3. Vì sao GQA và MQA làm KV cache nhỏ lại

**GQA** (grouped-query attention) chia các head Q thành nhóm, mỗi nhóm dùng chung một cặp K/V: 32 head Q và 8 head K/V nghĩa là cứ 4 head Q chung một bộ. **MQA** (multi-query attention) cho mọi head Q chung một cặp K/V. KV cache tỷ lệ thuận với số head K/V, nên đi từ 32 xuống 8 giảm đúng 4 lần, xuống 1 giảm 32 lần, và số chuỗi chứa được tăng từ 30 lên 122 rồi 983. Đổi lại các head Q mất bớt "góc nhìn" riêng, nên MQA có thể làm giảm chất lượng; GQA là điểm cân bằng mà nhiều mô hình mở chọn. 70B giả định với GQA tốn 320 KiB mỗi token; nếu dùng MHA 64 head thì là 2.560 KiB, gấp 8 lần.

---

## IV. Lượng tử hóa: đổi bit lấy tốc độ

Cả trọng số lẫn KV cache đều tính bằng số giá trị nhân số byte mỗi giá trị. Cách trực tiếp nhất để giảm cả bộ nhớ lẫn thời gian đọc là lưu mỗi giá trị bằng ít bit hơn.

### 1. Ý tưởng

Lượng tử hóa đối xứng INT8 biểu diễn mỗi số thực \(w\) bằng một số nguyên \(q\) từ −127 đến 127 cùng một hệ số tỷ lệ \(s\):

$$
q = \operatorname{round}\left(\frac{w}{s}\right), \qquad s = \frac{\max \lvert w \rvert}{127}, \qquad \hat{w} = q \cdot s
$$

Mỗi số lệch tối đa \(s/2\) do làm tròn. Vấn đề là chọn \(s\) cho **nhóm số nào**. Cả ma trận chung một \(s\) (**per-tensor**) thì chỉ cần vài giá trị rất lớn là \(s\) phình ra và mọi giá trị nhỏ bị làm tròn thô. Mỗi kênh đầu ra (mỗi cột) có \(s\) riêng (**per-channel**) thì giá trị lớn chỉ làm hỏng cột của nó.

### 2. Thí nghiệm: ma trận có vài cột ngoại lai

Mình tạo ma trận trọng số 1.024 × 1.024 phân phối chuẩn, nhân 8 cột ngẫu nhiên lên 30 lần để giả lập các kênh có trọng số lớn bất thường, rồi lượng tử hóa theo bốn cách và đo sai số tương đối của trọng số và của đầu ra \(Y = XW\), tính cả riêng trên các cột bình thường.

```python
rng = np.random.default_rng(0)
d_in, d_out = 1024, 1024
W = rng.normal(0, 0.02, size=(d_in, d_out)).astype(np.float32)
outlier = rng.choice(d_out, size=8, replace=False)
W[:, outlier] *= 30                  # 8 cột (kênh đầu ra) có trọng số lớn bất thường
X = rng.normal(size=(64, d_in)).astype(np.float32)
normal = np.setdiff1d(np.arange(d_out), outlier)

def fake_quant(W, bits, axis, group=None):
    """Lượng tử hóa đối xứng rồi giải lượng tử ngay, để đo sai số."""
    qmax = 2 ** (bits - 1) - 1
    Wg = W if group is None else W.reshape(-1, group, W.shape[1])
    scale = np.abs(Wg).max(axis=axis, keepdims=True) / qmax
    q = np.clip(np.round(Wg / scale), -qmax, qmax)
    return (q * scale).reshape(W.shape)

def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)

Y = X @ W
for name, Wq in [("INT8 per-tensor", fake_quant(W, 8, None)),
                 ("INT8 per-channel", fake_quant(W, 8, 0)),
                 ("INT4 per-channel", fake_quant(W, 4, 0)),
                 ("INT4 group-64", fake_quant(W, 4, 1, group=64))]:
    Yq = X @ Wq
    print(f"{name:17s} err(W)={rel(Wq, W):.4f}  err(Y)={rel(Yq, Y):.4f}  "
          f"err(Y, normal cols)={rel(Yq[:, normal], Y[:, normal]):.4f}")
```

```text
INT8 per-tensor   err(W)=0.0995  err(Y)=0.1026  err(Y, normal cols)=0.2814
INT8 per-channel  err(W)=0.0081  err(Y)=0.0087  err(Y, normal cols)=0.0078
INT4 per-channel  err(W)=0.1439  err(Y)=0.1421  err(Y, normal cols)=0.1427
INT4 group-64     err(W)=0.1081  err(Y)=0.1098  err(Y, normal cols)=0.1080
```

- **INT8 per-tensor** làm sai đầu ra 10%, các cột bình thường tới 28%: cột ngoại lai đã kéo \(s\) lên khoảng 30 lần, trọng số nhỏ chỉ còn vài mức nguyên.
- **INT8 per-channel** đưa sai số xuống dưới 1%. Cùng số bit, chỉ khác cách chia nhóm.
- **INT4 per-channel** chỉ có 15 mức (−7 đến 7), sai số khoảng 14%. **INT4 theo nhóm 64** (mỗi đoạn 64 phần tử của một cột có \(s\) riêng) giảm xuống 11%, đổi lại phải lưu thêm một hệ số cho mỗi 64 số.

Các phương pháp INT4 thực tế còn hiệu chỉnh trọng số bằng một ít dữ liệu mẫu, hoặc dùng kiểu số thiết kế cho phân phối chuẩn như NF4 trong QLoRA. Quy luật vẫn vậy: **nhóm càng nhỏ, sai số càng ít, càng tốn chỗ lưu hệ số**.

*Xem thêm:* QLoRA, NF4 và fine-tune trên trọng số 4-bit, trong bài [Fine-tuning LLM: Cách biến một mô hình ngôn ngữ tổng quát thành chuyên gia trong một lĩnh vực](#post-fine-tuning-llm)

### 3. Chỉ lượng tử hóa trọng số, hay cả activation?

- **Chỉ trọng số** (weight-only, ví dụ W4A16): trọng số lưu 4 bit, được giải lượng tử về 16 bit ngay trong lõi tính, phép nhân vẫn chạy 16 bit. Lợi ích nằm ở **số byte phải đọc**, nên nó tăng tốc **decode** (memory-bound) nhưng không làm prefill nhanh hơn.
- **Cả trọng số và activation** (ví dụ W8A8): hai toán hạng đều là số nguyên 8 bit, phép nhân chạy trên phần cứng số nguyên, thường nhanh hơn. Lợi ích nằm ở **sức tính**, nên nó giúp **prefill và batch lớn** (compute-bound).

Activation khó lượng tử hóa hơn: nó đổi theo từng đầu vào, và trong LLM lớn, một số ít **kênh activation** thường lớn hơn hẳn phần còn lại, đúng kịch bản "cột ngoại lai" ở trên. Cách xử lý phổ biến là dùng hệ số riêng cho từng token, giữ các kênh ngoại lai ở độ chính xác cao, hoặc chia activation cho một hệ số và nhân trọng số với chính hệ số đó để dời độ khó sang trọng số.

Lượng tử hóa luôn phải đi kèm đánh giá lại trên chính tác vụ của mình, nhất là với suy luận nhiều bước hoặc tiếng Việt.

*Xem thêm:* cách dựng bộ đánh giá cho hệ thống LLM, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

---

## V. KV cache: đổi bộ nhớ lấy phép tính

Nếu KV cache tốn bộ nhớ như vậy, sao không bỏ nó đi? Trong attention có mặt nạ nhân quả, token ở vị trí \(i\) chỉ nhìn các token \(\le i\). Khi sinh token \(t+1\), Key và Value của \(t\) token cũ **không đổi**; chỉ cần Query của token mới. Không lưu lại thì mỗi bước phải chiếu lại K và V cho toàn bộ ngữ cảnh.

*Xem thêm:* Query, Key, Value và mặt nạ nhân quả, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

Code dưới là một head attention đồ chơi, \(d = 64\), sinh 512 token, chạy có và không có cache, đếm FLOP và kiểm tra hai cách cho cùng kết quả. Vector đầu vào được rút ngẫu nhiên sẵn để đóng vai token vừa sinh; mục tiêu chỉ là đếm phép tính.

```python
rng = np.random.default_rng(1)
d, T = 64, 512
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(3))
H = rng.normal(size=(T, d))     # vector đầu vào của T token, đóng vai token vừa sinh

def attend(q, K, V):
    s = K @ q / np.sqrt(d)
    p = np.exp(s - s.max())
    return (p / p.sum()) @ V

def decode(use_cache):
    flops, outs, K, V = 0, [], np.empty((0, d)), np.empty((0, d))
    for t in range(1, T + 1):
        if use_cache:              # chỉ chiếu token mới, nối vào cache
            K = np.vstack([K, H[t - 1] @ Wk]); V = np.vstack([V, H[t - 1] @ Wv])
            flops += 2 * 2 * d * d
        else:                      # chiếu lại K, V cho toàn bộ t token
            K, V = H[:t] @ Wk, H[:t] @ Wv
            flops += 2 * 2 * t * d * d
        q = H[t - 1] @ Wq
        flops += 2 * d * d + 2 * 2 * t * d          # q, rồi điểm số và tổng có trọng số
        outs.append(attend(q, K, V))
    return np.array(outs), flops

out_a, f_a = decode(use_cache=False)
out_b, f_b = decode(use_cache=True)
print(f"no cache: {f_a / 1e6:.1f} MFLOP   cache: {f_b / 1e6:.1f} MFLOP   "
      f"ratio: {f_a / f_b:.1f}x   max diff: {np.abs(out_a - out_b).max():.1e}")
```

```text
no cache: 2189.5 MFLOP   cache: 46.2 MFLOP   ratio: 47.4x   max diff: 1.1e-15
```

Kết quả giống nhau đến sai số dấu phẩy động, nhưng không cache tốn gấp 47 lần phép tính. Chi phí chiếu ở bước \(t\) tỷ lệ với \(t\), nên tổng qua \(T\) bước tăng theo \(T^2\). Có cache, phép chiếu tốn cố định mỗi bước; phần còn tăng theo \(t\) chỉ là attention trên cache, rẻ hơn nhiều.

KV cache là phép đổi chác kinh điển: bỏ bộ nhớ để khỏi tính lại. Nó biến decode từ bài toán tính bậc hai thành bài toán **đọc bộ nhớ**, và đó là lý do mục I và mục III quan trọng.

---

## VI. Batching: gom người dùng để dùng hết GPU

Mục I cho thấy khi decode, trọng số chỉ đọc một lần cho cả batch nên throughput tăng gần như miễn phí. Muốn hưởng lợi đó, máy chủ phải gom nhiều người dùng vào cùng một batch, và cách gom quyết định GPU được dùng hết đến đâu.

### 1. Batching tĩnh và batching liên tục

**Batching tĩnh** gom \(B\) yêu cầu, chạy đến khi **tất cả** xong mới nhận lô mới. Yêu cầu cần 20 token phải chờ bạn cùng lô cần 120 token, và chỗ của nó bỏ trống suốt thời gian đó. **Batching liên tục** (continuous batching) xét lại batch **sau mỗi bước decode**: chuỗi xong thì rời đi, yêu cầu đang chờ vào chỗ trống ngay. Mô phỏng dưới dùng 12 yêu cầu và 4 chỗ trong batch.

```python
def static_vs_continuous(lengths, slots):
    # tĩnh: chia thành từng lô cố định, lô sau chờ phần tử dài nhất của lô trước
    static = sum(max(lengths[i:i + slots]) for i in range(0, len(lengths), slots))
    # liên tục: yêu cầu kế tiếp vào ngay khi có một chỗ trống
    free_at = [0] * slots
    for n in lengths:
        k = int(np.argmin(free_at))
        free_at[k] += n
    cont = max(free_at)
    useful = sum(lengths)
    return static, cont, useful / (slots * static), useful / (slots * cont)

lengths = [30, 120, 45, 60, 25, 90, 40, 110, 35, 50, 80, 20]
s, c, us, uc = static_vs_continuous(lengths, slots=4)
print(f"static: {s} steps, util {us:.0%}   continuous: {c} steps, util {uc:.0%}")
```

```text
static: 310 steps, util 57%   continuous: 210 steps, util 84%
```

![Dòng thời gian của 12 yêu cầu trên 4 chỗ batch, batching tĩnh và liên tục](assets/img/posts/toi-uu-suy-luan-llm/batching-timeline.svg "Hình 3. Cùng 12 yêu cầu. Batching tĩnh để mỗi lô chờ yêu cầu dài nhất, xong ở bước 310 và các chỗ chỉ bận 57% thời gian. Batching liên tục lấp chỗ trống ngay, xong ở bước 210 với 84%.")

Cùng lượng việc, batching liên tục xong sớm hơn 32% chỉ nhờ không để chỗ trống. Các framework phục vụ LLM phổ biến như vLLM, TensorRT-LLM hay TGI đều hỗ trợ kiểu batching này.

### 2. PagedAttention: cấp bộ nhớ KV theo trang

Lúc nhận yêu cầu, ta không biết nó sẽ dài bao nhiêu. Cách ngây thơ là giữ sẵn vùng nhớ liền mạch cho độ dài tối đa, ví dụ 4.096 token. Nếu trung bình chỉ dài 800 token, khoảng 1 − 800/4.096 ≈ 80% vùng giữ chỗ bị phí. **PagedAttention** mượn ý tưởng bộ nhớ ảo của hệ điều hành: KV cache chia thành các **khối** cố định, ví dụ 16 token, mỗi chuỗi giữ một bảng ghi nó dùng những khối nào, các khối không cần liền nhau. Phần phí tối đa mỗi chuỗi chỉ là khối cuối chưa đầy. Nhiều chuỗi có cùng system prompt còn có thể **trỏ chung** vào cùng các khối.

### 3. Throughput và độ trễ: một mô phỏng hàng đợi

Batch lớn tăng throughput nhưng làm mỗi bước chậm hơn vì phải đọc nhiều KV cache hơn. Mình mô phỏng máy chủ chạy 7B FP16 trên GPU giả định: yêu cầu đến theo quá trình Poisson với `rate` yêu cầu mỗi giây; prompt dài đều từ 200 đến 1.000 token; đầu ra theo phân phối hình học, trung bình 200 token (tối đa 1.000); batching liên tục tối đa `max_batch` chuỗi; prefill của yêu cầu mới chặn cả batch; thời gian mỗi bước lấy từ `step_ms` ở mục I.

```python
from collections import deque

def simulate(rate, max_batch, n_req=1500, seed=7, m=m7):
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1 / rate, n_req))
    prompt = rng.integers(200, 1001, n_req)
    out = np.minimum(rng.geometric(1 / 200, n_req), 1000)
    first, done = np.zeros(n_req), np.zeros(n_req)
    t, nxt, queue, active = 0.0, 0, deque(), []   # active: [id, ngữ cảnh, token còn lại]
    while nxt < n_req or queue or active:
        while nxt < n_req and arrive[nxt] <= t:
            queue.append(nxt); nxt += 1
        if not queue and not active:
            t = arrive[nxt]; continue
        while queue and len(active) < max_batch:   # nhận yêu cầu mới: prefill chặn cả batch
            i = queue.popleft()
            t += prefill_ms(m, prompt[i]) / 1000
            first[i] = t
            active.append([i, prompt[i] + 1, out[i] - 1])
        t += step_ms(m, len(active), sum(a[1] for a in active)) / 1000
        for a in active:
            a[1] += 1; a[2] -= 1
            if a[2] <= 0:
                done[a[0]] = t
        active = [a for a in active if a[2] > 0]
    ttft = first - arrive
    tpot = (done - first)[out > 1] / (out[out > 1] - 1)
    return out.sum() / (done.max() - arrive[0]), ttft.mean(), np.percentile(ttft, 95), tpot.mean()

print("rate  batch  tokens/s  TTFT mean  TTFT p95  TPOT mean")
for rate, mb in [(0.5, 1), (0.5, 64), (5, 64), (10, 64), (20, 64), (20, 256), (30, 256)]:
    thr, tm, tp, tpot = simulate(rate, mb)
    print(f"{rate:>4} {mb:>6} {thr:>9.0f} {tm:>9.2f}s {tp:>8.2f}s {tpot * 1000:>8.1f}ms")
```

```text
rate  batch  tokens/s  TTFT mean  TTFT p95  TPOT mean
 0.5      1       101      3.72s    13.78s      7.0ms
 0.5     64       101      0.03s     0.05s      7.2ms
   5     64       995      0.04s     0.06s      8.8ms
  10     64      1944      0.04s     0.08s     11.6ms
  20     64      3147      6.68s    13.72s     18.6ms
  20    256      3664      0.07s     0.15s     29.4ms
  30    256      4243      4.52s    11.00s     54.0ms
```

Đỉnh KV cache ở các lần chạy batch 256 khoảng 28 GB (mình kiểm tra riêng), vẫn dưới 66 GB còn trống. Bảng kể một câu chuyện rõ ràng:

- **Batch 1, 0,5 yêu cầu/giây:** mỗi yêu cầu chiếm máy khoảng 1,4 giây, máy bận khoảng 70% thời gian, nên TTFT trung bình 3,7 giây, p95 tới 13,8 giây.
- **Cùng tải, batch 64:** TTFT xuống 0,03 giây vì yêu cầu không phải chờ nhau nữa.
- **Tăng tải với batch 64:** throughput tăng gần tuyến tính đến khoảng 1.900 token/s ở 10 yêu cầu/giây, TPOT tăng từ 7 lên 11,6 ms, một phần vì prefill của người mới đến chen vào giữa các bước decode. Ở 20 yêu cầu/giây, batch 64 không theo kịp và TTFT vọt lên 6,7 giây.
- **Nới lên batch 256:** TTFT về 0,07 giây nhưng TPOT lên 29 ms. Ở 30 yêu cầu/giây, hệ thống lại bão hòa.

![Throughput theo thời gian mỗi token khi tăng batch, cho 7B FP16 và 70B INT4](assets/img/posts/toi-uu-suy-luan-llm/throughput-latency.svg "Hình 4. Cận lý tưởng với ngữ cảnh 1.200 token mỗi chuỗi trên GPU giả định. Tăng batch đẩy throughput lên rất nhanh lúc đầu, rồi phải trả bằng thời gian mỗi token.")

Trong Hình 4, lúc đầu đường cong gần như thẳng đứng: throughput tăng mạnh, độ trễ gần như không đổi. Về sau nó nằm ngang dần: thêm người chỉ làm mọi người chờ lâu hơn. Vận hành tốt là chọn điểm mà TPOT vẫn đạt SLO. Để giảm phần prefill chen ngang, người ta dùng **chunked prefill** (cắt prompt dài thành đoạn nhỏ xen kẽ với các bước decode) hoặc **tách prefill và decode ra hai nhóm máy**.

---

## VII. Những đòn bẩy khác

Ngoài lượng tử hóa và batching, còn vài cách khác để giảm thời gian decode hoặc số token phải xử lý.

### 1. Speculative decoding: đoán trước, kiểm sau

Ý tưởng dựa thẳng vào mục I: khi memory-bound, chạy mô hình lớn trên 5 token tốn gần bằng trên 1 token. Vậy ta để một **mô hình nháp** nhỏ đoán trước \(k\) token, rồi cho mô hình lớn **kiểm cả \(k\) token trong một lượt**: chấp nhận các token đúng ở đầu, dừng ở token sai đầu tiên và tự sinh một token đúng tại đó. Với quy tắc chấp nhận dựa trên tỷ lệ xác suất giữa hai mô hình, phân phối đầu ra **giống hệt** mô hình lớn: nhanh hơn mà không đổi chất lượng.

Giả sử mỗi token nháp được chấp nhận độc lập với xác suất \(\alpha\). Số token kỳ vọng mỗi lượt chạy mô hình lớn là:

$$
\mathbb{E}[\text{tokens}] = \sum_{i=0}^{k} \alpha^{i} = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

Nếu mỗi bước của mô hình nháp tốn \(c\) lần một bước mô hình lớn, tốc độ tăng xấp xỉ \(\mathbb{E}[\text{tokens}] / (1 + kc)\). Code dưới tính công thức và kiểm lại bằng Monte Carlo, với \(c = 0{,}05\) (giả định).

```python
def expected_tokens(alpha, k):
    # số token nhận được mỗi lần mô hình lớn chạy: các token nháp được chấp nhận + 1
    return (1 - alpha ** (k + 1)) / (1 - alpha)

def simulate_spec(alpha, k, n=200_000, seed=3):
    acc = np.random.default_rng(seed).random((n, k)) < alpha
    n_ok = np.where(acc.all(axis=1), k, acc.argmin(axis=1))   # số token nháp đúng liên tiếp
    return (n_ok + 1).mean()

c = 0.05   # giả định: một bước của mô hình nháp tốn 5% một bước mô hình lớn
for alpha in [0.6, 0.8, 0.9]:
    for k in [2, 4, 8]:
        e = expected_tokens(alpha, k)
        print(f"alpha={alpha} k={k}: E[tokens]={e:.2f} (sim {simulate_spec(alpha, k):.2f}), "
              f"speedup ~ {e / (1 + k * c):.2f}x")
```

```text
alpha=0.6 k=2: E[tokens]=1.96 (sim 1.96), speedup ~ 1.78x
alpha=0.6 k=4: E[tokens]=2.31 (sim 2.30), speedup ~ 1.92x
alpha=0.6 k=8: E[tokens]=2.47 (sim 2.47), speedup ~ 1.77x
alpha=0.8 k=2: E[tokens]=2.44 (sim 2.44), speedup ~ 2.22x
alpha=0.8 k=4: E[tokens]=3.36 (sim 3.36), speedup ~ 2.80x
alpha=0.8 k=8: E[tokens]=4.33 (sim 4.32), speedup ~ 3.09x
alpha=0.9 k=2: E[tokens]=2.71 (sim 2.71), speedup ~ 2.46x
alpha=0.9 k=4: E[tokens]=4.10 (sim 4.09), speedup ~ 3.41x
alpha=0.9 k=8: E[tokens]=6.13 (sim 6.12), speedup ~ 4.38x
```

- **Tỷ lệ chấp nhận quyết định tất cả.** Với \(\alpha = 0{,}6\), đoán 8 token cũng chỉ được khoảng 2,5 token mỗi lượt; với \(\alpha = 0{,}9\) thì được hơn 6.
- **Đoán quá xa có thể phản tác dụng:** với \(\alpha = 0{,}6\), \(k = 8\) chậm hơn \(k = 4\), vì token nháp cuối gần như chắc chắn bị bỏ.
- **Lợi ích phụ thuộc tải.** Giả định "kiểm \(k+1\) token tốn bằng một bước" chỉ đúng khi memory-bound. Với batch lớn, gần compute-bound, mỗi token nháp bị bỏ là phép tính lãng phí. \(\alpha\) cao khi văn bản dễ đoán: code, JSON theo khuôn.

### 2. Prompt caching: đừng prefill lại thứ đã prefill

Nhiều yêu cầu có chung phần mở đầu: system prompt dài, hướng dẫn dùng công cụ, cùng một tài liệu. KV của phần chung giống hệt nhau, nên **prompt caching** (prefix caching) giữ lại và dùng lại nó, chỉ prefill phần mới, giảm cả phép tính lẫn TTFT. Điều kiện là phần chung phải **giống hệt từng token và nằm ở đầu**: một dấu thời gian chèn vào đầu system prompt là đủ phá cache. Quy tắc: nội dung cố định trước, nội dung thay đổi sau.

### 3. Prompt ngắn hơn và giới hạn đầu ra

Hai đòn bẩy rẻ nhất không cần đụng tới GPU. **Token đầu vào** trả bằng prefill: bỏ ví dụ few-shot thừa, chỉ đưa đoạn tài liệu liên quan, tóm tắt lịch sử hội thoại. **Token đầu ra** đắt hơn nhiều vì mỗi token là một bước decode tuần tự: đặt giới hạn token tối đa, dùng chuỗi dừng, yêu cầu định dạng gọn như JSON có trường cố định. Với agent, ngữ cảnh phình ra sau mỗi vòng gọi công cụ, nên hai đòn bẩy này càng quan trọng.

*Xem thêm:* cấu trúc prompt và vòng lặp của agent, trong bài [LLM, Prompt Engineering và AI Agent](#post-ai-agents)

### 4. Định tuyến: mô hình nhỏ trước

Không phải câu hỏi nào cũng cần 70B. **Định tuyến mô hình** gửi yêu cầu dễ cho mô hình nhỏ. Bộ định tuyến có thể là luật đơn giản, một bộ phân loại nhỏ, hoặc một **cascade**: mô hình nhỏ trả lời trước, chỉ khi độ tự tin thấp hoặc câu trả lời không qua kiểm tra (ví dụ JSON sai định dạng) mới gọi mô hình lớn. Cái khó là đo đúng tỷ lệ yêu cầu mà mô hình nhỏ làm đủ tốt.

### 5. Chưng cất

**Chưng cất** (distillation) dùng mô hình lớn sinh câu trả lời cho nhiều đầu vào của tác vụ, rồi fine-tune mô hình nhỏ trên đó. Với tác vụ hẹp như phân loại ticket, mô hình nhỏ đã chưng cất thường đủ tốt để gánh phần lớn lưu lượng.

---

## VIII. Ghép lại: ước tính chi phí cho một sản phẩm

### 1. Chi phí trên mỗi triệu token đầu ra

Hàm `serving` dưới chọn batch lớn nhất mà bộ nhớ còn chứa được (ngữ cảnh trung bình 1.200 token, chừa 10% bộ nhớ, tối đa 256), rồi đổi thời gian mỗi bước ra chi phí. Cận lý tưởng ở mục I quá lạc quan, nên mình nhân thêm hệ số hiệu suất 40% (giả định). Các con số chỉ có ý nghĩa tương đối.

```python
EFF = 0.4      # giả định: hệ thống thật đạt khoảng 40% cận lý tưởng
CTX = 1200     # độ dài ngữ cảnh trung bình mỗi chuỗi đang decode

def serving(m, wbytes, n_gpu=1, max_batch=256):
    free = n_gpu * GPU["mem_gb"] * GB * 0.9 - m["params"] * wbytes   # chừa 10%
    b = int(min(max_batch, free // (kv_bytes_per_token(m) * CTX)))
    if b < 1:
        return None
    # n_gpu GPU coi như một GPU có băng thông và FLOPs gấp n_gpu lần (bỏ qua chi phí giao tiếp)
    t = step_ms(m, b, b * CTX, wbytes) / n_gpu
    tok_s = EFF * b / t * 1000
    usd_per_m = n_gpu * GPU["usd_per_hour"] / (tok_s * 3600) * 1e6
    return b, t / EFF, tok_s, usd_per_m

for name, wb, ng in [("7B FP16", 2, 1), ("7B INT4", 0.5, 1),
                     ("70B FP16", 2, 1), ("70B FP16", 2, 2), ("70B INT4", 0.5, 1)]:
    r = serving(MODELS[name.split()[0]], wb, ng)
    if r is None:
        print(f"{name:9s} x{ng} GPU: does not fit"); continue
    b, tpot, tok_s, usd = r
    print(f"{name:9s} x{ng} GPU: batch {b:>3}, TPOT {tpot:5.1f} ms, "
          f"{tok_s:6.0f} tokens/s, {usd:5.2f} USD per 1M output tokens")
```

```text
7B FP16   x1 GPU: batch 256, TPOT  67.8 ms,   3774 tokens/s,  0.18 USD per 1M output tokens
7B INT4   x1 GPU: batch 256, TPOT  54.7 ms,   4680 tokens/s,  0.15 USD per 1M output tokens
70B FP16  x1 GPU: does not fit
70B FP16  x2 GPU: batch  10, TPOT  90.0 ms,    111 tokens/s, 12.49 USD per 1M output tokens
70B INT4  x1 GPU: batch  94, TPOT 109.7 ms,    857 tokens/s,  0.81 USD per 1M output tokens
```

- 70B FP16 trên hai GPU giả định chỉ còn 4 GB cho KV cache, batch tối đa là 10, nên đắt hơn 70B INT4 khoảng 15 lần mỗi token đầu ra dù dùng gấp đôi GPU. **Bộ nhớ cho KV cache quyết định batch, batch quyết định chi phí.**
- Với 7B, INT4 chỉ rẻ hơn FP16 khoảng 19%: ở batch 256, đọc KV cache và tính toán đã lâu hơn đọc trọng số.
- TPOT ở các cấu hình batch lớn là 55–110 ms. Nếu SLO đòi dưới 50 ms, phải giảm batch và chịu chi phí cao hơn.

### 2. Một bài toán trọn vẹn

Một trợ lý hỏi đáp tài liệu nội bộ nhận 200.000 yêu cầu mỗi ngày, mỗi yêu cầu 1.500 token đầu vào (1.000 token là system prompt và tài liệu dùng chung) và 250 token đầu ra. Mình tính số giờ GPU mỗi ngày cho bốn phương án, cộng cả prefill và decode.

```python
REQ_PER_DAY, IN_TOK, OUT_TOK = 200_000, 1500, 250
SHARED_PREFIX = 1000   # token system prompt + tài liệu dùng chung, có thể cache

def daily_gpu_hours(m, wbytes, n_gpu, cached_prefix=0, route_small=0.0):
    hours = 0.0
    for model, w, ng, share in [(m, wbytes, n_gpu, 1 - route_small),
                                (m7, 0.5, 1, route_small)]:
        if share == 0:
            continue
        reqs = REQ_PER_DAY * share
        pre_s = prefill_ms(model, IN_TOK - cached_prefix) / 1000 / EFF / ng
        _, _, tok_s, _ = serving(model, w, ng)
        hours += ng * (reqs * pre_s + reqs * OUT_TOK / tok_s) / 3600
    return hours

scenarios = [("70B FP16 on 2 GPUs", dict(m=m70, wbytes=2, n_gpu=2)),
             ("70B INT4", dict(m=m70, wbytes=0.5, n_gpu=1)),
             ("+ prefix caching", dict(m=m70, wbytes=0.5, n_gpu=1, cached_prefix=SHARED_PREFIX)),
             ("+ route 70% to 7B INT4", dict(m=m70, wbytes=0.5, n_gpu=1,
                                             cached_prefix=SHARED_PREFIX, route_small=0.7))]
for label, kw in scenarios:
    h = daily_gpu_hours(**kw)
    print(f"{label:24s} {h:6.1f} GPU-hours/day  ~{h * GPU['usd_per_hour'] * 30:7.0f} USD/month")
```

```text
70B FP16 on 2 GPUs        347.1 GPU-hours/day  ~  26033 USD/month
70B INT4                  113.4 GPU-hours/day  ~   8507 USD/month
+ prefix caching           48.6 GPU-hours/day  ~   3646 USD/month
+ route 70% to 7B INT4     18.9 GPU-hours/day  ~   1420 USD/month
```

Từ khoảng 26.000 USD xuống khoảng 1.400 USD mỗi tháng, theo các giả định của mình:

1. **Lượng tử hóa INT4** cắt khoảng 2/3 chi phí, chủ yếu vì giải phóng bộ nhớ cho batch lớn.
2. Sau đó **prefill chiếm khoảng 86%** số giờ GPU (97,2 trên 113,4 giờ). Với ứng dụng nhiều đầu vào như RAG, token đầu vào mới là khoản chi lớn, nên **prefix caching** cắt thêm hơn một nửa.
3. **Định tuyến 70% yêu cầu sang 7B INT4** giảm tiếp khoảng 60%, nhưng chỉ đúng nếu 7B thật sự trả lời tốt 70% đó. Con số 70% phải được đo bằng đánh giá.

18,9 giờ GPU mỗi ngày là trung bình chưa tới một GPU, nhưng số GPU thuê phải tính theo **giờ cao điểm** và dự phòng khi máy hỏng. Hệ số 40% cũng chỉ là đoán: trước khi cam kết ngân sách, hãy đo throughput thật với lưu lượng mô phỏng.

### 3. Danh sách kiểm tra

1. **Đo trước khi tối ưu:** TTFT, TPOT, throughput, goodput theo SLO, chi phí tách theo token đầu vào và đầu ra.
2. **Ước lượng mặt sau phong bì:** trọng số có vừa không, KV cache cho batch và ngữ cảnh mục tiêu, decode đang memory-bound hay compute-bound.
3. **Chọn mô hình có GQA** nếu cần ngữ cảnh dài hoặc nhiều người dùng đồng thời.
4. **Lượng tử hóa trọng số** và **đánh giá lại** trên bộ test của chính tác vụ.
5. **Dùng framework phục vụ có continuous batching và KV cache phân trang**, bật prefix caching, cắt token thừa ở cả đầu vào lẫn đầu ra.
6. **Cân nhắc speculative decoding, định tuyến và chưng cất**, và lập kế hoạch theo giờ cao điểm.

### 4. Câu hỏi phỏng vấn thường gặp

1. **Vì sao decode chậm hơn prefill tính trên mỗi token?** Gợi ý: decode đọc toàn bộ trọng số cho mỗi bước; cường độ tính toán xấp xỉ kích thước batch, thấp hơn nhiều so với ridge point.
2. **Tính KV cache cho một tải cho trước. Vì sao GQA giúp?** Gợi ý: layer × 2 × số head K/V × head_dim × độ dài × batch × số byte; GQA giảm số head K/V.
3. **Per-tensor và per-channel khác nhau ra sao? Khi nào weight-only là đủ?** Gợi ý: giá trị ngoại lai làm phình hệ số chung. Weight-only giúp decode memory-bound; W8A8 giúp prefill và batch lớn.
4. **Continuous batching và PagedAttention giải quyết vấn đề gì?** Gợi ý: chỗ trống trong batch do độ dài đầu ra khác nhau; giữ chỗ thừa và phân mảnh bộ nhớ KV.
5. **Speculative decoding có đổi đầu ra không, khi nào nó không giúp được?** Gợi ý: không đổi nhờ quy tắc chấp nhận và lấy mẫu lại; không giúp khi tỷ lệ chấp nhận thấp hoặc đã compute-bound.
6. **Chi phí GPU quá cao, bạn bắt đầu từ đâu?** Gợi ý: tách chi phí prefill và decode; prefill lớn thì cache tiền tố và cắt prompt; decode lớn thì lượng tử hóa, tăng batch, định tuyến.

Gần như mọi kỹ thuật trong bài đều xuất phát từ hai câu: decode nghẽn ở bộ nhớ, và KV cache chiếm bộ nhớ. Nắm hai câu đó cùng vài phép nhân, mình có thể ước lượng một hệ thống trước khi thuê chiếc GPU đầu tiên.

<!-- EN -->

## I. The two phases of an LLM call: prefill and decode

When a chatbot has tens of thousands of users a day, the GPU bill and the complaint "why is it so slow" arrive together. The question then is: **how much time and money does each token cost, and why**.

This post answers it with back-of-the-envelope arithmetic: a few lines of Python, a few clearly stated assumptions, and numbers good enough to make decisions. I use two **hypothetical** models with 7 billion (7B) and 70 billion (70B) parameters, running on a **hypothetical GPU**. Every hardware number and rental price below is an assumption for illustration, not the spec of a real product. What is worth keeping is the **ratios** and the **reasoning**. The post goes from the two phases, prefill and decode, through the memory problem, quantization, batching and other levers, to a full cost estimate.

### 1. Setup: one assumed GPU and two hypothetical models

| Spec (assumed) | Value |
| --- | --- |
| GPU memory | 80 GB |
| Memory bandwidth | 2 TB/s |
| FP16 compute | 300 TFLOP/s |
| Rental price | 2.5 USD per hour |

7B has 32 layers, 70B has 80 layers, each head is 128 wide, and both use GQA with 8 K/V heads (explained in section III).

```python
import numpy as np

GB = 1e9
# ASSUMED hardware, for illustration only, not the spec of any real GPU
GPU = dict(mem_gb=80, bw_gbs=2000, tflops=300, usd_per_hour=2.5)

# Two hypothetical models, both with GQA: 8 K/V heads shared by many Q heads
MODELS = {
    "7B":  dict(params=7e9,  layers=32, q_heads=32, kv_heads=8,  head_dim=128),
    "70B": dict(params=70e9, layers=80, q_heads=64, kv_heads=8,  head_dim=128),
}
BYTES = {"FP16": 2, "INT8": 1, "INT4": 0.5}

ridge = GPU["tflops"] * 1e12 / (GPU["bw_gbs"] * GB)
print(f"ridge point: {ridge:.0f} FLOP/byte")
for name, m in MODELS.items():
    print(name, "  ".join(f"{f}={m['params'] * b / GB:.1f} GB" for f, b in BYTES.items()))
```

```text
ridge point: 150 FLOP/byte
7B FP16=14.0 GB  INT8=7.0 GB  INT4=3.5 GB
70B FP16=140.0 GB  INT8=70.0 GB  INT4=35.0 GB
```

Each FP16 parameter takes 2 bytes, so the 7B weights are 14 GB, while 70B needs 140 GB, which does not fit on the assumed 80 GB GPU. The ridge point of 150 FLOP/byte will matter right away.

### 2. How prefill and decode differ

- **Prefill:** the model reads the whole prompt (say 2,000 tokens) **in one pass**, with all tokens going through the network in parallel, as in training. The result is the first token of the answer, plus the keys and values of every prompt token, stored in the KV cache.
- **Decode:** generating one token at a time. To get 250 tokens you run 250 steps in sequence, each pushing **one** new token through every layer.

As a result, at **every** decode step, the GPU must read **all** the weights (14 GB for 7B FP16) just to do a few multiplications for one token.

### 3. Arithmetic intensity: why decode is memory-bound

**Arithmetic intensity** is the number of operations per byte read from memory. For a linear layer with a \(d \times d\) weight matrix and a batch of \(B\) tokens:

$$
\text{intensity} = \frac{2 B d^2 \ \text{FLOP}}{2 d^2 \ \text{byte}} \approx B \ \text{FLOP/byte}
$$

So the intensity is roughly **the number of tokens processed together**. The assumed GPU reads 2 TB/s and computes 300 TFLOP/s, so to use all its compute each byte must "feed" at least 300 / 2 = 150 operations. That is the **ridge point**. Below it, the compute units sit waiting for data: we are **memory-bound**. Above it we are **compute-bound**. Prefill of 2,000 tokens has an intensity around 2,000 and runs at full power. Decode of one sequence has an intensity around 1 and uses only about 1/150 of the compute.

The function below estimates a **lower bound** on one decode step: the slower of the memory time (weights and KV cache) and the compute time (about \(2N\) FLOP per token for \(N\) parameters, ignoring attention). Here the context is 0, to look at the weights only.

```python
def kv_bytes_per_token(m, kv_heads=None, bytes_per_val=2):   # explained in section III
    kv = m["kv_heads"] if kv_heads is None else kv_heads
    return m["layers"] * 2 * kv * m["head_dim"] * bytes_per_val

def step_ms(m, batch, total_ctx, wbytes=2):
    """Lower bound on one decode step: max(memory read time, compute time)."""
    mem = m["params"] * wbytes + kv_bytes_per_token(m) * total_ctx
    t_mem = mem / (GPU["bw_gbs"] * GB)
    t_cmp = 2 * m["params"] * batch / (GPU["tflops"] * 1e12)
    return 1000 * max(t_mem, t_cmp)

def prefill_ms(m, n_tokens):
    return 1000 * 2 * m["params"] * n_tokens / (GPU["tflops"] * 1e12)

m7 = MODELS["7B"]
print(f"prefill 2,000 tokens: {prefill_ms(m7, 2000):.1f} ms")
for b in [1, 8, 64, 256]:
    t = step_ms(m7, b, 0)
    print(f"decode batch={b:>3}: {t:5.2f} ms/step, intensity~{b} FLOP/byte, "
          f"{b / t * 1000:7.0f} tokens/s")
```

```text
prefill 2,000 tokens: 93.3 ms
decode batch=  1:  7.00 ms/step, intensity~1 FLOP/byte,     143 tokens/s
decode batch=  8:  7.00 ms/step, intensity~8 FLOP/byte,    1143 tokens/s
decode batch= 64:  7.00 ms/step, intensity~64 FLOP/byte,    9143 tokens/s
decode batch=256: 11.95 ms/step, intensity~256 FLOP/byte,   21429 tokens/s
```

![Roofline chart of the assumed GPU with decode and prefill marked](assets/img/posts/toi-uu-suy-luan-llm/roofline.svg "Figure 1. Roofline of the assumed GPU. Decode at batch 1 sits deep in the memory-bound region and can use only about 2 TFLOP/s. Batch 64 can use about 128. Prefill of 2,000 tokens hits the 300 TFLOP/s ceiling.")

Prefill costs under 0.05 ms per token, decode costs 7 ms: running alone, **a generated token costs about 150 times more than a token read in**. From batch 1 to 64, each step still takes 7 ms because the weights are read once for the whole batch, so throughput grows 64 times almost for free. At batch 256, compute (11.95 ms) exceeds the memory read (7 ms): we are now compute-bound. In practice each step must also read the KV cache, the topic of section III.

---

## II. What to measure: TTFT, TPOT, throughput and cost

Section I showed that decode is both slow and expensive. Before optimizing, we need to agree on which metrics measure "slow" and "expensive".

| Metric | Meaning | Mainly depends on |
| --- | --- | --- |
| TTFT (time to first token) | From sending the request to the first token | Time waiting in the queue, prompt length |
| TPOT (time per output token) | Average gap between two generated tokens | Time of one decode step, batch size |
| Throughput | Total tokens generated per second across the system | Batch size, GPU utilization |
| Cost per 1M tokens | GPU money divided by tokens served | Throughput and rental price |

The full wait to receive \(n\) tokens is:

$$
T_{\text{e2e}} = \text{TTFT} + \text{TPOT} \times (n - 1)
$$

With a TTFT of 0.3 seconds, a TPOT of 30 ms and 250 tokens: 0.3 + 0.03 × 249 = 7.77 seconds. In a streaming chat, users feel TTFT the most; for a step in a pipeline, only \(T_{\text{e2e}}\) matters.

$$
\text{USD per 1M tokens} = \frac{\text{USD per GPU-hour}}{\text{tokens/s} \times 3600} \times 10^6
$$

With the assumed price of 2.5 USD per hour and 1,000 tokens/s, the cost is about 0.69 USD per million tokens. Double the throughput and the cost halves. So **throughput is the cost lever**, while **TTFT and TPOT are experience constraints**. People also track **goodput**: the number of requests per second that meet the latency targets (SLOs), for example TTFT under 1 second and TPOT under 50 ms.

---

## III. The memory problem: weights and the KV cache

Section I ignored the context to look at the weights only. In real serving, GPU memory has to hold both the weights and the KV cache of every running sequence, and the two compete for the same space.

### 1. Weights at FP16, INT8, INT4

Weight memory is the number of parameters times bytes per parameter: 7B needs 14, 7 and 3.5 GB at FP16, INT8 and INT4; 70B needs 140, 70 and 35 GB. On the assumed 80 GB GPU, 70B FP16 must be split across at least two GPUs, while 70B INT4 fits on one. Since decode is memory-bound, going from 2 to 0.5 bytes per parameter both **saves memory** and **shortens every decode step**.

### 2. How big is the KV cache

In each layer, each context token leaves a key vector and a value vector for each K/V head:

$$
\text{KV bytes} = n_{\text{layers}} \times 2 \times n_{\text{kv heads}} \times d_{\text{head}} \times L \times B \times \text{bytes per value}
$$

\(L\) is the sequence length, \(B\) the number of sequences running together, and the 2 is for K and V. For 7B at FP16 with 8 K/V heads, each token costs 32 × 2 × 8 × 128 × 2 = 131,072 bytes, or 128 KiB.

The code below compares MHA (each Q head has its own K/V, 32 K/V heads), GQA (8 K/V heads) and MQA (1 K/V head) for 16 sequences of 4,096 tokens, and counts how many 4,096-token sequences fit in the 80 − 14 = 66 GB left after the weights.

```python
def kv_cache_gb(m, seq_len, batch, kv_heads=None):
    return kv_bytes_per_token(m, kv_heads) * seq_len * batch / GB

for label, h in [("MHA", 32), ("GQA", 8), ("MQA", 1)]:
    per_tok = kv_bytes_per_token(m7, h)
    total = kv_cache_gb(m7, 4096, 16, h)
    free = GPU["mem_gb"] - m7["params"] * 2 / GB
    fit = int(free // kv_cache_gb(m7, 4096, 1, h))
    print(f"7B {label} kv_heads={h:>2}: {per_tok / 1024:5.0f} KiB/token, "
          f"4096 x 16 = {total:5.1f} GB, fits {fit:>3} seqs of 4096")
m70 = MODELS["70B"]
print(f"70B GQA: {kv_bytes_per_token(m70) / 1024:.0f} KiB/token; "
      f"if MHA (64 heads): {kv_bytes_per_token(m70, 64) / 1024:.0f} KiB/token")
```

```text
7B MHA kv_heads=32:   512 KiB/token, 4096 x 16 =  34.4 GB, fits  30 seqs of 4096
7B GQA kv_heads= 8:   128 KiB/token, 4096 x 16 =   8.6 GB, fits 122 seqs of 4096
7B MQA kv_heads= 1:    16 KiB/token, 4096 x 16 =   1.1 GB, fits 983 seqs of 4096
70B GQA: 320 KiB/token; if MHA (64 heads): 2560 KiB/token
```

![Stacked bars: weight memory plus KV cache for 7B and 70B setups against 80 GB](assets/img/posts/toi-uu-suy-luan-llm/memory-budget.svg "Figure 2. Memory for weights and the KV cache of 16 sequences of 4,096 tokens. With MHA, the 7B KV cache is more than twice the size of the weights. 70B INT4 with a GQA cache fits the assumed 80 GB GPU; 70B INT8 and FP16 do not.")

With MHA, the KV cache of 16 sequences (34.4 GB) is **2.5 times the weights**. In long-context applications such as RAG or agents, the KV cache is what decides how many users can run at once.

### 3. Why GQA and MQA shrink the KV cache

**GQA** (grouped-query attention) splits the Q heads into groups, and each group shares one K/V pair: 32 Q heads and 8 K/V heads means every 4 Q heads share one set. **MQA** (multi-query attention) lets all Q heads share one K/V pair. The KV cache is proportional to the number of K/V heads, so going from 32 to 8 cuts it exactly 4 times, going to 1 cuts it 32 times, and the number of sequences that fit rises from 30 to 122 and then 983. In exchange, the Q heads lose some of their own "view", so MQA can hurt quality; GQA is the balance point many open models choose. The hypothetical 70B with GQA costs 320 KiB per token; with 64-head MHA it would be 2,560 KiB, 8 times more.

---

## IV. Quantization: trading bits for speed

Both the weights and the KV cache are counted as the number of values times the bytes per value. The most direct way to cut both memory and read time is to store each value in fewer bits.

### 1. The idea

Symmetric INT8 quantization represents each real number \(w\) with an integer \(q\) from −127 to 127 plus a scale factor \(s\):

$$
q = \operatorname{round}\left(\frac{w}{s}\right), \qquad s = \frac{\max \lvert w \rvert}{127}, \qquad \hat{w} = q \cdot s
$$

Rounding puts each number off by at most \(s/2\). The question is **which group of numbers** shares an \(s\). If the whole matrix shares one \(s\) (**per-tensor**), a few very large values are enough to inflate \(s\), and every small value is rounded coarsely. If each output channel (each column) has its own \(s\) (**per-channel**), a large value only damages its own column.

### 2. Experiment: a matrix with a few outlier columns

I create a 1,024 × 1,024 weight matrix from a normal distribution, multiply 8 random columns by 30 to mimic channels with unusually large weights, then quantize it four ways and measure the relative error of the weights and of the output \(Y = XW\), also on the normal columns alone.

```python
rng = np.random.default_rng(0)
d_in, d_out = 1024, 1024
W = rng.normal(0, 0.02, size=(d_in, d_out)).astype(np.float32)
outlier = rng.choice(d_out, size=8, replace=False)
W[:, outlier] *= 30                  # 8 columns (output channels) with unusually large weights
X = rng.normal(size=(64, d_in)).astype(np.float32)
normal = np.setdiff1d(np.arange(d_out), outlier)

def fake_quant(W, bits, axis, group=None):
    """Symmetric quantization, then dequantize right away to measure the error."""
    qmax = 2 ** (bits - 1) - 1
    Wg = W if group is None else W.reshape(-1, group, W.shape[1])
    scale = np.abs(Wg).max(axis=axis, keepdims=True) / qmax
    q = np.clip(np.round(Wg / scale), -qmax, qmax)
    return (q * scale).reshape(W.shape)

def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)

Y = X @ W
for name, Wq in [("INT8 per-tensor", fake_quant(W, 8, None)),
                 ("INT8 per-channel", fake_quant(W, 8, 0)),
                 ("INT4 per-channel", fake_quant(W, 4, 0)),
                 ("INT4 group-64", fake_quant(W, 4, 1, group=64))]:
    Yq = X @ Wq
    print(f"{name:17s} err(W)={rel(Wq, W):.4f}  err(Y)={rel(Yq, Y):.4f}  "
          f"err(Y, normal cols)={rel(Yq[:, normal], Y[:, normal]):.4f}")
```

```text
INT8 per-tensor   err(W)=0.0995  err(Y)=0.1026  err(Y, normal cols)=0.2814
INT8 per-channel  err(W)=0.0081  err(Y)=0.0087  err(Y, normal cols)=0.0078
INT4 per-channel  err(W)=0.1439  err(Y)=0.1421  err(Y, normal cols)=0.1427
INT4 group-64     err(W)=0.1081  err(Y)=0.1098  err(Y, normal cols)=0.1080
```

- **INT8 per-tensor** puts a 10% error on the output, and 28% on the normal columns: the outlier columns pushed \(s\) up about 30 times, leaving small weights with only a few integer levels.
- **INT8 per-channel** brings the error below 1%. Same number of bits, only the grouping differs.
- **INT4 per-channel** has just 15 levels (−7 to 7), and the error is about 14%. **INT4 in groups of 64** (each 64-element chunk of a column gets its own \(s\)) brings it down to 11%, at the price of storing one extra scale per 64 numbers.

INT4 methods used in practice also adjust the weights with a little sample data, or use a number format designed for normal distributions, such as NF4 in QLoRA. The rule stays the same: **smaller groups give less error and cost more space for scales**.

*See also:* QLoRA, NF4 and fine-tuning on 4-bit weights, in [Fine-tuning LLMs: turning a general language model into a domain specialist](#post-fine-tuning-llm)

### 3. Quantize only the weights, or the activations too?

- **Weight-only** (for example W4A16): weights are stored in 4 bits and dequantized to 16 bits right inside the compute kernel; the multiplication still runs in 16 bits. The gain is in **bytes read**, so it speeds up **decode** (memory-bound) but does not make prefill faster.
- **Weights and activations** (for example W8A8): both operands are 8-bit integers, and the multiplication runs on integer hardware, which is usually faster. The gain is in **compute**, so it helps **prefill and large batches** (compute-bound).

Activations are harder to quantize: they change with every input, and in large LLMs a small number of **activation channels** are often much larger than the rest, exactly the "outlier columns" scenario above. Common fixes are a separate scale per token, keeping the outlier channels in higher precision, or dividing the activations by a factor and multiplying the weights by the same factor to move the difficulty to the weights.

Quantization must always come with a re-evaluation on your own task, especially for multi-step reasoning or Vietnamese.

*See also:* how to build an evaluation set for an LLM system, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

---

## V. The KV cache: trading memory for compute

If the KV cache costs that much memory, why not drop it? In attention with a causal mask, the token at position \(i\) only looks at tokens \(\le i\). When generating token \(t+1\), the keys and values of the \(t\) earlier tokens **do not change**; only the query of the new token is needed. Without storing them, every step would project K and V again for the whole context.

*See also:* queries, keys, values and the causal mask, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

The code below is a toy single attention head, \(d = 64\), generating 512 tokens, run with and without a cache; it counts FLOPs and checks that both ways give the same result. The input vectors are drawn at random in advance to stand in for generated tokens; the goal is only to count operations.

```python
rng = np.random.default_rng(1)
d, T = 64, 512
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(3))
H = rng.normal(size=(T, d))     # input vectors of T tokens, standing in for generated tokens

def attend(q, K, V):
    s = K @ q / np.sqrt(d)
    p = np.exp(s - s.max())
    return (p / p.sum()) @ V

def decode(use_cache):
    flops, outs, K, V = 0, [], np.empty((0, d)), np.empty((0, d))
    for t in range(1, T + 1):
        if use_cache:              # project only the new token, append to the cache
            K = np.vstack([K, H[t - 1] @ Wk]); V = np.vstack([V, H[t - 1] @ Wv])
            flops += 2 * 2 * d * d
        else:                      # recompute K, V for all t tokens
            K, V = H[:t] @ Wk, H[:t] @ Wv
            flops += 2 * 2 * t * d * d
        q = H[t - 1] @ Wq
        flops += 2 * d * d + 2 * 2 * t * d          # q, then scores and the weighted sum
        outs.append(attend(q, K, V))
    return np.array(outs), flops

out_a, f_a = decode(use_cache=False)
out_b, f_b = decode(use_cache=True)
print(f"no cache: {f_a / 1e6:.1f} MFLOP   cache: {f_b / 1e6:.1f} MFLOP   "
      f"ratio: {f_a / f_b:.1f}x   max diff: {np.abs(out_a - out_b).max():.1e}")
```

```text
no cache: 2189.5 MFLOP   cache: 46.2 MFLOP   ratio: 47.4x   max diff: 1.1e-15
```

The results match up to floating-point error, but the no-cache version costs 47 times more operations. The projection cost at step \(t\) is proportional to \(t\), so the total over \(T\) steps grows with \(T^2\). With a cache, the projections cost a fixed amount per step; the only part that still grows with \(t\) is attention over the cache, which is much cheaper.

The KV cache is a classic trade: spend memory to avoid recomputing. It turns decode from a quadratic compute problem into a **memory reading** problem, and that is why sections I and III matter.

---

## VI. Batching: grouping users to use the whole GPU

Section I showed that during decode the weights are read once for the whole batch, so throughput grows almost for free. To benefit from that, the server has to group many users into one batch, and how it groups them decides how much of the GPU gets used.

### 1. Static and continuous batching

**Static batching** groups \(B\) requests and runs them until **all** are done before accepting a new batch. A request that needs 20 tokens must wait for a batch-mate that needs 120, and its slot sits empty the whole time. **Continuous batching** revisits the batch **after every decode step**: a finished sequence leaves, and a waiting request takes the empty slot at once. The simulation below uses 12 requests and 4 batch slots.

```python
def static_vs_continuous(lengths, slots):
    # static: fixed batches, each batch waits for the longest request of the previous one
    static = sum(max(lengths[i:i + slots]) for i in range(0, len(lengths), slots))
    # continuous: the next request joins as soon as a slot frees up
    free_at = [0] * slots
    for n in lengths:
        k = int(np.argmin(free_at))
        free_at[k] += n
    cont = max(free_at)
    useful = sum(lengths)
    return static, cont, useful / (slots * static), useful / (slots * cont)

lengths = [30, 120, 45, 60, 25, 90, 40, 110, 35, 50, 80, 20]
s, c, us, uc = static_vs_continuous(lengths, slots=4)
print(f"static: {s} steps, util {us:.0%}   continuous: {c} steps, util {uc:.0%}")
```

```text
static: 310 steps, util 57%   continuous: 210 steps, util 84%
```

![Timeline of 12 requests on 4 batch slots, static and continuous batching](assets/img/posts/toi-uu-suy-luan-llm/batching-timeline.svg "Figure 3. The same 12 requests. Static batching makes each batch wait for its longest request, finishing at step 310 with slots busy only 57% of the time. Continuous batching fills free slots at once, finishing at step 210 with 84%.")

For the same work, continuous batching finishes 32% sooner, just by not leaving slots empty. Popular LLM serving frameworks such as vLLM, TensorRT-LLM and TGI all support this kind of batching.

### 2. PagedAttention: allocating KV memory in pages

When a request arrives, we do not know how long it will get. The naive approach reserves one contiguous region for the maximum length, say 4,096 tokens. If sequences average only 800 tokens, about 1 − 800/4,096 ≈ 80% of the reserved memory is wasted. **PagedAttention** borrows the idea of virtual memory from operating systems: the KV cache is split into fixed-size **blocks**, for example 16 tokens, each sequence keeps a table of the blocks it uses, and the blocks do not need to be next to each other. The most a sequence can waste is its last, partly filled block. Sequences with the same system prompt can also **point to the same blocks**.

### 3. Throughput versus latency: a queueing simulation

A larger batch raises throughput but makes each step slower, because more KV cache must be read. I simulate a server running 7B FP16 on the assumed GPU: requests arrive as a Poisson process at `rate` requests per second; prompts are uniform between 200 and 1,000 tokens; outputs follow a geometric distribution with a mean of 200 tokens (at most 1,000); continuous batching holds at most `max_batch` sequences; the prefill of a new request blocks the whole batch; each step's time comes from `step_ms` in section I.

```python
from collections import deque

def simulate(rate, max_batch, n_req=1500, seed=7, m=m7):
    rng = np.random.default_rng(seed)
    arrive = np.cumsum(rng.exponential(1 / rate, n_req))
    prompt = rng.integers(200, 1001, n_req)
    out = np.minimum(rng.geometric(1 / 200, n_req), 1000)
    first, done = np.zeros(n_req), np.zeros(n_req)
    t, nxt, queue, active = 0.0, 0, deque(), []   # active: [id, context, tokens left]
    while nxt < n_req or queue or active:
        while nxt < n_req and arrive[nxt] <= t:
            queue.append(nxt); nxt += 1
        if not queue and not active:
            t = arrive[nxt]; continue
        while queue and len(active) < max_batch:   # admit new requests: prefill blocks the whole batch
            i = queue.popleft()
            t += prefill_ms(m, prompt[i]) / 1000
            first[i] = t
            active.append([i, prompt[i] + 1, out[i] - 1])
        t += step_ms(m, len(active), sum(a[1] for a in active)) / 1000
        for a in active:
            a[1] += 1; a[2] -= 1
            if a[2] <= 0:
                done[a[0]] = t
        active = [a for a in active if a[2] > 0]
    ttft = first - arrive
    tpot = (done - first)[out > 1] / (out[out > 1] - 1)
    return out.sum() / (done.max() - arrive[0]), ttft.mean(), np.percentile(ttft, 95), tpot.mean()

print("rate  batch  tokens/s  TTFT mean  TTFT p95  TPOT mean")
for rate, mb in [(0.5, 1), (0.5, 64), (5, 64), (10, 64), (20, 64), (20, 256), (30, 256)]:
    thr, tm, tp, tpot = simulate(rate, mb)
    print(f"{rate:>4} {mb:>6} {thr:>9.0f} {tm:>9.2f}s {tp:>8.2f}s {tpot * 1000:>8.1f}ms")
```

```text
rate  batch  tokens/s  TTFT mean  TTFT p95  TPOT mean
 0.5      1       101      3.72s    13.78s      7.0ms
 0.5     64       101      0.03s     0.05s      7.2ms
   5     64       995      0.04s     0.06s      8.8ms
  10     64      1944      0.04s     0.08s     11.6ms
  20     64      3147      6.68s    13.72s     18.6ms
  20    256      3664      0.07s     0.15s     29.4ms
  30    256      4243      4.52s    11.00s     54.0ms
```

The peak KV cache in the batch-256 runs is about 28 GB (I checked separately), still under the 66 GB that is free. The table tells a clear story:

- **Batch 1, 0.5 requests/s:** each request holds the machine for about 1.4 seconds, so the machine is busy about 70% of the time, and mean TTFT is 3.7 seconds, with p95 at 13.8 seconds.
- **Same load, batch 64:** TTFT drops to 0.03 seconds because requests no longer wait for each other.
- **More load with batch 64:** throughput grows almost linearly to about 1,900 tokens/s at 10 requests/s, and TPOT rises from 7 to 11.6 ms, partly because the prefills of newcomers cut in between decode steps. At 20 requests/s, batch 64 cannot keep up and TTFT jumps to 6.7 seconds.
- **Raising the cap to 256:** TTFT returns to 0.07 seconds but TPOT goes up to 29 ms. At 30 requests/s the system saturates again.

![Throughput against time per token as the batch grows, for 7B FP16 and 70B INT4](assets/img/posts/toi-uu-suy-luan-llm/throughput-latency.svg "Figure 4. Ideal bound with a 1,200-token context per sequence on the assumed GPU. A bigger batch pushes throughput up very fast at first, then has to be paid for with time per token.")

In Figure 4 the curve first goes almost straight up: throughput rises sharply while latency barely changes. Later it flattens: adding people just makes everyone wait longer. Running well means picking the point where TPOT still meets the SLO. To reduce prefill interference, people use **chunked prefill** (cutting a long prompt into small pieces interleaved with decode steps) or **split prefill and decode onto two groups of machines**.

---

## VII. Other levers

Besides quantization and batching, there are several other ways to cut decode time or the number of tokens to process.

### 1. Speculative decoding: guess first, check later

The idea builds directly on section I: while memory-bound, running the large model on 5 tokens costs about the same as on 1 token. So we let a small **draft model** guess \(k\) tokens ahead, then have the large model **check all \(k\) tokens in one pass**: it accepts the correct tokens at the start, stops at the first wrong one and generates one correct token there itself. With an acceptance rule based on the probability ratio between the two models, the output distribution is **identical** to the large model's: faster without changing quality.

Suppose each draft token is accepted independently with probability \(\alpha\). The expected number of tokens per large-model pass is:

$$
\mathbb{E}[\text{tokens}] = \sum_{i=0}^{k} \alpha^{i} = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

If one draft step costs \(c\) times one large-model step, the speedup is roughly \(\mathbb{E}[\text{tokens}] / (1 + kc)\). The code below computes the formula and checks it with Monte Carlo, with \(c = 0.05\) (an assumption).

```python
def expected_tokens(alpha, k):
    # tokens gained per large-model pass: accepted draft tokens + 1
    return (1 - alpha ** (k + 1)) / (1 - alpha)

def simulate_spec(alpha, k, n=200_000, seed=3):
    acc = np.random.default_rng(seed).random((n, k)) < alpha
    n_ok = np.where(acc.all(axis=1), k, acc.argmin(axis=1))   # number of leading draft tokens accepted
    return (n_ok + 1).mean()

c = 0.05   # assumption: one draft step costs 5% of one large-model step
for alpha in [0.6, 0.8, 0.9]:
    for k in [2, 4, 8]:
        e = expected_tokens(alpha, k)
        print(f"alpha={alpha} k={k}: E[tokens]={e:.2f} (sim {simulate_spec(alpha, k):.2f}), "
              f"speedup ~ {e / (1 + k * c):.2f}x")
```

```text
alpha=0.6 k=2: E[tokens]=1.96 (sim 1.96), speedup ~ 1.78x
alpha=0.6 k=4: E[tokens]=2.31 (sim 2.30), speedup ~ 1.92x
alpha=0.6 k=8: E[tokens]=2.47 (sim 2.47), speedup ~ 1.77x
alpha=0.8 k=2: E[tokens]=2.44 (sim 2.44), speedup ~ 2.22x
alpha=0.8 k=4: E[tokens]=3.36 (sim 3.36), speedup ~ 2.80x
alpha=0.8 k=8: E[tokens]=4.33 (sim 4.32), speedup ~ 3.09x
alpha=0.9 k=2: E[tokens]=2.71 (sim 2.71), speedup ~ 2.46x
alpha=0.9 k=4: E[tokens]=4.10 (sim 4.09), speedup ~ 3.41x
alpha=0.9 k=8: E[tokens]=6.13 (sim 6.12), speedup ~ 4.38x
```

- **The acceptance rate decides everything.** With \(\alpha = 0.6\), even guessing 8 tokens yields only about 2.5 tokens per pass; with \(\alpha = 0.9\) it yields more than 6.
- **Guessing too far can backfire:** with \(\alpha = 0.6\), \(k = 8\) is slower than \(k = 4\), because the last draft tokens are almost always thrown away.
- **The gain depends on load.** The assumption "checking \(k+1\) tokens costs one step" only holds while memory-bound. With a large batch, close to compute-bound, every rejected draft token is wasted compute. \(\alpha\) is high when the text is predictable: code, templated JSON.

### 2. Prompt caching: do not prefill what you already prefilled

Many requests share an opening: a long system prompt, tool-use instructions, the same document. The KV of the shared part is identical, so **prompt caching** (prefix caching) keeps and reuses it, prefilling only the new part, which cuts both compute and TTFT. The condition is that the shared part must be **identical token by token and come first**: one timestamp inserted at the top of the system prompt is enough to break the cache. The rule: fixed content first, changing content last.

### 3. Shorter prompts and output limits

The two cheapest levers do not touch the GPU. **Input tokens** are paid for in prefill: drop extra few-shot examples, include only the relevant document chunks, summarize the conversation history. **Output tokens** are much more expensive, because each one is a sequential decode step: set a maximum token limit, use stop sequences, ask for a compact format such as JSON with fixed fields. With agents, the context grows after every tool-call round, so these two levers matter even more.

*See also:* prompt structure and the agent loop, in [LLMs, prompt engineering and AI agents](#post-ai-agents)

### 4. Routing: the small model first

Not every question needs 70B. **Model routing** sends easy requests to a small model. The router can be simple rules, a small classifier, or a **cascade**: the small model answers first, and only if its confidence is low or the answer fails a check (for example malformed JSON) is the large model called. The hard part is measuring the share of requests the small model handles well enough.

### 5. Distillation

**Distillation** uses the large model to generate answers for many task inputs, then fine-tunes a small model on them. For a narrow task such as classifying tickets, a distilled small model is often good enough to carry most of the traffic.

---

## VIII. Putting it together: a cost estimate for a product

### 1. Cost per million output tokens

The `serving` function below picks the largest batch that memory can hold (average context of 1,200 tokens, 10% of memory kept spare, at most 256), then converts the time per step into cost. The ideal bound from section I is too optimistic, so I multiply by an efficiency factor of 40% (an assumption). The numbers are only meaningful relative to each other.

```python
EFF = 0.4      # assumption: a real system reaches about 40% of the ideal bound
CTX = 1200     # average context length of each decoding sequence

def serving(m, wbytes, n_gpu=1, max_batch=256):
    free = n_gpu * GPU["mem_gb"] * GB * 0.9 - m["params"] * wbytes   # keep 10% spare
    b = int(min(max_batch, free // (kv_bytes_per_token(m) * CTX)))
    if b < 1:
        return None
    # treat n_gpu GPUs as one GPU with n_gpu times the bandwidth and FLOPs (ignores communication)
    t = step_ms(m, b, b * CTX, wbytes) / n_gpu
    tok_s = EFF * b / t * 1000
    usd_per_m = n_gpu * GPU["usd_per_hour"] / (tok_s * 3600) * 1e6
    return b, t / EFF, tok_s, usd_per_m

for name, wb, ng in [("7B FP16", 2, 1), ("7B INT4", 0.5, 1),
                     ("70B FP16", 2, 1), ("70B FP16", 2, 2), ("70B INT4", 0.5, 1)]:
    r = serving(MODELS[name.split()[0]], wb, ng)
    if r is None:
        print(f"{name:9s} x{ng} GPU: does not fit"); continue
    b, tpot, tok_s, usd = r
    print(f"{name:9s} x{ng} GPU: batch {b:>3}, TPOT {tpot:5.1f} ms, "
          f"{tok_s:6.0f} tokens/s, {usd:5.2f} USD per 1M output tokens")
```

```text
7B FP16   x1 GPU: batch 256, TPOT  67.8 ms,   3774 tokens/s,  0.18 USD per 1M output tokens
7B INT4   x1 GPU: batch 256, TPOT  54.7 ms,   4680 tokens/s,  0.15 USD per 1M output tokens
70B FP16  x1 GPU: does not fit
70B FP16  x2 GPU: batch  10, TPOT  90.0 ms,    111 tokens/s, 12.49 USD per 1M output tokens
70B INT4  x1 GPU: batch  94, TPOT 109.7 ms,    857 tokens/s,  0.81 USD per 1M output tokens
```

- 70B FP16 on two assumed GPUs has only 4 GB left for the KV cache, so the batch is at most 10, and it costs about 15 times more per output token than 70B INT4 despite using twice the GPUs. **Memory for the KV cache decides the batch, and the batch decides the cost.**
- For 7B, INT4 is only about 19% cheaper than FP16: at batch 256, reading the KV cache and computing already take longer than reading the weights.
- TPOT in the large-batch setups is 55–110 ms. If the SLO requires under 50 ms, we must reduce the batch and accept a higher cost.

### 2. A complete example

An internal document Q&A assistant gets 200,000 requests per day, each with 1,500 input tokens (1,000 of them a shared system prompt and documents) and 250 output tokens. I compute the GPU-hours per day for four options, counting both prefill and decode.

```python
REQ_PER_DAY, IN_TOK, OUT_TOK = 200_000, 1500, 250
SHARED_PREFIX = 1000   # shared system prompt + documents, cacheable

def daily_gpu_hours(m, wbytes, n_gpu, cached_prefix=0, route_small=0.0):
    hours = 0.0
    for model, w, ng, share in [(m, wbytes, n_gpu, 1 - route_small),
                                (m7, 0.5, 1, route_small)]:
        if share == 0:
            continue
        reqs = REQ_PER_DAY * share
        pre_s = prefill_ms(model, IN_TOK - cached_prefix) / 1000 / EFF / ng
        _, _, tok_s, _ = serving(model, w, ng)
        hours += ng * (reqs * pre_s + reqs * OUT_TOK / tok_s) / 3600
    return hours

scenarios = [("70B FP16 on 2 GPUs", dict(m=m70, wbytes=2, n_gpu=2)),
             ("70B INT4", dict(m=m70, wbytes=0.5, n_gpu=1)),
             ("+ prefix caching", dict(m=m70, wbytes=0.5, n_gpu=1, cached_prefix=SHARED_PREFIX)),
             ("+ route 70% to 7B INT4", dict(m=m70, wbytes=0.5, n_gpu=1,
                                             cached_prefix=SHARED_PREFIX, route_small=0.7))]
for label, kw in scenarios:
    h = daily_gpu_hours(**kw)
    print(f"{label:24s} {h:6.1f} GPU-hours/day  ~{h * GPU['usd_per_hour'] * 30:7.0f} USD/month")
```

```text
70B FP16 on 2 GPUs        347.1 GPU-hours/day  ~  26033 USD/month
70B INT4                  113.4 GPU-hours/day  ~   8507 USD/month
+ prefix caching           48.6 GPU-hours/day  ~   3646 USD/month
+ route 70% to 7B INT4     18.9 GPU-hours/day  ~   1420 USD/month
```

From about 26,000 USD down to about 1,400 USD per month, under my assumptions:

1. **INT4 quantization** cuts about 2/3 of the cost, mainly because it frees memory for a large batch.
2. After that, **prefill takes about 86%** of the GPU-hours (97.2 of 113.4 hours). For input-heavy applications such as RAG, input tokens are the big expense, so **prefix caching** cuts more than half again.
3. **Routing 70% of requests to 7B INT4** cuts another 60% or so, but only if 7B really answers that 70% well. The 70% has to be measured with an evaluation.

18.9 GPU-hours a day is less than one GPU on average, but the number of GPUs to rent is set by the **peak hour** plus spare capacity for failures. The 40% factor is also a guess: before committing a budget, measure real throughput with simulated traffic.

### 3. Checklist

1. **Measure before optimizing:** TTFT, TPOT, throughput, goodput against the SLO, cost split into input and output tokens.
2. **Estimate on the back of an envelope:** do the weights fit, how big is the KV cache for the target batch and context, is decode memory-bound or compute-bound.
3. **Choose a model with GQA** if you need long contexts or many concurrent users.
4. **Quantize the weights** and **re-evaluate** on your own task's test set.
5. **Use a serving framework with continuous batching and a paged KV cache**, turn on prefix caching, and cut extra tokens on both input and output.
6. **Consider speculative decoding, routing and distillation**, and plan for the peak hour.

### 4. Common interview questions

1. **Why is decode slower than prefill per token?** Hint: decode reads all the weights at every step; arithmetic intensity is roughly the batch size, far below the ridge point.
2. **Compute the KV cache for a given load. Why does GQA help?** Hint: layers × 2 × K/V heads × head_dim × length × batch × bytes; GQA reduces the number of K/V heads.
3. **How do per-tensor and per-channel differ? When is weight-only enough?** Hint: outliers inflate a shared scale. Weight-only helps memory-bound decode; W8A8 helps prefill and large batches.
4. **What problems do continuous batching and PagedAttention solve?** Hint: empty batch slots caused by different output lengths; over-reservation and fragmentation of KV memory.
5. **Does speculative decoding change the output, and when does it not help?** Hint: no change, thanks to the acceptance and resampling rule; it does not help when the acceptance rate is low or the system is already compute-bound.
6. **The GPU bill is too high. Where do you start?** Hint: split the cost into prefill and decode; if prefill is large, cache prefixes and trim prompts; if decode is large, quantize, increase the batch, route.

Almost every technique in this post follows from two sentences: decode is limited by memory, and the KV cache takes up memory. With those two sentences and a few multiplications, I can estimate a system before renting the first GPU.
