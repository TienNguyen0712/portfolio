---
category: "dl"
date: { "vi": "26/11/2026", "en": "Nov 26, 2026" }
title:
  {
    "vi": "Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại",
    "en": "The Transformer architecture: the foundation of modern AI models",
  }
description:
  {
    "vi": "Từ một câu văn đơn giản đến cách máy tính hiểu ngữ cảnh: tokenization, embedding, positional encoding, self-attention, multi-head attention, encoder và decoder.",
    "en": "From a simple sentence to how a machine understands context: tokenization, embeddings, positional encoding, self-attention, multi-head attention, the encoder and the decoder.",
  }
tags:
  {
    "vi": ["Học sâu", "LLM", "AI tạo sinh", "Transformer"],
    "en": ["Deep learning", "LLM", "Generative AI", "Transformer"],
  }
views: 20
---

## I. Tại sao Transformer lại quan trọng?

Giả sử bạn đưa cho máy tính câu sau:

> "The animal didn't cross the street because it was too tired"

Làm thế nào để máy tính hiểu chữ **"it"** đang nói đến **"the animal"** chứ không phải "the street"? Đây là một trong những bài toán cốt lõi của xử lý ngôn ngữ tự nhiên: hiểu được mối quan hệ giữa các từ trong một câu.

Các mô hình truyền thống như RNN hay LSTM xử lý dữ liệu tuần tự: đọc từng từ theo thứ tự và cập nhật một trạng thái ẩn sau mỗi bước. Cách làm này có ba hạn chế:

- Khó ghi nhớ thông tin ở xa: muốn nối "it" với "animal", thông tin về "animal" phải đi qua mọi bước ở giữa mà không bị phai.
- Không song song hóa được: bước thứ \(t\) phải chờ bước \(t-1\) xong, nên huấn luyện trên GPU rất chậm.
- Khó nắm bắt quan hệ phức tạp trong những câu dài.

Năm 2017, bài báo *Attention Is All You Need* (Vaswani và cộng sự) giới thiệu Transformer và thay đổi cách máy tính xử lý ngôn ngữ. Transformer vẫn dùng những lớp nơ-ron quen thuộc. Cái mới là cách nó mô hình hóa quan hệ giữa các thành phần trong dữ liệu: mọi token được so sánh trực tiếp với mọi token khác, và tất cả được tính **song song** trong cùng một bước.

Bài viết này đi qua từng thành phần của Transformer theo đúng thứ tự dữ liệu chảy qua mô hình: tokenization, embedding, positional encoding, self-attention, multi-head attention, rồi ghép chúng thành encoder và decoder. Mỗi phần có công thức và ví dụ tính tay, nên bạn có thể tự kiểm tra từng bước.

![RNN đọc tuần tự, Transformer so sánh mọi cặp token cùng lúc](assets/img/posts/transformer/rnn-vs-transformer.svg "Hình 1. RNN phải truyền thông tin qua từng bước, còn Transformer nối trực tiếp “it” với “animal” trong một bước")

---

## II. Transformer hoạt động như thế nào?

Transformer nguyên bản có hai thành phần chính:

1. **Encoder:** đọc câu đầu vào và biểu diễn nó thành các vector giàu ngữ cảnh.
2. **Decoder:** dùng thông tin từ encoder để sinh câu đầu ra, từng token một.

Ví dụ với bài toán dịch máy:

```
Input:  I love AI
Output: Tôi yêu AI
```

Quá trình diễn ra như sau:

1. Tách câu đầu vào thành các **token**.
2. Đổi mỗi token thành một **vector số** (embedding) và cộng thêm thông tin **vị trí**.
3. **Encoder** phân tích quan hệ giữa các token.
4. **Decoder** dùng kết quả của encoder cùng những token đã sinh để dự đoán token tiếp theo.
5. Lặp lại bước 4 cho đến khi gặp token kết thúc, rồi ghép các token thành câu.

![Các bước xử lý của Transformer](assets/img/posts/transformer/pipeline.svg "Hình 2. Từ văn bản đến xác suất của token tiếp theo")

### 1. Tokenization: máy tính không đọc như con người

Máy tính không hiểu trực tiếp câu văn. Trước hết, văn bản cần được chia thành các đơn vị nhỏ gọi là **token**. Quá trình này gọi là tokenization. Mỗi token sau đó được gán một số hiệu (token ID) trong từ điển (vocabulary) của mô hình.

```
Input:        "I love AI"
Tokens:       [I, love, AI]
Token IDs:    [101, 205, 932]   (minh họa)
```

Token **không nhất thiết là một từ hoàn chỉnh**. Nó có thể là một từ, một phần của từ hoặc một dấu câu. Các mô hình hiện đại dùng tokenization theo **subword**, phổ biến nhất là BPE (Byte-Pair Encoding). Ví dụ, "unbelievable" có thể bị tách thành `un` + `believ` + `able`. Nhờ vậy, mô hình vẫn xử lý được những từ chưa từng gặp, chỉ với một từ điển khoảng vài chục nghìn token.

### 2. Embedding: biến token thành vector

Token ID chỉ là một con số, không mang ý nghĩa. Embedding là bước chuyển từ ngôn ngữ sang toán học: mỗi token ID được ánh xạ thành một vector có số chiều cố định. Ví dụ với embedding 4 chiều:

| Token | Embedding (4 chiều) |
| --- | --- |
| I | 0.2, 0.1, 0.5, 0.3 |
| love | 0.4, 0.8, 0.2, 0.1 |
| AI | 0.7, 0.3, 0.9, 0.2 |

Trong thực tế, embedding thường có hàng trăm đến hàng nghìn chiều (Transformer nguyên bản dùng 512). Các giá trị này **được học** trong quá trình huấn luyện, nên những token có nghĩa gần nhau sẽ có vector gần nhau.

Embedding đưa token vào một không gian vector, nơi mô hình học được đặc trưng ngữ nghĩa. Nhưng bản thân embedding không chứa thông tin về **vị trí** của token trong câu, nên cần thêm bước positional encoding.

### 3. Positional Encoding: làm sao Transformer biết thứ tự từ?

Xét hai câu:

- The dog bites the man
- The man bites the dog

Hai câu có cùng các từ nhưng nghĩa ngược nhau. Self-attention tự nó không quan tâm thứ tự: nếu đảo vị trí các token, kết quả chỉ bị đảo theo. Vì vậy, Transformer cộng thêm thông tin vị trí vào embedding:

$$
X = \text{Embedding} + \text{PositionalEncoding}
$$

Transformer nguyên bản dùng positional encoding dạng sin và cos:

$$
PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

Trong đó:

- \(pos\): vị trí của token trong câu.
- \(i\): chỉ số chiều của vector.
- \(d\): số chiều của embedding.

Mỗi chiều là một sóng có tần số khác nhau, nên mỗi vị trí nhận một "dấu vân tay" riêng, và khoảng cách giữa hai vị trí có thể suy ra từ hai dấu vân tay đó.

Lưu ý: Transformer nguyên bản dùng sinusoidal positional encoding, nhưng các mô hình hiện đại còn dùng nhiều cách khác, như **learned positional embedding** (BERT, GPT-2) và **RoPE** (LLaMA và phần lớn LLM ngày nay).

### 4. Self-Attention: trái tim của Transformer

Xét câu:

```
The cat sat on the mat because it was tired
```

Khi xử lý từ **it**, mô hình cần biết những token nào trong câu liên quan đến nó. **Self-attention** cho phép mỗi token tính mức độ liên quan với mọi token khác, rồi tổng hợp thông tin từ chúng.

**4.1. Query, Key và Value là gì?**

Hãy hình dung một hệ thống tìm kiếm:

- **Query (Q):** tôi đang tìm thông tin gì?
- **Key (K):** mỗi token có đặc điểm gì để được đối chiếu?
- **Value (V):** nội dung thông tin mà token đó cung cấp.

Từ ma trận đầu vào \(X\) (mỗi hàng là một token), Transformer tạo ra ba ma trận:

$$
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
$$

Trong đó \(W_Q, W_K, W_V\) là các ma trận trọng số được học trong quá trình huấn luyện. Cùng một token nhưng đóng ba vai khác nhau: khi đi hỏi (Q), khi được so khớp (K) và khi cung cấp nội dung (V).

**4.2. Tính attention**

Bước 1, đo mức độ liên quan giữa mọi cặp token bằng tích vô hướng:

$$
\text{Scores} = QK^\top
$$

Bước 2, chia cho \(\sqrt{d_k}\) rồi chuẩn hóa bằng softmax để mỗi hàng thành một phân phối xác suất:

$$
\text{AttentionWeights} = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)
$$

Bước 3, dùng các trọng số đó để tổng hợp thông tin từ V:

$$
\boxed{\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V}
$$

Đây là công thức cốt lõi của **Scaled Dot-Product Attention**.

![Luồng tính Scaled Dot-Product Attention](assets/img/posts/transformer/attention-flow.svg "Hình 3. X được chiếu thành Q, K, V; điểm số QKᵀ được chia √dₖ, qua softmax rồi nhân với V")

**Vì sao phải chia cho \(\sqrt{d_k}\)?** Nếu các phần tử của q và k có trung bình 0 và phương sai 1, thì tích vô hướng của chúng có phương sai bằng \(d_k\). Với \(d_k = 64\), điểm số dao động cỡ ±8 đến ±16. Softmax của những số lớn như vậy gần như dồn hết vào một token, gradient gần bằng 0 và mô hình học rất chậm. Chia cho \(\sqrt{d_k}\) đưa phương sai về 1, giữ softmax ở vùng "mềm".

**4.3. Ví dụ tính tay**

Lấy ba token với \(d_k = 2\), xét query của **it**:

| Token | Key \(k\) | Value \(v\) |
| --- | --- | --- |
| cat | (2, 0) | (1, 0) |
| sat | (0, 1) | (0, 1) |
| it | (1, 1) | (0.5, 0.5) |

Với \(q_{it} = (1, 0)\):

1. Điểm số \(q \cdot k\): cat = 2, sat = 0, it = 1.
2. Chia \(\sqrt{2} \approx 1.414\): (1.414, 0, 0.707).
3. Softmax: \(e^{1.414} \approx 4.11\), \(e^{0} = 1\), \(e^{0.707} \approx 2.03\), tổng ≈ 7.14, nên trọng số ≈ **(0.58, 0.14, 0.28)**.
4. Tổng có trọng số của V: \(0.58 \cdot (1, 0) + 0.14 \cdot (0, 1) + 0.28 \cdot (0.5, 0.5) \approx (0.72, 0.28)\).

Vector mới của "it" giờ mang phần lớn thông tin của "cat": self-attention đã đưa ngữ cảnh của câu vào biểu diễn của token này.

**4.4. Trực quan hóa trên cả câu**

Giả sử trọng số attention của token **it** trên câu `The cat sat because it was tired` như sau:

| Token | Attention weight |
| --- | --- |
| The | 0.02 |
| cat | 0.65 |
| sat | 0.05 |
| because | 0.03 |
| it | 0.10 |
| was | 0.05 |
| tired | 0.10 |

![Trọng số attention từ token “it”](assets/img/posts/transformer/attention-it.svg "Hình 4. Token “it” tập trung phần lớn sự chú ý vào “cat” (số liệu minh họa)")

Lưu ý: trọng số attention không phải lúc nào cũng giải thích đầy đủ cách mô hình suy luận. Ví dụ trên chỉ mang tính trực quan.

### 5. Multi-Head Attention: vì sao cần nhiều head?

Một câu chứa nhiều loại quan hệ cùng lúc:

- Quan hệ ngữ pháp (chủ ngữ và động từ).
- Quan hệ ngữ nghĩa.
- Quan hệ giữa đại từ và danh từ được nhắc tới.
- Quan hệ giữa các từ ở xa nhau.

Một attention head chỉ tạo ra một bộ trọng số, nên dễ bị giới hạn trong một kiểu quan hệ. Transformer giải quyết bằng **multi-head attention**: chạy song song nhiều head, mỗi head có bộ \(W_Q, W_K, W_V\) riêng.

Hãy tưởng tượng 8 chuyên gia cùng đọc một câu:

- Head 1 chú ý đến quan hệ chủ ngữ và động từ.
- Head 2 chú ý đến danh từ và tính từ đi kèm.
- Head 3 chú ý đến đại từ và danh từ được tham chiếu.
- Các head khác học những quan hệ khác.

Đây chỉ là cách diễn giải trực quan. Không ai phân công cố định việc cho từng head; mỗi head tự học vai trò của mình trong quá trình huấn luyện.

$$
\text{head}_i = \text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)
$$

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W_O
$$

Mỗi head làm việc trên không gian nhỏ hơn: với \(d_{model} = 512\) và \(h = 8\) head, mỗi head có \(d_k = 512 / 8 = 64\) chiều. Vì vậy, 8 head tốn chi phí gần bằng một head lớn.

### 6. Feed Forward Network: xử lý thông tin sau attention

Sau multi-head attention, biểu diễn của mỗi token được đưa qua một mạng Feed Forward (FFN) gồm hai lớp tuyến tính và hàm kích hoạt ReLU:

$$
\text{FFN}(x) = \max(0,\ xW_1 + b_1)\,W_2 + b_2
$$

Lớp ẩn thường rộng gấp 4 lần \(d_{model}\) (2048 so với 512 trong bài báo gốc).

Có thể hiểu đơn giản:

- **Attention** trộn thông tin **giữa các token**.
- **FFN** biến đổi biểu diễn **của từng token** một cách phi tuyến.

FFN được áp dụng **độc lập cho từng vị trí**, nhưng dùng **chung trọng số** cho mọi vị trí trong cùng một lớp. Phần lớn tham số của một Transformer nằm ở các lớp FFN.

### 7. Residual Connection và Layer Normalization

Hai thành phần này hay bị người mới bỏ qua, nhưng thiếu chúng thì không huấn luyện được mạng sâu.

**Residual connection** cho thông tin đầu vào đi qua một đường tắt:

$$
\text{Output} = x + F(x)
$$

Gradient có thể chảy thẳng qua phép cộng mà không bị nhỏ dần qua nhiều lớp, nhờ đó xếp chồng hàng chục lớp vẫn học được.

**Layer normalization** chuẩn hóa vector của mỗi token về trung bình 0 và phương sai 1 (rồi co giãn bằng tham số học được), giúp quá trình huấn luyện ổn định hơn.

Hai bước này luôn đi cùng nhau, gọi là **Add & Norm**:

$$
x \leftarrow \text{LayerNorm}(x + \text{Sublayer}(x))
$$

Lưu ý: Transformer nguyên bản dùng **Post-LayerNorm** (chuẩn hóa sau phép cộng như trên). Hầu hết kiến trúc hiện đại dùng **Pre-LayerNorm**, \(x + \text{Sublayer}(\text{LayerNorm}(x))\), vì nó ổn định hơn khi mạng rất sâu.

---

## III. Ghép tất cả thành Encoder và Decoder

Các thành phần ở phần II được lắp thành hai loại khối lặp lại: encoder layer để hiểu câu đầu vào và decoder layer để sinh câu đầu ra.

### 1. Một encoder layer

Mỗi encoder layer gồm hai khối, mỗi khối theo sau bởi Add & Norm:

1. Multi-head self-attention, rồi Add & Norm.
2. Feed forward, rồi Add & Norm.

Transformer nguyên bản xếp chồng **6 encoder layer**. Đầu ra của lớp này là đầu vào của lớp tiếp theo, nên biểu diễn càng lên cao càng giàu ngữ cảnh.

### 2. Decoder: Transformer sinh câu trả lời thế nào?

Nếu encoder phân tích đầu vào, thì decoder tạo ra đầu ra. Mỗi decoder layer có ba khối:

1. **Masked multi-head self-attention:** các token đầu ra nhìn nhau, nhưng chỉ nhìn về phía trước.
2. **Cross-attention:** Query lấy từ decoder, còn Key và Value lấy từ đầu ra của encoder. Nhờ đó decoder "tra cứu" câu đầu vào khi viết câu dịch.
3. **Feed forward.**

![Kiến trúc Encoder và Decoder của Transformer](assets/img/posts/transformer/encoder-decoder.svg "Hình 5. Transformer nguyên bản: N lớp encoder và N lớp decoder (N = 6), nối với nhau qua cross-attention")

### 3. Masked self-attention

Khi sinh câu `Tôi yêu trí tuệ nhân tạo`, nếu mô hình đang dự đoán từ tiếp theo sau **Tôi yêu**, nó không được phép nhìn thấy những token tương lai chưa được sinh ra. **Causal mask** đảm bảo điều này bằng cách đặt điểm số của các vị trí tương lai thành \(-\infty\) trước softmax:

$$
\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right), \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

Vì \(e^{-\infty} = 0\), các token tương lai nhận trọng số đúng bằng 0.

![Causal mask dạng ma trận tam giác dưới](assets/img/posts/transformer/causal-mask.svg "Hình 6. Mỗi vị trí chỉ được nhìn chính nó và các vị trí trước đó")

### 4. Lớp đầu ra

Cuối cùng, biểu diễn của decoder đi qua một lớp Linear và softmax để tạo phân phối xác suất trên toàn bộ từ điển:

$$
P(\text{token} \mid \text{context}) = \text{softmax}(W_o x + b_o)
$$

Mô hình chọn token tiếp theo theo một **chiến lược giải mã**: greedy (chọn token xác suất cao nhất), beam search (giữ vài câu ứng viên tốt nhất), hoặc lấy mẫu với temperature và top-p (phổ biến ở chatbot).

### 5. Huấn luyện và suy luận khác nhau thế nào?

- **Huấn luyện (teacher forcing):** decoder nhận **câu đích đúng** dịch phải một vị trí, rồi dự đoán token tiếp theo ở **mọi vị trí cùng lúc**. Nhờ causal mask, việc này chạy song song mà không bị "nhìn trộm" đáp án. Loss là cross-entropy giữa phân phối dự đoán và token đúng.
- **Suy luận (autoregressive):** không có câu đích, nên mô hình sinh **từng token một**. Token vừa sinh được nối vào đầu vào và đưa lại vào decoder, cho đến khi gặp token kết thúc.

*Xem thêm:* softmax, cross-entropy và cách gradient cập nhật trọng số, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

---

## IV. Thử nghiệm: Transformer xử lý một câu thế nào?

Để thấy dữ liệu thay đổi kích thước ra sao qua từng bước ở trên, hãy đưa câu `I love AI` qua encoder:

| Giai đoạn | Kết quả | Kích thước |
| --- | --- | --- |
| Input | `I love AI` | 1 câu |
| Tokenization | `[I, love, AI]` | 3 token |
| Token IDs | `[12, 45, 89]` (giả định) | 3 số |
| Embedding | 3 vector | 3 × 512 |
| Positional encoding | Cộng thêm thông tin vị trí | 3 × 512 |
| Self-attention | Ma trận trọng số giữa 3 token | 3 × 3 cho mỗi head |
| Multi-head attention | Ghép 8 head rồi chiếu lại | 3 × 512 |
| FFN | Biến đổi từng token | 3 × 2048 rồi về 3 × 512 |
| Output | Biểu diễn có ngữ cảnh của từng token | 3 × 512 |

Kích thước **không đổi** qua mỗi lớp (3 × 512), nên có thể xếp chồng bao nhiêu lớp tùy ý.

**Cấu hình Transformer "base" trong bài báo gốc:**

| Siêu tham số | Giá trị |
| --- | --- |
| Số lớp encoder và decoder (N) | 6 |
| \(d_{model}\) | 512 |
| Số head (h) | 8 |
| \(d_k = d_v\) | 64 |
| \(d_{ff}\) (lớp ẩn FFN) | 2048 |
| Số tham số | khoảng 65 triệu |

---

## V. Điểm yếu của Transformer

Những lựa chọn thiết kế ở trên cũng có cái giá của chúng:

- **Chi phí bậc hai theo độ dài:** ma trận attention có kích thước \(n \times n\). Với 4.096 token, mỗi head ở mỗi lớp phải tính khoảng 16,7 triệu điểm số. Đây là lý do LLM có giới hạn context, và là động lực cho các kỹ thuật như FlashAttention hay sparse attention.
- **Tốn dữ liệu và tài nguyên:** Transformer ít giả định sẵn về cấu trúc dữ liệu, nên cần rất nhiều dữ liệu và GPU để học tốt.
- **Sinh văn bản tuần tự:** dù huấn luyện song song được, khi suy luận vẫn phải sinh từng token. Kỹ thuật KV cache giúp không phải tính lại Key và Value của các token cũ.

---

## VI. Từ Transformer đến BERT, GPT và các mô hình hiện đại

Các mô hình nổi tiếng ra đời sau Transformer giữ lại encoder, decoder hoặc cả hai:

| Mô hình | Kiến trúc | Cách huấn luyện | Dùng cho |
| --- | --- | --- | --- |
| **BERT** | Encoder-only | Đoán từ bị che (masked language modeling) | Phân loại văn bản, trích xuất thông tin, tìm kiếm |
| **GPT** | Decoder-only | Dự đoán token tiếp theo | Sinh văn bản, chatbot |
| **T5** | Encoder-Decoder | Chuyển văn bản thành văn bản | Dịch, tóm tắt, hỏi đáp |

Cần phân biệt: ChatGPT là một sản phẩm hội thoại dựa trên mô hình ngôn ngữ, không đồng nghĩa với kiến trúc Transformer nguyên bản. Các mô hình GPT hiện đại dùng kiến trúc decoder-only với nhiều cải tiến (Pre-LayerNorm, RoPE, attention hiệu quả hơn), và được tinh chỉnh thêm để làm theo chỉ dẫn.

*Xem thêm:* các giai đoạn huấn luyện LLM và RAG, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

*Xem thêm:* dùng LLM trong ứng dụng qua prompt và agent, trong bài [LLM, Prompt Engineering và AI Agent](#post-ai-agents)

---

## Kết luận: điều gì làm nên sức mạnh của Transformer?

Attention là phần nổi bật nhất, nhưng Transformer mạnh nhờ các thành phần dưới đây phối hợp với nhau:

1. **Tokenization:** chuyển văn bản thành token.
2. **Embedding:** biểu diễn token bằng vector.
3. **Thông tin vị trí:** cho mô hình biết thứ tự.
4. **Self-attention:** tổng hợp thông tin giữa các token, song song và không giới hạn khoảng cách.
5. **Multi-head attention:** học nhiều kiểu quan hệ cùng lúc.
6. **Feed forward network:** biến đổi biểu diễn của từng token.
7. **Residual và layer normalization:** giúp huấn luyện mạng sâu.
8. **Xếp chồng nhiều lớp:** xây dựng biểu diễn ngày càng phức tạp.

Transformer đã thay đổi cách xây dựng mô hình AI. Ngày nay attention có mặt từ xử lý ngôn ngữ đến thị giác máy tính (Vision Transformer), sinh học tính toán (AlphaFold) và mô hình đa phương thức, và đã trở thành một nền tảng của deep learning hiện đại.

<!-- EN -->

## I. Why does the Transformer matter?

Suppose you give a computer this sentence:

> "The animal didn't cross the street because it was too tired"

How does the computer work out that **"it"** refers to **"the animal"** and not "the street"? This is one of the core problems of natural language processing: understanding how the words in a sentence relate to each other.

Traditional models such as RNNs and LSTMs process data sequentially: they read one word at a time and update a hidden state after each step. That has three drawbacks:

- Long-range information fades: to link "it" with "animal", the information about "animal" has to survive every step in between.
- No parallelism: step \(t\) has to wait for step \(t-1\), so training on GPUs is slow.
- Complex relationships in long sentences are hard to capture.

In 2017 the paper *Attention Is All You Need* (Vaswani et al.) introduced the Transformer and changed how machines process language. The Transformer still uses familiar neural network layers. What is new is how it models relationships between the parts of the data: every token is compared directly with every other token, and all of it is computed **in parallel** in a single step.

This post walks through each part of the Transformer in the order data flows through the model: tokenization, embeddings, positional encoding, self-attention, multi-head attention, and then how they fit together into the encoder and the decoder. Each part comes with formulas and worked examples, so you can check every step yourself.

![An RNN reads sequentially, a Transformer compares every pair of tokens at once](assets/img/posts/transformer/rnn-vs-transformer.svg "Figure 1. An RNN passes information step by step, while a Transformer links “it” to “animal” directly in one step")

---

## II. How does a Transformer work?

The original Transformer has two main parts:

1. **Encoder:** reads the input sentence and turns it into context-rich vectors.
2. **Decoder:** uses the encoder's output to generate the output sentence, one token at a time.

An example from machine translation:

```
Input:  I love AI
Output: Tôi yêu AI
```

The process goes like this:

1. Split the input sentence into **tokens**.
2. Turn each token into a **vector of numbers** (an embedding) and add **position** information.
3. The **encoder** analyzes the relationships between tokens.
4. The **decoder** uses the encoder's output and the tokens generated so far to predict the next token.
5. Repeat step 4 until an end token appears, then join the tokens into a sentence.

![The stages of a Transformer](assets/img/posts/transformer/pipeline.svg "Figure 2. From text to next-token probabilities")

### 1. Tokenization: computers do not read like people

A computer cannot understand a sentence directly. The text first has to be split into small units called **tokens**. This is tokenization. Each token is then given a number (a token ID) in the model's vocabulary.

```
Input:        "I love AI"
Tokens:       [I, love, AI]
Token IDs:    [101, 205, 932]   (illustrative)
```

A token is **not necessarily a whole word**. It can be a word, part of a word or a punctuation mark. Modern models use **subword** tokenization, most commonly BPE (Byte-Pair Encoding). For example, "unbelievable" might be split into `un` + `believ` + `able`. That lets the model handle words it has never seen, with a vocabulary of only a few tens of thousands of tokens.

### 2. Embedding: turning tokens into vectors

A token ID is just a number with no meaning. Embedding is the step from language to math: each token ID is mapped to a vector of fixed size. For example, with 4-dimensional embeddings:

| Token | Embedding (4 dimensions) |
| --- | --- |
| I | 0.2, 0.1, 0.5, 0.3 |
| love | 0.4, 0.8, 0.2, 0.1 |
| AI | 0.7, 0.3, 0.9, 0.2 |

In practice embeddings have hundreds to thousands of dimensions (the original Transformer used 512). The values are **learned** during training, so tokens with similar meanings end up with similar vectors.

Embeddings place tokens in a vector space where the model can learn semantic features. But an embedding on its own carries no information about the token's **position** in the sentence, so we need an extra step: positional encoding.

### 3. Positional encoding: how does a Transformer know word order?

Consider two sentences:

- The dog bites the man
- The man bites the dog

They contain the same words but mean opposite things. Self-attention by itself ignores order: if you shuffle the tokens, the output is simply shuffled the same way. So the Transformer adds position information to the embeddings:

$$
X = \text{Embedding} + \text{PositionalEncoding}
$$

The original Transformer used sine and cosine positional encodings:

$$
PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

where:

- \(pos\): the position of the token in the sentence.
- \(i\): the index of the vector dimension.
- \(d\): the embedding size.

Each dimension is a wave with a different frequency, so every position gets its own "fingerprint", and the distance between two positions can be read from their fingerprints.

Note: the original Transformer used sinusoidal positional encoding, but modern models use other approaches too, such as **learned positional embeddings** (BERT, GPT-2) and **RoPE** (LLaMA and most LLMs today).

### 4. Self-attention: the heart of the Transformer

Consider the sentence:

```
The cat sat on the mat because it was tired
```

When processing **it**, the model needs to know which tokens in the sentence are related to it. **Self-attention** lets every token measure how relevant every other token is, then gather information from them.

**4.1. What are Query, Key and Value?**

Think of a search system:

- **Query (Q):** what information am I looking for?
- **Key (K):** what does each token offer to be matched against?
- **Value (V):** the actual content the token provides.

From the input matrix \(X\) (one row per token), the Transformer creates three matrices:

$$
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
$$

where \(W_Q, W_K, W_V\) are weight matrices learned during training. The same token plays three roles: asking (Q), being matched (K) and supplying content (V).

**4.2. Computing attention**

Step 1: measure how related every pair of tokens is with a dot product:

$$
\text{Scores} = QK^\top
$$

Step 2: divide by \(\sqrt{d_k}\) and normalize with softmax so that each row becomes a probability distribution:

$$
\text{AttentionWeights} = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)
$$

Step 3: use those weights to combine information from V:

$$
\boxed{\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V}
$$

This is the core formula of **scaled dot-product attention**.

![The flow of scaled dot-product attention](assets/img/posts/transformer/attention-flow.svg "Figure 3. X is projected into Q, K and V; the scores QKᵀ are divided by √dₖ, passed through softmax and multiplied by V")

**Why divide by \(\sqrt{d_k}\)?** If the elements of q and k have mean 0 and variance 1, their dot product has variance \(d_k\). With \(d_k = 64\), scores swing by around ±8 to ±16. Softmax over numbers that large puts almost all the weight on a single token, the gradient is close to zero and the model learns very slowly. Dividing by \(\sqrt{d_k}\) brings the variance back to 1 and keeps the softmax in its "soft" range.

**4.3. A worked example**

Take three tokens with \(d_k = 2\) and look at the query for **it**:

| Token | Key \(k\) | Value \(v\) |
| --- | --- | --- |
| cat | (2, 0) | (1, 0) |
| sat | (0, 1) | (0, 1) |
| it | (1, 1) | (0.5, 0.5) |

With \(q_{it} = (1, 0)\):

1. Scores \(q \cdot k\): cat = 2, sat = 0, it = 1.
2. Divide by \(\sqrt{2} \approx 1.414\): (1.414, 0, 0.707).
3. Softmax: \(e^{1.414} \approx 4.11\), \(e^{0} = 1\), \(e^{0.707} \approx 2.03\), sum ≈ 7.14, so the weights are ≈ **(0.58, 0.14, 0.28)**.
4. Weighted sum of V: \(0.58 \cdot (1, 0) + 0.14 \cdot (0, 1) + 0.28 \cdot (0.5, 0.5) \approx (0.72, 0.28)\).

The new vector for "it" now carries mostly the information of "cat": self-attention has brought the sentence's context into this token's representation.

**4.4. Visualizing a whole sentence**

Suppose the attention weights of the token **it** over the sentence `The cat sat because it was tired` are:

| Token | Attention weight |
| --- | --- |
| The | 0.02 |
| cat | 0.65 |
| sat | 0.05 |
| because | 0.03 |
| it | 0.10 |
| was | 0.05 |
| tired | 0.10 |

![Attention weights from the token “it”](assets/img/posts/transformer/attention-it.svg "Figure 4. The token “it” puts most of its attention on “cat” (illustrative numbers)")

Note: attention weights do not always fully explain how a model reasons. The example above is only for intuition.

### 5. Multi-head attention: why several heads?

A sentence contains several kinds of relationships at once:

- Grammatical (subject and verb).
- Semantic.
- Between a pronoun and the noun it refers to.
- Between words far apart.

A single attention head produces only one set of weights, so it tends to capture only one kind of relationship. The Transformer solves this with **multi-head attention**: several heads run in parallel, each with its own \(W_Q, W_K, W_V\).

Imagine 8 experts reading the same sentence:

- Head 1 focuses on subjects and verbs.
- Head 2 focuses on nouns and their adjectives.
- Head 3 focuses on pronouns and the nouns they refer to.
- The other heads learn other relationships.

This is only an intuition. Nobody assigns a fixed job to each head; every head learns its own during training.

$$
\text{head}_i = \text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)
$$

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W_O
$$

Each head works in a smaller space: with \(d_{model} = 512\) and \(h = 8\) heads, each head has \(d_k = 512 / 8 = 64\) dimensions. So 8 heads cost roughly the same as one large head.

### 6. Feed-forward network: processing after attention

After multi-head attention, each token's representation goes through a feed-forward network (FFN) with two linear layers and a ReLU activation:

$$
\text{FFN}(x) = \max(0,\ xW_1 + b_1)\,W_2 + b_2
$$

The hidden layer is usually 4 times wider than \(d_{model}\) (2048 versus 512 in the original paper).

Put simply:

- **Attention** mixes information **between tokens**.
- **The FFN** transforms the representation **of each token** non-linearly.

The FFN is applied **to each position independently**, but with **the same weights** for every position in a layer. Most of a Transformer's parameters live in its FFN layers.

### 7. Residual connections and layer normalization

Beginners often skip these two parts, but deep networks cannot be trained without them.

A **residual connection** lets the input take a shortcut:

$$
\text{Output} = x + F(x)
$$

The gradient can flow straight through the addition without shrinking from layer to layer, so stacking dozens of layers still works.

**Layer normalization** rescales each token's vector to mean 0 and variance 1 (then scales it with learned parameters), which keeps training stable.

The two always come together and are called **Add & Norm**:

$$
x \leftarrow \text{LayerNorm}(x + \text{Sublayer}(x))
$$

Note: the original Transformer used **Post-LayerNorm** (normalizing after the addition, as above). Most modern architectures use **Pre-LayerNorm**, \(x + \text{Sublayer}(\text{LayerNorm}(x))\), because it is more stable in very deep networks.

---

## III. Putting it together: the encoder and the decoder

The parts from section II are assembled into two kinds of repeated blocks: encoder layers, which understand the input sentence, and decoder layers, which generate the output sentence.

### 1. An encoder layer

Each encoder layer has two blocks, each followed by Add & Norm:

1. Multi-head self-attention, then Add & Norm.
2. Feed-forward, then Add & Norm.

The original Transformer stacks **6 encoder layers**. The output of one layer is the input of the next, so the representation becomes richer in context the higher it goes.

### 2. The decoder: how does a Transformer generate an answer?

If the encoder analyzes the input, the decoder produces the output. Each decoder layer has three blocks:

1. **Masked multi-head self-attention:** output tokens look at each other, but only backwards.
2. **Cross-attention:** the Query comes from the decoder, while the Key and Value come from the encoder's output. This is how the decoder "looks up" the input sentence while writing the translation.
3. **Feed-forward.**

![The encoder and decoder of a Transformer](assets/img/posts/transformer/encoder-decoder.svg "Figure 5. The original Transformer: N encoder layers and N decoder layers (N = 6), connected through cross-attention")

### 3. Masked self-attention

When generating the sentence `Tôi yêu trí tuệ nhân tạo`, if the model is predicting the word after **Tôi yêu**, it must not see future tokens that have not been generated yet. A **causal mask** enforces this by setting the scores of future positions to \(-\infty\) before the softmax:

$$
\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right), \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

Since \(e^{-\infty} = 0\), future tokens get a weight of exactly 0.

![A causal mask as a lower-triangular matrix](assets/img/posts/transformer/causal-mask.svg "Figure 6. Each position may only look at itself and the positions before it")

### 4. The output layer

Finally, the decoder's representation goes through a linear layer and a softmax to produce a probability distribution over the whole vocabulary:

$$
P(\text{token} \mid \text{context}) = \text{softmax}(W_o x + b_o)
$$

The model picks the next token with a **decoding strategy**: greedy (take the most likely token), beam search (keep the few best candidate sentences), or sampling with temperature and top-p (common in chatbots).

### 5. How do training and inference differ?

- **Training (teacher forcing):** the decoder receives **the correct target sentence** shifted right by one position and predicts the next token at **every position at once**. Thanks to the causal mask this runs in parallel without "peeking" at the answer. The loss is the cross-entropy between the predicted distribution and the correct token.
- **Inference (autoregressive):** there is no target sentence, so the model generates **one token at a time**. Each new token is appended to the input and fed back into the decoder until an end token appears.

*See also:* softmax, cross-entropy and how gradients update the weights, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

---

## IV. Walkthrough: how a Transformer processes one sentence

To see how the shape of the data changes through the steps above, take the sentence `I love AI` through the encoder:

| Stage | Result | Shape |
| --- | --- | --- |
| Input | `I love AI` | 1 sentence |
| Tokenization | `[I, love, AI]` | 3 tokens |
| Token IDs | `[12, 45, 89]` (assumed) | 3 numbers |
| Embedding | 3 vectors | 3 × 512 |
| Positional encoding | Position information added | 3 × 512 |
| Self-attention | Weight matrix between the 3 tokens | 3 × 3 per head |
| Multi-head attention | 8 heads concatenated and projected | 3 × 512 |
| FFN | Each token transformed | 3 × 2048, then back to 3 × 512 |
| Output | A context-aware representation of each token | 3 × 512 |

The shape **stays the same** through every layer (3 × 512), which is why you can stack as many layers as you like.

**The "base" Transformer configuration from the original paper:**

| Hyperparameter | Value |
| --- | --- |
| Encoder and decoder layers (N) | 6 |
| \(d_{model}\) | 512 |
| Heads (h) | 8 |
| \(d_k = d_v\) | 64 |
| \(d_{ff}\) (FFN hidden layer) | 2048 |
| Parameters | about 65 million |

---

## V. Weaknesses of the Transformer

The design choices above come with costs of their own:

- **Quadratic cost in sequence length:** the attention matrix is \(n \times n\). With 4,096 tokens, every head in every layer computes about 16.7 million scores. This is why LLMs have a context limit, and it drives techniques such as FlashAttention and sparse attention.
- **Data- and compute-hungry:** Transformers assume little about the structure of the data, so they need a lot of data and GPUs to learn well.
- **Sequential generation:** training is parallel, but inference still produces one token at a time. A KV cache avoids recomputing the keys and values of earlier tokens.

---

## VI. From the Transformer to BERT, GPT and modern models

The well-known models that came after the Transformer keep the encoder, the decoder, or both:

| Model | Architecture | Training objective | Used for |
| --- | --- | --- | --- |
| **BERT** | Encoder-only | Predict masked words (masked language modeling) | Text classification, information extraction, search |
| **GPT** | Decoder-only | Predict the next token | Text generation, chatbots |
| **T5** | Encoder-decoder | Text-to-text | Translation, summarization, question answering |

Keep one distinction in mind: ChatGPT is a product, a conversational service built on a language model, not a synonym for the original Transformer architecture. Modern GPT models use a decoder-only architecture with many improvements (Pre-LayerNorm, RoPE, more efficient attention) and are further fine-tuned to follow instructions.

*See also:* the stages of LLM training and RAG, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

*See also:* using LLMs in applications through prompts and agents, in [LLMs, prompt engineering and AI agents](#post-ai-agents)

---

## Conclusion: what makes the Transformer so powerful?

Attention is the part that stands out most, but the Transformer's strength comes from the parts below working together:

1. **Tokenization:** turning text into tokens.
2. **Embeddings:** representing tokens as vectors.
3. **Position information:** telling the model the order.
4. **Self-attention:** gathering information between tokens, in parallel and at any distance.
5. **Multi-head attention:** learning several kinds of relationships at once.
6. **Feed-forward networks:** transforming each token's representation.
7. **Residual connections and layer normalization:** making deep networks trainable.
8. **Stacking many layers:** building ever richer representations.

The Transformer changed how AI models are built. Today attention is used from language processing to computer vision (Vision Transformer), computational biology (AlphaFold) and multimodal models, and it has become a foundation of modern deep learning.
