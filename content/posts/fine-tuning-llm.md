---
category: "llm"
date: { "vi": "28/11/2026", "en": "Nov 28, 2026" }
title:
  {
    "vi": "Fine-tuning LLM: Cách biến một mô hình ngôn ngữ tổng quát thành chuyên gia trong một lĩnh vực",
    "en": "Fine-tuning LLMs: turning a general language model into a domain specialist",
  }
description:
  {
    "vi": "Full fine-tuning, LoRA và QLoRA thay đổi gì bên trong mô hình, cách chuẩn bị dữ liệu, đánh giá, và khi nào nên chọn fine-tuning thay vì RAG.",
    "en": "What full fine-tuning, LoRA and QLoRA change inside the model, how to prepare data and evaluate, and when to choose fine-tuning over RAG.",
  }
tags:
  {
    "vi": ["Học sâu", "LLM", "Kỹ sư AI", "Fine-tune"],
    "en": ["Deep learning", "LLM", "AI Engineer", "Fine-tune"],
  }
views: 20
---

## I. Tại sao ta cần fine-tuning LLM?

Hãy tưởng tượng ta có một nhân viên mới. Người này:

- Có kiến thức tổng quát rất rộng
- Có khả năng đọc hiểu và giao tiếp tốt
- Có thể giải quyết nhiều loại vấn đề
- Nhưng chưa hiểu quy trình nghiệp vụ của công ty

Ta không cần đào tạo người này lại từ đầu, chỉ cần cung cấp thêm kiến thức chuyên môn, ví dụ và hướng dẫn để họ thích nghi với công việc.

LLM cũng tương tự. Một mô hình như Llama hoặc Qwen đã được pre-train trên lượng dữ liệu lớn, nhưng một mô hình tổng quát chưa chắc đã làm tốt một nhiệm vụ chuyên biệt. Ví dụ:

- Một LLM thông thường có thể trả lời câu hỏi về lập trình, nhưng chưa chắc biết cách trả lời theo chuẩn tài liệu nội bộ của một doanh nghiệp.
- Một LLM có thể hiểu tiếng Việt, nhưng chưa chắc phân loại chính xác các phản hồi khách hàng theo taxonomy riêng của doanh nghiệp.

Fine-tuning dùng để lấp khoảng trống này. Đó là quá trình tiếp tục huấn luyện một mô hình đã được pre-train trên một tập dữ liệu có mục tiêu cụ thể, nhằm điều chỉnh các tham số của mô hình để cải thiện hành vi hoặc năng lực trên nhiệm vụ đó.

Bài viết này giải thích fine-tuning thay đổi gì bên trong mô hình (full fine-tuning, LoRA, QLoRA) và các kiểu fine-tuning theo mục tiêu (SFT, RLHF, DPO). Sau đó bài đi qua một ví dụ chatbot hỗ trợ khách hàng, khi nào nên chọn RAG thay vì fine-tuning, cách đánh giá mô hình sau khi fine-tune và những sai lầm thường gặp.

---

## II. Trước khi Fine-tuning: Hiểu kiến trúc LLM

Để biết fine-tuning tác động vào đâu, trước tiên cần nhìn lại kiến trúc Transformer.

Một LLM kiểu GPT thường sử dụng kiến trúc Decoder-only Transformer, gồm các thành phần chính:

| Thành phần             | Chức năng                           |
| ---------------------- | ----------------------------------- |
| Tokenizer              | Chuyển văn bản thành token          |
| Embedding              | Chuyển token thành vector           |
| Positional information | Mã hóa thông tin vị trí             |
| Self-Attention         | Xác định mối quan hệ giữa các token |
| Feed Forward Network   | Biến đổi biểu diễn của từng token   |
| Layer Normalization    | Ổn định quá trình huấn luyện        |
| LM Head                | Tính xác suất token tiếp theo       |

*Xem thêm:* các thành phần của Transformer, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

---

## III. Fine-tuning thực sự diễn ra ở đâu trong kiến trúc?

Đây là câu hỏi chính của bài viết. Khi fine-tuning, ta không thay đổi kiến trúc Transformer: trong phần lớn trường hợp, cấu trúc mạng được giữ nguyên, và thứ thay đổi là các tham số (weights) bên trong mạng.

Có hai cách tiếp cận phổ biến.

### 1. Full Fine-tuning

Giả sử mô hình ban đầu có tham số:
\[
\theta_0 = \{W_1,W_2,\ldots,W_n\}
\]

Khi full fine-tuning, ta cập nhật hầu hết hoặc toàn bộ tham số:
\[
\theta_{new}=\theta_0-\eta\nabla_\theta L
\]

Trong đó:

- \(\theta_0\): tham số của mô hình pre-trained.
- \(L\): hàm mất mát.
- \(\eta\): learning rate.
- \(\nabla\_\theta L\): gradient của hàm mất mát theo tham số.

Nghĩa là mô hình có thể điều chỉnh các trọng số trong nhiều tầng Transformer để thích nghi với dữ liệu mới.

**Hạn chế: chi phí bộ nhớ GPU rất lớn.** Ngoài trọng số, GPU còn phải giữ gradient và trạng thái của optimizer. Với Adam và mixed precision, mỗi tham số tốn khoảng 16 byte:

| Thành phần | Byte cho mỗi tham số |
| --- | --- |
| Trọng số (bf16) | 2 |
| Gradient (bf16) | 2 |
| Bản sao trọng số fp32 | 4 |
| Hai moment của Adam (fp32) | 8 |
| **Tổng** | **16** |

Với một mô hình 7 tỷ tham số, con số này là khoảng **112 GB**, chưa tính activation. Tức là cần nhiều GPU 80 GB chỉ để fine-tune một mô hình "nhỏ".

*Xem thêm:* gradient descent và Adam, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 2. LoRA (Low-Rank Adaptation)

LoRA tránh được phần lớn chi phí bộ nhớ ở trên, và là phương pháp nên hiểu nếu muốn biết fine-tuning LLM hiện đại hoạt động thế nào.

Ý tưởng của LoRA: thay vì cập nhật trực tiếp ma trận trọng số \(W\), ta giữ nguyên trọng số gốc và bổ sung một phần cập nhật có cấu trúc low-rank.

Giả sử:
\[
W' = W + \Delta W
\]

LoRA biểu diễn phần cập nhật như sau:
\[
\Delta W = BA
\]

Trong đó:

- \(W\): ma trận trọng số gốc, được đóng băng.
- \(A\): ma trận có thể huấn luyện.
- \(B\): ma trận có thể huấn luyện.
- \(BA\): phần điều chỉnh trọng số.

Nếu:
\[
W\in\mathbb{R}^{4096\times4096}
\]

và rank \(r=8\), ta có:
\[
A\in\mathbb{R}^{8\times4096}
\]

\[
B\in\mathbb{R}^{4096\times8}
\]

So sánh số tham số:

- Ma trận gốc: 16.777.216 tham số.
- Hai ma trận LoRA: 65.536 tham số.

Tức là số tham số cần huấn luyện ở ma trận này giảm khoảng 256 lần.

**Lưu ý:** đây là ví dụ minh họa cho một ma trận, không phải tỷ lệ tiết kiệm tổng thể của toàn bộ mô hình.

![Full fine-tuning so với LoRA](assets/img/posts/fine-tuning-llm/lora.svg "Hình 1. Full fine-tuning cập nhật cả ma trận W, còn LoRA đóng băng W và chỉ huấn luyện hai ma trận nhỏ A và B")

Điều thú vị là mô hình vẫn sử dụng kiến thức đã học trong quá trình pre-training, nhưng có thêm khả năng điều chỉnh hành vi thông qua các ma trận LoRA.

**Vì sao low-rank lại đủ?** Nghiên cứu gốc về LoRA (Hu và cộng sự, 2021) cho thấy phần thay đổi \(\Delta W\) khi thích nghi một mô hình lớn với nhiệm vụ mới có "hạng nội tại" thấp. Vì vậy chỉ cần điều chỉnh theo một số ít hướng, không cần thay đổi cả ma trận.

**Bốn chi tiết quan trọng của LoRA:**

1. **Khởi tạo:** \(A\) khởi tạo ngẫu nhiên, còn \(B = 0\). Vì vậy lúc bắt đầu \(\Delta W = BA = 0\), và mô hình xuất phát đúng từ mô hình gốc.
2. **Hệ số co giãn:** đầu ra thực tế là
\[
h = Wx + \frac{\alpha}{r}\,BAx
\]
trong đó \(\alpha\) là siêu tham số, thường đặt bằng \(r\) hoặc \(2r\). Nhờ chia cho \(r\), khi đổi rank không cần chỉnh lại learning rate nhiều.
3. **Gắn vào đâu:** bài báo gốc chỉ gắn LoRA vào hai phép chiếu \(W_Q\) và \(W_V\) của attention. Thực tế hiện nay thường gắn vào mọi lớp tuyến tính (cả FFN) để kết quả tốt hơn.
4. **Gộp khi triển khai:** sau khi huấn luyện, có thể gộp \(W' = W + \frac{\alpha}{r}BA\) vào một ma trận duy nhất, nên **không làm chậm** suy luận. Hoặc giữ adapter riêng để một mô hình gốc phục vụ nhiều nhiệm vụ, đổi adapter tùy yêu cầu.

| Siêu tham số | Giá trị thường dùng |
| --- | --- |
| Rank \(r\) | 8–64 |
| \(\alpha\) | bằng \(r\) hoặc \(2r\) |
| Learning rate | \(1\text{e-}4\) đến \(2\text{e-}4\), cao hơn full fine-tuning (khoảng \(1\text{e-}5\)) |
| Số epoch | 1–3 |

Ngoài LoRA còn các phương pháp PEFT (Parameter-Efficient Fine-Tuning) khác như adapter layer, prefix tuning và prompt tuning, nhưng LoRA và QLoRA là phổ biến nhất hiện nay.

### 3. QLoRA: kết hợp LoRA với quantization

QLoRA giảm bộ nhớ thêm một bước nữa bằng cách kết hợp hai kỹ thuật:

1. Quantization: lưu trọng số của mô hình gốc ở độ chính xác thấp, thường là 4-bit.
2. LoRA: huấn luyện các adapter nhỏ được bổ sung vào mô hình.

![Kiến trúc QLoRA](assets/img/posts/fine-tuning-llm/qlora.svg "Hình 2. QLoRA: trọng số gốc lưu ở 4-bit và đóng băng, chỉ các adapter LoRA 16-bit được huấn luyện")

Lưu ý là QLoRA không huấn luyện trực tiếp các trọng số 4-bit. Trong QLoRA, trọng số nền được giữ cố định ở dạng 4-bit và được giải nén tạm sang 16-bit mỗi khi cần nhân ma trận. Gradient vẫn đi qua các lớp này, nhưng chỉ adapter LoRA được cập nhật.

Ba kỹ thuật giúp QLoRA (Dettmers và cộng sự, 2023) giữ được chất lượng gần như LoRA 16-bit:

- **NF4 (4-bit NormalFloat):** kiểu số 4-bit thiết kế riêng cho trọng số có phân phối gần chuẩn, sai số lượng tử hóa nhỏ hơn số nguyên 4-bit thông thường.
- **Double quantization:** lượng tử hóa luôn cả các hằng số dùng để lượng tử hóa, tiết kiệm thêm khoảng 0,4 bit mỗi tham số.
- **Paged optimizer:** chuyển tạm trạng thái optimizer sang RAM khi GPU sắp hết bộ nhớ, tránh bị dừng giữa chừng.

**So sánh bộ nhớ cho mô hình 7B** (ước lượng, chưa tính activation):

| Cách làm | Bộ nhớ GPU | Phần cứng tối thiểu |
| --- | --- | --- |
| Full fine-tuning (Adam) | ≈ 112 GB | Nhiều GPU 80 GB |
| LoRA (gốc 16-bit) | ≈ 15–20 GB | Một GPU 24 GB |
| QLoRA (gốc 4-bit) | ≈ 6–10 GB | Một GPU 12–16 GB, hoặc Colab |

Trong bài báo gốc, QLoRA đã fine-tune được mô hình 65 tỷ tham số trên **một GPU 48 GB**.

---

## IV. SFT và alignment: các kiểu fine-tuning theo mục tiêu

Full fine-tuning, LoRA và QLoRA trả lời câu hỏi **cập nhật trọng số bằng cách nào**. Còn một câu hỏi khác: **học từ loại dữ liệu nào, với mục tiêu gì**. Một mô hình trợ lý như ChatGPT thường đi qua ba giai đoạn:

![Ba giai đoạn huấn luyện một mô hình trợ lý](assets/img/posts/fine-tuning-llm/training-stages.svg "Hình 3. Pre-training, SFT và alignment. Khi nói “fine-tuning”, người ta thường chỉ giai đoạn 2 và 3")

### 1. Supervised Fine-Tuning (SFT)

SFT là kiểu fine-tuning trong ví dụ chatbot ở phần sau: cho mô hình xem các cặp **câu hỏi → câu trả lời mẫu** và tối thiểu hóa cross-entropy trên phần câu trả lời. SFT dạy mô hình **làm theo chỉ dẫn và đúng định dạng**.

Hạn chế của SFT: mô hình chỉ học bắt chước một câu trả lời đúng, mà không biết vì sao câu trả lời này **tốt hơn** câu khác. Với những tiêu chí khó viết thành đáp án mẫu (lịch sự, an toàn, ngắn gọn, không bịa), cần một bước nữa.

### 2. RLHF: học từ đánh giá của con người

RLHF (Reinforcement Learning from Human Feedback) gồm ba bước:

1. Cho mô hình sinh vài câu trả lời cho cùng một câu hỏi, rồi nhờ người **xếp hạng** chúng.
2. Huấn luyện một **reward model** dự đoán người sẽ thích câu trả lời nào.
3. Dùng học tăng cường (thường là PPO) để tối ưu mô hình theo reward, kèm một khoản phạt KL để mô hình không đi quá xa mô hình SFT ban đầu.

RLHF hiệu quả nhưng phức tạp: phải huấn luyện thêm reward model, và PPO khó chỉnh và kém ổn định.

### 3. DPO: bỏ qua reward model

DPO (Direct Preference Optimization, 2023) học trực tiếp từ các cặp **câu được chọn** \(y_w\) và **câu bị loại** \(y_l\), không cần reward model hay học tăng cường:

$$
\mathcal{L}_{DPO} = -\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}\right]\right)
$$

Trong đó:

- \(\pi_\theta\): mô hình đang huấn luyện. \(\pi_{ref}\): mô hình SFT, giữ cố định làm mốc.
- \(\beta\): mức độ được phép đi xa khỏi mô hình mốc.
- \(\sigma\): hàm sigmoid.

Hiểu đơn giản: DPO **tăng xác suất của câu tốt và giảm xác suất của câu kém**, so với mô hình mốc. Một mẫu dữ liệu DPO trông như sau:

```
{
  "prompt": "Tôi muốn đổi chiếc áo vừa mua",
  "chosen": "Bạn vui lòng cung cấp mã đơn hàng để được hỗ trợ đổi sản phẩm.",
  "rejected": "Không đổi được đâu."
}
```

DPO đơn giản và ổn định hơn RLHF, nên hiện được dùng rất rộng rãi. Cả SFT lẫn DPO đều có thể kết hợp với LoRA hoặc QLoRA.

| | SFT | RLHF | DPO |
| --- | --- | --- | --- |
| Dữ liệu | Câu hỏi và câu trả lời mẫu | Xếp hạng nhiều câu trả lời | Cặp câu được chọn và bị loại |
| Cần reward model | Không | Có | Không |
| Độ phức tạp | Thấp | Cao | Trung bình |
| Dạy mô hình | Làm theo chỉ dẫn, đúng format | Câu trả lời con người ưa thích | Câu trả lời con người ưa thích |

---

## V. Ví dụ thực tế: Fine-tuning LLM để xây dựng chatbot hỗ trợ khách hàng

Phần này áp dụng những ý trên vào một bài toán cụ thể: xây dựng chatbot cho một công ty thương mại điện tử. Chatbot cần:

- Hiểu câu hỏi của khách hàng.
- Nhận diện ý định.
- Trả lời theo phong cách chuyên nghiệp.
- Sử dụng đúng cấu trúc JSON để hệ thống backend có thể xử lý.

### 1. Xây dựng tập dữ liệu

Ta chuẩn bị dữ liệu dạng instruction-response.

```
{
  "instruction": "Khách hàng hỏi về tình trạng đơn hàng",
  "input": "Đơn hàng của tôi đã giao chưa?",
  "output": {
    "intent": "order_tracking",
    "response": "Vui lòng cung cấp mã đơn hàng để kiểm tra."
  }
}
```

Một ví dụ khác:

```
{
  "instruction": "Khách hàng muốn đổi sản phẩm",
  "input": "Tôi muốn đổi chiếc áo vừa mua",
  "output": {
    "intent": "product_exchange",
    "response": "Bạn vui lòng cung cấp mã đơn hàng để được hỗ trợ đổi sản phẩm."
  }
}
```

Dữ liệu này giúp mô hình học cách ánh xạ từ câu hỏi tự nhiên sang cấu trúc đầu ra mong muốn.

**Lưu ý về trường `confidence`:** đừng đưa vào dữ liệu huấn luyện một trường kiểu `"confidence": 0.95` rồi để LLM tự sinh ra con số đó. Mô hình sẽ học cách **viết ra một con số trông hợp lý**, không phải ước lượng xác suất thật, nên con số này không được hiệu chỉnh và không đáng tin. Nếu backend cần độ tin cậy, hãy tính từ xác suất token mà mô hình gán cho nhãn intent, hoặc dùng một bộ phân loại riêng, rồi kiểm tra calibration.

*Xem thêm:* khi nào xác suất dự đoán đáng tin, trong bài [Xác suất dự đoán có đáng tin? Calibration, CITL và ECE](#post-xac-suat-du-doan)

### 2. Chat template và loss masking

Trước khi đưa vào mô hình, mỗi mẫu được ghép thành một đoạn hội thoại theo **chat template** của chính mô hình gốc. Mỗi họ mô hình có các token đặc biệt riêng để đánh dấu lượt của người dùng và trợ lý (ví dụ Qwen dùng `<|im_start|>` và `<|im_end|>`). Dùng sai template là lỗi rất hay gặp: mô hình vẫn huấn luyện được, nhưng khi suy luận sẽ trả lời lệch format hoặc không biết khi nào dừng.

Khi tính loss, ta **chỉ chấm điểm phần câu trả lời**. Các token của phần câu hỏi được gán nhãn \(-100\), giá trị mà hàm cross-entropy của PyTorch bỏ qua:

![Loss masking trên một mẫu huấn luyện](assets/img/posts/fine-tuning-llm/loss-masking.svg "Hình 4. Mô hình vẫn đọc phần câu hỏi làm ngữ cảnh, nhưng chỉ phần câu trả lời được tính loss")

Nếu không che phần câu hỏi, mô hình tốn sức học cách "sinh lại câu hỏi của khách", và loss trông thấp hơn thực tế vì phần câu hỏi thường dễ đoán.

### 3. Cần bao nhiêu dữ liệu?

- Với một nhiệm vụ hẹp như phân loại intent và trả JSON, thường **vài trăm đến vài nghìn mẫu tốt** là đủ để bắt đầu.
- **Chất lượng quan trọng hơn số lượng.** Nghiên cứu LIMA (2023) cho thấy chỉ 1.000 mẫu được chọn lọc kỹ đã đủ dạy mô hình phong cách trả lời tốt.
- Dữ liệu cần **cân bằng giữa các intent**, có cả những câu hỏi khó và mơ hồ, và có ví dụ cho trường hợp "không thuộc intent nào".
- Tách tập test **trước** khi làm bất cứ việc gì khác, và loại các câu gần như trùng nhau giữa train và test.

### 4. Pipeline Fine-tuning

Quá trình gồm 6 bước:

1. **Data Collection:** thu thập các cặp câu hỏi và câu trả lời đã được kiểm tra.

2. **Data Preprocessing:** làm sạch dữ liệu, chuẩn hóa JSON, loại bỏ dữ liệu trùng lặp.

3. **Tokenization:** chuyển dữ liệu thành token IDs.

4. **Fine-tuning:** sử dụng LoRA hoặc QLoRA để cập nhật adapter.

5. **Evaluation:** đánh giá khả năng phân loại intent, tính đúng đắn của JSON và chất lượng câu trả lời.

6. **Deployment:** kết hợp base model với adapter để phục vụ người dùng.

---

## VI. Điều gì thực sự thay đổi sau Fine-tuning?

Giả sử trước khi fine-tuning, mô hình trả lời như sau:

```
Input: "Tôi muốn đổi chiếc áo vừa mua."

LLM Output: "Bạn có thể liên hệ bộ phận chăm sóc khách hàng để được hỗ trợ."
```

Câu trả lời này chưa đúng cấu trúc nghiệp vụ mà backend cần. Sau khi fine-tuning:

```
Input: "Tôi muốn đổi chiếc áo vừa mua."

Fine-tuned LLM Output:
{
"intent": "product_exchange",
"response": "Bạn vui lòng cung cấp mã đơn hàng để được hỗ trợ đổi sản phẩm."
}
```

Lần này đầu ra đúng định dạng và đúng intent mong muốn. Đây là kết quả kỳ vọng; fine-tuning một mình không đảm bảo được điều đó.

Về mặt toán học, mô hình học cách tối ưu xác suất sinh ra chuỗi đầu ra mong muốn.
\[
\mathcal{L}(\theta)=
-\sum_{t=1}^{T}
\log P_\theta(y_t \mid y_{<t},x)
\]

Trong đó:

- \(x\): câu hỏi đầu vào.
- \(y_t\): token mục tiêu tại vị trí \(t\).
- \(\theta\): tham số mô hình có thể huấn luyện.

Quá trình huấn luyện tìm cách giảm loss này trên tập huấn luyện. Nhưng loss thấp không có nghĩa là chatbot hoạt động tốt trong thực tế; cách đánh giá nằm ở phần VIII.

---

## VII. Fine-tuning hay RAG: Khi nào nên sử dụng?

Trước khi bỏ công fine-tune, nên hỏi xem bài toán có thật sự cần fine-tuning hay chỉ cần RAG. Đây là chỗ nhiều người mới tìm hiểu LLM hay nhầm lẫn.

| Tiêu chí                                | Fine-tuning                     | RAG                             |
| --------------------------------------- | ------------------------------- | ------------------------------- |
| Mục tiêu                                | Điều chỉnh hành vi mô hình      | Bổ sung thông tin bên ngoài     |
| Cách hoạt động                          | Cập nhật tham số                | Truy xuất tài liệu              |
| Dữ liệu | Training dataset | Knowledge base |
| Cập nhật kiến thức                      | Thường cần huấn luyện lại       | Cập nhật tài liệu               |
| Ứng dụng                                | Phong cách, định dạng, nhiệm vụ | Hỏi đáp tài liệu, thông tin mới |

Ví dụ:

- Muốn chatbot luôn trả lời theo format JSON: cân nhắc fine-tuning.
- Muốn chatbot tra cứu chính sách bảo hành mới nhất: cân nhắc RAG.
- Muốn chatbot vừa hiểu quy trình nghiệp vụ, vừa tra cứu tài liệu nội bộ: có thể kết hợp fine-tuning và RAG.

**Một lưu ý:** không nên fine-tune chỉ để đưa toàn bộ kiến thức của một tài liệu vào trọng số mô hình. Nếu kiến thức thường xuyên thay đổi và cần truy xuất chính xác, RAG thường là lựa chọn hợp lý hơn.

**Thứ tự nên thử:** prompt engineering trước, rồi RAG nếu thiếu kiến thức, rồi mới fine-tuning nếu mô hình vẫn không làm đúng hành vi hoặc định dạng. Hai bước đầu rẻ hơn, nhanh hơn và dễ sửa hơn nhiều.

*Xem thêm:* RAG và cách đánh giá RAG, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

*Xem thêm:* prompt engineering và structured output, trong bài [LLM, Prompt Engineering và AI Agent](#post-ai-agents)

---

## VIII. Đánh giá mô hình sau Fine-tuning như thế nào?

Như đã nói ở phần VI, training loss thấp chưa đủ. Với chatbot hỗ trợ khách hàng, nên đánh giá theo các tiêu chí sau:

| Metric | Ý nghĩa |
| --- | --- |
| Intent Accuracy | Khả năng nhận diện đúng ý định |
| JSON Validity | Tỷ lệ đầu ra JSON hợp lệ |
| Exact Match | Tỷ lệ đầu ra khớp hoàn toàn với đáp án chuẩn |
| Semantic Similarity | Mức độ tương đồng ngữ nghĩa |
| Hallucination Rate | Tần suất tạo thông tin không có căn cứ |
| Generalization | Khả năng xử lý dữ liệu chưa từng thấy |

Đặc biệt, cần có ba tập dữ liệu:

- Training set: dùng để huấn luyện.
- Validation set: dùng để lựa chọn cấu hình.
- Test set: dùng để đánh giá cuối cùng.

Không được để các ví dụ gần như trùng nhau xuất hiện ở cả training và test, nếu không kết quả đánh giá sẽ quá lạc quan.

Ngoài ra, nên so sánh mô hình trước và sau Fine-tuning trên cùng một bộ test, đồng thời kiểm tra khả năng duy trì những năng lực tổng quát đã có.

---

## IX. Những sai lầm thường gặp khi Fine-tuning LLM

1. **Dữ liệu huấn luyện kém chất lượng:** Garbage in, garbage out.
2. **Overfitting:** mô hình ghi nhớ dữ liệu huấn luyện nhưng không tổng quát hóa tốt.
3. **Learning rate không phù hợp:** có thể khiến mô hình học quá ít hoặc làm suy giảm năng lực đã có.
4. **Fine-tuning không cần thiết:** một số bài toán chỉ cần prompt engineering hoặc RAG.
5. **Không đánh giá khả năng quên kiến thức (catastrophic forgetting):** mô hình có thể cải thiện nhiệm vụ mới nhưng suy giảm ở các nhiệm vụ cũ. Trộn thêm một ít dữ liệu tổng quát vào tập huấn luyện, hoặc dùng LoRA với rank nhỏ, giúp hạn chế điều này.
6. **Sai chat template:** dùng định dạng hội thoại khác với mô hình gốc khiến mô hình trả lời lệch format hoặc không biết khi nào dừng.
7. **Tính loss trên cả phần câu hỏi:** mô hình học cả việc sinh lại câu hỏi, và loss trông tốt hơn thực tế.
8. **Để LLM tự sinh "độ tin cậy":** con số do mô hình viết ra không phải xác suất đã được hiệu chỉnh.

Cũng cần nhớ rằng LoRA không tự động cho mô hình tốt hơn full fine-tuning. Nó là một phương pháp tiết kiệm tài nguyên, với khả năng biểu diễn bị giới hạn bởi thiết kế adapter và cấu hình rank.

---

## X. Tổng kết: Bản đồ tư duy về Fine-tuning LLM

Hãy ghi nhớ luồng tư duy sau:

1. **Pre-trained LLM:** kiến thức và năng lực tổng quát.
2. **Domain-specific dataset:** instruction, input, output, đúng chat template.
3. **Chọn mục tiêu:** SFT để dạy hành vi và định dạng, DPO để dạy câu trả lời nào tốt hơn.
4. **Chọn cách cập nhật:** full fine-tuning, LoRA hoặc QLoRA, tùy GPU.
5. **Specialized LLM:** mô hình thích nghi với nhiệm vụ mục tiêu.
6. **Evaluation & deployment:** đánh giá trên tập test riêng, kiểm tra năng lực cũ, rồi triển khai.

Thông điệp cuối cùng:

> Fine-tuning điều chỉnh một mô hình đã có năng lực tổng quát để nó làm một nhóm nhiệm vụ cụ thể tốt hơn và nhất quán hơn với mục tiêu của ứng dụng. Muốn mô hình biết thêm kiến thức mới hoặc kiến thức hay thay đổi thì RAG thường hợp hơn.

<!-- EN -->

## I. Why do we need to fine-tune an LLM?

Imagine a new employee who:

- Has very broad general knowledge
- Reads and communicates well
- Can solve many kinds of problems
- But does not yet know the company's business processes

You do not need to train this person from scratch; you only need to give them some domain knowledge, examples and guidance so they can adapt to the job.

LLMs are similar. A model such as Llama or Qwen has already been pre-trained on a huge amount of data, but a general model will not necessarily do a specialized task well. For example:

- A typical LLM can answer programming questions, but it may not know how to answer according to a company's internal documentation standards.
- An LLM can understand Vietnamese, but it may not classify customer feedback correctly according to a company's own taxonomy.

Fine-tuning fills this gap. It is the process of continuing to train a pre-trained model on a dataset with a specific goal, adjusting the model's parameters to improve its behavior or ability on that task.

This post explains what fine-tuning changes inside the model (full fine-tuning, LoRA, QLoRA) and the kinds of fine-tuning by objective (SFT, RLHF, DPO). It then walks through a customer-support chatbot example, when to choose RAG instead of fine-tuning, how to evaluate a fine-tuned model, and the most common mistakes.

---

## II. Before fine-tuning: understanding the LLM architecture

To see where fine-tuning acts, we first need to revisit the Transformer architecture.

A GPT-style LLM usually uses a decoder-only Transformer, made of these main parts:

| Component | Role |
| --- | --- |
| Tokenizer | Turns text into tokens |
| Embedding | Turns tokens into vectors |
| Positional information | Encodes position |
| Self-attention | Captures relationships between tokens |
| Feed-forward network | Transforms each token's representation |
| Layer normalization | Keeps training stable |
| LM head | Computes next-token probabilities |

*See also:* the parts of a Transformer, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

---

## III. Where does fine-tuning actually happen in the architecture?

This is the main question of this post. Fine-tuning does not change the Transformer architecture: in most cases the network structure stays the same, and what changes are the parameters (weights) inside the network.

There are two common approaches.

### 1. Full fine-tuning

Suppose the original model has parameters:
\[
\theta_0 = \{W_1,W_2,\ldots,W_n\}
\]

Full fine-tuning updates most or all of the parameters:
\[
\theta_{new}=\theta_0-\eta\nabla_\theta L
\]

where:

- \(\theta_0\): the parameters of the pre-trained model.
- \(L\): the loss function.
- \(\eta\): the learning rate.
- \(\nabla_\theta L\): the gradient of the loss with respect to the parameters.

This means the model can adjust weights in many Transformer layers to adapt to the new data.

**The drawback: GPU memory cost is very high.** Besides the weights, the GPU must hold the gradients and the optimizer state. With Adam and mixed precision, each parameter costs about 16 bytes:

| Component | Bytes per parameter |
| --- | --- |
| Weights (bf16) | 2 |
| Gradients (bf16) | 2 |
| fp32 master copy of the weights | 4 |
| Adam's two moments (fp32) | 8 |
| **Total** | **16** |

For a 7-billion-parameter model that is about **112 GB**, before counting activations. In other words, you need several 80 GB GPUs just to fine-tune a "small" model.

*See also:* gradient descent and Adam, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 2. LoRA (Low-Rank Adaptation)

LoRA avoids most of that memory cost, and it is the method to understand if you want to know how modern LLM fine-tuning works.

The idea of LoRA: instead of updating the weight matrix \(W\) directly, we keep the original weights frozen and add an update with a low-rank structure.

Suppose:
\[
W' = W + \Delta W
\]

LoRA writes the update as:
\[
\Delta W = BA
\]

where:

- \(W\): the original weight matrix, frozen.
- \(A\): a trainable matrix.
- \(B\): a trainable matrix.
- \(BA\): the weight adjustment.

If:
\[
W\in\mathbb{R}^{4096\times4096}
\]

and the rank is \(r=8\), then:
\[
A\in\mathbb{R}^{8\times4096}
\]

\[
B\in\mathbb{R}^{4096\times8}
\]

Comparing parameter counts:

- Original matrix: 16,777,216 parameters.
- The two LoRA matrices: 65,536 parameters.

That is about 256 times fewer trainable parameters for this matrix.

**Note:** this example is for a single matrix, not the overall saving for the whole model.

![Full fine-tuning versus LoRA](assets/img/posts/fine-tuning-llm/lora.svg "Figure 1. Full fine-tuning updates the whole matrix W, while LoRA freezes W and trains only two small matrices A and B")

What is interesting is that the model still uses the knowledge learned during pre-training, while gaining the ability to adjust its behavior through the LoRA matrices.

**Why is low rank enough?** The original LoRA paper (Hu et al., 2021) showed that the change \(\Delta W\) needed to adapt a large model to a new task has a low "intrinsic rank". So adjusting along a few directions is enough; there is no need to change the whole matrix.

**Four important details of LoRA:**

1. **Initialization:** \(A\) is initialized randomly and \(B = 0\). So at the start \(\Delta W = BA = 0\), and training begins exactly from the original model.
2. **Scaling factor:** the actual output is
\[
h = Wx + \frac{\alpha}{r}\,BAx
\]
where \(\alpha\) is a hyperparameter, usually set to \(r\) or \(2r\). Because of the division by \(r\), changing the rank does not require much retuning of the learning rate.
3. **Where to attach it:** the original paper attached LoRA only to the \(W_Q\) and \(W_V\) projections in attention. Today it is usually attached to every linear layer (including the FFN) for better results.
4. **Merging at deployment:** after training you can merge \(W' = W + \frac{\alpha}{r}BA\) into a single matrix, so inference is **not slowed down**. Or you can keep the adapters separate so that one base model serves several tasks, swapping adapters as needed.

| Hyperparameter | Typical values |
| --- | --- |
| Rank \(r\) | 8–64 |
| \(\alpha\) | equal to \(r\) or \(2r\) |
| Learning rate | \(1\text{e-}4\) to \(2\text{e-}4\), higher than full fine-tuning (about \(1\text{e-}5\)) |
| Epochs | 1–3 |

Besides LoRA there are other PEFT (parameter-efficient fine-tuning) methods such as adapter layers, prefix tuning and prompt tuning, but LoRA and QLoRA are the most widely used today.

### 3. QLoRA: combining LoRA with quantization

QLoRA cuts memory one step further by combining two techniques:

1. Quantization: store the base model's weights at low precision, usually 4-bit.
2. LoRA: train small adapters added to the model.

![The QLoRA architecture](assets/img/posts/fine-tuning-llm/qlora.svg "Figure 2. QLoRA: the base weights are stored in 4-bit and frozen, only the 16-bit LoRA adapters are trained")

Note that QLoRA does not train the 4-bit weights directly. In QLoRA the base weights stay frozen in 4-bit form and are temporarily dequantized to 16-bit whenever a matrix multiply needs them. Gradients still flow through these layers, but only the LoRA adapters are updated.

Three techniques let QLoRA (Dettmers et al., 2023) stay close to the quality of 16-bit LoRA:

- **NF4 (4-bit NormalFloat):** a 4-bit number format designed for weights that are roughly normally distributed, with smaller quantization error than plain 4-bit integers.
- **Double quantization:** quantizing the quantization constants themselves, saving about another 0.4 bits per parameter.
- **Paged optimizers:** temporarily moving optimizer state to CPU RAM when the GPU is about to run out of memory, so training does not crash midway.

**Memory comparison for a 7B model** (estimates, excluding activations):

| Approach | GPU memory | Minimum hardware |
| --- | --- | --- |
| Full fine-tuning (Adam) | ≈ 112 GB | Several 80 GB GPUs |
| LoRA (16-bit base) | ≈ 15–20 GB | One 24 GB GPU |
| QLoRA (4-bit base) | ≈ 6–10 GB | One 12–16 GB GPU, or Colab |

In the original paper, QLoRA fine-tuned a 65-billion-parameter model on **a single 48 GB GPU**.

---

## IV. SFT and alignment: kinds of fine-tuning by objective

Full fine-tuning, LoRA and QLoRA answer the question **how are the weights updated**. There is another question: **what kind of data is the model learning from, and with what goal**. An assistant model such as ChatGPT usually goes through three stages:

![The three stages of training an assistant model](assets/img/posts/fine-tuning-llm/training-stages.svg "Figure 3. Pre-training, SFT and alignment. “Fine-tuning” usually refers to stages 2 and 3")

### 1. Supervised fine-tuning (SFT)

SFT is the kind of fine-tuning in the chatbot example below: show the model **question → reference answer** pairs and minimize the cross-entropy on the answer. SFT teaches the model to **follow instructions and stick to the format**.

Its limitation: the model only learns to imitate one correct answer, without knowing why that answer is **better** than another. For qualities that are hard to write down as a reference answer (politeness, safety, brevity, not making things up), another step is needed.

### 2. RLHF: learning from human judgments

RLHF (reinforcement learning from human feedback) has three steps:

1. Have the model generate several answers to the same question, then ask people to **rank** them.
2. Train a **reward model** that predicts which answer people would prefer.
3. Use reinforcement learning (usually PPO) to optimize the model for the reward, with a KL penalty so the model does not drift too far from the original SFT model.

RLHF works well but is complex: it needs an extra reward model, and PPO is hard to tune and less stable.

### 3. DPO: skipping the reward model

DPO (direct preference optimization, 2023) learns directly from pairs of a **chosen** answer \(y_w\) and a **rejected** answer \(y_l\), with no reward model and no reinforcement learning:

$$
\mathcal{L}_{DPO} = -\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}\right]\right)
$$

where:

- \(\pi_\theta\): the model being trained. \(\pi_{ref}\): the SFT model, kept frozen as a reference.
- \(\beta\): how far the model is allowed to move away from the reference.
- \(\sigma\): the sigmoid function.

Put simply, DPO **raises the probability of the good answer and lowers that of the bad one**, relative to the reference model. A DPO training example looks like this:

```
{
  "prompt": "I want to exchange the shirt I just bought",
  "chosen": "Please share your order number so we can help you exchange the item.",
  "rejected": "Exchanges are not possible."
}
```

DPO is simpler and more stable than RLHF, so it is now very widely used. Both SFT and DPO can be combined with LoRA or QLoRA.

| | SFT | RLHF | DPO |
| --- | --- | --- | --- |
| Data | Questions and reference answers | Rankings of several answers | Chosen and rejected answer pairs |
| Needs a reward model | No | Yes | No |
| Complexity | Low | High | Medium |
| Teaches the model | To follow instructions and the format | The answers people prefer | The answers people prefer |

---

## V. A practical example: fine-tuning an LLM for a customer-support chatbot

This section applies the ideas above to a concrete problem: building a chatbot for an e-commerce company. The chatbot needs to:

- Understand customer questions.
- Recognize the intent.
- Answer in a professional tone.
- Use the exact JSON structure so the backend can process it.

### 1. Building the dataset

We prepare instruction-response data. The examples below keep the Vietnamese text, since the chatbot serves Vietnamese customers.

```
{
  "instruction": "Khách hàng hỏi về tình trạng đơn hàng",
  "input": "Đơn hàng của tôi đã giao chưa?",
  "output": {
    "intent": "order_tracking",
    "response": "Vui lòng cung cấp mã đơn hàng để kiểm tra."
  }
}
```

(Instruction: the customer asks about an order's status. Input: "Has my order been delivered?" Response: "Please provide your order number so we can check.")

Another example:

```
{
  "instruction": "Khách hàng muốn đổi sản phẩm",
  "input": "Tôi muốn đổi chiếc áo vừa mua",
  "output": {
    "intent": "product_exchange",
    "response": "Bạn vui lòng cung cấp mã đơn hàng để được hỗ trợ đổi sản phẩm."
  }
}
```

(Instruction: the customer wants to exchange a product. Input: "I want to exchange the shirt I just bought." Response: "Please provide your order number so we can help with the exchange.")

This data teaches the model to map natural questions to the desired output structure.

**A note on a `confidence` field:** do not put a field such as `"confidence": 0.95` in the training data and let the LLM generate that number itself. The model will learn to **write a plausible-looking number**, not to estimate a real probability, so the number is uncalibrated and cannot be trusted. If the backend needs a confidence score, compute it from the token probabilities the model assigns to the intent label, or use a separate classifier, and then check its calibration.

*See also:* when predicted probabilities can be trusted, in [Can you trust predicted probabilities? Calibration, CITL and ECE](#post-xac-suat-du-doan)

### 2. Chat templates and loss masking

Before going into the model, each example is turned into a conversation using the base model's own **chat template**. Every model family has its own special tokens to mark the user's and the assistant's turns (Qwen, for example, uses `<|im_start|>` and `<|im_end|>`). Using the wrong template is a very common mistake: the model still trains, but at inference it drifts from the format or does not know when to stop.

When computing the loss, we **grade only the answer**. The tokens of the prompt get the label \(-100\), the value PyTorch's cross-entropy ignores:

![Loss masking on one training example](assets/img/posts/fine-tuning-llm/loss-masking.svg "Figure 4. The model still reads the prompt as context, but only the answer counts towards the loss")

Without masking the prompt, the model wastes effort learning to "reproduce the customer's question", and the loss looks lower than it really is because prompts are usually easy to predict.

### 3. How much data do you need?

- For a narrow task such as intent classification with JSON output, **a few hundred to a few thousand good examples** are usually enough to start.
- **Quality matters more than quantity.** The LIMA study (2023) showed that just 1,000 carefully selected examples were enough to teach a model a good answering style.
- The data should be **balanced across intents**, include hard and ambiguous questions, and have examples for "none of the intents".
- Split off the test set **before** doing anything else, and remove near-duplicates between train and test.

### 4. The fine-tuning pipeline

The process has 6 steps:

1. **Data collection:** gather verified question-answer pairs.

2. **Data preprocessing:** clean the data, normalize the JSON, remove duplicates.

3. **Tokenization:** convert the data into token IDs.

4. **Fine-tuning:** use LoRA or QLoRA to update the adapters.

5. **Evaluation:** measure intent classification, JSON correctness and answer quality.

6. **Deployment:** combine the base model with the adapter to serve users.

---

## VI. What actually changes after fine-tuning?

Suppose that before fine-tuning, the model answers like this:

```
Input: "Tôi muốn đổi chiếc áo vừa mua."
       (I want to exchange the shirt I just bought.)

LLM output: "Bạn có thể liên hệ bộ phận chăm sóc khách hàng để được hỗ trợ."
            (You can contact customer service for help.)
```

This answer does not have the business structure the backend needs. After fine-tuning:

```
Input: "Tôi muốn đổi chiếc áo vừa mua."

Fine-tuned LLM output:
{
"intent": "product_exchange",
"response": "Bạn vui lòng cung cấp mã đơn hàng để được hỗ trợ đổi sản phẩm."
}
```

This time the output has the right format and the intended intent. This is the expected result; fine-tuning alone does not guarantee it.

Mathematically, the model learns to maximize the probability of generating the desired output sequence:
\[
\mathcal{L}(\theta)=
-\sum_{t=1}^{T}
\log P_\theta(y_t \mid y_{<t},x)
\]

where:

- \(x\): the input question.
- \(y_t\): the target token at position \(t\).
- \(\theta\): the trainable model parameters.

Training tries to lower this loss on the training set. But a low loss does not mean the chatbot works well in practice; section VIII covers how to evaluate it.

---

## VII. Fine-tuning or RAG: when to use which?

Before putting effort into fine-tuning, ask whether the problem really needs fine-tuning or just RAG. This is something many people new to LLMs mix up.

| Criterion | Fine-tuning | RAG |
| --- | --- | --- |
| Goal | Adjust the model's behavior | Add external information |
| How it works | Updates parameters | Retrieves documents |
| Data | Training dataset | Knowledge base |
| Updating knowledge | Usually needs retraining | Update the documents |
| Use cases | Style, format, task | Document Q&A, fresh information |

For example:

- You want the chatbot to always answer in JSON: consider fine-tuning.
- You want the chatbot to look up the latest warranty policy: consider RAG.
- You want the chatbot to understand business processes and also look up internal documents: you can combine fine-tuning and RAG.

**A note:** do not fine-tune just to push the entire content of a document into the model's weights. If the knowledge changes often and has to be retrieved precisely, RAG is usually the better choice.

**The order to try things in:** prompt engineering first, then RAG if knowledge is missing, and only then fine-tuning if the model still does not behave or format correctly. The first two are much cheaper, faster and easier to fix.

*See also:* RAG and how to evaluate it, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

*See also:* prompt engineering and structured output, in [LLMs, prompt engineering and AI agents](#post-ai-agents)

---

## VIII. How should a fine-tuned model be evaluated?

As section VI noted, a low training loss is not enough. For a customer-support chatbot, evaluate it on these criteria:

| Metric | Meaning |
| --- | --- |
| Intent accuracy | How often the intent is recognized correctly |
| JSON validity | Share of outputs that are valid JSON |
| Exact match | Share of outputs that match the reference exactly |
| Semantic similarity | How close the meaning is to the reference |
| Hallucination rate | How often unsupported information is made up |
| Generalization | How well it handles data it has never seen |

In particular, you need three datasets:

- Training set: used for training.
- Validation set: used to choose the configuration.
- Test set: used for the final evaluation.

Do not let near-identical examples appear in both training and test, or the evaluation will be too optimistic.

You should also compare the model before and after fine-tuning on the same test set, and check that it keeps the general abilities it already had.

---

## IX. Common mistakes when fine-tuning LLMs

1. **Poor-quality training data:** garbage in, garbage out.
2. **Overfitting:** the model memorizes the training data but does not generalize.
3. **The wrong learning rate:** the model learns too little, or loses abilities it already had.
4. **Fine-tuning when it is not needed:** some problems only need prompt engineering or RAG.
5. **Not checking for forgetting (catastrophic forgetting):** the model may get better at the new task but worse at old ones. Mixing a little general data into the training set, or using LoRA with a small rank, helps limit this.
6. **The wrong chat template:** using a conversation format different from the base model's makes it drift from the format or not know when to stop.
7. **Computing the loss on the prompt too:** the model also learns to reproduce the question, and the loss looks better than it really is.
8. **Letting the LLM generate its own "confidence":** a number the model writes is not a calibrated probability.

Also keep in mind that LoRA does not automatically give a better model than full fine-tuning. It is a resource-saving method whose expressive power is limited by the adapter design and the chosen rank.

---

## X. Summary: a mental map of LLM fine-tuning

Keep this flow in mind:

1. **Pre-trained LLM:** general knowledge and abilities.
2. **Domain-specific dataset:** instruction, input, output, in the right chat template.
3. **Choose the objective:** SFT to teach behavior and format, DPO to teach which answers are better.
4. **Choose how to update:** full fine-tuning, LoRA or QLoRA, depending on your GPU.
5. **Specialized LLM:** a model adapted to the target task.
6. **Evaluation and deployment:** evaluate on a separate test set, check old abilities, then deploy.

The final message:

> Fine-tuning adjusts a model that already has general abilities so that it performs a specific group of tasks better and more consistently with the application's goals. If the model needs new or frequently changing knowledge, RAG is usually the better fit.
