---
category: "llm"
date: { "vi": "01/12/2026", "en": "Dec 1, 2026" }
title: { "vi": "NLP: từ embedding đến BERT", "en": "NLP: from embeddings to BERT" }
description: { "vi": "Máy biến chữ thành số thế nào: pipeline NLP và đặc thù tiếng Việt, TF-IDF tính tay, word2vec và embedding đồ chơi bằng numpy, embedding theo ngữ cảnh, BERT với MLM, fine-tuning cho phân loại, NER và tìm kiếm ngữ nghĩa.", "en": "How machines turn words into numbers: the NLP pipeline and Vietnamese quirks, TF-IDF by hand, word2vec and a toy numpy embedding, contextual embeddings, BERT and MLM, and fine-tuning for classification, NER and semantic search." }
tags: { "vi": ["NLP", "Word embedding", "BERT", "Tiếng Việt"], "en": ["NLP", "Word embeddings", "BERT", "Vietnamese"] }
views: 2
---

## I. Vì sao văn bản khó với máy?

Ảnh là một lưới số, âm thanh là một dãy số, còn văn bản thì không. Nhìn ký tự, "mèo" chẳng gần "chó" hơn "xe máy". Thêm nữa, nghĩa phụ thuộc ngữ cảnh ("đá bóng", "lát đá", "trà đá"), từ mới và lỗi chính tả xuất hiện liên tục, và thứ tự quan trọng ("chó cắn người" khác "người cắn chó"). Việc đầu tiên của NLP (Natural Language Processing) là biến chữ thành vector mà vẫn giữ được nghĩa.

Bài này đi qua các cách làm việc đó theo thứ tự xuất hiện: đếm từ bằng TF-IDF, học vector cho từng từ (word embedding), rồi embedding theo ngữ cảnh với BERT. Mỗi bước có ví dụ tính tay hoặc code numpy chạy được, kèm những điểm riêng của tiếng Việt. Phần cuối nói cách fine-tune BERT cho phân loại, NER và tìm kiếm ngữ nghĩa, cách đánh giá và các lỗi hay gặp.

### 1. Pipeline NLP

![Bốn bước của pipeline NLP: chuẩn hóa, tách token, biểu diễn, mô hình](assets/img/posts/nlp-embedding-bert/pipeline.svg "Hình 1. Pipeline NLP cổ điển. Với BERT, bước biểu diễn và bước mô hình gộp lại thành một encoder")

Một hệ thống NLP cổ điển đi qua bốn bước: **chuẩn hóa** (Unicode, dấu thanh, chữ hoa thường, URL, emoji), **tách token** (từ, âm tiết hoặc mảnh từ), **biểu diễn** (biến token hay cả câu thành vector) và **mô hình** (phân loại, gán nhãn, tìm kiếm). Bài này chủ yếu nói về bước 3: từ vector đếm từ, sang vector học được, rồi vector phụ thuộc ngữ cảnh.

### 2. Đặc thù tiếng Việt

**Dấu cách tách âm tiết, không tách từ.** Câu "Học sinh học sinh học" có năm âm tiết nhưng chỉ ba từ: "học_sinh / học / sinh_học". Tách theo dấu cách thì "bóng đá" thành "bóng" và "đá", và chữ "đá" của môn thể thao trộn với "đá" của hòn đá. Vì vậy NLP tiếng Việt thường có bước **tách từ** (word segmentation), nối âm tiết bằng dấu gạch dưới. Công cụ phổ biến là VnCoreNLP, pyvi, underthesea. Tách từ cũng sai được, nhất là với tên riêng, và lỗi đó đi thẳng vào mô hình phía sau.

**Một chữ có dấu, nhiều cách mã hóa.** "ọ" có thể là một ký tự dựng sẵn (NFC) hoặc "o" cộng dấu chấm dưới (NFD). Người thấy giống hệt, máy thấy khác:

```
import unicodedata

a = "học"                                # gõ bằng bộ gõ dựng sẵn (NFC)
b = unicodedata.normalize("NFD", a)      # cùng chữ, dạng tổ hợp (NFD)
print(a == b, len(a), len(b))
print(a == unicodedata.normalize("NFC", b))
```

```
False 3 4
True
```

Dữ liệu trộn hai kiểu mã thì "học" thành hai từ trong từ điển. Còn có kiểu đặt dấu cũ và mới ("hoà", "hòa") và văn bản không dấu, nơi "ban" có thể là bạn, bàn, bán hay bận. Chuẩn hóa tốn ít công, bỏ qua thì lỗi rất khó tìm.

---

## II. Biểu diễn thưa: one-hot, bag-of-words và TF-IDF

Văn bản đã chuẩn hóa và tách token xong thì đến bước biểu diễn. Cách đơn giản nhất là đếm: mỗi từ trong từ điển giữ một chiều riêng của vector.

### 1. One-hot và bag-of-words

Đánh số mọi từ trong từ điển, biểu diễn từ thứ \(i\) bằng vector toàn 0, riêng vị trí \(i\) bằng 1: đó là **one-hot**. Từ điển 50.000 từ thì vector dài 50.000 chiều. Cộng các one-hot của một câu lại được **bag-of-words**: bỏ thứ tự, chỉ đếm. Nhược điểm: "tôi", "là", "của" có mặt khắp nơi và lấn át từ mang nội dung.

### 2. TF-IDF: tính tay trên bốn câu

**TF-IDF** nhân số lần đếm với một trọng số phạt từ phổ biến:

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}
$$

\(\text{tf}(t, d)\) là số lần từ \(t\) xuất hiện trong văn bản \(d\), \(N\) là số văn bản, \(\text{df}(t)\) là số văn bản chứa \(t\). Từ có ở mọi văn bản bị nhân với \(\log 1 = 0\). Cuối cùng chuẩn hóa mỗi vector về độ dài 1. Lấy bốn câu đã tách từ:

- d1: "tôi thích học_máy"
- d2: "tôi thích bóng_đá"
- d3: "học_máy cần dữ_liệu"
- d4: "mô_hình cần dữ_liệu thật nhiều dữ_liệu"

"tôi", "thích", "học_máy", "cần", "dữ_liệu" mỗi từ nằm trong 2 câu: \(\text{idf} = \log 2 \approx 0.69\). Bốn từ chỉ có trong một câu được \(\log 4 \approx 1.39\). Tính tay d2: trọng số thô 0.69, 0.69, 1.39, độ dài \(\sqrt{0.69^2 + 0.69^2 + 1.39^2} \approx 1.70\), chia ra được 0.41, 0.41, 0.82. "bóng_đá" nặng gấp đôi vì nó làm d2 khác các câu còn lại.

| Câu | bóng_đá | cần | dữ_liệu | học_máy | mô_hình | nhiều | thích | thật | tôi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d1 | 0 | 0 | 0 | 0.58 | 0 | 0 | 0.58 | 0 | 0.58 |
| d2 | 0.82 | 0 | 0 | 0 | 0 | 0 | 0.41 | 0 | 0.41 |
| d3 | 0 | 0.58 | 0.58 | 0.58 | 0 | 0 | 0 | 0 | 0 |
| d4 | 0 | 0.24 | 0.49 | 0 | 0.49 | 0.49 | 0 | 0.49 | 0 |

Ở d4, "dữ_liệu" xuất hiện hai lần nên trọng số thô là \(2 \times 0.69 = 1.39\), ngang với từ hiếm xuất hiện một lần: TF và IDF kéo về hai phía.

### 3. Cosine similarity

Độ giống nhau của hai câu là cosine của góc giữa hai vector:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

Vector đã chuẩn hóa thì cosine chỉ là tích vô hướng. d1 và d2 chung "tôi" và "thích": \(2 \times 0.58 \times 0.41 \approx 0.47\). Code numpy cho cả bốn câu và hai truy vấn:

```
import numpy as np

docs = [
    "tôi thích học_máy",
    "tôi thích bóng_đá",
    "học_máy cần dữ_liệu",
    "mô_hình cần dữ_liệu thật nhiều dữ_liệu",
]
tokens = [d.split() for d in docs]
vocab = sorted({w for t in tokens for w in t})
idx = {w: i for i, w in enumerate(vocab)}

tf = np.zeros((len(docs), len(vocab)))
for r, t in enumerate(tokens):
    for w in t:
        tf[r, idx[w]] += 1             # đếm số lần xuất hiện

df = (tf > 0).sum(axis=0)              # số văn bản chứa từ
idf = np.log(len(docs) / df)
X = tf * idf
X = X / np.linalg.norm(X, axis=1, keepdims=True)   # chuẩn hóa L2

def embed(text):
    v = np.zeros(len(vocab))
    for w in text.split():
        if w in idx:                   # từ lạ bị bỏ qua
            v[idx[w]] += idf[idx[w]]
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

np.set_printoptions(precision=2, suppress=True)
print("cosine giữa 4 câu:\n", X @ X.T)
for q in ["tôi cần dữ_liệu", "mình mê đá_banh"]:
    print(q, "->", X @ embed(q))
```

```
cosine giữa 4 câu:
 [[1.   0.47 0.33 0.  ]
 [0.47 1.   0.   0.  ]
 [0.33 0.   1.   0.42]
 [0.   0.   0.42 1.  ]]
tôi cần dữ_liệu -> [0.33 0.24 0.67 0.42]
mình mê đá_banh -> [0. 0. 0. 0.]
```

"tôi cần dữ_liệu" khớp nhất với d3 (0.67). "mình mê đá_banh" nghĩa gần y hệt d2, nhưng cosine với mọi câu bằng 0 vì không trùng từ nào. scikit-learn dùng IDF có làm trơn nên số hơi khác, thứ hạng thường giống. BM25 là bản nâng cấp của TF-IDF (TF bão hòa, chuẩn hóa độ dài) và vẫn là xương sống của nhiều hệ thống tìm kiếm.

*Xem thêm:* BM25, hybrid search và đánh giá truy hồi trong RAG, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

### 4. Giới hạn của biểu diễn thưa

- **Không có ngữ nghĩa:** hai từ khác nhau luôn vuông góc, "thích" cách "mê" xa đúng bằng cách "thuế".
- **Vector khổng lồ, gần như rỗng:** dài bằng từ điển, hàng chục nghìn chiều.
- **Từ lạ đóng góp 0**, và **mất thứ tự**. N-gram giúp một phần nhưng làm từ điển phình to hơn.

Dù vậy, TF-IDF cộng hồi quy logistic vẫn là baseline rất mạnh cho phân loại văn bản vì nhanh và dễ giải thích. Nên chạy nó trước khi thử mô hình lớn hơn.

![So sánh vector thưa one-hot, TF-IDF với vector embedding dày đặc](assets/img/posts/nlp-embedding-bert/sparse-vs-dense.svg "Hình 2. Vector thưa dài bằng từ điển và gần như toàn số 0; embedding dày đặc ngắn hơn nhiều và chiều nào cũng mang thông tin")

---

## III. Word embedding: nghĩa của từ nằm ở hàng xóm

Biểu diễn thưa không biết "thích" gần "mê". Word embedding sửa đúng chỗ này: nó học vector của mỗi từ từ những từ hay đứng quanh nó.

### 1. Giả thuyết phân bố

Từ xuất hiện trong ngữ cảnh giống nhau thì có nghĩa giống nhau (distributional hypothesis). Chưa từng thấy chữ "chôm chôm", nhưng đọc "mẹ mua chôm chôm ở chợ" là ta đoán được nó là một loại quả. Vậy thay vì mỗi từ một chiều riêng, ta tìm cho mỗi từ một vector ngắn (thường 100 đến 300 chiều) sao cho từ có ngữ cảnh giống nhau thì vector gần nhau: **word embedding**.

### 2. word2vec: skip-gram và CBOW

word2vec (Mikolov và cộng sự, 2013) trượt một cửa sổ qua văn bản. Với "mẹ mua phở ở chợ", từ trung tâm "phở" có ngữ cảnh ±2 là "mẹ", "mua", "ở", "chợ".

- **Skip-gram:** cho từ trung tâm, đoán từng từ ngữ cảnh ("phở" → "chợ"). Chậm hơn, tốt hơn với từ hiếm.
- **CBOW:** cho trung bình các từ ngữ cảnh, đoán từ trung tâm. Nhanh hơn.

Mỗi từ có vector \(\mathbf{v}_w\) khi làm từ trung tâm và \(\mathbf{u}_c\) khi làm ngữ cảnh. Tính softmax trên cả từ điển ở mỗi bước thì quá đắt. **Negative sampling** đổi thành phân loại nhị phân: với cặp thật \((w, c)\), lấy thêm \(K\) từ ngẫu nhiên \(n_1, \dots, n_K\) làm ngữ cảnh giả, và cực đại hóa:

$$
\log \sigma\left(\mathbf{u}_c^\top \mathbf{v}_w\right) + \sum_{k=1}^{K} \log \sigma\left(-\mathbf{u}_{n_k}^\top \mathbf{v}_w\right)
$$

Số hạng đầu kéo cặp thật lại gần, tổng phía sau đẩy cặp giả ra xa. \(K\) khoảng 5 đến 20 cho dữ liệu nhỏ, 2 đến 5 cho dữ liệu lớn; mẫu âm lấy theo tần suất từ mũ 3/4. Mỗi bước chỉ cập nhật \(K + 1\) vector, và hàm mục tiêu này chính là cross-entropy nhị phân quen thuộc.

*Xem thêm:* sigmoid, cross-entropy và gradient descent, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

### 3. Thử tay: embedding đồ chơi bằng numpy

word2vec thật cần hàng trăm triệu từ. Để thấy ý tưởng trong vài mili giây, mình đếm đồng xuất hiện, đổi sang **PPMI** rồi nén bằng SVD. Levy và Goldberg (2014) chỉ ra skip-gram với negative sampling ngầm phân rã một ma trận PMI dịch chuyển, nên hai cách là họ hàng gần. PMI đo hai từ đi cùng nhau nhiều hơn mức ngẫu nhiên bao nhiêu, PPMI giữ phần dương:

$$
\text{PMI}(w, c) = \log \frac{P(w, c)}{P(w)\, P(c)}
$$

Kho văn bản là 300 câu sinh từ mẫu về con vật (chó, mèo, gà), món ăn (cơm, phở, bánh_mì) và xe (xe_máy, ô_tô, xe_đạp). Ngữ cảnh có chỗ chồng nhau: con vật và món ăn đều "trong bếp", con vật và xe đều "chạy".

```
import numpy as np

rng = np.random.default_rng(0)
groups = {
    "animal": ["chó", "mèo", "gà"],
    "food": ["cơm", "phở", "bánh_mì"],
    "vehicle": ["xe_máy", "ô_tô", "xe_đạp"],
}
templates = {
    "animal": ["nhà tôi nuôi một con {}", "con {} chạy ngoài sân",
               "con {} ngủ trong bếp", "cho con {} ăn"],
    "food": ["tôi ăn {} buổi sáng", "mẹ mua {} ở chợ",
             "{} này rất ngon", "tôi ăn {} trong bếp"],
    "vehicle": ["tôi đi {} đi làm", "anh ấy sửa {} ở tiệm",
                "{} này chạy rất nhanh", "gửi {} ở bãi"],
}
corpus = []
for _ in range(300):                   # 300 câu sinh từ mẫu
    g = rng.choice(list(groups))
    corpus.append(rng.choice(templates[g]).format(rng.choice(groups[g])).split())

vocab = sorted({w for s in corpus for w in s})
idx = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for s in corpus:                       # đếm đồng xuất hiện, cửa sổ ±2
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                C[idx[w], idx[s[j]]] += 1

P = C / C.sum()
pw = P.sum(axis=1, keepdims=True)
pc = P.sum(axis=0, keepdims=True)
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(P / (pw * pc)), 0)   # PPMI

U, S, Vt = np.linalg.svd(ppmi)
k = 8
E = U[:, :k] * np.sqrt(S[:k])          # mỗi từ: một vector 8 chiều
En = E / np.linalg.norm(E, axis=1, keepdims=True)

def neighbors(word, n=3):
    sims = En @ En[idx[word]]
    order = [i for i in np.argsort(-sims) if i != idx[word]]
    return [(vocab[i], round(float(sims[i]), 2)) for i in order[:n]]

print(len(vocab), "từ,", len(corpus), "câu")
for w in ["chó", "phở", "xe_máy", "ăn"]:
    print(w, neighbors(w))
```

```
40 từ, 300 câu
chó [('gà', 0.98), ('mèo', 0.98), ('nuôi', 0.84)]
phở [('cơm', 1.0), ('bánh_mì', 0.98), ('buổi', 0.69)]
xe_máy [('ô_tô', 1.0), ('xe_đạp', 0.97), ('ở', 0.82)]
ăn [('sáng', 0.89), ('mẹ', 0.89), ('mua', 0.86)]
```

Không ai nói cho thuật toán biết chó và mèo là con vật. Nó chỉ thấy hai từ này hay đứng cạnh cùng một nhóm từ ("nuôi", "con", "sân").

![Bản đồ hai chiều của các vector từ đồ chơi: con vật, món ăn và xe tách thành ba cụm](assets/img/posts/nlp-embedding-bert/toy-embedding-map.svg "Hình 3. Hai chiều đầu của embedding PPMI + SVD trên 300 câu mẫu. Ba nhóm tách hẳn; các từ ngữ cảnh như ăn, chạy nằm giữa những nhóm chúng đi cùng")

Đừng kỳ vọng như vậy với văn bản thật. Dữ liệu sinh từ mẫu nên cụm sạch hơn văn bản thật nhiều, và cosine gần 1.0 là do dữ liệu quá đều. Hàng xóm thứ ba đã lẫn từ chức năng ("buổi", "ở"), và đổi hạt giống hay \(k\) thì thứ tự cũng đổi. Văn bản thật cần hàng triệu câu.

### 4. Phép tính vector

Kết quả nổi tiếng nhất của word2vec: quan hệ trở thành **hướng** trong không gian.

$$
\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} + \mathbf{v}_{\text{woman}} \approx \mathbf{v}_{\text{queen}}
$$

Tương tự "Hà Nội − Việt Nam + Nhật Bản ≈ Tokyo". Nhưng đây là minh họa, không phải định luật. Khi tìm từ gần nhất, các cài đặt thường **loại ba từ đầu vào**, không thì đáp án hay chính là "king". Chỉ vài loại quan hệ (giới tính, thủ đô, thì của động từ) chạy tốt. Và embedding mang theo **thiên kiến** của văn bản, ví dụ gắn nghề nghiệp với giới tính, nên phải kiểm tra trước khi dùng trong tuyển dụng hay chấm điểm.

### 5. GloVe và fastText

**GloVe** (2014) học vector sao cho tích vô hướng của hai từ xấp xỉ log số lần chúng đồng xuất hiện trên toàn kho văn bản; thực tế ngang word2vec. **fastText** (2016) biểu diễn mỗi từ bằng tổng vector các **n-gram ký tự**: "where" thành "<wh", "whe", "her", "ere", "re>" cộng chính từ đó. Nhờ vậy từ chưa gặp vẫn có vector, ghép từ các mảnh đã học. Cách này hợp với ngôn ngữ giàu hình thái như tiếng Thổ Nhĩ Kỳ. Từ tiếng Việt không biến hình, nhưng fastText vẫn giúp với văn bản sai dấu, thiếu dấu và từ ghép mới.

---

## IV. Một từ, nhiều nghĩa: embedding theo ngữ cảnh

Các word embedding ở phần trước đều là embedding tĩnh: mỗi từ có đúng một vector, bất kể câu nói gì:

- "Cầu thủ **đá** quả bóng vào lưới." (kick)
- "Con đường này lát **đá**." (stone)
- "Cho thêm **đá** vào ly trà." (ice)

Vector "đá" học từ mọi câu nên thành trung bình của ba nghĩa, lửng lơ ở giữa và không đại diện tốt cho nghĩa nào. "Bàn" cũng vậy: "cái bàn gỗ", "bàn kế hoạch", "ghi bàn".

![Embedding tĩnh cho từ đá một vector duy nhất ở giữa ba nghĩa; embedding theo ngữ cảnh cho mỗi câu một vector gần nghĩa đúng](assets/img/posts/nlp-embedding-bert/static-vs-contextual.svg "Hình 4. Sơ đồ minh họa (không tính số). Bên trái: một vector cho mọi nghĩa của đá. Bên phải: vector thay đổi theo câu")

Lời giải: **đọc cả câu rồi mới tạo vector cho từng từ**, gọi là **embedding theo ngữ cảnh**. **ELMo** (2018) huấn luyện hai mô hình ngôn ngữ LSTM, một đọc trái sang phải, một đọc phải sang trái, và lấy tổ hợp có trọng số các trạng thái ẩn làm vector của từ. Trạng thái ẩn phụ thuộc vào từ xung quanh, nên "đá bóng" và "trà đá" cho hai vector khác nhau.

*Xem thêm:* LSTM, mạng hai chiều và vì sao RNN khó với chuỗi dài, trong bài [RNN và LSTM: khi thứ tự quan trọng](#post-rnn-lstm)

Điểm yếu nằm ở LSTM: đọc tuần tự nên chậm, và hai chiều huấn luyện riêng rồi mới ghép, mỗi lớp không thật sự nhìn hai phía cùng lúc. Transformer gỡ cả hai.

---

## V. BERT: encoder đọc cả hai chiều

### 1. Encoder-only Transformer

**BERT** (Google, 2018) là một chồng **encoder Transformer**, không có decoder. Self-attention cho mỗi token nhìn mọi token khác, cả trái lẫn phải, ở mọi lớp. Đầu ra là một vector cho mỗi token đã trộn thông tin của cả câu.

*Xem thêm:* self-attention tính tay, multi-head attention và encoder layer, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

### 2. Đầu vào: WordPiece, token đặc biệt và ba loại embedding

**WordPiece.** Từ điển subword khoảng 30.000 mảnh. Từ hiếm bị cắt, mảnh không đứng đầu có tiền tố `##`: "reheated" có thể thành `re`, `##heat`, `##ed`. WordPiece cùng họ với BPE, khác ở chỗ gộp cặp làm tăng likelihood của dữ liệu nhiều nhất thay vì cặp xuất hiện nhiều nhất. Nhờ subword, BERT gần như không gặp từ lạ, chỉ có từ bị cắt vụn.

**Token đặc biệt.** `[CLS]` đứng đầu, vector đầu ra của nó đại diện cho cả chuỗi khi phân loại. `[SEP]` ngăn hai đoạn. `[MASK]` dùng khi pre-training, `[PAD]` để đệm.

**Ba loại embedding cộng lại** tại vị trí \(i\):

$$
\mathbf{e}_i = \mathbf{E}^{\text{tok}}_{x_i} + \mathbf{E}^{\text{seg}}_{s_i} + \mathbf{E}^{\text{pos}}_{i}
$$

Token embedding tra theo id mảnh từ. Segment embedding chỉ có hai vector, A cho đoạn đầu và B cho đoạn sau. Position embedding là vector **học được** cho mỗi vị trí 0 đến 511, khác hàm sin/cos của Transformer gốc, nên BERT không đọc quá 512 token.

![Đầu vào BERT là tổng của token, segment và position embedding, kèm mục tiêu đoán token bị che](assets/img/posts/nlp-embedding-bert/bert-input-mlm.svg "Hình 5. Đầu vào của BERT cho một cặp câu, và hai đầu pre-training: MLM đoán token bị che, NSP dùng vector của [CLS]")

### 3. Masked language modeling

Đoán từ tiếp theo như GPT thì mô hình nhìn hai chiều sẽ thấy luôn đáp án. BERT đổi thành **điền vào chỗ trống**: che ngẫu nhiên một số token và đoán lại từ ngữ cảnh hai bên. Đó là **masked language modeling** (MLM). Với \(M\) là tập vị trí bị chọn, \(\tilde{x}\) là chuỗi sau khi che:

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{\lvert M \rvert} \sum_{i \in M} \log p_\theta\left(x_i \mid \tilde{x}\right)
$$

Chọn **15% token**; trong đó **80%** thay bằng `[MASK]`, **10%** thay bằng token ngẫu nhiên, **10%** giữ nguyên. Vì sao không che hết? Khi fine-tune và chạy thật, `[MASK]` không bao giờ xuất hiện. Thay ngẫu nhiên và giữ nguyên buộc mô hình xây biểu diễn tốt cho **mọi** token, vì nó không biết token nào đang bị hỏi. Code numpy cài quy tắc này và đếm trên 128.000 vị trí:

```
import numpy as np

CLS, SEP, MASK, PAD = 0, 1, 2, 3       # id của các token đặc biệt
V = 30000                              # kích thước từ điển

def mask_tokens(ids, rng, p=0.15):
    ids = ids.copy()
    labels = np.full_like(ids, -100)   # -100: vị trí không tính loss
    special = np.isin(ids, [CLS, SEP, PAD])
    chosen = ~special & (rng.random(ids.shape) < p)
    labels[chosen] = ids[chosen]       # mô hình phải đoán lại token gốc
    r = rng.random(ids.shape)
    ids[chosen & (r < 0.8)] = MASK                       # 80%: [MASK]
    swap = chosen & (r >= 0.8) & (r < 0.9)               # 10%: token ngẫu nhiên
    ids[swap] = rng.integers(4, V, swap.sum())
    return ids, labels                                   # 10% còn lại: giữ nguyên

rng = np.random.default_rng(1)
batch = rng.integers(4, V, size=(1000, 128))
batch[:, 0], batch[:, -1] = CLS, SEP
masked, labels = mask_tokens(batch, rng)

chosen = labels != -100
print(f"tỉ lệ được chọn:  {chosen.mean():.3f}")
print(f"  thành [MASK]:   {(masked[chosen] == MASK).mean():.3f}")
print(f"  giữ nguyên:     {(masked[chosen] == batch[chosen]).mean():.3f}")
print(f"  token ngẫu nhiên: {((masked[chosen] != MASK) & (masked[chosen] != batch[chosen])).mean():.3f}")
```

```
tỉ lệ được chọn:  0.146
  thành [MASK]:   0.797
  giữ nguyên:     0.104
  token ngẫu nhiên: 0.098
```

Tỉ lệ chọn là 0.146 vì `[CLS]` và `[SEP]` không bao giờ bị chọn: \(0.15 \times 126 / 128 \approx 0.148\), phần còn lại là dao động ngẫu nhiên. -100 là quy ước "bỏ qua vị trí này" của cross-entropy trong PyTorch. Cái giá của MLM: mỗi câu chỉ cho tín hiệu học ở 15% vị trí, còn mô hình kiểu GPT học ở mọi vị trí.

### 4. Next sentence prediction, và vì sao bị bỏ

BERT gốc còn có **next sentence prediction** (NSP): với cặp đoạn A, B, một nửa số lần B là câu ngay sau A, nửa còn lại là câu ngẫu nhiên từ tài liệu khác; vector `[CLS]` đoán "IsNext" hay "NotNext". RoBERTa (2019) bỏ NSP, huấn luyện trên đoạn liền mạch dài hơn, và đạt kết quả bằng hoặc tốt hơn BERT. Lý do được cho là NSP quá dễ: câu ngẫu nhiên thường lệch **chủ đề**, mô hình chỉ cần nhận ra chủ đề khác, không cần hiểu mạch lạc.

### 5. Kích thước và mô hình cho tiếng Việt

| Mô hình | Số lớp | Kích thước ẩn | Số head | Tham số |
| --- | --- | --- | --- | --- |
| BERT-base | 12 | 768 | 12 | ~110 triệu |
| BERT-large | 24 | 1024 | 16 | ~340 triệu |

BERT gốc pre-train trên Wikipedia tiếng Anh và BooksCorpus, hơn 3 tỉ từ. Với tiếng Việt:

- **PhoBERT** (VinAI, 2020): kiến trúc RoBERTa, pre-train trên khoảng 20GB văn bản tiếng Việt **đã tách từ**. Vì thế đầu vào cũng phải tách từ (ví dụ bằng RDRSegmenter của VnCoreNLP). Đưa câu thô vào thì vẫn chạy, không báo lỗi, chỉ kém đi. Tối đa 256 token.
- **Multilingual BERT**: một BERT cho hơn 100 ngôn ngữ, chung từ điển, nên phần dành cho tiếng Việt nhỏ và câu bị cắt vụn hơn.
- **XLM-RoBERTa**: 100 ngôn ngữ, hơn 2 TB văn bản web, tokenizer SentencePiece 250.000 mảnh, nhận văn bản thô không cần tách từ. Thường là baseline đa ngôn ngữ mạnh.

---

## VI. Fine-tuning BERT

Pre-training tốn hàng nghìn giờ GPU nhưng chỉ làm một lần. Fine-tuning gắn thêm một "đầu" nhỏ rồi huấn luyện **toàn bộ** mạng vài epoch trên dữ liệu có nhãn; vài nghìn mẫu thường đã đủ tốt.

### 1. Phân loại câu trên [CLS]

Phân loại cảm xúc ba lớp: lấy vector `[CLS]` ở lớp cuối, qua lớp tuyến tính và softmax:

$$
p(y \mid x) = \text{softmax}\left(W \mathbf{h}_{\text{[CLS]}} + \mathbf{b}\right)
$$

Với BERT-base, \(W\) là \(3 \times 768\): thêm chưa tới 2.500 tham số vào 110 triệu. Loss là cross-entropy.

### 2. Gán nhãn token: NER với nhãn BIO

Nhận dạng thực thể có tên (NER) gán nhãn cho **mỗi token**. Với nhãn **BIO**, `B-` là token đầu của thực thể, `I-` là token tiếp theo trong cùng thực thể, `O` là ngoài thực thể:

```
Anh  Trần   Minh   Khoa   chuyển  từ  Đà     Nẵng   ra  Hà     Nội
O    B-PER  I-PER  I-PER  O       O   B-LOC  I-LOC  O   B-LOC  I-LOC
```

`B-` giúp tách hai thực thể đứng sát nhau. Mô hình chỉ cần một lớp tuyến tính trên vector của **từng** token. Khi một từ bị cắt thành nhiều mảnh, nhãn thường gắn vào mảnh đầu, các mảnh sau gán -100. Hỏi đáp trích xuất cũng là gán nhãn token: chấm điểm mỗi token làm điểm bắt đầu và điểm kết thúc của đáp án.

### 3. Bài toán cặp câu

Suy luận ngôn ngữ, phát hiện câu hỏi trùng, chấm độ tương đồng: ghép `[CLS] A [SEP] B [SEP]` rồi phân loại trên `[CLS]`. Attention chạy qua cả hai câu ở mọi lớp nên so sánh được từng từ. Đây là **cross-encoder**: chính xác, nhưng mỗi cặp phải chạy qua mạng một lần.

### 4. Siêu tham số thường dùng

| Siêu tham số | Giá trị thường dùng |
| --- | --- |
| Learning rate | 2e-5 đến 5e-5 (AdamW) |
| Batch size | 16 hoặc 32 |
| Số epoch | 2 đến 4 |
| Warmup | khoảng 10% số bước, rồi giảm tuyến tính |
| Weight decay | 0.01 |
| Độ dài tối đa | 128 đến 256 token (tối đa 512) |

Learning rate nhỏ vì ta chỉ chỉnh nhẹ những gì đã học; cỡ 1e-3 thường phá hỏng mô hình sau vài trăm bước. Dữ liệu nhỏ thì kết quả nhạy với seed: chạy 3 đến 5 seed và báo trung bình.

*Xem thêm:* AdamW, warmup và lịch learning rate, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

Đoạn dưới là **minh họa** Hugging Face Transformers (không chạy trong bài vì máy không cài thư viện này), fine-tune PhoBERT cho phân loại ba lớp:

```
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

name = "vinai/phobert-base"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)

# PhoBERT cần câu đã tách từ, ví dụ "Sản_phẩm dùng rất tốt"
train = Dataset.from_dict({"text": train_texts, "label": train_labels})
train = train.map(lambda b: tok(b["text"], truncation=True, max_length=128),
                  batched=True)

args = TrainingArguments(output_dir="phobert-sentiment", learning_rate=2e-5,
                         per_device_train_batch_size=32, num_train_epochs=3,
                         warmup_ratio=0.1, weight_decay=0.01, seed=42)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  data_collator=DataCollatorWithPadding(tok))
trainer.train()
```

`AutoModelForSequenceClassification` tự gắn lớp phân loại lên token đầu (`<s>` của PhoBERT đóng vai `[CLS]`); `DataCollatorWithPadding` đệm theo câu dài nhất trong từng batch.

### 5. Sentence embedding và dense retrieval

Tìm câu gần nghĩa nhất trong 1 triệu văn bản bằng cross-encoder nghĩa là chạy mạng 1 triệu lần mỗi truy vấn. Thay vào đó, **bi-encoder** mã hóa trước mỗi văn bản thành **một vector**; khi có truy vấn chỉ cần mã hóa nó và tìm vector gần nhất bằng cosine.

Vector câu thường lấy bằng **mean pooling**: trung bình vector các token thật, **bỏ phần đệm**:

```
import numpy as np

rng = np.random.default_rng(7)
H = rng.normal(size=(2, 6, 4))         # 2 câu, 6 vị trí, vector ẩn 4 chiều
mask = np.array([[1, 1, 1, 1, 1, 1],   # câu 1 dài 6 token
                 [1, 1, 1, 0, 0, 0]])  # câu 2 dài 3 token, 3 vị trí đệm

naive = H.mean(axis=1)                                   # sai: tính cả phần đệm
m = mask[:, :, None]
pooled = (H * m).sum(axis=1) / m.sum(axis=1)             # đúng: chỉ token thật

np.set_printoptions(precision=2, suppress=True)
print("câu 2, trung bình cả đệm: ", naive[1])
print("câu 2, trung bình có mask:", pooled[1])
```

```
câu 2, trung bình cả đệm:  [ 0.09 -0.25 -0.66 -0.29]
câu 2, trung bình có mask: [-0.29 -0.29 -1.   -0.61]
```

Quên mask thì vector của một câu thay đổi tùy nó nằm chung batch với câu dài hay ngắn. Nhưng BERT pre-train bằng MLM **không** được dạy để cosine phản ánh độ gần nghĩa: dùng thẳng `[CLS]` hay mean pooling của BERT gốc cho tìm kiếm thường kém, có lúc thua cả trung bình vector GloVe. **Sentence-BERT** (2019) fine-tune BERT kiểu siamese (một mạng mã hóa cả hai câu) trên các cặp câu có nhãn để cosine có ý nghĩa. E5, BGE, GTE đi tiếp hướng này với học tương phản trên hàng trăm triệu cặp: đó là phần "dense" trong dense retrieval.

*Xem thêm:* dense retrieval, vector search, hybrid search và reranking, trong bài [LLM, RAG và phương pháp đánh giá RAG](#post-danh-gia-llm)

### 6. BERT hay GPT?

| Tiêu chí | BERT (encoder-only) | GPT (decoder-only) |
| --- | --- | --- |
| Attention | Hai chiều | Chỉ nhìn bên trái |
| Pre-training | Đoán token bị che | Đoán token tiếp theo |
| Mạnh ở | Phân loại, NER, embedding | Sinh văn bản, hội thoại |
| Kích thước | 100 đến 400 triệu tham số | Hàng tỉ tham số |

LLM lớn phân loại được bình luận chỉ bằng prompt. Nhưng khi bài toán hẹp, có vài nghìn mẫu có nhãn và phải xử lý hàng triệu văn bản mỗi ngày, một encoder cỡ BERT đã fine-tune rẻ hơn rất nhiều, nhanh hơn, chạy được trên CPU, và nhiều khi chính xác ngang hoặc hơn. Chọn GPT khi đầu ra là văn bản tự do hoặc khi không có nhãn.

*Xem thêm:* fine-tuning mô hình sinh, LoRA và khi nào chọn RAG, trong bài [Fine-tuning LLM: Cách biến một mô hình ngôn ngữ tổng quát thành chuyên gia trong một lĩnh vực](#post-fine-tuning-llm)

---

## VII. Đánh giá các bài toán NLP

Fine-tune xong, ta cần biết mô hình tốt đến đâu. Với dữ liệu văn bản, accuracy thường cho con số đẹp mà không nói được nhiều.

**Phân loại.** Nếu 85% bình luận là tích cực, mô hình luôn đoán "tích cực" đạt accuracy 85% mà vô dụng. Báo thêm **macro-F1** (F1 từng lớp rồi lấy trung bình đều) để lớp hiếm có tiếng nói ngang lớp phổ biến, kèm ma trận nhầm lẫn.

**NER.** Phần lớn token có nhãn `O`, nên accuracy theo token luôn cao. Chuẩn là **F1 theo thực thể**: một thực thể chỉ đúng khi **cả ranh giới lẫn loại** khớp. Giả sử mô hình gán "Khoa" là `O`:

```
nhãn thật:  O  B-PER  I-PER  I-PER  O  O  B-LOC  I-LOC  O  B-LOC  I-LOC
dự đoán:    O  B-PER  I-PER  O      O  O  B-LOC  I-LOC  O  B-LOC  I-LOC
```

Theo token: đúng 10/11, accuracy 0.909. Theo thực thể: 3 thực thể thật, 3 dự đoán, "Trần Minh" sai ranh giới nên không tính; precision = recall = 2/3, F1 = 0.667. Con số sau mới phản ánh việc tên người bị cắt cụt. Thư viện seqeval tính theo cách này.

**Tìm kiếm.** Recall@k, MRR, nDCG trên bộ truy vấn có nhãn, như trong bài về RAG.

*Xem thêm:* precision, recall, macro/micro F1 và cách chia dữ liệu, trong bài [Phương pháp đánh giá mô hình Học máy](#post-phuong-phap-danh-gia)

---

## VIII. Lỗi hay gặp và câu hỏi phỏng vấn

### 1. Bốn lỗi hay gặp

**1. Không chuẩn hóa Unicode.** Dữ liệu cào từ nhiều nguồn trộn NFC và NFD. Từ điển phình gấp đôi, mô hình kém đi mà không báo lỗi. Chuẩn hóa về NFC ngay khi đọc, cả lúc huấn luyện lẫn lúc chạy thật.

**2. Tokenizer không khớp mô hình.** Dùng tokenizer của mô hình khác, hoặc quên tách từ cho PhoBERT. Luôn tải tokenizer và mô hình từ cùng một checkpoint, và in thử vài câu đã tách token trước khi huấn luyện.

**3. Rò rỉ sang tập test.** Fit TF-IDF hay từ điển trên toàn bộ dữ liệu trước khi chia; hoặc các bản gần trùng (bài đăng lại, bình luận theo mẫu) nằm ở cả train lẫn test.

**4. Cắt cụt văn bản dài mà không biết.** `truncation=True` âm thầm vứt phần vượt 512 token (256 với PhoBERT). Nếu thông tin quan trọng nằm cuối, hãy chia đoạn rồi gộp kết quả, hoặc giữ cả đầu và cuối.

### 2. Câu hỏi phỏng vấn

**TF-IDF khác BM25 ở đâu?** Gợi ý: BM25 cho TF bão hòa và chuẩn hóa theo độ dài văn bản (tham số \(k_1\), \(b\)).

**Vì sao word2vec cần negative sampling?** Gợi ý: softmax trên cả từ điển quá đắt; đổi thành \(K + 1\) bài phân loại nhị phân.

**Vì sao BERT dùng quy tắc 80-10-10?** Gợi ý: `[MASK]` không xuất hiện khi fine-tune; mô hình phải biểu diễn tốt mọi token.

**Vì sao RoBERTa bỏ NSP?** Gợi ý: NSP dễ đến mức chỉ cần nhận ra khác chủ đề; bỏ nó không làm kết quả kém đi.

**Lấy sentence embedding từ BERT thế nào?** Gợi ý: mean pooling có mask; tốt hơn là mô hình kiểu Sentence-BERT. Bi-encoder lấy top 100, cross-encoder xếp hạng lại.

---

## IX. Tóm tắt

- Pipeline NLP gồm chuẩn hóa, tách token, biểu diễn và mô hình. Tiếng Việt cần thêm tách từ và chuẩn hóa Unicode.
- One-hot, bag-of-words và TF-IDF đơn giản, mạnh khi làm baseline, nhưng không có ngữ nghĩa.
- Word embedding dựa trên giả thuyết phân bố. word2vec, GloVe và fastText học vector dày đặc; ví dụ PPMI + SVD cho thấy ba nhóm từ tự tách cụm.
- Embedding tĩnh trộn các nghĩa của "đá"; embedding theo ngữ cảnh (ELMo, BERT) thì không.
- BERT là encoder hai chiều, đầu vào là tổng token, segment và position embedding, pre-train bằng MLM (15%, 80-10-10). Với tiếng Việt có PhoBERT (cần tách từ), mBERT và XLM-R.
- Fine-tuning gắn đầu phân loại trên `[CLS]` hoặc đầu gán nhãn trên từng token, learning rate 2e-5 đến 5e-5 trong 2 đến 4 epoch.

*Xem thêm:* kiến trúc encoder và decoder từ bên trong, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

<!-- EN -->

## I. Why is text hard for machines?

An image is a grid of numbers and audio is a sequence of numbers. Text is neither. Looking only at the characters, "mèo" (cat) is no closer to "chó" (dog) than to "xe máy" (motorbike). On top of that, meaning depends on context ("đá bóng" kick a ball, "lát đá" paved with stone, "trà đá" iced tea), new words and typos keep appearing, and order matters ("chó cắn người", dog bites man, is not "người cắn chó", man bites dog). The first job of NLP (Natural Language Processing) is to turn words into vectors that still carry meaning.

This post walks through the ways of doing that in the order they appeared: counting words with TF-IDF, learning a vector for each word (word embeddings), then contextual embeddings with BERT. Each step comes with a worked example or runnable numpy code, plus the parts that are specific to Vietnamese. The last sections cover fine-tuning BERT for classification, NER and semantic search, how to evaluate it, and common mistakes.

### 1. The NLP pipeline

![Four steps of the NLP pipeline: normalize, tokenize, represent, model](assets/img/posts/nlp-embedding-bert/pipeline.svg "Figure 1. A classic NLP pipeline. With BERT, the represent and model steps merge into one encoder")

A classic NLP system goes through four steps: **normalize** (Unicode, tone marks, casing, URLs, emoji), **tokenize** (words, syllables or word pieces), **represent** (turn each token or the whole sentence into a vector) and **model** (classify, tag, retrieve). This post is mostly about step 3: from count vectors, to learned vectors, to context-dependent vectors.

### 2. Vietnamese specifics

**Spaces split syllables, not words.** The sentence "Học sinh học sinh học" has five syllables but only three words: "học_sinh / học / sinh_học" (students / study / biology). Split on spaces and "bóng đá" (football) becomes "bóng" and "đá", so the "đá" of the sport mixes with the "đá" of a stone. That is why Vietnamese NLP usually adds a **word segmentation** step that joins the syllables of a word with an underscore. Popular tools are VnCoreNLP, pyvi and underthesea. Segmentation can be wrong too, especially on names, and those errors flow straight into the model.

**One accented letter, several encodings.** "ọ" can be stored as one precomposed character (NFC) or as "o" plus a combining dot below (NFD). People see the same thing, the machine does not:

```
import unicodedata

a = "học"                                # typed with a precomposed keyboard (NFC)
b = unicodedata.normalize("NFD", a)      # same letter, decomposed form (NFD)
print(a == b, len(a), len(b))
print(a == unicodedata.normalize("NFC", b))
```

```
False 3 4
True
```

If the data mixes both encodings, "học" becomes two different words in the vocabulary. There is also the old and new tone-mark placement ("hoà" vs "hòa") and text typed without accents, where "ban" can mean friend, table, sell or busy. Normalization is cheap; skipping it creates bugs that are very hard to find.

---

## II. Sparse representations: one-hot, bag-of-words and TF-IDF

Once the text is normalized and tokenized, the next step is representation. The simplest way is to count: every word in the vocabulary gets its own dimension of the vector.

### 1. One-hot and bag-of-words

Number every word in the vocabulary and represent word \(i\) by a vector of zeros with a 1 at position \(i\): that is **one-hot**. A vocabulary of 50,000 words gives 50,000-dimensional vectors. Add up the one-hot vectors of a sentence and you get **bag-of-words**: order is dropped, only counts remain. The weakness: words like "tôi" (I), "là" (is), "của" (of) appear everywhere and drown out the words that carry content.

### 2. TF-IDF: by hand on four sentences

**TF-IDF** multiplies the count by a weight that penalizes common words:

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}
$$

\(\text{tf}(t, d)\) is the number of times term \(t\) appears in document \(d\), \(N\) is the number of documents, and \(\text{df}(t)\) is the number of documents that contain \(t\). A word present in every document is multiplied by \(\log 1 = 0\). Finally, each vector is scaled to length 1. Take four word-segmented sentences:

- d1: "tôi thích học_máy" (I like machine learning)
- d2: "tôi thích bóng_đá" (I like football)
- d3: "học_máy cần dữ_liệu" (machine learning needs data)
- d4: "mô_hình cần dữ_liệu thật nhiều dữ_liệu" (models need data, lots of data)

"tôi", "thích", "học_máy", "cần" and "dữ_liệu" each appear in 2 sentences: \(\text{idf} = \log 2 \approx 0.69\). The four words that appear in only one sentence get \(\log 4 \approx 1.39\). By hand for d2: raw weights 0.69, 0.69, 1.39, length \(\sqrt{0.69^2 + 0.69^2 + 1.39^2} \approx 1.70\), which gives 0.41, 0.41, 0.82. "bóng_đá" weighs twice as much because it is what makes d2 different from the others.

| Sentence | bóng_đá | cần | dữ_liệu | học_máy | mô_hình | nhiều | thích | thật | tôi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d1 | 0 | 0 | 0 | 0.58 | 0 | 0 | 0.58 | 0 | 0.58 |
| d2 | 0.82 | 0 | 0 | 0 | 0 | 0 | 0.41 | 0 | 0.41 |
| d3 | 0 | 0.58 | 0.58 | 0.58 | 0 | 0 | 0 | 0 | 0 |
| d4 | 0 | 0.24 | 0.49 | 0 | 0.49 | 0.49 | 0 | 0.49 | 0 |

In d4, "dữ_liệu" appears twice, so its raw weight is \(2 \times 0.69 = 1.39\), the same as a rare word that appears once: TF and IDF pull in opposite directions.

### 3. Cosine similarity

How similar two sentences are is the cosine of the angle between their vectors:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

For unit-length vectors, cosine is just the dot product. d1 and d2 share "tôi" and "thích": \(2 \times 0.58 \times 0.41 \approx 0.47\). The numpy code for all four sentences and two queries:

```
import numpy as np

docs = [
    "tôi thích học_máy",
    "tôi thích bóng_đá",
    "học_máy cần dữ_liệu",
    "mô_hình cần dữ_liệu thật nhiều dữ_liệu",
]
tokens = [d.split() for d in docs]
vocab = sorted({w for t in tokens for w in t})
idx = {w: i for i, w in enumerate(vocab)}

tf = np.zeros((len(docs), len(vocab)))
for r, t in enumerate(tokens):
    for w in t:
        tf[r, idx[w]] += 1             # count occurrences

df = (tf > 0).sum(axis=0)              # number of documents containing the word
idf = np.log(len(docs) / df)
X = tf * idf
X = X / np.linalg.norm(X, axis=1, keepdims=True)   # L2 normalization

def embed(text):
    v = np.zeros(len(vocab))
    for w in text.split():
        if w in idx:                   # unknown words are ignored
            v[idx[w]] += idf[idx[w]]
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

np.set_printoptions(precision=2, suppress=True)
print("cosine between the 4 sentences:\n", X @ X.T)
for q in ["tôi cần dữ_liệu", "mình mê đá_banh"]:
    print(q, "->", X @ embed(q))
```

```
cosine between the 4 sentences:
 [[1.   0.47 0.33 0.  ]
 [0.47 1.   0.   0.  ]
 [0.33 0.   1.   0.42]
 [0.   0.   0.42 1.  ]]
tôi cần dữ_liệu -> [0.33 0.24 0.67 0.42]
mình mê đá_banh -> [0. 0. 0. 0.]
```

"tôi cần dữ_liệu" (I need data) matches d3 best (0.67). "mình mê đá_banh" (I'm crazy about soccer) means almost exactly the same as d2, yet its cosine with every sentence is 0, because no word overlaps. scikit-learn uses a smoothed IDF, so its numbers differ slightly, but the ranking is usually the same. BM25 is an upgraded TF-IDF (saturating TF, length normalization) and still powers many search systems.

*See also:* BM25, hybrid search and evaluating retrieval in RAG, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

### 4. Limits of sparse representations

- **No semantics:** two different words are always orthogonal; "thích" (like) is as far from "mê" (love) as from "thuế" (tax).
- **Huge, almost empty vectors:** as long as the vocabulary, tens of thousands of dimensions.
- **Unknown words contribute 0**, and **order is lost**. N-grams help a bit but blow up the vocabulary.

Even so, TF-IDF plus logistic regression is a very strong baseline for text classification because it is fast and easy to explain. Run it before trying anything bigger.

![Sparse one-hot and TF-IDF vectors compared with a dense embedding](assets/img/posts/nlp-embedding-bert/sparse-vs-dense.svg "Figure 2. Sparse vectors are as long as the vocabulary and almost all zeros; dense embeddings are much shorter and every dimension carries information")

---

## III. Word embeddings: a word is known by its neighbors

Sparse vectors do not know that "thích" (like) is close to "mê" (love). Word embeddings fix exactly that: they learn each word's vector from the words that tend to appear around it.

### 1. The distributional hypothesis

Words that appear in similar contexts have similar meanings (the distributional hypothesis). You may never have seen the word "chôm chôm" (rambutan), but after reading "mẹ mua chôm chôm ở chợ" (mom bought rambutan at the market) you can guess it is a fruit. So instead of one dimension per word, we look for a short vector per word (usually 100 to 300 dimensions) such that words with similar contexts get nearby vectors: a **word embedding**.

### 2. word2vec: skip-gram and CBOW

word2vec (Mikolov et al., 2013) slides a window over the text. In "mẹ mua phở ở chợ" (mom buys pho at the market), the center word "phở" has the context words "mẹ", "mua", "ở", "chợ" within ±2.

- **Skip-gram:** given the center word, predict each context word ("phở" → "chợ"). Slower, better for rare words.
- **CBOW:** given the average of the context words, predict the center word. Faster.

Each word has a vector \(\mathbf{v}_w\) as a center word and \(\mathbf{u}_c\) as a context word. A softmax over the whole vocabulary at every step is too expensive. **Negative sampling** turns the task into binary classification: for a real pair \((w, c)\), draw \(K\) random words \(n_1, \dots, n_K\) as fake contexts and maximize:

$$
\log \sigma\left(\mathbf{u}_c^\top \mathbf{v}_w\right) + \sum_{k=1}^{K} \log \sigma\left(-\mathbf{u}_{n_k}^\top \mathbf{v}_w\right)
$$

The first term pulls the real pair together, the sum pushes the fake pairs apart. \(K\) is about 5 to 20 for small data and 2 to 5 for large data; negatives are drawn by word frequency raised to the power 3/4. Each step updates only \(K + 1\) vectors, and the loss is the familiar binary cross-entropy.

*See also:* sigmoid, cross-entropy and gradient descent, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

### 3. Try it: a toy embedding in numpy

Real word2vec needs hundreds of millions of words. To see the idea in a few milliseconds, I count co-occurrences, convert them to **PPMI** and compress with SVD. Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorizes a shifted PMI matrix, so the two approaches are close relatives. PMI measures how much more often two words occur together than chance; PPMI keeps the positive part:

$$
\text{PMI}(w, c) = \log \frac{P(w, c)}{P(w)\, P(c)}
$$

The corpus is 300 template sentences about animals (chó dog, mèo cat, gà chicken), food (cơm rice, phở pho, bánh_mì bread) and vehicles (xe_máy motorbike, ô_tô car, xe_đạp bicycle). Some contexts overlap: animals and food both appear "trong bếp" (in the kitchen), animals and vehicles both "chạy" (run).

```
import numpy as np

rng = np.random.default_rng(0)
groups = {
    "animal": ["chó", "mèo", "gà"],
    "food": ["cơm", "phở", "bánh_mì"],
    "vehicle": ["xe_máy", "ô_tô", "xe_đạp"],
}
templates = {
    "animal": ["nhà tôi nuôi một con {}", "con {} chạy ngoài sân",
               "con {} ngủ trong bếp", "cho con {} ăn"],
    "food": ["tôi ăn {} buổi sáng", "mẹ mua {} ở chợ",
             "{} này rất ngon", "tôi ăn {} trong bếp"],
    "vehicle": ["tôi đi {} đi làm", "anh ấy sửa {} ở tiệm",
                "{} này chạy rất nhanh", "gửi {} ở bãi"],
}
corpus = []
for _ in range(300):                   # 300 template sentences
    g = rng.choice(list(groups))
    corpus.append(rng.choice(templates[g]).format(rng.choice(groups[g])).split())

vocab = sorted({w for s in corpus for w in s})
idx = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for s in corpus:                       # count co-occurrences, window ±2
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                C[idx[w], idx[s[j]]] += 1

P = C / C.sum()
pw = P.sum(axis=1, keepdims=True)
pc = P.sum(axis=0, keepdims=True)
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(P / (pw * pc)), 0)   # PPMI

U, S, Vt = np.linalg.svd(ppmi)
k = 8
E = U[:, :k] * np.sqrt(S[:k])          # each word: an 8-dimensional vector
En = E / np.linalg.norm(E, axis=1, keepdims=True)

def neighbors(word, n=3):
    sims = En @ En[idx[word]]
    order = [i for i in np.argsort(-sims) if i != idx[word]]
    return [(vocab[i], round(float(sims[i]), 2)) for i in order[:n]]

print(len(vocab), "words,", len(corpus), "sentences")
for w in ["chó", "phở", "xe_máy", "ăn"]:
    print(w, neighbors(w))
```

```
40 words, 300 sentences
chó [('gà', 0.98), ('mèo', 0.98), ('nuôi', 0.84)]
phở [('cơm', 1.0), ('bánh_mì', 0.98), ('buổi', 0.69)]
xe_máy [('ô_tô', 1.0), ('xe_đạp', 0.97), ('ở', 0.82)]
ăn [('sáng', 0.89), ('mẹ', 0.89), ('mua', 0.86)]
```

Nobody told the algorithm that dogs and cats are animals. It only saw that the two words keep appearing next to the same words ("nuôi" raise, "con" the animal classifier, "sân" yard).

![2D map of the toy word vectors: animals, food and vehicles form three clusters](assets/img/posts/nlp-embedding-bert/toy-embedding-map.svg "Figure 3. First two dimensions of the PPMI + SVD embedding on 300 template sentences. The three groups separate cleanly; context words such as eat and run sit between the groups they appear with")

Do not expect this from real text. Template data gives much cleaner clusters than real text, and cosines near 1.0 come from overly regular data. The third neighbor is already a function word ("buổi" part of day, "ở" at), and changing the seed or \(k\) changes the order. Real text needs millions of sentences.

### 4. Vector arithmetic

The most famous word2vec result: relations become **directions** in the space.

$$
\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} + \mathbf{v}_{\text{woman}} \approx \mathbf{v}_{\text{queen}}
$$

Likewise "Hanoi − Vietnam + Japan ≈ Tokyo". But treat this as an illustration, not a law. When searching for the nearest word, implementations usually **exclude the three input words**; otherwise the answer is often "king" itself. Only a few relation types (gender, capitals, verb tense) work well. And embeddings carry the **biases** of their text, such as linking jobs to gender, so check before using them in hiring or scoring.

### 5. GloVe and fastText

**GloVe** (2014) learns vectors whose dot product approximates the log of how often two words co-occur over the whole corpus; in practice it performs on par with word2vec. **fastText** (2016) represents each word as the sum of its **character n-gram** vectors: "where" becomes "<wh", "whe", "her", "ere", "re>" plus the word itself. So a word never seen in training still gets a vector, built from learned pieces. This suits morphologically rich languages such as Turkish. Vietnamese words do not inflect, but fastText still helps with misspelled or unaccented text and new compounds.

---

## IV. One word, many meanings: contextual embeddings

The word embeddings in the previous section are all static: each word gets exactly one vector, whatever the sentence says:

- "Cầu thủ **đá** quả bóng vào lưới." (The player kicks the ball into the net: kick)
- "Con đường này lát **đá**." (This road is paved with stone: stone)
- "Cho thêm **đá** vào ly trà." (Add more ice to the tea: ice)

The vector for "đá" is learned from all these sentences, so it ends up as an average of three senses, floating in between and representing none of them well. "Bàn" is the same: "cái bàn gỗ" (a wooden table), "bàn kế hoạch" (discuss a plan), "ghi bàn" (score a goal).

![Static embeddings give the word đá one vector between three senses; contextual embeddings give each sentence a vector near the right sense](assets/img/posts/nlp-embedding-bert/static-vs-contextual.svg "Figure 4. Schematic, not computed. Left: one vector for every sense of đá. Right: the vector changes with the sentence")

The fix: **read the whole sentence, then build a vector for each word**. These are **contextual embeddings**. **ELMo** (2018) trains two LSTM language models, one reading left to right and one right to left, and uses a weighted combination of their hidden states as the word's vector. Hidden states depend on the surrounding words, so "đá bóng" and "trà đá" give two different vectors.

*See also:* LSTMs, bidirectional networks and why RNNs struggle with long sequences, in [RNNs and LSTMs: when order matters](#post-rnn-lstm)

The weakness lies in the LSTM: it reads sequentially, so it is slow, and the two directions are trained separately and only then concatenated, so no layer truly sees both sides at once. The Transformer removes both problems.

---

## V. BERT: an encoder that reads both ways

### 1. An encoder-only Transformer

**BERT** (Google, 2018) is a stack of **Transformer encoders** with no decoder. Self-attention lets each token look at every other token, left and right, in every layer. The output is one vector per token that has mixed in information from the whole sentence.

*See also:* self-attention by hand, multi-head attention and the encoder layer, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

### 2. Input: WordPiece, special tokens and three embeddings

**WordPiece.** A subword vocabulary of about 30,000 pieces. Rare words are split, and pieces that do not start a word get a `##` prefix: "reheated" might become `re`, `##heat`, `##ed`. WordPiece is a cousin of BPE; it merges the pair that most increases the likelihood of the data rather than the most frequent pair. Thanks to subwords, BERT almost never meets an unknown word, only words cut into more pieces.

**Special tokens.** `[CLS]` comes first, and its output vector represents the whole sequence for classification. `[SEP]` separates two segments. `[MASK]` is used in pre-training, `[PAD]` for padding.

**Three embeddings added together** at position \(i\):

$$
\mathbf{e}_i = \mathbf{E}^{\text{tok}}_{x_i} + \mathbf{E}^{\text{seg}}_{s_i} + \mathbf{E}^{\text{pos}}_{i}
$$

The token embedding is looked up by the piece's id. The segment embedding has only two vectors, A for the first segment and B for the second. The position embedding is a **learned** vector for each position 0 to 511, unlike the sine/cosine functions of the original Transformer, so BERT cannot read more than 512 tokens.

![BERT input as the sum of token, segment and position embeddings, with the masked-token objective](assets/img/posts/nlp-embedding-bert/bert-input-mlm.svg "Figure 5. BERT input for a sentence pair, and the two pre-training heads: MLM predicts the masked token, NSP uses the [CLS] vector")

### 3. Masked language modeling

If a model that sees both directions were trained to predict the next word like GPT, it would simply see the answer. BERT turns the task into **fill in the blank**: hide some tokens at random and predict them from the context on both sides. This is **masked language modeling** (MLM). With \(M\) the set of selected positions and \(\tilde{x}\) the masked sequence:

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{\lvert M \rvert} \sum_{i \in M} \log p_\theta\left(x_i \mid \tilde{x}\right)
$$

Select **15% of tokens**; of those, **80%** are replaced by `[MASK]`, **10%** by a random token, and **10%** stay unchanged. Why not mask them all? During fine-tuning and real use, `[MASK]` never appears. Random and unchanged tokens force the model to build good representations for **every** token, because it cannot tell which one is being asked about. The numpy code implements the rule and counts over 128,000 positions:

```
import numpy as np

CLS, SEP, MASK, PAD = 0, 1, 2, 3       # ids of the special tokens
V = 30000                              # vocabulary size

def mask_tokens(ids, rng, p=0.15):
    ids = ids.copy()
    labels = np.full_like(ids, -100)   # -100: position not counted in the loss
    special = np.isin(ids, [CLS, SEP, PAD])
    chosen = ~special & (rng.random(ids.shape) < p)
    labels[chosen] = ids[chosen]       # the model must recover the original token
    r = rng.random(ids.shape)
    ids[chosen & (r < 0.8)] = MASK                       # 80%: [MASK]
    swap = chosen & (r >= 0.8) & (r < 0.9)               # 10%: random token
    ids[swap] = rng.integers(4, V, swap.sum())
    return ids, labels                                   # remaining 10%: unchanged

rng = np.random.default_rng(1)
batch = rng.integers(4, V, size=(1000, 128))
batch[:, 0], batch[:, -1] = CLS, SEP
masked, labels = mask_tokens(batch, rng)

chosen = labels != -100
print(f"share selected:   {chosen.mean():.3f}")
print(f"  -> [MASK]:      {(masked[chosen] == MASK).mean():.3f}")
print(f"  unchanged:      {(masked[chosen] == batch[chosen]).mean():.3f}")
print(f"  random token:   {((masked[chosen] != MASK) & (masked[chosen] != batch[chosen])).mean():.3f}")
```

```
share selected:   0.146
  -> [MASK]:      0.797
  unchanged:      0.104
  random token:   0.098
```

The selected share is 0.146 because `[CLS]` and `[SEP]` are never selected: \(0.15 \times 126 / 128 \approx 0.148\), and the rest is random noise. -100 is the "ignore this position" convention of PyTorch's cross-entropy. The price of MLM: each sentence gives a learning signal at only 15% of positions, while a GPT-style model learns at every position.

### 4. Next sentence prediction, and why it was dropped

The original BERT also had **next sentence prediction** (NSP): for a pair of segments A and B, half the time B is the sentence that follows A, the other half a random sentence from another document; the `[CLS]` vector predicts "IsNext" or "NotNext". RoBERTa (2019) dropped NSP, trained on longer contiguous text, and matched or beat BERT. The usual explanation is that NSP is too easy: a random sentence usually differs in **topic**, so the model only has to spot a topic change, not understand coherence.

### 5. Sizes and models for Vietnamese

| Model | Layers | Hidden size | Heads | Parameters |
| --- | --- | --- | --- | --- |
| BERT-base | 12 | 768 | 12 | ~110 million |
| BERT-large | 24 | 1024 | 16 | ~340 million |

The original BERT was pre-trained on English Wikipedia and BooksCorpus, more than 3 billion words. For Vietnamese:

- **PhoBERT** (VinAI, 2020): a RoBERTa architecture pre-trained on about 20GB of **word-segmented** Vietnamese text. Its input must therefore be word-segmented too (for example with VnCoreNLP's RDRSegmenter). Feed it raw sentences and it still runs, with no error, just worse. Maximum 256 tokens.
- **Multilingual BERT**: one BERT for more than 100 languages with a shared vocabulary, so the Vietnamese share is small and sentences are cut into more pieces.
- **XLM-RoBERTa**: 100 languages, more than 2 TB of web text, a SentencePiece tokenizer with 250,000 pieces, and raw text without word segmentation. Usually a strong multilingual baseline.

---

## VI. Fine-tuning BERT

Pre-training costs thousands of GPU hours but happens once. Fine-tuning adds a small "head" and trains the **whole** network for a few epochs on labeled data; a few thousand examples are often enough.

### 1. Sentence classification on [CLS]

Three-class sentiment classification: take the `[CLS]` vector from the last layer and pass it through a linear layer and a softmax:

$$
p(y \mid x) = \text{softmax}\left(W \mathbf{h}_{\text{[CLS]}} + \mathbf{b}\right)
$$

With BERT-base, \(W\) is \(3 \times 768\): fewer than 2,500 parameters added to 110 million. The loss is cross-entropy.

### 2. Token labeling: NER with BIO tags

Named entity recognition (NER) labels **every token**. With **BIO** tags, `B-` marks the first token of an entity, `I-` the following tokens of the same entity, and `O` tokens outside any entity:

```
Anh  Trần   Minh   Khoa   chuyển  từ  Đà     Nẵng   ra  Hà     Nội
O    B-PER  I-PER  I-PER  O       O   B-LOC  I-LOC  O   B-LOC  I-LOC
```

(Mr. Tran Minh Khoa moved from Da Nang to Hanoi.) `B-` lets two adjacent entities stay separate. The model only needs one linear layer on the vector of **each** token. When a word is split into several pieces, the label usually goes on the first piece and the others get -100. Extractive question answering is token labeling too: score each token as the start and as the end of the answer span.

### 3. Sentence-pair tasks

Natural language inference, duplicate question detection, similarity scoring: build `[CLS] A [SEP] B [SEP]` and classify on `[CLS]`. Attention runs across both sentences in every layer, so they are compared word by word. This is a **cross-encoder**: accurate, but every pair needs its own pass through the network.

### 4. Typical hyperparameters

| Hyperparameter | Typical value |
| --- | --- |
| Learning rate | 2e-5 to 5e-5 (AdamW) |
| Batch size | 16 or 32 |
| Epochs | 2 to 4 |
| Warmup | about 10% of steps, then linear decay |
| Weight decay | 0.01 |
| Max length | 128 to 256 tokens (at most 512) |

The learning rate is small because we only want to adjust what was learned; around 1e-3 often wrecks the model within a few hundred steps. With small data, results are sensitive to the seed: run 3 to 5 seeds and report the mean.

*See also:* AdamW, warmup and learning rate schedules, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)

The block below is an **illustration** with Hugging Face Transformers (not run here, since the library is not installed on this machine) that fine-tunes PhoBERT for three-class classification:

```
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

name = "vinai/phobert-base"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)

# PhoBERT needs word-segmented text, e.g. "Sản_phẩm dùng rất tốt"
train = Dataset.from_dict({"text": train_texts, "label": train_labels})
train = train.map(lambda b: tok(b["text"], truncation=True, max_length=128),
                  batched=True)

args = TrainingArguments(output_dir="phobert-sentiment", learning_rate=2e-5,
                         per_device_train_batch_size=32, num_train_epochs=3,
                         warmup_ratio=0.1, weight_decay=0.01, seed=42)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  data_collator=DataCollatorWithPadding(tok))
trainer.train()
```

`AutoModelForSequenceClassification` attaches the classification head to the first token (PhoBERT's `<s>` plays the role of `[CLS]`); `DataCollatorWithPadding` pads each batch to its longest sentence.

### 5. Sentence embeddings and dense retrieval

Finding the closest sentence among 1 million documents with a cross-encoder means running the network 1 million times per query. Instead, a **bi-encoder** encodes each document into **one vector** in advance; at query time you encode the query and look up the nearest vectors by cosine.

The sentence vector is usually built by **mean pooling**: average the vectors of the real tokens and **skip the padding**:

```
import numpy as np

rng = np.random.default_rng(7)
H = rng.normal(size=(2, 6, 4))         # 2 sentences, 6 positions, 4-dim hidden vectors
mask = np.array([[1, 1, 1, 1, 1, 1],   # sentence 1 has 6 tokens
                 [1, 1, 1, 0, 0, 0]])  # sentence 2 has 3 tokens and 3 padding slots

naive = H.mean(axis=1)                                   # wrong: includes padding
m = mask[:, :, None]
pooled = (H * m).sum(axis=1) / m.sum(axis=1)             # right: real tokens only

np.set_printoptions(precision=2, suppress=True)
print("sentence 2, mean incl. padding:", naive[1])
print("sentence 2, masked mean:       ", pooled[1])
```

```
sentence 2, mean incl. padding: [ 0.09 -0.25 -0.66 -0.29]
sentence 2, masked mean:        [-0.29 -0.29 -1.   -0.61]
```

Forget the mask, and a sentence's vector changes depending on whether it shares a batch with long or short sentences. But BERT pre-trained with MLM is **not** taught to make cosine reflect meaning: using the raw `[CLS]` or mean pooling of the original BERT for search often works poorly, sometimes worse than averaged GloVe vectors. **Sentence-BERT** (2019) fine-tunes BERT in a siamese setup (one network encodes both sentences) on labeled sentence pairs so that cosine becomes meaningful. E5, BGE and GTE continue this line with contrastive learning on hundreds of millions of pairs: that is the "dense" in dense retrieval.

*See also:* dense retrieval, vector search, hybrid search and reranking, in [LLMs, RAG and how to evaluate RAG](#post-danh-gia-llm)

### 6. BERT or GPT?

| Criterion | BERT (encoder-only) | GPT (decoder-only) |
| --- | --- | --- |
| Attention | Both directions | Left side only |
| Pre-training | Predict masked tokens | Predict the next token |
| Strong at | Classification, NER, embeddings | Text generation, dialogue |
| Size | 100 to 400 million parameters | Billions of parameters |

A large LLM can classify reviews with a prompt alone. But when the task is narrow, you have a few thousand labeled examples and must process millions of documents a day, a fine-tuned BERT-sized encoder is much cheaper, faster, runs on a CPU, and is often just as accurate or better. Choose GPT when the output is free text or when you have no labels.

*See also:* fine-tuning generative models, LoRA and when to choose RAG, in [Fine-tuning LLMs: turning a general language model into a domain specialist](#post-fine-tuning-llm)

---

## VII. Evaluating NLP tasks

After fine-tuning, you need to know how good the model is. On text data, accuracy often gives a nice-looking number that says little.

**Classification.** If 85% of reviews are positive, a model that always says "positive" reaches 85% accuracy and is useless. Also report **macro-F1** (F1 per class, then a plain average) so rare classes count as much as common ones, together with a confusion matrix.

**NER.** Most tokens are labeled `O`, so token accuracy is always high. The standard is **entity-level F1**: an entity counts as correct only when **both its boundaries and its type** match. Suppose the model tags "Khoa" as `O`:

```
gold:       O  B-PER  I-PER  I-PER  O  O  B-LOC  I-LOC  O  B-LOC  I-LOC
predicted:  O  B-PER  I-PER  O      O  O  B-LOC  I-LOC  O  B-LOC  I-LOC
```

By token: 10 of 11 correct, accuracy 0.909. By entity: 3 gold entities, 3 predicted, and "Trần Minh" has the wrong boundary so it does not count; precision = recall = 2/3, F1 = 0.667. Only the second number reflects that the person's name was cut short. The seqeval library computes it this way.

**Retrieval.** Recall@k, MRR and nDCG on a labeled query set, as in the RAG post.

*See also:* precision, recall, macro/micro F1 and how to split data, in [Methods for evaluating machine learning models](#post-phuong-phap-danh-gia)

---

## VIII. Common mistakes and interview questions

### 1. Four common mistakes

**1. Skipping Unicode normalization.** Data scraped from many sources mixes NFC and NFD. The vocabulary doubles and the model gets worse without any error message. Normalize to NFC as soon as you read the data, both in training and in production.

**2. A tokenizer that does not match the model.** Using another model's tokenizer, or forgetting word segmentation for PhoBERT. Always load the tokenizer and the model from the same checkpoint, and print a few tokenized sentences before training.

**3. Leaking into the test set.** Fitting TF-IDF or the vocabulary on all data before splitting; or near-duplicates (reposts, template comments) landing in both train and test.

**4. Silently truncating long texts.** `truncation=True` quietly drops everything past 512 tokens (256 for PhoBERT). If the key information is at the end, split into chunks and combine the results, or keep both the head and the tail.

### 2. Interview questions

**How does TF-IDF differ from BM25?** Hint: BM25 saturates TF and normalizes by document length (parameters \(k_1\), \(b\)).

**Why does word2vec need negative sampling?** Hint: a softmax over the whole vocabulary is too expensive; it becomes \(K + 1\) binary classification problems.

**Why does BERT use the 80-10-10 rule?** Hint: `[MASK]` never appears during fine-tuning; the model must represent every token well.

**Why did RoBERTa drop NSP?** Hint: NSP is so easy that spotting a topic change is enough; removing it does not hurt results.

**How do you get a sentence embedding from BERT?** Hint: mean pooling with the mask; better, a Sentence-BERT-style model. A bi-encoder retrieves the top 100, a cross-encoder reranks them.

---

## IX. Summary

- The NLP pipeline is normalize, tokenize, represent, model. Vietnamese also needs word segmentation and Unicode normalization.
- One-hot, bag-of-words and TF-IDF are simple and make strong baselines, but carry no semantics.
- Word embeddings rest on the distributional hypothesis. word2vec, GloVe and fastText learn dense vectors; the PPMI + SVD example shows three word groups clustering on their own.
- Static embeddings mix the senses of "đá"; contextual embeddings (ELMo, BERT) do not.
- BERT is a bidirectional encoder whose input is the sum of token, segment and position embeddings, pre-trained with MLM (15%, 80-10-10). For Vietnamese there are PhoBERT (needs word segmentation), mBERT and XLM-R.
- Fine-tuning adds a classification head on `[CLS]` or a tagging head on each token, with a learning rate of 2e-5 to 5e-5 for 2 to 4 epochs.

*See also:* the encoder and decoder from the inside, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)
