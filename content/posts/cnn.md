---
category: "dl"
date: { "vi": "30/11/2026", "en": "Nov 30, 2026" }
title: { "vi": "CNN: dạy máy tính nhìn ảnh", "en": "CNNs: teaching computers to see" }
description: { "vi": "Vì sao MLP nhìn ảnh kém, phép tích chập tính tay, padding, stride, receptive field, pooling, cách ghép một CNN và đếm tham số, các kiến trúc nổi tiếng, transfer learning, Grad-CAM và code numpy tự viết.", "en": "Why MLPs struggle with images, convolution by hand, padding, stride, receptive fields, pooling, building a CNN and counting its parameters, famous architectures, transfer learning, Grad-CAM and a from-scratch numpy implementation." }
tags: { "vi": ["Học sâu", "CNN", "Thị giác máy tính", "Transfer learning"], "en": ["Deep learning", "CNN", "Computer vision", "Transfer learning"] }
views: 2
---

## Tổng quan

Với máy tính, ảnh màu 128 × 128 chỉ là 128 × 128 × 3 = 49.152 con số. Làm sao một mô hình nhìn khối số đó mà nói được "đây là con mèo"? Mạng nơ-ron tích chập (Convolutional Neural Network, CNN) là câu trả lời đã thống trị thị giác máy tính hơn mười năm.

Bài này đi từ lý do MLP nhìn ảnh kém, qua phép tích chập tính tay, padding, stride, pooling, đến một CNN hoàn chỉnh với số tham số từng lớp, rồi các kiến trúc nổi tiếng, transfer learning, Grad-CAM và code numpy tự viết. Mọi con số đều do mình tự tính lại.

*Xem thêm:* softmax, cross-entropy, chain rule và Adam, trong bài [Nền tảng toán cho Học Sâu](#post-toan-hoc-hoc-sau)

---

## I. Vì sao MLP nhìn ảnh kém

Cách đơn giản nhất là duỗi phẳng (flatten) ảnh thành vector rồi đưa vào MLP. Cách này chạy được nhưng gặp ba vấn đề.

### 1. Quá nhiều tham số

Ảnh màu 128 × 128 duỗi phẳng thành 49.152 số. Một lớp ẩn 512 nơ-ron cần:

$$
49152 \times 512 + 512 = 25\,166\,336
$$

Hơn 25 triệu tham số chỉ cho một lớp, khoảng 100 MB ở dạng float32. Nhiều tham số mà ít dữ liệu thì rất dễ học vẹt.

### 2. Mất cấu trúc không gian

Duỗi một kênh 128 × 128 theo hàng thì hai điểm ảnh sát nhau theo chiều dọc bị đẩy xa nhau 128 vị trí. Xáo trộn điểm ảnh theo một hoán vị cố định, MLP vẫn học tốt như cũ: với nó, thứ tự đầu vào không mang nghĩa gì. Thế nhưng thông tin của ảnh lại nằm chính ở quan hệ giữa các điểm lân cận: cạnh, góc, vệt màu.

### 3. Không bền khi dịch ảnh

MLP nhận ra chiếc lá ở góc trên bên trái bằng những trọng số gắn với đúng các điểm ảnh ở đó. Chiếc lá nằm ở góc dưới bên phải thì một nhóm trọng số khác phải học lại từ đầu.

### 4. Hai ý tưởng của CNN

- **Kết nối cục bộ:** mỗi nơ-ron chỉ nhìn một ô nhỏ, ví dụ 3 × 3 điểm ảnh.
- **Chia sẻ trọng số:** cùng một bộ trọng số nhỏ được trượt qua mọi vị trí. Biết dò cạnh ngang ở một chỗ thì dò được ở mọi chỗ.

Hai ý tưởng này trả lời đúng ba vấn đề ở trên: ít tham số hơn hàng nghìn lần, giữ được cấu trúc không gian và nhận ra cùng một mẫu ở bất kỳ đâu.

*Xem thêm:* MLP, hàm kích hoạt và lan truyền ngược, trong bài [Từ hồi quy đến mạng nơ-ron nhiều lớp](#post-hoi-quy-den-mlp)

---

## II. Phép tích chập

Cả hai ý tưởng trên nằm gọn trong một phép toán: tích chập.

### 1. Định nghĩa

Phép tích chập trượt một ma trận nhỏ gọi là **bộ lọc** (filter, kernel) qua từng vị trí của ảnh, nhân từng cặp số giữa bộ lọc và vùng ảnh bên dưới rồi cộng lại. Với bộ lọc \(K\) cỡ \(k \times k\):

$$
O[i, j] = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I[i+u,\ j+v] \cdot K[u, v] + b
$$

Ma trận \(O\) gọi là **bản đồ đặc trưng** (feature map). Phép tích chập "chuẩn" trong toán học lật bộ lọc trước khi trượt; công thức trên không lật nên đúng tên là **tương quan chéo** (cross-correlation). Vì bộ lọc do mạng tự học, nó chỉ việc học ra bản đã lật sẵn, nên khác biệt này không quan trọng. PyTorch và TensorFlow đều cài cross-correlation nhưng vẫn gọi là convolution.

### 2. Tính tay một ví dụ

Ảnh xám 6 × 6: nửa trên tối (giá trị 1), nửa dưới từ cột 2 trở đi sáng (giá trị 5), tạo một cạnh ngang giữa hàng 2 và 3. Bộ lọc là Sobel theo chiều dọc:

$$
K = \begin{pmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{pmatrix}
$$

Hàng trên âm, hàng dưới dương: bộ lọc cho số dương lớn khi phía dưới sáng hơn phía trên, tức là nó dò **cạnh ngang**.

![Phép tích chập 3×3 trượt trên ảnh 6×6](assets/img/posts/cnn/convolution.svg "Hình 1. Bộ lọc 3×3 trượt trên ảnh 6×6 cho ra bản đồ đặc trưng 4×4. Ô xanh đậm là kết quả của cửa sổ đang tô màu.")

Cửa sổ bắt đầu ở hàng 1, cột 2 gồm hai hàng số 1 và một hàng số 5:

$$
O[1,2] = (-1 - 2 - 1)\cdot 1 + 0 + (1 + 2 + 1)\cdot 5 = -4 + 20 = 16
$$

Làm tương tự cho cả 16 vị trí:

| Hàng của O | Cột 0 | Cột 1 | Cột 2 | Cột 3 |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | 12 | 16 | 16 |
| 2 | 4 | 12 | 16 | 16 |
| 3 | 0 | 0 | 0 | 0 |

Vùng đồng màu cho 0. Cửa sổ vắt qua cạnh thì sáng lên, mạnh nhất (16) nơi cạnh chạy hết chiều rộng cửa sổ, yếu hơn (4, 12) nơi cửa sổ chỉ chạm một phần vùng sáng. Ảnh 6 × 6 cho ra 4 × 4 vì bộ lọc 3 × 3 chỉ đặt được ở 4 vị trí mỗi chiều.

### 3. Bộ lọc được học, và được dùng chung

Ở CNN, chín con số trong bộ lọc là **trọng số**, khởi tạo ngẫu nhiên rồi học bằng backpropagation; gradient của mỗi trọng số là tổng đóng góp của nó ở mọi vị trí. Sau khi huấn luyện trên ảnh tự nhiên, lớp đầu gần như luôn tự học ra các máy dò cạnh nhiều hướng và các đốm màu, giống Sobel mà không ai phải thiết kế.

Cả bản đồ 4 × 4 ở trên chỉ dùng 9 trọng số và 1 bias, trong khi một lớp kết nối đầy đủ từ 36 điểm ảnh sang 16 đầu ra cần 576 trọng số. Vì vậy số tham số của lớp tích chập không phụ thuộc vào cỡ ảnh.

---

## III. Ảnh màu và nhiều bộ lọc

Ví dụ ở phần II dùng ảnh xám, chỉ có một kênh. Ảnh màu có 3 kênh, nên một bộ lọc 3 × 3 cho ảnh màu thực chất là khối 3 × 3 × 3 = 27 trọng số. Tại mỗi vị trí, cộng cả 27 tích và bias ra **một** số: một bộ lọc vẫn chỉ tạo một bản đồ đặc trưng. Một lớp có 32 bộ lọc thì cho 32 bản đồ, xếp chồng thành 32 **kênh ra**, và lớp sau coi đó là "ảnh" 32 kênh. Trong PyTorch, một batch ảnh có dạng \((N, C, H, W)\).

Với \(C_{in}\) kênh vào và \(C_{out}\) bộ lọc cỡ \(k \times k\):

$$
\text{params} = C_{out} \cdot (k \cdot k \cdot C_{in} + 1)
$$

| Lớp | Công thức | Số tham số |
| --- | --- | --- |
| Ảnh RGB, 32 bộ lọc 5 × 5 | 32 × (5 · 5 · 3 + 1) | 2.432 |
| 32 kênh vào, 64 bộ lọc 3 × 3 | 64 × (3 · 3 · 32 + 1) | 18.496 |
| 256 kênh vào, 64 bộ lọc 1 × 1 | 64 × (1 · 1 · 256 + 1) | 16.448 |

So với 25 triệu tham số ở phần I, lớp tích chập đầu tiên chỉ cần 2.432. Dòng cuối là **tích chập 1 × 1**: không nhìn điểm lân cận nào mà trộn thông tin giữa các kênh tại từng điểm ảnh, thường dùng để giảm số kênh trước một lớp 3 × 3 tốn kém (Inception, ResNet).

---

## IV. Padding, stride và receptive field

### 1. Padding, stride và kích thước đầu ra

Ví dụ ở phần II cũng cho thấy ảnh bị thu nhỏ sau tích chập: mỗi lớp 3 × 3 không đệm làm ảnh mất 2 điểm mỗi chiều, và điểm ở viền ít được nhìn hơn điểm ở giữa.

- **Padding** \(P\): thêm viền số 0. Với bộ lọc lẻ \(k\), stride 1, chọn \(P = (k-1)/2\) thì giữ nguyên kích thước ("same" padding).
- **Stride** \(S\): bước nhảy của bộ lọc. \(S = 2\) làm đầu ra nhỏ đi khoảng một nửa mỗi chiều.

$$
O = \left\lfloor \frac{W - k + 2P}{S} \right\rfloor + 1
$$

![Padding và stride thay đổi kích thước đầu ra](assets/img/posts/cnn/padding-stride.svg "Hình 2. Cùng ảnh 5×5 và bộ lọc 3×3: không padding cho 3×3, padding 1 giữ nguyên 5×5, thêm stride 2 cho 3×3.")

| Ảnh W | Bộ lọc k | Padding P | Stride S | Đầu ra O |
| --- | --- | --- | --- | --- |
| 5 | 3 | 0 | 1 | (5 − 3 + 0)/1 + 1 = 3 |
| 5 | 3 | 1 | 1 | (5 − 3 + 2)/1 + 1 = 5 |
| 5 | 3 | 1 | 2 | (5 − 3 + 2)/2 + 1 = 3 |
| 128 | 5 | 2 | 1 | (128 − 5 + 4)/1 + 1 = 128 |
| 128 | 3 | 1 | 2 | ⌊127/2⌋ + 1 = 64 |
| 8 | 3 | 0 | 2 | ⌊5/2⌋ + 1 = 3 |

Dấu làm tròn xuống nghĩa là phần dư ở mép bị bỏ: ở dòng cuối, bộ lọc đặt ở cột 0, 2, 4, bước tiếp theo vượt khỏi ảnh nên cột 7 không được dùng. Mẹo: tự tính công thức này cho từng lớp trước khi viết code; phần lớn lỗi "shape mismatch" đến từ đây.

### 2. Receptive field tăng theo độ sâu

**Receptive field** (vùng nhìn) là vùng ảnh gốc có thể ảnh hưởng tới một nơ-ron. Lớp 3 × 3 đầu tiên nhìn 3 × 3 điểm ảnh; lớp 3 × 3 thứ hai nhìn 3 × 3 nơ-ron của lớp đầu, tức gián tiếp 5 × 5 điểm ảnh. Công thức theo từng lớp:

$$
r_l = r_{l-1} + (k_l - 1)\cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot S_l
$$

với \(r_0 = j_0 = 1\); \(j\) là khoảng cách (theo điểm ảnh gốc) giữa hai nơ-ron kề nhau, gấp đôi sau mỗi stride 2. Áp dụng cho CNN ở phần VI:

| Lớp | k | S | j sau lớp | Receptive field |
| --- | --- | --- | --- | --- |
| conv 3 × 3 (1) | 3 | 1 | 1 | 1 + 2·1 = 3 |
| conv 3 × 3 (2) | 3 | 1 | 1 | 3 + 2·1 = 5 |
| max pool 2 × 2 | 2 | 2 | 2 | 5 + 1·1 = 6 |
| conv 3 × 3 (3) | 3 | 1 | 2 | 6 + 2·2 = 10 |
| conv 3 × 3 (4) | 3 | 1 | 2 | 10 + 2·2 = 14 |
| max pool 2 × 2 | 2 | 2 | 4 | 14 + 1·2 = 16 |
| conv 3 × 3 (5) | 3 | 1 | 4 | 16 + 2·4 = 24 |
| max pool 2 × 2 | 2 | 2 | 8 | 24 + 1·4 = 28 |

![Receptive field tăng qua các lớp](assets/img/posts/cnn/receptive-field.svg "Hình 3. Lát cắt một hàng điểm ảnh: sau conv → conv → pool → conv, một nơ-ron phụ thuộc vào 10 điểm ảnh mỗi chiều.")

Cuối mạng, mỗi nơ-ron nhìn vùng 28 × 28 trên ảnh 32 × 32. Đó là cách CNN đi từ cạnh, qua họa tiết, đến bộ phận và cả vật thể. Lưu ý đây là vùng **có thể** ảnh hưởng; thực tế điểm ở giữa vùng ảnh hưởng mạnh hơn nhiều so với điểm ở rìa.

**2.1. Vì sao hay chồng nhiều lớp 3 × 3**

Hai lớp 3 × 3 nhìn bằng một lớp 5 × 5. Với \(C\) kênh vào và ra, hai lớp 3 × 3 cần \(18C^2\) trọng số, một lớp 5 × 5 cần \(25C^2\). Với \(C = 64\): 73.728 so với 102.400, ít hơn 28%, lại có thêm một ReLU ở giữa. Đây là ý tưởng cốt lõi của VGG.

---

## V. Đẳng biến, pooling và bất biến gần đúng

Quay lại vấn đề thứ ba ở phần I: mô hình có còn nhận ra vật thể khi nó bị dịch đi không? Với CNN, câu trả lời là "có, nhưng chỉ gần đúng".

### 1. Đẳng biến khi dịch ảnh

Vì cùng một bộ lọc dùng ở mọi vị trí, dịch ảnh sang phải 2 điểm thì bản đồ đặc trưng cũng dịch sang phải 2 điểm. Với \(T\) là phép dịch và \(f\) là lớp tích chập:

$$
f(T(x)) = T(f(x))
$$

Đó là **đẳng biến** (equivariance), đúng chính xác ở phần giữa ảnh, hơi lệch ở mép do padding. Nhưng để phân loại, ta cần **bất biến** (invariance): mèo ở đâu thì đầu ra vẫn là "mèo". Pooling giúp đi một phần quãng đường đó.

### 2. Pooling

Pooling chia bản đồ thành các ô nhỏ, thường 2 × 2 với stride 2, rồi gộp mỗi ô thành một số. **Max pooling** giữ số lớn nhất ("vùng này có đặc trưng X không"); **average pooling** lấy trung bình ("X nhiều hay ít").

![Max pooling và average pooling 2×2](assets/img/posts/cnn/pooling.svg "Hình 4. Bản đồ 4×4 chia thành bốn ô 2×2. Max pooling giữ 8, 6, 7, 9; average pooling cho 3,25; 3; 4; 3,75.")

Ô trên trái gồm (3, 0, 2, 8): max là 8, trung bình là 3,25. Pooling **không có tham số**, áp dụng riêng từng kênh, và dùng đúng công thức kích thước ở phần IV với \(k = 2, S = 2, P = 0\).

### 3. Vì sao chỉ là bất biến gần đúng

Nếu đối tượng dịch một điểm mà giá trị lớn nhất vẫn nằm trong cùng ô 2 × 2, đầu ra max pooling **không đổi**. Nếu nó vượt qua ranh giới sang ô bên cạnh, đầu ra đổi; code ở phần X cho thấy đúng điều này. Chồng nhiều tầng pooling làm vùng "chịu dịch" rộng dần. **Global average pooling** ở cuối mạng (trung bình mỗi kênh thành một số) vứt hẳn thông tin vị trí. Phần còn lại do data augmentation bù. Một số mạng mới bỏ pooling, dùng tích chập stride 2 để tự học cách thu nhỏ.

---

## VI. Ghép thành một CNN hoàn chỉnh

### 1. Kiến trúc cho ảnh 32 × 32

Ghép các mảnh ở trên lại, một CNN phân loại gồm phần **trích xuất đặc trưng** (lặp tích chập → ReLU → pooling) và phần **phân loại** (gộp thành vector, lớp kết nối đầy đủ, softmax). Mình thiết kế một mạng cho ảnh màu 32 × 32, 10 lớp. Mọi tích chập dùng 3 × 3, padding 1, stride 1 nên giữ kích thước; chỉ pooling thu nhỏ.

| Lớp | Đầu ra (C × H × W) | Số tham số |
| --- | --- | --- |
| Ảnh đầu vào | 3 × 32 × 32 | 0 |
| Conv 3 × 3, 32 bộ lọc + ReLU | 32 × 32 × 32 | 32 × (9 · 3 + 1) = 896 |
| Conv 3 × 3, 32 bộ lọc + ReLU | 32 × 32 × 32 | 32 × (9 · 32 + 1) = 9.248 |
| Max pool 2 × 2 | 32 × 16 × 16 | 0 |
| Conv 3 × 3, 64 bộ lọc + ReLU | 64 × 16 × 16 | 64 × (9 · 32 + 1) = 18.496 |
| Conv 3 × 3, 64 bộ lọc + ReLU | 64 × 16 × 16 | 64 × (9 · 64 + 1) = 36.928 |
| Max pool 2 × 2 | 64 × 8 × 8 | 0 |
| Conv 3 × 3, 128 bộ lọc + ReLU | 128 × 8 × 8 | 128 × (9 · 64 + 1) = 73.856 |
| Max pool 2 × 2 | 128 × 4 × 4 | 0 |
| Global average pooling | 128 | 0 |
| Kết nối đầy đủ → 10 lớp | 10 | 128 × 10 + 10 = 1.290 |
| **Tổng** | | **140.714** |

![Kiến trúc CNN nhỏ cho ảnh 32×32](assets/img/posts/cnn/cnn-architecture.svg "Hình 5. Bản đồ đặc trưng nhỏ dần (32 → 16 → 8 → 4) và sâu dần (3 → 32 → 64 → 128), cuối cùng là global average pooling và lớp phân loại.")

Hình dạng "kim tự tháp" này gần như CNN phân loại nào cũng có: sau mỗi pooling, cạnh ảnh giảm một nửa, số kênh tăng gấp đôi để bù lượng thông tin.

### 2. Global average pooling hay flatten

Nếu thay global average pooling bằng flatten (128 × 4 × 4 = 2.048 số) rồi thêm lớp ẩn 256 nơ-ron, phần phân loại cần:

$$
2048 \times 256 + 256 + 256 \times 10 + 10 = 527\,114
$$

Cả mạng lên 666.538 tham số, riêng phần phân loại chiếm 79%. Global average pooling cắt phần này còn 1.290 và giảm overfit.

### 3. So với MLP tương đương

Một MLP với hai lớp ẩn 512 và 256 nơ-ron:

$$
3072 \times 512 + 512 + 512 \times 256 + 256 + 256 \times 10 + 10 = 1\,707\,274
$$

| Mô hình | Số tham số | Phép nhân-cộng mỗi ảnh |
| --- | --- | --- |
| MLP 3072-512-256-10 | 1.707.274 | khoảng 1,7 triệu |
| CNN ở trên | 140.714 | khoảng 29,2 triệu |

CNN ít tham số hơn khoảng 12 lần nhưng tốn nhiều phép tính hơn khoảng 17 lần, vì mỗi trọng số bộ lọc được dùng lại ở hàng nghìn vị trí. Tham số quyết định bộ nhớ và nguy cơ overfit; phép tính quyết định tốc độ. Huấn luyện thì không có gì mới: cross-entropy, backpropagation, Adam, thường kèm BatchNorm sau mỗi lớp tích chập.

*Xem thêm:* BatchNorm, dropout, kết nối tắt và data augmentation, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

---

## VII. Các kiến trúc nổi tiếng

Lịch sử CNN gắn với cuộc thi ImageNet (khoảng 1,2 triệu ảnh, 1.000 lớp). Mỗi kiến trúc dưới đây để lại ít nhất một ý tưởng vẫn còn dùng.

| Năm | Kiến trúc | Đóng góp chính |
| --- | --- | --- |
| 1998 | LeNet-5 | Bố cục tích chập + pooling + kết nối đầy đủ, đọc chữ số viết tay |
| 2012 | AlexNet | 8 lớp, ReLU, dropout, huấn luyện trên GPU; mở đầu làn sóng Deep Learning |
| 2014 | VGG | Chỉ dùng tích chập 3 × 3, chồng 16 hoặc 19 lớp |
| 2014 | GoogLeNet (Inception) | Nhiều cỡ bộ lọc song song, tích chập 1 × 1, global average pooling |
| 2015 | ResNet | Kết nối tắt (residual), huấn luyện được hơn 100 lớp |
| 2015 | U-Net | Nhánh thu nhỏ và nhánh phóng to nối tắt với nhau; phân vùng ảnh y tế |
| 2017 | MobileNet | Tích chập depthwise + pointwise, chạy được trên điện thoại |
| 2019 | EfficientNet | Tăng đồng thời độ sâu, độ rộng và độ phân giải theo tỉ lệ |
| 2022 | ConvNeXt | Hiện đại hóa ResNet bằng các mẹo của Transformer |

Hai bài học. Thứ nhất, CNN đã có từ LeNet; thứ đổi khác năm 2012 là dữ liệu lớn, GPU và các mẹo như ReLU, dropout. Thứ hai, sâu hơn chỉ tốt hơn khi huấn luyện được: với kiến trúc kiểu VGG, chồng quá nhiều lớp thì độ chính xác còn giảm, cho tới khi ResNet gỡ nút thắt bằng kết nối tắt.

Từ năm 2020, Vision Transformer (ViT) chia ảnh thành các mảnh nhỏ và xử lý như một chuỗi từ, cạnh tranh với CNN khi có rất nhiều dữ liệu. Với dữ liệu vừa và nhỏ, CNN vẫn mạnh và rẻ nhờ giả định sẵn về tính cục bộ và đẳng biến.

*Xem thêm:* attention và cách Transformer xử lý chuỗi, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

---

## VIII. Transfer learning và data augmentation

### 1. Đóng băng hay fine-tune

Hiếm ai huấn luyện các kiến trúc trên từ đầu. Cách phổ biến là lấy một mạng đã huấn luyện trên ImageNet, thay lớp phân loại cuối rồi huấn luyện tiếp: **học chuyển giao** (transfer learning). Nó hiệu quả vì các lớp đầu học cạnh, góc, họa tiết, có ích cho gần như mọi loại ảnh.

| | Dữ liệu ít (vài trăm ảnh) | Dữ liệu nhiều (hàng chục nghìn ảnh) |
| --- | --- | --- |
| **Giống ảnh tự nhiên** | Đóng băng backbone, chỉ học lớp cuối | Fine-tune toàn bộ, learning rate nhỏ |
| **Khác xa** (X-quang, vệ tinh) | Đóng băng lớp đầu, fine-tune lớp sau | Fine-tune toàn bộ |

Learning rate cho backbone nên nhỏ hơn lớp mới khoảng 10 lần để không phá đặc trưng đã học. Chiến lược an toàn: đóng băng backbone (`requires_grad = False`), học lớp cuối vài epoch, rồi mới mở dần các lớp sâu.

### 2. Data augmentation

Augmentation tạo biến thể ngẫu nhiên của ảnh huấn luyện: dịch, cắt, lật ngang, xoay nhẹ, đổi độ sáng. Nó bù đúng chỗ thiếu của pooling: mạng được dạy rằng con mèo dịch sang trái vẫn là con mèo. Điều kiện duy nhất là phép biến đổi không được làm đổi nhãn (lỗi số 1 ở phần XI).

---

## IX. Mở hộp đen và CNN 1D

### 1. Bộ lọc, bản đồ đặc trưng, saliency và Grad-CAM

Một mạng có độ chính xác cao vẫn có thể nhìn sai chỗ (ví dụ ở cuối mục này), nên cần cách xem bên trong nó. Cách đơn giản nhất để xem mạng học gì là vẽ trọng số lớp đầu: mạng tốt cho các sọc nhiều hướng và đốm màu, toàn nhiễu là dấu hiệu học chưa tới. Vẽ bản đồ đặc trưng từng tầng cũng cho thấy tầng nông còn giống ảnh gốc, tầng sâu chỉ sáng ở vài vùng có nghĩa.

Để biết mạng dựa vào **vùng nào** khi quyết định:

- **Saliency map:** gradient của điểm số lớp dự đoán theo từng điểm ảnh, \(\partial y^c / \partial x\). Rẻ nhưng hình thường lốm đốm.
- **Grad-CAM:** lấy bản đồ \(A^k\) của lớp tích chập cuối, gán mỗi kênh một trọng số bằng trung bình gradient, rồi cộng lại:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{ij}}, \qquad L^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)
$$

với \(Z\) là số ô trong bản đồ. \(L^c\) (4 × 4 ở mạng phần VI) được phóng to và tô đè lên ảnh gốc.

Công dụng lớn nhất là bắt lỗi "học tủ". Ví dụ mình tự đặt ra: mô hình phân loại lá khỏe và lá bệnh có độ chính xác rất cao, nhưng Grad-CAM sáng ở góc ảnh, chỗ có cây thước. Hóa ra người chụp chỉ đặt thước cạnh lá bệnh để đo vết đốm, và mô hình học "có thước là bệnh". Nhìn độ chính xác thôi thì không thấy được điều này.

*Xem thêm:* giải thích mô hình cho dữ liệu dạng bảng, trong bài [Từ một cây quyết định đến cả khu rừng: Decision Tree, Ensemble và SHAP](#post-ensemble-shap)

### 2. CNN 1D cho văn bản và chuỗi

Một câu \(n\) từ, mỗi từ là vector \(d\) chiều (word embedding), là ma trận \(n \times d\). Bộ lọc cỡ \(h \times d\) trượt **dọc theo câu**, mỗi lần đọc \(h\) từ liền nhau: đó là tích chập 1D.

Câu "giao hàng nhanh nhưng đóng gói quá cẩu thả" tách theo âm tiết được 9 token. Với \(d = 100\) và 50 bộ lọc cỡ \(h = 3\): mỗi bộ lọc cho đầu ra dài \(9 - 3 + 1 = 7\), tổng tham số \(50 \times (3 \times 100 + 1) = 15\,050\). Lấy max trên cả câu cho mỗi bộ lọc một số ("cụm kiểu này có xuất hiện không"), rồi đưa 50 số vào lớp kết nối đầy đủ để phân loại cảm xúc.

Cùng ý tưởng dùng cho tín hiệu cảm biến, điện tâm đồ, âm thanh. CNN 1D nhanh nhưng mỗi bộ lọc chỉ nhìn vài bước liền kề. Với "ai cũng khen quán này ngon, riêng mình thấy không phải vậy", cụm phủ định ở cuối câu nhắm vào chữ "ngon" ở tận đầu, và bộ lọc ba từ không thấy được cả hai cùng lúc.

*Xem thêm:* mạng có "trí nhớ" cho dữ liệu tuần tự, trong bài [RNN và LSTM: khi thứ tự quan trọng](#post-rnn-lstm)

---

## X. Tự viết conv2d và max-pool bằng numpy

Để tự kiểm chứng tích chập, padding, stride, đẳng biến và bất biến gần đúng ở các phần trước, mình tự viết hàm tích chập và max-pool bằng numpy thuần. Ảnh thử là một nét dọc sáng, giống chữ số 1. Bộ lọc là bản xoay 90 độ của bộ lọc ở phần II, dò cạnh **dọc** (tối bên trái, sáng bên phải).

```
import numpy as np

def conv2d(x, k, padding=0, stride=1):
    """Tích chập 2D một kênh (thực chất là cross-correlation, như trong DL)."""
    x = np.pad(x, padding)                      # thêm viền số 0
    kh, kw = k.shape
    oh = (x.shape[0] - kh) // stride + 1
    ow = (x.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = x[i*stride:i*stride+kh, j*stride:j*stride+kw]
            out[i, j] = np.sum(patch * k)
    return out

def max_pool2d(x, size=2):
    """Max pooling cửa sổ size x size, stride = size (bỏ phần dư ở mép)."""
    h, w = x.shape[0] // size, x.shape[1] // size
    x = x[:h*size, :w*size]
    return x.reshape(h, size, w, size).max(axis=(1, 3))

def shift_right(x, n):
    out = np.zeros_like(x)
    out[:, n:] = x[:, :-n]
    return out

img = np.zeros((8, 8))       # ảnh 8x8 nền tối (0)
img[1:7, 3] = 9              # một nét dọc sáng, giống chữ số 1

sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])   # dò cạnh dọc: tối bên trái, sáng bên phải

def features(x):
    fmap = np.maximum(conv2d(x, sobel_x, padding=1), 0)   # conv + ReLU
    return fmap, max_pool2d(fmap)

fmap, pooled = features(img)
print("Feature map sau ReLU", fmap.shape)
print(fmap.astype(int))
print("Sau max pooling 2x2", pooled.shape)
print(pooled.astype(int))

for n in (1, 2):
    f_s, p_s = features(shift_right(img, n))
    print(f"Dịch phải {n} ô | feature map dịch theo:",
          np.array_equal(f_s[:, n:-1], fmap[:, :-1-n]),
          "| pooled không đổi:", np.array_equal(p_s, pooled))
    print(p_s.astype(int))

print("Stride 2, không padding:", conv2d(img, sobel_x, stride=2).shape)
```

Kết quả khi chạy:

```
Feature map sau ReLU (8, 8)
[[ 0  0  9  0  0  0  0  0]
 [ 0  0 27  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 27  0  0  0  0  0]
 [ 0  0  9  0  0  0  0  0]]
Sau max pooling 2x2 (4, 4)
[[ 0 27  0  0]
 [ 0 36  0  0]
 [ 0 36  0  0]
 [ 0 27  0  0]]
Dịch phải 1 ô | feature map dịch theo: True | pooled không đổi: True
[[ 0 27  0  0]
 [ 0 36  0  0]
 [ 0 36  0  0]
 [ 0 27  0  0]]
Dịch phải 2 ô | feature map dịch theo: True | pooled không đổi: False
[[ 0  0 27  0]
 [ 0  0 36  0]
 [ 0  0 36  0]
 [ 0  0 27  0]]
Stride 2, không padding: (3, 3)
```

Đọc kết quả:

- Padding 1 giữ cỡ 8 × 8. Bản đồ sáng ở cột 2, ngay trái nét sáng, nơi tối chuyển sang sáng; hai đầu nét chỉ đạt 9 và 27 vì cửa sổ chạm một phần.
- Cạnh phải của nét bị mất vì ở đó bộ lọc cho số âm và ReLU cắt về 0. Muốn bắt được cạnh này cần thêm một bộ lọc đảo dấu, nên lớp thật có hàng chục bộ lọc.
- Dịch ảnh 1 hay 2 ô thì feature map dịch đúng chừng đó: đây là tính đẳng biến.
- Pooling chỉ cho bất biến gần đúng: dịch 1 ô, cạnh sang cột 3, vẫn cùng ô pooling (cột 2–3) nên kết quả y hệt; dịch 2 ô, cạnh sang ô bên cạnh nên kết quả đổi.
- Với stride 2, không padding, kích thước ra là \(\lfloor (8 - 3)/2 \rfloor + 1 = 3\), khớp công thức.

Thư viện thật không dùng vòng lặp Python. Chúng biến tích chập thành một phép nhân ma trận lớn (im2col) hoặc dùng thuật toán chuyên biệt trên GPU, nhưng về toán thì giống hệt. Dưới đây là kiến trúc ở phần VI viết bằng PyTorch (minh họa, không chạy trong bài; số tham số đã kiểm bằng bảng ở phần VI):

```
import torch
from torch import nn

def block(c_in, c_out, n_conv):
    layers = []
    for i in range(n_conv):
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, kernel_size=3, padding=1),
                   nn.ReLU()]
    return nn.Sequential(*layers, nn.MaxPool2d(2))

model = nn.Sequential(
    block(3, 32, 2),            # 32 x 16 x 16
    block(32, 64, 2),           # 64 x 8 x 8
    block(64, 128, 1),          # 128 x 4 x 4
    nn.AdaptiveAvgPool2d(1),    # global average pooling -> 128 x 1 x 1
    nn.Flatten(),               # 128
    nn.Linear(128, 10),
)

x = torch.randn(4, 3, 32, 32)   # batch 4 ảnh, thứ tự (N, C, H, W)
print(model(x).shape)           # torch.Size([4, 10])
print(sum(p.numel() for p in model.parameters()))   # 140714
```

---

## XI. Ba lỗi hay gặp

**1. Augmentation làm đổi nhãn.** Lật ngang ảnh mèo vẫn là mèo, nhưng lật chữ "b" thành "d", xoay số 6 thành số 9, lật ảnh X-quang ngực thì tim sang bên kia. Trước khi thêm một phép biến đổi, hãy hỏi: người gán nhãn nhìn ảnh này có còn gán nhãn cũ không?

**2. Tiền xử lý lúc dự đoán khác lúc huấn luyện.** Mạng học với ảnh chuẩn hóa theo mean và std của ImageNet nhưng triển khai lại nhận ảnh thô 0–255, hoặc kênh BGR thay vì RGB, hoặc dạng (H, W, C) thay vì (C, H, W). Mạng vẫn chạy, không báo lỗi, chỉ dự đoán sai. Cách phòng: **một** hàm tiền xử lý dùng chung cho cả huấn luyện và dự đoán.

**3. Quên chuyển chế độ đánh giá.** BatchNorm và dropout cư xử khác nhau khi huấn luyện và khi dự đoán. Quên `model.eval()` thì dropout vẫn tắt nơ-ron ngẫu nhiên, BatchNorm dùng thống kê của batch hiện tại, và dự đoán trên một ảnh đơn lẻ có thể rất tệ.

---

## XII. Tóm tắt

### 1. Những ý chính

- MLP nhìn ảnh kém vì quá nhiều tham số, bỏ qua quan hệ lân cận và phải học lại cùng một mẫu ở mỗi vị trí.
- Tích chập (cross-correlation trong DL) trượt một bộ lọc nhỏ qua ảnh; số tham số \(C_{out}(k^2 C_{in} + 1)\) không phụ thuộc cỡ ảnh.
- \(O = \lfloor (W - k + 2P)/S \rfloor + 1\). Receptive field tăng theo độ sâu, nhanh hơn sau mỗi stride hoặc pooling.
- Tích chập đẳng biến với phép dịch; pooling cho bất biến gần đúng; augmentation bù phần còn lại.
- CNN mẫu cho ảnh 32 × 32 có 140.714 tham số, ít hơn MLP tương đương 12 lần nhưng tốn nhiều phép tính hơn.
- Thực tế nên bắt đầu từ transfer learning và dùng Grad-CAM để kiểm tra mạng nhìn đúng chỗ.

---

<!-- EN -->

## Overview

To a computer, a 128 × 128 color image is just 128 × 128 × 3 = 49,152 numbers. How can a model look at that block of numbers and say "this is a cat"? The Convolutional Neural Network (CNN) is the answer that has dominated computer vision for more than ten years.

This post goes from why MLPs struggle with images, through convolution by hand, padding, stride and pooling, to a complete CNN with the parameter count of every layer, then famous architectures, transfer learning, Grad-CAM and a from-scratch numpy implementation. I recomputed every number myself.

*See also:* softmax, cross-entropy, the chain rule and Adam, in [Math foundations for deep learning](#post-toan-hoc-hoc-sau)

---

## I. Why MLPs struggle with images

The simplest approach is to flatten the image into a vector and feed it to an MLP. This works, but it runs into three problems.

### 1. Too many parameters

A 128 × 128 color image flattens into 49,152 numbers. A hidden layer of 512 neurons needs:

$$
49152 \times 512 + 512 = 25\,166\,336
$$

That is over 25 million parameters for a single layer, about 100 MB in float32. Many parameters and little data make memorization very easy.

### 2. Spatial structure is lost

If you flatten a 128 × 128 channel row by row, two pixels that are vertical neighbors end up 128 positions apart. Shuffle the pixels with a fixed permutation and the MLP learns just as well as before: to it, the order of the inputs carries no meaning. Yet the information in an image lives exactly in the relations between neighboring pixels: edges, corners, patches of color.

### 3. Not robust to shifts

An MLP recognizes a leaf in the top-left corner with weights tied to exactly those pixels. If the leaf sits in the bottom-right corner, a different group of weights has to learn it from scratch.

### 4. The two ideas behind CNNs

- **Local connections:** each neuron looks only at a small patch, for example 3 × 3 pixels.
- **Weight sharing:** the same small set of weights slides over every position. If it can detect a horizontal edge in one place, it can detect it everywhere.

These two ideas answer the three problems above: thousands of times fewer parameters, spatial structure that is kept, and the same pattern recognized anywhere.

*See also:* MLPs, activation functions and backpropagation, in [From regression to multi-layer neural networks](#post-hoi-quy-den-mlp)

---

## II. The convolution operation

Both ideas come together in one operation: convolution.

### 1. Definition

Convolution slides a small matrix called a **filter** (or kernel) over every position of the image, multiplies each pair of numbers between the filter and the image patch underneath, and adds them up. For a filter \(K\) of size \(k \times k\):

$$
O[i, j] = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I[i+u,\ j+v] \cdot K[u, v] + b
$$

The matrix \(O\) is called a **feature map**. The "proper" convolution in mathematics flips the filter before sliding it; the formula above does not flip it, so its correct name is **cross-correlation**. Since the network learns the filter itself, it simply learns the flipped version, so the difference does not matter. PyTorch and TensorFlow both implement cross-correlation but still call it convolution.

### 2. A worked example

A 6 × 6 grayscale image: the top half is dark (value 1), and the bottom half from column 2 onward is bright (value 5), creating a horizontal edge between rows 2 and 3. The filter is the vertical Sobel filter:

$$
K = \begin{pmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{pmatrix}
$$

The top row is negative and the bottom row is positive: the filter gives a large positive number when the bottom is brighter than the top, so it detects **horizontal edges**.

![A 3×3 convolution sliding over a 6×6 image](assets/img/posts/cnn/convolution.svg "Figure 1. A 3×3 filter sliding over a 6×6 image gives a 4×4 feature map. The dark blue cell is the result of the highlighted window.")

The window starting at row 1, column 2 holds two rows of 1s and one row of 5s:

$$
O[1,2] = (-1 - 2 - 1)\cdot 1 + 0 + (1 + 2 + 1)\cdot 5 = -4 + 20 = 16
$$

Doing the same for all 16 positions:

| Row of O | Column 0 | Column 1 | Column 2 | Column 3 |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | 12 | 16 | 16 |
| 2 | 4 | 12 | 16 | 16 |
| 3 | 0 | 0 | 0 | 0 |

Uniform regions give 0. Windows that straddle the edge light up, strongest (16) where the edge spans the full width of the window, weaker (4, 12) where the window only partly touches the bright region. A 6 × 6 image gives 4 × 4 because a 3 × 3 filter fits in only 4 positions along each dimension.

### 3. Filters are learned, and shared

In a CNN, the nine numbers in the filter are **weights**, initialized randomly and then learned by backpropagation; the gradient of each weight is the sum of its contributions at every position. After training on natural images, the first layer almost always learns edge detectors in many orientations and color blobs on its own, much like Sobel, without anyone designing them.

The whole 4 × 4 map above uses only 9 weights and 1 bias, while a fully connected layer from 36 pixels to 16 outputs needs 576 weights. So the parameter count of a convolutional layer does not depend on the image size.

---

## III. Color images and multiple filters

The example in section II used a grayscale image with a single channel. A color image has 3 channels, so a 3 × 3 filter for a color image is really a block of 3 × 3 × 3 = 27 weights. At each position, all 27 products plus the bias are summed into **one** number: one filter still produces one feature map. A layer with 32 filters gives 32 maps, stacked into 32 **output channels**, and the next layer treats that as a 32-channel "image". In PyTorch, a batch of images has shape \((N, C, H, W)\).

With \(C_{in}\) input channels and \(C_{out}\) filters of size \(k \times k\):

$$
\text{params} = C_{out} \cdot (k \cdot k \cdot C_{in} + 1)
$$

| Layer | Formula | Parameters |
| --- | --- | --- |
| RGB image, 32 filters 5 × 5 | 32 × (5 · 5 · 3 + 1) | 2,432 |
| 32 input channels, 64 filters 3 × 3 | 64 × (3 · 3 · 32 + 1) | 18,496 |
| 256 input channels, 64 filters 1 × 1 | 64 × (1 · 1 · 256 + 1) | 16,448 |

Compared with the 25 million parameters in section I, the first convolutional layer needs only 2,432. The last row is a **1 × 1 convolution**: it looks at no neighbors but mixes information across channels at each pixel, and is often used to reduce the number of channels before an expensive 3 × 3 layer (Inception, ResNet).

---

## IV. Padding, stride and receptive field

### 1. Padding, stride and output size

The example in section II also showed that convolution shrinks the image: each 3 × 3 layer without padding takes away 2 pixels in each dimension, and border pixels are seen less often than pixels in the middle.

- **Padding** \(P\): add a border of zeros. With an odd filter \(k\) and stride 1, choosing \(P = (k-1)/2\) keeps the size unchanged ("same" padding).
- **Stride** \(S\): the step size of the filter. \(S = 2\) makes the output roughly half as large in each dimension.

$$
O = \left\lfloor \frac{W - k + 2P}{S} \right\rfloor + 1
$$

![Padding and stride change the output size](assets/img/posts/cnn/padding-stride.svg "Figure 2. Same 5×5 image and 3×3 filter: no padding gives 3×3, padding 1 keeps 5×5, adding stride 2 gives 3×3.")

| Image W | Filter k | Padding P | Stride S | Output O |
| --- | --- | --- | --- | --- |
| 5 | 3 | 0 | 1 | (5 − 3 + 0)/1 + 1 = 3 |
| 5 | 3 | 1 | 1 | (5 − 3 + 2)/1 + 1 = 5 |
| 5 | 3 | 1 | 2 | (5 − 3 + 2)/2 + 1 = 3 |
| 128 | 5 | 2 | 1 | (128 − 5 + 4)/1 + 1 = 128 |
| 128 | 3 | 1 | 2 | ⌊127/2⌋ + 1 = 64 |
| 8 | 3 | 0 | 2 | ⌊5/2⌋ + 1 = 3 |

The floor means the leftover at the edge is dropped: in the last row, the filter sits at columns 0, 2 and 4, the next step goes past the image, so column 7 is never used. Tip: work out this formula for each layer before writing code; most "shape mismatch" errors come from here.

### 2. Receptive field grows with depth

The **receptive field** is the region of the original image that can affect a neuron. The first 3 × 3 layer sees 3 × 3 pixels; the second 3 × 3 layer sees 3 × 3 neurons of the first layer, which means 5 × 5 pixels indirectly. The layer-by-layer formula:

$$
r_l = r_{l-1} + (k_l - 1)\cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot S_l
$$

with \(r_0 = j_0 = 1\); \(j\) is the distance (in original pixels) between two adjacent neurons, and it doubles after each stride of 2. Applied to the CNN in section VI:

| Layer | k | S | j after layer | Receptive field |
| --- | --- | --- | --- | --- |
| conv 3 × 3 (1) | 3 | 1 | 1 | 1 + 2·1 = 3 |
| conv 3 × 3 (2) | 3 | 1 | 1 | 3 + 2·1 = 5 |
| max pool 2 × 2 | 2 | 2 | 2 | 5 + 1·1 = 6 |
| conv 3 × 3 (3) | 3 | 1 | 2 | 6 + 2·2 = 10 |
| conv 3 × 3 (4) | 3 | 1 | 2 | 10 + 2·2 = 14 |
| max pool 2 × 2 | 2 | 2 | 4 | 14 + 1·2 = 16 |
| conv 3 × 3 (5) | 3 | 1 | 4 | 16 + 2·4 = 24 |
| max pool 2 × 2 | 2 | 2 | 8 | 24 + 1·4 = 28 |

![Receptive field grows across layers](assets/img/posts/cnn/receptive-field.svg "Figure 3. A slice through one row of pixels: after conv → conv → pool → conv, one neuron depends on 10 pixels in each dimension.")

At the end of the network, each neuron sees a 28 × 28 region of the 32 × 32 image. This is how a CNN moves from edges, to textures, to parts and whole objects. Note that this is the region that **can** have an effect; in practice, pixels in the middle of the region matter much more than pixels at its border.

**2.1. Why stacking 3 × 3 layers is common**

Two 3 × 3 layers see as much as one 5 × 5 layer. With \(C\) input and output channels, two 3 × 3 layers need \(18C^2\) weights, while one 5 × 5 layer needs \(25C^2\). With \(C = 64\): 73,728 versus 102,400, 28% fewer, plus an extra ReLU in between. This is the core idea of VGG.

---

## V. Equivariance, pooling and approximate invariance

Back to the third problem in section I: does the model still recognize an object after it shifts? For a CNN, the answer is "yes, but only approximately".

### 1. Equivariance to shifts

Because the same filter is used at every position, shifting the image 2 pixels to the right also shifts the feature map 2 pixels to the right. With \(T\) a shift and \(f\) a convolutional layer:

$$
f(T(x)) = T(f(x))
$$

This is **equivariance**. It holds exactly in the middle of the image and is slightly off at the edges because of padding. For classification, though, we need **invariance**: wherever the cat is, the output should still be "cat". Pooling covers part of that distance.

### 2. Pooling

Pooling splits the map into small cells, usually 2 × 2 with stride 2, and reduces each cell to one number. **Max pooling** keeps the largest number ("does this region contain feature X?"); **average pooling** takes the mean ("how much X is there?").

![2×2 max pooling and average pooling](assets/img/posts/cnn/pooling.svg "Figure 4. A 4×4 map split into four 2×2 cells. Max pooling keeps 8, 6, 7, 9; average pooling gives 3.25, 3, 4, 3.75.")

The top-left cell holds (3, 0, 2, 8): the max is 8 and the mean is 3.25. Pooling has **no parameters**, works on each channel separately, and uses exactly the size formula from section IV with \(k = 2, S = 2, P = 0\).

### 3. Why the invariance is only approximate

If an object shifts by one pixel and the maximum stays in the same 2 × 2 cell, the max pooling output **does not change**. If it crosses the boundary into the next cell, the output changes; the code in section X shows exactly this. Stacking several pooling stages widens the region that "tolerates shifts". **Global average pooling** at the end of the network (averaging each channel into one number) throws away position information entirely. Data augmentation covers the rest. Some newer networks drop pooling and use stride-2 convolutions to learn how to downsample.

---

## VI. Building a complete CNN

### 1. An architecture for 32 × 32 images

Putting these pieces together, a classification CNN has a **feature extraction** part (repeated convolution → ReLU → pooling) and a **classification** part (reduce to a vector, fully connected layer, softmax). I designed a network for 32 × 32 color images and 10 classes. Every convolution uses 3 × 3, padding 1 and stride 1, so it keeps the size; only pooling shrinks it.

| Layer | Output (C × H × W) | Parameters |
| --- | --- | --- |
| Input image | 3 × 32 × 32 | 0 |
| Conv 3 × 3, 32 filters + ReLU | 32 × 32 × 32 | 32 × (9 · 3 + 1) = 896 |
| Conv 3 × 3, 32 filters + ReLU | 32 × 32 × 32 | 32 × (9 · 32 + 1) = 9,248 |
| Max pool 2 × 2 | 32 × 16 × 16 | 0 |
| Conv 3 × 3, 64 filters + ReLU | 64 × 16 × 16 | 64 × (9 · 32 + 1) = 18,496 |
| Conv 3 × 3, 64 filters + ReLU | 64 × 16 × 16 | 64 × (9 · 64 + 1) = 36,928 |
| Max pool 2 × 2 | 64 × 8 × 8 | 0 |
| Conv 3 × 3, 128 filters + ReLU | 128 × 8 × 8 | 128 × (9 · 64 + 1) = 73,856 |
| Max pool 2 × 2 | 128 × 4 × 4 | 0 |
| Global average pooling | 128 | 0 |
| Fully connected → 10 classes | 10 | 128 × 10 + 10 = 1,290 |
| **Total** | | **140,714** |

![A small CNN architecture for 32×32 images](assets/img/posts/cnn/cnn-architecture.svg "Figure 5. Feature maps get smaller (32 → 16 → 8 → 4) and deeper (3 → 32 → 64 → 128), ending with global average pooling and the classification layer.")

Almost every classification CNN has this "pyramid" shape: after each pooling step, the image side is halved and the number of channels is doubled to make up for the information.

### 2. Global average pooling or flatten

If we replace global average pooling with flatten (128 × 4 × 4 = 2,048 numbers) and add a hidden layer of 256 neurons, the classification part needs:

$$
2048 \times 256 + 256 + 256 \times 10 + 10 = 527\,114
$$

The whole network grows to 666,538 parameters, and the classification part alone takes 79%. Global average pooling cuts this part down to 1,290 and reduces overfitting.

### 3. Compared with an equivalent MLP

An MLP with two hidden layers of 512 and 256 neurons:

$$
3072 \times 512 + 512 + 512 \times 256 + 256 + 256 \times 10 + 10 = 1\,707\,274
$$

| Model | Parameters | Multiply-adds per image |
| --- | --- | --- |
| MLP 3072-512-256-10 | 1,707,274 | about 1.7 million |
| CNN above | 140,714 | about 29.2 million |

The CNN has about 12 times fewer parameters but needs about 17 times more computation, because each filter weight is reused at thousands of positions. Parameters determine memory and overfitting risk; computation determines speed. Training brings nothing new: cross-entropy, backpropagation, Adam, usually with BatchNorm after each convolutional layer.

*See also:* BatchNorm, dropout, skip connections and data augmentation, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)

---

## VII. Famous architectures

The history of CNNs is tied to the ImageNet competition (about 1.2 million images, 1,000 classes). Each architecture below left behind at least one idea that is still in use.

| Year | Architecture | Main contribution |
| --- | --- | --- |
| 1998 | LeNet-5 | The convolution + pooling + fully connected layout, reading handwritten digits |
| 2012 | AlexNet | 8 layers, ReLU, dropout, trained on GPUs; started the Deep Learning wave |
| 2014 | VGG | Only 3 × 3 convolutions, stacked 16 or 19 layers deep |
| 2014 | GoogLeNet (Inception) | Several filter sizes in parallel, 1 × 1 convolutions, global average pooling |
| 2015 | ResNet | Skip (residual) connections, trainable at over 100 layers |
| 2015 | U-Net | A downsampling path and an upsampling path joined by skip connections; medical image segmentation |
| 2017 | MobileNet | Depthwise + pointwise convolutions, runs on phones |
| 2019 | EfficientNet | Scales depth, width and resolution together in proportion |
| 2022 | ConvNeXt | Modernizes ResNet with tricks from Transformers |

Two lessons. First, CNNs already existed with LeNet; what changed in 2012 was large datasets, GPUs and tricks such as ReLU and dropout. Second, deeper is only better when it can be trained: with VGG-style architectures, stacking too many layers actually lowered accuracy, until ResNet removed the bottleneck with skip connections.

Since 2020, the Vision Transformer (ViT) splits an image into small patches and processes them like a sequence of words, competing with CNNs when there is a lot of data. With small and medium datasets, CNNs remain strong and cheap thanks to their built-in assumptions of locality and equivariance.

*See also:* attention and how Transformers process sequences, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

---

## VIII. Transfer learning and data augmentation

### 1. Freeze or fine-tune

Few people train the architectures above from scratch. The common approach is to take a network trained on ImageNet, replace the last classification layer and keep training: **transfer learning**. It works because the early layers learn edges, corners and textures, which are useful for almost any kind of image.

| | Little data (a few hundred images) | Lots of data (tens of thousands of images) |
| --- | --- | --- |
| **Similar to natural images** | Freeze the backbone, train only the last layer | Fine-tune everything, small learning rate |
| **Very different** (X-ray, satellite) | Freeze the early layers, fine-tune the later ones | Fine-tune everything |

The learning rate for the backbone should be about 10 times smaller than for the new layer, so the learned features are not destroyed. A safe strategy: freeze the backbone (`requires_grad = False`), train the last layer for a few epochs, then gradually unfreeze the deeper layers.

### 2. Data augmentation

Augmentation creates random variants of the training images: shifts, crops, horizontal flips, slight rotations, brightness changes. It fills exactly the gap pooling leaves: the network is taught that a cat shifted to the left is still a cat. The only condition is that the transformation must not change the label (mistake 1 in section XI).

---

## IX. Opening the black box, and 1D CNNs

### 1. Filters, feature maps, saliency and Grad-CAM

A network with high accuracy can still look at the wrong place (see the example at the end of this section), so it helps to see inside it. The simplest way to see what a network has learned is to plot the first-layer weights: a good network shows stripes in many orientations and color blobs, while pure noise is a sign it has not learned enough. Plotting the feature maps at each stage also shows that shallow stages still look like the original image, while deep stages light up only in a few meaningful regions.

To find out **which region** the network relies on when it decides:

- **Saliency map:** the gradient of the predicted class score with respect to each pixel, \(\partial y^c / \partial x\). Cheap, but the image is often speckled.
- **Grad-CAM:** take the maps \(A^k\) of the last convolutional layer, give each channel a weight equal to its mean gradient, then add them up:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{ij}}, \qquad L^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)
$$

where \(Z\) is the number of cells in the map. \(L^c\) (4 × 4 in the network from section VI) is upscaled and overlaid on the original image.

Its biggest use is catching "shortcut learning". An example I made up: a model that classifies healthy and diseased leaves has very high accuracy, but Grad-CAM lights up in a corner of the image, where there is a ruler. It turns out the photographer only placed a ruler next to diseased leaves to measure the spots, and the model learned "ruler means disease". Looking at accuracy alone would never reveal this.

*See also:* explaining models for tabular data, in [From one decision tree to a forest: decision trees, ensembles and SHAP](#post-ensemble-shap)

### 2. 1D CNNs for text and sequences

A sentence of \(n\) words, each word a \(d\)-dimensional vector (word embedding), is an \(n \times d\) matrix. A filter of size \(h \times d\) slides **along the sentence**, reading \(h\) consecutive words at a time: that is a 1D convolution.

The Vietnamese sentence "giao hàng nhanh nhưng đóng gói quá cẩu thả" ("fast delivery but very careless packaging") split into syllables gives 9 tokens. With \(d = 100\) and 50 filters of size \(h = 3\): each filter gives an output of length \(9 - 3 + 1 = 7\), and the total parameter count is \(50 \times (3 \times 100 + 1) = 15\,050\). Taking the max over the whole sentence gives each filter one number ("does a phrase of this kind appear?"), and those 50 numbers go into a fully connected layer for sentiment classification.

The same idea works for sensor signals, ECGs and audio. 1D CNNs are fast, but each filter only sees a few adjacent steps. In "ai cũng khen quán này ngon, riêng mình thấy không phải vậy" ("everyone praises this place as tasty, but I don't think so"), the negation at the end of the sentence targets the word "ngon" (tasty) at the very beginning, and a three-word filter cannot see both at once.

*See also:* networks with "memory" for sequential data, in [RNNs and LSTMs: when order matters](#post-rnn-lstm)

---

## X. Writing conv2d and max-pool from scratch in numpy

To check convolution, padding, stride, equivariance and approximate invariance from the earlier sections, I wrote the convolution and max-pool functions myself in plain numpy. The test image is a bright vertical stroke, like the digit 1. The filter is the 90-degree rotation of the filter in section II and detects **vertical** edges (dark on the left, bright on the right).

```
import numpy as np

def conv2d(x, k, padding=0, stride=1):
    """Single-channel 2D convolution (really cross-correlation, as in DL)."""
    x = np.pad(x, padding)                      # add a border of zeros
    kh, kw = k.shape
    oh = (x.shape[0] - kh) // stride + 1
    ow = (x.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = x[i*stride:i*stride+kh, j*stride:j*stride+kw]
            out[i, j] = np.sum(patch * k)
    return out

def max_pool2d(x, size=2):
    """Max pooling with a size x size window, stride = size (drops leftover edges)."""
    h, w = x.shape[0] // size, x.shape[1] // size
    x = x[:h*size, :w*size]
    return x.reshape(h, size, w, size).max(axis=(1, 3))

def shift_right(x, n):
    out = np.zeros_like(x)
    out[:, n:] = x[:, :-n]
    return out

img = np.zeros((8, 8))       # 8x8 image, dark background (0)
img[1:7, 3] = 9              # one bright vertical stroke, like the digit 1

sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])   # vertical edge detector: dark on the left, bright on the right

def features(x):
    fmap = np.maximum(conv2d(x, sobel_x, padding=1), 0)   # conv + ReLU
    return fmap, max_pool2d(fmap)

fmap, pooled = features(img)
print("Feature map after ReLU", fmap.shape)
print(fmap.astype(int))
print("After max pooling 2x2", pooled.shape)
print(pooled.astype(int))

for n in (1, 2):
    f_s, p_s = features(shift_right(img, n))
    print(f"Shift right {n} px | feature map shifts too:",
          np.array_equal(f_s[:, n:-1], fmap[:, :-1-n]),
          "| pooled unchanged:", np.array_equal(p_s, pooled))
    print(p_s.astype(int))

print("Stride 2, no padding:", conv2d(img, sobel_x, stride=2).shape)
```

Output:

```
Feature map after ReLU (8, 8)
[[ 0  0  9  0  0  0  0  0]
 [ 0  0 27  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 36  0  0  0  0  0]
 [ 0  0 27  0  0  0  0  0]
 [ 0  0  9  0  0  0  0  0]]
After max pooling 2x2 (4, 4)
[[ 0 27  0  0]
 [ 0 36  0  0]
 [ 0 36  0  0]
 [ 0 27  0  0]]
Shift right 1 px | feature map shifts too: True | pooled unchanged: True
[[ 0 27  0  0]
 [ 0 36  0  0]
 [ 0 36  0  0]
 [ 0 27  0  0]]
Shift right 2 px | feature map shifts too: True | pooled unchanged: False
[[ 0  0 27  0]
 [ 0  0 36  0]
 [ 0  0 36  0]
 [ 0  0 27  0]]
Stride 2, no padding: (3, 3)
```

Reading the output:

- Padding 1 keeps the size at 8 × 8. The map lights up in column 2, just left of the bright stroke, where dark turns to bright; the two ends of the stroke reach only 9 and 27 because the window touches them only partly.
- The right edge of the stroke is lost, because there the filter gives negative numbers and ReLU clips them to 0. Catching that edge needs another filter with the opposite sign, which is why real layers have dozens of filters.
- Shift the image by 1 or 2 pixels and the feature map shifts by exactly that much: this is equivariance.
- Pooling gives only approximate invariance: shifted by 1 pixel, the edge moves to column 3, still in the same pooling cell (columns 2–3), so the result is identical; shifted by 2 pixels, the edge moves into the next cell, so the result changes.
- With stride 2 and no padding, the output size is \(\lfloor (8 - 3)/2 \rfloor + 1 = 3\), matching the formula.

Real libraries do not use Python loops. They turn convolution into one large matrix multiplication (im2col) or use specialized GPU algorithms, but the math is the same. Below is the architecture from section VI in PyTorch (an illustration, not run in this post; the parameter count was checked against the table in section VI):

```
import torch
from torch import nn

def block(c_in, c_out, n_conv):
    layers = []
    for i in range(n_conv):
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, kernel_size=3, padding=1),
                   nn.ReLU()]
    return nn.Sequential(*layers, nn.MaxPool2d(2))

model = nn.Sequential(
    block(3, 32, 2),            # 32 x 16 x 16
    block(32, 64, 2),           # 64 x 8 x 8
    block(64, 128, 1),          # 128 x 4 x 4
    nn.AdaptiveAvgPool2d(1),    # global average pooling -> 128 x 1 x 1
    nn.Flatten(),               # 128
    nn.Linear(128, 10),
)

x = torch.randn(4, 3, 32, 32)   # batch of 4 images, order (N, C, H, W)
print(model(x).shape)           # torch.Size([4, 10])
print(sum(p.numel() for p in model.parameters()))   # 140714
```

---

## XI. Three common mistakes

**1. Augmentation that changes the label.** A horizontally flipped cat is still a cat, but flipping "b" gives "d", rotating a 6 gives a 9, and flipping a chest X-ray puts the heart on the other side. Before adding a transformation, ask: would the person who labeled this image still give it the same label?

**2. Preprocessing at prediction time differs from training.** The network was trained on images normalized with the ImageNet mean and std, but in deployment it receives raw 0–255 images, or BGR channels instead of RGB, or (H, W, C) instead of (C, H, W). The network still runs and raises no error; it just predicts wrong. The fix: **one** preprocessing function shared by training and prediction.

**3. Forgetting to switch to evaluation mode.** BatchNorm and dropout behave differently during training and prediction. Forget `model.eval()` and dropout keeps switching off random neurons, BatchNorm uses the statistics of the current batch, and predictions on a single image can be very poor.

---

## XII. Summary

### 1. Key points

- MLPs struggle with images because they have too many parameters, ignore neighbor relations and must relearn the same pattern at every position.
- Convolution (cross-correlation in DL) slides a small filter over the image; the parameter count \(C_{out}(k^2 C_{in} + 1)\) does not depend on image size.
- \(O = \lfloor (W - k + 2P)/S \rfloor + 1\). The receptive field grows with depth, faster after each stride or pooling step.
- Convolution is equivariant to shifts; pooling gives approximate invariance; augmentation covers the rest.
- The example CNN for 32 × 32 images has 140,714 parameters, 12 times fewer than an equivalent MLP, but it needs more computation.
- In practice, start from transfer learning and use Grad-CAM to check that the network looks at the right place.

---
