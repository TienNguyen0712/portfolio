---
category: "dl"
date: { "vi": "07/12/2026", "en": "Dec 7, 2026" }
title: { "vi": "Thị giác máy tính sau CNN: detection, segmentation, ViT và CLIP", "en": "Computer vision after CNNs: detection, segmentation, ViT and CLIP" }
description: { "vi": "Các bài toán ngoài phân loại, bounding box, IoU, anchor, NMS, detector hai giai đoạn và một giai đoạn, AP và mAP tính tay, U-Net và Dice, Vision Transformer, CLIP với InfoNCE và zero-shot, transfer learning cho detection, kèm code numpy.", "en": "Tasks beyond classification, bounding boxes, IoU, anchors, NMS, two-stage and one-stage detectors, AP and mAP by hand, U-Net and Dice, the Vision Transformer, CLIP with InfoNCE and zero-shot, transfer learning for detection, with numpy code." }
tags: { "vi": ["Học sâu", "Thị giác máy tính", "Object detection", "Segmentation", "ViT", "CLIP"], "en": ["Deep learning", "Computer vision", "Object detection", "Segmentation", "ViT", "CLIP"] }
views: 2
---

## Tổng quan

Bài về CNN dừng ở phân loại: cả bức ảnh nhận một nhãn. Ứng dụng thật thường cần nhiều hơn thế. Xe tự lái cần biết người đi bộ ở đâu, phần mềm y tế cần tô từng điểm ảnh của khối u, còn kho ảnh cần tìm được "con chó nằm trên sofa" dù chưa ai gán nhãn câu đó.

Bài này dành cho bạn đã quen với CNN và muốn đi tiếp sang những bài toán như vậy. Lần lượt là: phát hiện vật thể (detection) và cách chấm điểm detector bằng AP, mAP; phân vùng ảnh (segmentation); Vision Transformer; CLIP, mô hình nối ảnh với chữ; và cách dùng transfer learning cho các bài toán này. Phần lớn các mục có code numpy ngắn để bạn tự chạy lại. Ví dụ đều tự bịa, mọi con số do mình chạy lại bằng numpy.

*Xem thêm:* tích chập, pooling, receptive field và transfer learning cho phân loại, trong bài [CNN: dạy máy tính nhìn ảnh](#post-cnn)

---

## I. Những bài toán ngoài phân loại

### 1. Năm bài toán trên cùng một cảnh

Lấy một cảnh bịa: hai con mèo ngồi sát nhau và một con chó. Cùng bức ảnh đó, ta có thể đặt năm câu hỏi khác nhau.

![Năm bài toán thị giác trên cùng một cảnh](assets/img/posts/thi-giac-may-tinh/tasks.svg "Hình 1. Cùng một cảnh hai mèo một chó. Phân loại chỉ cho một nhãn; detection cho box và lớp từng vật; semantic segmentation tô hai con mèo cùng màu; instance segmentation tách riêng từng con; keypoints đánh dấu các điểm trên cơ thể.")

- **Phân loại** (classification): một nhãn cho cả ảnh, ví dụ "cat". Con chó bị bỏ qua.
- **Định vị** (localization): phân loại cộng một box cho **một** vật chính.
- **Phát hiện vật thể** (object detection): **mọi** vật, mỗi vật một box, một lớp và một điểm tin cậy.
- **Phân vùng ngữ nghĩa** (semantic segmentation): lớp cho **từng điểm ảnh**. Hai con mèo cùng là "cat".
- **Phân vùng thực thể** (instance segmentation): tách từng con, mèo 1 khác mèo 2. Gộp cả hai gọi là **panoptic segmentation**.
- **Điểm mốc** (keypoint detection): tọa độ các điểm như mũi, tai, khớp chân, dùng để ước lượng tư thế.

### 2. Đầu ra khác nhau, loss khác nhau

Phần thân (backbone) thường giống nhau: một CNN hoặc Transformer biến ảnh thành bản đồ đặc trưng. Khác nhau nằm ở **đầu** (head) và loss.

| Bài toán | Đầu ra cho một ảnh | Loss thường dùng |
| --- | --- | --- |
| Phân loại | Vector xác suất K lớp | Cross-entropy |
| Định vị | K xác suất + 4 số tọa độ | Cross-entropy + L1 hoặc IoU loss |
| Detection | Danh sách (box, lớp, điểm) có độ dài thay đổi | Phân loại + hồi quy box, cộng ghép cặp với nhãn thật |
| Semantic segmentation | Ma trận H × W, mỗi ô một lớp | Cross-entropy theo pixel, Dice |
| Instance segmentation | Danh sách (box, lớp, mask) | Detection + loss trên mask |
| Keypoints | J tọa độ (x, y) cho mỗi người | Hồi quy heatmap quanh từng điểm |

Detection khó ở chỗ số đầu ra **thay đổi** theo ảnh, nên detector dự đoán một số lượng cố định ứng viên rồi lọc bớt.

---

## II. Phát hiện vật thể

Phần này đi theo đúng hướng vừa nêu: cách biểu diễn một box, cách đo hai box trùng nhau bao nhiêu, cách detector sinh ứng viên bằng anchor, rồi cách lọc chúng bằng NMS.

### 1. Ba cách viết một bounding box

Một box là bốn con số, nhưng có ba quy ước phổ biến. Nhầm quy ước là lỗi rất hay gặp: mô hình vẫn chạy, box vẫn hiện lên, chỉ là lệch.

| Định dạng | Bốn số | Box mèo 1 trong bài (ảnh 360 × 240) | Hay gặp ở |
| --- | --- | --- | --- |
| xyxy | góc trái trên, góc phải dưới | [50, 60, 170, 180] | Pascal VOC, torchvision |
| xywh | góc trái trên, rộng, cao | [50, 60, 120, 120] | COCO |
| cxcywh chuẩn hóa | tâm, rộng, cao, chia cho cỡ ảnh | [0,306; 0,500; 0,333; 0,500] | YOLO |

Trục y trong ảnh hướng **xuống**: gốc tọa độ ở góc trái trên.

### 2. IoU: hai box trùng nhau bao nhiêu

**Intersection over Union** đo độ trùng của hai box \(A\) và \(B\):

$$
\text{IoU}(A, B) = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)} = \frac{\text{area}(A \cap B)}{\text{area}(A) + \text{area}(B) - \text{area}(A \cap B)}
$$

IoU bằng 1 khi hai box trùng khít và bằng 0 khi chúng không chạm nhau. Vì là một tỉ lệ, IoU không phụ thuộc cỡ vật: cùng lệch 10 pixel là thảm họa với box 20 × 20 nhưng không đáng kể với box 400 × 400. Ta dùng IoU để chấm dự đoán, gán nhãn cho anchor và lọc box trùng trong NMS.

### 3. Anchor: đoán phần chênh thay vì đoán từ đầu

**Anchor** (hộp neo) là các box mẫu đặt sẵn khắp ảnh: tại mỗi vị trí trên bản đồ đặc trưng, vài box với cỡ và tỉ lệ khác nhau. Với mỗi anchor, mạng chỉ trả lời: có vật ở đây không, và cần **dịch và co giãn** anchor bao nhiêu để khớp vật. Phần chênh nhỏ dễ học hơn tọa độ tuyệt đối.

Khi huấn luyện, anchor có IoU cao với một box thật (ví dụ ≥ 0,5) thành mẫu dương, còn lại là nền. Một ảnh chỉ có vài vật nhưng có hàng chục nghìn anchor, nên mẫu âm áp đảo. RetinaNet (2017) xử lý mất cân bằng này bằng **focal loss**, giảm trọng số các mẫu nền đã dễ.

*Xem thêm:* class weight, focal loss và chọn ngưỡng khi lớp cần tìm rất hiếm, trong bài [Dữ liệu mất cân bằng: khi lớp cần tìm chỉ chiếm 1%](#post-du-lieu-mat-can-bang)

Nhiều detector mới bỏ anchor (anchor-free): mỗi điểm trên bản đồ đặc trưng dự đoán thẳng khoảng cách tới bốn cạnh box. Ý tưởng vẫn vậy: mỗi vị trí đề xuất một ứng viên, rồi lọc.

### 4. Hai giai đoạn và một giai đoạn

**Họ R-CNN (hai giai đoạn).** R-CNN (2014) chạy CNN trên **từng** vùng đề xuất, rất chậm. Fast R-CNN (2015) chạy CNN **một lần** cho cả ảnh rồi cắt đặc trưng từng vùng từ bản đồ chung (RoI pooling). Faster R-CNN (2015) thay bước đề xuất bằng một mạng nhỏ chạy trên anchor, **Region Proposal Network**. Giai đoạn 1 lọc ra vài trăm vùng đáng ngờ; giai đoạn 2 phân loại và chỉnh box từng vùng. Mask R-CNN (2017) thêm nhánh dự đoán mask, thành instance segmentation.

**Họ YOLO và SSD (một giai đoạn).** YOLO (2016) chia ảnh thành lưới; mỗi ô dự đoán thẳng box, điểm và lớp trong **một lần** chạy mạng. Không có bước đề xuất nên nhanh, hợp video thời gian thực. Khoảng cách độ chính xác giữa hai họ đã thu hẹp nhiều; hãy chọn theo ràng buộc tốc độ và thử trên dữ liệu của mình.

**DETR (2020)** dùng Transformer xuất thẳng một **tập** cố định, ví dụ 100 dự đoán, phần lớn là "không có vật". Khi huấn luyện, mỗi vật thật được ghép một-một với một dự đoán bằng thuật toán Hungarian. Không anchor, không NMS.

### 5. Non-maximum suppression

Detector dày đặc thường cho **nhiều** box quanh cùng một vật, vì các anchor kề nhau đều "thấy" nó. **NMS** giữ lại một box cho mỗi vật:

1. Sắp các box (cùng lớp) theo điểm giảm dần.
2. Lấy box điểm cao nhất, đưa vào danh sách giữ.
3. Bỏ mọi box còn lại có IoU với nó ≥ ngưỡng (thường 0,5).
4. Lặp lại với các box còn sót.

Code dưới cài IoU và NMS bằng numpy, chạy trên sáu box "cat" bịa cho một ảnh có hai con mèo ngồi sát nhau.

```
import numpy as np

def iou(box, boxes):
    """IoU giữa một box và nhiều box, định dạng [x1, y1, x2, y2]."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter)

def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores)          # điểm cao đứng trước
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) < thr]   # bỏ box trùng quá nhiều
    return keep

# 6 box "cat" cho một ảnh có hai con mèo ngồi sát nhau (A–C quanh mèo 1, D–E quanh mèo 2)
boxes = np.array([[ 50,  60, 170, 180],   # A
                  [ 60,  70, 180, 190],   # B
                  [ 45,  50, 160, 170],   # C
                  [100,  60, 220, 180],   # D
                  [105,  65, 225, 190],   # E
                  [260,  40, 330, 110]],  # F
                 dtype=float)
scores = np.array([0.92, 0.85, 0.70, 0.88, 0.60, 0.40])
names = np.array(list("ABCDEF"))

print("IoU(A, các box):", np.round(iou(boxes[0], boxes), 2))
print("IoU(D, các box):", np.round(iou(boxes[3], boxes), 2))
for thr in (0.5, 0.3):
    print(f"NMS ngưỡng {thr}: giữ", names[nms(boxes, scores, thr)])
```

```text
IoU(A, các box): [1.   0.72 0.75 0.41 0.34 0.  ]
IoU(D, các box): [0.41 0.44 0.31 1.   0.82 0.  ]
NMS ngưỡng 0.5: giữ ['A' 'D' 'F']
NMS ngưỡng 0.3: giữ ['A' 'F']
```

![IoU và NMS trên sáu box](assets/img/posts/thi-giac-may-tinh/iou-nms.svg "Hình 2. Trái: IoU của A và D là 8.400 / 20.400 = 0,41. Giữa: sáu box trước NMS. Phải: với ngưỡng 0,5, A loại B và C, D loại E; F ở xa nên được giữ.")

Hai điều đáng để ý:

- Với ngưỡng 0,5, NMS giữ A, D, F: hai con mèo và một box F điểm thấp ở chỗ khác. F có thể là báo động giả. NMS không lọc được nó; việc đó là của **ngưỡng điểm** (ví dụ bỏ box dưới 0,5) hoặc của chính mô hình.
- Hạ ngưỡng xuống 0,3 thì A "nuốt" luôn D (IoU 0,41) và ta mất một con mèo thật. Ngưỡng thấp quá thì mất vật nằm chồng nhau (đám đông, xe đỗ sát), cao quá thì còn box trùng. **Soft-NMS** giảm điểm box trùng thay vì xóa hẳn.

---

## III. Đo detector: precision, recall, AP và mAP

Sau NMS, detector trả về một danh sách box kèm điểm. Muốn so hai detector với nhau, ta cần tóm danh sách đó trên cả tập test thành một con số.

### 1. Một dự đoán khi nào là đúng

Với detection, ta phải quyết định khi nào một box "trúng". Quy tắc chuẩn, cho từng lớp:

1. Sắp mọi dự đoán của lớp đó trên **toàn bộ tập test** theo điểm giảm dần.
2. Đi lần lượt: dự đoán là **TP** nếu có IoU ≥ ngưỡng với một box thật **chưa được ghép**; ngược lại là **FP**.
3. Box thật không được ghép với dự đoán nào là **FN**.

Mỗi vật thật chỉ được ghép **một lần**: box thứ hai trên cùng con mèo là FP, dù trùng khít. Với k dự đoán đầu, precision là tỉ lệ TP trong k dự đoán, recall là tỉ lệ vật thật đã tìm được.

### 2. Average precision

Hạ dần ngưỡng điểm, ta đi dọc **đường precision–recall**. AP tóm đường đó thành một số: diện tích dưới đường, sau khi làm "bao trên" để đường không đi lên đi xuống răng cưa. Precision nội suy tại recall \(r\) là precision lớn nhất ở mọi recall ≥ \(r\):

$$
p_{\text{interp}}(r) = \max_{\tilde{r} \ge r} p(\tilde{r}), \qquad \text{AP} = \sum_{k} (r_k - r_{k-1}) \, p_{\text{interp}}(r_k)
$$

Ví dụ bịa: tập test có 5 con mèo thật, detector trả về 10 box. Với mỗi box, ta biết nó chồng lên con mèo nào nhiều nhất và IoU bao nhiêu. Code dưới tính AP cho lớp mèo, thêm một lớp chó (3 con thật, 5 box) để có mAP.

```
import numpy as np

def average_precision(dets, n_gt, thr):
    """dets: list (score, gt_id, iou) — gt_id = -1 nếu không chồng lên vật nào."""
    dets = sorted(dets, key=lambda d: -d[0])
    matched, tp = set(), []
    for score, g, v in dets:
        ok = g >= 0 and v >= thr and g not in matched   # mỗi GT chỉ được khớp một lần
        if ok:
            matched.add(g)
        tp.append(ok)
    tp = np.array(tp)
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    recall = np.cumsum(tp) / n_gt
    # đường bao: precision tại recall r = max precision ở mọi recall >= r
    env = np.maximum.accumulate(precision[::-1])[::-1]
    r_prev = np.concatenate([[0], recall[:-1]])
    return np.sum((recall - r_prev) * env), tp, precision, recall

cat = [(0.95, 0, 0.86), (0.91, 1, 0.78), (0.85, 0, 0.62), (0.80, -1, 0.00),
       (0.74, 2, 0.55), (0.66, 3, 0.81), (0.52, 2, 0.80), (0.45, -1, 0.10),
       (0.38, 4, 0.67), (0.30, -1, 0.00)]          # 5 con mèo thật
dog = [(0.90, 0, 0.83), (0.70, -1, 0.00), (0.65, 1, 0.58),
       (0.40, 2, 0.91), (0.20, -1, 0.30)]          # 3 con chó thật

ap, tp, p, r = average_precision(cat, 5, 0.5)
print("TP@0.5   :", tp.astype(int))
print("precision:", np.round(p, 2))
print("recall   :", np.round(r, 2))
print(f"AP50 cat = {ap:.3f}")

for thr in (0.5, 0.75):
    aps = [average_precision(d, n, thr)[0] for d, n in ((cat, 5), (dog, 3))]
    print(f"IoU {thr}: AP cat = {aps[0]:.3f}, AP dog = {aps[1]:.3f}, mAP = {np.mean(aps):.3f}")

thrs = np.arange(0.5, 0.96, 0.05)
coco = np.mean([[average_precision(d, n, t)[0] for d, n in ((cat, 5), (dog, 3))]
                for t in thrs])
print(f"mAP@[.5:.95] = {coco:.3f}")
```

```text
TP@0.5   : [1 1 0 0 1 1 0 0 1 0]
precision: [1.   1.   0.67 0.5  0.6  0.67 0.57 0.5  0.56 0.5 ]
recall   : [0.2 0.4 0.4 0.4 0.6 0.8 0.8 0.8 1.  1. ]
AP50 cat = 0.778
IoU 0.5: AP cat = 0.778, AP dog = 0.833, mAP = 0.806
IoU 0.75: AP cat = 0.629, AP dog = 0.500, mAP = 0.564
mAP@[.5:.95] = 0.455
```

![Đường precision–recall của lớp mèo](assets/img/posts/thi-giac-may-tinh/pr-curve.svg "Hình 3. Mỗi chấm là thêm một dự đoán theo thứ tự điểm. Chấm đặc là TP, chấm rỗng là FP. Vùng tô là AP50 = 0,778; đường đứt đỏ là bao trên khi ngưỡng IoU là 0,75.")

Đọc kết quả ở ngưỡng IoU 0,5:

- Box thứ 3 (điểm 0,85) trùng con mèo số 0 đã được ghép, nên là **FP**, dù IoU 0,62.
- Recall đạt 1,0 ở box thứ 9. AP = 0,2 · 1 + 0,2 · 1 + 0,2 · 0,667 + 0,2 · 0,667 + 0,2 · 0,556 = 0,778.

Ở ngưỡng 0,75, box thứ 5 (IoU 0,55 với mèo số 2) trượt. Con mèo đó được ghép muộn hơn với box thứ 7 có IoU 0,80, nên box thứ 7 từ FP thành TP. Mèo số 4 (IoU 0,67) không ai bắt được, recall dừng ở 0,8 và AP giảm còn 0,629. Ngưỡng IoU cao vì thế chấm cả độ chính xác của box, ngoài việc có tìm thấy vật hay không.

### 3. mAP và cách COCO tính

**mAP** là trung bình AP qua các lớp, mỗi lớp trọng số như nhau: (0,778 + 0,833) / 2 = 0,806 ở IoU 0,5. Luôn ghi rõ định nghĩa đang dùng:

- **Pascal VOC:** AP ở một ngưỡng IoU 0,5, ký hiệu AP50.
- **COCO:** trung bình AP qua 10 ngưỡng IoU 0,50; 0,55; …; 0,95, viết mAP@[.5:.95], recall nội suy tại 101 điểm.

Trong ví dụ, mAP@[.5:.95] chỉ còn 0,455. Hai mô hình cùng AP50 có thể khác xa ở thước đo COCO nếu một mô hình vẽ box cẩu thả. Đếm vật thì AP50 thường đủ; robot gắp đồ thì hãy nhìn AP75.

---

## IV. Phân vùng ảnh

Detection khoanh mỗi vật bằng một box. Phân vùng đi xa hơn: gán lớp cho từng pixel, nên biên của vật hiện ra đúng hình dạng.

### 1. Encoder–decoder

Mạng phân loại thu bản đồ đặc trưng từ 224 × 224 xuống 7 × 7, còn phân vùng cần trả lời ở **từng pixel**. Cách giải quen thuộc là **encoder–decoder**:

- **Encoder** là một CNN bình thường: thu nhỏ dần, tăng số kênh, trả lời "cái gì".
- **Decoder** phóng to lại độ phân giải gốc (nội suy rồi tích chập, hoặc tích chập chuyển vị), trả lời "ở đâu".
- Lớp cuối là tích chập 1 × 1 cho K kênh: mỗi pixel nhận K điểm số lớp. FCN (2015) cho thấy cả mạng chỉ cần tích chập, nên nhận ảnh mọi kích thước.

### 2. U-Net và skip connection

Vấn đề: thông tin biên sắc nét đã mất khi thu xuống 16 × 16. Decoder phóng to chỉ cho ra vết mờ. **U-Net** (2015, ban đầu cho ảnh y tế) nối tắt: ở mỗi mức độ phân giải, bản đồ đặc trưng của encoder được **sao chép và ghép kênh** (concatenate) vào decoder cùng mức. Decoder vừa có ngữ nghĩa từ dưới sâu, vừa có chi tiết biên từ tầng nông.

![Kiến trúc encoder–decoder kiểu U-Net](assets/img/posts/thi-giac-may-tinh/unet.svg "Hình 4. Encoder thu ảnh 128×128 xuống 16×16 với 256 kênh; decoder phóng to lại. Mũi tên đứt là skip connection: sao chép đặc trưng encoder sang decoder cùng mức.")

Khác với ResNet **cộng** đầu vào vào đầu ra trong một khối, U-Net **ghép kênh** qua hai nhánh xa nhau để mang chi tiết không gian.

### 3. Loss theo pixel, IoU và Dice

Loss đơn giản nhất là **cross-entropy theo từng pixel**, lấy trung bình trên mọi pixel. Nó gặp đúng vấn đề của dữ liệu mất cân bằng: khối u nhỏ chiếm 1% ảnh thì mô hình đoán "toàn nền" đã đúng 99% pixel.

Hai thước đo theo vùng không bị lừa như vậy. Với mask dự đoán \(P\) và mask thật \(G\):

$$
\text{IoU} = \frac{\lvert P \cap G \rvert}{\lvert P \cup G \rvert}, \qquad \text{Dice} = \frac{2 \lvert P \cap G \rvert}{\lvert P \rvert + \lvert G \rvert} = \frac{2 \, \text{IoU}}{1 + \text{IoU}}
$$

Dice luôn ≥ IoU và hai thước đo xếp hạng giống nhau trên **một** ảnh. Ví dụ: ảnh 8 × 8 với một vết tổn thương 3 × 3.

```
import numpy as np

def scores(pred, gt):
    inter = np.sum(pred & gt)
    union = np.sum(pred | gt)
    iou = inter / union if union else 1.0
    dice = 2 * inter / (pred.sum() + gt.sum()) if union else 1.0
    return np.mean(pred == gt), iou, dice

gt = np.zeros((8, 8), bool)
gt[2:5, 2:5] = True                      # vết tổn thương 3x3 = 9 điểm ảnh

preds = {"toàn nền": np.zeros_like(gt),
         "lệch 1 cột": np.roll(gt, 1, axis=1),
         "phình 5x5": np.zeros_like(gt)}
preds["phình 5x5"][1:6, 1:6] = True

for name, p in preds.items():
    acc, iou, dice = scores(p, gt)
    print(f"{name:11s} pixel acc = {acc:.3f}  IoU = {iou:.3f}  Dice = {dice:.3f}"
          f"  2IoU/(1+IoU) = {2*iou/(1+iou):.3f}")

def soft_dice_loss(prob, gt, eps=1e-6):
    """Dice 'mềm' trên xác suất, khả vi, dùng làm loss."""
    inter = np.sum(prob * gt)
    return 1 - (2 * inter + eps) / (prob.sum() + gt.sum() + eps)

def bce(prob, gt, eps=1e-7):
    prob = np.clip(prob, eps, 1 - eps)
    return -np.mean(gt * np.log(prob) + (1 - gt) * np.log(1 - prob))

lazy = np.full(gt.shape, 0.05)           # mô hình "lười": chỗ nào cũng 5%
print(f"Mô hình lười: BCE = {bce(lazy, gt):.3f}, soft Dice loss = {soft_dice_loss(lazy, gt):.3f}")
good = np.where(gt, 0.9, 0.05)
print(f"Mô hình tốt : BCE = {bce(good, gt):.3f}, soft Dice loss = {soft_dice_loss(good, gt):.3f}")
```

```text
toàn nền    pixel acc = 0.859  IoU = 0.000  Dice = 0.000  2IoU/(1+IoU) = 0.000
lệch 1 cột  pixel acc = 0.906  IoU = 0.500  Dice = 0.667  2IoU/(1+IoU) = 0.667
phình 5x5   pixel acc = 0.750  IoU = 0.360  Dice = 0.529  2IoU/(1+IoU) = 0.529
Mô hình lười: BCE = 0.465, soft Dice loss = 0.926
Mô hình tốt : BCE = 0.059, soft Dice loss = 0.184
```

- Mặt nạ "toàn nền" đúng 86% pixel nhưng IoU và Dice bằng 0. Pixel accuracy gần như vô dụng cho vật nhỏ.
- Mặt nạ "phình 5x5" có pixel accuracy **thấp hơn** "toàn nền" (0,750 so với 0,859) nhưng ít nhất đã bao trọn vết tổn thương. IoU và Dice xếp nó đúng chỗ.
- Cột cuối xác nhận công thức Dice = 2IoU/(1 + IoU).

Khi làm loss, ta thay mask 0/1 bằng xác suất để có **soft Dice loss** khả vi. Mô hình "lười" đoán 5% ở mọi pixel có BCE 0,465, không quá tệ, nhưng soft Dice loss 0,926, gần mức tệ nhất. Thực tế người ta hay dùng **BCE + Dice**: BCE cho gradient ổn định, Dice kéo mô hình quan tâm tới vùng nhỏ. Trên cả tập, thước đo thường dùng là **mIoU**, trung bình IoU qua các lớp.

---

## V. Vision Transformer

Các phần trên đều dùng CNN làm backbone. Vision Transformer thay CNN bằng Transformer, và cũng là image encoder hay gặp trong CLIP ở phần sau.

### 1. Ảnh thành chuỗi token

Transformer nhận một chuỗi vector. Coi mỗi pixel là một token thì ảnh 224 × 224 thành 50.176 token, và attention với chi phí bình phương độ dài chuỗi không chạy nổi. **ViT** (2020) cắt ảnh thành các ô vuông \(P \times P\) không chồng nhau, mỗi ô là một token:

$$
N = \frac{H}{P} \cdot \frac{W}{P} = \frac{224}{16} \cdot \frac{224}{16} = 14 \cdot 14 = 196
$$

Mỗi patch 16 × 16 × 3 duỗi thành 768 số, qua một lớp tuyến tính thành vector \(D\) chiều. Thêm một token `[CLS]` ở đầu (giống BERT) và cộng **position embedding** học được, vì attention không tự biết patch nào nằm ở đâu. Chuỗi 197 token đi qua một chồng encoder Transformer chuẩn; vector đầu ra của `[CLS]` dùng để phân loại.

```
import numpy as np

def patchify(img, p):
    """(H, W, C) -> (số patch, p*p*C): cắt ảnh thành các ô p x p rồi duỗi phẳng."""
    H, W, C = img.shape
    x = img.reshape(H // p, p, W // p, p, C).transpose(0, 2, 1, 3, 4)
    return x.reshape(-1, p * p * C)

img = np.random.default_rng(0).random((224, 224, 3))
tokens = patchify(img, 16)
print("ảnh", img.shape, "-> patch", tokens.shape)
assert np.array_equal(tokens[1], img[0:16, 16:32].ravel())   # patch thứ 2 = hàng 0, cột 1

D = 768
print("tham số patch embedding:", 16 * 16 * 3 * D + D)
print("CLS + position embedding:", D + (196 + 1) * D)

for size, p in [(224, 32), (224, 16), (224, 14), (384, 16), (448, 16)]:
    n = (size // p) ** 2
    print(f"ảnh {size}, patch {p:2d}: {n:4d} token, ma trận attention {(n+1)**2:>9,} ô")
```

```text
ảnh (224, 224, 3) -> patch (196, 768)
tham số patch embedding: 590592
CLS + position embedding: 152064
ảnh 224, patch 32:   49 token, ma trận attention     2,500 ô
ảnh 224, patch 16:  196 token, ma trận attention    38,809 ô
ảnh 224, patch 14:  256 token, ma trận attention    66,049 ô
ảnh 384, patch 16:  576 token, ma trận attention   332,929 ô
ảnh 448, patch 16:  784 token, ma trận attention   616,225 ô
```

- Lớp tuyến tính trên patch 16 × 16 chính là một **tích chập 16 × 16 với stride 16**; thư viện thật cài đúng như vậy.
- Từ ảnh 224 lên 448 với cùng patch 16, số token gấp 4 còn ma trận attention gấp gần 16.
- Fine-tune ở độ phân giải cao hơn đổi số token, nên position embedding phải **nội suy 2D** từ lưới 14 × 14 sang lưới mới.

*Xem thêm:* self-attention, multi-head và encoder Transformer từ bên trong, trong bài [Kiến trúc Transformer: nền tảng của các mô hình AI hiện đại](#post-transformer)

### 2. Vì sao ViT cần nhiều dữ liệu hơn

CNN có sẵn **thiên kiến quy nạp** (inductive bias): tích chập nhìn cục bộ và dùng chung trọng số nên tự đẳng biến với phép dịch. ViT gần như không có: mọi quan hệ không gian, kể cả "patch kề nhau thì liên quan", đều phải học từ dữ liệu. Đổi lại, ngay từ lớp đầu attention đã nối được hai patch ở hai góc ảnh.

Hệ quả thực tế:

- Huấn luyện từ đầu trên dữ liệu cỡ vừa, ViT thường thua CNN cùng cỡ. Bài báo ViT gốc pre-train trên ImageNet-21k (khoảng 14 triệu ảnh) hoặc JFT-300M (khoảng 300 triệu ảnh, nội bộ Google) rồi mới fine-tune.
- **DeiT** (2021) huấn luyện được ViT chỉ trên ImageNet-1k nhờ augmentation mạnh và chưng cất (distillation) từ một CNN thầy.
- Pre-train **tự giám sát** (MAE, DINO) giảm phụ thuộc vào nhãn; **Swin Transformer** (2021) đưa lại tính cục bộ bằng attention trong cửa sổ nhỏ.

### 3. CNN hay ViT

Ít dữ liệu và phần cứng hạn chế: một CNN pre-train (ResNet, ConvNeXt) vẫn an toàn và rẻ. Có sẵn backbone ViT pre-train tốt, nhất là loại tự giám sát hay CLIP, thì ViT thường là điểm khởi đầu mạnh, vì giá trị nằm chủ yếu ở dữ liệu pre-train. Hãy thử cả hai trên tập validation của mình.

---

## VI. CLIP: nối ảnh với ngôn ngữ

Phần này trả lời bài toán thứ ba ở đầu bài: tìm "con chó nằm trên sofa" khi chưa ai gán nhãn câu đó.

### 1. Học tương phản ảnh–chữ

Phân loại có giám sát gắn mô hình với một danh sách lớp cố định. **CLIP** (OpenAI, 2021) học từ hàng trăm triệu cặp (ảnh, chú thích) lấy trên Internet, không cần nhãn lớp.

Kiến trúc gồm hai bộ mã hóa, kiểu **hai tháp**: một **image encoder** (ResNet hoặc ViT) và một **text encoder** (Transformer). Cả hai chiếu vào **cùng một không gian** embedding, rồi chuẩn hóa về độ dài 1. Với một batch \(N\) cặp, ta có ma trận cosine similarity \(N \times N\), \(s_{ij} = \mathbf{u}_i \cdot \mathbf{v}_j\), với \(\mathbf{u}_i\) là embedding của ảnh thứ \(i\) và \(\mathbf{v}_j\) là embedding của chú thích thứ \(j\). Hàng là ảnh, cột là chú thích. Mục tiêu: ô trên **đường chéo** (cặp thật) cao, các ô khác (cặp lệch, đóng vai mẫu âm) thấp.

Loss là **InfoNCE** đối xứng: với mỗi ảnh, softmax trên hàng của nó phải chọn đúng chú thích; với mỗi chú thích, softmax trên cột phải chọn đúng ảnh:

$$
\mathcal{L}_{\text{img}} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{N} \exp(s_{ij}/\tau)}, \qquad \mathcal{L} = \frac{\mathcal{L}_{\text{img}} + \mathcal{L}_{\text{txt}}}{2}
$$

\(\mathcal{L}_{\text{txt}}\) giống hệt nhưng softmax theo cột. \(\tau\) là **nhiệt độ**, được học cùng mô hình. Mỗi cặp có \(N - 1\) mẫu âm miễn phí từ chính batch, nên CLIP dùng batch rất lớn (hàng chục nghìn cặp).

### 2. Thử tay với embedding bịa

Code dưới tự đặt embedding 5 chiều cho 4 ảnh và 4 chú thích, rồi tính ma trận similarity và loss.

```
import numpy as np

def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

# Embedding bịa sẵn, 5 chiều. Một batch 4 cặp (ảnh, chú thích) khớp nhau theo hàng.
img = normalize(np.array([[0.9, 0.8, 0.1, 0.0, 0.2],     # ảnh mèo trên sofa
                          [0.8, 0.1, 0.9, 0.1, 0.1],     # ảnh chó ngoài cỏ
                          [0.0, 0.1, 0.1, 0.9, 0.3],     # ảnh xe đạp
                          [0.1, 0.9, 0.0, 0.2, 0.9]]))   # ảnh ghế sofa trống
txt = normalize(np.array([[1.0, 0.6, 0.0, 0.0, 0.1],     # "a cat on a sofa"
                          [0.9, 0.0, 1.0, 0.0, 0.0],     # "a dog on the grass"
                          [0.0, 0.0, 0.2, 1.0, 0.2],     # "a red bicycle"
                          [0.0, 1.0, 0.0, 0.1, 0.7]]))   # "an empty sofa"

S = img @ txt.T                          # cosine similarity, 4 x 4
print("cosine similarity (hàng = ảnh, cột = chú thích):")
print(np.round(S, 2))

labels = np.arange(4)                    # cặp đúng nằm trên đường chéo
for tau in (1.0, 0.07):
    logits = S / tau
    loss_i2t = -log_softmax(logits)[labels, labels].mean()    # mỗi ảnh chọn chú thích
    loss_t2i = -log_softmax(logits.T)[labels, labels].mean()  # mỗi chú thích chọn ảnh
    print(f"tau = {tau}: InfoNCE = {(loss_i2t + loss_t2i) / 2:.4f}")
print(f"đoán ngẫu nhiên: log(4) = {np.log(4):.4f}")

# Zero-shot: một ảnh mới, so với câu mô tả của từng lớp
prompts = {"cat": [1.0, 0.3, 0.1, 0.0, 0.0], "dog": [0.9, 0.0, 0.8, 0.0, 0.0],
           "bicycle": [0.0, 0.0, 0.1, 1.0, 0.1], "sofa": [0.1, 1.0, 0.0, 0.0, 0.6]}
P = normalize(np.array(list(prompts.values())))
new_img = normalize(np.array([0.7, 0.2, 0.6, 0.1, 0.0]))  # một con chó nằm trong nhà
sims = P @ new_img
probs = np.exp(log_softmax(sims / 0.07))
for name, s, p in zip(prompts, sims, probs):
    print(f"a photo of a {name:8s} cos = {s:.3f}  p = {p:.3f}")
```

```text
cosine similarity (hàng = ảnh, cột = chú thích):
[[0.98 0.55 0.05 0.63]
 [0.61 0.99 0.24 0.12]
 [0.08 0.08 0.98 0.34]
 [0.48 0.05 0.28 0.98]]
tau = 1.0: InfoNCE = 0.9312
tau = 0.07: InfoNCE = 0.0037
đoán ngẫu nhiên: log(4) = 1.3863
a photo of a cat      cos = 0.824  p = 0.108
a photo of a dog      cos = 0.972  p = 0.892
a photo of a bicycle  cos = 0.167  p = 0.000
a photo of a sofa     cos = 0.243  p = 0.000
```

![ViT cắt ảnh thành token và ma trận similarity của CLIP](assets/img/posts/thi-giac-may-tinh/vit-clip.svg "Hình 5. Trên: ảnh 224×224 thành 196 patch 16×16, cộng token CLS là 197 token cho Transformer. Dưới: ma trận cosine similarity 4×4 từ code; đường chéo viền vàng là các cặp khớp.")

Hai bài học từ con số:

- Cùng một ma trận similarity, đường chéo luôn lớn nhất, nhưng với \(\tau = 1\) loss là 0,93, khá gần mức đoán mò log 4 = 1,39. Cosine chỉ nằm trong [−1, 1], nên chia cho \(\tau\) nhỏ mới kéo các logit đủ xa để softmax "dứt khoát". Vì vậy nhiệt độ ảnh hưởng lớn tới loss; 0,07 là giá trị khởi tạo hay gặp.
- Ô (mèo trên sofa, "an empty sofa") có similarity 0,63, cao nhất ngoài đường chéo. Đó là **mẫu âm khó**: giống một phần nhưng sai. Batch lớn chứa nhiều mẫu âm khó như vậy, buộc mô hình học phân biệt chi tiết.

### 3. Zero-shot classification

Sau khi huấn luyện, CLIP phân loại được với **bất kỳ** danh sách lớp nào mà không cần huấn luyện thêm:

1. Viết mỗi lớp thành một câu, ví dụ "a photo of a dog".
2. Mã hóa các câu bằng text encoder, mã hóa ảnh bằng image encoder.
3. Chọn lớp có cosine similarity cao nhất; softmax với nhiệt độ cho ra xác suất.

Trong output trên, ảnh mới (con chó nằm trong nhà) gần "dog" nhất (0,972) và cũng khá gần "cat" (0,824) vì cả hai cùng là thú nuôi. Sau khi chia cho 0,07 và softmax: dog 0,892, cat 0,108.

Cách viết câu (prompt) ảnh hưởng tới kết quả; mẹo phổ biến là lấy trung bình embedding của nhiều mẫu câu ("a photo of a {}", "a drawing of a {}"). Cơ chế hai tháp này giống dense retrieval trong NLP: tìm ảnh theo câu chữ chỉ là tìm láng giềng gần nhất.

*Xem thêm:* bi-encoder, sentence embedding và dense retrieval, trong bài [NLP: từ embedding đến BERT](#post-nlp-embedding-bert)

### 4. Giới hạn

- CLIP yếu với lĩnh vực hẹp (ảnh y tế, linh kiện nhà máy) và với **đếm** hay **quan hệ không gian** ("con mèo bên trái con chó").
- Nó thừa hưởng thiên lệch của dữ liệu web. Hãy đo trên dữ liệu có nhãn của mình trước khi dùng zero-shot để ra quyết định.

---

## VII. Transfer learning cho các bài toán này

Các mô hình ở trên đều cần rất nhiều dữ liệu nếu huấn luyện từ đầu. Với dữ liệu của riêng mình, ta thường bắt đầu từ một checkpoint pre-train rồi chỉnh lại.

### 1. Chọn backbone pre-train

Bài CNN đã nói về đóng băng hay fine-tune cho phân loại. Với detection và segmentation, xét thêm:

- **Bài toán.** Cần backbone cho ra **nhiều tầng độ phân giải** (qua một "neck" như Feature Pyramid Network). Checkpoint đã pre-train **cho chính bài toán đó** (detector đã huấn luyện trên COCO) tốt hơn backbone phân loại trơn.
- **Dữ liệu.** Ảnh tự nhiên: backbone ImageNet hay CLIP đều tốt. X-quang, vệ tinh, kính hiển vi: ưu tiên mô hình pre-train trong lĩnh vực đó, hoặc pre-train tự giám sát trên ảnh chưa nhãn của mình.
- **Ràng buộc chạy thật và giấy phép.** Độ trễ, bộ nhớ, thiết bị. Vật nhỏ cần ảnh lớn, và với ViT ảnh lớn nghĩa là nhiều token hơn.

### 2. Đóng băng hay fine-tune

Ba mức, từ rẻ đến đắt:

- **Linear probe:** đóng băng backbone, chỉ học một lớp tuyến tính trên embedding tính sẵn. Phép thử nhanh xem embedding có hợp dữ liệu không.
- **Fine-tune một phần:** đóng băng các tầng đầu, học các tầng sau và đầu mới.
- **Fine-tune toàn bộ** với learning rate nhỏ cho backbone, lớn hơn cho đầu mới.

Riêng detection và segmentation: ảnh lớn nên batch thường chỉ 2 đến 8 ảnh, thống kê BatchNorm rất nhiễu. Người ta thường **đóng băng BatchNorm** (giữ mean và variance từ pre-train) hoặc dùng GroupNorm.

Đoạn dưới là **minh họa PyTorch/torchvision, không chạy trong bài**: lấy Faster R-CNN đã huấn luyện trên COCO, thay đầu phân loại cho bài toán 3 lớp.

```
# minh họa PyTorch, không chạy trong bài
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

model = fasterrcnn_resnet50_fpn(weights="DEFAULT")       # đã huấn luyện trên COCO
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3 + 1)  # 3 lớp + nền

for p in model.backbone.body.parameters():               # đóng băng ResNet, học FPN và các đầu
    p.requires_grad = False

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=1e-4)
```

### 3. Augmentation phải di chuyển cả nhãn

Với phân loại, lật ảnh không đổi nhãn. Với detection, **box phải đi theo ảnh**: lật ngang ảnh rộng W thì x1 mới = W − x2 cũ và x2 mới = W − x1 cũ. Cắt ảnh thì phải kẹp box vào vùng cắt và bỏ box gần như bị cắt mất. Với segmentation, mask phải chịu **cùng** phép biến đổi, và khi đổi cỡ mask phải dùng nội suy **láng giềng gần nhất** để không sinh ra nhãn lớp "1,5".

```
import numpy as np

def hflip(img, boxes):
    """Lật ngang ảnh (H, W) và box [x1, y1, x2, y2] theo cùng một phép."""
    W = img.shape[1]
    out = boxes.copy()
    out[:, 0], out[:, 2] = W - boxes[:, 2], W - boxes[:, 0]   # x1 mới lấy từ x2 cũ
    return img[:, ::-1], out

def crop(img, boxes, x0, y0, x1, y1, min_keep=0.4):
    """Cắt vùng [x0, x1) x [y0, y1); kẹp box vào vùng cắt, bỏ box còn lại quá ít."""
    b = boxes.copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], x0, x1) - x0
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], y0, y1) - y0
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    keep = area(b) / area(boxes) >= min_keep
    return img[y0:y1, x0:x1], b[keep], keep

img = np.zeros((240, 360))
boxes = np.array([[50, 60, 170, 180], [260, 40, 330, 110]], dtype=float)
img[60:180, 50:170] = 1                       # đánh dấu vùng của box đầu

f_img, f_boxes = hflip(img, boxes)
print("sau khi lật:")
print(f_boxes)
x1, y1, x2, y2 = f_boxes[0].astype(int)
print("pixel trong box mới đều là vật:", f_img[y1:y2, x1:x2].min() == 1)

c_img, c_boxes, keep = crop(img, boxes, 100, 0, 280, 200)
print("sau khi cắt:", c_img.shape, "giữ box:", keep)
print(c_boxes)
```

```text
sau khi lật:
[[190.  60. 310. 180.]
 [ 30.  40. 100. 110.]]
pixel trong box mới đều là vật: True
sau khi cắt: (200, 180) giữ box: [ True False]
[[  0.  60.  70. 180.]]
```

Box mèo [50, 60, 170, 180] trên ảnh rộng 360 thành [190, 60, 310, 180] sau khi lật, và mọi pixel trong box mới vẫn nằm trên vật. Khi cắt vùng x từ 100 đến 280, box mèo còn 58% diện tích nên được giữ; box F chỉ còn 29% nên bị bỏ.

Thư viện như torchvision.transforms.v2 hay albumentations biến đổi ảnh, box và mask cùng lúc. Dù vậy, hãy **vẽ lại vài ảnh sau augmentation kèm box** trước khi huấn luyện. Đó là cách rẻ nhất để bắt lỗi lệch định dạng box.

*Xem thêm:* augmentation, regularization và lịch learning rate, trong bài [Huấn luyện mạng sâu: chống học vẹt và hội tụ nhanh hơn](#post-huan-luyen-mang-sau)

---

## VIII. Câu hỏi phỏng vấn

**Semantic và instance segmentation khác nhau thế nào?** Gợi ý: semantic gán lớp cho pixel, hai con mèo chung một vùng; instance tách từng vật. Panoptic gộp cả hai.

**Vì sao detector cần NMS, và ngưỡng NMS ảnh hưởng gì?** Gợi ý: nhiều anchor kề nhau cùng thấy một vật. Ngưỡng thấp làm mất vật nằm chồng nhau; ngưỡng cao để lại box trùng, mà box trùng bị tính là FP.

**AP50 và mAP@[.5:.95] khác gì?** Gợi ý: một ngưỡng IoU so với trung bình 10 ngưỡng. Thước đo COCO phạt box thiếu chính xác.

**Vì sao không dùng pixel accuracy cho phân vùng vật nhỏ?** Gợi ý: đoán toàn nền đã đạt accuracy cao. Dùng IoU/Dice, và loss BCE + Dice.

**ViT-B/16 với ảnh 384 × 384 có bao nhiêu token?** Gợi ý: (384/16)² = 576, cộng CLS là 577; position embedding phải nội suy từ lưới 14 × 14 sang 24 × 24.

**CLIP phân loại zero-shot thế nào, và vai trò của nhiệt độ?** Gợi ý: so ảnh với embedding của câu "a photo of a {lớp}". Cosine nằm trong [−1, 1], chia cho τ nhỏ để softmax đủ sắc.

---

## IX. Tóm tắt

| Chủ đề | Ý chính | Con số trong bài |
| --- | --- | --- |
| IoU, NMS | Giao chia hợp; giữ box điểm cao, bỏ box trùng | IoU(A, D) = 0,41; ngưỡng 0,3 mất 1 con mèo |
| Detector | Hai giai đoạn, một giai đoạn, DETR | |
| AP, mAP | Diện tích dưới đường PR có bao trên | AP50 = 0,778; mAP@[.5:.95] = 0,455 |
| Segmentation | U-Net ghép kênh qua skip connection | Dice = 2IoU/(1 + IoU) |
| ViT | Patch thành token, cần pre-train lớn | 224/16 → 196 token + CLS |
| CLIP | Hai tháp, InfoNCE, zero-shot bằng cosine | τ = 1: loss 0,93; τ = 0,07: 0,0037 |
| Transfer learning | Checkpoint đúng bài toán, box đi theo augmentation | Lật: x1 mới = W − x2 cũ |

---

<!-- EN -->

## Overview

The CNN post stopped at classification: the whole image gets one label. Real applications often need more than that. A self-driving car needs to know where the pedestrian is, medical software needs to outline every pixel of a tumor, and a photo library needs to find "a dog lying on a sofa" even though nobody ever labeled that sentence.

This post is for readers who already know CNNs and want to move on to tasks like these. In order: object detection and how to score a detector with AP and mAP; segmentation; the Vision Transformer; CLIP, a model that connects images with text; and how to use transfer learning for these tasks. Most sections come with short numpy code you can run yourself. Every example is made up, and I ran every number myself in numpy.

*See also:* convolution, pooling, receptive fields and transfer learning for classification, in [CNNs: teaching computers to see](#post-cnn)

---

## I. Tasks beyond classification

### 1. Five tasks on the same scene

Take a made-up scene: two cats sitting close together and a dog. On that one image we can ask five different questions.

![Five vision tasks on the same scene](assets/img/posts/thi-giac-may-tinh/tasks.svg "Figure 1. The same scene with two cats and a dog. Classification gives one label; detection gives a box and class per object; semantic segmentation paints both cats the same color; instance segmentation separates them; keypoints mark points on the body.")

- **Classification:** one label for the whole image, for example "cat". The dog is ignored.
- **Localization:** classification plus a box for **one** main object.
- **Object detection:** **every** object, each with a box, a class and a confidence score.
- **Semantic segmentation:** a class for **every pixel**. Both cats are "cat".
- **Instance segmentation:** each object separate, so cat 1 differs from cat 2. Combining both is called **panoptic segmentation**.
- **Keypoint detection:** coordinates of points such as the nose, ears and leg joints, used for pose estimation.

### 2. Different outputs, different losses

The body (backbone) is usually the same: a CNN or Transformer that turns the image into feature maps. The differences are in the **head** and the loss.

| Task | Output for one image | Common loss |
| --- | --- | --- |
| Classification | Probability vector over K classes | Cross-entropy |
| Localization | K probabilities + 4 coordinates | Cross-entropy + L1 or IoU loss |
| Detection | A variable-length list of (box, class, score) | Classification + box regression, plus matching to ground truth |
| Semantic segmentation | An H × W matrix, one class per cell | Per-pixel cross-entropy, Dice |
| Instance segmentation | A list of (box, class, mask) | Detection + a loss on masks |
| Keypoints | J (x, y) coordinates per person | Regression of a heatmap around each point |

Detection is hard because the number of outputs **changes** from image to image, so detectors predict a fixed number of candidates and then filter them.

---

## II. Object detection

This section follows exactly that path: how to represent a box, how to measure how much two boxes overlap, how a detector generates candidates with anchors, and how NMS filters them.

### 1. Three ways to write a bounding box

A box is four numbers, but there are three common conventions. Mixing them up is a very common bug: the model still runs and the boxes still show up, they are just off.

| Format | The four numbers | Cat 1 box in this post (360 × 240 image) | Common in |
| --- | --- | --- | --- |
| xyxy | top-left corner, bottom-right corner | [50, 60, 170, 180] | Pascal VOC, torchvision |
| xywh | top-left corner, width, height | [50, 60, 120, 120] | COCO |
| normalized cxcywh | center, width, height, divided by image size | [0.306, 0.500, 0.333, 0.500] | YOLO |

The y axis in an image points **down**: the origin is the top-left corner.

### 2. IoU: how much two boxes overlap

**Intersection over Union** measures the overlap of two boxes \(A\) and \(B\):

$$
\text{IoU}(A, B) = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)} = \frac{\text{area}(A \cap B)}{\text{area}(A) + \text{area}(B) - \text{area}(A \cap B)}
$$

IoU is 1 when the boxes match exactly and 0 when they do not touch. Because it is a ratio, IoU does not depend on object size: the same 10-pixel offset is a disaster for a 20 × 20 box but negligible for a 400 × 400 box. We use IoU to score predictions, label anchors and remove duplicate boxes in NMS.

### 3. Anchors: predict the offset instead of starting from scratch

**Anchors** are template boxes placed across the image: at each position on the feature map, a few boxes of different sizes and aspect ratios. For each anchor the network only answers: is there an object here, and how much should the anchor be **shifted and scaled** to fit it. A small offset is easier to learn than absolute coordinates.

During training, anchors with high IoU against a ground-truth box (for example ≥ 0.5) become positives, and the rest are background. An image has only a few objects but tens of thousands of anchors, so negatives dominate. RetinaNet (2017) handles this imbalance with **focal loss**, which down-weights background examples that are already easy.

*See also:* class weights, focal loss and threshold choice when the target class is rare, in [Imbalanced data: when the class you care about is 1%](#post-du-lieu-mat-can-bang)

Many newer detectors drop anchors (anchor-free): each point on the feature map directly predicts the distances to the four box edges. The idea stays the same: every position proposes a candidate, then we filter.

### 4. Two-stage and one-stage

**The R-CNN family (two-stage).** R-CNN (2014) ran a CNN on **each** proposed region, which was very slow. Fast R-CNN (2015) ran the CNN **once** for the whole image and cut out each region's features from the shared map (RoI pooling). Faster R-CNN (2015) replaced the proposal step with a small network that works on anchors, the **Region Proposal Network**. Stage 1 filters down to a few hundred suspicious regions; stage 2 classifies each region and refines its box. Mask R-CNN (2017) adds a mask branch, which gives instance segmentation.

**The YOLO and SSD families (one-stage).** YOLO (2016) splits the image into a grid; each cell directly predicts boxes, scores and classes in **one** pass of the network. With no proposal step it is fast and suits real-time video. The accuracy gap between the two families has narrowed a lot; choose by speed constraints and test on your own data.

**DETR (2020)** uses a Transformer to output a fixed **set** directly, for example 100 predictions, most of them "no object". During training, each real object is matched one-to-one with a prediction by the Hungarian algorithm. No anchors, no NMS.

### 5. Non-maximum suppression

A dense detector usually produces **many** boxes around the same object, because neighboring anchors all "see" it. **NMS** keeps one box per object:

1. Sort the boxes (of one class) by score, highest first.
2. Take the highest-scoring box and add it to the keep list.
3. Remove every remaining box whose IoU with it is ≥ the threshold (often 0.5).
4. Repeat with the boxes that are left.

The code below implements IoU and NMS in numpy and runs them on six made-up "cat" boxes for an image with two cats sitting close together.

```
import numpy as np

def iou(box, boxes):
    """IoU between one box and many boxes, format [x1, y1, x2, y2]."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter)

def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores)          # highest score first
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) < thr]   # drop boxes that overlap too much
    return keep

# 6 "cat" boxes for an image with two cats sitting close together (A–C around cat 1, D–E around cat 2)
boxes = np.array([[ 50,  60, 170, 180],   # A
                  [ 60,  70, 180, 190],   # B
                  [ 45,  50, 160, 170],   # C
                  [100,  60, 220, 180],   # D
                  [105,  65, 225, 190],   # E
                  [260,  40, 330, 110]],  # F
                 dtype=float)
scores = np.array([0.92, 0.85, 0.70, 0.88, 0.60, 0.40])
names = np.array(list("ABCDEF"))

print("IoU(A, all boxes):", np.round(iou(boxes[0], boxes), 2))
print("IoU(D, all boxes):", np.round(iou(boxes[3], boxes), 2))
for thr in (0.5, 0.3):
    print(f"NMS threshold {thr}: keep", names[nms(boxes, scores, thr)])
```

```text
IoU(A, all boxes): [1.   0.72 0.75 0.41 0.34 0.  ]
IoU(D, all boxes): [0.41 0.44 0.31 1.   0.82 0.  ]
NMS threshold 0.5: keep ['A' 'D' 'F']
NMS threshold 0.3: keep ['A' 'F']
```

![IoU and NMS on six boxes](assets/img/posts/thi-giac-may-tinh/iou-nms.svg "Figure 2. Left: the IoU of A and D is 8,400 / 20,400 = 0.41. Middle: six boxes before NMS. Right: with threshold 0.5, A removes B and C, D removes E; F is far away and is kept.")

Two things are worth noticing:

- With threshold 0.5, NMS keeps A, D and F: the two cats plus a low-score box F somewhere else. F may be a false alarm. NMS cannot remove it; that is the job of a **score threshold** (for example dropping boxes under 0.5) or of the model itself.
- Lower the threshold to 0.3 and A also "swallows" D (IoU 0.41), so we lose a real cat. Too low a threshold loses overlapping objects (crowds, tightly parked cars); too high leaves duplicates. **Soft-NMS** lowers the scores of overlapping boxes instead of deleting them.

---

## III. Scoring a detector: precision, recall, AP and mAP

After NMS, a detector returns a list of boxes with scores. To compare two detectors, we need to summarize that list over the whole test set as a single number.

### 1. When is a prediction correct?

In detection, we have to decide when a box is a "hit". The standard rule, per class:

1. Sort all predictions for that class over the **whole test set** by score, highest first.
2. Go through them in order: a prediction is a **TP** if it has IoU ≥ the threshold with a ground-truth box that is **not yet matched**; otherwise it is an **FP**.
3. Ground-truth boxes that no prediction matched are **FN**.

Each real object can be matched only **once**: a second box on the same cat is an FP, even if it fits perfectly. For the first k predictions, precision is the share of TPs among those k, and recall is the share of real objects found so far.

### 2. Average precision

As we lower the score threshold, we move along the **precision–recall curve**. AP summarizes that curve as one number: the area under it, after taking an "upper envelope" so the curve does not zigzag. The interpolated precision at recall \(r\) is the largest precision at any recall ≥ \(r\):

$$
p_{\text{interp}}(r) = \max_{\tilde{r} \ge r} p(\tilde{r}), \qquad \text{AP} = \sum_{k} (r_k - r_{k-1}) \, p_{\text{interp}}(r_k)
$$

A made-up example: the test set has 5 real cats, and the detector returns 10 boxes. For each box we know which cat it overlaps most and with what IoU. The code below computes AP for the cat class, and adds a dog class (3 real dogs, 5 boxes) to get mAP.

```
import numpy as np

def average_precision(dets, n_gt, thr):
    """dets: list (score, gt_id, iou) — gt_id = -1 if it overlaps no object."""
    dets = sorted(dets, key=lambda d: -d[0])
    matched, tp = set(), []
    for score, g, v in dets:
        ok = g >= 0 and v >= thr and g not in matched   # each GT can be matched only once
        if ok:
            matched.add(g)
        tp.append(ok)
    tp = np.array(tp)
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    recall = np.cumsum(tp) / n_gt
    # envelope: precision at recall r = max precision at any recall >= r
    env = np.maximum.accumulate(precision[::-1])[::-1]
    r_prev = np.concatenate([[0], recall[:-1]])
    return np.sum((recall - r_prev) * env), tp, precision, recall

cat = [(0.95, 0, 0.86), (0.91, 1, 0.78), (0.85, 0, 0.62), (0.80, -1, 0.00),
       (0.74, 2, 0.55), (0.66, 3, 0.81), (0.52, 2, 0.80), (0.45, -1, 0.10),
       (0.38, 4, 0.67), (0.30, -1, 0.00)]          # 5 real cats
dog = [(0.90, 0, 0.83), (0.70, -1, 0.00), (0.65, 1, 0.58),
       (0.40, 2, 0.91), (0.20, -1, 0.30)]          # 3 real dogs

ap, tp, p, r = average_precision(cat, 5, 0.5)
print("TP@0.5   :", tp.astype(int))
print("precision:", np.round(p, 2))
print("recall   :", np.round(r, 2))
print(f"AP50 cat = {ap:.3f}")

for thr in (0.5, 0.75):
    aps = [average_precision(d, n, thr)[0] for d, n in ((cat, 5), (dog, 3))]
    print(f"IoU {thr}: AP cat = {aps[0]:.3f}, AP dog = {aps[1]:.3f}, mAP = {np.mean(aps):.3f}")

thrs = np.arange(0.5, 0.96, 0.05)
coco = np.mean([[average_precision(d, n, t)[0] for d, n in ((cat, 5), (dog, 3))]
                for t in thrs])
print(f"mAP@[.5:.95] = {coco:.3f}")
```

```text
TP@0.5   : [1 1 0 0 1 1 0 0 1 0]
precision: [1.   1.   0.67 0.5  0.6  0.67 0.57 0.5  0.56 0.5 ]
recall   : [0.2 0.4 0.4 0.4 0.6 0.8 0.8 0.8 1.  1. ]
AP50 cat = 0.778
IoU 0.5: AP cat = 0.778, AP dog = 0.833, mAP = 0.806
IoU 0.75: AP cat = 0.629, AP dog = 0.500, mAP = 0.564
mAP@[.5:.95] = 0.455
```

![Precision–recall curve for the cat class](assets/img/posts/thi-giac-may-tinh/pr-curve.svg "Figure 3. Each dot adds one more prediction in score order. Filled dots are TPs, hollow dots are FPs. The shaded area is AP50 = 0.778; the dashed red line is the envelope when the IoU threshold is 0.75.")

Reading the result at IoU threshold 0.5:

- Box 3 (score 0.85) overlaps cat 0, which is already matched, so it is an **FP**, even with IoU 0.62.
- Recall reaches 1.0 at box 9. AP = 0.2 · 1 + 0.2 · 1 + 0.2 · 0.667 + 0.2 · 0.667 + 0.2 · 0.556 = 0.778.

At threshold 0.75, box 5 (IoU 0.55 with cat 2) misses. That cat is matched later by box 7 with IoU 0.80, so box 7 turns from FP into TP. Cat 4 (IoU 0.67) is never caught, recall stops at 0.8 and AP drops to 0.629. A higher IoU threshold therefore scores how precise the boxes are, on top of whether the object was found at all.

### 3. mAP and how COCO computes it

**mAP** is the mean AP over classes, each class weighted equally: (0.778 + 0.833) / 2 = 0.806 at IoU 0.5. Always state which definition you use:

- **Pascal VOC:** AP at a single IoU threshold of 0.5, written AP50.
- **COCO:** AP averaged over 10 IoU thresholds 0.50, 0.55, …, 0.95, written mAP@[.5:.95], with recall interpolated at 101 points.

In the example, mAP@[.5:.95] is only 0.455. Two models with the same AP50 can differ a lot on the COCO metric if one draws sloppy boxes. For counting objects AP50 is often enough; for a robot that picks things up, look at AP75.

---

## IV. Segmentation

Detection marks each object with a box. Segmentation goes further and assigns a class to every pixel, so the object's outline shows its real shape.

### 1. Encoder–decoder

A classification network shrinks the feature map from 224 × 224 down to 7 × 7, but segmentation needs an answer at **every pixel**. The usual solution is an **encoder–decoder**:

- The **encoder** is an ordinary CNN: it shrinks the map and adds channels, answering "what".
- The **decoder** grows the map back to full resolution (interpolation followed by convolution, or transposed convolution), answering "where".
- The last layer is a 1 × 1 convolution with K channels: each pixel gets K class scores. FCN (2015) showed that the whole network can be convolutional, so it accepts images of any size.

### 2. U-Net and skip connections

The problem: sharp edge information is already lost at 16 × 16. A decoder that only upsamples produces blurry blobs. **U-Net** (2015, originally for medical images) adds shortcuts: at each resolution level, the encoder's feature map is **copied and concatenated** along the channel axis into the decoder at the same level. The decoder gets both semantics from deep down and edge detail from the shallow layers.

![A U-Net style encoder–decoder](assets/img/posts/thi-giac-may-tinh/unet.svg "Figure 4. The encoder shrinks a 128×128 image down to 16×16 with 256 channels; the decoder grows it back. Dashed arrows are skip connections: encoder features copied to the decoder at the same level.")

Unlike ResNet, which **adds** the input to the output inside one block, U-Net **concatenates** across two distant branches to carry spatial detail.

### 3. Per-pixel loss, IoU and Dice

The simplest loss is **per-pixel cross-entropy**, averaged over all pixels. It runs straight into the imbalanced-data problem: if a small tumor covers 1% of the image, a model that predicts "all background" is already right on 99% of pixels.

Two region-based measures are not fooled like that. For a predicted mask \(P\) and a ground-truth mask \(G\):

$$
\text{IoU} = \frac{\lvert P \cap G \rvert}{\lvert P \cup G \rvert}, \qquad \text{Dice} = \frac{2 \lvert P \cap G \rvert}{\lvert P \rvert + \lvert G \rvert} = \frac{2 \, \text{IoU}}{1 + \text{IoU}}
$$

Dice is always ≥ IoU, and the two rank predictions the same way on **one** image. Example: an 8 × 8 image with a 3 × 3 lesion.

```
import numpy as np

def scores(pred, gt):
    inter = np.sum(pred & gt)
    union = np.sum(pred | gt)
    iou = inter / union if union else 1.0
    dice = 2 * inter / (pred.sum() + gt.sum()) if union else 1.0
    return np.mean(pred == gt), iou, dice

gt = np.zeros((8, 8), bool)
gt[2:5, 2:5] = True                      # a 3x3 lesion = 9 pixels

preds = {"all background": np.zeros_like(gt),
         "shifted 1 col": np.roll(gt, 1, axis=1),
         "bloated 5x5": np.zeros_like(gt)}
preds["bloated 5x5"][1:6, 1:6] = True

for name, p in preds.items():
    acc, iou, dice = scores(p, gt)
    print(f"{name:15s} pixel acc = {acc:.3f}  IoU = {iou:.3f}  Dice = {dice:.3f}"
          f"  2IoU/(1+IoU) = {2*iou/(1+iou):.3f}")

def soft_dice_loss(prob, gt, eps=1e-6):
    """'Soft' Dice on probabilities, differentiable, used as a loss."""
    inter = np.sum(prob * gt)
    return 1 - (2 * inter + eps) / (prob.sum() + gt.sum() + eps)

def bce(prob, gt, eps=1e-7):
    prob = np.clip(prob, eps, 1 - eps)
    return -np.mean(gt * np.log(prob) + (1 - gt) * np.log(1 - prob))

lazy = np.full(gt.shape, 0.05)           # a "lazy" model: 5% everywhere
print(f"Lazy model: BCE = {bce(lazy, gt):.3f}, soft Dice loss = {soft_dice_loss(lazy, gt):.3f}")
good = np.where(gt, 0.9, 0.05)
print(f"Good model: BCE = {bce(good, gt):.3f}, soft Dice loss = {soft_dice_loss(good, gt):.3f}")
```

```text
all background  pixel acc = 0.859  IoU = 0.000  Dice = 0.000  2IoU/(1+IoU) = 0.000
shifted 1 col   pixel acc = 0.906  IoU = 0.500  Dice = 0.667  2IoU/(1+IoU) = 0.667
bloated 5x5     pixel acc = 0.750  IoU = 0.360  Dice = 0.529  2IoU/(1+IoU) = 0.529
Lazy model: BCE = 0.465, soft Dice loss = 0.926
Good model: BCE = 0.059, soft Dice loss = 0.184
```

- The "all background" mask gets 86% of pixels right, but its IoU and Dice are 0. Pixel accuracy is almost useless for small objects.
- The "bloated 5x5" mask has **lower** pixel accuracy than "all background" (0.750 against 0.859), but at least it covers the whole lesion. IoU and Dice rank it correctly.
- The last column confirms the formula Dice = 2IoU/(1 + IoU).

For a loss, we replace the 0/1 mask with probabilities to get a differentiable **soft Dice loss**. A "lazy" model that predicts 5% at every pixel has a BCE of 0.465, which does not look too bad, but a soft Dice loss of 0.926, close to the worst possible. In practice people often use **BCE + Dice**: BCE gives stable gradients, Dice pushes the model to care about small regions. Over a whole dataset, the usual metric is **mIoU**, the mean IoU over classes.

---

## V. Vision Transformer

The sections so far all use a CNN as the backbone. The Vision Transformer replaces the CNN with a Transformer, and it is also a common image encoder in CLIP, covered next.

### 1. An image as a sequence of tokens

A Transformer takes a sequence of vectors. If each pixel were a token, a 224 × 224 image would become 50,176 tokens, and attention, whose cost grows with the square of the sequence length, would not fit. **ViT** (2020) cuts the image into non-overlapping \(P \times P\) squares and makes each square a token:

$$
N = \frac{H}{P} \cdot \frac{W}{P} = \frac{224}{16} \cdot \frac{224}{16} = 14 \cdot 14 = 196
$$

Each 16 × 16 × 3 patch is flattened into 768 numbers and passed through a linear layer to get a \(D\)-dimensional vector. A `[CLS]` token is added at the front (as in BERT), and a learned **position embedding** is added, because attention does not know by itself where each patch sits. The sequence of 197 tokens goes through a standard stack of Transformer encoders; the output vector of `[CLS]` is used for classification.

```
import numpy as np

def patchify(img, p):
    """(H, W, C) -> (num patches, p*p*C): cut the image into p x p squares and flatten them."""
    H, W, C = img.shape
    x = img.reshape(H // p, p, W // p, p, C).transpose(0, 2, 1, 3, 4)
    return x.reshape(-1, p * p * C)

img = np.random.default_rng(0).random((224, 224, 3))
tokens = patchify(img, 16)
print("image", img.shape, "-> patch", tokens.shape)
assert np.array_equal(tokens[1], img[0:16, 16:32].ravel())   # 2nd patch = row 0, column 1

D = 768
print("patch embedding parameters:", 16 * 16 * 3 * D + D)
print("CLS + position embedding:", D + (196 + 1) * D)

for size, p in [(224, 32), (224, 16), (224, 14), (384, 16), (448, 16)]:
    n = (size // p) ** 2
    print(f"image {size}, patch {p:2d}: {n:4d} tokens, attention matrix {(n+1)**2:>9,} cells")
```

```text
image (224, 224, 3) -> patch (196, 768)
patch embedding parameters: 590592
CLS + position embedding: 152064
image 224, patch 32:   49 tokens, attention matrix     2,500 cells
image 224, patch 16:  196 tokens, attention matrix    38,809 cells
image 224, patch 14:  256 tokens, attention matrix    66,049 cells
image 384, patch 16:  576 tokens, attention matrix   332,929 cells
image 448, patch 16:  784 tokens, attention matrix   616,225 cells
```

- A linear layer on 16 × 16 patches is exactly a **16 × 16 convolution with stride 16**; real libraries implement it that way.
- Going from a 224 image to a 448 image with the same patch size 16 multiplies the number of tokens by 4 and the attention matrix by almost 16.
- Fine-tuning at a higher resolution changes the number of tokens, so the position embeddings must be **interpolated in 2D** from the 14 × 14 grid to the new grid.

*See also:* self-attention, multi-head attention and the Transformer encoder from the inside, in [The Transformer architecture: the foundation of modern AI models](#post-transformer)

### 2. Why ViT needs more data

CNNs come with built-in **inductive biases**: convolution looks locally and shares weights, so it is equivariant to shifts by construction. ViT has almost none: every spatial relation, including "neighboring patches are related", must be learned from data. In exchange, attention can link two patches in opposite corners from the very first layer.

In practice:

- Trained from scratch on a medium-sized dataset, a ViT usually loses to a CNN of similar size. The original ViT paper pre-trained on ImageNet-21k (about 14 million images) or JFT-300M (about 300 million images, internal to Google) before fine-tuning.
- **DeiT** (2021) trained a ViT on ImageNet-1k alone thanks to strong augmentation and distillation from a CNN teacher.
- **Self-supervised** pre-training (MAE, DINO) reduces the dependence on labels; **Swin Transformer** (2021) brings locality back with attention inside small windows.

### 3. CNN or ViT

Little data and limited hardware: a pre-trained CNN (ResNet, ConvNeXt) is still safe and cheap. With a good pre-trained ViT backbone at hand, especially a self-supervised one or CLIP, a ViT is often a strong starting point, because most of the value lies in the pre-training data. Try both on your own validation set.

---

## VI. CLIP: connecting images and language

This section answers the third task from the start of the post: finding "a dog lying on a sofa" when nobody ever labeled that sentence.

### 1. Contrastive image–text training

Supervised classification ties a model to a fixed list of classes. **CLIP** (OpenAI, 2021) learns from hundreds of millions of (image, caption) pairs collected from the Internet, with no class labels.

The architecture has two encoders, a **two-tower** design: an **image encoder** (ResNet or ViT) and a **text encoder** (Transformer). Both project into **the same** embedding space, and the vectors are normalized to length 1. For a batch of \(N\) pairs we get an \(N \times N\) cosine similarity matrix, \(s_{ij} = \mathbf{u}_i \cdot \mathbf{v}_j\), where \(\mathbf{u}_i\) is the embedding of image \(i\) and \(\mathbf{v}_j\) is the embedding of caption \(j\). Rows are images, columns are captions. The goal: cells on the **diagonal** (true pairs) should be high, and the other cells (mismatched pairs, acting as negatives) low.

The loss is a symmetric **InfoNCE**: for each image, the softmax over its row must pick the right caption; for each caption, the softmax over its column must pick the right image:

$$
\mathcal{L}_{\text{img}} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{N} \exp(s_{ij}/\tau)}, \qquad \mathcal{L} = \frac{\mathcal{L}_{\text{img}} + \mathcal{L}_{\text{txt}}}{2}
$$

\(\mathcal{L}_{\text{txt}}\) is identical but with the softmax over columns. \(\tau\) is the **temperature**, learned with the model. Each pair gets \(N - 1\) free negatives from the batch itself, so CLIP uses very large batches (tens of thousands of pairs).

### 2. Trying it by hand with made-up embeddings

The code below sets 5-dimensional embeddings by hand for 4 images and 4 captions, then computes the similarity matrix and the loss.

```
import numpy as np

def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

# Made-up 5-dim embeddings. A batch of 4 (image, caption) pairs, matched by row.
img = normalize(np.array([[0.9, 0.8, 0.1, 0.0, 0.2],     # cat on a sofa
                          [0.8, 0.1, 0.9, 0.1, 0.1],     # dog on grass
                          [0.0, 0.1, 0.1, 0.9, 0.3],     # bicycle
                          [0.1, 0.9, 0.0, 0.2, 0.9]]))   # empty sofa
txt = normalize(np.array([[1.0, 0.6, 0.0, 0.0, 0.1],     # "a cat on a sofa"
                          [0.9, 0.0, 1.0, 0.0, 0.0],     # "a dog on the grass"
                          [0.0, 0.0, 0.2, 1.0, 0.2],     # "a red bicycle"
                          [0.0, 1.0, 0.0, 0.1, 0.7]]))   # "an empty sofa"

S = img @ txt.T                          # cosine similarity, 4 x 4
print("cosine similarity (rows = images, columns = captions):")
print(np.round(S, 2))

labels = np.arange(4)                    # true pairs are on the diagonal
for tau in (1.0, 0.07):
    logits = S / tau
    loss_i2t = -log_softmax(logits)[labels, labels].mean()    # each image picks a caption
    loss_t2i = -log_softmax(logits.T)[labels, labels].mean()  # each caption picks an image
    print(f"tau = {tau}: InfoNCE = {(loss_i2t + loss_t2i) / 2:.4f}")
print(f"random guessing: log(4) = {np.log(4):.4f}")

# Zero-shot: a new image, compared with a sentence for each class
prompts = {"cat": [1.0, 0.3, 0.1, 0.0, 0.0], "dog": [0.9, 0.0, 0.8, 0.0, 0.0],
           "bicycle": [0.0, 0.0, 0.1, 1.0, 0.1], "sofa": [0.1, 1.0, 0.0, 0.0, 0.6]}
P = normalize(np.array(list(prompts.values())))
new_img = normalize(np.array([0.7, 0.2, 0.6, 0.1, 0.0]))  # a dog lying indoors
sims = P @ new_img
probs = np.exp(log_softmax(sims / 0.07))
for name, s, p in zip(prompts, sims, probs):
    print(f"a photo of a {name:8s} cos = {s:.3f}  p = {p:.3f}")
```

```text
cosine similarity (rows = images, columns = captions):
[[0.98 0.55 0.05 0.63]
 [0.61 0.99 0.24 0.12]
 [0.08 0.08 0.98 0.34]
 [0.48 0.05 0.28 0.98]]
tau = 1.0: InfoNCE = 0.9312
tau = 0.07: InfoNCE = 0.0037
random guessing: log(4) = 1.3863
a photo of a cat      cos = 0.824  p = 0.108
a photo of a dog      cos = 0.972  p = 0.892
a photo of a bicycle  cos = 0.167  p = 0.000
a photo of a sofa     cos = 0.243  p = 0.000
```

![ViT cuts an image into tokens, and CLIP's similarity matrix](assets/img/posts/thi-giac-may-tinh/vit-clip.svg "Figure 5. Top: a 224×224 image becomes 196 patches of 16×16; with the CLS token that is 197 tokens for the Transformer. Bottom: the 4×4 cosine similarity matrix from the code; the diagonal with yellow borders holds the matching pairs.")

Two lessons from the numbers:

- With the same similarity matrix, where the diagonal is always largest, \(\tau = 1\) gives a loss of 0.93, fairly close to the random-guess level log 4 = 1.39. Cosine lives in [−1, 1], so only dividing by a small \(\tau\) pushes the logits far enough apart for the softmax to be "decisive". So the temperature has a large effect on the loss; 0.07 is a common initial value.
- The cell (cat on a sofa, "an empty sofa") has similarity 0.63, the highest off the diagonal. That is a **hard negative**: partly similar but wrong. Large batches contain many hard negatives like this, which forces the model to learn fine distinctions.

### 3. Zero-shot classification

After training, CLIP can classify with **any** list of classes, with no extra training:

1. Write each class as a sentence, for example "a photo of a dog".
2. Encode the sentences with the text encoder and the image with the image encoder.
3. Pick the class with the highest cosine similarity; a softmax with temperature turns the scores into probabilities.

In the output above, the new image (a dog lying indoors) is closest to "dog" (0.972) and also fairly close to "cat" (0.824), since both are pets. After dividing by 0.07 and applying softmax: dog 0.892, cat 0.108.

The wording of the sentence (the prompt) affects the result; a common trick is to average the embeddings of several templates ("a photo of a {}", "a drawing of a {}"). This two-tower setup is like dense retrieval in NLP: searching images by text is just a nearest-neighbor lookup.

*See also:* bi-encoders, sentence embeddings and dense retrieval, in [NLP: from embeddings to BERT](#post-nlp-embedding-bert)

### 4. Limitations

- CLIP is weak on narrow domains (medical images, factory parts) and on **counting** or **spatial relations** ("the cat to the left of the dog").
- It inherits the biases of web data. Measure it on your own labeled data before using zero-shot predictions for decisions.

---

## VII. Transfer learning for these tasks

All the models above need a lot of data if trained from scratch. With your own data, you usually start from a pre-trained checkpoint and adapt it.

### 1. Choosing a pre-trained backbone

The CNN post covered freezing versus fine-tuning for classification. For detection and segmentation, also consider:

- **Task.** You need a backbone that produces **several resolution levels** (through a "neck" such as a Feature Pyramid Network). A checkpoint pre-trained **for that same task** (a detector trained on COCO) beats a plain classification backbone.
- **Data.** For natural images, ImageNet or CLIP backbones both work well. For X-ray, satellite or microscopy, prefer a model pre-trained in that domain, or self-supervised pre-training on your own unlabeled images.
- **Deployment constraints and license.** Latency, memory, device. Small objects need large images, and for a ViT a large image means more tokens.

### 2. Freeze or fine-tune

Three levels, from cheap to expensive:

- **Linear probe:** freeze the backbone and train only a linear layer on precomputed embeddings. A quick test of whether the embeddings fit your data.
- **Partial fine-tuning:** freeze the early layers, train the later layers and the new head.
- **Full fine-tuning** with a small learning rate for the backbone and a larger one for the new head.

Specific to detection and segmentation: images are large, so a batch often holds only 2 to 8 images and BatchNorm statistics are very noisy. People usually **freeze BatchNorm** (keep the mean and variance from pre-training) or use GroupNorm.

The snippet below is a **PyTorch/torchvision illustration that was not run**: take a Faster R-CNN trained on COCO and replace its classification head for a 3-class problem.

```
# PyTorch illustration, not run in this post
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

model = fasterrcnn_resnet50_fpn(weights="DEFAULT")       # trained on COCO
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3 + 1)  # 3 classes + background

for p in model.backbone.body.parameters():               # freeze the ResNet, train the FPN and heads
    p.requires_grad = False

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=1e-4)
```

### 3. Augmentation must move the labels too

For classification, flipping an image does not change the label. For detection, **the boxes must move with the image**: flipping an image of width W horizontally gives new x1 = W − old x2 and new x2 = W − old x1. Cropping means clipping the boxes to the crop and dropping boxes that are almost entirely cut off. For segmentation, the mask must undergo **the same** transform, and resizing a mask must use **nearest-neighbor** interpolation so it never produces a class label of "1.5".

```
import numpy as np

def hflip(img, boxes):
    """Flip an (H, W) image and its [x1, y1, x2, y2] boxes horizontally, together."""
    W = img.shape[1]
    out = boxes.copy()
    out[:, 0], out[:, 2] = W - boxes[:, 2], W - boxes[:, 0]   # new x1 comes from old x2
    return img[:, ::-1], out

def crop(img, boxes, x0, y0, x1, y1, min_keep=0.4):
    """Crop [x0, x1) x [y0, y1); clip boxes to the crop, drop boxes with too little left."""
    b = boxes.copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], x0, x1) - x0
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], y0, y1) - y0
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    keep = area(b) / area(boxes) >= min_keep
    return img[y0:y1, x0:x1], b[keep], keep

img = np.zeros((240, 360))
boxes = np.array([[50, 60, 170, 180], [260, 40, 330, 110]], dtype=float)
img[60:180, 50:170] = 1                       # mark the area of the first box

f_img, f_boxes = hflip(img, boxes)
print("after flip:")
print(f_boxes)
x1, y1, x2, y2 = f_boxes[0].astype(int)
print("all pixels in the new box are object:", f_img[y1:y2, x1:x2].min() == 1)

c_img, c_boxes, keep = crop(img, boxes, 100, 0, 280, 200)
print("after crop:", c_img.shape, "kept boxes:", keep)
print(c_boxes)
```

```text
after flip:
[[190.  60. 310. 180.]
 [ 30.  40. 100. 110.]]
all pixels in the new box are object: True
after crop: (200, 180) kept boxes: [ True False]
[[  0.  60.  70. 180.]]
```

The cat box [50, 60, 170, 180] on an image 360 wide becomes [190, 60, 310, 180] after the flip, and every pixel in the new box is still on the object. When cropping x from 100 to 280, the cat box keeps 58% of its area and stays; box F keeps only 29% and is dropped.

Libraries such as torchvision.transforms.v2 or albumentations transform images, boxes and masks together. Still, **draw a few augmented images with their boxes** before training. It is the cheapest way to catch box-format bugs.

*See also:* augmentation, regularization and learning rate schedules, in [Training deep networks: fighting overfitting and converging faster](#post-huan-luyen-mang-sau)

---

## VIII. Interview questions

**How do semantic and instance segmentation differ?** Hint: semantic assigns a class to pixels, so two cats share one region; instance separates each object. Panoptic combines both.

**Why does a detector need NMS, and what does the NMS threshold change?** Hint: many neighboring anchors see the same object. A low threshold loses overlapping objects; a high one leaves duplicates, and duplicates count as FPs.

**How do AP50 and mAP@[.5:.95] differ?** Hint: one IoU threshold versus the mean over 10 thresholds. The COCO metric penalizes imprecise boxes.

**Why not use pixel accuracy to segment small objects?** Hint: predicting all background already gets high accuracy. Use IoU/Dice, and a BCE + Dice loss.

**How many tokens does ViT-B/16 have for a 384 × 384 image?** Hint: (384/16)² = 576, plus CLS makes 577; the position embeddings must be interpolated from a 14 × 14 grid to 24 × 24.

**How does CLIP do zero-shot classification, and what is the temperature for?** Hint: compare the image with the embeddings of "a photo of a {class}". Cosine lies in [−1, 1]; dividing by a small τ makes the softmax sharp enough.

---

## IX. Summary

| Topic | Key idea | Number in this post |
| --- | --- | --- |
| IoU, NMS | Intersection over union; keep the top box, drop overlaps | IoU(A, D) = 0.41; threshold 0.3 loses one cat |
| Detectors | Two-stage, one-stage, DETR | |
| AP, mAP | Area under the PR curve with an envelope | AP50 = 0.778; mAP@[.5:.95] = 0.455 |
| Segmentation | U-Net concatenates through skip connections | Dice = 2IoU/(1 + IoU) |
| ViT | Patches as tokens, needs large pre-training | 224/16 → 196 tokens + CLS |
| CLIP | Two towers, InfoNCE, zero-shot by cosine | τ = 1: loss 0.93; τ = 0.07: 0.0037 |
| Transfer learning | A checkpoint for the right task, boxes follow augmentation | Flip: new x1 = W − old x2 |

---
