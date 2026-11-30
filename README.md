# Tien Nguyen Portfolio — GitHub Pages

## Cấu trúc
- `index.html`: HTML của trang
- `assets/css/styles.css`: CSS
- `assets/js/app.js`: JavaScript và bộ đọc Markdown
- `content/posts/index.json`: danh sách bài viết
- `content/posts/*.md`: nội dung bài viết

## Chạy thử
Vì trình duyệt không cho `fetch()` file Markdown qua `file://`, hãy chạy bằng VS Code Live Server hoặc `python -m http.server 8000`, rồi mở `http://localhost:8000`.

## Thêm bài viết
Tạo file `.md` trong `content/posts/`, khai báo metadata ở đầu file theo dạng JSON hợp lệ, sau đó viết nội dung tiếng Việt. Thêm `<!-- EN -->` và nội dung tiếng Anh nếu cần. Cuối cùng thêm đường dẫn file vào `content/posts/index.json`.

Ví dụ:
```md
---
category: "ml"
date: {"vi":"12/10/2026","en":"Oct 12, 2026"}
title: {"vi":"Tiêu đề","en":"Title"}
description: {"vi":"Mô tả ngắn","en":"Short description"}
tags: {"vi":["JavaScript"],"en":["JavaScript"]}
views: 0
---

## Tiêu đề phụ
Nội dung bài viết **in đậm**, *in nghiêng*, `code`.

<!-- EN -->

## Subtitle
Post content.
```

**Lưu ý về phần thông tin đầu bài (giữa hai dòng `---`):**
- Mỗi mục có dạng `tên: <giá trị JSON>`. Chuỗi phải nằm trong dấu `"..."`.
- Giá trị được phép xuống nhiều dòng và có dấu phẩy thừa ở cuối, đúng kiểu Prettier tự định dạng. Dòng tiếp theo phải lùi vào đầu dòng.
- `category` chỉ nhận một trong năm mã: `"found"` (Nền tảng: toán, thống kê, SQL), `"ml"` (Học máy), `"dl"` (Học sâu), `"llm"` (NLP & LLM), `"mlops"` (MLOps & giám sát). Đây là mã của nút lọc, không phải chữ hiển thị.
- Trang Blog xếp bài mới nhất lên đầu theo `date.vi` (dd/mm/yyyy) và chia 9 bài một trang.
- Nếu một bài sai định dạng, bài đó bị bỏ qua và lỗi hiện trong Console (F12). Các bài khác vẫn hiển thị.

## Bảng và công thức toán

**Bảng** viết theo kiểu Markdown, dòng thứ hai là dòng phân cách `---`:
```md
| Chỉ số | Ý nghĩa |
| --- | --- |
| \(R^2\) | Hệ số xác định |
```
- Mỗi hàng phải có đủ dấu `|` giữa các cột.
- Muốn viết ký hiệu trị tuyệt đối trong bảng, dùng `\lvert x \rvert` thay cho `|x|`, vì dấu `|` sẽ bị hiểu là ranh giới cột.

**Công thức** được hiển thị bằng KaTeX:
- Công thức trong dòng: `$x^2$` hoặc `\(x^2\)`. Phải nằm trọn trên một dòng.
- Công thức riêng một khối: `$$ ... $$` hoặc `\[ ... \]`, được phép xuống nhiều dòng.
- Không lồng hai kiểu với nhau (ví dụ `$$ \[ ... \] $$`). Chọn một kiểu là đủ.
- Chỉ số dưới viết `x_{t-1}` (có ngoặc nhọn), không viết `x_t-1`.
- Viết số tiền thì dùng `\$`, ví dụ `\$100`, nếu không đoạn đó sẽ bị hiểu là công thức.
- Lỗi cú pháp LaTeX sẽ hiện chữ đỏ trong bài. Có thể kiểm tra trước tại [katex.org](https://katex.org/).

## Danh sách (bullet) và gạch kết thúc section

**Danh sách** dùng `- ` cho bullet và `1. ` cho danh sách số (có dấu cách sau ký hiệu):
```md
Các bước chính:
- Mục cấp 1
  - Mục con: lùi vào 2 dấu cách
- Mục có giải thích
  Dòng lùi vào không có dấu đầu dòng sẽ nằm tiếp trong mục ngay trên.
Dòng không lùi vào là đoạn văn thường, danh sách kết thúc tại đây.
```
- Không cần dòng trống trước hoặc sau danh sách.
- Danh sách số bị công thức hoặc đoạn văn chen giữa vẫn đếm tiếp theo số bạn ghi, ví dụ `3. ` sẽ hiện là 3.
- Đừng lùi bảng hay đoạn văn dài vào dưới một mục, vì chúng sẽ bị coi là một phần của mục đó. Muốn tách ra thì bỏ phần lùi đầu dòng.
- Dòng in đậm như `**1. Tiêu đề**` là tiêu đề phụ, không phải danh sách.

**Gạch kết thúc section:** một dòng chỉ có `---` (hoặc `***`, `___`) sẽ hiện thành một gạch ngắn màu nhấn, dùng để đánh dấu hết một section:
```md
Đoạn cuối của section.

---

## Section tiếp theo
```
- Nên để `---` trên một dòng riêng, có dòng trống ở trên và dưới. Nếu viết `---` ngay dưới một dòng chữ, dòng đó vẫn là đoạn văn chứ không thành tiêu đề.
- `---` ở đầu file (phần thông tin bài) và trong dòng phân cách của bảng không bị ảnh hưởng.

## Trích dẫn

Dòng bắt đầu bằng `> ` hiện thành khối trích dẫn: khung viền mảnh, dấu ngoặc kép màu nhấn ở đầu, chữ nghiêng.
```md
> "The animal didn't cross the street because it was too tired"
```
- Nhiều dòng `>` liền nhau gộp thành một khối, mỗi dòng xuống hàng.
- Bên trong vẫn dùng được **in đậm**, `code` và công thức.

## Liên kết giữa các bài và khối code

**Liên kết sang bài khác** dùng slug (tên file không có `.md`):
```md
*Xem thêm:* Calibration, CITL và ECE — [Xác suất dự đoán có đáng tin?](#post-xac-suat-du-doan)
```
- Slug phải khớp với `slug` trong `content/posts/index.json`.
- Link theo slug không bị đổi khi bạn sắp xếp lại thứ tự bài trong `index.json`.
- Link ra ngoài (`https://...`) sẽ mở ở tab mới.

**Khối code** đặt giữa hai dòng ```` ``` ````. Nội dung bên trong giữ nguyên xuống dòng và thụt lề, không bị hiểu thành bullet, bảng hay công thức.

## Chèn hình ảnh

1. Chép ảnh vào thư mục `assets/img/posts/` (nên tạo thư mục con theo bài, ví dụ `assets/img/posts/danh-gia-llm/`).
2. Trong bài viết, viết trên một dòng riêng:
```md
![Sơ đồ kiến trúc RAG](assets/img/posts/danh-gia-llm/rag.png "Hình 1. Kiến trúc tổng thể của RAG")
```
- Phần trong `[...]` là mô tả ảnh cho trình đọc màn hình và khi ảnh không tải được. Nên luôn ghi.
- Phần `"..."` sau đường dẫn là chú thích, hiện ở dưới ảnh. Có thể bỏ.
- Ảnh đứng riêng một dòng sẽ được căn giữa và có chú thích. Ảnh viết giữa câu sẽ hiện ngay trong dòng chữ.
- Đường dẫn tính từ thư mục gốc của trang (nơi có `index.html`), không tính từ thư mục bài viết. Có thể dùng link ảnh `https://...`.
- Tên file ảnh chỉ nên gồm chữ không dấu, số, `-`, `_` và không có dấu cách, ví dụ `rag-pipeline.png`.
- Nên nén ảnh trước khi đưa lên, mỗi ảnh dưới khoảng 300 KB, để trang tải nhanh trên điện thoại.
- **Sơ đồ SVG viết chữ bằng tiếng Anh, mỗi hình một file dùng chung cho cả hai ngôn ngữ.** Phần tiếng Việt và phần tiếng Anh của bài trỏ tới cùng một file, chỉ chú thích `"..."` là viết theo từng ngôn ngữ. Không tạo bản `.en.svg` riêng.
- File SVG cần có `width` và `height` trong thẻ `<svg>` (ví dụ `width="760" height="360"`), nếu không ảnh sẽ chỉ hiện rộng 300px.

## Deploy GitHub Pages
1. Đẩy toàn bộ nội dung repository này lên nhánh `main`.
2. Mở **Settings → Pages** trên GitHub.
3. Chọn **Deploy from a branch**, branch `main`, thư mục `/ (root)`, rồi Save.
4. Chờ GitHub Pages xuất bản website.
