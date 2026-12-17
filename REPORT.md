# Báo cáo kết quả – UET.AI2010 – Buổi 8: Mã nguồn và dữ liệu

Chạy từ thư mục gốc: `python code/NN_ten.py`. Môi trường: Python 3, numpy, pandas, scikit-learn 1.9.1, matplotlib.
`gen_data.py` đã được chạy lại và sinh ra 3 file CSV **trùng khớp từng byte** với bản gốc (seed cố định). Kết quả thô của từng script nằm trong `results/`, hình minh họa trong `figures/`.

## Tổng hợp

| # | Script | Nội dung | Kết quả chính |
|---|--------|----------|---------------|
| 01 | `01_linreg.py` | Hồi quy tuyến tính (giờ học, số buổi vắng → điểm) | R² = 0.897, RMSE = 0.71 |
| 02 | `02_gradient_descent.py` | Hạ gradient tự cài đặt | w = 0.873, b = 0.915, MSE = 0.652 |
| 03 | `03_logistic.py` | Hồi quy logistic (đậu/trượt) | Accuracy = 0.867 |
| 04 | `04_knn_scratch.py` | k-NN tự cài đặt trên Iris | Accuracy = 0.978 (k=5) |
| 05 | `05_tree.py` | Cây quyết định (depth=3) trên Iris | Accuracy = 0.933 |
| 06 | `06_kmeans_scratch.py` | k-means tự cài đặt | Hội tụ sau 8 vòng, cụm 50/60/40 |
| 07 | `07_qlearning.py` | Q-learning lưới 4x4 | Chính sách tránh bẫy, đi tới đích |
| 08 | `08_perceptron.py` | Perceptron: AND, OR, XOR | AND/OR = 1.00, XOR = 0.50 |
| 09 | `09_forward_backward.py` | Lan truyền tới/ngược 1 mẫu | p = 0.542, L = 0.21 |
| 10 | `10_mlp_scratch.py` | MLP tự cài đặt giải XOR | Loss 0.2749 → 0.0006, giải đúng XOR |
| 11 | `11_moons.py` | So sánh 4 mô hình trên dữ liệu hai vầng trăng | k-NN tốt nhất, test = 0.950 |
| 12 | `12_digits.py` | MLP nhận dạng chữ số 8x8 | Train 1.000, test 0.976 |
| 13 | `13_conv.py` | Tích chập với bộ lọc Sobel | Ảnh 8x8 → bản đồ đặc trưng 6x6 |
| 14 | `14_regularization.py` | Điều chuẩn cho MLP | Weight decay có khoảng cách train–test nhỏ nhất |

## Chi tiết và nhận xét

**01 – Hồi quy tuyến tính.** Hệ số học được là [0.88, −0.27], chặn 1.60, khá gần với tham số sinh dữ liệu (0.85, −0.35, 2.0). Mô hình giải thích khoảng 90% phương sai điểm trên tập kiểm tra. Sinh viên học 6 giờ, vắng 1 buổi được dự đoán 6.6 điểm.

**02 – Hạ gradient.** MSE giảm từ 30.05 (epoch 0) xuống 0.654 ở epoch 500 và gần như không đổi sau đó, tức hội tụ trong khoảng 500 epoch với lr = 0.01. Kết quả w ≈ 0.87 sát hệ số của giờ học ở bài 01. Biểu đồ: `figures/02_gradient_descent.png`.

**03 – Logistic.** Accuracy 0.867 trên 15 mẫu kiểm tra (13/15 đúng), nên con số này khá thô. P(đậu) tăng nhanh quanh 4 giờ học: 1 giờ → 0.004, 4 giờ → 0.492, 6 giờ → 0.976. Ngưỡng 50% nằm gần 4 giờ.

**04 – k-NN.** Accuracy 0.978 (44/45 mẫu đúng) với k = 5.

**05 – Cây quyết định.** Accuracy 0.933 (42/45). Luật học được chỉ dùng `rong_canh` và `dai_canh`: `rong_canh ≤ 0.70` là loài 0 (setosa), phần còn lại tách tiếp loài 1 và loài 2 bằng `rong_canh` và `dai_canh`. Cây đơn giản hơn k-NN, dễ giải thích nhưng kém chính xác hơn một chút.

**06 – k-means.** Tâm cụm tìm được (29.0, 73.5), (60.3, 49.0), (88.3, 24.9), sát các tâm dùng để sinh dữ liệu (30,75), (60,50), (90,25). Kích thước cụm 50/60/40 khớp đúng số mẫu sinh ra. Biểu đồ: `figures/06_kmeans.png`.

**07 – Q-learning.** Chính sách học được (G = đích, X = bẫy):
```
v v > v
v v X v
v v v v
> > > G
```
Từ ô (0,0) tác tử đi xuống hàng cuối rồi sang phải tới đích. Các ô cạnh bẫy cũng không dẫn vào bẫy.

**08 – Perceptron.** Học được AND và OR (accuracy 1.00) nhưng chỉ đạt 0.50 trên XOR, vì XOR không tách tuyến tính được bằng một đường thẳng. Đây là lý do cần mạng nhiều lớp.

**09 – Lan truyền tới/ngược.** h = [0.646, 0.668], p = 0.542, L = 0.21. Hàng thứ hai của dL/dW1 bằng 0 vì đầu vào thứ hai x₂ = 0, nên trọng số tương ứng không nhận gradient.

**10 – MLP tự cài đặt.** Mạng 2→4→1 giải được XOR: dự đoán [0.02, 0.98, 0.98, 0.03], loss giảm xuống 0.0006. So với bài 08, một lớp ẩn là đủ để giải bài toán không tuyến tính.

**11 – So sánh mô hình trên moons.** Test: k-NN 0.950 > MLP 0.942 > Logistic 0.908 = Cây 0.908. Logistic bị giới hạn bởi ranh giới tuyến tính; k-NN và MLP uốn theo hình vầng trăng tốt hơn. Biểu đồ ranh giới quyết định: `figures/11_moons.png`.

**12 – Chữ số viết tay.** 1797 mẫu, 64 đặc trưng, 10 lớp. Train 1.000 và test 0.976: mô hình học thuộc tập huấn luyện hoàn toàn nhưng vẫn tổng quát hóa tốt.

**13 – Tích chập.** Ảnh 8x8 qua bộ lọc Sobel 3x3 (không đệm) cho bản đồ 6x6, đúng công thức 8 − 3 + 1 = 6. Giá trị dương và âm lớn nằm ở chỗ có biên dọc.

**14 – Điều chuẩn.** Trên tập test 120 mẫu:

| Cấu hình | Train | Test | Chênh lệch |
|----------|-------|------|-----------|
| Không điều chuẩn | 0.906 | 0.850 | 0.056 |
| Weight decay (alpha=1) | 0.883 | 0.858 | 0.025 |
| Early stopping | 0.778 | 0.800 | −0.022 |

Weight decay giảm khoảng cách train–test và cho test cao nhất. Early stopping cho kết quả thấp nhất; nhiều khả năng do tập validation nhỏ (10% của 180 mẫu huấn luyện) khiến mạng dừng quá sớm, nhưng mình chưa kiểm tra giả thuyết này bằng thí nghiệm riêng.

## Bài tập trong slide: Thảo luận và hoạt động

### Hoạt động: phân loại hoa Iris bằng scikit-learn (k-NN và MLP)

Script: `code/16_iris_knn_mlp.py` (kết quả: `results/16_iris_knn_mlp.txt`). Chia 70/30 có phân tầng, `random_state=42`, cùng cách chia với `04_knn_scratch.py`. MLP có một lớp ẩn 10 nơron và chuẩn hóa đặc trưng (StandardScaler) trước khi huấn luyện.

| Mô hình | Train | Test (split 42) | Test trung bình, 20 lần chia ngẫu nhiên |
|---------|-------|-----------------|-----------------------------------------|
| k-NN (k=5) | 0.971 | **0.978** (44/45) | 0.966 ± 0.025 |
| MLP (10) | 0.971 | 0.911 (41/45) | 0.956 ± 0.030 |

Ma trận nhầm lẫn (hàng = nhãn thật, cột = dự đoán): cả hai mô hình phân loại đúng hoàn toàn loài setosa. Lỗi chỉ xảy ra giữa versicolor và virginica: k-NN nhầm 1 mẫu, MLP nhầm 4 mẫu (1 + 3).

**Nhận xét.** Trên lần chia chuẩn, k-NN nhỉnh hơn MLP (0.978 so với 0.911). Khi lặp lại 20 lần chia khác nhau, hai mô hình gần như ngang nhau (0.966 so với 0.956), và độ lệch chuẩn (0.025–0.030) lớn hơn khoảng cách giữa chúng. Vì vậy mình không kết luận được mô hình nào tốt hơn trên Iris. Con số 0.911 của MLP phần lớn do lần chia cụ thể này, không phải do MLP kém. Tập Iris nhỏ (150 mẫu, 4 đặc trưng, các lớp gần như tách được), nên mô hình đơn giản như k-NN đã đủ tốt; ưu thế của MLP chỉ rõ trên dữ liệu phức tạp hơn, như ở bài 11 (moons) và bài 12 (chữ số).

### Sản phẩm và đánh giá: sự khác biệt giữa các phương pháp

Các kết quả của 14 script ở trên cho thấy sự khác biệt như sau:

| Phương pháp | Cách học | Ưu điểm (qua bài chạy) | Hạn chế (qua bài chạy) |
|-------------|----------|------------------------|------------------------|
| Hồi quy tuyến tính / logistic (01, 03) | Tìm hệ số của hàm tuyến tính | Dễ giải thích hệ số; huấn luyện nhanh | Ranh giới tuyến tính: trên moons chỉ đạt 0.908 (bài 11) |
| k-NN (04) | Không huấn luyện, bỏ phiếu theo láng giềng gần nhất | Đơn giản, chính xác cao trên Iris (0.978) | Phải lưu toàn bộ dữ liệu, mỗi lần dự đoán tính khoảng cách tới mọi mẫu |
| Cây quyết định (05) | Chia dữ liệu bằng các ngưỡng | Cho luật NẾU–THÌ dễ đọc | Kém chính xác hơn trên Iris (0.933) và moons (0.908) |
| k-means (06) | Học không giám sát, không cần nhãn | Tìm được 3 nhóm khách hàng khớp với dữ liệu sinh | Phải chọn trước số cụm k |
| Q-learning (07) | Học tăng cường từ phần thưởng | Học chính sách tránh bẫy mà không cần dữ liệu có nhãn | Cần rất nhiều lượt thử (2000 episode cho lưới 4x4) |
| Perceptron (08) | Một nơron, luật cập nhật đơn giản | Học được AND, OR | Không học được XOR (0.50) |
| MLP (10, 11, 12) | Nhiều lớp, lan truyền ngược | Giải được XOR, nhận dạng chữ số (0.976) | Dễ học thuộc (train 1.000 so với test 0.976), khó giải thích |

Tóm lại: phân loại có nhãn (k-NN, cây, logistic, MLP) khác gom nhóm không nhãn (k-means) và học tăng cường (Q-learning). Trong các mô hình có nhãn, mô hình càng linh hoạt (MLP) thì càng dễ học thuộc dữ liệu huấn luyện, và bài 14 cho thấy điều chuẩn như weight decay giúp giảm khoảng cách train–test.

### Thảo luận

**1. Khi nào nên dùng hệ chuyên gia thay vì học máy?**
Hệ chuyên gia (luật do con người viết) phù hợp khi:
- Tri thức đã rõ ràng và viết được thành luật, ví dụ quy trình nghiệp vụ, tuân thủ quy định, tính thuế.
- Có ít hoặc không có dữ liệu huấn luyện (với học máy thì không đủ để học).
- Cần giải thích được từng quyết định, hoặc phải đảm bảo kết quả luôn đúng (an toàn, pháp lý, y tế).
- Quy tắc ít thay đổi theo thời gian.

Học máy phù hợp hơn khi luật quá phức tạp hoặc không viết ra được (nhận dạng chữ số như bài 12, nhận dạng ảnh, giọng nói), khi có nhiều dữ liệu, hoặc khi quy luật thay đổi và cần mô hình học lại. Bài 05 là một ví dụ ở giữa: cây quyết định tự học ra luật NẾU–THÌ từ dữ liệu, kết hợp được khả năng giải thích của hệ luật với việc học từ dữ liệu.

**2. Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?**
- *Nhiều dữ liệu:* mạng sâu có rất nhiều tham số, nên rất linh hoạt và dễ học thuộc dữ liệu huấn luyện nếu dữ liệu ít. Bài 12 cho thấy dấu hiệu này: train 1.000, test 0.976. Bài 14 cho thấy không điều chuẩn thì khoảng cách train–test là 0.056. Dữ liệu càng nhiều thì mạng càng học được quy luật chung thay vì học thuộc.
- *Năng lực tính toán lớn:* mỗi lần huấn luyện phải lặp qua dữ liệu nhiều epoch, mỗi epoch gồm lan truyền tới, lan truyền ngược và cập nhật mọi tham số (như bài 09 và 10, nhưng với hàng triệu tham số). Chi phí tăng theo số tham số nhân với lượng dữ liệu. Phép tính chủ yếu là nhân ma trận và tích chập (bài 13), nên thường chạy trên GPU.

(Hai câu trả lời trên dựa trên kiến thức chung của môn học và các kết quả chạy ở trên. Bạn nên đối chiếu với nội dung bài giảng của thầy cô và diễn đạt lại theo ý mình.)

## Lưu ý

- Các tập kiểm tra khá nhỏ (15 mẫu ở bài 03, 45 mẫu ở bài 04–05) nên chênh lệch vài phần trăm giữa các mô hình chưa đủ để kết luận chắc chắn.
- Phần "Bài tập trong slide" dựa trên slide "Thảo luận và hoạt động" (ảnh chụp bạn gửi). Mình chưa xem toàn bộ slide nên có thể còn yêu cầu khác ở các slide khác.
- `code/15_report_figs.py` (vẽ hình trong `figures/`) và `code/16_iris_knn_mlp.py` (hoạt động Iris) là hai script mình thêm vào.
