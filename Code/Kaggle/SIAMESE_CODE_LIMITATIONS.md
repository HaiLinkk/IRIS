# Hạn chế của `siameseConVMixer_Train_Colab.ipynb`

Notebook Colab hiện tại giữ nguyên ý tưởng và quy trình của notebook gốc để có thể chạy trước. Các vấn đề dưới đây cần được sửa dần để kết quả có giá trị đánh giá tốt hơn.

## Thứ tự ưu tiên sửa

### 1. Test set đang được dùng để chọn model

Cell 19 đánh giá test sau mỗi epoch và lưu model có test accuracy cao nhất. Như vậy test set tham gia vào quá trình lựa chọn model, gây rò rỉ dữ liệu.

Quy trình đúng nên là:

```text
Train -> chọn model và threshold bằng Validation -> đánh giá Test đúng một lần
```

Đây là vấn đề cần sửa đầu tiên.

### 2. Các cặp test thay đổi sau mỗi lần đánh giá

`SiameseNetworkDataset.__getitem__()` sinh cặp ngẫu nhiên. Vì vậy mỗi epoch được đánh giá trên một tập cặp khác nhau, khiến accuracy giữa các epoch không hoàn toàn so sánh được.

Cần tạo trước danh sách validation pair và test pair, lưu ra CSV, rồi sử dụng cố định trong toàn bộ thí nghiệm.

### 3. Positive pair có thể dùng cùng một file hai lần

Khi tạo cặp cùng lớp, code chỉ kiểm tra hai ảnh có cùng class. `img0` và `img1` có thể là cùng một file, đặc biệt ở những class chỉ có một ảnh. Đây là cặp quá dễ và có thể làm kết quả cao giả tạo.

Cần yêu cầu hai đường dẫn khác nhau và chỉ tạo genuine pair từ class có ít nhất hai ảnh.

### 4. Khoảng cách khi train và test không thống nhất

Contrastive Loss đang dùng khoảng cách Euclidean L2, trong khi biến `distance` dùng lúc test được khai báo với `p=1`, tức khoảng cách L1.

Cần thống nhất L2 ở cả train, validation và test.

### 5. Threshold 0.5 chưa được hiệu chỉnh

Cell 18 dùng threshold cố định `0.5`. Giá trị này chưa chắc phù hợp với embedding học được.

Cần chọn threshold trên validation set, ví dụ tại điểm EER hoặc theo FAR mục tiêu, sau đó giữ nguyên threshold đó khi đánh giá test.

### 6. Optimizer được tạo lại sau mỗi epoch

Cell 19 khởi tạo `Adam` bên trong vòng lặp epoch. Trạng thái momentum của Adam bị xóa sau mỗi epoch, làm giảm hiệu quả tối ưu.

Cần tạo optimizer một lần trước vòng lặp train.

### 7. Chưa có early stopping và scheduler

Notebook đặt 999 epoch nhưng không có early stopping. Quá trình train có thể overfit, tốn thời gian và dễ bị Colab ngắt phiên.

Cần thêm early stopping dựa trên validation EER và `ReduceLROnPlateau` hoặc scheduler tương đương.

### 8. Mean và standard deviation chưa được tính đúng cách

Cell 16 tính thống kê qua `siamese_dataset`, trong khi dataset chọn ảnh ngẫu nhiên và áp dụng augmentation. Vì vậy mỗi ảnh train không được bảo đảm xuất hiện đúng một lần trong phép tính.

Cần duyệt trực tiếp toàn bộ file ảnh train bằng transform xác định, không augmentation.

### 9. Cách tính mean/std tốn bộ nhớ

Toàn bộ ảnh được stack vào một tensor. Dataset hiện tại có thể vẫn chạy, nhưng phương pháp này không mở rộng tốt khi dữ liệu tăng.

Cần tính tổng pixel và tổng bình phương pixel theo từng ảnh hoặc từng batch.

### 10. Augmentation chưa phù hợp hoàn toàn với ảnh mống mắt

`RandomVerticalFlip` tạo mắt lộn ngược, ít tương ứng với dữ liệu thực tế. `saturation` và `hue` gần như không có tác dụng vì ảnh được chuyển sang grayscale.

Nên thử rotation nhỏ, translation nhỏ, scale nhẹ, brightness và contrast; sau đó làm ablation study để chứng minh tác dụng.

### 11. Embedding chỉ có hai chiều

Embedding 2 chiều dễ trực quan hóa nhưng có thể không đủ khả năng biểu diễn đặc trưng mống mắt.

Nên so sánh các kích thước 2, 32, 64 và 128 trên cùng validation protocol.

### 12. Chỉ báo cáo accuracy

Accuracy chưa đủ cho nhận diện sinh trắc học. Cần bổ sung:

- ROC curve và ROC-AUC.
- EER.
- FAR và FRR.
- Precision, Recall và F1-score.
- Genuine/impostor score distributions.
- Threshold được chọn trên validation set.

### 13. Model đang được lưu dưới dạng toàn bộ đối tượng

`torch.save(model, ...)` phụ thuộc vào mã định nghĩa class và phiên bản PyTorch lúc load.

Nên lưu checkpoint gồm:

- `model_state_dict`.
- `optimizer_state_dict`.
- Epoch.
- Cấu hình model.
- Mean và standard deviation.
- Threshold.
- Validation metrics.

### 14. Chưa cố định seed

Python, NumPy, PyTorch và DataLoader chưa được cố định seed. Kết quả có thể thay đổi giữa các lần chạy.

Cần cố định seed và ghi seed vào checkpoint cũng như báo cáo.

### 15. `HybridModel` không được sử dụng

Các cell cài `einops` và định nghĩa `HybridModel`, nhưng model được train thực tế là `SiameseNetwork`. Phần này làm notebook dài và có thể khiến người đọc hiểu nhầm kiến trúc cuối cùng.

Sau khi xác nhận không dùng HybridModel, nên xóa các cell liên quan hoặc tách thành một thí nghiệm riêng.

### 16. Test DataLoader dùng batch size 1

Batch size 1 làm đánh giá chậm. Sau khi chuyển sang fixed-pair dataset, có thể dùng batch size 32 hoặc 64.

## Lộ trình sửa đề xuất

1. Tạo fixed validation/test pairs và loại bỏ cặp trùng file.
2. Dùng validation để chọn model và threshold; chỉ test một lần.
3. Thống nhất khoảng cách L2.
4. Chuyển optimizer ra ngoài vòng lặp; thêm scheduler và early stopping.
5. Sửa cách tính mean/std và augmentation.
6. Lưu checkpoint bằng `state_dict`.
7. Bổ sung ROC-AUC, EER, FAR, FRR, F1 và score distributions.
8. So sánh các kích thước embedding và ghi lại ablation study.
