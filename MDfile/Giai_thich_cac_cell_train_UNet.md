# Giải thích từng cell trong notebook huấn luyện U-Net phân đoạn mống mắt

## 1. Mục đích của notebook

Notebook này dùng ảnh gốc từ bộ CASIA-Iris-Interval và mask chuẩn từ IRISSEG-EP để huấn luyện mô hình U-Net phân đoạn vùng mống mắt.

Đầu vào gồm:

- Ảnh mắt CASIA-Iris-Interval định dạng JPG.
- Mask chuẩn IRISSEG-EP của OperatorA định dạng TIFF.

Đầu ra chính gồm:

- Mô hình U-Net tốt nhất theo Validation IoU.
- Mô hình của epoch cuối cùng.
- Lịch sử huấn luyện theo từng epoch.
- Kết quả đánh giá trên tập test.
- Biểu đồ loss, Dice và IoU.
- Hình so sánh mask chuẩn với mask dự đoán.

Quy trình tổng quát:

Ảnh CASIA và mask IRISSEG-EP → ghép cặp → chia train/validation/test → tiền xử lý → huấn luyện U-Net → chọn model tốt nhất → đánh giá test → hiển thị kết quả.

---

## Cell 1 – Cài đặt và import thư viện

Cell này chuẩn bị môi trường chạy cho toàn bộ notebook.

Các nhiệm vụ chính:

- Cài Albumentations để biến đổi đồng thời ảnh và mask.
- Import OpenCV, NumPy, Pandas, Matplotlib và PyTorch.
- Import Dataset và DataLoader để đọc dữ liệu theo batch.
- Đặt seed cố định nhằm giúp việc chia dữ liệu và một số thao tác ngẫu nhiên có thể tái lập.
- Kiểm tra CUDA và lựa chọn GPU nếu Colab đã được bật GPU.

Kết quả cần kiểm tra:

- CUDA phải ở trạng thái khả dụng nếu muốn train bằng GPU.
- Thiết bị sử dụng nên là `cuda`.
- Colab thường hiển thị tên GPU như Tesla T4.

Nếu thiết bị là CPU, cần vào phần cấu hình runtime của Colab và bật GPU trước khi train.

---

## Cell 2 – Kết nối Google Drive

Cell này gắn Google Drive vào phiên Colab.

Mục đích:

- Đọc CASIA-Iris-Interval và IRISSEG-EP Masks đã tải lên Drive.
- Lưu checkpoint để không mất model khi Colab ngắt kết nối.
- Lưu lịch sử train, biểu đồ và kết quả test.

Sau khi chạy, người dùng cần cấp quyền truy cập Google Drive. Dữ liệu Drive sẽ xuất hiện trong thư mục `/content/drive/MyDrive`.

---

## Cell 3 – Khai báo đường dẫn dữ liệu

Cell này xác định vị trí của:

- Thư mục CASIA-Iris-Interval.
- Thư mục mask `casia4i` của IRISSEG-EP.
- Thư mục dùng để lưu model và kết quả.

Notebook giả định dữ liệu nằm trong thư mục `IRIS` trên Google Drive. Nếu người dùng đặt dữ liệu trong `IRIS/Dataset` hoặc một vị trí khác, cần sửa thư mục gốc tại cell này.

Cell thực hiện kiểm tra sự tồn tại của các thư mục. Nếu đường dẫn sai, notebook dừng ngay bằng lỗi FileNotFoundError. Việc dừng sớm giúp tránh train với dữ liệu rỗng hoặc đường dẫn không chính xác.

---

## Cell 4 – Sao chép dữ liệu vào ổ tạm của Colab

Đọc hàng nghìn file nhỏ trực tiếp từ Google Drive thường chậm. Cell này sao chép ảnh và mask vào ổ đĩa tạm của phiên Colab.

Mục đích:

- Giảm thời gian đọc dữ liệu trong mỗi epoch.
- Giúp GPU không phải chờ dữ liệu quá lâu.
- Tăng tốc đáng kể quá trình huấn luyện.

Cell kiểm tra số ảnh và mask đã có trong ổ tạm. Nếu chưa đủ, nó mới sao chép từ Drive.

Kết quả mong đợi với dữ liệu đã kiểm tra:

- 2.639 ảnh CASIA JPG.
- 2.639 mask OperatorA TIFF.

Dữ liệu trong ổ tạm sẽ mất khi phiên Colab kết thúc. Model và kết quả vẫn an toàn vì được lưu vào Drive.

---

## Cell 5 – Ghép ảnh CASIA với mask OperatorA

Mỗi ảnh CASIA cần được ghép với đúng mask chuẩn.

Ví dụ:

- Ảnh: S1001L01.jpg.
- Mask: OperatorA_S1001L01.tiff.

Cell loại bỏ tiền tố `OperatorA_` khỏi tên mask để tìm tên ảnh tương ứng.

Ngoài đường dẫn ảnh và mask, cell còn tách:

- Mã người, ví dụ S1001.
- Bên mắt, gồm L hoặc R.
- Tên mẫu ảnh.

Cell cũng phát hiện ảnh thiếu mask. Nếu có bất kỳ ảnh nào không tìm được mask, notebook dừng để tránh dữ liệu huấn luyện bị sai.

Kết quả đúng:

- Số ảnh: 2.639.
- Số mask OperatorA: 2.639.
- Số cặp ghép thành công: 2.639.
- Số mask bị thiếu: 0.

Chỉ OperatorA được sử dụng để mỗi ảnh có đúng một nhãn chuẩn. OperatorB có thể dùng trong một thí nghiệm riêng về độ thống nhất giữa hai người gán nhãn.

---

## Cell 6 – Chia train, validation và test

Cell này chia dữ liệu theo người với tỷ lệ:

- 80% số người cho tập train.
- 10% số người cho tập validation.
- 10% số người cho tập test.

Việc chia theo người giúp toàn bộ ảnh của một người chỉ xuất hiện trong một tập. Cách này tránh việc ảnh của cùng một người vừa xuất hiện trong train vừa xuất hiện trong test.

Vai trò của từng tập:

- Train: cập nhật trọng số U-Net.
- Validation: theo dõi khả năng tổng quát hóa và chọn model tốt nhất.
- Test: chỉ dùng để đánh giá cuối cùng sau khi đã chọn model.

Cell kiểm tra ba nhóm người không bị trùng nhau và lưu danh sách chia dữ liệu thành file `segmentation_split.csv` trên Drive. File này giúp tái hiện đúng thí nghiệm trong các lần chạy sau.

---

## Cell 7 – Khai báo phép biến đổi dữ liệu

Cell này định nghĩa cách tiền xử lý ảnh và mask trước khi đưa vào U-Net.

Ảnh train được:

- Resize về 384 × 384 pixel.
- Lật ngang ngẫu nhiên.
- Thay đổi nhẹ độ sáng và tương phản.
- Làm mờ nhẹ với xác suất nhỏ.
- Chuẩn hóa theo mean và standard deviation của ImageNet.
- Chuyển thành tensor PyTorch.

Mask được resize đồng thời với ảnh để vẫn giữ đúng vị trí tương ứng.

Ảnh validation và test chỉ được resize, chuẩn hóa và chuyển tensor. Không dùng augmentation cho validation và test vì cần đánh giá trên dữ liệu ổn định.

Kích thước 384 × 384 là đầu vào của U-Net. Kích thước ROI 200 × 200 chỉ được tạo ở giai đoạn sau khi đã phân đoạn xong.

---

## Cell 8 – Định nghĩa IrisSegmentationDataset

Cell này định nghĩa cách PyTorch đọc một mẫu dữ liệu.

Với mỗi chỉ số, Dataset thực hiện:

1. Lấy đường dẫn ảnh và mask tương ứng.
2. Đọc ảnh màu bằng OpenCV.
3. Đọc mask dưới dạng ảnh xám.
4. Chuyển ảnh từ BGR sang RGB.
5. Chuyển mask từ giá trị 0/255 thành 0/1.
6. Áp dụng các phép biến đổi đã khai báo.
7. Đưa mask về dạng một kênh.
8. Trả về ảnh, mask và tên mẫu.

Kích thước đầu ra mong đợi:

- Ảnh: 3 × 384 × 384.
- Mask: 1 × 384 × 384.

Nếu ảnh hoặc mask không đọc được, Dataset báo lỗi thay vì tự tạo mask đen. Điều này ngăn model học từ nhãn sai.

---

## Cell 9 – Tạo dataset và kiểm tra trực quan

Cell này tạo ba đối tượng Dataset:

- Train dataset.
- Validation dataset.
- Test dataset.

Sau đó cell lấy một mẫu train để kiểm tra:

- Tên ảnh.
- Kích thước tensor ảnh.
- Kích thước tensor mask.
- Các giá trị duy nhất trong mask.

Mask hợp lệ chỉ được chứa giá trị 0 và 1.

Cell hiển thị ảnh CASIA cạnh mask chuẩn. Đây là bước kiểm tra rất quan trọng. Chỉ tiếp tục nếu mask bao phủ đúng vùng mống mắt của ảnh tương ứng.

Hàm denormalize trong cell đưa ảnh đã chuẩn hóa về khoảng hiển thị thông thường. Hàm này chỉ phục vụ trực quan hóa và không tham gia huấn luyện.

---

## Cell 10 – Tạo DataLoader

DataLoader gom nhiều mẫu thành một batch để đưa vào GPU.

Notebook sử dụng:

- Batch train có xáo trộn thứ tự ảnh.
- Batch validation và test giữ nguyên thứ tự.
- Pin memory khi có GPU để tăng tốc truyền dữ liệu.
- Worker chạy song song để đọc ảnh.

Batch size ban đầu là 4. Nếu Colab báo CUDA out of memory, nên giảm xuống 2.

Kích thước batch mong đợi:

- Ảnh: batch size × 3 × 384 × 384.
- Mask: batch size × 1 × 384 × 384.

---

## Cell 11 – Định nghĩa kiến trúc U-Net

Cell này xây dựng mô hình U-Net cho bài toán phân đoạn nhị phân.

Nhánh encoder gồm nhiều khối convolution và max pooling. Mỗi lần pooling làm giảm kích thước không gian và tăng số kênh đặc trưng.

Phần bottleneck học đặc trưng ở mức sâu nhất.

Nhánh decoder phóng to đặc trưng và nối với đặc trưng tương ứng từ encoder bằng skip connection. Skip connection giúp khôi phục chi tiết biên của mống mắt.

Lớp cuối tạo một kênh logit cho mỗi pixel:

- Logit dương lớn thể hiện xác suất pixel thuộc vùng mống mắt cao.
- Logit âm lớn thể hiện xác suất pixel thuộc nền cao.

Cell tạo một tensor giả để kiểm tra đầu vào 3 × 384 × 384 có tạo ra đầu ra 1 × 384 × 384 hay không.

---

## Cell 12 – Tính các metric phân đoạn

Cell này chuyển logit thành xác suất bằng sigmoid, sau đó dùng ngưỡng 0,5 để tạo mask nhị phân.

Các metric được tính gồm:

- Dice: mức độ chồng lấp giữa mask dự đoán và mask chuẩn.
- IoU: tỷ lệ giao trên hợp của hai mask.
- Precision: trong các pixel model dự đoán là mống mắt, bao nhiêu pixel đúng.
- Recall: trong các pixel mống mắt thật, model tìm được bao nhiêu.
- Accuracy: tỷ lệ toàn bộ pixel được phân loại đúng.

Dice và IoU là hai metric quan trọng nhất. Accuracy có thể cao dù phân đoạn chưa tốt vì pixel nền thường chiếm tỷ lệ lớn.

---

## Cell 13 – Hàm train một epoch

Cell này định nghĩa toàn bộ quá trình huấn luyện trong một epoch.

Với mỗi batch, hàm thực hiện:

1. Đưa ảnh và mask lên GPU.
2. Xóa gradient cũ.
3. Đưa ảnh qua U-Net để nhận logit.
4. Tính BCEWithLogitsLoss giữa logit và mask chuẩn.
5. Lan truyền ngược.
6. Cập nhật trọng số bằng optimizer.
7. Tính Dice và IoU của batch.
8. Cộng dồn kết quả để tính trung bình toàn epoch.

Mixed precision được sử dụng khi có GPU. Cơ chế này giảm bộ nhớ GPU và thường giúp train nhanh hơn.

Khi chạy, thanh tiến trình hiển thị loss, Dice và IoU hiện tại.

---

## Cell 14 – Hàm validation và test

Cell này định nghĩa quá trình đánh giá model mà không cập nhật trọng số.

Khác với train:

- Model chuyển sang chế độ đánh giá.
- Không tính gradient.
- Không thực hiện backward.
- Không gọi optimizer.

Hàm tính trung bình:

- Loss.
- Dice.
- IoU.
- Precision.
- Recall.
- Accuracy.

Cùng một hàm được dùng cho validation trong quá trình train và test sau khi train xong.

---

## Cell 15 – Cấu hình huấn luyện và checkpoint

Cell này khai báo các file đầu ra:

- `best_unet_casia_operatorA.pth`: checkpoint có Validation IoU cao nhất.
- `last_unet_casia_operatorA.pth`: checkpoint của epoch gần nhất.
- `unet_training_history.csv`: lịch sử metric theo epoch.
- `unet_training_config.json`: cấu hình thí nghiệm.

Cell cũng thiết lập:

- Số epoch tối đa.
- Learning rate.
- Số epoch chờ trước khi early stopping.
- Loss BCEWithLogitsLoss.
- Optimizer Adam.
- Scheduler giảm learning rate khi Validation IoU không cải thiện.
- Mixed precision.

Biến resume training dùng để quyết định train từ đầu hay tiếp tục checkpoint cuối.

Khi train lần đầu, resume phải ở trạng thái False. Nếu Colab bị ngắt sau một số epoch, chạy lại các cell chuẩn bị và đặt resume thành True để tiếp tục từ `last_unet_casia_operatorA.pth`.

---

## Cell 16 – Vòng lặp huấn luyện chính

Đây là cell trực tiếp huấn luyện U-Net.

Trong mỗi epoch, cell thực hiện:

1. Train trên toàn bộ train set.
2. Đánh giá trên validation set.
3. Cập nhật scheduler theo Validation IoU.
4. In kết quả train và validation.
5. So sánh Validation IoU với kết quả tốt nhất trước đó.
6. Lưu checkpoint cuối.
7. Nếu model tốt hơn, lưu checkpoint tốt nhất.
8. Lưu lịch sử vào CSV.
9. Kiểm tra điều kiện early stopping.

Một epoch chạy đúng phải hiển thị tiến trình Training và Validation, sau đó in các metric. Nếu cell chỉ in số epoch liên tiếp mà không có loss, Dice hoặc IoU thì vòng lặp đã bị sai thụt lề và chưa thực sự train.

Model tốt nhất được chọn bằng Validation IoU, không chọn bằng metric trên train set.

---

## Cell 17 – Vẽ biểu đồ huấn luyện

Cell này đọc `unet_training_history.csv` và vẽ ba biểu đồ:

- Train loss và validation loss.
- Train Dice và validation Dice.
- Train IoU và validation IoU.

Biểu đồ giúp phát hiện overfitting:

- Nếu train tiếp tục tốt lên nhưng validation xấu đi, model có dấu hiệu overfitting.
- Nếu cả train và validation đều thấp, model có thể chưa học đủ hoặc dữ liệu có vấn đề.
- Nếu train và validation cùng tăng rồi ổn định, quá trình học tương đối tốt.

Cell lưu biểu đồ thành `unet_training_curves.png` trên Drive.

Cell này chỉ chạy sau khi Cell 16 đã hoàn thành ít nhất một epoch và tạo file lịch sử.

---

## Cell 18 – Load model tốt nhất và đánh giá test

Cell này không sử dụng model của epoch cuối một cách mặc định. Nó tải `best_unet_casia_operatorA.pth`, tức model có Validation IoU cao nhất.

Sau khi load trọng số, model được đánh giá trên test set. Tập test chưa tham gia quá trình cập nhật trọng số hay lựa chọn checkpoint.

Các kết quả được báo cáo gồm:

- Test loss.
- Test Dice.
- Test IoU.
- Test Precision.
- Test Recall.
- Test Accuracy.

Kết quả được lưu vào `unet_test_results.json` để sử dụng trong báo cáo.

Khi viết báo cáo, nên ưu tiên Test Dice và Test IoU, đồng thời ghi rõ cách chia dữ liệu theo người.

---

## Cell 19 – Hiển thị mask dự đoán

Cell này chọn ngẫu nhiên một số ảnh trong test set và hiển thị ba cột:

1. Ảnh CASIA đầu vào.
2. Mask chuẩn IRISSEG-EP OperatorA.
3. Mask do U-Net dự đoán.

Hàm denormalize đưa ảnh về màu có thể quan sát được. Nó không thay đổi dữ liệu dùng để dự đoán.

Cell sử dụng ngưỡng 0,5 để chuyển xác suất thành mask nhị phân.

Hình kết quả được lưu thành `unet_test_predictions.png`. Hình này có thể dùng làm minh họa trong báo cáo để thể hiện trực quan chất lượng phân đoạn.

Cần quan sát các trường hợp:

- Mống mắt được giữ lại đầy đủ.
- Đồng tử được loại bỏ hoặc hiển thị màu đen.
- Vùng ngoài mống mắt được loại bỏ.
- Mí mắt và lông mi có gây sai lệch không.
- Model có tạo mask rỗng hoặc mask chiếm toàn ảnh không.

---

## 2. Ý nghĩa các file đầu ra

### best_unet_casia_operatorA.pth

Checkpoint có Validation IoU cao nhất. Đây là file nên dùng để dự đoán mask, tạo ROI và thực hiện các bước tiếp theo của pipeline.

### last_unet_casia_operatorA.pth

Checkpoint tại epoch cuối cùng đã chạy. File này chủ yếu dùng để tiếp tục train nếu Colab bị ngắt hoặc muốn tăng số epoch.

### segmentation_split.csv

Danh sách ảnh thuộc train, validation hoặc test. File này bảo đảm thí nghiệm có thể được tái lập.

### unet_training_config.json

Lưu kích thước ảnh, batch size, learning rate, số epoch, mean, standard deviation và các thông tin cấu hình khác.

### unet_training_history.csv

Lưu loss và metric của từng epoch. Đây là dữ liệu nguồn để vẽ biểu đồ huấn luyện.

### unet_training_curves.png

Biểu đồ loss, Dice và IoU theo epoch.

### unet_test_results.json

Kết quả đánh giá cuối cùng của model tốt nhất trên test set.

### unet_test_predictions.png

Hình so sánh ảnh gốc, mask chuẩn và mask dự đoán.

---

## 3. Bước tiếp theo sau khi train U-Net

Sau khi U-Net được huấn luyện và kiểm tra thành công, sử dụng `best_unet_casia_operatorA.pth` để:

1. Dự đoán mask cho toàn bộ ảnh CASIA.
2. Áp mask lên ảnh gốc để loại nền.
3. Tìm vùng chứa mống mắt.
4. Crop thành hình vuông.
5. Resize ROI về 200 × 200.
6. Lưu ROI theo từng người và từng mắt.
7. Tạo genuine pairs và impostor pairs.
8. Huấn luyện Siamese ConvMixer.
9. Đánh giá hệ thống nhận diện bằng Accuracy, Precision, Recall, F1, ROC-AUC và EER.

