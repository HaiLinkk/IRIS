# IRISproj – Hướng dẫn chạy mô hình nhận dạng mống mắt (Iris)

Tài liệu này hướng dẫn **từng bước** cách chạy các mô hình trong dự án, kèm theo những **lỗi hay gặp và cách sửa**.

---

## 1. Tổng quan dự án

Dự án gồm 3 bước nối tiếp nhau (pipeline):

```
Ảnh mắt gốc ──► [1] Phát hiện mắt ──► [2] Phân đoạn mống mắt ──► [3] Nhận dạng (so khớp 2 mống mắt)
               (Haar Cascade)         (U-Net)                     (Siamese Network – ConvMixer)
               ảnh 384x384            ảnh ROI 200x200             "cùng người" / "khác người"
```

| Bước | Thư mục / file | Mô hình | Kết quả đạt được |
|---|---|---|---|
| 1. Phát hiện mắt | `Code/pycharm/Iris_detection/iris_detection.py` | Haar Cascade (OpenCV) | Cắt vùng mắt, resize 384x384 |
| 2. Phân đoạn mống mắt | `Code/pycharm/Iris_segmentation/iris_segmentation_u_net.py` | U-Net (PyTorch) | Test IoU = 0.953, Dice = 0.983 |
| 3. Nhận dạng | `Code/pycharm/Iris_recognition_siamese/*.ipynb` và `Code/Kaggle/siameseConVMixer_*.ipynb` | Siamese + ConvMixer | Accuracy tốt nhất trên test = **0.96807** |

Các notebook thử nghiệm khác (chỉ để so sánh, không bắt buộc chạy):
- `Code/Kaggle/siamese_STN_ResNet_EfficientNet_Train.ipynb` – Siamese dùng STN + SE-ResNeXt / EfficientNet
- `Code/Kaggle/siameseCaformer18_train.ipynb` – Siamese dùng CAFormer-S18

### Cấu trúc thư mục

```
Code/
├── Kaggle/                                   # Notebook chạy trên Kaggle (có GPU)
│   ├── iris-u-net (1).ipynb                  # Huấn luyện U-Net phân đoạn
│   ├── siameseConVMixer_Train.ipynb          # Huấn luyện Siamese ConvMixer  (mô hình chính)
│   ├── siameseConVMixer_Value.ipynb          # Đánh giá/demo Siamese ConvMixer đã huấn luyện
│   ├── siamese_STN_ResNet_EfficientNet_Train.ipynb
│   └── siameseCaformer18_train.ipynb
└── pycharm/                                  # Code chạy trên máy cá nhân (CPU là đủ)
    ├── Iris_detection/
    │   ├── iris_detection.py
    │   ├── haarcascade_eye.xml               # File cascade phát hiện mắt
    │   └── S2001L01.jpg                      # Ảnh mẫu
    ├── Iris_segmentation/
    │   ├── iris_segmentation_u_net.py        # Chạy U-Net trên 1 ảnh
    │   ├── main.py                           # Hàm hậu xử lý (làm mờ mask, cắt ROI)
    │   ├── model_30.rar                      # Trọng số U-Net (CẦN GIẢI NÉN)
    │   └── data_iris/from_detec/S1007R08.jpg # Ảnh đầu vào mẫu
    └── Iris_recognition_siamese/
        ├── model-0-96807.ipynb               # Huấn luyện (bản đã chạy, acc 0.96807)
        └── model-96807-val.ipynb             # Nạp mô hình tốt nhất + demo so khớp
```

---

## 2. Cài đặt môi trường (chạy trên máy cá nhân)

### Bước 2.1 – Cài Python

- Khuyến nghị **Python 3.10** (các notebook được chạy trên Kaggle với Python 3.10.13).
- Tải tại https://www.python.org/downloads/ → khi cài **nhớ tick "Add Python to PATH"**.
- Kiểm tra: mở PowerShell / CMD, gõ:
  ```bash
  python --version
  ```

### Bước 2.2 – Tạo môi trường ảo (khuyến nghị)

Mở PowerShell tại thư mục `Code` (thư mục chứa file README này):

```bash
python -m venv venv
venv\Scripts\activate
```

> Nếu PowerShell báo lỗi *"running scripts is disabled"*, chạy lệnh sau một lần rồi thử lại:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Sau khi kích hoạt, đầu dòng lệnh sẽ có chữ `(venv)`.

### Bước 2.3 – Cài thư viện

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python numpy matplotlib pillow tqdm albumentations torchmetrics segmentation-models-pytorch einops scipy pandas jupyter
```

> - Dòng đầu cài PyTorch bản **CPU** (nhẹ, đủ để chạy demo). Nếu máy có GPU NVIDIA, lấy lệnh cài phù hợp tại https://pytorch.org/get-started/locally/.
> - **Không** cài `opencv-python-headless`, vì bản đó không có `cv2.imshow` (không mở được cửa sổ hiển thị ảnh).

---

## 3. Chạy từng bước

> ⚠️ **Quy tắc quan trọng nhất:** các file `.py` dùng **đường dẫn tương đối** (ví dụ `'haarcascade_eye.xml'`, `'model_ep_30.pth'`). Vì vậy **phải `cd` vào đúng thư mục chứa file** rồi mới chạy, nếu không sẽ bị lỗi không tìm thấy file.

### Bước 3.1 – Phát hiện mắt (Iris_detection)

1. **Sửa đường dẫn ảnh** trong `iris_detection.py` (dòng 8). Hiện tại code trỏ tới `CASIA-Iris-Lamp/001/L/S2001L01.jpg` – thư mục này **không có** trong dự án. Sửa thành ảnh mẫu có sẵn:
   ```python
   img = cv2.imread('S2001L01.jpg')
   ```
2. Chạy:
   ```bash
   cd Code\pycharm\Iris_detection
   python iris_detection.py
   ```
3. Kết quả: một cửa sổ hiện ảnh mắt đã cắt (384x384) và file `S2001L01_detec.jpg` được lưu ra. **Nhấn phím bất kỳ** trên cửa sổ ảnh để đóng.

> Lưu ý: nếu Haar Cascade phát hiện nhiều "mắt", file `S2001L01_detec.jpg` sẽ bị ghi đè bởi vùng cuối cùng. Nếu không phát hiện được mắt nào thì sẽ không hiện gì – thử ảnh khác hoặc chỉnh tham số `detectMultiScale(gray, 1.1, 5)`.

### Bước 3.2 – Phân đoạn mống mắt bằng U-Net (Iris_segmentation)

1. **Giải nén `model_30.rar`** (dùng WinRAR hoặc 7-Zip) ngay trong thư mục `Iris_segmentation`. Sau khi giải nén phải có file **`model_ep_30.pth`** nằm cạnh `iris_segmentation_u_net.py`.
   - Nếu file sau giải nén có tên khác, đổi tên thành `model_ep_30.pth` hoặc sửa dòng 100 trong `iris_segmentation_u_net.py`.
2. Đặt ảnh cần phân đoạn (định dạng **`.jpg`**) vào `data_iris/from_detec/`. Hiện đã có sẵn `S1007R08.jpg`. Code chỉ xử lý **ảnh đầu tiên** trong thư mục này (`test_dataset[0]`).
   - Có thể dùng ảnh `S2001L01_detec.jpg` sinh ra ở Bước 3.1 bằng cách copy vào đây.
3. Chạy:
   ```bash
   cd Code\pycharm\Iris_segmentation
   python iris_segmentation_u_net.py
   ```
4. Kết quả: 2 cửa sổ – `iris` (ảnh gốc) và `iris_seg` (vùng mống mắt đã tách, 200x200). Nhấn phím bất kỳ để đóng.

> Chạy trên CPU mất vài giây. Code đã dùng `map_location=cpu` nên **không cần GPU**.

### Bước 3.3 – Nhận dạng bằng Siamese ConvMixer

Phần này được viết bằng **Jupyter Notebook** và dùng đường dẫn Kaggle (`/kaggle/input/...`). Cách dễ nhất là **chạy trên Kaggle** (mục 4). Nếu muốn chạy trên máy cá nhân:

1. Chuẩn bị dữ liệu ROI theo cấu trúc `ImageFolder` (mỗi thư mục con là **một người/một mắt**):
   ```
   ROI_output/
   ├── train/
   │   ├── S1001L/  S1001L01.jpg, S1001L02.jpg, ...
   │   ├── S1001R/  ...
   │   └── ...
   └── test/
       ├── S1001L/ ...
       └── ...
   ```
2. Chuẩn bị file trọng số đã huấn luyện `best_model.pt` (bản trên Kaggle tên là `best_model (6).pt` trong model `model_96807`). **File này không có trong thư mục dự án** → phải tải từ Kaggle về (tab *Output* của notebook huấn luyện, hoặc mục *Models* của tài khoản Kaggle).
3. Mở notebook:
   ```bash
   jupyter notebook
   ```
   rồi mở `Code/pycharm/Iris_recognition_siamese/model-96807-val.ipynb`.
4. Sửa các đường dẫn trong notebook:
   ```python
   folder_dataset_train = datasets.ImageFolder(root="ROI_output/train")   # thay cho /kaggle/input/roi-output2/ROI_output/train
   folder_dataset_test  = datasets.ImageFolder(root="ROI_output/test")
   model = torch.load('best_model.pt', map_location='cpu', weights_only=False)
   ```
5. Xoá hoặc comment các dòng không cần thiết (xem mục 5 – lỗi hay gặp): `import imp`, `import tensorflow as tf`.
6. Chạy lần lượt từng cell từ trên xuống (**Shift + Enter**) hoặc menu *Run → Run All Cells*.
7. Kết quả:
   - Cell `On_Testset(...)` in ra độ chính xác trên tập test (khoảng 0.95 – 0.97).
   - Cell cuối cùng hiển thị một ảnh test, một ảnh **cùng nhãn** và 4 ảnh **khác nhãn** kèm **Dissimilarity** (khoảng cách). Khoảng cách **< 0.5 ⇒ cùng người**, **≥ 0.5 ⇒ khác người**.

---

## 4. Chạy trên Kaggle (khuyến nghị cho huấn luyện)

Các notebook trong `Code/Kaggle/` và `Code/pycharm/Iris_recognition_siamese/` được viết để chạy trên Kaggle.

1. Đăng nhập https://www.kaggle.com → **Create → New Notebook** → **File → Import Notebook** → chọn file `.ipynb`.
2. Cột bên phải:
   - **Session options → Accelerator → GPU** (P100 hoặc T4) – bắt buộc khi huấn luyện.
   - **Internet → On** (để chạy được `!pip install ...`). Phải xác minh số điện thoại tài khoản Kaggle mới bật được Internet.
3. **Add Input** (nút *+ Add Input*) để thêm dữ liệu. Notebook cần đúng các dataset sau (tên phải khớp với đường dẫn trong code, nếu khác thì sửa đường dẫn):

   | Notebook | Đường dẫn dữ liệu trong code |
   |---|---|
   | `iris-u-net (1).ipynb` | `/kaggle/input/iris-segmentation/data_iris/data_iris/{train,test}` (ảnh `.jpg`) và `/kaggle/input/iris-segmentation/results/results` (mask `.png`, **cùng tên** với ảnh) |
   | `siameseConVMixer_Train.ipynb`, `model-0-96807.ipynb` | `/kaggle/input/roi-output2/ROI_output/{train,test}` |
   | `siameseConVMixer_Value.ipynb`, `model-96807-val.ipynb` | như trên + model `/kaggle/input/model_96807/pytorch/model_96807/1/best_model (6).pt` |
   | `siamese_STN_ResNet_EfficientNet_Train.ipynb`, `siameseCaformer18_train.ipynb` | `/kaggle/input/roi-output/ROI_output/{train,test}` (CAFormer cần thêm trọng số `caformer_s18_in21ft1k.pth`) |

   > Mẹo: sau khi thêm input, chạy cell đầu tiên (`os.walk('/kaggle/input')`) để xem đường dẫn thực tế rồi sửa code cho khớp.
4. Bấm **Run All**, hoặc **Save Version → Save & Run All (Commit)** để chạy nền (tắt trình duyệt vẫn chạy).
5. File sinh ra (`best_model.pt`, `best_model_epoch_XX.pth`, ...) nằm trong `/kaggle/working/` → xem và tải về ở tab **Output**.

---

## 5. Những điều cần lưu ý / lỗi hay gặp

| Lỗi / hiện tượng | Nguyên nhân | Cách sửa |
|---|---|---|
| `error: (-215:Assertion failed) !_src.empty()` ở `cv2.cvtColor` | `cv2.imread` không đọc được ảnh (sai đường dẫn) – `imread` **không báo lỗi** mà trả về `None` | Kiểm tra đường dẫn ảnh, `cd` đúng thư mục (xem Bước 3.1) |
| `FileNotFoundError: model_ep_30.pth` | Chưa giải nén `model_30.rar` hoặc chạy sai thư mục | Giải nén và `cd Code\pycharm\Iris_segmentation` trước khi chạy |
| `ModuleNotFoundError: No module named 'main'` | Chạy `iris_segmentation_u_net.py` từ thư mục khác | `cd` vào `Iris_segmentation` rồi mới chạy |
| `ModuleNotFoundError: No module named 'imp'` | Module `imp` đã bị xoá từ **Python 3.12** | Xoá dòng `import imp` (không được dùng) hoặc dùng Python 3.10 |
| Lỗi liên quan `tensorflow` | Notebook có `import tensorflow as tf` nhưng không dùng | Xoá dòng đó |
| `_pickle.UnpicklingError: Weights only load failed` khi `torch.load(...best_model.pt)` | Từ **PyTorch 2.6**, `torch.load` mặc định `weights_only=True`, còn mô hình được lưu cả đối tượng (`torch.save(model, ...)`) | Dùng `torch.load(path, map_location='cpu', weights_only=False)` |
| `AttributeError: Can't get attribute 'SiameseNetwork'` khi load `best_model.pt` | Mô hình được lưu nguyên đối tượng nên **phải định nghĩa lại class** trước khi load | Chạy các cell định nghĩa `convMixerLayer`, `SiameseNetwork` trước cell `torch.load` (giữ đúng thứ tự cell) |
| `RuntimeError: Attempting to deserialize object on a CUDA device` | Mô hình được lưu khi chạy GPU, máy hiện tại không có GPU | Thêm `map_location='cpu'` vào `torch.load` |
| `cv2.imshow` báo lỗi / không hiện cửa sổ trên Kaggle, Colab | Môi trường server không có màn hình | Trên notebook dùng `matplotlib.pyplot.imshow` thay cho `cv2.imshow` |
| Accuracy mỗi lần chạy mỗi khác (0.958, 0.968, ...) | `SiameseNetworkDataset` ghép cặp ảnh **ngẫu nhiên** mỗi lần | Bình thường. Muốn cố định thì đặt `random.seed(0)`, `torch.manual_seed(0)` ở đầu notebook |
| `DataLoader` treo / lỗi `num_workers` trên Windows | Windows xử lý đa tiến trình khác Linux | Đổi `num_workers=2` thành `num_workers=0` |
| Cell tính `mean`, `std` chạy rất lâu | Code duyệt **toàn bộ** tập train để tính mean/std | Bình thường, chờ hoặc thay bằng giá trị cố định |
| Huấn luyện quá lâu | ConvMixer huấn luyện 1000 epoch (tốt nhất ở epoch 874); Kaggle giới hạn ~12 giờ/phiên | Giảm số epoch để thử, hoặc dùng *Save & Run All* để chạy nền |

### Lưu ý thêm

- **Không có GPU vẫn chạy được** Bước 3.1, 3.2 và phần đánh giá/demo của Bước 3.3. Chỉ **huấn luyện** mới cần GPU (nên dùng Kaggle).
- Ảnh đưa vào nhận dạng phải là **ảnh ROI mống mắt đã phân đoạn** (đầu ra của Bước 3.2), không phải ảnh mắt gốc.
- Ngưỡng quyết định cùng/khác người là **khoảng cách 0.5** (trong hàm `On_Testset`). Có thể thay đổi để cân bằng giữa nhận nhầm và từ chối nhầm.
- Khi báo cáo với giảng viên, các con số chính:
  - U-Net phân đoạn: **IoU = 0.953**, **Dice = 0.983** trên tập test.
  - Siamese ConvMixer: **Accuracy = 0.96807** (epoch 874).

---

## 6. Tóm tắt nhanh (chạy demo trong 5 phút)

```bash
# 1. Cài đặt (một lần)
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python numpy matplotlib pillow tqdm albumentations torchmetrics segmentation-models-pytorch einops scipy pandas jupyter

# 2. Phát hiện mắt  (nhớ sửa dòng 8 thành cv2.imread('S2001L01.jpg'))
cd Code\pycharm\Iris_detection
python iris_detection.py

# 3. Phân đoạn mống mắt  (nhớ giải nén model_30.rar trước)
cd ..\Iris_segmentation
python iris_segmentation_u_net.py

# 4. Nhận dạng: mở model-96807-val.ipynb trên Kaggle (hoặc Jupyter) và Run All
```
