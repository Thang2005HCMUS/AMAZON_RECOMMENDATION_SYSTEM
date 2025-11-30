

# CSC17104 - PROGRAMMING FOR DATA SCIENCE
## HOMEWORK 2: NUMPY FOR DATA SCIENCE
### Project: Amazon Beauty Recommender System

**Thông tin sinh viên:**
- **Họ tên:** Đoàn Quang Thắng
- **MSSV:** 23122051
- **Lớp:** 23TNT1

---

## 1. Giới thiệu (Introduction)
Trong thương mại điện tử, Hệ thống gợi ý (Recommender System) đóng vai trò then chốt giúp cá nhân hóa trải nghiệm người dùng. Dự án này tập trung xây dựng hệ thống gợi ý cho tập dữ liệu **Amazon Beauty Products**.

**Mục tiêu:**
- Xây dựng hệ thống gợi ý sản phẩm dựa trên lịch sử đánh giá của người dùng.
- **Yêu cầu đặc biệt:** sử dụng thư viện **NumPy** cho toàn bộ quá trình xử lý dữ liệu và tính toán thuật toán (không dùng Pandas, Scikit-learn cho data manipulation).
- Tối ưu hóa hiệu năng tính toán trên dữ liệu lớn.

## 2. Mục lục (Table of Contents)
1. [Giới thiệu](#1-giới-thiệu-introduction)
2. [Dataset](#3-dataset)
3. [Phương pháp (Method)](#4-phương-pháp-method)
4. [Cài đặt (Installation & Setup)](#5-cài-đặt-installation--setup)
5. [Hướng dẫn sử dụng (Usage)](#6-hướng-dẫn-sử-dụng-usage)
6. [Kết quả (Results)](#7-kết-quả-results)
7. [Cấu trúc dự án (Project Structure)](#8-cấu-trúc-dự-án-project-structure)
8. [Thách thức & Giải pháp (Challenges & Solutions)](#9-thách-thức--giải-pháp-challenges--solutions)
9. [Hướng phát triển (Future Improvements)](#10-hướng-phát-triển-future-improvements)
10. [Contributors](#11-contributors)
11. [License](#12-license)

---

## 3. Dataset
- **Tên dữ liệu:** Amazon Product Data (Beauty Category).
- **Nguồn:** [Link dataset nếu có, ví dụ: Amazon Review Data - UCSD]
- **Mô tả đặc trưng (Features):**
  - `User ID`: Mã danh tính người dùng (String).
  - `Product ID`: Mã sản phẩm (ASIN - String).
  - `Rating`: Điểm đánh giá (Float, từ 1.0 đến 5.0).
  - `Timestamp`: Thời điểm đánh giá (Unix Timestamp).
- **Đặc điểm:** Dữ liệu có tính chất "thưa" (Sparse) rất cao (>99.9%), phần lớn người dùng chỉ mua 1-2 sản phẩm.

---

## 4. Phương pháp (Method)

### 4.1. Quy trình xử lý (Data Pipeline)
1. **Data Loading:** Sử dụng `csv.reader` kết hợp `numpy` để đọc dòng chảy (stream) dữ liệu, tránh tràn bộ nhớ.
2. **Preprocessing:**
   - **Iterative Filtering:** Lọc bỏ các User và Item ít tương tác (ngưỡng threshold = 5) để tạo "Dense Core".
   - **Encoding:** Tự cài đặt Label Encoding bằng Dictionary và NumPy để chuyển ID chuỗi sang số nguyên.
3. **Data Splitting:** Chia tập Train/Val/Test theo tỷ lệ 70/15/15 dùng phương pháp **Stratified Split** (đảm bảo mỗi user có mặt trong tập Train).

### 4.2. Thuật toán (Algorithms)
Dự án cài đặt "from scratch" hai thuật toán lõi bằng NumPy:

**a. Item-Based Collaborative Filtering (Cosine Similarity)**
- Nguyên lý: Tìm các sản phẩm tương tự nhau dựa trên vector đánh giá của người dùng.
- Công thức (Vectorized):
  $$Similarity(A, B) = \frac{A \cdot B}{||A|| \times ||B||}$$
- Cài đặt: Sử dụng `np.dot` (hoặc `@`) và `broadcasting` để tính toán song song trên ma trận.

**b. Matrix Factorization (ALS - Alternating Least Squares)**
- Nguyên lý: Phân rã ma trận Rating $R$ thành hai ma trận $P$ (User Factors) và $Q$ (Item Factors).
- Hàm mất mát (Loss Function):
  $$J = \sum (r_{ui} - p_u \cdot q_i^T)^2 + \lambda(||p_u||^2 + ||q_i||^2)$$
- Tối ưu hóa: Sử dụng giải thuật ALS, cố định lần lượt $P$ và $Q$ để giải phương trình đạo hàm bằng 0.

---

## 5. Cài đặt (Installation & Setup)

1. Clone repository:
   ```bash
   git clone https://github.com/Thang2005HCMUS/AMAZON_RECOMMENDATION_SYSTEM.git
   cd AMAZON_RECOMMENDATION_SYSTEM


2.  Tạo môi trường conda (Khuyến nghị):

    ```bash
    conda create -n Amazon_rcm_sys python=3.11 
    conda activate Amazon_rcm_sys 
    ```

3.  Cài đặt thư viện:

    ```bash
    pip install -r requirements.txt
    ```

    *(File requirements.txt bao gồm: numpy, scipy, matplotlib, seaborn, jupyter)*

-----

## 6\. Hướng dẫn sử dụng (Usage)
sau khi kích hoạt conda enviroment , chạy lệnh 
```
jupyter lab 
```

Vui lòng chạy các Jupyter Notebook trong thư mục `notebooks/` theo thứ tự sau:

1.  **`01_Exploration.ipynb`**:
      - Chạy file này để xem thống kê mô tả và biểu đồ phân phối dữ liệu.
2.  **`02_Preprocessing.ipynb`**:
      - Chạy để thực hiện lọc dữ liệu, mã hóa và chia tập Train/Test.
      - **Lưu ý:** Bước này sẽ tạo ra các file `.npz` trong thư mục `data/processed/`.
3.  **`03_Modeling.ipynb`**:
      - Chạy để huấn luyện mô hình và xem kết quả dự đoán.

-----

## 7\. Kết quả (Results)

### Metrics đánh giá

Kết quả thực nghiệm trên tập Test (dữ liệu Amazon Beauty đã lọc):

| Model | RMSE | MAE |
|-------|------|-----|
| Item-Based CF | **2.73** | 2.20  |
| ALS Factorization | **1.43** | 1.12 |


*(ALS cho kết quả tốt hơn nhờ khả năng nắm bắt các đặc trưng ẩn)*

### Trực quan hóa

  - Đã vẽ được biểu đồ phân phối Rating (lệch về 5 sao).
  - Biểu đồ Long-tail cho thấy rõ sự chênh lệch lớn về độ phổ biến của sản phẩm.

-----

## 8\. Cấu trúc dự án (Project Structure)

```text
Project_Recommender/
├── data/
│   ├── raw/                # Dữ liệu thô (Beauty.csv)
│   └── processed/          # Dữ liệu đã xử lý (.npz, .npy)
├── notebooks/
│   ├── 01_Exploration.ipynb   # Khám phá dữ liệu
│   ├── 02_Preprocessing.ipynb # Tiền xử lý & Lưu file
│   └── 03_Modeling.ipynb      # Huấn luyện & Đánh giá
├── src/
│   ├── __init__.py
│   ├── data_processing.py      # Class xử lý dữ liệu (Load, Filter, Encode)
│   ├── models.py           # Class cài đặt thuật toán (CF, ALS)
│   └── visualization.py            # Class vẽ biểu đồ
├── README.md               # Thông tin dự án
└── requirements.txt        # Thư viện cần thiết
```

-----

## 9\. Thách thức & Giải pháp (Challenges & Solutions)

**Thách thức 1: Vấn đề bộ nhớ (Memory Overhead)**

  - *Vấn đề:* Khởi tạo ma trận đặc (`np.zeros`) kích thước lớn (User x Item) tiêu tốn hơn **12GB RAM**, gây crash máy tính cá nhân.
  - *Giải pháp:* Chuyển đổi sang cấu trúc **Sparse Matrix (CSR format)** của SciPy kết hợp ép kiểu dữ liệu xuống `float32`.
  - *Kết quả:* Giảm dung lượng bộ nhớ xuống dưới **1GB**.

**Thách thức 2: Tốc độ tính toán**

  - *Vấn đề:* Dùng vòng lặp `for` lồng nhau để tính Cosine Similarity chạy rất chậm.
  - *Giải pháp:* Áp dụng kỹ thuật **Vectorization** (Broadcasting và Matrix Multiplication) của NumPy.

-----

## 10\. Hướng phát triển (Future Improvements)

  - Tích hợp thêm nội dung đánh giá (Text Review) để cải thiện độ chính xác.
  - Triển khai thêm thuật toán SVD (Singular Value Decomposition).
  - Xây dựng API đơn giản để phục vụ gợi ý thời gian thực.

-----

## 11\. Contributors

  - **Đoàn Quang Thắng** 
  - **Liên hệ:** Thangdockerhcmus@gmail.com

-----

## 12\. License

Dự án phục vụ mục đích học tập môn CSC17104.
