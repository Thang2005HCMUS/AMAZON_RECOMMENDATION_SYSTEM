import numpy as np
import scipy.sparse as sp
from time import time
import gc

class RecommenderSystem:
    """base class  """
    def __init__(self, name="BaseModel"):
        self.name = name
        self.train_mat = None
        self.global_mean = 0
        
    def fit(self, train_matrix):
        raise NotImplementedError
        
    def predict_all(self):
        raise NotImplementedError

class CollaborativeFiltering(RecommenderSystem):
    """
    user-based và Item-based thông qua tham số mode.
    Sử dụng Vectorized Cosine Similarity.
    """
    def __init__(self, mode='user', top_k=50):
        super().__init__(name=f"{mode.capitalize()}BasedCF")
        self.mode = mode # 'user' or 'item'
        self.k = top_k
        self.sim_matrix = None
        
    def fit(self, train_matrix):
        """Tính toán Similarity Matrix"""
        start = time()
        print(f"\n🚀 Training {self.name} (Top-K={self.k})...")
        
        # Tính toán tương đồng giữa các hàng
        data = train_matrix if self.mode == 'user' else train_matrix.T
        self.train_mat = sp.csr_matrix(data)
        
        # 1. Tính độ dài vector (Norm) cho mẫu số Cosine
        # row_sums = căn bậc 2 của tổng bình phương các phần tử
        sq_data = self.train_mat.copy()
        sq_data.data **= 2
        norms = np.sqrt(np.array(sq_data.sum(axis=1)).flatten())
        
        # Tránh chia cho 0
        norms[norms == 0] = 1e-10
        
        # 2. Tính Dot Product (Tử số)
        print("   -> Computing Dot Product...")
        dot_prod = self.train_mat @ self.train_mat.T
        
        # 3. Tính Cosine Similarity
        # Sim(A, B) = (A . B) / (|A| * |B|)
        print("   -> Normalizing...")
        
        # dùng kỹ thuật nhân ma trận đường chéo nghịch đảo tiết kiệm RAM
        norm_inv = sp.diags(1/norms)
        
        # Sim = D^-1 * Dot * D^-1
        self.sim_matrix = norm_inv @ dot_prod @ norm_inv
        
        # Xóa đường chéo (tự tương đồng = 1) để không ảnh hưởng gợi ý
        self.sim_matrix.setdiag(0)
        
        # Chỉ giữ lại Top-K giá trị mỗi hàng để tiết kiệm bộ nhớ và giảm nhiễu
        self.sim_matrix = self._keep_top_k(self.sim_matrix, self.k)
        
        print(f"✅ Training xong trong {time() - start:.2f}s")
        
    def _keep_top_k(self, sim_mat, k):
        """Hàm phụ trợ: Chỉ giữ lại K phần tử lớn nhất mỗi hàng"""
        mat = sim_mat.tocsr()
        new_data = []
        new_indices = []
        new_indptr = [0]
        
        for i in range(mat.shape[0]):
            start, end = mat.indptr[i], mat.indptr[i+1]
            
            if start == end:
                new_indptr.append(new_indptr[-1])
                continue
                
            row_data = mat.data[start:end]
            row_inds = mat.indices[start:end]
            
            if len(row_data) > k:
                # Lấy index của top k phần tử lớn nhất
                # argpartition nhanh hơn sort hoàn toàn
                top_k_idx = np.argpartition(row_data, -k)[-k:]
                new_data.extend(row_data[top_k_idx])
                new_indices.extend(row_inds[top_k_idx])
                new_indptr.append(new_indptr[-1] + k)
            else:
                new_data.extend(row_data)
                new_indices.extend(row_inds)
                new_indptr.append(new_indptr[-1] + len(row_data))
                
        return sp.csr_matrix((new_data, new_indices, new_indptr), shape=mat.shape)

    def predict_all(self, train_matrix_original):
        """Dự đoán rating cho toàn bộ ma trận"""
        R = train_matrix_original
        
        # Tính (Numer) và (Denom)
        if self.mode == 'user':
            numer = self.sim_matrix @ R
            denom = np.abs(self.sim_matrix) @ (R > 0).astype(np.float32)
        else:
            numer = R @ self.sim_matrix
            denom = (R > 0).astype(np.float32) @ np.abs(self.sim_matrix)
            
        # Chuyển đổi sparse result sang dense
        if sp.issparse(numer):
            numer = numer.toarray()
        if sp.issparse(denom):
            denom = denom.toarray()
            
      
        # Thay thế các giá trị 0 trong mẫu số bằng số rất nhỏ (epsilon)
        # đảm bảo phép chia không bị lỗi RuntimeWarning
        denom[denom == 0] = 1e-10
            
        predictions = np.divide(numer, denom)
        
        # Clip kết quả về khoảng [1, 5]
        return np.clip(predictions, 1, 5)

class MatrixFactorization(RecommenderSystem):
    """
    Triển khai thuật toán Alternating Least Squares (ALS).
    Tối ưu hoá hàm mất mát: (R - P*Q.T)^2 + lambda*(|P|^2 + |Q|^2)
    """
    def __init__(self, n_factors=20, regularization=0.1, iterations=10):
        super().__init__(name="ALS_MatrixFactorization")
        self.K = n_factors
        self.reg = regularization
        self.iters = iterations
        self.user_factors = None
        self.item_factors = None
        
    def fit(self, train_matrix, val_matrix=None):
        start = time()
        print(f"\n🧠 Training ALS (Factors={self.K}, Reg={self.reg})...")
        
        n_users, n_items = train_matrix.shape
        self.train_mat = train_matrix
        
        # Khởi tạo ngẫu nhiên
        self.user_factors = np.random.rand(n_users, self.K).astype(np.float32)
        self.item_factors = np.random.rand(n_items, self.K).astype(np.float32)
        
        # Precompute ma trận đơn vị nhân lambda
        lambda_eye = self.reg * np.eye(self.K)
        
        train_csr = train_matrix.tocsr()
        train_csc = train_matrix.tocsc()
        
        for i in range(self.iters):
            # 1. Cố định Item, tối ưu User
            YtY = self.item_factors.T @ self.item_factors
            
            for u in range(n_users):
                start_u, end_u = train_csr.indptr[u], train_csr.indptr[u+1]
                idx_items = train_csr.indices[start_u:end_u]
                r_u = train_csr.data[start_u:end_u]
                
                if len(idx_items) > 0:
                    Y_u = self.item_factors[idx_items]
                    A = Y_u.T @ Y_u + lambda_eye
                    b = Y_u.T @ r_u
                    self.user_factors[u] = np.linalg.solve(A, b)

            # 2. Cố định User, tối ưu Item
            XtX = self.user_factors.T @ self.user_factors
            
            for item in range(n_items):
                start_i, end_i = train_csc.indptr[item], train_csc.indptr[item+1]
                idx_users = train_csc.indices[start_i:end_i]
                r_i = train_csc.data[start_i:end_i]
                
                if len(idx_users) > 0:
                    X_i = self.user_factors[idx_users]
                    A = X_i.T @ X_i + lambda_eye
                    b = X_i.T @ r_i
                    self.item_factors[item] = np.linalg.solve(A, b)
            
            if val_matrix is not None and (i+1) % 2 == 0:
                print(f"   Epoch {i+1}/{self.iters} complete.")
                
        print(f"✅ Training xong trong {time() - start:.2f}s")
        
    def predict_all(self):
        # Pred = P x Q.T
        return np.dot(self.user_factors, self.item_factors.T)

def evaluate_metrics(true_matrix, pred_matrix, k=10):
    """Tính RMSE, MAE"""
    # Lấy các vị trí có giá trị thực trong tập test
    if sp.issparse(true_matrix):
        rows, cols = true_matrix.nonzero()
        true_vals = np.array(true_matrix[rows, cols]).flatten()
        # Chú ý: true_matrix[rows, cols] trả về matrix 1xN, cần flatten
        # Với scipy sparse versions khác nhau, cách truy cập có thể khác.
        # Cách an toàn nhất cho sparse:
        true_vals = true_matrix.data
        
        # Lấy giá trị dự đoán tại các vị trí đó
        pred_vals = pred_matrix[rows, cols]
        if isinstance(pred_vals, np.matrix):
            pred_vals = np.array(pred_vals).flatten()
    else:
        # Nếu là dense matrix
        mask = true_matrix > 0
        true_vals = true_matrix[mask]
        pred_vals = pred_matrix[mask]

    # 1. Error Metrics
    mse = np.mean((true_vals - pred_vals) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(true_vals - pred_vals))
    
    return {"RMSE": rmse, "MAE": mae}