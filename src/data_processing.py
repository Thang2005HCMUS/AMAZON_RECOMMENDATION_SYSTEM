import numpy as np
import csv
from collections import Counter
from datetime import datetime
from typing import Tuple, Dict, List, Optional

class BeautyDataLoader:
    """
    Class chịu trách nhiệm load, làm sạch và chia tập dữ liệu.
    """
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw_data = None
        self.users = None
        self.products = None
        self.ratings = None
        self.timestamps = None
        
    def load_csv(self, max_rows: Optional[int] = None) -> None:
        
        print(f"🔄 Đang đọc dữ liệu từ: {self.filepath}...")
        
        users_lst, items_lst, rates_lst, times_lst = [], [], [], []
        
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                try:
                    next(reader)  # Bo qua header
                except StopIteration:
                    pass
                
                for i, row in enumerate(reader):
                    if max_rows and i >= max_rows:
                        break
                    if len(row) >= 4:
                        
                        users_lst.append(row[0])
                        items_lst.append(row[1])
                        rates_lst.append(float(row[2]))
                        times_lst.append(int(row[3]))
                        
            # Chuyển sang Numpy Array để tiết kiệm RAM
            self.users = np.array(users_lst)
            self.products = np.array(items_lst)
            self.ratings = np.array(rates_lst, dtype=np.float32)
            self.timestamps = np.array(times_lst, dtype=np.int64)
            
            print(f"✅ Đã load thành công {len(self.ratings):,} dòng dữ liệu.")
            
        except Exception as e:
            print(f"❌ Lỗi khi đọc file: {e}")

    def clean_and_deduplicate(self) -> None:
        """Loại bỏ rating không hợp lệ và xử lý trùng lặp (giữ lại mới nhất)"""
        print("\n🧹 Bắt đầu làm sạch dữ liệu...")
        initial_count = len(self.ratings)
        
        # 1. Lọc Rating ngoài khoảng 1-5
        valid_mask = (self.ratings >= 1) & (self.ratings <= 5)
        if not np.all(valid_mask):
            print(f"   - Loại bỏ {np.sum(~valid_mask)} rating không hợp lệ.")
            self.users = self.users[valid_mask]
            self.products = self.products[valid_mask]
            self.ratings = self.ratings[valid_mask]
            self.timestamps = self.timestamps[valid_mask]

        # 2. Xử lý trùng lặp: Sort theo thời gian giảm dần  và Giữ lại lần xuất hiện đầu tiên
        # (giữ lại rating mới nhất của User cho Item đó)
        sort_idx = np.argsort(self.timestamps)[::-1]
        self.users = self.users[sort_idx]
        self.products = self.products[sort_idx]
        self.ratings = self.ratings[sort_idx]
        self.timestamps = self.timestamps[sort_idx]
        
        # Tạo unique keys từ User-Item
      
        seen = set()
        keep_mask = []
        
        for u, p in zip(self.users, self.products):
            pair = (u, p)
            if pair in seen:
                keep_mask.append(False)
            else:
                seen.add(pair)
                keep_mask.append(True)
                
        keep_mask = np.array(keep_mask)
        self.users = self.users[keep_mask]
        self.products = self.products[keep_mask]
        self.ratings = self.ratings[keep_mask]
        self.timestamps = self.timestamps[keep_mask]
        
        removed = initial_count - len(self.ratings)
        print(f"✅ Hoàn tất làm sạch. Đã loại bỏ: {removed:,} dòng. Còn lại: {len(self.ratings):,} dòng.")

    def iterative_filter(self, min_u: int = 5, min_i: int = 5) -> None:
        """
        Lọc đệ quy: Loại bỏ user ít active -> Item bị ít rate đi -> Loại bỏ item ít rate...
        Lặp lại đến khi ổn định.
        """
        print(f"\n📉 Đang lọc dữ liệu (Min User Rating: {min_u}, Min Item Rating: {min_i})...")
        step = 0
        while True:
            start_len = len(self.ratings)
            step += 1
            
            # Lọc User
            unique_u, counts_u = np.unique(self.users, return_counts=True)
            valid_u = unique_u[counts_u >= min_u]
            mask_u = np.isin(self.users, valid_u)
            
            self.users = self.users[mask_u]
            self.products = self.products[mask_u]
            self.ratings = self.ratings[mask_u]
            self.timestamps = self.timestamps[mask_u]
            
            # Lọc Item
            unique_i, counts_i = np.unique(self.products, return_counts=True)
            valid_i = unique_i[counts_i >= min_i]
            mask_i = np.isin(self.products, valid_i)
            
            self.users = self.users[mask_i]
            self.products = self.products[mask_i]
            self.ratings = self.ratings[mask_i]
            self.timestamps = self.timestamps[mask_i]
            
            end_len = len(self.ratings)
            print(f"   - Bước {step}: Còn {end_len:,} ratings.")
            
            if start_len == end_len:
                break
        
        print(f"✅ Dữ liệu đã ổn định tại {len(self.ratings):,} ratings.")

    def encode_and_matrix(self):
        """Mã hoá ID string sang index số nguyên và trả về mapping"""
        print("\n🔢 Đang mã hóa dữ liệu...")
        unique_u = np.unique(self.users)
        unique_p = np.unique(self.products)
        
        u_map = {v: k for k, v in enumerate(unique_u)}
        p_map = {v: k for k, v in enumerate(unique_p)}
        
        u_indices = np.array([u_map[u] for u in self.users], dtype=np.int32)
        p_indices = np.array([p_map[p] for p in self.products], dtype=np.int32)
        
        return u_indices, p_indices, self.ratings, unique_u, unique_p

def split_stratified(u_idxs, p_idxs, ratings, ratios=[0.7, 0.15, 0.15], seed=42):
    """
    Chia tập dữ liệu giữ nguyên phân phối (Stratified Splitting).
    Đảm bảo mỗi user xuất hiện ít nhất 1 lần trong tập Train nếu có thể.
    """
    np.random.seed(seed)
    n_samples = len(ratings)
    
    # Mặc định gán nhãn -1 (chưa chia)
    # 0: Train, 1: Val, 2: Test
    split_labels = np.full(n_samples, -1, dtype=int)
    
    unique_users, user_starts, user_counts = np.unique(u_idxs, return_index=True, return_counts=True)
    
    # Với mỗi user, ta chia index của họ
   
    
    # Để tối ưu tốc độ loop, ta sort trước
    sort_order = np.argsort(u_idxs)
    sorted_u = u_idxs[sort_order]
    
    # Tìm điểm bắt đầu của từng user trong mảng đã sort
    # unique_changes là index trong mảng sorted
    _, start_indices = np.unique(sorted_u, return_index=True)
    end_indices = np.append(start_indices[1:], len(sorted_u))
    
    print("\n✂️ Đang chia tập dữ liệu (Train/Val/Test)...")
    
    for start, end in zip(start_indices, end_indices):
        # Lấy các index thực tế trong mảng gốc
        real_indices = sort_order[start:end]
        n_inter = len(real_indices)
        
        if n_inter >= 3:
        
            np.random.shuffle(real_indices)
            n_test = int(n_inter * ratios[2])
            n_val = int(n_inter * ratios[1])
            
            
            if n_inter - n_test - n_val < 1:
                 n_test = max(0, n_test - 1)
            
            split_labels[real_indices[:n_test]] = 2 # Test
            split_labels[real_indices[n_test:n_test+n_val]] = 1 # Val
            split_labels[real_indices[n_test+n_val:]] = 0 # Train
            
        elif n_inter == 2:
            # 1 Train, 1 Test
            split_labels[real_indices[0]] = 0
            split_labels[real_indices[1]] = 2
        else:
            # Chỉ có 1 -> Train
            split_labels[real_indices[0]] = 0
            
    train_mask = (split_labels == 0)
    val_mask = (split_labels == 1)
    test_mask = (split_labels == 2)
    
    print(f"   Train: {np.sum(train_mask):,} | Val: {np.sum(val_mask):,} | Test: {np.sum(test_mask):,}")
    
    return train_mask, val_mask, test_mask

def get_stats_features(matrix, axis=1):
    """Tính mean, std, count, min, max cho User (axis=1) hoặc Item (axis=0)"""
    # Matrix (sparse hoặc dense)
    # giả định dense hoặc np.array
    
    if axis == 0:
        matrix = matrix.T
        
    counts = np.sum(matrix > 0, axis=1)
    # Tránh chia cho 0
    sums = np.sum(matrix, axis=1)
    means = np.divide(sums, counts, where=counts!=0)
    
    return np.column_stack((counts, means)) # Đơn giản hoá lấy 2 feature chính