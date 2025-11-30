import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Cấu hình giao diện chung
sns.set_theme(style="whitegrid", palette="muted")

class Visualizer:
    @staticmethod
    def plot_distribution(ratings, title="Rating Distribution"):
        """Vẽ biểu đồ phân phối Ratings (Histogram + Pie)"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Bar Chart
        unique, counts = np.unique(ratings, return_counts=True)
        sns.barplot(x=unique, y=counts, ax=ax1, palette="viridis")
        ax1.set_title(f"{title} (Count)", fontsize=14)
        ax1.set_xlabel("Stars")
        ax1.set_ylabel("Count")
        
        # Thêm text labels
        for i, count in enumerate(counts):
            ax1.text(i, count, f"{count:,}", ha='center', va='bottom')
            
        # Pie Chart
        ax2.pie(counts, labels=unique, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("viridis", 5))
        ax2.set_title(f"{title} (Percentage)", fontsize=14)
        
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_long_tail(ids, entity_name="User"):
        """Vẽ biểu đồ Long-tail độ thưa của dữ liệu"""
        _, counts = np.unique(ids, return_counts=True)
        sorted_counts = np.sort(counts)[::-1]
        
        plt.figure(figsize=(12, 6))
        plt.plot(sorted_counts, color='navy', linewidth=2)
        plt.fill_between(range(len(sorted_counts)), sorted_counts, color='skyblue', alpha=0.4)
        plt.title(f"Long-Tail Distribution of {entity_name} Activity", fontsize=15)
        plt.xlabel(f"{entity_name} Index (Sorted by Activity)")
        plt.ylabel("Number of Ratings")
        plt.yscale("log") # Dùng Log scale để nhìn rõ hơn
        plt.grid(True, which="both", ls="--")
        plt.show()

    @staticmethod
    def plot_model_performance(metrics_dict):
        """So sánh kết quả các model (dict: {model_name: rmse_score})"""
        names = list(metrics_dict.keys())
        values = list(metrics_dict.values())
        
        plt.figure(figsize=(10, 6))
        bars = sns.barplot(x=names, y=values, palette="rocket")
        
        plt.title("Model Comparison (RMSE - Lower is Better)", fontsize=15)
        plt.ylabel("RMSE Score")
        plt.ylim(0, max(values) * 1.2)
        
        for p in bars.patches:
            bars.annotate(f'{p.get_height():.4f}', 
                          (p.get_x() + p.get_width() / 2., p.get_height()), 
                          ha = 'center', va = 'center', 
                          xytext = (0, 9), 
                          textcoords = 'offset points',
                          fontweight='bold')
        plt.show()