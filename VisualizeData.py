import math
import matplotlib.pyplot as plt
import pandas as pd

def plot_sample_histograms(df: pd.DataFrame, sample_n: int = 15000, cols_per_fig: int = 12):
    # 1. Stratified sample preserving source_dataset & target proportions
    frac = min(1.0, sample_n / len(df))
    df_sample = (
        df.groupby(['source_dataset', 'stress_level_3class'], group_keys=False)
        .sample(frac=frac, random_state=42)
    )
    
    # 2. Select numeric columns (excluding IDs if numeric)
    num_cols = df_sample.select_dtypes(include='number').columns.tolist()
    
    # 3. Plot in readable 3x4 pages instead of one cramped figure
    for start in range(0, len(num_cols), cols_per_fig):
        batch = num_cols[start:start + cols_per_fig]
        rows = math.ceil(len(batch) / 4)
        fig, axes = plt.subplots(rows, 4, figsize=(16, 3.2 * rows))
        axes = axes.flatten()
        
        for i, col in enumerate(batch):
            axes[i].hist(df_sample[col], bins=30, color='#3b82f6', edgecolor='white')
            axes[i].set_title(col, fontsize=10, fontweight='bold')
            axes[i].grid(axis='y', alpha=0.25)
            
        for j in range(len(batch), len(axes)):
            axes[j].axis('off')
            
        plt.tight_layout()
        plt.show()