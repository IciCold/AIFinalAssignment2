import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_correlation_heatmap(df: pd.DataFrame, target_col: str = 'stress_level_3class', top_k: int = 15):
    num_df = df.select_dtypes(include='number')
    corr_matrix = num_df.corr()

    # 1. Full lower-triangle overview heatmap (no cluttered cell text)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    plt.figure(figsize=(18, 15))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap='RdBu_r',
        vmin=-1, vmax=1, center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={'shrink': 0.75, 'label': 'Pearson r'},
        annot=False
    )
    plt.title('Correlation Heatmap of All Numeric Features', fontsize=14, fontweight='bold', pad=14)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.show()

    # 2. Focused annotated heatmap of top-k features most correlated with your target
    if target_col in corr_matrix.columns:
        top_cols = (
            corr_matrix[target_col]
            .abs()
            .sort_values(ascending=False)
            .head(top_k)
            .index
        )
        plt.figure(figsize=(11, 9))
        sns.heatmap(
            corr_matrix.loc[top_cols, top_cols],
            cmap='RdBu_r',
            vmin=-1, vmax=1, center=0,
            annot=True,
            fmt='.2f',
            linewidths=0.5,
            square=True
        )
        plt.title(f'Top {top_k} Features Correlated with {target_col}', fontsize=13, fontweight='bold', pad=12)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(fontsize=9)
        plt.tight_layout()
        plt.show()

