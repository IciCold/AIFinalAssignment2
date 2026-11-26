import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def compare_pearson_spearman(df: pd.DataFrame, target_col: str = 'stress_level_3class', top_k: int = 15):
    num_df = df.select_dtypes(include='number')
    pearson_corr = num_df.corr(method='pearson')
    spearman_corr = num_df.corr(method='spearman')
    diff_corr = spearman_corr - pearson_corr

    # 1. Full 3-panel comparison: Pearson | Spearman | Difference (Spearman - Pearson)
    mask = np.triu(np.ones_like(pearson_corr, dtype=bool))
    fig, axes = plt.subplots(1, 3, figsize=(27, 9.5))

    sns.heatmap(
        pearson_corr, mask=mask, cmap='RdBu_r', vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.2, cbar_kws={'shrink': 0.7, 'label': 'Pearson r'},
        ax=axes[0], xticklabels=True, yticklabels=True
    )
    axes[0].set_title('Pearson Correlation (Linear)', fontsize=13, fontweight='bold', pad=10)
    axes[0].tick_params(axis='x', rotation=45, labelsize=7)
    axes[0].tick_params(axis='y', labelsize=7)

    sns.heatmap(
        spearman_corr, mask=mask, cmap='RdBu_r', vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.2, cbar_kws={'shrink': 0.7, 'label': 'Spearman ρ'},
        ax=axes[1], xticklabels=True, yticklabels=False
    )
    axes[1].set_title('Spearman Rank Correlation (Monotonic)', fontsize=13, fontweight='bold', pad=10)
    axes[1].tick_params(axis='x', rotation=45, labelsize=7)

    sns.heatmap(
        diff_corr, mask=mask, cmap='PuOr_r', vmin=-0.5, vmax=0.5, center=0,
        square=True, linewidths=0.2, cbar_kws={'shrink': 0.7, 'label': 'Spearman ρ − Pearson r'},
        ax=axes[2], xticklabels=True, yticklabels=False
    )
    axes[2].set_title('Difference (Spearman − Pearson)\nNon-Linearity / Outlier Shift', fontsize=13, fontweight='bold', pad=10)
    axes[2].tick_params(axis='x', rotation=45, labelsize=7)

    plt.tight_layout()
    plt.show()

    # 2. Side-by-side annotated Top-K features correlated with target
    top_cols = (
        spearman_corr[target_col]
        .abs()
        .sort_values(ascending=False)
        .head(top_k)
        .index
    )
    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))

    sns.heatmap(
        pearson_corr.loc[top_cols, top_cols], cmap='RdBu_r', vmin=-1, vmax=1, center=0,
        annot=True, fmt='.2f', annot_kws={'size': 8}, linewidths=0.5, square=True,
        cbar_kws={'shrink': 0.75}, ax=axes[0]
    )
    axes[0].set_title(f'Top {top_k} Features — Pearson (Linear)', fontsize=13, fontweight='bold', pad=10)
    axes[0].tick_params(axis='x', rotation=45, labelsize=9)
    axes[0].tick_params(axis='y', labelsize=9)

    sns.heatmap(
        spearman_corr.loc[top_cols, top_cols], cmap='RdBu_r', vmin=-1, vmax=1, center=0,
        annot=True, fmt='.2f', annot_kws={'size': 8}, linewidths=0.5, square=True,
        cbar_kws={'shrink': 0.75}, ax=axes[1]
    )
    axes[1].set_title(f'Top {top_k} Features — Spearman (Rank / Monotonic)', fontsize=13, fontweight='bold', pad=10)
    axes[1].tick_params(axis='x', rotation=45, labelsize=9)
    axes[1].tick_params(axis='y', labelsize=9)

    plt.tight_layout()
    plt.show()

