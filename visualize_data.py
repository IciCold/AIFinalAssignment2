import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_sample_histograms(
    df: pd.DataFrame,
    sample_n: int = 15000,
    cols_per_fig: int = 12,
    target_col: str = 'stress_level_3class',
) -> None:
    """Plot paginated histograms for numeric columns using a stratified sample."""
    frac = min(1.0, sample_n / len(df))
    group_cols = [c for c in ('source_dataset', target_col) if c in df.columns]
    if group_cols:
        df_sample = df.groupby(group_cols, group_keys=False).sample(frac=frac, random_state=42)
    else:
        df_sample = df.sample(frac=frac, random_state=42)

    num_cols = df_sample.select_dtypes(include='number').columns.tolist()

    for start in range(0, len(num_cols), cols_per_fig):
        batch = num_cols[start:start + cols_per_fig]
        rows = math.ceil(len(batch) / 4)
        fig, axes = plt.subplots(rows, 4, figsize=(16, 3.2 * rows))
        axes = np.atleast_1d(axes).flatten()

        for i, col in enumerate(batch):
            axes[i].hist(df_sample[col], bins=30, color='#3b82f6', edgecolor='white')
            axes[i].set_title(col, fontsize=10, fontweight='bold')
            axes[i].grid(axis='y', alpha=0.25)

        for j in range(len(batch), len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        plt.show()


def plot_correlation_heatmap(
    df: pd.DataFrame,
    target_col: str = 'stress_level_3class',
    top_k: int = 15,
) -> None:
    """Plot full Pearson correlation triangle and top-K target-correlated features."""
    num_df = df.select_dtypes(include='number')
    corr_matrix = num_df.corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    plt.figure(figsize=(18, 15))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap='RdBu_r',
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={'shrink': 0.75, 'label': 'Pearson r'},
        annot=False,
    )
    plt.title('Correlation Heatmap of All Numeric Features', fontsize=14, fontweight='bold', pad=14)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.show()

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
            vmin=-1,
            vmax=1,
            center=0,
            annot=True,
            fmt='.2f',
            linewidths=0.5,
            square=True,
        )
        plt.title(f'Top {top_k} Features Correlated with {target_col}', fontsize=13, fontweight='bold', pad=12)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(fontsize=9)
        plt.tight_layout()
        plt.show()


def compare_pearson_spearman(
    df: pd.DataFrame,
    target_col: str = 'stress_level_3class',
    top_k: int = 15,
) -> None:
    """Compare Pearson vs Spearman correlations to detect non-linearity and outlier shifts."""
    num_df = df.select_dtypes(include='number')
    pearson_corr = num_df.corr(method='pearson')
    spearman_corr = num_df.corr(method='spearman')
    diff_corr = spearman_corr - pearson_corr

    mask = np.triu(np.ones_like(pearson_corr, dtype=bool))
    fig, axes = plt.subplots(1, 3, figsize=(27, 9.5))

    sns.heatmap(
        pearson_corr, mask=mask, cmap='RdBu_r', vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.2, cbar_kws={'shrink': 0.7, 'label': 'Pearson r'},
        ax=axes[0], xticklabels=True, yticklabels=True,
    )
    axes[0].set_title('Pearson Correlation (Linear)', fontsize=13, fontweight='bold', pad=10)
    axes[0].tick_params(axis='x', rotation=45, labelsize=7)
    axes[0].tick_params(axis='y', labelsize=7)

    sns.heatmap(
        spearman_corr, mask=mask, cmap='RdBu_r', vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.2, cbar_kws={'shrink': 0.7, 'label': 'Spearman ρ'},
        ax=axes[1], xticklabels=True, yticklabels=False,
    )
    axes[1].set_title('Spearman Rank Correlation (Monotonic)', fontsize=13, fontweight='bold', pad=10)
    axes[1].tick_params(axis='x', rotation=45, labelsize=7)

    sns.heatmap(
        diff_corr, mask=mask, cmap='PuOr_r', vmin=-0.5, vmax=0.5, center=0,
        square=True, linewidths=0.2, cbar_kws={'shrink': 0.7, 'label': 'Spearman ρ − Pearson r'},
        ax=axes[2], xticklabels=True, yticklabels=False,
    )
    axes[2].set_title('Difference (Spearman − Pearson)\nNon-Linearity / Outlier Shift', fontsize=13, fontweight='bold', pad=10)
    axes[2].tick_params(axis='x', rotation=45, labelsize=7)

    plt.tight_layout()
    plt.show()

    if target_col in spearman_corr.columns:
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
            cbar_kws={'shrink': 0.75}, ax=axes[0],
        )
        axes[0].set_title(f'Top {top_k} Features — Pearson (Linear)', fontsize=13, fontweight='bold', pad=10)
        axes[0].tick_params(axis='x', rotation=45, labelsize=9)
        axes[0].tick_params(axis='y', labelsize=9)

        sns.heatmap(
            spearman_corr.loc[top_cols, top_cols], cmap='RdBu_r', vmin=-1, vmax=1, center=0,
            annot=True, fmt='.2f', annot_kws={'size': 8}, linewidths=0.5, square=True,
            cbar_kws={'shrink': 0.75}, ax=axes[1],
        )
        axes[1].set_title(f'Top {top_k} Features — Spearman (Rank / Monotonic)', fontsize=13, fontweight='bold', pad=10)
        axes[1].tick_params(axis='x', rotation=45, labelsize=9)
        axes[1].tick_params(axis='y', labelsize=9)

        plt.tight_layout()
        plt.show()


def generate_all_visualizations(
    df: pd.DataFrame,
    target_col: str = 'stress_level_3class',
    sample_n: int = 15000,
    top_k: int = 15,
) -> None:
    """Run all exploratory data visualizations on the provided DataFrame."""
    plot_sample_histograms(df, sample_n=sample_n, target_col=target_col)
    plot_correlation_heatmap(df, target_col=target_col, top_k=top_k)
    compare_pearson_spearman(df, target_col=target_col, top_k=top_k)
