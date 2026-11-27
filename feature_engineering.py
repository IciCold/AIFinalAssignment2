import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        drop_collinear: bool = False,
        clip_engagement_max: float = 10.0,
        mask_source_constants: bool = True,
    ):
        self.drop_collinear = drop_collinear
        self.clip_engagement_max = clip_engagement_max
        self.mask_source_constants = mask_source_constants

    def fit(self, X: pd.DataFrame, y=None):
        self.constant_masks_: dict[str, dict[object, float]] = {}

        if self.mask_source_constants and 'source_dataset' in X.columns:
            num_cols = X.select_dtypes(include=np.number).columns
            for col in num_cols:
                grouped = X.groupby('source_dataset')[col]
                nunique = grouped.nunique(dropna=True)
                const_sources = nunique[nunique <= 1].index
                if len(const_sources) > 0:
                    first_vals = grouped.first()
                    self.constant_masks_[col] = {
                        src: first_vals[src]
                        for src in const_sources
                        if pd.notna(first_vals[src])
                    }

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        # 1. Mask per-source fixed/unmeasured constants as NaN so global
        #    imputers and scalers only learn from genuinely measured values
        if self.mask_source_constants and 'source_dataset' in X_out.columns:
            for col, src_map in self.constant_masks_.items():
                if col in X_out.columns and src_map:
                    mapped_const = X_out['source_dataset'].map(src_map)
                    is_const = mapped_const.notna() & (X_out[col] == mapped_const)
                    X_out.loc[is_const, col] = np.nan

        # 2. Source-agnostic availability & domain interaction features
        if 'gpa_score_trend' in X_out.columns:
            X_out['has_gpa_trend'] = (
                X_out['gpa_score_trend'].notna() & (X_out['gpa_score_trend'] != 0)
            ).astype(int)

        if {'anxiety_score', 'depression_score', 'burnout_score'}.issubset(X_out.columns):
            X_out['mental_distress_avg'] = (
                X_out['anxiety_score'] + X_out['depression_score'] + X_out['burnout_score']
            ) / 3.0

        if {'missed_submissions_count', 'study_load'}.issubset(X_out.columns):
            X_out['missed_per_load'] = X_out['missed_submissions_count'] / (
                X_out['study_load'] + 1.0
            )

        # 3. Clip extreme right-tail outliers in engagement_trend (raw max = 611)
        if 'engagement_trend' in X_out.columns:
            X_out['engagement_trend'] = X_out['engagement_trend'].clip(
                -5.0, self.clip_engagement_max
            )

        # 4. Drop heavily collinear features (r > 0.85) for linear/neural models
        if self.drop_collinear:
            collinear_cols = [
                'first_assessment_score',
                'gpa_score_avg',
                'lms_active_days_ratio',
            ]
            X_out = X_out.drop(columns=[c for c in collinear_cols if c in X_out.columns])

        return X_out