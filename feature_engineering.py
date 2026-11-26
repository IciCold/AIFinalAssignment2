import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, drop_collinear: bool = False, clip_engagement_max: float = 10.0):
        self.drop_collinear = drop_collinear
        self.clip_engagement_max = clip_engagement_max

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        # 1. Structural missingness flags from multi-source merging
        if 'gpa_score_trend' in X_out.columns:
            X_out['has_gpa_trend'] = (X_out['gpa_score_trend'] != 0).astype(int)
        if 'source_dataset' in X_out.columns:
            X_out['has_submission_timing'] = (X_out['source_dataset'] == 'oulad').astype(int)

        # 2. Domain interaction features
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