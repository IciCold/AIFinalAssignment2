from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from feature_engineering import StudentFeatureEngineer
from preprocessing import build_preprocessor


def build_logistic_regression_pipeline(random_state: int = 42) -> Pipeline:
    """Build the feature engineering, preprocessing, and LogisticRegression pipeline."""
    return Pipeline([
        ('feature_engineering', StudentFeatureEngineer(drop_collinear=True)),
        ('preprocessor', build_preprocessor(model_family='linear')),
        ('classifier', LogisticRegression(max_iter=1000, random_state=random_state)),
    ])


def build_extra_trees_pipeline(random_state: int = 42) -> Pipeline:
    """Build the feature engineering, preprocessing, and ExtraTreesClassifier pipeline."""
    return Pipeline([
        ('feature_engineering', StudentFeatureEngineer(drop_collinear=False)),
        ('preprocessor', build_preprocessor(model_family='tree')),
        (
            'classifier',
            ExtraTreesClassifier(
                n_estimators=200,
                max_depth=16,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    ])


def build_random_forest_pipeline(random_state: int = 42) -> Pipeline:
    """Build the feature engineering, preprocessing, and RandomForestClassifier pipeline."""
    return Pipeline([
        ('feature_engineering', StudentFeatureEngineer(drop_collinear=False)),
        ('preprocessor', build_preprocessor(model_family='tree')),
        (
            'classifier',
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    ])


def build_hist_gradient_boosting_pipeline(
    random_state: int = 42,
    **classifier_params,
) -> Pipeline:
    """Build the feature engineering, preprocessing, and HistGradientBoostingClassifier pipeline."""
    params = {
        'max_iter': 300,
        'learning_rate': 0.08,
        'random_state': random_state,
        **classifier_params,
    }
    return Pipeline([
        ('feature_engineering', StudentFeatureEngineer(drop_collinear=False)),
        ('preprocessor', build_preprocessor(model_family='tree')),
        ('classifier', HistGradientBoostingClassifier(**params)),
    ])


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build all candidate model pipelines keyed by model name."""
    return {
        'logistic_regression': build_logistic_regression_pipeline(random_state=random_state),
        'extra_trees': build_extra_trees_pipeline(random_state=random_state),
        'random_forest': build_random_forest_pipeline(random_state=random_state),
        'hist_gradient_boosting': build_hist_gradient_boosting_pipeline(random_state=random_state),
    }