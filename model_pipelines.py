from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from feature_engineering import StudentFeatureEngineer
from preprocessing import build_preprocessor


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        'logistic_regression': Pipeline([
            ('feature_engineering', StudentFeatureEngineer(drop_collinear=True)),
            ('preprocessor', build_preprocessor(model_family='linear')),
            ('classifier', LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        'extra_trees': Pipeline([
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
        ]),
        'random_forest': Pipeline([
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
        ]),
        'hist_gradient_boosting': Pipeline([
            ('feature_engineering', StudentFeatureEngineer(drop_collinear=False)),
            ('preprocessor', build_preprocessor(model_family='tree')),
            (
                'classifier',
                HistGradientBoostingClassifier(
                    categorical_features=[0],
                    max_iter=300,
                    learning_rate=0.08,
                    random_state=random_state,
                ),
            ),
        ]),
    }