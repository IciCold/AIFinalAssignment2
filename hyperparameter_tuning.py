import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from cross_validation import build_stratified_cv_splits


HIST_GRADIENT_BOOSTING_PARAM_DISTRIBUTIONS = {
    'classifier__learning_rate': [0.03, 0.05, 0.08, 0.1, 0.15],
    'classifier__max_iter': [200, 300, 400, 500],
    'classifier__max_leaf_nodes': [31, 63, 127],
    'classifier__max_depth': [None, 8, 12, 16],
    'classifier__min_samples_leaf': [20, 50, 100],
    'classifier__l2_regularization': [0.0, 0.1, 1.0, 5.0],
}


def tune_pipeline_cv(
    pipeline: Pipeline,
    param_distributions: dict[str, list],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 8,
    n_splits: int = 5,
    scoring: str = 'f1_macro',
    n_jobs: int = 1,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """Tune a pipeline using RandomizedSearchCV with joint stratified CV splits."""
    cv_splits = build_stratified_cv_splits(
        X_train=X_train,
        y_train=y_train,
        n_splits=n_splits,
        random_state=random_state,
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv_splits,
        n_jobs=n_jobs,
        random_state=random_state,
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search
