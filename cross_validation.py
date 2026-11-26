import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline


DEFAULT_SCORING = {
    'f1_macro': 'f1_macro',
    'f1_weighted': 'f1_weighted',
    'accuracy': 'accuracy',
    'balanced_acc': 'balanced_accuracy',
    'roc_auc_ovr': 'roc_auc_ovr_weighted',
}


def evaluate_models_cv(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    scoring: dict[str, str] | None = None,
    n_jobs: int = -1,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Runs StratifiedKFold cross-validation using joint (source_dataset + target)
    stratification and returns a ranked comparison DataFrame.
    """
    scoring = scoring or DEFAULT_SCORING

    # Preserve both source_dataset and stress_level_3class proportions in every fold
    if 'source_dataset' in X_train.columns:
        strat_target = X_train['source_dataset'].astype(str) + '_' + y_train.astype(str)
    else:
        strat_target = y_train

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = list(skf.split(X_train, strat_target))

    results = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cv_splits,
            scoring=scoring,
            n_jobs=n_jobs,
            return_train_score=False,
        )

        row = {'model': name}
        for metric_name in scoring:
            vals = scores[f'test_{metric_name}']
            row[f'{metric_name}_mean'] = vals.mean()
            row[f'{metric_name}_std'] = vals.std()

        row['fit_time_sec'] = scores['fit_time'].mean()
        row['score_time_sec'] = scores['score_time'].mean()
        results.append(row)

    leaderboard = (
        pd.DataFrame(results)
        .sort_values(by='f1_macro_mean', ascending=False)
        .reset_index(drop=True)
    )
    return leaderboard