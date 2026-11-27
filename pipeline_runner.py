import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from cross_validation import evaluate_models_cv
from data_split import load_and_split_data
from hyperparameter_tuning import tune_pipeline_cv
from visualize_data import generate_all_visualizations


def run_single_pipeline(
    model_name: str,
    pipeline: Pipeline,
    dataset_path: str = 'data/final_student_dataset.csv',
    run_visualizations: bool = False,
    sample_frac: float | None = 1.0,
    evaluate_holdout: bool = False,
    param_distributions: dict[str, list] | None = None,
    n_iter: int = 8,
    random_state: int = 42,
) -> Pipeline:
    """Load data, optionally tune via RandomizedSearchCV, cross-validate, and fit on X_train."""
    if run_visualizations:
        raw_df = pd.read_csv(dataset_path)
        generate_all_visualizations(raw_df)

    # 1. Load and split data (stratified by source_dataset + target)
    X_train, X_test, y_train, y_test = load_and_split_data(
        filepath=dataset_path,
        test_size=0.2,
        sample_frac=sample_frac,
        random_state=random_state,
    )
    print(f"Train shape: {X_train.shape} | Holdout Test shape: {X_test.shape}\n")

    # 2. Optional hyperparameter tuning via RandomizedSearchCV
    if param_distributions:
        print(f"=== Hyperparameter Tuning ({model_name}, n_iter={n_iter}) ===")
        search = tune_pipeline_cv(
            pipeline=pipeline,
            param_distributions=param_distributions,
            X_train=X_train,
            y_train=y_train,
            n_iter=n_iter,
            n_splits=5,
            scoring='f1_macro',
            n_jobs=1,
            random_state=random_state,
        )
        print(f"Best CV Macro F1: {search.best_score_:.4f}")
        print(f"Best Params: {search.best_params_}\n")
        pipeline = search.best_estimator_

    # 3. Cross-validate the (tuned) pipeline on X_train
    print(f"=== 5-Fold Stratified Cross-Validation ({model_name}) ===")
    leaderboard = evaluate_models_cv(
        pipelines={model_name: pipeline},
        X_train=X_train,
        y_train=y_train,
        n_splits=5,
        n_jobs=1,  # Set to 1 when models already use n_jobs=-1 internally
        random_state=random_state,
    )
    print(leaderboard.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Fit pipeline on full X_train
    pipeline.fit(X_train, y_train)

    if evaluate_holdout:
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')

        print(f"\n=== Holdout Test Evaluation ({model_name}) ===")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 (Macro): {f1:.4f}")
        print(f"ROC AUC (OvR Weighted): {roc_auc:.4f}")

    return pipeline
