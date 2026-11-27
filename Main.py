import pandas as pd
from sklearn.metrics import classification_report, f1_score

from cross_validation import evaluate_models_cv
from data_split import load_and_split_data
from model_pipelines import build_model_pipelines
from visualize_data import generate_all_visualizations


def main(run_visualizations: bool = False, sample_frac: float | None = None) -> None:
    dataset_path = 'data/final_student_dataset.csv'

    if run_visualizations:
        raw_df = pd.read_csv(dataset_path)
        generate_all_visualizations(raw_df)

    # 1. Load and split data (stratified by source_dataset + target)
    X_train, X_test, y_train, y_test = load_and_split_data(
        filepath=dataset_path,
        test_size=0.2,
        sample_frac=sample_frac,
        random_state=42,
    )
    print(f"Train shape: {X_train.shape} | Holdout Test shape: {X_test.shape}\n")

    # 2. Build 1-pipeline-per-model dictionary
    pipelines = build_model_pipelines(random_state=42)

    # 3. Cross-validate all candidate pipelines on X_train (1-to-1)
    print("=== 5-Fold Stratified Cross-Validation Leaderboard ===")
    leaderboard = evaluate_models_cv(
        pipelines=pipelines,
        X_train=X_train,
        y_train=y_train,
        n_splits=5,
        n_jobs=1,  # Set to 1 when models already use n_jobs=-1 internally
        random_state=42,
    )
    print(leaderboard.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Fit best CV model on full X_train and evaluate on holdout X_test
    best_model_name = leaderboard.loc[0, 'model']
    best_pipeline = pipelines[best_model_name]
    best_pipeline.fit(X_train, y_train)


    # y_pred = best_pipeline.predict(X_test)

    # print(f"\n=== Holdout Test Evaluation ({best_model_name}) ===")
    # print(f"Holdout Macro F1: {f1_score(y_test, y_pred, average='macro'):.4f}")
    # print(classification_report(y_test, y_pred, digits=4))


if __name__ == '__main__':
    main(run_visualizations=False, sample_frac=None)