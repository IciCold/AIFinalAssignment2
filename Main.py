from sklearn.metrics import classification_report, f1_score

from cross_validation import evaluate_models_cv
from data_split import load_and_split_data
from model_pipelines import build_model_pipelines


def main():
    # Use sample_frac=0.1 for fast CV comparison; set to None for full training
    X_train, X_test, y_train, y_test = load_and_split_data(
        filepath='final_student_dataset.csv',
        test_size=0.2,
        sample_frac=None,
        random_state=42,
    )
    print(f"Train shape: {X_train.shape} | Holdout Test shape: {X_test.shape}\n")

    pipelines = build_model_pipelines(random_state=42)

    # 1. Cross-validate all candidate pipelines on X_train
    print("=== 5-Fold Stratified Cross-Validation Leaderboard ===")
    leaderboard = evaluate_models_cv(
        pipelines=pipelines,
        X_train=X_train,
        y_train=y_train,
        n_splits=5,
        n_jobs=1,  # Set to 1 if models already use n_jobs=-1 internally
        random_state=42,
    )
    print(leaderboard.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

  


if __name__ == '__main__':
    main()