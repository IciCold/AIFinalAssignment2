from model_pipelines import build_hist_gradient_boosting_pipeline
from pipeline_runner import run_single_pipeline
import joblib

BEST_HGB_PARAMS = {
    'learning_rate': 0.08,
    'max_iter': 300,
    'max_leaf_nodes': 63,
    'max_depth': 16,
    'min_samples_leaf': 100,
    'l2_regularization': 0.1,
}


def main(
    run_visualizations: bool = False,
    sample_frac: float | None = 1.0,
    evaluate_holdout: bool = False,
) -> None:
    """Run the tuned best model (HistGradientBoosting) and evaluate final results."""
    pipeline = build_hist_gradient_boosting_pipeline(random_state=42, **BEST_HGB_PARAMS)
    run_single_pipeline(
        model_name='hist_gradient_boosting',
        pipeline=pipeline,
        run_visualizations=run_visualizations,
        sample_frac=sample_frac,
        evaluate_holdout=evaluate_holdout,
        random_state=42,
    )
    joblib.dump(pipeline, "student_stress_predictor.joblib")


if __name__ == '__main__':
    main(run_visualizations=False, sample_frac=0.05, evaluate_holdout=False)