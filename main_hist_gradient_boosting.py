from model_pipelines import build_hist_gradient_boosting_pipeline
from pipeline_runner import run_single_pipeline

HIST_GRADIENT_BOOSTING_PARAM_DISTRIBUTIONS = {
    'classifier__learning_rate': [0.03, 0.05, 0.08, 0.1, 0.15],
    'classifier__max_iter': [200, 300, 400, 500],
    'classifier__max_leaf_nodes': [31, 63, 127],
    'classifier__max_depth': [None, 8, 12, 16],
    'classifier__min_samples_leaf': [20, 50, 100],
    'classifier__l2_regularization': [0.0, 0.1, 1.0, 5.0],
}


def main(
    run_visualizations: bool = False,
    sample_frac: float | None = 1.0,
    evaluate_holdout: bool = False,
    tune_hyperparameters: bool = True,
    n_iter: int = 8,
) -> None:
    """Run hyperparameter tuning and CV workflow for HistGradientBoosting."""
    pipeline = build_hist_gradient_boosting_pipeline(random_state=42)
    run_single_pipeline(
        model_name='hist_gradient_boosting',
        pipeline=pipeline,
        run_visualizations=run_visualizations,
        sample_frac=sample_frac,
        evaluate_holdout=evaluate_holdout,
        param_distributions=HIST_GRADIENT_BOOSTING_PARAM_DISTRIBUTIONS if tune_hyperparameters else None,
        n_iter=n_iter,
        random_state=42,
    )


if __name__ == '__main__':
    main()
