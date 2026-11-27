from hyperparameter_tuning import HIST_GRADIENT_BOOSTING_PARAM_DISTRIBUTIONS
from model_pipelines import build_hist_gradient_boosting_pipeline
from pipeline_runner import run_single_pipeline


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
    main(run_visualizations=False, sample_frac=0.05, evaluate_holdout=False)
