from model_pipelines import build_logistic_regression_pipeline
from pipeline_runner import run_single_pipeline


def main(
    run_visualizations: bool = False,
    sample_frac: float | None = 1.0,
    evaluate_holdout: bool = False,
) -> None:
    """Run the end-to-end training and CV workflow for Logistic Regression."""
    pipeline = build_logistic_regression_pipeline(random_state=42)
    run_single_pipeline(
        model_name='logistic_regression',
        pipeline=pipeline,
        run_visualizations=run_visualizations,
        sample_frac=sample_frac,
        evaluate_holdout=evaluate_holdout,
        random_state=42,
    )


if __name__ == '__main__':
    main(run_visualizations=False, sample_frac=0.05, evaluate_holdout=False)
