import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler

SKEWED_COLS = ['longest_inactivity_gap_days', 'missed_submissions_count', 'prior_attempts']


def build_preprocessor(model_family: str = 'linear') -> ColumnTransformer:
    """
    Build a source-agnostic preprocessor.
    source_dataset is dropped via remainder='drop'; unmeasured constants masked
    as NaN are imputed from measured values with missingness indicators added.
    """
    if model_family == 'tree':
        return ColumnTransformer(
            transformers=[
                (
                    'num',
                    SimpleImputer(strategy='median', add_indicator=True),
                    make_column_selector(dtype_include=np.number),
                ),
            ],
            remainder='drop',
        )

    non_skewed_pattern = rf'^(?!(?:{"|".join(SKEWED_COLS)})$).*$'

    return ColumnTransformer(
        transformers=[
            (
                'skewed',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
                    ('power', PowerTransformer(method='yeo-johnson')),
                    ('scaler', RobustScaler()),
                ]),
                SKEWED_COLS,
            ),
            (
                'num',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
                    ('scaler', RobustScaler()),
                ]),
                make_column_selector(dtype_include=np.number, pattern=non_skewed_pattern),
            ),
        ],
        remainder='drop',
    )