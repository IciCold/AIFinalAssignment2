import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
)

CAT_COLS = ['source_dataset']
SKEWED_COLS = ['longest_inactivity_gap_days', 'missed_submissions_count', 'prior_attempts']


def build_preprocessor(model_family: str = 'linear') -> ColumnTransformer:
    if model_family == 'tree':
        return ColumnTransformer(
            transformers=[
                (
                    'cat',
                    OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
                    CAT_COLS,
                ),
                (
                    'num',
                    SimpleImputer(strategy='median'),
                    make_column_selector(dtype_include=np.number),
                ),
            ],
            remainder='drop',
        )

    non_skewed_pattern = rf'^(?!(?:{"|".join(SKEWED_COLS)})$).*$'

    return ColumnTransformer(
        transformers=[
            (
                'cat',
                OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False),
                CAT_COLS,
            ),
            (
                'skewed',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('power', PowerTransformer(method='yeo-johnson')),
                    ('scaler', RobustScaler()),
                ]),
                SKEWED_COLS,
            ),
            (
                'num',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', RobustScaler()),
                ]),
                make_column_selector(dtype_include=np.number, pattern=non_skewed_pattern),
            ),
        ],
        remainder='drop',
    )