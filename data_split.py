import pandas as pd
from sklearn.model_selection import train_test_split

LEAKAGE_AND_ID_COLS = [
    'student_id',
    'stress_level_scale',
    'needs_help_score',
    'needs_help_band',
]
TARGET_COL = 'stress_level_3class'


def load_and_split_data(
    filepath: str = 'data/final_student_dataset.csv',
    test_size: float = 0.2,
    sample_frac: float | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(filepath)

    # Drop exact duplicate rows (ignoring unique student_id)
    feature_cols = [c for c in df.columns if c != 'student_id']
    df = df.drop_duplicates(subset=feature_cols).reset_index(drop=True)

    X = df.drop(columns=LEAKAGE_AND_ID_COLS + [TARGET_COL], errors='ignore')
    y = df[TARGET_COL]

    # Joint stratification across source_dataset and stress_level_3class
    strat_key = df['source_dataset'].astype(str) + '_' + y.astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat_key
    )

    # Optional stratified training subsample for fast prototyping
    if sample_frac is not None and 0.0 < sample_frac < 1.0:
        train_strat = X_train['source_dataset'].astype(str) + '_' + y_train.astype(str)
        X_train, _, y_train, _ = train_test_split(
            X_train,
            y_train,
            train_size=sample_frac,
            random_state=random_state,
            stratify=train_strat,
        )

    return X_train, X_test, y_train, y_test