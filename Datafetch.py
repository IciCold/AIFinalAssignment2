import kagglehub
import pandas as pd
# Download latest version
kagglehub.dataset_download("rishavraj1232/student-early-stress-detection", path='final_student_dataset.csv', output_dir='./data')

SAVE_PATH = "data/final_student_dataset.csv"

def load_data() -> pd.DataFrame:
    return pd.read_csv(SAVE_PATH)