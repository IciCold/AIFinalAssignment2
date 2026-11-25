from Datafetch import load_data
from VisualizeData import visualize
import pandas as pd
def main():
    data = load_data()
    visualize(data)


if __name__ == "__main__":
    main()