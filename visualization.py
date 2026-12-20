"""Create simple charts for the customer churn dataset.

Run: python visualization.py
Charts are saved in the charts/ folder.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "customer_churn.csv"
OUTPUT_DIR = BASE_DIR / "charts"


def main():
    data = pd.read_csv(DATA_FILE)
    OUTPUT_DIR.mkdir(exist_ok=True)

    churn_counts = data["Churn"].value_counts()
    plt.figure(figsize=(6, 4))
    churn_counts.plot(kind="bar")
    plt.title("Customer Churn Count (sample data)")
    plt.xlabel("Churn")
    plt.ylabel("Number of customers")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "churn_count.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    data.boxplot(column="MonthlyCharges", by="Churn")
    plt.title("Monthly Charges by Churn Status")
    plt.suptitle("")
    plt.xlabel("Churn")
    plt.ylabel("Monthly charges")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_charges_by_churn.png", dpi=150)
    plt.close()

    print(f"Charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
