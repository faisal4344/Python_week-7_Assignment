"""
assignment_pandas_matplotlib.py

Python script version of the Pandas + Matplotlib assignment.
Saves four plots into a local "plots/" folder and prints basic analysis to stdout.



"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


def main():
    try:
        # Load Iris dataset
        iris = load_iris(as_frame=True)
        df = iris.frame.copy()
        print("Dataset loaded successfully.\n")

        # Quick inspection
        print("First 5 rows:\n", df.head(), "\n")
        print("Info:\n")
        df.info()
        print("\nMissing values per column:\n", df.isnull().sum(), "\n")

        # Simple cleaning (Iris has no missing values, but shown for completeness)
        df = df.dropna()

        # Add readable species column
        df["species"] = df["target"].map({i: name for i, name in enumerate(iris.target_names)})

        # Basic stats
        print("Statistical summary:\n", df.describe(), "\n")

        # Grouping example
        grouped = df.groupby("species").mean()
        print("Mean values grouped by species:\n", grouped, "\n")

        print("Observations:\n"
              "1. Setosa generally has the smallest petal sizes.\n"
              "2. Virginica tends to have the largest petal and sepal dimensions.\n"
              "3. Versicolor lies between Setosa and Virginica.\n")

        # Create output directory for plots
        out_dir = "plots"
        os.makedirs(out_dir, exist_ok=True)

        # Plot styling
        sns.set(style="whitegrid")

        # 1) Line chart (using sample index as x) - Sepal length across samples
        plt.figure(figsize=(10, 5))
        plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
        plt.title("Line Chart: Sepal Length across Samples")
        plt.xlabel("Sample Index")
        plt.ylabel("Sepal Length (cm)")
        plt.legend()
        plt.tight_layout()
        line_path = os.path.join(out_dir, "line_sepal_length.png")
        plt.savefig(line_path)
        plt.clf()

        # 2) Bar chart - Average petal length per species
        plt.figure(figsize=(8, 5))
        sns.barplot(x="species", y="petal length (cm)", data=df)
        plt.title("Bar Chart: Average Petal Length by Species")
        plt.xlabel("Species")
        plt.ylabel("Average Petal Length (cm)")
        plt.tight_layout()
        bar_path = os.path.join(out_dir, "bar_petal_length_by_species.png")
        plt.savefig(bar_path)
        plt.clf()

        # 3) Histogram - Distribution of sepal width
        plt.figure(figsize=(8, 5))
        plt.hist(df["sepal width (cm)"], bins=15, edgecolor="black")
        plt.title("Histogram: Distribution of Sepal Width")
        plt.xlabel("Sepal Width (cm)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        hist_path = os.path.join(out_dir, "hist_sepal_width.png")
        plt.savefig(hist_path)
        plt.clf()

        # 4) Scatter plot - Sepal length vs Petal length
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
        plt.title("Scatter Plot: Sepal Length vs Petal Length")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Petal Length (cm)")
        plt.legend(title="Species")
        plt.tight_layout()
        scatter_path = os.path.join(out_dir, "scatter_sepal_vs_petal.png")
        plt.savefig(scatter_path)
        plt.clf()

        print("Plots saved to:")
        print(" - ", line_path)
        print(" - ", bar_path)
        print(" - ", hist_path)
        print(" - ", scatter_path)

    except Exception as e:
        print("An error occurred:", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
