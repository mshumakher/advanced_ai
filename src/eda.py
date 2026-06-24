import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, REPORTS_DIR, TARGET_COLUMN, ensure_directories


class EDAAnalyzer:
    """Generate simple summaries and plots for preliminary data analysis."""

    def run(self, df: pd.DataFrame) -> None:
        ensure_directories()
        numeric_df = df.select_dtypes(include="number")

        df.describe().to_csv(REPORTS_DIR / "descriptive_statistics.csv")
        df[TARGET_COLUMN].value_counts().rename_axis(TARGET_COLUMN).reset_index(name="count").to_csv(
            REPORTS_DIR / "class_distribution.csv", index=False
        )
        numeric_df.corr().to_csv(REPORTS_DIR / "correlation_matrix.csv")

        self._class_distribution_plot(df)
        self._correlation_heatmap(numeric_df)
        self._feature_histograms(numeric_df)
        self._boxplots_by_class(df, numeric_df.columns)

    def _class_distribution_plot(self, df: pd.DataFrame) -> None:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, palette="Set2", legend=False)
        plt.title("Class Distribution")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
        plt.close()

    def _correlation_heatmap(self, numeric_df: pd.DataFrame) -> None:
        plt.figure(figsize=(9, 7))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
        plt.close()

    def _feature_histograms(self, numeric_df: pd.DataFrame) -> None:
        numeric_df.hist(figsize=(12, 8), bins=20)
        plt.suptitle("Feature Histograms")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "feature_histograms.png", dpi=150)
        plt.close()

    def _boxplots_by_class(self, df: pd.DataFrame, numeric_columns) -> None:
        melted = df.melt(id_vars=TARGET_COLUMN, value_vars=list(numeric_columns))
        plt.figure(figsize=(12, 7))
        sns.boxplot(data=melted, x="variable", y="value", hue=TARGET_COLUMN)
        plt.xticks(rotation=45, ha="right")
        plt.title("Feature Boxplots by Class")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "boxplots_by_class.png", dpi=150)
        plt.close()

