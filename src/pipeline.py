from src.config import PROCESSED_FILE, ensure_directories
from src.data_loader import DataLoader
from src.eda import EDAAnalyzer
from src.evaluation import Evaluator
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.preprocessing import Preprocessor


class VertebralColumnPipeline:
    """Run the complete machine learning workflow."""

    def run(self):
        ensure_directories()

        data_loader = DataLoader()
        df = data_loader.load_data()
        print(f"Loaded dataset with shape: {df.shape}")

        EDAAnalyzer().run(df)
        print("EDA reports and figures saved.")

        engineered_df = FeatureEngineer().transform(df)
        engineered_df.to_csv(PROCESSED_FILE, index=False)

        preprocessor = Preprocessor()
        X, y = preprocessor.separate_features_target(engineered_df)
        X_train, X_validation, X_test, y_train, y_validation, y_test = preprocessor.split_data(X, y)
        print(f"Split sizes: train={len(X_train)}, validation={len(X_validation)}, test={len(X_test)}")

        trainer = ModelTrainer(preprocessor)
        models = trainer.train_models(X_train, y_train)
        models.update(trainer.tune_models(X_train, y_train))

        best_name, test_metrics = Evaluator().evaluate_models(
            models, X_validation, y_validation, X_test, y_test
        )
        print(f"Best model: {best_name}")
        print(f"Test metrics: {test_metrics}")
        return best_name, test_metrics

