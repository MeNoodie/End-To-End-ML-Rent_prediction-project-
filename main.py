import logging
from pathlib import Path
from data_loader import load_cleaned_data, prepare_features_and_target, split_data
from preprocessor import create_preprocessor
from model_trainer import get_model, create_model_pipeline, train_and_evaluate_model
 

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """
    Main function to run the rent prediction pipeline.
    """
    logger.info("Starting rent prediction pipeline")

    # Define data path
    data_path = Path(__file__).parent / "Rent_prediction" / "dataset" / "cleaned_data.csv"

    # Load and prepare data
    logger.info("Loading data")
    df = load_cleaned_data(str(data_path))
    logger.info(f"Data loaded: {df.shape}")

    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    logger.info(f"Data split: Train {X_train.shape}, Test {X_test.shape}")

    # Create preprocessor
    preprocessor = create_preprocessor()
    logger.info("Preprocessor created")

    # Models to train
    model_names = ["linear", "decision_tree", "random_forest", "gradient_boosting", "xgboost"]

    # Train and evaluate each model
    results = {}
    for model_name in model_names:
        logger.info(f"Training {model_name} model")
        model = get_model(model_name)
        pipeline = create_model_pipeline(model, preprocessor)
        result = train_and_evaluate_model(pipeline, X_train, X_test, y_train, y_test)
        results[model_name] = result

        logger.info(f"{model_name.upper()} - MAE: {result['MAE']:.2f}, R2: {result['R2']:.4f}")

    # Print summary
    print("\nModel Comparison:")
    print("-" * 50)
    for name, res in results.items():
        print(f"{name.upper():<15}: MAE={res['MAE']:.2f}, R2={res['R2']:.4f}")

    logger.info("Pipeline completed")


if __name__ == "__main__":
    main()