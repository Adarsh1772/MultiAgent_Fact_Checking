
from src.data_loader import load_fever_data
from src.train_models import create_models, train_models
from src.evaluate import evaluate_models


def main():

    print("\n====================================")
    print(" THREE-CLASS FEVER FACT VERIFICATION")
    print("====================================")

    # Step 1: Load dataset
    X_train, X_test, y_train, y_test = load_fever_data()

    # Step 2: Create baseline models
    models = create_models()

    # Step 3: Train models
    trained_models = train_models(
        models,
        X_train,
        y_train
    )

    # Step 4: Evaluate models
    evaluate_models(
        trained_models,
        X_test,
        y_test
    )

    print("\nProject execution completed successfully!")


if __name__ == "__main__":
    main()
