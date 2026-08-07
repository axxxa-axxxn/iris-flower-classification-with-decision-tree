from src.data_preprocessing import (
    load_data,
    get_dataset_info,
    prepare_data
)

from src.train_model import train_model

from src.evaluate_model import evaluate_model

from src.predict import predict_flower


def main():

    # =========================
    # 1. Load Dataset
    # =========================

    df = load_data()

    print("Iris dataset loaded successfully.")

    # =========================
    # 2. Dataset Information
    # =========================

    get_dataset_info(df)

    # =========================
    # 3. Prepare Data
    # =========================

    (
        X_train,
        X_test,
        y_train,
        y_test,
        label_encoder
    ) = prepare_data(df)

    print("\n" + "=" * 50)
    print("PREPROCESSING RESULTS")
    print("=" * 50)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    print(
        f"Training features shape: {X_train.shape}"
    )

    print(
        f"Testing features shape: {X_test.shape}"
    )

    # =========================
    # 4. Train Model
    # =========================

    model = train_model(
        X_train,
        y_train
    )

    print(
        "\nDecision Tree Classifier "
        "trained successfully."
    )

    # =========================
    # 5. Feature & Class Names
    # =========================

    feature_names = X_train.columns.tolist()

    class_names = label_encoder.classes_.tolist()

    # =========================
    # 6. Evaluate Model
    # =========================

    results = evaluate_model(
        model,
        X_test,
        y_test,
        feature_names,
        class_names
    )

    # =========================
    # 7. Final Model Results
    # =========================

    print("\n" + "=" * 50)
    print("FINAL MODEL RESULTS")
    print("=" * 50)

    print(
        f"Accuracy : "
        f"{results['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{results['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{results['recall']:.4f}"
    )

    print(
        f"F1-Score : "
        f"{results['f1_score']:.4f}"
    )

    # =========================
    # 8. New Flower Prediction
    # =========================

    prediction = predict_flower(
        model,
        label_encoder,
        sepal_length=5.1,
        sepal_width=3.5,
        petal_length=1.4,
        petal_width=0.2
    )

    # =========================
    # 9. Display Prediction
    # =========================

    print("\n" + "=" * 50)
    print("IRIS FLOWER CLASSIFICATION")
    print("=" * 50)

    print("Sepal Length : 5.1")
    print("Sepal Width  : 3.5")
    print("Petal Length : 1.4")
    print("Petal Width  : 0.2")

    print(
        f"\nPrediction: {prediction.upper()}"
    )

    print("=" * 50)


if __name__ == "__main__":
    main()