import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.tree import plot_tree


OUTPUT_DIR = "outputs"


def evaluate_model(model, X_test, y_test, feature_names, class_names):
    """Evaluate the trained Decision Tree model."""

    # =========================
    # 1. Make Predictions
    # =========================

    y_pred = model.predict(X_test)

    # =========================
    # 2. Calculate Metrics
    # =========================

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # =========================
    # 3. Print Metrics
    # =========================

    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

    # =========================
    # 4. Classification Report
    # =========================

    report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # =========================
    # 5. Save Metrics
    # =========================

    with open(
        f"{OUTPUT_DIR}/metrics.txt",
        "w"
    ) as file:

        file.write("Iris Flower Classification\n")
        file.write("=" * 40 + "\n\n")

        file.write(
            f"Accuracy : {accuracy:.4f}\n"
        )

        file.write(
            f"Precision: {precision:.4f}\n"
        )

        file.write(
            f"Recall   : {recall:.4f}\n"
        )

        file.write(
            f"F1-Score : {f1:.4f}\n\n"
        )

        file.write("Classification Report:\n")
        file.write(report)

    # =========================
    # 6. Confusion Matrix
    # =========================

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot()

    plt.title("Iris Flower Classification - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/confusion_matrix.png"
    )

    plt.close()

    # =========================
    # 7. Feature Importance
    # =========================

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance_df)

    plt.figure(figsize=(8, 5))

    plt.bar(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title("Decision Tree Feature Importance")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/feature_importance.png"
    )

    plt.close()

    # =========================
    # 8. Decision Tree Plot
    # =========================

    plt.figure(figsize=(16, 10))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True
    )

    plt.title("Decision Tree Classifier")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/decision_tree.png"
    )

    plt.close()

    # =========================
    # 9. Save Predictions
    # =========================

    predictions_df = pd.DataFrame({
        "Actual": [
            class_names[value]
            for value in y_test
        ],
        "Predicted": [
            class_names[value]
            for value in y_pred
        ]
    })

    predictions_df.to_csv(
        f"{OUTPUT_DIR}/predictions.csv",
        index=False
    )

    # =========================
    # 10. Return Results
    # =========================

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "y_pred": y_pred
    }