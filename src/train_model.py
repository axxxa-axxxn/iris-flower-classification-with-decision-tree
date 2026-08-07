from sklearn.tree import DecisionTreeClassifier


def train_model(X_train, y_train):
    """Train a Decision Tree Classifier."""

    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model