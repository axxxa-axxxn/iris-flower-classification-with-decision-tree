import pandas as pd


def predict_flower(
    model,
    label_encoder,
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
):
    """Predict the species of a new Iris flower."""

    flower = pd.DataFrame({
        "sepal_length": [sepal_length],
        "sepal_width": [sepal_width],
        "petal_length": [petal_length],
        "petal_width": [petal_width]
    })

    prediction = model.predict(flower)

    predicted_class = label_encoder.inverse_transform(
        prediction
    )

    return predicted_class[0]