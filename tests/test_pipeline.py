import numpy as np
import pandas as pd

from model_pipeline import train_model, evaluate_model


def test_train_model():
    X_train = pd.DataFrame(
        {
            "age": [25, 30, 35, 40, 45, 50],
            "salary": [2000, 3000, 4000, 5000, 6000, 7000],
        }
    )

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(X_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    X_test = pd.DataFrame({"age": [25, 45], "salary": [2000, 6000]})

    y_test = np.array([0, 1])

    model = train_model(
        pd.DataFrame(
            {
                "age": [25, 30, 35, 40, 45, 50],
                "salary": [2000, 3000, 4000, 5000, 6000, 7000],
            }
        ),
        np.array([0, 0, 0, 1, 1, 1]),
    )

    results = evaluate_model(model, X_test, y_test)

    assert "accuracy" in results
    assert "confusion_matrix" in results
    assert "report" in results
    assert 0 <= results["accuracy"] <= 1
