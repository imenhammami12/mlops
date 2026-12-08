"""Pipeline ML : préparation, entraînement, évaluation, sauvegarde et suivi MLflow."""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"

# Configuration MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "Churn_Prediction")


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge le CSV et le prétraite.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire du split.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un Random Forest.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle.

    Returns:
        dict: accuracy, matrice de confusion et rapport de classification.
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }


def setup_mlflow():
    """Configure MLflow (serveur de suivi et expérience).

    MLflow est importé ici (et non en haut du fichier) pour que l'API et
    l'image Docker n'aient pas besoin de MLflow pour charger un modèle.
    """
    import mlflow  # pylint: disable=import-outside-toplevel

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    return mlflow


def train_and_log(data, n_estimators=100, random_state=42):
    """Entraîne le modèle et enregistre le run dans MLflow.

    Enregistre : hyperparamètres (log_param), métriques (log_metric)
    et le modèle (mlflow.sklearn.log_model).

    Args:
        data (tuple): X_train, X_test, y_train, y_test.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine aléatoire.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    mlflow = setup_mlflow()
    X_train, X_test, y_train, y_test = data

    with mlflow.start_run(run_name="random_forest"):
        # Hyperparamètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_features", X_train.shape[1])

        # Entraînement
        model = train_model(
            X_train, y_train, n_estimators=n_estimators, random_state=random_state
        )

        # Métriques
        y_pred = model.predict(X_test)
        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("precision", precision_score(y_test, y_pred, zero_division=0))
        mlflow.log_metric("recall", recall_score(y_test, y_pred, zero_division=0))
        mlflow.log_metric("f1_score", f1_score(y_test, y_pred, zero_division=0))

        # Modèle
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
        )

    return model


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé.

    Raises:
        FileNotFoundError: si le fichier n'existe pas.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    return joblib.load(path)