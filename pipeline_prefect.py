"""Pipeline ML avec Prefect - Customer Churn."""

import argparse
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_and_log,
    save_model,
    load_model,
    evaluate_model,
)

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "classifier.joblib"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"

# Configuration Docker (à adapter)
# Nom imposé : prenom_nom_classe_mlops (en minuscules)
IMAGE_NAME = os.getenv("IMAGE_NAME", "prenom_nom_classe_mlops")
DOCKER_USERNAME = os.getenv("DOCKER_USERNAME", "votre_username_dockerhub")
CONTAINER_NAME = "churn-api"
REMOTE_IMAGE = f"{DOCKER_USERNAME}/{IMAGE_NAME}:latest"

# Fichiers Python à analyser
PYTHON_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
]


# 1. Installation des dépendances
@task(name="Install Dependencies")
def install_dependencies():
    """Installe les dépendances du projet."""
    print("Installation des dépendances...")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(REQUIREMENTS_PATH),
        ],
        check=True,
        cwd=BASE_DIR,
    )
    print("Dépendances installées avec succès.")


# 2. Préparation des données
@task(name="Prepare Data")
def prepare_data_task():
    """Charge et prépare les données."""
    print("Préparation des données...")
    return prepare_data(str(DATA_PATH))


# 3. Entraînement du modèle
@task(name="Train Model")
def train_model_task(data):
    """Entraîne le modèle."""
    print("Entraînement du modèle (suivi MLflow)...")
    model = train_and_log(data)
    return model


# 4. Sauvegarde du modèle
@task(name="Save Model")
def save_model_task(model):
    """Sauvegarde le modèle sur disque."""
    print("Sauvegarde du modèle...")
    save_model(model, str(MODEL_PATH))


# 5. Chargement du modèle
@task(name="Load Model")
def load_model_task():
    """Charge le modèle depuis le disque."""
    print("Chargement du modèle...")
    return load_model(str(MODEL_PATH))


# 6. Évaluation du modèle
@task(name="Evaluate Model")
def evaluate_model_task(model, data):
    """Évalue le modèle sur le jeu de test."""
    print("Évaluation du modèle...")
    _, x_test, _, y_test = data

    results = evaluate_model(model, x_test, y_test)

    print(f"Accuracy : {results['accuracy']:.4f}")
    print("Matrice de confusion :")
    print(results["confusion_matrix"])
    print("Rapport de classification :")
    print(results["report"])

    return results


# 7. Formatage du code avec Black
@task(name="Format Code")
def format_code():
    """Vérifie le formatage avec Black."""
    print("Vérification du formatage avec Black...")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "black",
            "--check",
            *PYTHON_FILES,
        ],
        check=True,
        cwd=BASE_DIR,
    )


# 8. Vérification de la qualité avec Pylint
@task(name="Check Code Quality")
def check_code_quality():
    """Analyse la qualité du code avec Pylint."""
    print("Analyse de la qualité du code avec Pylint...")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pylint",
            "--fail-under=7.0",
            *PYTHON_FILES,
        ],
        check=True,
        cwd=BASE_DIR,
    )


# 9. Vérification de la sécurité avec Bandit
@task(name="Check Code Security")
def check_code_security():
    """Analyse la sécurité du code avec Bandit."""
    print("Analyse de la sécurité avec Bandit...")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "bandit",
            "-r",
            *PYTHON_FILES,
        ],
        check=True,
        cwd=BASE_DIR,
    )


# 10. Exécution des tests unitaires avec Pytest
@task(name="Run Unit Tests")
def run_tests():
    """Exécute les tests unitaires avec Pytest."""
    print("Exécution des tests unitaires avec Pytest...")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "-v",
        ],
        check=True,
        cwd=BASE_DIR,
    )


# 11. Lancement de l'API FastAPI
@task(name="Start FastAPI")
def start_api():
    """Démarre l'API FastAPI avec Uvicorn."""
    print("Lancement de l'API FastAPI sur http://127.0.0.1:8000/docs ...")
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",  # nosec B104
            "--port",
            "8000",
        ],
        check=True,
        cwd=BASE_DIR,
    )


# 12. Construction de l'image Docker
@task(name="Docker Build")
def docker_build():
    """Construit l'image Docker de l'API."""
    print(f"Construction de l'image {IMAGE_NAME}...")
    subprocess.run(  # nosec B603 B607
        ["docker", "build", "-t", IMAGE_NAME, "."],
        check=True,
        cwd=BASE_DIR,
    )


# 13. Lancement du conteneur
@task(name="Docker Run")
def docker_run():
    """Lance le conteneur de l'API en arrière-plan sur le port 8000."""
    print(f"Lancement du conteneur {CONTAINER_NAME}...")
    # Supprime un ancien conteneur du même nom s'il existe
    subprocess.run(  # nosec B603 B607
        ["docker", "rm", "-f", CONTAINER_NAME],
        check=False,
        cwd=BASE_DIR,
    )
    subprocess.run(  # nosec B603 B607
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            "8000:8000",
            IMAGE_NAME,
        ],
        check=True,
        cwd=BASE_DIR,
    )
    print("API disponible sur http://127.0.0.1:8000/docs")


# 14. Tag de l'image pour Docker Hub
@task(name="Docker Tag")
def docker_tag():
    """Associe le tag Docker Hub à l'image locale."""
    print(f"Tag de l'image : {REMOTE_IMAGE}")
    subprocess.run(  # nosec B603 B607
        ["docker", "tag", IMAGE_NAME, REMOTE_IMAGE],
        check=True,
        cwd=BASE_DIR,
    )


# 15. Push de l'image sur Docker Hub (nécessite un « docker login » préalable)
@task(name="Docker Push")
def docker_push():
    """Pousse l'image sur Docker Hub."""
    print(f"Push de l'image {REMOTE_IMAGE}...")
    subprocess.run(  # nosec B603 B607
        ["docker", "push", REMOTE_IMAGE],
        check=True,
        cwd=BASE_DIR,
    )


# FLOW 1 : Vérification du code
@flow(name="code")
def code_flow():
    """Flow de vérification du code."""
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_tests()


# FLOW 2 : Pipeline complet
@flow(name="all")
def all_flow():
    """Flow complet : vérification, entraînement, évaluation."""
    code_flow()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(model, data)


# FLOW 3 : Préparation et entraînement
@flow(name="train")
def train_flow():
    """Flow de préparation et d'entraînement."""
    install_dependencies()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)


# FLOW 4 : Chargement et évaluation
@flow(name="evaluate")
def evaluate_flow():
    """Flow de chargement et d'évaluation."""
    data = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, data)


# FLOW 5 : Lancement de l'API
@flow(name="api")
def api_flow():
    """Flow de lancement de l'API."""
    start_api()


# FLOW 6 : Construction et lancement local du conteneur
@flow(name="docker")
def docker_flow():
    """Flow Docker : build puis run du conteneur."""
    docker_build()
    docker_run()


# FLOW 7 : Livraison continue (CD) : build, tag, push
@flow(name="cd")
def cd_flow():
    """Flow CD : construit, tague et publie l'image sur Docker Hub."""
    docker_build()
    docker_tag()
    docker_push()


# Lancement du pipeline
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline ML avec Prefect - Customer Churn"
    )

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code", "api", "docker", "cd"],
        default="all",
        help="Flow à exécuter",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "train":
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
    elif args.flow == "docker":
        docker_flow()
    elif args.flow == "cd":
        cd_flow()