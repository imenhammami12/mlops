import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

CSV_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn bancaire")
    parser.add_argument(
        "--prepare", action="store_true", help="Charger et prétraiter les données"
    )
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument("--data", default=CSV_PATH, help="Chemin du fichier CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="Chemin du fichier modèle")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate):
        parser.print_help()
        return

    # Les données sont nécessaires pour chaque étape
    x_train, x_test, y_train, y_test = prepare_data(args.data)

    if args.prepare:
        print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")

    if args.train:
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.evaluate:
        model = load_model(args.model)
        res = evaluate_model(model, x_test, y_test)
        print(f"Accuracy : {res['accuracy']:.4f}")
        print("Matrice de confusion :")
        print(res["confusion_matrix"])
        print(res["report"])


if __name__ == "__main__":
    main()
