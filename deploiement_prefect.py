from prefect import serve

from pipeline_prefect import all_flow, code_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    all_deploy = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",  # tous les jours à 02h00
    )
    train_deploy = train_flow.to_deployment(
        name="ml-pipeline-train",
        cron="0 3 * * *",  # tous les jours à 03h00
    )
    evaluate_deploy = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        cron="0 4 * * *",  # tous les jours à 04h00
    )
    code_deploy = code_flow.to_deployment(
        name="ml-pipeline-code",  # pas d'horaire : lancement manuel
    )

    serve(all_deploy, train_deploy, evaluate_deploy, code_deploy)
