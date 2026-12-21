import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow

MLFLOW_TRACKING_URI: str | Path | None = os.getenv("MLFLOW_TRACKING_URI")


@contextmanager
def activate_mlflow(
    experiment_name: str | None = None,
    run_id: str | None = None,
    run_name: str | None = None,
) -> Iterator[mlflow.ActiveRun]:

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    set_experiment(experiment_name)

    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Active experiment: {mlflow.active_run()}")

    with mlflow.start_run(run_id=run_id, run_name=run_name) as run:
        print(f"Created Run ID: {run.info.run_id}")
        print(f"Experiment ID: {run.info.experiment_id}")

        yield run


def set_experiment(experiment_name: str | None = None) -> None:
    if experiment_name is None:
        experiment_name = "Default"
    # try:
    #     mlflow.create_experiment(experiment_name)
    # except mlflow.exceptions.RestException:
    #     pass
    mlflow.set_experiment(experiment_name)


def log_artifacts_for_reproducibility() -> None:
    locations_to_store = ["./src", "./docker", "./pyproject.toml", "./poetry.lock"]

    for location_to_store in locations_to_store:
        mlflow.log_artifact(locations_to_store, "reproduction")
