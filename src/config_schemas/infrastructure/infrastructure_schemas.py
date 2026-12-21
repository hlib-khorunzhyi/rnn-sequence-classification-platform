from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import SI

# from configs.infrastructure.instance_group_creator_configs import (
#     InstanceGroupCreatorConfig,
# )


@dataclass
class MLFflowConfig:
    mlflow_external_tracking_uri: str = SI(
        "${oc.env:MLFLOW_TRACKING_URI,localhost:6101}"
    )
    mlflow_internal_tracking_uri: str = SI(
        "${oc.env:MLFLOW_INTERNAL_TRACKING_URI,localhost:6101}"
    )
    experiment_name: str = "Default"
    run_name: str | None = None
    run_id: str | None = None
    experiment_id: str | None = None
    experiment_url: str = SI(
        "${.mlflow_external_tracking_uri}/#/experiments/${.experiment_id}/runs/${.run_id}"
    )
    artifact_uri: str | None = None


@dataclass
class IAMConfig:
    project_id: str = SI("${..project_id}")
    service_account_email: str = "518542117565-compute@developer.gserviceaccount.com"


@dataclass
class InfrastructureConfig:
    project_id: str = "project-0aa8e71e-af82-45b5-a31"
    region: str = "europe-west4"
    zone: str = "${.region}-a"
    network: str = "default"
    # instance_group_creator: InstanceGroupCreatorConfig = field(default_factory=InstanceGroupCreatorConfig)
    mlflow: MLFflowConfig = field(default_factory=MLFflowConfig)
    iam: IAMConfig = field(default_factory=IAMConfig)


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(
        name="infrastructure_schema", group="infrastructure", node=InfrastructureConfig
    )
