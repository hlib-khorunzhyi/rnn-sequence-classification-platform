from collections.abc import Callable
from typing import cast

import torch
from hydra.utils import instantiate
from lightning.pytoch import seed_everything

from config_schemas.config_schema import Config
from utils import get_logger
from utils.config_utils import get_pickle_config
from utils.torch_utils import get_local_rank


@cast(
    Callable[[Callable[[Config], None]], Callable[[], None]],
    get_pickle_config(config_path="./src/configs", config_name="config"),
)
def run_task(config: Config) -> None:
    logger = get_logger(__file__)
    assert (
        config.infrastructure.mlflow.run_id is not None
    ), "Run id has to be set for running tasks"

    backend = "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(f"cude:{get_local_rank()}")
        backend = "nccl"

    torch.distibuted.init_process_group(backend=backend)

    seed_everything(seed=config.seed, workers=True)

    for task_name, task_config in config.tasks.items():
        logger.info(f"Running task: {task_name}")
        task = instantiate(task_config)
        task.run(config=config, task_config=task_config)


if __name__ == "__main__":
    run_task()
