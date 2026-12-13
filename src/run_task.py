from collections.abc import Callable
from pathlib import Path
from typing import cast

# from hydra.utils import instantiate
from config_schemas.config_schema import Config
from utils import get_logger
from utils.config_utils import get_pickle_config


@cast(
    Callable[[Callable[[Config], None]], Callable[[], None]],
    get_pickle_config(
        config_path="src/configs/automatically_generated", config_name="config"
    ),
)
def run_task(config: Config) -> None:
    logger = get_logger(Path(__file__).name)  # noqa: F841


if __name__ == "__main__":
    run_task()
