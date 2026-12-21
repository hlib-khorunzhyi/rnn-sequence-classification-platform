import itertools
import os
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.pyplot import figure
from torch import Tensor


def plot_confusion_matrix(confusion_matrix: Tensor, class_names: list[str]) -> Any:
    cm = confusion_matrix.cpu().detach().numpy()

    figure(num=None, figsize=(16, 12), dpi=60, facecolor="w", edgecolor="k")
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Purples)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=20)
    plt.yticks(tick_marks, class_names, fontsize=20)

    fmt = "d"
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j,
            i,
            format(cm[i, j], fmt),
            horizontalaligment="center",
            color="white" if cm[i, j] > thresh else "black",
        )

    plt.title("Confusion matrix")
    plt.ylabel("Actual label", fontsize=20)
    plt.xlabel("Predicted label", fontsize=20)
    plt.tight_layout()

    return plt.figure

    # save_path = f"/tmp/{self.prefix}cm.png"
    # plt.savefig(save_path, format="png")
    # mlflow.log_artifact(save_path)
    # Path(save_path).unlink()
    # plt.close()


def get_local_rank() -> int:
    return int(os.getenv("LOCAL_RANK", "-1"))
