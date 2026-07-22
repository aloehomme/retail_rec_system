"""ClearML experiment tracking for offline recommender evaluation.

`log_eval_to_clearml` takes one results table (rows = pipelines/models, columns =
metrics) and logs **each row as its own ClearML task**, so every pipeline becomes
a separate, comparable experiment in the ClearML "Compare experiments" view.

Each task stores:
  * hyperparameters  – shared eval settings + per-model extras (e.g. repeat_weight)
  * metrics          – every column reported as a single value (comparable across tasks)
  * results table    – the whole family's table, for context
  * (optional) figure – a comparison chart

Example
-------
>>> from src.experiment_tracking import log_eval_to_clearml
>>> log_eval_to_clearml("infinite_items", res_inf,
...                      params={"K": 10, "N_EVAL": 2000, "split": 0.8},
...                      per_model_params={"infinite_als": {"repeat_weight": 1},
...                                        "infinite_tifu_knn": {"repeat_weight": 8}})
"""
from __future__ import annotations

import os
import pickle

import pandas as pd

# Project root, so the default model directory resolves from any cwd (e.g. research/).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scrub_git(task) -> None:
    """Blank the git repository/commit/diff ClearML auto-detects.

    The working tree points at a public upstream (torchme/mfdp) that must not be
    attached to our experiments, so we clear the detected VCS info on the task.
    """
    try:
        task.set_script(repository="", branch="", commit="", diff="")
    except Exception:  # noqa: BLE001 - best-effort, never break logging
        pass


def log_eval_to_clearml(
    family: str,
    results: pd.DataFrame,
    params: dict | None = None,
    per_model_params: dict | None = None,
    project_name: str = "MFDP/offline_eval",
    figure=None,
    tags: list[str] | None = None,
) -> list[str]:
    """Log every row of `results` as its own ClearML task.

    Parameters
    ----------
    family : str
        Pipeline family, e.g. "infinite_items". Used as a task tag.
    results : pd.DataFrame
        Index = model/pipeline name, columns = metric values.
    params : dict, optional
        Hyperparameters shared by all models in the family (K, N_EVAL, split, ...).
    per_model_params : dict, optional
        Extra params keyed by model name, e.g. {"infinite_als": {"repeat_weight": 1}}.
    project_name : str, optional
        ClearML project. Default "MFDP/offline_eval".
    figure : matplotlib Figure, optional
        Comparison chart to attach to each experiment.
    tags : list[str], optional
        Extra tags added to every task.

    Returns
    -------
    list[str]
        The ids of the tasks that were logged.
    """
    from clearml import Task

    params = params or {}
    per_model_params = per_model_params or {}
    task_ids: list[str] = []

    for model, row in results.iterrows():
        model = str(model)
        try:
            task = Task.init(
                project_name=project_name,
                task_name=model,
                reuse_last_task_id=False,      # keep every run as its own experiment
                auto_connect_frameworks=False,
                auto_connect_streams=False,
            )
            _scrub_git(task)
            task.add_tags([family] + (tags or []))
            task.connect({"family": family, "model": model,
                          **params, **per_model_params.get(model, {})})

            logger = task.get_logger()
            for metric, value in row.items():
                if pd.notna(value):
                    logger.report_single_value(str(metric), float(value))
            logger.report_table("results", family, table_plot=results.reset_index())
            if figure is not None:
                logger.report_matplotlib_figure(f"{family} comparison", model, figure, report_image=True)

            task.close()
            task_ids.append(task.id)
        except Exception as exc:  # noqa: BLE001 - never let logging break the eval
            print(f"[clearml] failed to log '{model}': {exc}")

    return task_ids


def log_model_to_clearml(
    model,
    model_name: str,
    save_dir: str | None = None,
    project_name: str = "retail_rec_system/offline_eval/models",
    params: dict | None = None,
    tags: list[str] | None = None,
    artifact_name: str | None = None,
) -> tuple[str, str | None]:
    """Pickle an already-fitted model to ``src/model`` and upload it to ClearML.

    This is the "deploy the trained model" half of the lifecycle: training
    happens elsewhere (see ``validation.fit_implicit_als`` for the reference
    train+log flow), and this function persists the result the way production
    serving expects it — a pickle in ``src/model/{model_name}.pickle`` that
    ``recommend.py`` loads and caches — while also registering the artifact in
    ClearML so the served model is versioned and reproducible.

    Parameters
    ----------
    model : object
        Any picklable fitted model (e.g. an ``implicit`` ALS instance).
    model_name : str
        Base name for both the pickle file and the ClearML task, e.g. ``"als"``.
    save_dir : str, optional
        Directory for the pickle. Defaults to ``<project_root>/src/model``.
    project_name : str, optional
        ClearML project (folder) for the model artifact.
    params : dict, optional
        Hyperparameters / provenance to record on the ClearML task.
    tags : list[str], optional
        Extra tags added to the task (``"model"`` is always included).
    artifact_name : str, optional
        Name of the uploaded artifact. Defaults to ``"{model_name}_pickle"``.

    Returns
    -------
    tuple[str, str | None]
        ``(pickle_path, clearml_task_id)``. The task id is ``None`` if the
        ClearML upload failed (the local pickle is still written).
    """
    if save_dir is None:
        save_dir = os.path.join(_PROJECT_ROOT, "src", "model")
    os.makedirs(save_dir, exist_ok=True)

    path = os.path.join(save_dir, f"{model_name}.pickle")
    with open(path, "wb") as f:
        pickle.dump(model, f)

    task_id: str | None = None
    try:
        from clearml import Task

        task = Task.init(
            project_name=project_name,
            task_name=model_name,
            reuse_last_task_id=False,      # each upload is its own versioned artifact
            auto_connect_frameworks=False,
            auto_connect_streams=False,
        )
        _scrub_git(task)
        task.add_tags(["model"] + (tags or []))
        if params:
            task.connect(params)
        task.upload_artifact(artifact_name or f"{model_name}_pickle", artifact_object=path)
        task_id = task.id
        task.close()
    except Exception as exc:  # noqa: BLE001 - never let logging break a saved model
        print(f"[clearml] failed to upload model '{model_name}': {exc}")

    return path, task_id


def log_artifacts_to_clearml(artifacts, task_name, project_name, params=None, tags=None):
    """Create one ClearML task and attach a set of artifacts.

    ``artifacts`` maps an artifact name to either a **file path** (str) or a
    **Python object** (e.g. a pandas DataFrame) — ClearML serializes both. Used
    to register the offline-eval datasets (train/test as DataFrames) and the
    trained model pickles (by path). ``params`` is connected as task metadata.

    Returns the ClearML task id, or ``None`` if the upload failed / nothing to do.
    """
    if not artifacts and not params:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=project_name,
            task_name=task_name,
            reuse_last_task_id=False,
            auto_connect_frameworks=False,
            auto_connect_streams=False,
        )
        _scrub_git(task)
        if tags:
            task.add_tags(tags)
        if params:
            task.connect(params)
        for name, obj in (artifacts or {}).items():
            task.upload_artifact(name, artifact_object=obj)
        task_id = task.id
        task.close()
        return task_id
    except Exception as exc:  # noqa: BLE001 - reporting must not break the run
        print(f"[clearml] failed to log artifacts '{task_name}': {exc}")
        return None
