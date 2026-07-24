"""Reusable Hugging Face dataset publisher.

Every stage that builds a training-data file calls `publish_dataset(...)` so the
data behind a published model is never hidden — dataset repos are public HF
`repo_type="dataset"` repos, mirroring the model-repo open policy. GPU-free
(stdlib only); the HfApi import is function-local.
"""
import os


def dataset_repo_id(model_repo_id: str) -> str:
    return f"{model_repo_id}-data"


def publish_dataset(data_path: str, model_repo_id: str, *, token: str | None = None) -> str:
    """Upload the training-data file used to produce `model_repo_id` to its own
    public dataset repo (`<model_repo_id>-data`). Returns the dataset repo id.
    Best-effort: callers should treat a raised exception as non-fatal — the
    model weights are the deliverable, the data is a transparency add-on."""
    from huggingface_hub import HfApi
    repo_id = dataset_repo_id(model_repo_id)
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=data_path, path_in_repo=os.path.basename(data_path),
        repo_id=repo_id, repo_type="dataset",
        commit_message="Add/update training data (auto)",
    )
    return repo_id
