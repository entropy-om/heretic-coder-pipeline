import sys
import types

from shared.dataset_publish import dataset_repo_id, publish_dataset


def test_dataset_repo_id_suffixes_model_repo():
    assert dataset_repo_id("PeetPedro/foo-sft") == "PeetPedro/foo-sft-data"


def test_publish_dataset_creates_public_dataset_repo_and_uploads_file(monkeypatch):
    calls = {"create_repo": [], "upload_file": []}

    class FakeHfApi:
        def __init__(self, *a, **kw):
            pass

        def create_repo(self, **kw):
            calls["create_repo"].append(kw)

        def upload_file(self, **kw):
            calls["upload_file"].append(kw)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    repo_id = publish_dataset("train.jsonl", "PeetPedro/foo-sft")

    assert repo_id == "PeetPedro/foo-sft-data"
    assert calls["create_repo"] == [{
        "repo_id": "PeetPedro/foo-sft-data", "repo_type": "dataset",
        "private": False, "exist_ok": True,
    }]
    assert calls["upload_file"] == [{
        "path_or_fileobj": "train.jsonl", "path_in_repo": "train.jsonl",
        "repo_id": "PeetPedro/foo-sft-data", "repo_type": "dataset",
        "commit_message": "Add/update training data (auto)",
    }]
