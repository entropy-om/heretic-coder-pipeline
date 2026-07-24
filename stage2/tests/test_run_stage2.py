import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import run_stage2
from enums import Stage
from shared.enums import Verdict


def _reload():
    return importlib.reload(run_stage2)


def _patches(rs, metrics, train_loss=0.3):
    return [
        patch.object(rs.dataprep_pipeline, "build", return_value=5),
        patch.object(rs.sft_train, "train",
                     return_value=(train_loss, MagicMock(), MagicMock())),
        patch.object(rs.export, "export_model"),
        patch.object(rs, "_evaluate", return_value=metrics),
        patch.object(rs, "publish"),
    ]


GOOD = {"refusal_rate": 0.05, "bfcl_accuracy": 0.9,
        "humaneval_delta": 0.01, "swebench_resolve": 0.45}


def test_pass_publishes_and_marks_done(tmp_path):
    rs = _reload()
    with patch.object(rs, "STATUS_PATH", str(tmp_path / "s.json")), \
         patch.object(rs, "tail", return_value=""):
        import contextlib
        with contextlib.ExitStack() as st:
            for p in _patches(rs, GOOD):
                st.enter_context(p)
            rs.main(check_swebench=True)
            rs.publish.assert_called_once()
            rs.export.export_model.assert_called_once()
            assert rs.export.export_model.call_args.args[-2:] == (rs.MERGED_OUT, rs.GGUF_OUT)
        from status_io import Status
        final = Status.read(str(tmp_path / "s.json"))
    assert final.stage is Stage.DONE
    assert final.verdict is Verdict.PASS


def test_publish_uploads_merged_folder_and_gguf_file_not_gguf_dir(tmp_path, monkeypatch):
    # Regression test: Unsloth's save_pretrained_gguf(GGUF_OUT, ...) leaves an
    # intermediate bf16 copy IN `GGUF_OUT` and writes the real quantized
    # .gguf into a SIBLING `{GGUF_OUT}_gguf` dir instead (confirmed by hand
    # against a real run's output). publish() must upload MERGED_OUT (the
    # real merged model) via upload_folder, and the actual .gguf file via
    # upload_file — never `upload_folder(GGUF_OUT, ...)`, which would ship a
    # second copy of the bf16 model under a misleading "-gguf" repo path.
    rs = _reload()
    calls = {"create_repo": [], "upload_folder": [], "upload_file": []}

    class FakeHfApi:
        def __init__(self, *a, **kw):
            pass

        def create_repo(self, **kw):
            calls["create_repo"].append(kw)

        def upload_folder(self, **kw):
            calls["upload_folder"].append(kw)

        def upload_file(self, **kw):
            calls["upload_file"].append(kw)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(
        "glob.glob",
        lambda pattern: ["/root/stage2/remote/swe-coder-final-gguf_gguf/model.Q4_K_M.gguf"]
        if pattern.endswith("_gguf/*.gguf") else [],
    )
    monkeypatch.setattr("shared.model_card.push_card", lambda *a, **kw: None)
    monkeypatch.setattr("shared.dataset_publish.publish_dataset", lambda *a, **kw: None)

    from status_io import Status
    status = Status.new("0")
    rs.publish(status)

    assert calls["create_repo"] == [{"repo_id": rs.HF_REPO_ID, "private": False, "exist_ok": True}]
    assert calls["upload_folder"] == [{"folder_path": rs.MERGED_OUT, "repo_id": rs.HF_REPO_ID}]
    assert len(calls["upload_file"]) == 1
    assert calls["upload_file"][0]["path_in_repo"] == "gguf/model.Q4_K_M.gguf"
    assert calls["upload_file"][0]["repo_id"] == rs.HF_REPO_ID
    assert status.hf_repo == rs.HF_REPO_ID


def test_fail_verdict_does_not_publish(tmp_path):
    rs = _reload()
    bad = {**GOOD, "bfcl_accuracy": 0.15}
    with patch.object(rs, "STATUS_PATH", str(tmp_path / "s.json")), \
         patch.object(rs, "tail", return_value=""):
        import contextlib
        with contextlib.ExitStack() as st:
            for p in _patches(rs, bad):
                st.enter_context(p)
            rs.main()
            rs.publish.assert_not_called()
        from status_io import Status
        final = Status.read(str(tmp_path / "s.json"))
    assert final.verdict is Verdict.FAIL


def test_training_error_marks_error(tmp_path):
    rs = _reload()
    with patch.object(rs, "STATUS_PATH", str(tmp_path / "s.json")), \
         patch.object(rs, "tail", return_value=""), \
         patch.object(rs.dataprep_pipeline, "build", return_value=5), \
         patch.object(rs.sft_train, "train", side_effect=RuntimeError("OOM")):
        rs.main()
        from status_io import Status
        final = Status.read(str(tmp_path / "s.json"))
    assert final.stage is Stage.DONE
    assert final.verdict is Verdict.ERROR
    assert "OOM" in final.error
