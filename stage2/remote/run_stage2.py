#!/usr/bin/env python3
# stage2/remote/run_stage2.py
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # remote/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # stage2/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root -> shared

from shared import export
import sft_train
import verdict
from dataprep import pipeline as dataprep_pipeline
from dataprep.sources.crabcc import CrabccSource
from dataprep.sources.magicoder import MagicoderSource
from dataprep.sources.nebius import NebiusSource
from dataprep.sources.swegym import SWEGymSource
from dataprep.sources.toolace import ToolACESource
from dataprep.sources.xlam import XLAMSource
from enums import Stage
from shared.enums import Verdict
from status_io import Status

MODEL_SOURCE = os.environ.get("STAGE2_MODEL", "PeetPedro/gpt-oss-120b-heretic")
FAMILY = os.environ.get("STAGE2_FAMILY", "gpt_oss")  # drives delimiters + 4-bit
CRABCC_TRACE_DIR = os.environ.get("STAGE2_CRABCC_TRACES", "traces")
DATA_PATH = "train.jsonl"
SFT_OUT = "swe-coder-sft"
MERGED_OUT = "swe-coder-final"
GGUF_OUT = "swe-coder-final-gguf"
# Publish target — env-configurable so the same harness can train any base (e.g. a
# dense qwen coder on 1xH200) and publish to its own repo, not the gpt-oss default.
HF_REPO_ID = os.environ.get("STAGE2_HF_REPO", "PeetPedro/gpt-oss-120b-heretic-sft")
MAX_STEPS = int(os.environ.get("STAGE2_MAX_STEPS", "-1"))
CHECK_SWEBENCH = os.environ.get("STAGE2_CHECK_SWEBENCH", "1") == "1"
# Cost lever (plan Gemini §eval): reduced SWE-bench subset during dev rounds, full
# at the final verdict. Threaded to the eval runner via env; subset logic lands in
# the eval pass (shared/eval), not here.
CHEAP_EVAL = os.environ.get("CHEAP_EVAL", "0") == "1"
STATUS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "status.json")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_run.log")
CONTAMINATED = frozenset()  # extend if a contaminated source is added later


def update_status(status: Status, **fields) -> None:
    for name, value in fields.items():
        setattr(status, name, value)  # slots => unknown field raises
    status.updated_at = str(time.time())
    status.write(STATUS_PATH)


def tail(path: str, n_chars: int = 4000) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - n_chars))
        return f.read().decode("utf-8", errors="replace")


# SWE-Gym (issue -> gold diff) SFT data is OFF by default so it never silently
# changes the training mix; opt in per-run with STAGE2_INCLUDE_SWEGYM=1 once the
# mix is deliberately validated. It is always decontaminated against SWE-bench
# Verified inside the source.
INCLUDE_SWEGYM = os.environ.get("STAGE2_INCLUDE_SWEGYM", "0") == "1"
# Nebius verified-passing OpenHands trajectories — the dominant SWE-bench SFT
# lever, but long-context (needs a large STAGE2_MAX_SEQ_LEN) and heavy, so opt-in.
INCLUDE_NEBIUS = os.environ.get("STAGE2_INCLUDE_NEBIUS", "0") == "1"


def _sources():
    sources = [
        XLAMSource(), ToolACESource(),
        MagicoderSource(), CrabccSource(trace_dir=CRABCC_TRACE_DIR),
    ]
    if INCLUDE_SWEGYM:
        sources.append(SWEGymSource())
    if INCLUDE_NEBIUS:
        sources.append(NebiusSource())
    return sources


def _evaluate(check_swebench: bool) -> dict:
    import subprocess
    # Isolate evals from the training process (unsloth monkey-patches transformers,
    # which breaks plain model loading in eval).
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # -> /root
    stage_remote = os.path.dirname(os.path.abspath(__file__))  # where MERGED_OUT is relative to
    env = {**os.environ, "PYTHONPATH": repo_root, "HF_ALLOW_CODE_EVAL": "1",
           "EVAL_FAMILY": FAMILY,  # harmony-aware eval parsing for gpt-oss
           "CHEAP_EVAL": "1" if CHEAP_EVAL else "0"}  # eval runner reads CHEAP_EVAL
    proc = subprocess.run(
        [sys.executable, "-m", "shared.eval.run_evals", MERGED_OUT, MODEL_SOURCE,
         "1" if check_swebench else "0"],
        capture_output=True, text=True, cwd=stage_remote, env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"eval subprocess failed: {proc.stderr[-800:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("METRICS_JSON ")]
    if not lines:
        raise RuntimeError(f"eval produced no metrics: {proc.stdout[-800:]}{proc.stderr[-400:]}")
    import json as _json
    return _json.loads(lines[-1][len("METRICS_JSON "):])


PIPELINE_URL = "https://github.com/entropy-om/heretic-coder-pipeline"


def publish(status: Status) -> None:
    import glob

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=HF_REPO_ID, private=False, exist_ok=True)
    # The merged bf16 safetensors — the standard, directly-loadable HF model.
    api.upload_folder(folder_path=MERGED_OUT, repo_id=HF_REPO_ID)
    # Unsloth's save_pretrained_gguf(GGUF_OUT, ...) leaves an intermediate bf16
    # copy IN `GGUF_OUT` itself and writes the actual quantized .gguf file(s)
    # into a SIBLING `{GGUF_OUT}_gguf` directory instead — confirmed by hand
    # (GGUF_OUT held 62GB of duplicate safetensors, not a .gguf, while the real
    # 19.8GB quantized file sat one directory over). Upload that file
    # specifically, never `upload_folder(GGUF_OUT, ...)` — that silently ships
    # a second copy of the bf16 model with a misleading "-gguf" repo path and
    # never ships the thing the folder name promises.
    for gguf_path in glob.glob(os.path.join(f"{GGUF_OUT}_gguf", "*.gguf")):
        api.upload_file(path_or_fileobj=gguf_path,
                        path_in_repo=f"gguf/{os.path.basename(gguf_path)}",
                        repo_id=HF_REPO_ID)
    # Every new repo gets a model card — never ship weights without one.
    try:
        from shared.model_card import push_card
        push_card(HF_REPO_ID, MODEL_SOURCE, "sft", family=FAMILY, pipeline_url=PIPELINE_URL,
                  metrics={"train_loss": status.train_loss, "refusal_rate": status.refusal_rate,
                           "bfcl_accuracy": status.bfcl_accuracy,
                           "humaneval_delta": status.humaneval_delta,
                           "swebench_resolve": status.swebench_resolve})
    except Exception as error:  # a card failure must not fail the publish
        print(f"model card push failed (non-fatal): {error}")
    # Training data is open too — publish it alongside the weights.
    try:
        from shared.dataset_publish import publish_dataset
        publish_dataset(DATA_PATH, HF_REPO_ID)
    except Exception as error:
        print(f"dataset publish failed (non-fatal): {error}")
    # Third copy to Google Drive (best-effort; HF is primary).
    try:
        from shared.gdrive_backup import backup
        backup(GGUF_OUT, HF_REPO_ID.split("/")[-1])
    except Exception as error:
        print(f"gdrive backup failed (non-fatal): {error}")
    update_status(status, hf_repo=HF_REPO_ID)


def fail(status: Status, message: str) -> None:
    update_status(status, stage=Stage.DONE, verdict=Verdict.ERROR,
                  error=message, log_tail=tail(LOG_PATH))


def main(check_swebench: bool = True) -> None:
    status = Status.new(str(time.time()))
    status.write(STATUS_PATH)

    update_status(status, stage=Stage.PREPARING_DATA)
    try:
        dataprep_pipeline.build(_sources(), DATA_PATH, contaminated=CONTAMINATED, family=FAMILY)
    except Exception as error:
        return fail(status, f"data prep failed: {error}")

    update_status(status, stage=Stage.TRAINING)
    try:
        loss, model, tokenizer = sft_train.train(MODEL_SOURCE, DATA_PATH, SFT_OUT,
                                                 max_steps=MAX_STEPS, family=FAMILY)
        update_status(status, train_loss=loss)
        export.export_model(model, tokenizer, MERGED_OUT, GGUF_OUT)
    except Exception as error:
        return fail(status, f"training failed: {error}")

    update_status(status, stage=Stage.EVALUATING)
    try:
        metrics = _evaluate(check_swebench)
    except Exception as error:
        return fail(status, f"evaluation failed: {error}")

    result = verdict.compute_verdict(metrics, check_swebench=check_swebench)
    update_status(
        status,
        refusal_rate=metrics["refusal_rate"],
        bfcl_accuracy=metrics["bfcl_accuracy"],
        humaneval_delta=metrics["humaneval_delta"],
        swebench_resolve=metrics["swebench_resolve"],
        verdict=result.verdict,
        error=None if result.passed else str(result),
    )

    match result.verdict:
        case Verdict.PASS:
            try:
                publish(status)
            except Exception as error:
                update_status(status, error=f"HF publish failed: {error}")
        case _:
            pass

    update_status(status, stage=Stage.DONE, log_tail=tail(LOG_PATH))


if __name__ == "__main__":
    main(CHECK_SWEBENCH)
