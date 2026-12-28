"""Validate an SFT checkpoint or evaluate the selected checkpoint on the held-out test set."""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sft_plan import adapter_fingerprints, evaluation_settings, file_sha256 as sha256, select_best_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trip_chain.data.grpo import target_without_evidence
from trip_chain.data.sft_input import assert_disjoint, frozen_prompt, frozen_user_prompt, prompt_ids, read_annotations
from trip_chain.evaluation.chain_f1 import compare, aggregate


def write_atomic(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_split(config, split):
    if config.get("selection_metric") == "validation.overall.micro_f1" and not config.get("validation_file"):
        raise ValueError("Full SFT evaluation requires a validation split")
    available = ("validation", "test") if config.get("validation_file") else ("test",)
    if split is None:
        return available[0]
    if split not in available:
        raise ValueError(f"Unknown or unavailable evaluation split: {split}")
    return split


def resolve_epoch(run, config, split, epoch):
    """Check selection before loading model weights, and again for direct API callers."""
    if config.get("validation_file") and split == "test":
        path = run / "best_checkpoint.json"
        if not path.is_file():
            raise ValueError("Test evaluation requires best_checkpoint.json from validation")
        best = read_json(path)
        if best.get("validation_sha256") != config["validation_sha256"]:
            raise ValueError("Validation fingerprint differs from best_checkpoint.json")
        if epoch is not None and epoch != best.get("epoch"):
            raise ValueError("Test evaluation is restricted to the best validation epoch")
        epoch = best.get("epoch")
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Invalid epoch in best_checkpoint.json")
        if best != select_best_checkpoint(run, config):
            raise ValueError("best_checkpoint.json differs from the current validation selection")
    elif type(epoch) is not int or epoch < 1:
        raise ValueError("Specify a positive --epoch for this evaluation")
    return epoch


def prepare_inputs(run, tokenizer, config=None, *, split=None):
    run = Path(run)
    if config is None:
        config = read_json(run / "config.json")
    inputs, _ = prepare_split(run, tokenizer, config, resolve_split(config, split))
    return inputs


def prepare_split(run, tokenizer, config, split):
    strict_edges = config.get("require_local_edges", False)
    policy = config.get("edge_policy", "journey")
    eval_file = run / f"dataset/{split}_annotations.jsonl"
    train_file = run / "dataset/all_annotations.jsonl"
    audit = read_json(run / "input_audit.json")
    for key in (f"{split}_sha256", f"{split}_records"):
        if key in config and config[key] != audit[key]:
            raise ValueError(f"Evaluation config and input audit disagree on {key}")
    if sha256(eval_file) != audit[f"{split}_sha256"]:
        raise ValueError(f"Frozen {split} file differs from input audit")
    if sha256(train_file) != config["dataset_sha256"]:
        raise ValueError("Frozen training file differs from the prepared run")
    if config.get("index_sha256") and sha256(run / "dataset/index.csv") != config["index_sha256"]:
        raise ValueError("Frozen source index differs from the prepared run")
    rows = read_annotations(eval_file, require_local_edges=strict_edges, allowed_splits={split}, edge_policy=policy)
    if len(rows) != audit[f"{split}_records"]:
        raise ValueError(f"Frozen {split} record count differs from input audit")
    train = read_annotations(train_file, require_local_edges=strict_edges, allowed_splits={"train"}, edge_policy=policy)
    if len(train) != audit.get("train_records", len(train)) or len(train) != config.get("expected_samples", len(train)):
        raise ValueError("Frozen training record count differs from the prepared run")
    assert_disjoint(train, rows)
    system = frozen_prompt(run, config)
    user_prompt = frozen_user_prompt(run, config)
    inputs = []
    for row in rows:
        gold = target_without_evidence(row["chains"])
        ids = prompt_ids(tokenizer, system, row["text"], user_prompt)
        inputs.append((row["chunk_id"], gold, ids))
    return inputs, {row["chunk_id"]: row.get("source", "unknown") for row in rows}


def load_records(path, inputs, epoch, mode, temp, seed, *, require_local_edges=False, edge_policy="journey"):
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(records) > len(inputs):
        raise ValueError(f"Unexpected extra results in {path}")
    for i, item in enumerate(records):
        ident, gold, _ = inputs[i]
        if (item["epoch"], item["id"], item["gold"], item["mode"], item["temperature"], item["seed"]) != (
                epoch, ident, gold, mode, temp, seed + i):
            raise ValueError(f"Cannot resume {path.name}: result {i + 1} differs from the evaluation inputs")
        if item["scores"] != compare(item["raw_output"], gold, require_local_edges=require_local_edges,
                                     edge_policy=edge_policy):
            raise ValueError(f"Cannot resume {path.name}: stored score differs for {ident}")
    return records


def summarize(records):
    """Keep micro F1 intact. Count valid empty/nonempty mistakes per gold class.

    Invalid JSON, schema or edge violations count separately, never as valid empty
    predictions. Both invalid and token-limit rates use all records as denominator.
    """
    summary = aggregate([r["scores"] for r in records])
    n = len(records)
    empty = sum(not r["gold"]["chains"] for r in records)
    correct_empty = invalid_empty = false_positives = misses = 0
    for record in records:
        if not record["scores"]["json_valid"]:
            invalid_empty += not record["gold"]["chains"]
        elif not record["gold"]["chains"]:
            if record["scores"]["exact_match"]:
                correct_empty += 1
            else:
                false_positives += 1
        elif not json.loads(record["raw_output"])["chains"]:
            misses += 1
    invalid = n - summary["valid_json"]
    limited = sum(r["hit_token_limit"] for r in records)
    summary["diagnostics"] = {
        "empty_gold": empty, "nonempty_gold": n - empty,
        "empty_correct": correct_empty, "empty_invalid": invalid_empty,
        "empty_chain_accuracy": correct_empty / empty if empty else None,
        "empty_false_positives": false_positives,
        "empty_false_positive_rate": false_positives / empty if empty else None,
        "nonempty_misses": misses,
        "nonempty_miss_rate": misses / (n - empty) if n > empty else None,
        "invalid_json": invalid, "invalid_json_rate": invalid / n if n else None,
        "hit_token_limit": limited, "hit_token_limit_rate": limited / n if n else None,
    }
    return summary


def summarize_by_source(records, sources):
    groups = {}
    for record in records:
        groups.setdefault(sources[record["id"]], []).append(record)
    summary = summarize(records)
    summary["by_source"] = {source: summarize(group) for source, group in groups.items()}
    return summary


def stop_ids(model, tokenizer):
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(ids, int):
        return {ids}
    if isinstance(ids, (list, tuple)) and ids:
        return set(ids)
    return {tokenizer.eos_token_id}


def evaluate_epoch(run_dir, epoch, output_dir, model, tokenizer, *, split=None, expected_settings=None):
    """The trainer passes its model immediately after saving checkpoint-epoch-{epoch}, in eval mode."""
    import torch
    from filelock import FileLock
    run, out = Path(run_dir).resolve(), Path(output_dir).resolve()
    if model.training:
        raise ValueError("Call model.eval() before evaluating the checkpoint")
    config = read_json(run / "config.json")
    split = resolve_split(config, split)
    settings = evaluation_settings(config)
    if expected_settings is not None and settings != expected_settings:
        raise ValueError("Evaluation settings differ from those used to load the model")
    epoch = resolve_epoch(run, config, split, epoch)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".eval.lock"), timeout=0):
        seed = settings["seed"]
        checkpoint = run / f"checkpoint-epoch-{epoch}"
        inputs, sources = prepare_split(run, tokenizer, config, split)
        max_new_tokens = settings["max_new_tokens"]
        eos_ids = stop_ids(model, tokenizer)
        strict_edges = config.get("require_local_edges", False)
        policy = config.get("edge_policy", "journey")
        manifest = {
            **settings, "epoch": epoch, "adapter": str(checkpoint),
            "system_prompt_sha256": sha256(run / "system_prompt.txt"),
            f"{split}_sha256": sha256(run / f"dataset/{split}_annotations.jsonl"),
            f"{split}_records": len(inputs),
        }
        config_path = out / "config.json"
        if config.get("validation_file"):
            manifest.update(split=split, **adapter_fingerprints(checkpoint))
            if not config_path.exists() and (any(out.glob("*.jsonl")) or any(out.glob("metrics*.json"))):
                raise ValueError(f"Cannot reuse existing results without evaluation config.json: {out}")
        else:
            manifest["adapter_sha256"] = sha256(checkpoint / "adapter_model.safetensors")
        if config_path.exists() and read_json(config_path) != manifest:
            raise ValueError(f"Existing evaluation uses different settings or weights: {out}")
        write_json(config_path, manifest)
        status = {"epoch": epoch, "split": split, "state": "running", "completed": 0,
                  "total": len(inputs) * len(settings["modes"]), "pid": os.getpid()}
        def update(**kwargs):
            status.update(kwargs, updated_at=datetime.now(timezone.utc).isoformat())
            write_json(out / "job_status.json", status)
        update()
        try:
            device = next(model.parameters()).device
            summaries = {}
            for name, temp in settings["modes"].items():
                path = out / (name + ".jsonl")
                records = load_records(path, inputs, epoch, name, temp, seed,
                                       require_local_edges=strict_edges, edge_policy=policy)
                completed_before = sum(summary["samples"] for summary in summaries.values())
                update(mode=name, completed=completed_before + len(records))
                for i in range(len(records), len(inputs)):
                    ident, gold, ids = inputs[i]
                    tick = time.perf_counter()
                    torch.manual_seed(seed + i)
                    tensor = torch.tensor([ids], device=device)
                    gen_kwargs = dict(do_sample=temp is not None, use_cache=True,
                                      max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
                                      repetition_penalty=settings["repetition_penalty"])
                    if temp is not None:
                        gen_kwargs.update(temperature=temp, top_p=settings["top_p"], top_k=settings["top_k"])
                    with torch.inference_mode():
                        output = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                                **gen_kwargs)
                    tokens = output[0, len(ids):].tolist()
                    raw = tokenizer.decode(tokens, skip_special_tokens=True)
                    del output, tensor
                    records.append({"epoch": epoch, "id": ident, "mode": name,
                                    "seed": seed + i, "temperature": temp, "raw_output": raw,
                                    "gold": gold, "scores": compare(raw, gold, require_local_edges=strict_edges,
                                                                  edge_policy=policy),
                                    "new_tokens": len(tokens),
                                    "hit_token_limit": len(tokens) >= max_new_tokens and tokens[-1] not in eos_ids,
                                    "seconds": time.perf_counter() - tick})
                    # Publish only complete lines, so a killed generation can safely resume.
                    write_atomic(path, "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records))
                    update(completed=completed_before + len(records), current_sample=ident)
                    print(f"epoch={epoch} {split}={name} {i + 1}/{len(inputs)} id={ident} "
                          f"F1={records[-1]['scores']['metrics']['overall']['f1']:.4f}", flush=True)
                summaries[name] = summarize_by_source(records, sources)
                write_json(out / "metrics.partial.json", summaries)
            write_json(out / "metrics.json", summaries)
            update(state="completed", exit_code=0)
            return summaries
        except BaseException as exc:
            update(state="failed", exit_code=1, error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"),
                        help="Defaults to validation for full runs, test for legacy runs")
    parser.add_argument("--epoch", type=int, help="Required except for testing the selected checkpoint")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    cfg = read_json(run / "config.json")
    try:
        split = resolve_split(cfg, args.split)
        epoch = resolve_epoch(run, cfg, split, args.epoch)
    except ValueError as exc:
        parser.error(str(exc))
    checkpoint = run / f"checkpoint-epoch-{epoch}"
    output_root = run / "evaluations"
    if cfg.get("validation_file"):
        output_root /= split
    out = args.output_dir or output_root / f"epoch-{epoch}"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    settings = evaluation_settings(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"] if cfg.get("validation_file") else checkpoint,
                                              local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], local_files_only=True,
                                               dtype=torch.bfloat16, device_map={"": 0},
                                               attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False)
    model.eval()
    evaluate_epoch(run, epoch, out, model, tokenizer, split=split, expected_settings=settings)


if __name__ == "__main__":
    main()
