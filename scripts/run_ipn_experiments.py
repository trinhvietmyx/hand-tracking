"""Run the pre-registered IPN source, feature and architecture experiments."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_tracking.config import load_config
from hand_tracking.dataset import load_split
from hand_tracking.evaluation import evaluate_split
from hand_tracking.ipn_experiments import common_sample_ids
from hand_tracking.ipn_hands import prepare_dataset, read_manifest
from hand_tracking.ipn_sources import checksum
from hand_tracking.training import train_model


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False) + "\n", encoding="utf-8")


def _read_plan(path):
    plan_path = Path(path)
    if not plan_path.is_absolute():
        plan_path = ROOT / plan_path
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    required = {
        "base_config", "output_root", "variant_dataset_root", "dataset_roots",
        "landmark_sources", "representations", "depths", "hidden_sizes",
        "sequence_lengths", "seeds", "screen_seed", "validation_subjects",
        "split_seed", "epochs", "batch_size", "threads", "patience", "min_delta",
        "mirror_training", "latency_warmup", "latency_repeats",
    }
    if set(plan) != required:
        raise ValueError("Experiment plan has missing or unknown keys.")
    if set(plan["dataset_roots"]) != set(plan["landmark_sources"]):
        raise ValueError("Every planned landmark source needs a separate dataset root.")
    if len(set(plan["seeds"])) != 3 or plan["screen_seed"] not in plan["seeds"]:
        raise ValueError("The registered seed set must contain exactly three seeds including screen_seed.")
    return plan


def _project_path(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def _data_config(base, plan, source, length):
    if source not in plan["landmark_sources"]:
        raise ValueError(f"Unregistered landmark source: {source}")
    if length == base.sequence_length:
        processed = _project_path(ROOT, plan["dataset_roots"][source])
    else:
        variant_root = _project_path(ROOT, plan["variant_dataset_root"])
        processed = variant_root / source / f"len{length}"
        previous = variant_root / f"{source}_len{length}"
        if not processed.exists() and previous.is_dir():
            processed = previous
    return replace(base, landmark_source=source, sequence_length=length,
                   processed_dir=processed)


def _ensure_dataset(config, plan):
    if config.processed_dir.exists():
        read_manifest(config)
        for split in ("train", "validation"):
            load_split(config, split)
        return {"status": "reused", "landmark_source": config.landmark_source,
                "processed_dir": config.processed_dir.relative_to(ROOT).as_posix()}
    summary = prepare_dataset(
        config,
        validation_subjects=plan["validation_subjects"],
        seed=plan["split_seed"],
    )
    return {"status": "prepared", "landmark_source": config.landmark_source,
            "processed_dir": config.processed_dir.relative_to(ROOT).as_posix(),
            "samples": {split: record["samples"] for split, record in summary["splits"].items()}}


def _manifest_rows(config, split):
    manifest = read_manifest(config)
    return [row for row in manifest["rows"] if row["split"] == split]


def _aligned_ids(configs, split):
    groups = []
    for config in configs:
        _, _, rows = load_split(config, split)
        groups.append(rows)
    return common_sample_ids(*groups)


def _common_filter(configs, splits=("train", "validation")):
    return {split: _aligned_ids(configs, split) for split in splits}


def _sequence_length_eval_ids(source, aligned_validation_ids, cross_source_validation_ids):
    """Keep every sequence-length score on the same validation endpoints."""
    if source == "mediapipe_hands":
        return {source: aligned_validation_ids}
    return {
        source: aligned_validation_ids,
        "mediapipe_hands": cross_source_validation_ids,
    }


def _data_filter_hash(sample_ids):
    if sample_ids is None:
        return None
    import hashlib
    return hashlib.sha256(json.dumps(
        {key: sorted(value) for key, value in sample_ids.items()},
        sort_keys=True,
    ).encode("utf-8")).hexdigest()


def _run_id(stage, params):
    return (f"{stage}_{params['landmark_source']}_{params['representation']}"
            f"_l{params['num_layers']}_h{params['hidden_size']}"
            f"_t{params['sequence_length']}_s{params['seed']}"
            f"_a{int(params['mirror_training'])}")


def _validate_existing_run(target):
    run_path = target / "run.json"
    if not run_path.is_file():
        raise ValueError(f"Incomplete run directory exists and was not overwritten: {target}")
    record = json.loads(run_path.read_text(encoding="utf-8"))
    if (record.get("run_id") != target.name
            or record.get("stage") != target.parent.name
            or not isinstance(record.get("artifact_sha256"), dict)):
        raise ValueError(f"Existing run metadata does not match its directory: {target}")
    for name, expected in record.get("artifact_sha256", {}).items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid artifact path in existing run metadata: {name}")
        path = target / name
        if not path.is_file() or checksum(path) != expected:
            raise ValueError(f"Existing experiment artifact failed integrity check: {path}")
    return record


def _run_cell(stage, plan, base, params, evaluation_sources, *,
              sample_ids_by_split=None, evaluation_ids_by_source=None):
    run_id = _run_id(stage, params)
    target = _project_path(ROOT, plan["output_root"]) / stage / run_id
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        record = _validate_existing_run(target)
        if record.get("parameters") != params:
            raise ValueError(f"Existing run parameters differ from the registered cell: {target}")
        return record

    source = params["landmark_source"]
    data_config = _data_config(base, plan, source, params["sequence_length"])
    _ensure_dataset(data_config, plan)
    started_at = datetime.now(timezone.utc).isoformat()
    model_config_values = {
        "landmark_source": source,
        "relative_wrist": params["representation"] == "motion_relative",
        "mirror_training": params["mirror_training"],
        "sequence_length": params["sequence_length"],
        "hidden_size": params["hidden_size"],
        "num_layers": params["num_layers"],
        "processed_dir": data_config.processed_dir,
    }
    started = perf_counter()
    with TemporaryDirectory(prefix=f".pending-{run_id}-", dir=target.parent) as temporary_name:
        temporary = Path(temporary_name)
        model_config = replace(
            base,
            **model_config_values,
            output_dir=temporary,
            checkpoint_path=temporary / "model.pt",
        )
        run_config = {
            **params,
            "base_config": plan["base_config"],
            "processed_dir": data_config.processed_dir.relative_to(ROOT).as_posix(),
            "output_dir": target.relative_to(ROOT).as_posix(),
            "checkpoint_path": (target / "model.pt").relative_to(ROOT).as_posix(),
            "sample_filter_sha256": _data_filter_hash(sample_ids_by_split),
            "train_sample_count": len(sample_ids_by_split["train"])
            if sample_ids_by_split else None,
            "validation_sample_count": len(sample_ids_by_split["validation"])
            if sample_ids_by_split else None,
            "manifest_sha256": checksum(data_config.processed_dir / "manifest.json"),
        }
        _write_json(temporary / "run_config.json", run_config)
        log_path = temporary / "run.log"
        with log_path.open("w", encoding="utf-8") as log_stream:
            tee = _Tee(sys.stdout, log_stream)
            with redirect_stdout(tee):
                training = train_model(
                    model_config,
                    epochs=plan["epochs"],
                    batch_size=plan["batch_size"],
                    seed=params["seed"],
                    threads=plan["threads"],
                    patience=plan["patience"],
                    min_delta=plan["min_delta"],
                    sample_ids_by_split=sample_ids_by_split,
                )
                _write_json(temporary / "training_history.json", training)
                validation = {}
                for eval_source in evaluation_sources:
                    eval_config = _data_config(
                        replace(base, relative_wrist=model_config.relative_wrist),
                        plan, eval_source, params["sequence_length"],
                    )
                    _ensure_dataset(eval_config, plan)
                    selected_ids = (evaluation_ids_by_source or {}).get(eval_source)
                    report = evaluate_split(
                        model_config, eval_config, "validation",
                        sample_ids=selected_ids,
                        measure_latency=eval_source == source,
                        latency_warmup=plan["latency_warmup"],
                        latency_repeats=plan["latency_repeats"],
                    )
                    validation[eval_source] = report
                    _write_json(temporary / f"validation_{eval_source}.json", report)
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "stage": stage,
            "parameters": params,
            "started_at_utc": started_at,
            "elapsed_seconds": perf_counter() - started,
            "manifest_sha256": run_config["manifest_sha256"],
            "sample_filter_sha256": run_config["sample_filter_sha256"],
            "training": {
                "best_epoch": training["best_epoch"],
                "best_validation_loss": training["best_validation_loss"],
                "stopped_early": training["stopped_early"],
                "effective_train_samples": training["effective_train_samples"],
                "history": "training_history.json",
                "checkpoint_sha256": checksum(temporary / "model.pt"),
            },
            "validation": {
                eval_source: {
                    "samples": report["samples"],
                    "accuracy": report["accuracy"],
                    "macro_f1": report["macro_f1"],
                    "balanced_accuracy": report["balanced_accuracy"],
                    "macro_precision": report["macro_precision"],
                    "macro_recall": report["macro_recall"],
                    "per_class": report["per_class"],
                    "per_subject": report["per_subject"],
                    "confusion_matrix": report["confusion_matrix"],
                    "window_availability": report["window_availability"],
                    "single_sample_latency": report["single_sample_latency"],
                    "model": report["model"],
                    "model_forward_ms_per_sample": report["model_forward_ms_per_sample"],
                }
                for eval_source, report in validation.items()
            },
            "environment": training["environment"],
            "artifacts": {
                "checkpoint": "model.pt",
                "training_history": "training_history.json",
                "run_config": "run_config.json",
                "log": "run.log",
                "validation": {
                    source_name: f"validation_{source_name}.json"
                    for source_name in evaluation_sources
                },
            },
        }
        artifact_names = [
            "model.pt", "training_history.json", "run_config.json", "run.log",
            *(f"validation_{name}.json" for name in evaluation_sources),
        ]
        record["artifact_sha256"] = {name: checksum(temporary / name)
                                     for name in artifact_names}
        _write_json(temporary / "run.json", record)
        temporary.rename(target)
    return record


def _records(root, stage):
    stage_dir = root / stage
    if not stage_dir.exists():
        return []
    result = []
    for run_path in sorted(stage_dir.glob("*/run.json")):
        result.append(_validate_existing_run(run_path.parent))
    return result


def _stats(values):
    return {"n": len(values), "mean": mean(values), "std": pstdev(values) if len(values) > 1 else 0.0}


def _require_run_ids(root, stage, expected_ids):
    records = _records(root, stage)
    expected = set(expected_ids)
    actual = {record["run_id"] for record in records}
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"{stage} run set is incomplete or contains stale cells; "
            f"missing={missing}, unexpected={unexpected}. Use a new output_root "
            "for a changed experiment plan."
        )
    return records


def _select_source_representation(records):
    groups = {}
    for record in records:
        params = record["parameters"]
        key = (params["landmark_source"], params["representation"])
        score = record["validation"]["mediapipe_hands"]["macro_f1"]
        latency = record["validation"][params["landmark_source"]]["single_sample_latency"]["p95_ms"]
        group = groups.setdefault(key, {"scores": [], "latencies": [], "seeds": set()})
        if params["seed"] in group["seeds"]:
            raise ValueError(f"Duplicate E1 seed for source/representation {key}.")
        group["seeds"].add(params["seed"])
        group["scores"].append(score)
        group["latencies"].append(latency)
    if not groups:
        raise ValueError("E1 has no completed runs to select from.")
    summaries = []
    for (source, representation), group in sorted(groups.items()):
        scores = group["scores"]
        if len(scores) != 3:
            raise ValueError("E1 source/representation cells must contain all three registered seeds.")
        summaries.append({
            "landmark_source": source,
            "representation": representation,
            **_stats(scores),
            "standard_error": stdev(scores) / math.sqrt(len(scores)),
            "mean_p95_ms": mean(group["latencies"]),
            "seeds": sorted(group["seeds"]),
        })
    best = max(summaries, key=lambda item: item["mean"])
    threshold = best["mean"] - best["standard_error"]
    eligible = [item for item in summaries if item["mean"] >= threshold]
    selected = min(eligible, key=lambda item: (
        item["landmark_source"] != "mediapipe_hands",
        item["mean_p95_ms"],
        item["representation"] != "absolute",
    ))
    return {"criterion": (
                "highest mean validation macro-F1 on MPHands inputs; among candidates "
                "within one seed-level standard error, prefer MPHands training source, "
                "then lower p95 latency, then absolute representation"
            ),
            "best_mean_macro_f1": best["mean"],
            "one_standard_error_threshold": threshold,
            "eligible": [
                {"landmark_source": item["landmark_source"],
                 "representation": item["representation"]}
                for item in eligible
            ],
            "selected": {key: selected[key] for key in ("landmark_source", "representation")},
            "summaries": summaries}


def _select_scalar(records, *, field, target_source):
    groups = {}
    subject_scores = {}
    for record in records:
        key = record["parameters"][field]
        report = record["validation"][target_source]
        groups.setdefault(key, []).append(report["macro_f1"])
        per_subject = report.get("per_subject")
        if not isinstance(per_subject, dict) or not per_subject:
            raise ValueError("One-standard-error selection requires per-subject validation metrics.")
        scores = subject_scores.setdefault(key, {})
        for subject, metrics in per_subject.items():
            value = metrics.get("macro_f1")
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid per-subject macro-F1 for subject {subject}.")
            scores.setdefault(subject, []).append(value)
    if not groups:
        raise ValueError(f"No completed runs for selection field {field}.")
    subject_sets = [set(values) for values in subject_scores.values()]
    if any(subjects != subject_sets[0] for subjects in subject_sets[1:]):
        raise ValueError("One-standard-error candidates must use the same validation subjects.")
    summaries = []
    for value, scores in sorted(groups.items()):
        by_subject = [mean(subject_scores[value][subject])
                      for subject in sorted(subject_scores[value])]
        subject_std = stdev(by_subject) if len(by_subject) > 1 else 0.0
        summaries.append({
            "value": value,
            **_stats(scores),
            "subject_mean_macro_f1": mean(by_subject),
            "subject_std_macro_f1": subject_std,
            "subject_standard_error": subject_std / math.sqrt(len(by_subject)),
            "validation_subjects": len(by_subject),
        })
    best = max(summaries, key=lambda item: item["mean"])
    threshold = best["mean"] - best["subject_standard_error"]
    eligible = [item for item in summaries if item["mean"] >= threshold]
    selected = min(eligible, key=lambda item: item["value"])
    return {
        "criterion": (
            f"highest validation macro-F1 on {target_source}; choose the smallest "
            "value within one subject-level standard error of the best candidate"
        ),
        "best_value": best["value"],
        "one_standard_error_threshold": threshold,
        "eligible_values": [item["value"] for item in eligible],
        "selected": selected["value"],
        "summaries": summaries,
    }


def _select_confirmation(records, *, seeds):
    """Apply the preregistered one-SE rule to three-seed candidate confirmation."""
    expected_seeds = set(seeds)
    grouped = {}
    for record in records:
        params = record["parameters"]
        seed = params["seed"]
        target = record["validation"].get("mediapipe_hands")
        latency_report = record["validation"].get(params["landmark_source"])
        if target is None or latency_report is None:
            raise ValueError("Confirmation requires MPHands scores and source-input latency.")
        score = target["macro_f1"]
        model = latency_report["model"]
        latency = latency_report["single_sample_latency"]["p95_ms"]
        if (not isinstance(score, (int, float)) or not math.isfinite(score)
                or type(model.get("trainable_parameters")) is not int
                or not isinstance(latency, (int, float)) or not math.isfinite(latency)):
            raise ValueError("Confirmation metrics must include finite scores, parameters and latency.")
        roles = params.get("confirmation_roles")
        if not isinstance(roles, list) or not roles:
            raise ValueError("Confirmation run is missing its candidate role.")
        for role in roles:
            grouped.setdefault(role, []).append({
                "seed": seed,
                "macro_f1": float(score),
                "parameters": model["trainable_parameters"],
                "p95_ms": float(latency),
                "num_layers": params["num_layers"],
                "hidden_size": params["hidden_size"],
            })

    summaries = []
    for role, values in sorted(grouped.items()):
        observed_seeds = [item["seed"] for item in values]
        if len(observed_seeds) != len(expected_seeds) or set(observed_seeds) != expected_seeds:
            raise ValueError(f"Confirmation role {role} does not contain exactly the registered seeds.")
        scores = [item["macro_f1"] for item in values]
        score_std = pstdev(scores) if len(scores) > 1 else 0.0
        score_se = stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else 0.0
        parameter_counts = {item["parameters"] for item in values}
        layer_sizes = {(item["num_layers"], item["hidden_size"]) for item in values}
        if len(parameter_counts) != 1 or len(layer_sizes) != 1:
            raise ValueError(f"Confirmation role {role} changed architecture across seeds.")
        summaries.append({
            "role": role,
            "num_layers": values[0]["num_layers"],
            "hidden_size": values[0]["hidden_size"],
            "mean_macro_f1": mean(scores),
            "std_macro_f1": score_std,
            "standard_error": score_se,
            "trainable_parameters": values[0]["parameters"],
            "mean_p95_ms": mean(item["p95_ms"] for item in values),
        })
    if not summaries:
        raise ValueError("No completed confirmation roles are available.")
    best = max(summaries, key=lambda item: item["mean_macro_f1"])
    threshold = best["mean_macro_f1"] - best["standard_error"]
    eligible = [item for item in summaries if item["mean_macro_f1"] >= threshold]
    role_order = {"baseline_l1_h64": 0, "candidate": 1}
    selected = min(eligible, key=lambda item: (
        item["trainable_parameters"], item["mean_p95_ms"], role_order.get(item["role"], 99),
    ))
    return {
        "criterion": (
            "highest mean MPHands validation macro-F1 across registered seeds; "
            "among candidates within one standard error, prefer fewer parameters, "
            "then lower p95 model latency"
        ),
        "best_role": best["role"],
        "one_standard_error_threshold": threshold,
        "eligible_roles": [item["role"] for item in eligible],
        "selected_role": selected["role"],
        "results": summaries,
    }


def _revalidate_sequence_runs(root, plan, base, source, sample_ids_by_source,
                              expected_ids):
    """Score existing length-sweep checkpoints on the exact common endpoint set."""
    source_records = _require_run_ids(root, "E3T", expected_ids)
    paired_hash = _data_filter_hash(sample_ids_by_source)
    paired_records = []
    for source_record in source_records:
        params = source_record["parameters"]
        run_id = _run_id("E3TP", params)
        target = root / "E3TP" / run_id
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            record = _validate_existing_run(target)
            if (record.get("parameters") != params
                    or record.get("paired_sample_filter_sha256") != paired_hash):
                raise ValueError(f"Existing paired sequence evaluation differs from this selection: {target}")
            paired_records.append(record)
            continue

        length = params["sequence_length"]
        relative_wrist = params["representation"] == "motion_relative"
        data_config = _data_config(
            replace(base, relative_wrist=relative_wrist), plan, source, length
        )
        source_run_path = root / "E3T" / source_record["run_id"]
        model_config = replace(
            data_config,
            hidden_size=params["hidden_size"],
            num_layers=params["num_layers"],
            mirror_training=params["mirror_training"],
            output_dir=source_run_path,
            checkpoint_path=source_run_path / "model.pt",
        )
        reports = {}
        for evaluation_source, sample_ids in sample_ids_by_source.items():
            eval_config = _data_config(
                replace(base, relative_wrist=relative_wrist),
                plan, evaluation_source, length,
            )
            report = evaluate_split(
                model_config, eval_config, "validation",
                sample_ids=sample_ids,
                measure_latency=True,
                latency_warmup=plan["latency_warmup"],
                latency_repeats=plan["latency_repeats"],
            )
            if report["samples"] != len(sample_ids):
                raise ValueError(
                    f"Paired sequence evaluation for {evaluation_source} did not "
                    "score the registered common IDs."
                )
            reports[evaluation_source] = report
        with TemporaryDirectory(prefix=f".pending-{run_id}-", dir=target.parent) as temporary_name:
            temporary = Path(temporary_name)
            _write_json(temporary / "validation_paired.json", reports)
            config_record = {
                "source_run": (root / "E3T" / source_record["run_id"]).relative_to(ROOT).as_posix(),
                "source_checkpoint_sha256": checksum(source_run_path / "model.pt"),
                "source_unpaired_validation_sha256": {
                    evaluation_source: source_record["artifact_sha256"][
                        f"validation_{evaluation_source}.json"
                    ] for evaluation_source in reports
                },
                "landmark_source": source,
                "sequence_length": length,
                "paired_sample_filter_sha256": paired_hash,
                "manifest_sha256": {
                    evaluation_source: checksum(
                        _data_config(replace(base, relative_wrist=relative_wrist),
                                     plan, evaluation_source, length).processed_dir / "manifest.json"
                    ) for evaluation_source in reports
                },
                "sample_counts": {name: report["samples"] for name, report in reports.items()},
            }
            _write_json(temporary / "revalidation_config.json", config_record)
            validation_summary = {
                source_name: {key: report[key] for key in (
                    "samples", "accuracy", "macro_f1", "balanced_accuracy",
                    "macro_precision", "macro_recall", "per_class", "per_subject",
                    "confusion_matrix", "window_availability", "single_sample_latency",
                    "model", "model_forward_ms_per_sample",
                )} for source_name, report in reports.items()
            }
            record = {
                "schema_version": 1,
                "run_id": run_id,
                "stage": "E3TP",
                "parameters": params,
                "source_run_id": source_record["run_id"],
                "source_checkpoint_sha256": config_record["source_checkpoint_sha256"],
                "paired_sample_filter_sha256": paired_hash,
                "validation": validation_summary,
                "artifacts": {
                    "validation": "validation_paired.json",
                    "revalidation_config": "revalidation_config.json",
                    "source_run": config_record["source_run"],
                },
                "artifact_sha256": {
                    name: checksum(temporary / name)
                    for name in ("validation_paired.json", "revalidation_config.json")
                },
            }
            _write_json(temporary / "run.json", record)
            temporary.rename(target)
        paired_records.append(record)

    expected_paired_ids = [_run_id("E3TP", source_record["parameters"])
                            for source_record in source_records]
    return _require_run_ids(root, "E3TP", expected_paired_ids)


def run_prepare(plan, base):
    reports = []
    for source in plan["landmark_sources"]:
        config = _data_config(base, plan, source, base.sequence_length)
        reports.append(_ensure_dataset(config, plan))
    root = _project_path(ROOT, plan["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "prepare.json", {"datasets": reports})
    print(json.dumps(reports, indent=2, ensure_ascii=False))


def run_e1(plan, base):
    sources = plan["landmark_sources"]
    configs = [_data_config(base, plan, source, base.sequence_length) for source in sources]
    for config in configs:
        _ensure_dataset(config, plan)
    aligned = _common_filter(configs)
    root = _project_path(ROOT, plan["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    hashes = {config.landmark_source: checksum(config.processed_dir / "manifest.json")
              for config in configs}
    _write_json(root / "paired_ids_len30.json", {
        "sources": hashes,
        "sample_filter_sha256": _data_filter_hash(aligned),
        "samples_by_split": {split: len(ids) for split, ids in aligned.items()},
        "clip_ids": aligned,
    })
    evaluation_ids = {
        "ground_truth": aligned["validation"],
        "mediapipe_hands": aligned["validation"],
    }
    for source in sources:
        for representation in plan["representations"]:
            for seed in plan["seeds"]:
                params = {
                    "landmark_source": source,
                    "representation": representation,
                    "num_layers": 1,
                    "hidden_size": 64,
                    "sequence_length": base.sequence_length,
                    "seed": seed,
                    "mirror_training": plan["mirror_training"],
                }
                _run_cell("E1", plan, base, params, sources,
                          sample_ids_by_split=aligned,
                          evaluation_ids_by_source=evaluation_ids)
    expected_ids = [
        _run_id("E1", {
            "landmark_source": source,
            "representation": representation,
            "num_layers": 1,
            "hidden_size": 64,
            "sequence_length": base.sequence_length,
            "seed": seed,
            "mirror_training": plan["mirror_training"],
        })
        for source in sources for representation in plan["representations"]
        for seed in plan["seeds"]
    ]
    summary = _select_source_representation(_require_run_ids(root, "E1", expected_ids))
    summary["paired_ids"] = {
        "hash": _data_filter_hash(aligned),
        "samples_by_split": {split: len(ids) for split, ids in aligned.items()},
    }
    _write_json(root / "selection_source_representation.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def run_e2(plan, base):
    root = _project_path(ROOT, plan["output_root"])
    prior = json.loads((root / "selection_source_representation.json").read_text(encoding="utf-8"))
    source = prior["selected"]["landmark_source"]
    representation = prior["selected"]["representation"]
    transfer_config = _data_config(base, plan, "mediapipe_hands", base.sequence_length)
    source_config = _data_config(base, plan, source, base.sequence_length)
    _ensure_dataset(transfer_config, plan)
    _ensure_dataset(source_config, plan)
    cross_ids = _aligned_ids([source_config, transfer_config], "validation")
    evaluation_ids = {"mediapipe_hands": cross_ids}
    if source == "mediapipe_hands":
        evaluation_ids["mediapipe_hands"] = None
    for depth in plan["depths"]:
        params = {
            "landmark_source": source,
            "representation": representation,
            "num_layers": depth,
            "hidden_size": 64,
            "sequence_length": base.sequence_length,
            "seed": plan["screen_seed"],
            "mirror_training": plan["mirror_training"],
        }
        targets = [source] if source == "mediapipe_hands" else [source, "mediapipe_hands"]
        _run_cell("E2", plan, base, params, targets,
                  evaluation_ids_by_source=evaluation_ids)
    expected_ids = [_run_id("E2", {
        "landmark_source": source, "representation": representation,
        "num_layers": depth, "hidden_size": 64,
        "sequence_length": base.sequence_length, "seed": plan["screen_seed"],
        "mirror_training": plan["mirror_training"],
    }) for depth in plan["depths"]]
    summary = _select_scalar(_require_run_ids(root, "E2", expected_ids), field="num_layers",
                             target_source="mediapipe_hands")
    summary.update({"landmark_source": source, "representation": representation,
                    "screen_seed": plan["screen_seed"]})
    _write_json(root / "selection_depth.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def run_e3(plan, base):
    root = _project_path(ROOT, plan["output_root"])
    source_rep = json.loads((root / "selection_source_representation.json").read_text(encoding="utf-8"))
    depth_selection = json.loads((root / "selection_depth.json").read_text(encoding="utf-8"))
    source = source_rep["selected"]["landmark_source"]
    representation = source_rep["selected"]["representation"]
    depth = depth_selection["selected"]
    screen_seed = plan["screen_seed"]

    data_config = _data_config(base, plan, source, base.sequence_length)
    transfer_config = _data_config(base, plan, "mediapipe_hands", base.sequence_length)
    _ensure_dataset(data_config, plan)
    _ensure_dataset(transfer_config, plan)
    cross_ids = _aligned_ids([data_config, transfer_config], "validation")
    transfer_ids = None if source == "mediapipe_hands" else cross_ids
    targets = [source] if source == "mediapipe_hands" else [source, "mediapipe_hands"]

    for hidden in plan["hidden_sizes"]:
        params = {
            "landmark_source": source, "representation": representation,
            "num_layers": depth, "hidden_size": hidden,
            "sequence_length": base.sequence_length, "seed": screen_seed,
            "mirror_training": plan["mirror_training"],
        }
        _run_cell("E3H", plan, base, params, targets,
                  evaluation_ids_by_source={source: None, "mediapipe_hands": transfer_ids})
    expected_ids = [_run_id("E3H", {
        "landmark_source": source, "representation": representation,
        "num_layers": depth, "hidden_size": hidden,
        "sequence_length": base.sequence_length, "seed": screen_seed,
        "mirror_training": plan["mirror_training"],
    }) for hidden in plan["hidden_sizes"]]
    hidden_summary = _select_scalar(_require_run_ids(root, "E3H", expected_ids), field="hidden_size",
                                    target_source="mediapipe_hands")
    hidden_summary.update({"landmark_source": source, "representation": representation,
                           "num_layers": depth, "screen_seed": screen_seed})
    _write_json(root / "selection_hidden.json", hidden_summary)
    print(json.dumps(hidden_summary, indent=2, ensure_ascii=False))

    hidden = hidden_summary["selected"]
    length_configs = [_data_config(base, plan, source, length)
                      for length in plan["sequence_lengths"]]
    transfer_configs = [_data_config(base, plan, "mediapipe_hands", length)
                        for length in plan["sequence_lengths"]]
    for config in length_configs + transfer_configs:
        _ensure_dataset(config, plan)
    aligned_lengths = _common_filter(length_configs)
    cross_validation_ids = _aligned_ids(length_configs + transfer_configs, "validation")
    evaluation_ids_by_source = _sequence_length_eval_ids(
        source, aligned_lengths["validation"], cross_validation_ids
    )
    _write_json(root / "paired_ids_sequence_lengths.json", {
        "source": source,
        "sequence_lengths": plan["sequence_lengths"],
        "sample_filter_sha256": _data_filter_hash(aligned_lengths),
        "samples_by_split": {split: len(ids) for split, ids in aligned_lengths.items()},
        "clip_ids": aligned_lengths,
        "cross_source_validation_ids": cross_validation_ids,
    })
    for length, config in zip(plan["sequence_lengths"], length_configs, strict=True):
        params = {
            "landmark_source": source, "representation": representation,
            "num_layers": depth, "hidden_size": hidden,
            "sequence_length": length, "seed": screen_seed,
            "mirror_training": plan["mirror_training"],
        }
        _run_cell("E3T", plan, base, params, [source, "mediapipe_hands"]
                  if source != "mediapipe_hands" else [source],
                  sample_ids_by_split=aligned_lengths,
                  evaluation_ids_by_source=evaluation_ids_by_source)
    expected_ids = [_run_id("E3T", {
        "landmark_source": source, "representation": representation,
        "num_layers": depth, "hidden_size": hidden,
        "sequence_length": length, "seed": screen_seed,
        "mirror_training": plan["mirror_training"],
    }) for length in plan["sequence_lengths"]]
    length_records = _revalidate_sequence_runs(
        root, plan, base, source, evaluation_ids_by_source, expected_ids
    )
    length_summary = _select_scalar(length_records, field="sequence_length",
                                    target_source="mediapipe_hands")
    length_summary.update({"landmark_source": source, "representation": representation,
                           "num_layers": depth, "hidden_size": hidden,
                           "screen_seed": screen_seed})
    _write_json(root / "selection_sequence_length_paired.json", length_summary)
    original_summary = root / "selection_sequence_length.json"
    if original_summary.is_file():
        _write_json(root / "selection_sequence_length_revalidation_note.json", {
            "original_summary": original_summary.relative_to(ROOT).as_posix(),
            "original_summary_sha256": checksum(original_summary),
            "original_e3t_validation_reports_used_different_available_window_counts": True,
            "selection_uses": "E3TP reports rescored on registered common validation IDs",
            "corrected_summary": "selection_sequence_length_paired.json",
            "paired_sample_filter_sha256": _data_filter_hash(evaluation_ids_by_source),
        })
    print(json.dumps(length_summary, indent=2, ensure_ascii=False))


def run_e4(plan, base):
    root = _project_path(ROOT, plan["output_root"])
    source_rep = json.loads((root / "selection_source_representation.json").read_text(encoding="utf-8"))
    depth = json.loads((root / "selection_depth.json").read_text(encoding="utf-8"))["selected"]
    hidden = json.loads((root / "selection_hidden.json").read_text(encoding="utf-8"))["selected"]
    length = json.loads((root / "selection_sequence_length_paired.json").read_text(encoding="utf-8"))["selected"]
    source = source_rep["selected"]["landmark_source"]
    representation = source_rep["selected"]["representation"]
    data_config = _data_config(base, plan, source, length)
    transfer_config = _data_config(base, plan, "mediapipe_hands", length)
    _ensure_dataset(data_config, plan)
    _ensure_dataset(transfer_config, plan)
    cross_ids = _aligned_ids([data_config, transfer_config], "validation")
    evaluation_ids = {source: None, "mediapipe_hands": None if source == "mediapipe_hands" else cross_ids}
    roles_by_model = {}
    for label, layers, size in (("candidate", depth, hidden), ("baseline_l1_h64", 1, 64)):
        roles_by_model.setdefault((layers, size), []).append(label)
    for (layers, size), roles in sorted(roles_by_model.items()):
        for seed in plan["seeds"]:
            params = {
                "landmark_source": source, "representation": representation,
                "num_layers": layers, "hidden_size": size,
                "sequence_length": length, "seed": seed,
                "mirror_training": plan["mirror_training"],
                "confirmation_roles": roles,
            }
            targets = [source] if source == "mediapipe_hands" else [source, "mediapipe_hands"]
            _run_cell("E4", plan, base, params, targets,
                      evaluation_ids_by_source=evaluation_ids)
    expected_ids = [
        _run_id("E4", {
            "landmark_source": source, "representation": representation,
            "num_layers": layers, "hidden_size": size,
            "sequence_length": length, "seed": seed,
            "mirror_training": plan["mirror_training"],
        })
        for layers, size in roles_by_model for seed in plan["seeds"]
    ]
    records = _require_run_ids(root, "E4", expected_ids)
    summary = _select_confirmation(records, seeds=plan["seeds"])
    _write_json(root / "seed_confirmation_summary.json", {
        "selection_source": source,
        "representation": representation,
        "sequence_length": length,
        "metric_source": "MPHands validation",
        **summary,
        "test_used_for_selection": False,
    })
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/ipn_experiment_plan.json")
    parser.add_argument("--stage", choices=("prepare", "e1", "e2", "e3", "e4"), required=True)
    args = parser.parse_args()
    plan = _read_plan(args.plan)
    base = load_config(_project_path(ROOT, plan["base_config"]))
    if base.dataset_source != "ipn_hands":
        raise ValueError("Experiment runner requires an IPN HandS base config.")
    if args.stage == "prepare":
        run_prepare(plan, base)
    elif args.stage == "e1":
        run_e1(plan, base)
    elif args.stage == "e2":
        run_e2(plan, base)
    elif args.stage == "e3":
        run_e3(plan, base)
    elif args.stage == "e4":
        run_e4(plan, base)


if __name__ == "__main__":
    main()

