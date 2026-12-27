"""Replay the causal webcam gate on IPN HandS validation videos only."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from hand_tracking.config import DEFAULT_CONFIG, load_config
from hand_tracking.runtime_replay import DEFAULT_THRESHOLDS, replay_validation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help=f"IPN HandS model configuration (default: {DEFAULT_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--thresholds", type=float, nargs="+",
        help="Global thresholds. With per-action rules only the preset fallback is allowed.",
    )
    parser.add_argument("--global-only", action="store_true",
                        help="Disable per-action gate overrides for historical comparisons.")
    parser.add_argument("--no-sequence-motion", action="store_true",
                        help="Replay the E5 gate before short-stroke and Zoom sequence support.")
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "experiments/local-artifacts/ipn-hands-stream7/runtime_validation.json",
        help="New report path; an existing report is never overwritten.",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        print(f"Refusing to overwrite existing report: {args.output}", file=sys.stderr)
        return 2
    try:
        config = load_config(args.config)
        if args.global_only:
            config = replace(config, gesture_gate=None)
        if args.no_sequence_motion:
            config = replace(config, sequence_motion=False)
        thresholds = tuple(args.thresholds or (
            (config.confidence_threshold,) if config.gesture_gate else DEFAULT_THRESHOLDS))
        report = replay_validation(config, thresholds=thresholds)
        report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["thresholds_tested"] = list(thresholds)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"Validation replay failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
