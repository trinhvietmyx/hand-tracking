"""Replay the causal webcam gate on IPN HandS validation videos only."""

import argparse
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
        "--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS),
        help="Confidence thresholds to replay (default: 0.80 0.85 0.90 0.95 0.98).",
    )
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
        report = replay_validation(config, thresholds=tuple(args.thresholds))
        report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["thresholds_tested"] = list(args.thresholds)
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
