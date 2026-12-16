"""Mark and score the seven-class webcam pilot while Control is OFF."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from time import monotonic_ns, sleep


PROMPTS = {
    "SWIPE_LEFT": "Throw left",
    "SWIPE_RIGHT": "Throw right",
    "SWIPE_UP": "Throw up",
    "SWIPE_DOWN": "Throw down",
    "ZOOM_IN": "Zoom in (ZIN)",
    "ZOOM_OUT": "Zoom out (ZOT)",
}
FIELDS = ("session_id", "trial_id", "expected_gesture", "start_ms", "end_ms")
GRACE_MS = 500


def score_trials(trials, confirmations):
    """Score first confirmation per trial and count extra occurrences of each label."""
    ordered = sorted(trials, key=lambda row: row["start_ms"])
    if not ordered:
        raise ValueError("No completed trial markers.")
    confirmations = sorted(confirmations, key=lambda row: row["timestamp_ms"])
    classes = {label: dict(trials=0, correct=0, missed=0, wrong=0, duplicates=0) for label in PROMPTS}
    details = []
    background_ms = background_count = 0
    previous_end = -1
    cursor = 0
    outside = 0
    for row in ordered:
        label = row["expected_gesture"]
        start, end = row["start_ms"], row["end_ms"]
        if start < 0 or end <= start or label not in {*PROMPTS, "BACKGROUND"}:
            raise ValueError("Invalid trial label or timestamp range.")
        if start <= previous_end:
            raise ValueError("Trial scoring windows overlap, including the 500 ms grace period.")
        limit = end if label == "BACKGROUND" else end + GRACE_MS
        previous_end = limit
        while cursor < len(confirmations) and confirmations[cursor]["timestamp_ms"] < start:
            outside += 1
            cursor += 1
        found = []
        while cursor < len(confirmations) and confirmations[cursor]["timestamp_ms"] <= limit:
            found.append(confirmations[cursor])
            cursor += 1
        if label == "BACKGROUND":
            background_ms += end - start
            background_count += len(found)
            continue
        counts = classes[label]
        outcome = "missed" if not found else "correct" if found[0]["gesture"] == label else "wrong"
        repeats = sum(count - 1 for count in Counter(event["gesture"] for event in found).values())
        counts["trials"] += 1
        counts[outcome] += 1
        counts["duplicates"] += repeats
        details.append({**row, "outcome": outcome, "duplicates": repeats, "confirmations": found})

    totals = {key: sum(item[key] for item in classes.values()) for key in classes["SWIPE_LEFT"]}
    minutes = background_ms / 60_000
    return {
        "totals": totals, "per_gesture": classes, "trials": details,
        "correct_rate": totals["correct"] / totals["trials"] if totals["trials"] else None,
        "background_minutes": minutes, "background_confirmations": background_count,
        "background_confirmations_per_minute": background_count / minutes if minutes else None,
        "confirmations_between_trials": outside + len(confirmations) - cursor,
    }


def mark(log, markers, repeats, background_seconds):
    with log.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
    if header.get("event") != "session_started" or header["metadata"]["session_id"] != log.stem:
        raise ValueError("Select the active webcam JSONL printed by run.bat.")
    if set(header["metadata"].get("class_names", ())) != {"BACKGROUND", *PROMPTS}:
        raise ValueError("Choose the seven-class IPN HandS menu and keep Control OFF.")
    rng = random.Random(42)
    order = []
    for _ in range(repeats):
        block = list(PROMPTS)
        rng.shuffle(block)
        order.extend(block)
    with markers.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for i, label in enumerate(order, 1):
            input(f"[{i}/{len(order)}] {PROMPTS[label]} | ENTER de bat dau: ")
            start = monotonic_ns() // 1_000_000
            input("Lam dong tac mot lan, ENTER ngay khi ket thuc: ")
            end = monotonic_ns() // 1_000_000
            writer.writerow(dict(session_id=log.stem, trial_id=i, expected_gesture=label,
                                 start_ms=start, end_ms=end))
            stream.flush()
            print("Dua tay ve tu the nghi, cho 2 giay.", flush=True)
            sleep(2)
        if background_seconds:
            input(f"ENTER de bat dau {background_seconds} giay khong lam cu chi: ")
            start = monotonic_ns() // 1_000_000
            sleep(background_seconds)
            writer.writerow(dict(session_id=log.stem, trial_id="BG", expected_gesture="BACKGROUND",
                                 start_ms=start, end_ms=monotonic_ns() // 1_000_000))
    print(f"Da luu {markers}. Thoat webcam bang F9 truoc khi cham.")


def score_log(log, markers):
    with log.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    if (not events or events[0]["event"] != "session_started"
            or events[-1]["event"] != "session_ended" or events[-1]["status"] != "completed"):
        raise ValueError("Complete the webcam session before scoring.")
    if any(event.get("control_enabled") is True or event["event"] == "action_dispatched" for event in events):
        raise ValueError("This scorer requires Control OFF throughout the session.")
    metadata = events[0]["metadata"]
    if set(metadata.get("class_names", ())) != {"BACKGROUND", *PROMPTS}:
        raise ValueError("The JSONL must come from the seven-class profile.")
    frames = [event["timestamp_ms"] for event in events if event["event"] == "frame"]
    trials = []
    with markers.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["session_id"] != metadata["session_id"]:
                raise ValueError("The CSV and JSONL belong to different sessions.")
            start, end = int(row["start_ms"]), int(row["end_ms"])
            grace = 0 if row["expected_gesture"] == "BACKGROUND" else GRACE_MS
            if not frames or start < frames[0] or end + grace > frames[-1]:
                raise ValueError("Trial falls outside the recorded webcam frames.")
            trials.append({**row, "start_ms": start, "end_ms": end})
    return {"session_id": metadata["session_id"], "checkpoint_sha256": metadata.get("checkpoint_sha256"),
            "control_enabled": False,
            **score_trials(trials, [event for event in events if event["event"] == "gesture_confirmed"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture = subparsers.add_parser("mark", help="Press Enter to mark the start and end of each attempt.")
    capture.add_argument("--repeats", type=int, default=10)
    capture.add_argument("--background-seconds", type=int, default=300)
    evaluate = subparsers.add_parser("score", help="Export counts from a finished session.")
    evaluate.add_argument("--output", type=Path, required=True)
    for command in (capture, evaluate):
        command.add_argument("--log", type=Path, required=True)
        command.add_argument("--markers", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "mark":
            if args.repeats < 1 or args.background_seconds < 0:
                parser.error("Repeats must be positive and background seconds non-negative.")
            mark(args.log, args.markers, args.repeats, args.background_seconds)
        else:
            report = score_log(args.log, args.markers)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps({"totals": report["totals"], "output": str(args.output)}, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "Stopped. Completed trial markers are preserved.\n")


if __name__ == "__main__":
    main()
