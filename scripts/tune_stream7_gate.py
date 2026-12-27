"""Tune E5 on cached validation streams, with a fixed error budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from hand_tracking.config import load_config
from hand_tracking.ipn_sources import checksum
from hand_tracking.runtime_replay import replay_gate_stream, score_events


THRESHOLDS = (.55, .65, .72, .78, .84, .88, .92, .96, .99)
TIMINGS = ((33, 2), (50, 2), (65, 2), (65, 3), (100, 3), (125, 4))
DEFAULT = (.84, 100, 3)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rules(names, params):
    return {name: dict(confidence_threshold=t, stable_ms=ms, min_predictions=n)
            for name, (t, ms, n) in zip(names, params)}


def initialize(path, folder):
    global config, videos, events, background
    config = replace(load_config(path), sequence_motion=False)
    index = read(folder / "index.json")
    if (index["checkpoint"] != checksum(config.checkpoint_path)
            or index["manifest"] != checksum(config.processed_dir / "manifest.json")):
        raise ValueError("Unmatched validation cache")
    videos = [read(folder / f"{i}.json") for i in range(len(index["videos"]))]
    events = [event for _, _, items, _, _ in videos for event in items]
    background = {v: ms for v, _, _, _, ms in videos}


def evaluate(params):
    cfg = replace(config, gesture_gate=rules(config.class_names[1:], params))
    confirmations = []
    for video, subject, _, steps, _ in videos:
        confirmations.extend(dict(item, video_id=video, subject_id=subject)
                             for item in replay_gate_stream(steps, cfg))
    result = score_events(events, confirmations, background, class_names=cfg.class_names)
    return (result["detected_events"], result["background_false_activations"],
            result["wrong_direction_confirmations"], result["duplicate_confirmations"])


def rank(values):
    hit, bg, wrong, dup = values
    return (2*hit/(175+sum(values)), hit, -wrong, -bg, -dup)


def eligible(values):
    return values[1] <= 8 and values[2] <= 4 and values[3] == 0


def variants(base, i, thresholds=THRESHOLDS):
    return [base[:i] + ((t, ms, n),) + base[i+1:]
            for t in thresholds for ms, n in TIMINGS]


def tune(pool, names, log):
    scores = {}

    def measure(params):
        todo = list(dict.fromkeys(p for p in params if p not in scores))
        for p, result in zip(todo, pool.map(evaluate, todo)):
            scores[p] = result
            log.write(json.dumps([p, result]) + "\n")
        log.flush()
        best = max((p for p in scores if eligible(scores[p])), key=lambda p: rank(scores[p]))
        print(len(scores), scores[best], best, flush=True)
        return best

    start = (DEFAULT,) * len(names)
    measure([start])
    if scores[start] != (83, 8, 4, 0):
        raise ValueError("Could not reproduce E5 at 0.84")
    def search(start, thresholds):
        measure(p for i in range(len(names)) for p in variants(start, i, thresholds))
        return combine(start, thresholds, scores, names, measure)

    first = search(start, THRESHOLDS)
    best = search(first, (.45, .50, .60, .68, .74, .80, .82, .84, .86, .88, .90, .94))
    return dict(gesture_gate=rules(names, best), counts=scores[best],
                event_f1=rank(scores[best])[0], evaluated=len(scores))


def combine(start, thresholds, scores, names, measure):
    # Propose combinations using additive changes. Only full replays determine the winner.
    states = {scores[start]: start}
    for i in range(len(names)):
        options = {}
        for p in [start, *variants(start, i, thresholds)]:
            options.setdefault(scores[p], p[i])
        merged = {}
        for current, params in states.items():
            for s, option in options.items():
                counts = tuple(x+y-z for x, y, z in zip(current, s, scores[start]))
                if counts[1] <= 16 and counts[2] <= 10 and counts[3] <= 2:
                    merged.setdefault(counts, params[:i] + (option,) + params[i+1:])
        states = merged
    proposed = sorted((s for s in states if eligible(s)), key=rank, reverse=True)
    return measure(states[s] for s in proposed[:40])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    names = load_config(args.config).class_names[1:]
    with (args.folder / "search.jsonl").open("x", encoding="utf8") as log, ProcessPoolExecutor(
            args.workers, initializer=initialize, initargs=(args.config, args.folder / "streams")) as pool:
        selection = tune(pool, names, log)
    with (args.folder / "selection.json").open("x", encoding="utf8") as f:
        json.dump(selection, f, indent=2)
