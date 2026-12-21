#!/usr/bin/env python3
"""On the robot: write every message of the fingertip skins' topics to CSV. Only listens.

RUN_SHEETS sheet 25 runs it in a second terminal while `rest_offset_live.py
--record` holds the arm and records it. Both stamp their rows with
`time.monotonic()`, one clock for every process on the PC, so a skin row and an
arm sample (`samples.csv`, `t_s`) are put side by side by time alone.

    python -u crisp_gym/scripts/log_skins.py --topics /LEFT /RIGHT \
        --out outputs/sheet25/skins_zero --seconds 60

The skins' topics and message types are the owner's and not in this repository,
so any message will do: its type is looked up in the ROS graph and every number
in it becomes a column, named by its path (`data[0]`, `header.stamp.sec`), in
the message's own order, raw. One file per topic, a row per message, on disk as
it comes. Once a second it prints, per topic, the messages so far and the sum
of the longest array in the last one: the taxels.

It publishes nothing, calls no service and moves nothing. It needs ROS;
`--help` works without.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


def flatten(value: Any, name: str = "") -> list[tuple[str, float]]:
    """Every number in a ROS message with its path, in the message's order; text is left out.

    Integers stay integers: a stamp in nanoseconds does not fit a float.
    """
    if hasattr(value, "get_fields_and_field_types"):
        fields = value.get_fields_and_field_types()
        named = [(f"{name}.{field}" if name else field, getattr(value, field)) for field in fields]
        return [pair for path, inner in named for pair in flatten(inner, path)]
    if isinstance(value, str):
        return []
    if isinstance(value, (bool, np.bool_)):
        return [(name, int(value))]
    if isinstance(value, np.generic):
        return [(name, value.item())]
    if isinstance(value, (int, float)):
        return [(name, value)]
    return [pair for i, inner in enumerate(value) for pair in flatten(inner, f"{name}[{i}]")]


class TopicLog:
    """One topic's messages, written to a CSV file as they come."""

    def __init__(self, topic: str, folder: Path, now: Callable):
        """`folder`: holds the new file, named after the topic; one already there is refused."""
        self.topic, self.now = topic, now
        self.path = Path(folder) / f"{topic.strip('/').replace('/', '_')}.csv"
        self.file = open(self.path, "x", buffering=1, encoding="utf-8")  # noqa: SIM115
        self.names: list[str] | None = None
        self.longest = slice(0, 0)  # the columns of the longest array: the taxels
        self.times: list[float] = []
        self.skipped = 0
        self.summed: float | None = None

    def receive(self, msg: Any) -> None:
        """Write one message (the header first); one of another shape is counted, not written."""
        t = self.now()
        pairs = flatten(msg)
        names = [name for name, _ in pairs]
        if self.names is None:
            self.names, self.longest = names, longest_array(names)
            self.file.write(",".join(["t_s", *names]) + "\n")
        if names != self.names:
            self.skipped += 1
            return
        values = [value for _, value in pairs]
        self.file.write(",".join([f"{t:.6f}", *map(repr, values)]) + "\n")
        self.times.append(t)
        self.summed = float(sum(values[self.longest]))

    def summary(self) -> dict:
        """How many messages came, how fast, and the longest time without one."""
        gaps = np.diff(self.times)
        timed = gaps.size > 0 and self.times[-1] > self.times[0]
        return {
            "topic": self.topic,
            "file": self.path.name,
            "messages": len(self.times),
            "skipped": self.skipped,
            "taxels": self.longest.stop - self.longest.start,
            "rate_hz": gaps.size / (self.times[-1] - self.times[0]) if timed else None,
            "longest_gap_ms": float(gaps.max()) * 1000.0 if gaps.size else None,
            "first_t_s": self.times[0] if self.times else None,
            "last_t_s": self.times[-1] if self.times else None,
        }

    def close(self) -> None:
        """Close the file."""
        self.file.close()


def longest_array(names: list[str]) -> slice:
    """The columns of the array with the most numbers (none: an empty slice)."""
    best, start = slice(0, 0), 0
    arrays = [name.rpartition("[")[0] for name in names]
    for i, array in enumerate(arrays):
        if i and array != arrays[i - 1]:
            start = i
        if array and i + 1 - start > best.stop - best.start:
            best = slice(start, i + 1)
    return best


def find_types(node: Any, topics: list[str], wait_s: float) -> dict[str, str]:
    """Each topic's message type from the ROS graph, waiting up to `wait_s` for them to show up."""
    end = time.monotonic() + wait_s
    while True:
        known = {name: types[0] for name, types in node.get_topic_names_and_types()}
        missing = [topic for topic in topics if topic not in known]
        if not missing:
            return {topic: known[topic] for topic in topics}
        if time.monotonic() >= end:
            listed = "\n   ".join(sorted(known))
            raise SystemExit(
                f"no such topic: {', '.join(missing)}. The topics there are:\n   {listed}"
            )
        time.sleep(0.2)


def live_line(logs: list[TopicLog], seconds: float) -> str:
    """The messages so far and the last sum, per topic."""
    parts = [
        f"{log.topic} {len(log.times)} messages, sum "
        + ("-" if log.summed is None else f"{log.summed:.1f}")
        for log in logs
    ]
    return f"   {seconds:5.0f} s   " + "   ".join(parts)


def summary_line(s: dict) -> str:
    """One topic's summary, as printed at the end."""
    if not s["messages"]:
        return f"   {s['topic']}   NO MESSAGES"
    rate = "-" if s["rate_hz"] is None else f"{s['rate_hz']:.1f} Hz"
    gap = "-" if s["longest_gap_ms"] is None else f"{s['longest_gap_ms']:.0f} ms"
    line = f"   {s['topic']}   {s['messages']} messages of {s['taxels']} taxels, {rate}, longest gap {gap}"
    return line + (f", {s['skipped']} of another shape LEFT OUT" if s["skipped"] else "")


def listen(
    spin_once: Callable, logs: list[TopicLog], started: float, seconds: float | None
) -> None:
    """Take messages until the time is up, Ctrl-C or kill, with a live line each second."""
    printed = started
    try:
        while seconds is None or time.monotonic() - started < seconds:
            spin_once()
            if time.monotonic() - printed >= 1.0:
                printed = time.monotonic()
                print(live_line(logs, printed - started), flush=True)
    except KeyboardInterrupt:
        print("   interrupted: the messages so far", flush=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(
        description="On the robot: write every message of the skins' topics to CSV files, stamped "
        "with the clock of rest_offset_live.py's samples.csv (RUN_SHEETS sheet 25). Only listens."
    )
    parser.add_argument(
        "--topics", nargs="+", required=True, help="the skins' topics (see `ros2 topic list`)"
    )
    parser.add_argument("--out", required=True, help="a NEW folder for this run's files")
    parser.add_argument(
        "--seconds", type=float, help="stop after this long (default: at Ctrl-C or kill)"
    )
    parser.add_argument(
        "--wait-s", type=float, default=5.0, help="wait this long for the topics (default 5)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Listen, write, sum up; 1 if a topic stayed silent."""
    args = parse_args(argv)
    topics = ["/" + topic.strip("/") for topic in args.topics]
    folder = Path(args.out)
    if folder.exists():
        raise SystemExit(f"{folder} is already there: give a new folder, nothing is overwritten")

    import rclpy  # ROS from here on
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from rosidl_runtime_py.utilities import get_message

    # Ctrl-C and `kill` both arrive as KeyboardInterrupt, after which we sum up: without ROS's own
    # handlers, and asked for here because a program started in the background ignores Ctrl-C
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for stop in (signal.SIGINT, signal.SIGTERM):
        signal.signal(stop, signal.default_int_handler)
    node = rclpy.create_node("log_skins")
    logs: list[TopicLog] = []
    try:
        types = find_types(node, topics, args.wait_s)
        folder.mkdir(parents=True)
        logs = [TopicLog(topic, folder, now=time.monotonic) for topic in topics]
        qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        for log in logs:
            node.create_subscription(get_message(types[log.topic]), log.topic, log.receive, qos)
        started = {"wall": time.strftime("%Y-%m-%d %H:%M:%S"), "t_s": time.monotonic()}
        print(f"== log_skins {started['wall']}  into {folder}", flush=True)
        listen(lambda: rclpy.spin_once(node, timeout_sec=0.1), logs, started["t_s"], args.seconds)
        summaries = [{**log.summary(), "type": types[log.topic]} for log in logs]
        report = {"started": started, "topics": summaries}
        (folder / "summary.json").write_text(json.dumps(report, indent=2))
        for summary in summaries:
            print(summary_line(summary), flush=True)
    finally:
        for log in logs:
            log.close()
        node.destroy_node()
        rclpy.shutdown()
    return 0 if all(s["messages"] for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())
