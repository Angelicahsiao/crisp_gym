"""crisp_gym/scripts/log_skins.py: every message of the skins' topics, written as it comes.

RUN_SHEETS sheet 25 runs it on the robot PC beside rest_offset_live.py. The
skins' topics and message types are the owner's and not in this repository, so
the script must take any message: here one like a Float32MultiArray and one of
a made-up type with a header. ROS is faked. What matters: no number changed or
moved to another column, the clock rest_offset_live.py uses, every row on disk
when the run is cut off, and no recording overwritten.
"""

import json
import signal
import sys
import time
from array import array
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import log_skins as ls  # noqa: E402


class Msg:
    """A ROS message as rclpy hands it over: its fields, and get_fields_and_field_types()."""

    def __init__(self, **fields):
        self.__dict__.update(fields)
        self._fields = {name: "any" for name in fields}

    def get_fields_and_field_types(self):
        return dict(self._fields)


def multi_array(values):
    dim = [Msg(label="taxels", size=len(values), stride=len(values))]
    return Msg(layout=Msg(dim=dim, data_offset=0), data=array("f", values))


def stamped(ns, values):
    stamp = Msg(sec=1766300000, nanosec=ns)
    return Msg(
        header=Msg(stamp=stamp, frame_id="left"),
        stamp_ns=1766300000 * 10**9 + ns,
        ok=True,
        taxels=np.array(values, dtype=np.uint16),
    )


def rows(path):
    return [line.split(",") for line in Path(path).read_text().splitlines()]


def test_flatten_names_every_number_in_order_and_leaves_text_out():
    pairs = ls.flatten(stamped(7, [3, 0, 512]))
    assert [name for name, _ in pairs] == [
        "header.stamp.sec",
        "header.stamp.nanosec",
        "stamp_ns",
        "ok",
        "taxels[0]",
        "taxels[1]",
        "taxels[2]",
    ]
    assert [value for _, value in pairs] == [1766300000, 7, 1766300000000000007, 1, 3, 0, 512]


def test_a_row_per_message_with_its_time_and_the_exact_numbers(tmp_path):
    clock = iter([10.0, 10.005])
    log = ls.TopicLog("/skin/left", tmp_path, now=lambda: next(clock))
    log.receive(stamped(7, [3, 0, 512]))
    log.receive(stamped(5000007, [4, 0, 65535]))
    header, first, second = rows(tmp_path / "skin_left.csv")  # on disk before close()
    assert header[0] == "t_s" and header[-1] == "taxels[2]"
    assert first == ["10.000000", "1766300000", "7", "1766300000000000007", "1", "3", "0", "512"]
    assert second[0] == "10.005000" and second[-1] == "65535"
    log.close()
    with pytest.raises(FileExistsError):  # never written over
        ls.TopicLog("/skin/left", tmp_path, now=lambda: 0.0)


def test_the_live_sum_is_over_the_longest_array_not_the_stamps_or_the_layout(tmp_path):
    log = ls.TopicLog("/a", tmp_path, now=lambda: 1.0)
    log.receive(multi_array([1.5, 2.0, 0.25]))
    assert log.summed == pytest.approx(3.75) and log.summary()["taxels"] == 3
    other = ls.TopicLog("/b", tmp_path, now=lambda: 1.0)
    other.receive(stamped(9, [3, 0, 512]))
    assert other.summed == 515


def test_a_message_of_another_shape_is_counted_not_written_into_the_wrong_columns(tmp_path):
    log = ls.TopicLog("/skin", tmp_path, now=lambda: 1.0)
    log.receive(multi_array([1.0, 2.0]))
    log.receive(multi_array([1.0, 2.0, 3.0]))
    log.receive(multi_array([5.0, 6.0]))
    log.close()
    assert [r[-2:] for r in rows(tmp_path / "skin.csv")[1:]] == [["1.0", "2.0"], ["5.0", "6.0"]]
    assert log.summary()["skipped"] == 1 and log.summary()["messages"] == 2


def test_the_summary_has_the_rate_and_the_longest_gap(tmp_path):
    times = iter([0.0, 0.01, 0.02, 0.06, 0.07])
    log = ls.TopicLog("/skin", tmp_path, now=lambda: next(times))
    for _ in range(5):
        log.receive(multi_array([1.0]))
    s = log.summary()
    assert s["rate_hz"] == pytest.approx(4 / 0.07) and s["longest_gap_ms"] == pytest.approx(40.0)
    assert (s["first_t_s"], s["last_t_s"]) == (0.0, 0.07)
    empty = ls.TopicLog("/never", tmp_path, now=lambda: 0.0).summary()
    assert empty["messages"] == 0 and empty["rate_hz"] is None and empty["longest_gap_ms"] is None


class Ros:
    """rclpy, its qos and signals modules and rosidl_runtime_py, faked: a graph and a script."""

    def __init__(self, monkeypatch, topics, script):
        self.now, self.closed, self.subscribed, self.init_args = 100.0, [], {}, None
        self.script = list(script)  # (time, topic, message) or (time, None, signal)
        node = SimpleNamespace(
            get_topic_names_and_types=lambda: [(n, [t]) for n, t in topics.items()],
            create_subscription=self.subscribe,
            destroy_node=lambda: self.closed.append("node"),
        )
        rclpy = ModuleType("rclpy")
        rclpy.init = lambda **kw: setattr(self, "init_args", kw)
        rclpy.create_node = lambda name: node
        rclpy.spin_once = self.spin_once
        rclpy.shutdown = lambda: self.closed.append("rclpy")
        qos, signals = ModuleType("rclpy.qos"), ModuleType("rclpy.signals")
        qos.QoSProfile = lambda **kw: SimpleNamespace(**kw)
        qos.ReliabilityPolicy = SimpleNamespace(BEST_EFFORT="best effort")
        signals.SignalHandlerOptions = SimpleNamespace(NO="no handlers")
        runtime, utilities = ModuleType("rosidl_runtime_py"), ModuleType("utilities")
        utilities.get_message = lambda name: f"class of {name}"
        for name, module in {
            "rclpy": rclpy,
            "rclpy.qos": qos,
            "rclpy.signals": signals,
            "rosidl_runtime_py": runtime,
            "rosidl_runtime_py.utilities": utilities,
        }.items():
            monkeypatch.setitem(sys.modules, name, module)
        fake_time = SimpleNamespace(
            monotonic=lambda: self.now, sleep=self.sleep, strftime=lambda f: "now"
        )
        monkeypatch.setattr(ls, "time", fake_time)

    def sleep(self, seconds):
        self.now += seconds

    def subscribe(self, msg_type, topic, callback, qos):
        assert msg_type == f"class of {'skins/msg/Pad' if 'pad' in topic else 'std/msg/Array'}"
        assert qos.reliability == "best effort"  # hears reliable and best-effort publishers alike
        self.subscribed[topic] = callback

    def spin_once(self, node, timeout_sec):
        if self.script and self.script[0][0] <= self.now + timeout_sec:
            at, topic, what = self.script.pop(0)
            self.now = max(self.now, at)
            if topic is None:
                signal.raise_signal(what)
            else:
                self.subscribed[topic](what)
        else:
            self.now += timeout_sec


TOPICS = {"/pad/left": "skins/msg/Pad", "/right": "std/msg/Array", "/tf": "tf2_msgs/msg/TFMessage"}


def test_main_writes_each_topic_and_a_summary_and_stops_after_the_time_given(tmp_path, monkeypatch):
    script = [
        (100.5, "/pad/left", stamped(1, [1, 2])),
        (100.6, "/right", multi_array([7.0])),
        (101.5, "/pad/left", stamped(2, [3, 4])),
        (104.0, "/pad/left", stamped(3, [9, 9])),  # after the end
    ]
    ros, out = Ros(monkeypatch, TOPICS, script), tmp_path / "outputs" / "left_only"
    # a topic may be given without its leading slash
    argv = ["--topics", "/pad/left", "right", "--out", str(out), "--seconds", "3"]
    assert ls.main(argv) == 0
    assert len(rows(out / "pad_left.csv")) == 3 and len(rows(out / "right.csv")) == 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["started"] == {"wall": "now", "t_s": 100.0}  # rest_offset_live.py's clocks
    assert [(t["topic"], t["type"], t["messages"]) for t in summary["topics"]] == [
        ("/pad/left", "skins/msg/Pad", 2),
        ("/right", "std/msg/Array", 1),
    ]
    assert ros.closed == ["node", "rclpy"]
    assert ros.init_args == {"signal_handler_options": "no handlers"}  # Ctrl-C reaches the script


@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM])
def test_ctrl_c_or_kill_keeps_the_rows_and_the_summary(tmp_path, monkeypatch, stop):
    # a program started in the background ignores Ctrl-C unless it asks for it; so did the first try
    before = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}
    script = [(100.5, "/right", multi_array([7.0])), (101.0, None, stop)]
    ros = Ros(monkeypatch, TOPICS, script)
    try:
        argv = ["--topics", "/right", "--out", str(tmp_path / "run"), "--seconds", "9"]
        assert ls.main(argv) == 0
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)
    assert ros.now == pytest.approx(101.0)  # stopped there, not at the 9 s
    assert len(rows(tmp_path / "run" / "right.csv")) == 2
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["topics"][0]["messages"] == 1
    assert ros.closed == ["node", "rclpy"]


def test_a_topic_that_stays_silent_is_said_and_fails(tmp_path, monkeypatch, capsys):
    Ros(monkeypatch, TOPICS, [(100.5, "/right", multi_array([7.0]))])
    argv = ["--topics", "/pad/left", "/right", "--out", str(tmp_path / "run"), "--seconds", "2"]
    assert ls.main(argv) == 1
    assert "/pad/left   NO MESSAGES" in capsys.readouterr().out


def test_an_unknown_topic_lists_the_known_ones_and_leaves_no_folder(tmp_path, monkeypatch):
    ros = Ros(monkeypatch, TOPICS, [])
    with pytest.raises(SystemExit) as stop:
        ls.main(["--topics", "/skin", "--out", str(tmp_path / "run")])
    assert "/skin" in str(stop.value) and "/pad/left" in str(stop.value)
    assert not (tmp_path / "run").exists()  # so the same command can be given again
    assert ros.closed == ["node", "rclpy"]


def test_a_folder_already_there_is_refused_before_ros_starts(tmp_path, monkeypatch):
    ros = Ros(monkeypatch, TOPICS, [])
    with pytest.raises(SystemExit, match="already there"):
        ls.main(["--topics", "/right", "--out", str(tmp_path)])
    assert ros.init_args is None


def test_the_clock_is_the_one_rest_offset_live_uses():
    # both write time.monotonic(), one clock for every process on the PC
    source = Path(ls.__file__).read_text()
    assert "time.monotonic" in source and ls.time is time
