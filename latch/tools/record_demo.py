#!/usr/bin/env python3
"""Record raw material for a demo clip: a 3D view of the cell beside the
robot's own annotated camera, plus a timeline of what the planner did.

    # the cell up (headless is fine), then:
    python3 tools/record_demo.py --out ~/demo/run1 &
    python3 tools/benchmark.py --backend deepinfra --tasks m4 --trials 1 ...
    kill %1        # SIGTERM; it removes the camera and exits

Writes
    <out>/frames/NNNNN.jpg  3D view | overhead camera with detections, side by side
    <out>/events.jsonl      {"t", "kind", ...}: the planner's "-> tool(args)"
                            lines from /rosout as they start, and every decision
                            log entry as it lands
Captions are added afterwards by tools/demo_video.py, so the layout can be
redone without running the robot again.

The 3D view comes from a static camera model spawned at runtime (`demo_cam`),
so the world file is untouched. Nothing in the benchmark sees it: the scene
shuffle and the scorer select objects by name and by the table volume, and
this sits 1.5 m up, behind the bins, with no collision.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import Log
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture_episode import Grabber, newest_log                 # noqa: E402
from yolov8_obb.overlay import draw_overlay                     # noqa: E402

WORLD = "arm_and_table"
CAM_TOPIC = "/demo_cam"
# Looking at (0.28, 0.12, 1.25), above the middle of the table, from front right and
# above, so the arm, the objects and both bins are all in frame.
# Given to `create` as arguments: it overrides a pose written in the SDF.
CAM_POSE = dict(x=1.30, y=-0.55, z=1.70, R=0.0, P=0.353, Y=2.561)
CAM_SDF = f"""<sdf version="1.9"><model name="demo_cam"><static>true</static>
<link name="link">
<sensor name="demo_cam" type="camera"><always_on>1</always_on>
<update_rate>15</update_rate><topic>{CAM_TOPIC}</topic><camera>
<horizontal_fov>1.1</horizontal_fov><image><width>640</width><height>480</height>
<format>R8G8B8</format></image><clip><near>0.05</near><far>20</far></clip>
</camera></sensor></link></model></sdf>"""
CALL = re.compile(r"^-> (\w+)\((.*)\)$")


class Recorder(Grabber):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.view = None
        self.create_subscription(Image, CAM_TOPIC, self._view, 5)
        self.create_subscription(Log, "/rosout", self._rosout, 50)

    def _view(self, msg: Image):
        self.view = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _rosout(self, msg: Log):
        if msg.name != "llm_planner":
            return
        m = CALL.match(msg.msg)
        if m:
            try:
                args = json.loads(m.group(2))
            except json.JSONDecodeError:
                args = {}
            self.events({"kind": "start", "tool": m.group(1), "input": args})
        elif msg.msg.startswith(("DONE", "GAVE UP")):
            self.events({"kind": "claim", "text": msg.msg})

    def composite(self):
        if self.image is None:
            return None
        # No highlight: the planner numbers objects per command, so its
        # object_id is not the grounded id drawn here.
        right = draw_overlay(self.image, self.detections,
                             self.world)[:self.image.shape[0]]
        left = (self.view if self.view is not None
                else np.zeros_like(self.image))
        return np.hstack([cv2.resize(left, (right.shape[1], right.shape[0])),
                          right])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=6.0,
                    help="frames per wall-clock second")
    ap.add_argument("--seconds", type=float, default=1800.0,
                    help="stop after this long even if not interrupted")
    args = ap.parse_args(argv)
    frames = os.path.join(args.out, "frames")
    os.makedirs(frames, exist_ok=True)
    ev_fh = open(os.path.join(args.out, "events.jsonl"), "a", encoding="utf-8")

    def event(rec):
        rec["t"] = time.time()
        ev_fh.write(json.dumps(rec, default=str) + "\n")
        ev_fh.flush()

    subprocess.run(["ros2", "run", "ros_gz_sim", "create", "-world", WORLD,
                    "-name", "demo_cam", "-string", CAM_SDF]
                   + [a for k, v in CAM_POSE.items() for a in (f"-{k}", str(v))], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bridge = subprocess.Popen(
        ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
         f"{CAM_TOPIC}@sensor_msgs/msg/Image[gz.msgs.Image"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)       # its own group: `ros2 run` forks the bridge

    rclpy.init()
    node = Recorder(event)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)     # after rclpy.init, which sets its own
    log_path, log_fh = None, None
    n, start = 0, time.time()
    try:
        while time.time() - start < args.seconds:
            due = start + n / args.fps
            while time.time() < due:
                rclpy.spin_once(node, timeout_sec=max(0.0, due - time.time()))
            newer = newest_log()
            if newer and newer != log_path:
                log_path = newer
                log_fh = open(newer, encoding="utf-8")
                if n == 0:                   # only entries from now on
                    log_fh.seek(0, os.SEEK_END)
            for line in (log_fh.readlines() if log_fh else []):
                try:
                    event({"kind": "log", **json.loads(line)})
                except json.JSONDecodeError:
                    pass
            img = node.composite()
            if img is not None:
                cv2.imwrite(os.path.join(frames, "%05d.jpg" % n), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                event({"kind": "frame", "n": n})
            n += 1
    except KeyboardInterrupt:
        pass
    finally:
        print(f"{n} frames in {frames}")
        os.killpg(bridge.pid, signal.SIGTERM)
        subprocess.run(["gz", "service", "-s", f"/world/{WORLD}/remove",
                        "--reqtype", "gz.msgs.Entity", "--reptype",
                        "gz.msgs.Boolean", "--timeout", "3000", "--req",
                        'name: "demo_cam", type: MODEL'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
