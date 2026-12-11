#!/usr/bin/env python3
"""Turn a tools/record_demo.py recording into a captioned MP4 and GIF.

    python tools/demo_video.py --run ~/demo/m4 --csv runs/demo_m4.csv \\
        --out docs/demo/m4_both_yellow_cubes

Plain Python + Pillow + ffmpeg, no ROS, so it runs wherever ffmpeg is.
With no arguments it runs its self-test.
`--trial N` picks the Nth command in a recording that holds several.

The last card puts the agent's own claim next to the simulator's verdict
from the benchmark CSV - the two things this project keeps apart.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

VIEW_W, CAM_W, H = 640, 480, 480
PANEL_H = 176
# The overhead camera sees a lot of floor; this box is the table and bins.
CAM_CROP = (220, 30, 640, 450)
BG, FG, DIM = (24, 26, 30), (235, 235, 235), (150, 155, 165)
OK, BAD, ACCENT = (90, 200, 120), (235, 95, 85), (240, 190, 70)


def font(size, mono=False):
    names = (["consola.ttf", "DejaVuSansMono.ttf"] if mono
             else ["segoeui.ttf", "DejaVuSans.ttf"])
    for name in names:
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", ""):
            try:
                return ImageFont.truetype(os.path.join(d, name), size)
            except OSError:
                pass
    return ImageFont.load_default()


ROW = re.compile(r"^\s+(\d+)\s+(\w+)\s+(\w+)\s+[+-]\d", re.M)
BLOCKED = re.compile(r"^\s+id (\d+): (cannot be picked.*)$", re.M)


def read_world(text, picked):
    """Names the planner was given ("1" -> "grey bolt"), and its notes on
    objects the kinematics said it cannot pick - only those the run then
    acted on, by picking the blocked object or what blocks it."""
    names = {i: f"{colour} {cls}" for i, cls, colour in ROW.findall(text)}
    named = lambda m: f"{m.group(0)} ({names.get(m.group(1), '?')})"
    notes = [f"{names.get(i, 'object ' + i)} {i}: " + re.sub(r"object (\d+)", named, note)
             for i, note in BLOCKED.findall(text)
             if picked & ({i} | set(re.findall(r"object (\d+)", note)))]
    return names, notes


def call_text(tool, args, names):
    if set(args) == {"object_id"}:
        oid = str(args["object_id"])
        return f"{tool}({oid}: {names.get(oid, '?')})"
    inner = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"{tool}({inner})"


def segment(events, trial):
    """Frames and timed caption events for the trial-th command."""
    starts = [e["t"] for e in events
              if e["kind"] == "log" and e.get("event") == "command"]
    if len(starts) < trial:
        sys.exit(f"recording has {len(starts)} commands, asked for {trial}")
    t0 = starts[trial - 1]
    t1 = starts[trial] if len(starts) > trial else float("inf")
    done = [e["t"] for e in events if e["kind"] == "log"
            and e.get("event") == "done" and t0 <= e["t"] < t1]
    end = (done[0] + 5.0) if done else t1
    frames = [(e["t"], e["n"]) for e in events
              if e["kind"] == "frame" and t0 - 2.0 <= e["t"] <= end]
    timeline = [e for e in events if e["kind"] != "frame" and t0 <= e["t"] <= end]
    picked = {str(e["input"].get("object_id")) for e in timeline if e["kind"] == "start"}
    return frames, timeline, picked


def state_at(timeline, picked, t):
    command, steps, claim, names, notes = "", [], None, {}, []
    for e in timeline:
        if e["t"] > t:
            break
        if e["kind"] == "log" and e.get("event") == "command":
            command = e.get("command", "")
            names, notes = read_world(e.get("world", ""), picked)
        elif e["kind"] == "start":
            steps.append([call_text(e["tool"], e["input"], names), None, ""])
        elif e["kind"] == "log" and e.get("event") == "tool_call" and steps:
            steps[-1][1] = not e.get("is_error")
            # Coordinates crowd out the part that matters, the verification.
            steps[-1][2] = re.sub(r" at \([^)]*\)", "",
                                  str(e.get("result_head", "")))
        elif e["kind"] == "log" and e.get("event") == "done":
            claim = (bool(e.get("success")), str(e.get("summary", "")))
    return command, steps, claim, notes


def clip(draw, text, f, width):
    while text and draw.textlength(text, font=f) > width:
        text = text[:-2]
    return text


def render(frame_path, command, steps, claim, notes, verdict, label, final=False):
    src = Image.open(frame_path).convert("RGB")
    view = src.crop((0, 0, VIEW_W, H))
    left, top, right, bottom = CAM_CROP
    cam = src.crop((VIEW_W + left, top, VIEW_W + right, bottom)).resize((CAM_W, H))
    W = VIEW_W + CAM_W
    out = Image.new("RGB", (W, H + PANEL_H), BG)
    out.paste(view, (0, 0))
    out.paste(cam, (VIEW_W, 0))
    d = ImageDraw.Draw(out)
    small, body, mono, big = font(15), font(19), font(16, mono=True), font(26)
    for x, text in ((8, "simulator"), (VIEW_W + 8, "robot camera: detections + grounded ids")):
        d.rectangle((x - 4, 6, x + d.textlength(text, font=small) + 6, 28), fill=BG)
        d.text((x + 1, 7), text, font=small, fill=FG)

    y = H + 10
    d.text((14, y), "command", font=small, fill=DIM)
    d.text((100, y - 3), clip(d, f"\u201c{command}\u201d", body, W - 330), font=body, fill=FG)
    d.text((W - 14, y), label, font=small, fill=DIM, anchor="ra")
    y += 32
    for text, ok, result in steps[-3:]:
        colour = ACCENT if ok is None else OK if ok else BAD
        d.ellipse((16, y + 8, 28, y + 20), outline=colour, width=2,
                  fill=None if ok is None else colour)    # hollow while running
        d.text((40, y + 2), text, font=mono, fill=FG)
        d.text((330, y + 2), clip(d, result, mono, W - 350), font=mono, fill=DIM)
        y += 26
    if claim:
        said = "SUCCESS" if claim[0] else "FAILED"
        d.text((14, H + PANEL_H - 30),
               clip(d, f"agent reports {said}: {claim[1]}", small, W - 28),
               font=small, fill=OK if claim[0] else BAD)
    elif notes:
        d.text((14, H + PANEL_H - 30),
               clip(d, "feasibility check: " + notes[0], small, W - 28),
               font=small, fill=ACCENT)

    if final and claim and verdict:
        d.rectangle((0, H // 2 - 70, W, H // 2 + 70), fill=BG)
        for i, (who, ok) in enumerate((("the agent says", claim[0]),
                                       ("the simulator says", verdict[0]))):
            cx = W // 4 + i * W // 2
            d.text((cx, H // 2 - 40), who, font=body, fill=DIM, anchor="mm")
            d.text((cx, H // 2 + 2), "success" if ok else "failed",
                   font=big, fill=OK if ok else BAD, anchor="mm")
        if verdict[1]:
            d.text((W // 2, H // 2 + 48), clip(d, verdict[1], small, W - 40),
                   font=small, fill=DIM, anchor="mm")
    return out


def self_test():
    world = ("  id  class     colour   x       y       width   where  can pick\n"
             "  1   bolt      grey     +0.065  +0.346    44mm   on table   yes\n"
             "  2   cube      yellow   +0.107  +0.418    49mm   on table   NO (clutter)\n"
             "Affordance notes:\n"
             "  id 2: cannot be picked - a fingertip would strike object 1 on the way down\n")
    names, notes = read_world(world, {"1"})
    assert names == {"1": "grey bolt", "2": "yellow cube"}, names
    assert notes == ["yellow cube 2: cannot be picked - a fingertip would strike "
                     "object 1 (grey bolt) on the way down"], notes
    assert read_world(world, {"5"})[1] == []          # run never touched them
    assert call_text("pick", {"object_id": 1}, names) == "pick(1: grey bolt)"
    assert call_text("place_at", {"x": 0.3, "y": 0.1}, names) == "place_at(x=0.3, y=0.1)"
    print("demo_video self-test passed")


def main(argv=None) -> int:
    if not (sys.argv[1:] if argv is None else argv):
        self_test()
        return 0
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="record_demo.py output dir")
    ap.add_argument("--csv", help="benchmark CSV, for the simulator's verdict")
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--out", required=True, help="path without extension")
    ap.add_argument("--speed", type=float, default=6.0)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--hold", type=float, default=3.5, help="seconds of end card")
    ap.add_argument("--gif-width", type=int, default=800)
    ap.add_argument("--label", default="LATCH \u00b7 gpt-oss-120b \u00b7 simulated")
    args = ap.parse_args(argv)

    with open(os.path.join(args.run, "events.jsonl"), encoding="utf-8") as fh:
        events = sorted((json.loads(l) for l in fh if l.strip()),
                        key=lambda e: e["t"])
    frames, timeline, picked = segment(events, args.trial)
    if not frames:
        sys.exit("no frames in that segment")
    verdict = None
    if args.csv:
        rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
        r = rows[args.trial - 1]
        verdict = (r["success"] == "1", r.get("detail", ""))

    tmp = tempfile.mkdtemp(prefix="demo_")
    label = f"{args.label} \u00b7 {args.speed:g}\u00d7 speed"
    t, n, j = frames[0][0], 0, 0
    step = args.speed / args.fps
    while t <= frames[-1][0]:
        while j + 1 < len(frames) and frames[j + 1][0] <= t:
            j += 1
        img = render(os.path.join(args.run, "frames", "%05d.jpg" % frames[j][1]),
                     *state_at(timeline, picked, t), verdict, label)
        img.save(os.path.join(tmp, "%05d.png" % n))
        n, t = n + 1, t + step
    last = render(os.path.join(args.run, "frames", "%05d.jpg" % frames[-1][1]),
                  *state_at(timeline, picked, frames[-1][0]), verdict, label,
                  final=True)
    for _ in range(int(args.hold * args.fps)):
        last.save(os.path.join(tmp, "%05d.png" % n))
        n += 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pattern = os.path.join(tmp, "%05d.png")
    ff = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern]
    subprocess.run(ff + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                         "-movflags", "+faststart", args.out + ".mp4"], check=True)
    subprocess.run(ff + ["-vf", f"scale={args.gif_width}:-1:flags=lanczos,split[a][b];"
                         "[a]palettegen=max_colors=96:stats_mode=diff[p];"
                         "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                         args.out + ".gif"], check=True)
    shutil.rmtree(tmp)
    for ext in (".mp4", ".gif"):
        print(f"{args.out}{ext}  {os.path.getsize(args.out + ext) / 1e6:.1f} MB")
    print(f"{n} frames, {n / args.fps:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
