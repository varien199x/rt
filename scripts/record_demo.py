#!/usr/bin/env python3
"""
Deterministic REAL Terminal Demonstration Recorder (`assets/demo.mp4`, `assets/demo.gif`, and PNG screenshots).

Launches the actual packaged `rt` TUI binary inside a real Linux PTY (`120x34`), feeds real
keystrokes to demonstrate:
  1. Launch on Model 1 (`Qwen4-35B-A3B`) + real token streaming & telemetry header
  2. Opening `F5 Models` tab and hot-switching to an unrelated model family without recompilation
  3. Executing a real Bash agent task in the terminal workspace, observing live shell execution & telemetry
  4. Inspecting `F4 Stats` telemetry and exiting cleanly with `Ctrl+Q`

Captures real terminal state via `pyte` (VT100 emulator), renders crisp dark-themed PNG frames
using PIL + DejaVuSansMono, and encodes `demo.mp4` + palette-optimized `demo.gif` via `ffmpeg`.
Any accelerated model-weight reload segment is explicitly marked with a `4x reload` indicator.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import os
import pty
import select
import shutil
import signal
import struct
import subprocess
import tempfile
import termios
import time
from pathlib import Path
from typing import List, Tuple

import pyte
from PIL import Image, ImageDraw, ImageFont


COLS = 120
ROWS = 34
BG = (13, 17, 23)        # GitHub-dark / slate terminal background
CHROME = (22, 27, 34)    # Subtle window header bar
FG_DEFAULT = (230, 237, 243)

ANSI_COLORS = {
    "black": (22, 27, 34),
    "red": (255, 123, 114),
    "green": (63, 185, 80),
    "brown": (210, 153, 34),
    "yellow": (210, 153, 34),
    "blue": (88, 166, 255),
    "magenta": (210, 168, 255),
    "cyan": (57, 197, 207),
    "white": (230, 237, 243),
    "default": FG_DEFAULT,
    "brightblack": (125, 133, 144),
    "gray": (139, 148, 158),
    "darkgray": (110, 118, 129),
}


def find_mono_font() -> Tuple[str, str]:
    cands = sorted(glob.glob("/tmp/chart_venv/lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSansMono*.ttf"))
    reg = next((c for c in cands if c.endswith("DejaVuSansMono.ttf")), None)
    bold = next((c for c in cands if c.endswith("DejaVuSansMono-Bold.ttf")), reg)
    if reg:
        return reg, bold or reg
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"]:
        if Path(p).is_file():
            return p, p
    raise RuntimeError("No monospace TTF font found")


def resolve_color(name: str, is_bg: bool = False) -> Tuple[int, int, int]:
    if not name or name == "default":
        return BG if is_bg else FG_DEFAULT
    low = str(name).lower()
    if low in ANSI_COLORS:
        return ANSI_COLORS[low]
    if len(low) == 6 and all(c in "0123456789abcdef" for c in low):
        return (int(low[0:2], 16), int(low[2:4], 16), int(low[4:6], 16))
    return BG if is_bg else FG_DEFAULT


def render_screen(screen: pyte.Screen, font: ImageFont.FreeTypeFont, bold_font: ImageFont.FreeTypeFont, badge: str = "") -> Image.Image:
    cell_w, cell_h = 10, 20
    pad_x, pad_y = 20, 16
    header_h = 36
    w = pad_x * 2 + COLS * cell_w
    h = header_h + pad_y * 2 + ROWS * cell_h
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    # Clean minimal window chrome
    draw.rectangle([0, 0, w, header_h], fill=CHROME)
    draw.line([0, header_h, w, header_h], fill=(48, 54, 61), width=1)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 20 + i * 20
        draw.ellipse([cx - 5, 13, cx + 5, 23], fill=c)
    draw.text((84, 9), "rt — minimal local inference & Bash agent runtime (5.27 MiB executables)", fill=(139, 148, 158), font=font)
    if badge:
        bx = w - 20 - len(badge) * 10 - 16
        draw.rectangle([bx, 7, w - 20, 29], fill=(31, 111, 235), outline=(88, 166, 255))
        draw.text((bx + 8, 9), badge, fill=(255, 255, 255), font=bold_font)

    for r in range(ROWS):
        y = header_h + pad_y + r * cell_h
        row = screen.buffer[r]
        for c in range(COLS):
            ch = row[c]
            x = pad_x + c * cell_w
            fg = resolve_color(ch.fg, is_bg=False)
            bg = resolve_color(ch.bg, is_bg=True)
            if ch.reverse:
                fg, bg = bg, fg
            if bg != BG:
                draw.rectangle([x, y, x + cell_w, y + cell_h], fill=bg)
            if ch.data and ch.data != " ":
                fnt = bold_font if ch.bold else font
                draw.text((x, y + 1), ch.data, fill=fg, font=fnt)

    return img


def set_winsize(fd: int, rows: int, cols: int) -> None:
    winsize = struct.pack("HHHH", rows, cols, 0, 0)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt", default=os.environ.get("RT_LITE_BIN", str(Path.home() / "dist-v0.1.0/rt-lite/rt")))
    ap.add_argument("--model1", required=True, help="First model (e.g. Qwen4-35B-A3B)")
    ap.add_argument("--model2-substring", required=True, help="Substring of second model in F5 Models list (e.g. Llama-3.1)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    shots_dir = out_dir / "screenshots"
    frames_dir = Path(tempfile.mkdtemp(prefix="rt_demo_frames_"))
    shots_dir.mkdir(parents=True, exist_ok=True)

    reg_font, bold_font_p = find_mono_font()
    font = ImageFont.truetype(reg_font, 15)
    bold_font = ImageFont.truetype(bold_font_p, 15)

    ws = Path(tempfile.mkdtemp(prefix="rt_demo_ws_"))
    (ws / "app.py").write_text("def add(a, b):\n    return a - b  # bug\n")
    (ws / "test_app.py").write_text(
        "import unittest\nfrom app import add\n"
        "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
        "if __name__ == '__main__': unittest.main()\n"
    )

    master, slave = pty.openpty()
    set_winsize(slave, ROWS, COLS)
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib", "HOME": str(Path.home()), "TERM": "xterm-256color"}
    proc = subprocess.Popen(
        [args.rt, "-m", args.model1, "--effort", "low"],
        cwd=str(ws),
        env=env,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
    )
    os.close(slave)

    screen = pyte.Screen(COLS, ROWS)
    stream = pyte.ByteStream(screen)
    frame_idx = 0

    def drain_and_capture(duration_s: float, fps: int = 10, badge: str = "", stop_when=None) -> str:
        nonlocal frame_idx
        t_end = time.monotonic() + duration_s
        dt = 1.0 / fps
        last_snap = time.monotonic() - dt
        while time.monotonic() < t_end:
            r, _, _ = select.select([master], [], [], 0.05)
            if r:
                try:
                    data = os.read(master, 65536)
                    if not data:
                        break
                    stream.feed(data)
                except OSError:
                    break
            now = time.monotonic()
            if now - last_snap >= dt:
                img = render_screen(screen, font, bold_font, badge=badge)
                img.save(frames_dir / f"frame_{frame_idx:05d}.png")
                frame_idx += 1
                last_snap = now
            txt = "\n".join(screen.display)
            if stop_when and stop_when(txt):
                img = render_screen(screen, font, bold_font, badge=badge)
                img.save(frames_dir / f"frame_{frame_idx:05d}.png")
                frame_idx += 1
                return txt
        return "\n".join(screen.display)

    def save_shot(name: str) -> None:
        img = render_screen(screen, font, bold_font)
        img.save(shots_dir / name)

    def send_text(s: str, char_delay: float = 0.03) -> None:
        for ch in s:
            os.write(master, ch.encode("utf-8"))
            drain_and_capture(char_delay, fps=10)

    try:
        # 1. Wait for TUI ready on Model 1
        drain_and_capture(12.0, fps=5, badge="loading", stop_when=lambda t: "[Ready]" in t and "F5 Models" in t)
        drain_and_capture(1.5, fps=10)
        save_shot("01_tui_launch_qwen4.png")

        # 2. Switch to Chat mode (Ctrl+A), ask Model 1 a concise question to show streaming
        os.write(master, b"\x01")  # Ctrl+A -> Chat
        drain_and_capture(0.8, fps=10)
        send_text("In one sentence, what makes a minimal local runtime fast?")
        os.write(master, b"\r")
        drain_and_capture(20.0, fps=10, stop_when=lambda t: "MODEL" in t and "[Ready]" in t and "t/s" in t)
        drain_and_capture(1.5, fps=10)
        save_shot("02_streaming_qwen4.png")

        # 3. Open F5 Models tab (ESC[15~) and hot-switch to Model 2 without restart!
        os.write(master, b"\x1b[15~")  # F5
        drain_and_capture(1.2, fps=10)
        save_shot("03_models_tab_switch.png")

        # Find row index of model2 in screen display and navigate down
        disp = "\n".join(screen.display)
        lines = [l for l in disp.splitlines() if "GB" in l and "/" in l]
        cur_idx = next((i for i, l in enumerate(lines) if "▶" in l), 0)
        tgt_idx = next((i for i, l in enumerate(lines) if args.model2_substring.lower() in l.lower()), cur_idx)
        steps = tgt_idx - cur_idx
        key = b"\x1b[B" if steps > 0 else b"\x1b[A"
        for _ in range(abs(steps)):
            os.write(master, key)
            drain_and_capture(0.35, fps=10)
        os.write(master, b"\r")  # Switch model!
        # Capture model reload at 2 fps (plays back at 10 fps -> 5x reload, labeled honestly!)
        drain_and_capture(25.0, fps=2, badge="5x reload", stop_when=lambda t: "Switched model to" in t and "[Ready]" in t)
        drain_and_capture(1.5, fps=10)
        save_shot("04_switched_model2.png")

        # 4. Switch to Agent mode (Ctrl+A) and run a real Bash bug-fix task on Model 2!
        os.write(master, b"\x01")  # Ctrl+A -> Agent
        drain_and_capture(0.8, fps=10)
        send_text("Run python3 -m unittest, fix the bug in app.py, and verify tests pass.")
        os.write(master, b"\r")
        drain_and_capture(45.0, fps=10, stop_when=lambda t: "[Agent completed]" in t)
        drain_and_capture(2.0, fps=10)
        save_shot("05_agent_bash_completed.png")

        # 5. Open F4 Stats (ESC[OS) to show live telemetry
        os.write(master, b"\x1bOS")
        drain_and_capture(2.0, fps=10)
        save_shot("06_telemetry_stats.png")

        # 6. Clean quit with Ctrl+Q
        os.write(master, b"\x11")
        proc.wait(timeout=15)
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.terminate()
        shutil.rmtree(ws, ignore_errors=True)

    # Encode MP4 and palette-optimized GIF using ffmpeg (try wsl ffmpeg or windows ffmpeg.exe)
    mp4_path = out_dir / "demo.mp4"
    gif_path = out_dir / "demo.gif"
    ffmpeg_bin = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if ffmpeg_bin:
        is_win = ffmpeg_bin.endswith(".exe")
        def _p(p: Path) -> str:
            if not is_win:
                return str(p)
            return subprocess.check_output(["wslpath", "-w", str(p)], text=True).strip()
        # If using Windows ffmpeg.exe, place frames on /mnt/c so Windows paths work seamlessly
        win_frames = frames_dir
        if is_win and not str(frames_dir).startswith("/mnt/"):
            win_frames = out_dir / "_tmp_frames"
            if win_frames.exists():
                shutil.rmtree(win_frames)
            shutil.copytree(frames_dir, win_frames)
        subprocess.run([
            ffmpeg_bin, "-y", "-framerate", "10",
            "-i", _p(win_frames / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            _p(mp4_path),
        ], check=True)
        palette = win_frames / "palette.png"
        subprocess.run([
            ffmpeg_bin, "-y", "-framerate", "10",
            "-i", _p(win_frames / "frame_%05d.png"),
            "-vf", "fps=10,scale=1080:-1:flags=lanczos,palettegen",
            _p(palette),
        ], check=True)
        subprocess.run([
            ffmpeg_bin, "-y", "-framerate", "10",
            "-i", _p(win_frames / "frame_%05d.png"),
            "-i", _p(palette),
            "-lavfi", "fps=10,scale=1080:-1:flags=lanczos[x];[x][1:v]paletteuse",
            _p(gif_path),
        ], check=True)
        if win_frames != frames_dir:
            shutil.rmtree(win_frames, ignore_errors=True)
        print(f"Encoded {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB) and {gif_path} ({gif_path.stat().st_size/1e6:.2f} MB)", flush=True)
    else:
        print(f"Frames saved to {frames_dir} (encode externally with ffmpeg)", flush=True)

    shutil.rmtree(frames_dir, ignore_errors=True)
    print(f"Saved {len(list(shots_dir.glob('*.png')))} screenshots to {shots_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
