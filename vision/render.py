"""Write one annotated, constant-frame-rate MP4. Keep the original audio if available."""

import shutil
import subprocess
import tempfile
from pathlib import Path
import cv2
from .video import frames

GOLD = (48, 217, 255)
WHITE = (237, 242, 245)
INK = (26, 19, 12)
COLOURS = {
    "A": (255, 209, 70),
    "B": (114, 113, 255),
    "official": (141, 248, 154),
    "?": (211, 212, 210),
}


def legend(im, names, roles):
    h, w = im.shape[:2]
    scale = max(0.32, min(1, w / 2350))
    labels = [("SPORTSVISION", WHITE)]
    for side in ["A", "B"]:
        if side in roles:
            labels.append((names.get(side, "Kit " + side), COLOURS[side]))
    if "official" in roles:
        labels.append(("Official?", COLOURS["official"]))
    if "?" in roles:
        labels.append(("Other", COLOURS["?"]))
    labels.append(("Ball", GOLD))
    x = round(scale * 37)
    y = h - round(scale * 32)
    for text, colour in labels:
        size = cv2.getTextSize(text, 0, scale, 1)[0][0]
        right = x + size + round(32 * scale)
        if right > w:
            break
        cv2.rectangle(
            im, (x - 3, y - round(scale * 35)), (right, y + round(scale * 15)), INK, -1
        )
        cv2.putText(
            im,
            text,
            (x + round(12 * scale), y),
            0,
            scale,
            colour,
            max(1, round(scale * 1.6)),
            cv2.LINE_AA,
        )
        x = right + 4


def annotate(im, row, ball, show_ids=False):
    scale = im.shape[1] / 1280
    for key, (l, t, r, b), role in row["active"]:
        centre = (round((l + r) * 0.5), round(b))
        width = max(5, round(min(18 * scale, 0.52 * (r - l))))
        axes = (width, max(2, round(width * 0.34)))
        colour = COLOURS[role]
        cv2.ellipse(im, centre, axes, 0, 0, 360, INK, 3, cv2.LINE_AA)
        cv2.ellipse(im, centre, axes, 0, 0, 360, colour, 2, cv2.LINE_AA)
        if show_ids:
            xy = (round(l), max(14, round(t) - 4))
            cv2.putText(im, str(key), xy, 0, 0.43, INK, 3, cv2.LINE_AA)
            cv2.putText(im, str(key), xy, 0, 0.43, colour, 1, cv2.LINE_AA)
    if ball is not None:
        centre = (round(ball[0]), round(ball[1]))
        radius = max(8, round(14 * scale))
        cv2.circle(im, centre, radius, INK, 4, cv2.LINE_AA)
        cv2.circle(im, centre, radius, GOLD, 2, cv2.LINE_AA)
        if ball[3] != "estimated":
            cv2.circle(im, centre, max(2, round(2 * scale)), GOLD, -1, cv2.LINE_AA)


def export(video, target, rows, path, names, fps, show_ids):
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    width = rows[0]["width"]
    height = rows[0]["height"]
    roles = {role for row in rows for _, _, role in row["active"]}
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "render.mp4"
        cmd = [
            exe,
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-t",
            str(len(rows) / fps),
            "-c:a",
            "aac",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(part),
        ]
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for i, im in enumerate(frames(video, len(rows))):
                if im.shape[:2] != (height, width):
                    raise ValueError("Resolution changed during playback")
                annotate(im, rows[i], path[i], show_ids)
                legend(im, names, roles)
                process.stdin.write(im.tobytes())
                count += 1
        if process.returncode or count != len(rows):
            raise RuntimeError("Incomplete MP4 render. Check FFmpeg and disk space.")
        if target.exists():
            raise FileExistsError(target)
        part.replace(target)
