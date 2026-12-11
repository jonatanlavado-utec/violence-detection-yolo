"""Live violence detection demo for the class presentation.

Usage (positional arguments are optional, order: source weights conf k):
  demo.py                                   # webcam 0, v2 weights, conf 0.2, k 3
  demo.py window                            # iPhone mirrored in QuickTime (cable): finds the QuickTime window by itself
  demo.py screen                            # same, but you drag a rectangle over the video yourself
  demo.py 1                                 # camera 1 (an iPhone used as Continuity Camera often shows up here)
  demo.py ~/Videos/clip.mp4                 # one video file (loops)
  demo.py ~/Videos/demo_clips               # a FOLDER of videos = playlist (n = next clip)
  demo.py 0 weights/best_v2.pt 0.2 3        # explicit source, weights, conf, k
Options: --record out.mp4  save the annotated video (backup if something fails live)
         --mirror          flip the camera image like a mirror
         --sound           play a sound when the alert starts
         --no-gate         turn OFF the person gate (by default a violence box must overlap a detected person)
         --width N         camera capture width in pixels (default 1280; 0 = driver default)
         --height N        camera capture height in pixels (default 720; 0 = driver default)

How it decides: the model looks at about 15 frames per second and keeps the highest box confidence of the
last 16 sampled frames. ALERT when at least k of those 16 are >= conf. Both conf and k can be changed LIVE with the
sliders. Defaults (conf 0.2, k 3) are the best v2 setting measured on the 300 test clips (acc 0.890).
Keys: q quit | n next video | space pause
"""
import argparse, math, os, shutil, sys, time, subprocess
from pathlib import Path
from collections import deque
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class ScreenCap:
    """Reads a rectangle of the Mac screen as if it were a camera (used for the iPhone mirrored in QuickTime)."""

    def __init__(self, max_width=960, auto=False):
        if auto and sys.platform != "darwin":
            sys.exit("'window' mode (QuickTime Player auto-capture) is only supported on macOS. "
                     "Use 'screen' to drag-select a screen region, or pass a camera index (e.g. 0) or video file.")
        try:
            import mss
        except ImportError:
            sys.exit("Screen mode needs one package. Install it with:\n  pip install mss")
        self.sct, self.max_width = getattr(mss, "MSS", None) and mss.MSS() or mss.mss(), max_width
        if auto:                                                     # find the QuickTime window by itself (macOS only)
            res = subprocess.run(["osascript", "-e", 'tell application "QuickTime Player" to get bounds of front window'],
                                 capture_output=True, text=True)
            try:
                x1, y1, x2, y2 = [int(v) for v in res.stdout.replace(",", " ").split()]
            except ValueError:
                sys.exit("Could not find a QuickTime Player window. Open QuickTime > File > New Movie Recording, "
                         "choose the iPhone, and allow the permission pop-up. Details: " + res.stderr.strip())
            bar = 28                                                 # height of the window title bar, in points
            self.region = {"left": x1, "top": y1 + bar, "width": x2 - x1, "height": y2 - y1 - bar}
            print("Capturing QuickTime window:", self.region)
            return
        mon = self.sct.monitors[1 if len(self.sct.monitors) > 1 else 0]  # main display
        shot = np.ascontiguousarray(np.array(self.sct.grab(mon))[:, :, :3])
        scale = shot.shape[1] / mon["width"]                         # Retina screens: pixels per point (usually 2)
        f = min(1.0, 1400.0 / shot.shape[1])
        small = cv2.resize(shot, None, fx=f, fy=f) if f < 1 else shot
        title = "Drag a box over the iPhone video, then press ENTER (c = cancel)"
        x, y, w, h = cv2.selectROI(title, small, showCrosshair=False)
        cv2.destroyWindow(title)
        cv2.waitKey(1)
        if w < 20 or h < 20:
            sys.exit("No area selected.")
        self.region = {"left": int(mon["left"] + x / f / scale), "top": int(mon["top"] + y / f / scale),
                       "width": int(w / f / scale), "height": int(h / f / scale)}
        print("Capturing screen region:", self.region)

    def isOpened(self):
        return True

    def get(self, prop):
        return 0.0

    def read(self):
        img = np.ascontiguousarray(np.array(self.sct.grab(self.region))[:, :, :3])
        if img.shape[1] > self.max_width:
            img = cv2.resize(img, None, fx=self.max_width / img.shape[1], fy=self.max_width / img.shape[1])
        return True, img

    def release(self):
        pass


ap = argparse.ArgumentParser()
ap.add_argument("source", nargs="?", default="0")
ap.add_argument("weights", nargs="?", default=str(Path(__file__).resolve().parent.parent / "weights" / "best_v2.pt"))
ap.add_argument("conf", nargs="?", type=float, default=0.2)
ap.add_argument("k", nargs="?", type=int, default=3)
ap.add_argument("--record", default="")
ap.add_argument("--mirror", action="store_true")
ap.add_argument("--sound", action="store_true")
ap.add_argument("--no-gate", action="store_true", help="do not require a person under the violence box")
ap.add_argument("--width", type=int, default=1280, help="camera capture width (0 = driver default)")
ap.add_argument("--height", type=int, default=720, help="camera capture height (0 = driver default)")
args = ap.parse_args()

src = os.path.expanduser(args.source)
if src == "window" and sys.platform != "darwin":
    sys.exit("'window' mode (QuickTime Player auto-capture) is only supported on macOS. "
             "Use 'screen' to drag-select a screen region, or pass a camera index (e.g. 0) or video file.")

WINDOW, SAMPLE_FPS, TRAIN_SIZE, WIN = 16, 15, 224, "violence demo"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = YOLO(os.path.expanduser(args.weights))
# Person gate: a violence box only counts if it overlaps a detected person. Keyboards, desks and other objects have no
# person under them. Uses the small COCO YOLO11n (downloaded automatically the first time, so run it once with internet).
person_model = None if args.no_gate else YOLO("yolo11n.pt")


def has_person(box, persons, min_cover=0.3):
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    for px1, py1, px2, py2 in persons:
        iw, ih = max(0, min(x2, px2) - max(x1, px1)), max(0, min(y2, py2) - max(y1, py1))
        if iw * ih / area >= min_cover:
            return True
    return False


def safe_fps(cap, default=30.0):
    raw = cap.get(cv2.CAP_PROP_FPS)
    return raw if (raw is not None and math.isfinite(raw) and 1.0 <= raw <= 120.0) else default


def play_alert_sound():
    try:
        if sys.platform == "darwin":
            if shutil.which("afplay"):
                subprocess.Popen(["afplay", "/System/Library/Sounds/Basso.aiff"])
        elif sys.platform == "win32":
            import winsound
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        else:
            player = shutil.which("paplay") or shutil.which("aplay")
            sound = "/usr/share/sounds/freedesktop/stereo/bell.oga"
            if player and os.path.exists(sound):
                subprocess.Popen([player, sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                print("\a", end="", flush=True)
    except OSError:
        pass


if src in ("screen", "window"):
    sources, is_camera = [src], True
elif src.isdigit():
    sources, is_camera = [int(src)], True
elif os.path.isdir(src):
    sources = sorted(
        str(p) for p in Path(src).iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    is_camera = False
    if not sources:
        sys.exit(f"No videos found in {src}")
else:
    sources, is_camera = [src], False

cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.createTrackbar("conf %", WIN, int(round(args.conf * 100)), 90, lambda v: None)
cv2.createTrackbar("k de 16", WIN, args.k, 16, lambda v: None)

writer = None
alert_prev, paused, quit_all = False, False, False
idx = 0
while not quit_all:
    s = sources[idx % len(sources)]
    cap = ScreenCap(auto=(s == "window")) if s in ("screen", "window") else cv2.VideoCapture(s)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {s}" + ("  (try another camera number, e.g. 0 or 1)" if is_camera else ""))
    if is_camera and isinstance(s, int) and args.width > 0 and args.height > 0:
        if sys.platform == "win32":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    fps = safe_fps(cap)
    step = 1 if is_camera else max(1, round(fps / SAMPLE_FPS))
    name = ("iPhone screen (QuickTime)" if s in ("screen", "window") else "camera %s" % s) if is_camera else os.path.basename(str(s))
    hist = deque(maxlen=WINDOW)          # highest box confidence of each sampled frame
    boxes, n, last_sample, t_prev, shown_fps = [], 0, 0.0, time.time(), 0.0
    frame, window_sized, alert_prev = None, False, False
    while True:
        loop_start = time.perf_counter()
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break                      # end of video -> next one (playlist loops)
            if args.mirror and is_camera:
                frame = cv2.flip(frame, 1)
            if not window_sized:
                fh0, fw0 = frame.shape[:2]
                scale = min(1.0, 1280.0 / max(1, fw0))
                cv2.resizeWindow(WIN, int(fw0 * scale), int(fh0 * scale))
                print(f"{name}: capture {fw0}x{fh0} | violence infer {TRAIN_SIZE}x{TRAIN_SIZE} | device {device}")
                window_sized = True
            n += 1
            now = time.time()
            due = (now - last_sample >= 1.0 / SAMPLE_FPS) if is_camera else (n % step == 0)
            if due:
                last_sample = now
                fh, fw = frame.shape[:2]
                infer_frame = cv2.resize(frame, (TRAIN_SIZE, TRAIN_SIZE))
                r = model.predict(infer_frame, conf=0.05, device=device, verbose=False)[0]
                boxes = [
                    ((int(x1 * fw), int(y1 * fh), int(x2 * fw), int(y2 * fh)), float(c))
                    for (x1, y1, x2, y2), c in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy())
                ]
                if person_model is not None and boxes:
                    pr = person_model.predict(frame, conf=0.3, classes=[0], device=device, verbose=False)[0]
                    persons = pr.boxes.xyxy.cpu().numpy()
                    boxes = [(b, c) for b, c in boxes if has_person(b, persons)]
                hist.append(max([c for _, c in boxes], default=0.0))
            shown_fps = 0.9 * shown_fps + 0.1 * (1.0 / max(1e-3, now - t_prev)); t_prev = now
        if frame is None:
            break
        try:
            raw_conf = cv2.getTrackbarPos("conf %", WIN)
            raw_k = cv2.getTrackbarPos("k de 16", WIN)
        except cv2.error:
            quit_all = True
            break
        if raw_conf < 0 or raw_k < 0:
            quit_all = True
            break
        conf = max(0.05, raw_conf / 100.0)
        k = max(1, raw_k)
        hits = sum(c >= conf for c in hist)
        alert = hits >= k
        if alert and not alert_prev and args.sound:
            play_alert_sound()
        alert_prev = alert

        view = frame.copy()
        h, w = view.shape[:2]
        color = (0, 0, 255) if alert else (0, 170, 0)
        for (x1, y1, x2, y2), c in boxes:
            if c >= conf:
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 3)
                cv2.putText(view, "%.2f" % c, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        bar = max(36, h // 14)
        cv2.rectangle(view, (0, 0), (w, bar), color, -1)
        text = ("VIOLENCE ALERT" if alert else "OK") + "   %d/%d frames >= %.2f (k=%d)" % (hits, len(hist), conf, k)
        cv2.putText(view, text, (10, int(bar * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, bar / 52.0, (255, 255, 255), 2)
        sq = max(10, w // 60)                                    # row of 16 squares = the last 16 sampled frames
        for i in range(WINDOW):
            x = 10 + i * (sq + 3)
            on = i < len(hist) and list(hist)[i] >= conf
            cv2.rectangle(view, (x, h - sq - 28), (x + sq, h - 28), (0, 0, 255) if on else (90, 90, 90), -1 if (on or i < len(hist)) else 1)
        cv2.putText(view, "%s | %.0f fps | q quit, n next, space pause%s" % (name, shown_fps, "  [PAUSED]" if paused else ""),
                    (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if args.record:
            if writer is None:
                writer = cv2.VideoWriter(os.path.expanduser(args.record), cv2.VideoWriter_fourcc(*"avc1"), 20.0, (w, h))
            writer.write(view)
        cv2.imshow(WIN, view)
        if paused:
            delay = 30
        elif is_camera:
            delay = 1
        else:
            elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
            delay = max(1, int(round(1000.0 / fps - elapsed_ms)))
        key = cv2.waitKey(delay) & 0xFF
        try:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                quit_all = True
                break
        except cv2.error:
            quit_all = True
            break
        if key == ord("q"):
            quit_all = True
            break
        if key == ord("n"):
            break
        if key == ord(" "):
            paused = not paused
    cap.release()
    idx += 1
    if is_camera and not quit_all and (frame is None):
        sys.exit("Camera stopped delivering frames.")
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
