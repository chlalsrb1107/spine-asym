"""
측정 화면 서버 — 카메라, RTMPose, 3세트 자동 촬영, 분석을 웹 화면에 연결

실행 (spine-asym 폴더에서)
  .venv/bin/python ui/server.py            → 브라우저에서 http://127.0.0.1:8000
  .venv/bin/python ui/server.py --demo     카메라 없이 가상 데이터로 화면만 확인
  옵션: --port 8000  --open (브라우저 자동 실행)

구조
  Engine 스레드가 카메라를 계속 켜 두고(예열 시간 유지) 측정 요청이 오면 auto_capture.run을 부른다.
  화면은 /api/status를 0.2초마다 읽고, 영상은 /stream.mjpg로 받는다.
  이 컴퓨터에서만 열린다(127.0.0.1). 사람 영상이 네트워크로 나가지 않게 하기 위해서다.

저장
  원본: data/<대상 ID>_stand_<시각>/     결과: results/<대상 ID>/<날짜_시각>_stand/result.json, sections.csv
  결과 형식은 docs/06_연결규격_초안.md를 따른다. 값의 좋고 나쁨을 나타내는 항목은 만들지 않는다.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
import subprocess
import webbrowser
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "camera_test"), HERE]
import analyze as an  # noqa: E402
import auto_capture as ac  # noqa: E402
import pose_test as pt  # noqa: E402

ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,19}")
RUN_RE = re.compile(r"\d{8}_\d{6}_(stand|bend)")
WARMUP_MIN = 20
WIN_MM, STEP_MM, DEPTH_WINDOW_MM = 100.0, 5.0, 200.0


# ---------------------------------------------------------------- 분석
def torso_roi(torso, z, intr, cal):
    """RGB에서 찾은 목·골반을 깊이 화면으로 옮겨 분석 영역을 정한다. 정중선 = 목과 골반 가운데의 평균 위치."""
    c, pts = cal["rgb"], {}
    for name in ("neck", "mid_hip"):
        x, y = torso[name]
        ray = np.array([(x - c.cx) / c.fx, (y - c.cy) / c.fy, 1.0]) * z
        p = np.linalg.inv(cal["R"]) @ (ray - cal["t"])
        pts[name] = (p[0] * intr["fx"] / p[2] + intr["cx"], p[1] * intr["fy"] / p[2] + intr["cy"])
    mid = (pts["neck"][0] + pts["mid_hip"][0]) / 2
    top, bottom = pts["neck"][1], pts["mid_hip"][1]
    pad = 0.08 * (bottom - top)
    half = (WIN_MM + 5) * intr["fx"] / z
    return mid, int(mid - half), int(mid + half), int(top + pad), int(bottom - pad)


def analyze_set(path, cal):
    """analyze.py의 profile(정자세 기준)과 같은 계산. 손으로 고르던 영역만 관절점으로 자동 지정한다."""
    mean = np.load(os.path.join(path, "depth_mean.npy")).astype(np.float64)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    intr = meta["intrinsics"]
    with open(os.path.join(path, "pose.csv"), encoding="utf-8") as f:
        dist = [float(r["dist_mm"]) for r in csv.DictReader(f) if r["ok"] == "1" and r["dist_mm"]]
    dist = float(np.median(dist))
    mid, x1, x2, y1, y2 = torso_roi(meta["torso_rgb_px"], dist, intr, cal)
    h, w = mean.shape
    mask = np.zeros(mean.shape, bool)
    mask[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)] = True
    valid = float(np.mean(mean[mask] > 0)) if mask.any() else 0.0
    mask &= (mean > 0) & (np.abs(mean - dist) < DEPTH_WINDOW_MM)
    X, Y, Z = an.to_points(mean, intr)
    P = np.c_[X[mask], Y[mask], Z[mask]]
    up = an.gravity_up(meta, None)
    if up is None:
        raise ValueError("IMU 값이 없어 중력 기준을 정할 수 없습니다.")
    fwd = np.array([0.0, 0.0, 1.0])
    n = -(fwd - np.dot(fwd, up) * up)  # 카메라 쪽 수평 방향
    n /= np.linalg.norm(n)
    if len(P) < 1000:
        raise ValueError("등 표면의 깊이가 부족합니다.")
    e1, e2 = an.frame_axes(n)
    hgt, lat, along = P @ n, P @ e1, P @ e2
    cols = np.abs(np.nonzero(mask)[1] - mid) <= 2
    if not cols.any():
        raise ValueError("정중선 위치에 깊이가 없습니다.")
    x0 = float(np.median(lat[cols]))
    if np.dot(e2, [0, 1, 0]) < 0:  # 위(목)에서 아래(골반)로 위치가 늘어나게
        along = -along
    lo, secs = along.min(), []
    for s0 in np.arange(lo, along.max(), STEP_MM):
        sel = (along >= s0) & (along < s0 + STEP_MM)
        sec = an.section_metrics(lat[sel], hgt[sel], x0, win=WIN_MM)
        if sec and sec["theta_vs"] is not None:
            secs.append((float(s0 - lo), sec))
    if len(secs) < 5:
        raise ValueError("단면을 충분히 만들지 못했습니다.")
    tv = np.array([s["theta_vs"] for _, s in secs])
    sm = np.array([np.median(tv[max(0, i - 1):i + 2]) for i in range(len(tv))])
    k = int(np.argmax(np.abs(sm)))
    med = lambda key: float(np.median([s[key] for _, s in secs if s[key] is not None]))  # noqa: E731
    num = lambda v: None if v is None else round(float(v), 2)  # noqa: E731
    grid = np.arange(5, 96, 10)  # 정중선에서 떨어진 거리마다 오른쪽 - 왼쪽 높이
    diff = []
    for _, s in secs:
        at = lambda c: s["bh"][np.abs(s["bu"] - c) <= 5]  # noqa: E731,B023
        diff.append([num(np.median(at(g)) - np.median(at(-g))) if len(at(g)) and len(at(-g)) else None for g in grid])
    q = meta["quality"]
    return dict(
        theta_vs_max_deg=num(sm[k]), theta_vs_pos_mm=num(secs[k][0]), dh_at_max_mm=num(secs[k][1]["dh"]),
        theta_eq_at_max_deg=num(secs[k][1]["theta_eq"]),
        theta_vs_median_deg=num(np.median(tv)), dh_median_mm=num(med("dh")), theta_eq_median_deg=num(med("theta_eq")),
        distance_mm=round(dist), valid_ratio=round(valid, 3), frames_used=q["frames_used"], frames=q["frames"],
        excluded_pct=q["excluded_pct"], sway_mm=q["max_move_mm"], tilt_deg=num(meta["tilt_down_deg"]), roll_deg=num(meta["roll_deg"]),
        profile=dict(pos_mm=[round(p, 1) for p, _ in secs], theta_vs_deg=[num(v) for v in tv], theta_vs_smoothed=[num(v) for v in sm],
                     dh_mm=[num(s["dh"]) for _, s in secs], theta_eq_deg=[num(s["theta_eq"]) for _, s in secs]),
        height_diff=dict(offset_mm=grid.tolist(), values_mm=diff))


def build_result(job, log, cal, warmup_min, demo, results_dir):
    """세트별 분석을 모아 result.json과 sections.csv로 저장."""
    sets = []
    for path in sorted(glob.glob(os.path.join(log["base"], "set*"))):
        no = int(os.path.basename(path)[3:])
        try:
            sets.append(dict(set=no, **analyze_set(path, cal)))
        except Exception as e:  # noqa: BLE001  한 세트의 분석이 안 돼도 나머지는 보여 준다
            sets.append(dict(set=no, error=str(e)))
    good = [s for s in sets if "error" not in s]
    summary = {}
    for key in ("theta_vs_max_deg", "dh_at_max_mm", "theta_eq_at_max_deg", "theta_vs_median_deg", "dh_median_mm", "theta_eq_median_deg"):
        v = [s[key] for s in good if s[key] is not None]
        summary[key] = round(statistics.mean(v), 2) if v else None
        summary[key.rsplit("_", 1)[0] + "_sd_" + key.rsplit("_", 1)[1]] = round(statistics.stdev(v), 2) if len(v) > 1 else None
    run_id = f"{job['started']:%Y%m%d_%H%M%S}_{job['posture']}"
    result = dict(
        schema_version="0.1", run_id=run_id, subject_id=job["subject_id"], posture=job["posture"], operator=job["operator"],
        measured_at=job["started"].astimezone().isoformat(timespec="seconds"), demo=demo, complete=log["finished"],
        device=dict(camera="가상 데이터" if demo else "Gemini 335L", resolution="848x480", warmup_min=round(warmup_min)),
        quality=dict(retakes=log["retakes"], attempts=log["attempts"], rules=log["rules"]),
        roi_source="pose_keypoints (검증 전)", sets=sets, summary=summary, sections_csv="sections.csv", raw_dir=os.path.basename(log["base"]))
    out = os.path.join(results_dir, job["subject_id"], run_id)
    os.makedirs(out)
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "sections.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        cols = ["pos_mm", "theta_vs_deg", "theta_vs_smoothed", "dh_mm", "theta_eq_deg"]
        w.writerow(["set"] + cols)
        for s in good:
            for row in zip(*(s["profile"][c] for c in cols)):
                w.writerow([s["set"], *row])
    return result


# ---------------------------------------------------------------- 안내 문구
def guide(i):
    """자세 결과 → (문구, 거리 안내, 조건별 충족 여부)."""
    why, dist = i["why"], i["dist"]
    seen = not ("low score" in why or "out of frame" in why)
    facing = seen and why not in ("left/right swapped", "turned sideways")
    checks = dict(landmarks=seen, facing=facing, distance=bool(i["ready"]), still=i["state"] == "GREEN")
    move = None
    if i["phase"] == "STEP":
        if i["saved"] >= 3:
            return "촬영이 끝났습니다. 편하게 계세요", None, checks
        return "한 걸음 나갔다가 다시 서 주세요", None, checks
    if not seen:
        text = "목부터 골반까지 화면에 들어오게 서 주세요"
    elif why == "left/right swapped":
        text = "뒤로 돌아 등을 보여 주세요"
    elif why == "turned sideways":
        text = "등이 카메라를 똑바로 향하게 서 주세요"
    elif not i["ready"]:
        if dist is None:
            text = "등까지의 거리를 재지 못했습니다"
        else:
            mm = round(dist - 700)
            move = dict(direction="closer" if mm > 0 else "away", mm=abs(mm))
            text = f"카메라 쪽으로 {abs(mm)} mm 가까이" if mm > 0 else f"카메라에서 {abs(mm)} mm 멀리"
    elif i["phase"] == "REC":
        text = "크게 움직였습니다. 처음 자세로 돌아와 주세요" if i["state"] == "RED" else "그대로 계세요. 촬영 중입니다"
    else:
        text = "좋습니다. 그대로 가만히 계세요"
    return text, move, checks


def overlay(i):
    """화면용 영상: 관절점과 연결선만 그린다. 글자는 웹 화면이 맡는다."""
    img = cv2.resize(i["img"], (1120, 630), interpolation=cv2.INTER_AREA)
    s = 1120 / i["img"].shape[1]
    p = {n: tuple(int(v * s) for v in i["kpts"][k]) for n, k in pt.POINTS.items() if i["scores"][k] >= 0.5}
    for a, b in (("L_shoulder", "R_shoulder"), ("L_hip", "R_hip"), ("neck", "mid_hip")):
        if a in p and b in p:
            cv2.line(img, p[a], p[b], (255, 255, 255), 2, cv2.LINE_AA)
    for q in p.values():
        cv2.circle(img, q, 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, q, 5, (189, 123, 0), -1, cv2.LINE_AA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


# ---------------------------------------------------------------- 측정 엔진
class Engine(threading.Thread):
    def __init__(self, demo, data_dir, results_dir):
        super().__init__(daemon=True)
        self.demo, self.data_dir, self.results_dir = demo, data_dir, results_dir
        self.lock, self.wake, self.stop_req = threading.Lock(), threading.Event(), threading.Event()
        self.job = self.jpeg = self.reader = self.opened = None
        self.frame_no, self.follow, self.viewer_t = 0, None, 0.0
        self.camera = dict(ok=False, message="카메라를 켜는 중입니다")
        self.st = dict(state="idle", message="")

    def start_job(self, job):
        with self.lock:
            if not self.camera["ok"] or self.job:
                return False
            self.job, self.jpeg = job, None
            self.stop_req.clear()
            self.st = dict(state="guide", message="자리를 잡아 주세요", set_no=1, sets=3, saved=0, count=0, frames=150)
        self.wake.set()
        return True

    def status(self):
        with self.lock:
            out, cam = dict(self.st), dict(self.camera)
            acc = self.reader.acc if self.reader else None
            minutes = (time.time() - self.opened) / 60 if self.opened else 0
        if acc:
            pitch, roll = ac.cam.tilt_deg(acc)
            cam.update(tilt_deg=round(pitch, 1), roll_deg=round(roll, 1))
        cam.update(warmup_min=round(minutes, 1), warmup_target_min=WARMUP_MIN)
        out.update(camera=cam, demo=self.demo, free_gb=round(shutil.disk_usage(self.data_dir).free / 1e9))
        return out

    def set_state(self, **kw):
        with self.lock:
            self.st = kw

    def hook(self, i):
        if self.follow:
            self.follow(i["phase"])
        text, move, checks = guide(i)
        state = {"REC": "capturing", "STEP": "step_out"}.get(i["phase"], "guide")
        jpg = overlay(i)
        last = i["last"]
        with self.lock:
            self.jpeg, self.frame_no = jpg, self.frame_no + 1
            self.st = dict(state=state, message=text, guide=move, checks=checks, distance_mm=None if i["dist"] is None else round(i["dist"]),
                           move_mm=None if i["move"] is None else round(i["move"], 1), out_of_range=i["state"] == "RED",
                           set_no=i["set_no"], sets=3, saved=i["saved"], count=i["count"], frames=150, retakes=i["fails"],
                           retake_reason=last["reason"] if last and not last["ok"] else "")
        return self.stop_req.is_set()

    def run(self):
        model = None
        while True:
            pipeline = None
            try:
                if self.demo:
                    import demo
                    source = demo.Demo()
                    read, model, cal, intr = source.read, source.model, demo.CAL, demo.INTR
                else:
                    model = model or pt.RTMPose(pt.MODEL, model_input_size=(192, 256), backend="onnxruntime", device="cpu")
                    source = None
                    pipeline, has_color, has_imu = ac.cam.start_pipeline(argparse.Namespace(res="848x480", fps=30))
                    if not (has_color and has_imu):
                        raise RuntimeError("컬러 영상 또는 IMU를 켜지 못했습니다")
                    p = pipeline.get_camera_param()
                    cal = dict(depth=p.depth_intrinsic, rgb=p.rgb_intrinsic, R=np.array(p.transform.rot).reshape(3, 3),
                               t=np.array(p.transform.transform).ravel())
                    intr = ac.cam.get_intrinsics(pipeline, 848, 480)
                    read = lambda: ac.cam.read_frames(pipeline)  # noqa: E731,B023
                reader = ac.Reader(read)
                reader.start()
                t0 = time.time()
                while reader.depth is None or reader.color is None:
                    if reader.error or time.time() - t0 > 10:
                        raise RuntimeError("카메라 영상을 받지 못했습니다")
                    time.sleep(0.05)
                with self.lock:
                    self.reader, self.opened, self.camera = reader, time.time(), dict(ok=True, message="연결됨")
                while True:
                    self.wake.wait(0.12)
                    if not self.job and time.time() - self.viewer_t < 1:
                        self.preview(reader)
                    if self.job:
                        self.wake.clear()
                        if source:
                            source.restart()
                            self.follow = source.follow
                        self.measure(read, model, cal, intr, reader)
                    if reader.error or time.time() - reader.t_any > 5:
                        raise RuntimeError("카메라 연결이 끊겼습니다")
            except (Exception, SystemExit) as e:  # noqa: BLE001
                print("카메라:", e, flush=True)
                with self.lock:
                    self.camera, self.opened = dict(ok=False, message=f"{e}. 다시 연결하는 중입니다"), None
                    if self.job:
                        self.job, self.st = None, dict(state="error", message=str(e))
                    old, self.reader = self.reader, None
                if old:
                    old.stop_flag = True
                    old.join(timeout=3)
                if pipeline:
                    try:
                        pipeline.stop()
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(3)

    def preview(self, reader):
        """대기 중 미리보기: 카메라 위치를 맞추기 위한 영상. 자세 모델은 돌리지 않고 저장도 하지 않는다."""
        img = reader.latest()[0]
        small = cv2.resize(img, (1120, 630), interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self.lock:
            if not self.job:
                self.jpeg, self.frame_no = jpg, self.frame_no + 1

    def measure(self, read, model, cal, intr, reader):
        job = self.job
        args = ac.parser().parse_args(["--label", f"{job['subject_id']}_{job['posture']}", "--out", self.data_dir, "--note", "ui"])
        try:
            log = ac.run(args, read, model, cal, intr, show=False, hook=self.hook, reader=reader)
            if log.get("stopped"):
                self.set_state(state="idle", message="측정을 중지했습니다")
            elif not log["sets_saved"]:
                self.set_state(state="error", message="3번 연속 자세가 벗어나 멈췄습니다. 서는 위치와 카메라 높이를 확인해 주세요")
            else:
                self.set_state(state="analyzing", message="결과를 계산하고 있습니다")
                res = build_result(job, log, cal, (time.time() - self.opened) / 60, self.demo, self.results_dir)
                self.set_state(state="done", message="측정을 마쳤습니다", subject_id=res["subject_id"], run_id=res["run_id"])
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print("측정:", repr(e), flush=True)
            self.set_state(state="error", message=str(e))
        finally:
            with self.lock:
                self.job = self.jpeg = None


# ---------------------------------------------------------------- 웹
def create_app(engine):
    app = Flask(__name__, static_folder=None)

    @app.before_request
    def local_only():  # 다른 사이트가 이 서버를 몰래 부르지 못하게
        if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        if request.method == "POST" and not request.is_json:
            abort(415)

    @app.get("/")
    def index():
        return send_file(os.path.join(HERE, "index.html"), max_age=0)

    @app.get("/fonts/<name>")
    def font(name):
        if name not in ("Regular.woff2", "Medium.woff2", "SemiBold.woff2", "Bold.woff2"):
            abort(404)
        return send_file(os.path.join(HERE, "fonts", name), mimetype="font/woff2", max_age=86400)

    @app.get("/logo.svg")
    def logo():
        return send_file(os.path.join(HERE, "logo.svg"))

    @app.get("/api/status")
    def status():
        return jsonify(engine.status())

    @app.post("/api/start")
    def start():
        d = request.get_json()
        sid, posture = str(d.get("subject_id", "")).strip(), d.get("posture", "stand")
        if not ID_RE.fullmatch(sid):
            return jsonify(error="대상 ID는 영문, 숫자, -, _ 로 20자까지 쓸 수 있습니다."), 400
        if posture != "stand":
            return jsonify(error="전굴 촬영은 아직 준비되지 않았습니다."), 400
        job = dict(subject_id=sid, posture=posture, operator=str(d.get("operator", ""))[:20], started=datetime.now())
        if not engine.start_job(job):
            return jsonify(error="카메라가 준비되지 않았거나 이미 측정 중입니다."), 409
        return jsonify(ok=True)

    @app.post("/api/stop")
    def stop():
        engine.stop_req.set()
        return jsonify(ok=True)

    @app.get("/stream.mjpg")
    def stream():
        def gen():
            seen, idle, head = -1, time.time(), b"--f\r\n"
            while time.time() - idle < 20:
                engine.viewer_t = time.time()
                with engine.lock:
                    jpg, no = engine.jpeg, engine.frame_no
                if jpg is None or no == seen:
                    time.sleep(0.02)
                    continue
                seen, idle = no, time.time()
                # 끝 경계를 바로 붙여 보내야 브라우저가 한 장을 다 받은 것으로 알고 온전히 그린다
                yield head + b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n--f\r\n"
                head = b""
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f", headers={"Cache-Control": "no-store"})

    def run_dir(sid, run_id):
        if not (ID_RE.fullmatch(sid) and RUN_RE.fullmatch(run_id)):
            abort(404)
        path = os.path.join(engine.results_dir, sid, run_id)
        return path if os.path.isdir(path) else abort(404)

    @app.get("/api/results")
    def results():
        rows = []
        paths = glob.glob(os.path.join(glob.escape(engine.results_dir), "*", "*", "result.json"))
        for p in sorted(paths, key=lambda q: os.path.basename(os.path.dirname(q)), reverse=True)[:30]:
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            rows.append({k: r.get(k) for k in ("subject_id", "run_id", "posture", "measured_at", "complete")} | dict(sets=len(r["sets"])))
        return jsonify(rows)

    @app.get("/api/results/<sid>/<run_id>")
    def result(sid, run_id):
        return send_file(os.path.join(run_dir(sid, run_id), "result.json"), max_age=0)

    @app.get("/api/results/<sid>/<run_id>/sections.csv")
    def sections(sid, run_id):
        return send_file(os.path.join(run_dir(sid, run_id), "sections.csv"), as_attachment=True, download_name=f"{sid}_{run_id}_sections.csv")

    return app


def open_window(url):
    """주소창이 없는 앱 창으로 화면을 가득 채워 연다. 크로미움이 없으면 기본 브라우저로 연다."""
    exe = next(filter(None, map(shutil.which, ("chromium-browser", "chromium", "google-chrome"))), None)
    if exe:
        subprocess.Popen([exe, f"--app={url}", "--start-maximized"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser(description="체간 비대칭 측정 화면 서버")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--demo", action="store_true", help="카메라 없이 가상 데이터 (저장은 임시 폴더)")
    ap.add_argument("--open", action="store_true", help="브라우저 자동 실행")
    args = ap.parse_args()
    base = tempfile.mkdtemp(prefix="spine_demo_") if args.demo else ROOT
    dirs = [os.path.join(base, d) for d in ("data", "results")]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    engine = Engine(args.demo, *dirs)
    engine.start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"{url} {'(가상 데이터)' if args.demo else ''}  종료: Ctrl+C", flush=True)
    if args.open:
        threading.Timer(1.5, open_window, [url]).start()
    create_app(engine).run("127.0.0.1", args.port, threaded=True)


if __name__ == "__main__":
    main()
