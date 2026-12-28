"""
RTMPose 시험 스크립트 — 어깨·골반이 화면에 다 들어왔는지 확인

사용법
  .venv/bin/python camera_test/pose_test.py                                    (카메라 실시간, Q = 종료)
  .venv/bin/python camera_test/pose_test.py --video data/<label>/set1/color.mp4
  .venv/bin/python camera_test/pose_test.py --image 사진.png --save 결과.png
  옵션: --box x1,y1,x2,y2 (분석 영역, 기본 = 화면 전체)  --thr 0.5  --front (앞모습)
        --csv 결과.csv  --no-window  --max 100 (프레임 수 제한)
        --log 이름 (소리로 알림 + data/pose_이름_시각/ 에 결과 영상과 표 저장)

테두리 색 (조건을 만족하고 1초 동안 가만히 있으면 감시 시작)
  초록 = 촬영 가능 (작은 흔들림은 나중에 계산으로 보정) | 빨강 = 거리·관절 조건을 벗어났거나 크게 움직임
  빨강이 3초 이어지면 처음(WAIT)으로 돌아가 기준을 다시 잡는다.

원리
  RTMPose는 '사람 영역' 안에서 관절을 찾는다(탑다운). 한 명이 정해진 자리에 서므로
  사람 검출기를 쓰지 않고 영역을 직접 넣는다. 머리가 잘려도 시도할 수 있다.
  READY = 다섯 점(목, 양 어깨, 양 골반)의 점수가 기준 이상 + 화면 안 + 좌우가 안 바뀜 + 옆으로 안 돌아섬
          + 등 가운데까지 700 ± 30 mm (카메라 실시간일 때만. 동영상·사진에는 깊이가 없음).
  거리: 깊이 점들을 RGB 화면으로 옮긴 뒤, 어깨·골반 네 점의 가운데 둘레에서 중앙값을 구한다.
  --thr 0.5는 임시값이다. 우리 뒷모습·전굴 영상으로 정해야 한다.
  관절점은 '어디를 볼지'만 정한다. 각도·높이차 계산에는 쓰지 않는다.
"""
import argparse
import csv
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
import wave

import cv2
import numpy as np
from rtmlib import RTMPose

MODEL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
         "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip")
# Halpe 26점 중 쓰는 점. L/R은 대상자 기준 왼쪽/오른쪽
POINTS = {"L_shoulder": 5, "R_shoulder": 6, "L_hip": 11, "R_hip": 12, "neck": 18, "mid_hip": 19}
NEED = ("neck", "L_shoulder", "R_shoulder", "L_hip", "R_hip")
MARGIN_PX = 5
MIN_WIDTH_RATIO = 0.4  # 어깨 폭 / 목~골반 길이. 작으면 몸을 옆으로 돌린 것 (임시값)
HOLD_S = 1.0  # READY가 이만큼 이어져야 '준비 완료'


def judge(kpts, scores, shape, thr, front):
    """READY 여부와 이유. 뒷모습이면 대상자의 왼쪽이 화면 왼쪽에 있어야 한다."""
    h, w = shape[:2]
    for name in NEED:
        x, y = kpts[POINTS[name]]
        if scores[POINTS[name]] < thr:
            return False, f"{name} low score"
        if not (MARGIN_PX <= x < w - MARGIN_PX and MARGIN_PX <= y < h - MARGIN_PX):
            return False, f"{name} out of frame"
    for a, b in (("L_shoulder", "R_shoulder"), ("L_hip", "R_hip")):
        left_first = kpts[POINTS[a]][0] < kpts[POINTS[b]][0]
        if left_first == front:
            return False, "left/right swapped"
    width = np.linalg.norm(kpts[POINTS["L_shoulder"]] - kpts[POINTS["R_shoulder"]])
    length = np.linalg.norm(kpts[POINTS["neck"]] - kpts[POINTS["mid_hip"]])
    if width < MIN_WIDTH_RATIO * length:
        return False, "turned sideways"
    return True, "OK"


def back_distance(depth, cal, kpts, scores, thr):
    """등 가운데까지 거리(mm). 관절이 안 잡혔거나 깊이가 부족하면 None."""
    if any(scores[POINTS[n]] < thr for n in NEED):
        return None
    quad = np.array([kpts[POINTS[n]] for n in NEED if n != "neck"])
    center = quad.mean(axis=0)
    radius = 0.15 * np.linalg.norm(kpts[POINTS["neck"]] - kpts[POINTS["mid_hip"]])
    d, c, step = cal["depth"], cal["rgb"], 4  # 4화소마다 하나씩만 써도 충분
    z = depth[::step, ::step]
    v, u = np.nonzero(z > 0)
    z = z[v, u]
    pts = np.stack([(u * step - d.cx) * z / d.fx, (v * step - d.cy) * z / d.fy, z], axis=1)
    pts = pts @ cal["R"].T + cal["t"]  # 깊이 카메라 좌표 → RGB 카메라 좌표
    front = pts[:, 2] > 0
    pts, z = pts[front], z[front]
    x = c.fx * pts[:, 0] / pts[:, 2] + c.cx
    y = c.fy * pts[:, 1] / pts[:, 2] + c.cy
    near = np.hypot(x - center[0], y - center[1]) < radius
    return float(np.median(z[near])) if near.sum() >= 20 else None


def judge_distance(dist, target, tol):
    if dist is None:
        return False, "no depth on back"
    if dist > target + tol:
        return False, f"too far, {dist - target:.0f} mm closer"
    if dist < target - tol:
        return False, f"too close, {target - dist:.0f} mm away"
    return True, "OK"


class Guard:
    """준비 완료 후 움직임 감시. 기준 = 가만히 있는 1초 동안의 몸통 중심(가로, 세로, 거리) 중앙값."""
    STILL_MM, STOP_MM, RESET_S = 10.0, 30.0, 3.0  # 기준 잡을 때 허용 움직임, 빨강 기준, 초기화 시간 (임시값)

    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self.ref, self.move, self.red_since = "WAIT", None, None, None
        self.hist = []

    def update(self, now, ready, center_mm):
        """center_mm: 몸통 중심 (3,) 또는 None(깊이 없는 파일). 반환: WAIT/GREEN/RED"""
        if self.state == "WAIT":
            if not ready:
                self.hist = []
                return self.state
            self.hist.append((now, center_mm))
            if now - self.hist[0][0] >= HOLD_S:
                pts = [c for _, c in self.hist if c is not None]
                self.ref = np.median(pts, axis=0) if pts else None
                if pts and np.linalg.norm(np.array(pts) - self.ref, axis=1).max() > self.STILL_MM:
                    self.hist.pop(0)  # 아직 움직이는 중이면 기준을 잡지 않고 계속 기다림
                    return self.state
                self.state, self.hist, self.move = "GREEN", [], 0.0
            return self.state
        self.move = None
        if center_mm is not None and self.ref is not None:
            self.hist = (self.hist + [center_mm])[-3:]  # 3장 중앙값으로 관절점 떨림을 줄임
            self.move = float(np.linalg.norm(np.median(self.hist, axis=0) - self.ref))
        if not ready or (self.move or 0) > self.STOP_MM:
            self.state = "RED"
            self.red_since = now if self.red_since is None else self.red_since
            if now - self.red_since >= self.RESET_S:
                self.reset()
        else:
            self.red_since = None
            self.state = "GREEN"
        return self.state


def torso_center_mm(kpts, dist, cal):
    """어깨·골반 네 점의 가운데를 mm 좌표로."""
    if dist is None:
        return None
    x, y = np.mean([kpts[POINTS[n]] for n in NEED if n != "neck"], axis=0)
    c = cal["rgb"]
    return np.array([(x - c.cx) * dist / c.fx, (y - c.cy) * dist / c.fy, dist])


BORDER = {"GREEN": (0, 255, 0), "RED": (0, 0, 255)}


def draw(img, kpts, scores, ready, why, ms, thr, dist, state="WAIT", move=None):
    s = max(img.shape[1] / 1280, 0.5)
    for name, i in POINTS.items():
        p = tuple(int(v) for v in kpts[i])
        col = (0, 255, 0) if scores[i] >= thr else (0, 0, 255)
        cv2.circle(img, p, int(7 * s), col, -1)
        cv2.putText(img, f"{name} {scores[i]:.2f}", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, col, 2)
    col = BORDER.get(state, (0, 255, 0) if ready else (0, 200, 255))
    word = {"GREEN": "READY", "RED": "STOP"}.get(state, "HOLD" if ready else "WAIT")
    cv2.putText(img, f"{word}: {why} | pose {ms:.0f} ms", (int(35 * s), int(60 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, col, 2)
    cv2.putText(img, f"{dist:.0f} mm" if dist else "--- mm", (int(35 * s), int(140 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2 * s, col, int(5 * s) + 1)
    if move is not None:
        cv2.putText(img, f"move {move:.0f} mm", (int(35 * s), int(190 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, col, 2)
    if state in BORDER:  # 멀리서도 보이는 색 테두리
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), col, int(40 * s))
    return img


def make_beep(path, freqs):
    """짧은 알림음 wav 만들기."""
    rate = 44100
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        for hz in freqs:
            f.writeframes(b"".join(struct.pack("<h", int(20000 * math.sin(2 * math.pi * hz * k / rate)))
                                   for k in range(int(rate * 0.25))))


def play(path):
    player = shutil.which("paplay") or shutil.which("aplay")
    if player:
        subprocess.Popen([player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def source(args):
    """(BGR 영상, 깊이 mm, 카메라 보정값)을 하나씩 내보낸다. 파일이면 깊이는 None."""
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"사진을 읽지 못했습니다: {args.image}")
        yield img, None, None
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"동영상을 열지 못했습니다: {args.video}")
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img, None, None
        cap.release()
    else:
        import capture as cam  # 카메라를 쓸 때만 필요
        pipeline, has_color, _ = cam.start_pipeline(argparse.Namespace(res="848x480", fps=30))
        try:
            if not has_color:
                raise SystemExit("컬러 영상이 없습니다.")
            last = time.time()
            cal = depth = None
            while True:
                z, img, _ = cam.read_frames(pipeline)
                depth = z if z is not None else depth
                if img is not None and depth is not None:
                    if cal is None:
                        p = pipeline.get_camera_param()
                        cal = dict(depth=p.depth_intrinsic, rgb=p.rgb_intrinsic,
                                   R=np.array(p.transform.rot).reshape(3, 3), t=np.array(p.transform.transform).ravel())
                        if (depth.shape[1], img.shape[1]) != (cal["depth"].width, cal["rgb"].width):
                            raise SystemExit("영상 크기와 카메라 보정값의 크기가 다릅니다.")
                    last = time.time()
                    yield img, depth, cal
                elif time.time() - last > 10:
                    raise SystemExit("10초 동안 컬러·깊이 영상을 받지 못했습니다.")
        finally:
            pipeline.stop()


def main():
    ap = argparse.ArgumentParser(description="RTMPose 어깨·골반 검출 시험")
    ap.add_argument("--video")
    ap.add_argument("--image")
    ap.add_argument("--box", help="분석 영역 x1,y1,x2,y2 (화소)")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--dist", type=float, default=700, help="목표 거리 mm")
    ap.add_argument("--tol", type=float, default=30, help="거리 허용 범위 mm")
    ap.add_argument("--no-dist", action="store_true", help="거리는 표시만 하고 조건에서 뺌")
    ap.add_argument("--front", action="store_true", help="앞모습일 때 (좌우 검사 방향이 반대)")
    ap.add_argument("--csv")
    ap.add_argument("--save", help="마지막 결과 그림 저장")
    ap.add_argument("--log", help="소리 알림 + 결과 영상·표 저장 이름")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--no-window", dest="window", action="store_false")
    args = ap.parse_args()

    box = [[float(v) for v in args.box.split(",")]] if args.box else []
    model = RTMPose(MODEL, model_input_size=(192, 256), backend="onnxruntime", device="cpu")
    rows, times, n_ready, view = [], [], 0, None
    out = video = None
    guard, prev = Guard(), "WAIT"
    if args.log:
        out = os.path.join("data", f"pose_{args.log}_{time.strftime('%m%d_%H%M%S')}")
        os.makedirs(out)
        args.csv = args.csv or os.path.join(out, "result.csv")
        tmp = tempfile.mkdtemp()
        up, down = os.path.join(tmp, "up.wav"), os.path.join(tmp, "down.wav")
        make_beep(up, (880, 1320))
        make_beep(down, (330,))
    if args.window:
        cv2.namedWindow("pose_test", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("pose_test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    t0 = time.time()
    frames = source(args)
    try:
        for i, (img, depth, cal) in enumerate(frames):
            t = time.perf_counter()
            kpts, scores = model(img, box)
            ms = (time.perf_counter() - t) * 1000
            kpts, scores = kpts[0], scores[0]
            ready, why = judge(kpts, scores, img.shape, args.thr, args.front)
            dist = None
            if depth is not None:
                dist = back_distance(depth, cal, kpts, scores, args.thr)
                if ready and not args.no_dist:
                    ready, why = judge_distance(dist, args.dist, args.tol)
            times.append(ms)
            n_ready += ready
            now = time.time() - t0
            state = guard.update(now, ready, torso_center_mm(kpts, dist, cal) if cal else None)
            move = guard.move
            if state != prev:
                print(f"{now:6.1f}초  {prev} -> {state}  ({why}{'' if move is None else f', 움직임 {move:.0f} mm'})")
                if args.log and "RED" == state:
                    play(down)
                elif args.log and prev in ("WAIT", "RED") and state != "WAIT":
                    play(up)
                prev = state
            rows.append([i, round(now, 2), int(ready), why, round(ms, 1), "" if dist is None else round(dist, 1),
                         state, "" if move is None else round(move, 1)]
                        + [round(float(v), 3) for k in POINTS.values() for v in (*kpts[k], scores[k])])
            view = draw(img.copy(), kpts, scores, ready, why, ms, args.thr, dist, state, move)
            if args.log:
                small = cv2.resize(view, (960, int(960 * view.shape[0] / view.shape[1]) // 2 * 2))
                cv2.putText(small, f"{now:.1f} s", (10, small.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                if video is None:
                    video = cv2.VideoWriter(os.path.join(out, "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8,
                                            (small.shape[1], small.shape[0]))
                video.write(small)
            if args.window:
                cv2.imshow("pose_test", view)
                if cv2.waitKey(0 if args.image else 1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
            if args.max and i + 1 >= args.max:
                break
    finally:
        frames.close()
        if video is not None:
            video.release()
        cv2.destroyAllWindows()
    if not rows:
        raise SystemExit("처리한 영상이 없습니다.")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "t_s", "ready", "reason", "ms", "dist_mm", "state", "move_mm"] + [f"{n}_{c}" for n in POINTS for c in ("x", "y", "score")])
            wr.writerows(rows)
    if args.save:
        cv2.imwrite(args.save, view)
    if out:
        print(f"저장: {out}")
    n = len(rows)
    print(f"{n}프레임 | READY {n_ready} ({100 * n_ready / n:.0f}%) | 모델 중앙값 {np.median(times):.1f} ms"
          f" | 전체 {n / (time.time() - t0):.1f} fps")


if __name__ == "__main__":
    main()
