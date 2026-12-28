"""
3세트 자동 촬영 — RTMPose로 준비를 확인하고, 5초씩 깊이를 저장

사용법 (spine-asym 폴더에서)
  .venv/bin/python camera_test/auto_capture.py --label stand_minkyu            (뒷모습)
  .venv/bin/python camera_test/auto_capture.py --label test_front --front      (앞모습 연습)
  옵션: --sets 3  --frames 150  --dist 700  --tol 30  --thr 0.5     Q = 중단

흐름
  WAIT  조건(관절 5점, 거리)을 만족하고 1초 가만히 있으면 → 삐삑, 촬영 시작
  REC   모든 깊이 프레임과 시각을 모음. 초록 = 좋음, 빨강 = 크게 벗어남
  판정  빨강 20% 이하 + 1초 미만 → 그 프레임만 빼고 저장 / 넘으면 그 세트 재촬영 (3번 연속 실패 시 중단)
  STEP  한 걸음 나갔다 다시 서기 → 기준 자세를 새로 잡고 다음 세트

저장 (data/<label>_<시각>/)
  setN/  capture.py와 같은 형식이라 analyze.py로 바로 분석. depth_mean은 제외 프레임을 뺀 평균
         depth_raw.npz(전체 프레임), frames.csv(프레임별 시각·사용 여부), pose.csv(움직임), meta.json(품질)
  session.json  세트별 결과와 재촬영 기록

원리
  카메라는 초당 약 24~30장, 자세 모델은 약 8장이라 따로 돌린다(스레드).
  깊이 프레임은 시각이 가장 가까운 자세 결과로 사용 여부를 정한다.
  제외 여부는 움직임과 거리만 보고 정한다. θ, Δh는 보지 않는다.
  작은 흔들림의 보정 계산은 여기에 없다. 저장한 전체 프레임으로 나중에 한다.
"""
import argparse
import csv
import json
import os
import tempfile
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import capture as cam
import pose_test as pt

MAX_BAD_RATIO, MAX_BAD_S, MAX_FAIL = 0.20, 1.0, 3  # 임시값
LEAVE_S = 1.0          # 이만큼 자리를 벗어나야 '나갔다 옴'으로 인정
MIN_FPS = 10           # 이보다 느리면 촬영 시간 초과로 실패


class Reader(threading.Thread):
    """카메라를 쉬지 않고 읽는다. 녹화 중에는 모든 깊이 프레임을 모은다."""

    def __init__(self, read):
        super().__init__(daemon=True)
        self.read, self.lock, self.stop_flag = read, threading.Lock(), False
        self.depth = self.color = self.acc = self.error = None
        self.t_color = self.t_any = time.time()
        self.rec, self.limit = None, 0

    def run(self):
        try:
            while not self.stop_flag:
                z, img, acc = self.read()
                now = time.time()
                with self.lock:
                    if z is not None:
                        self.depth = z
                        self.t_any = now
                    if img is not None:
                        self.color, self.t_color = img, now
                    if acc is not None:
                        self.acc = acc
                    if self.rec is not None:
                        if z is not None and len(self.rec["z"]) < self.limit:
                            self.rec["z"].append(np.round(z).astype(np.uint16))
                            self.rec["t"].append(now)
                        if acc is not None:
                            self.rec["imu"].append((now, *acc))
        except Exception as e:  # noqa: BLE001
            self.error = e

    def latest(self):
        with self.lock:
            return self.color, self.depth, self.t_color

    def start_rec(self, n):
        with self.lock:
            self.rec, self.limit = dict(z=[], t=[], imu=[]), n

    def count(self):
        with self.lock:
            return len(self.rec["z"]) if self.rec else 0

    def stop_rec(self):
        with self.lock:
            rec, self.rec = self.rec, None
        return rec


def evaluate(frame_t, poses, ref, stop_mm):
    """프레임별 사용 여부와 품질. poses = [(시각, 조건 만족, 몸통 중심 mm 또는 None), ...]"""
    frame_t = np.asarray(frame_t)
    pose_t = np.array([p[0] for p in poses])
    centers = np.array([p[2] if p[2] is not None else [np.nan] * 3 for p in poses], float)
    move = np.full(len(poses), np.nan)
    for i in range(len(poses)):
        near = centers[max(i - 1, 0):i + 2]  # 앞뒤 3개 중앙값: 관절점 떨림을 줄임
        near = near[~np.isnan(near[:, 0])]
        if len(near) and not np.isnan(centers[i, 0]):
            move[i] = np.linalg.norm(np.median(near, axis=0) - ref)
    bad_pose = np.array([not p[1] for p in poses]) | (np.nan_to_num(move) > stop_mm)
    used = ~bad_pose[np.abs(frame_t[:, None] - pose_t[None]).argmin(axis=1)]
    gap = float(np.median(np.diff(frame_t))) if len(frame_t) > 1 else 0.0
    longest = start = None
    for i, u in enumerate(list(used) + [True]):
        if not u and start is None:
            start = i
        elif u and start is not None:
            longest = max(longest or 0.0, float(frame_t[i - 1] - frame_t[start]) + gap)
            start = None
    ratio = float(np.mean(~used))
    longest = longest or 0.0
    reason = ("" if ratio <= MAX_BAD_RATIO and longest < MAX_BAD_S else
              f"제외 {100 * ratio:.0f}%, 가장 긴 이탈 {longest:.1f}초")
    ok_move = move[~bad_pose & ~np.isnan(move)]
    return used, move, dict(
        ok=not reason, reason=reason, frames=len(used), frames_used=int(used.sum()),
        excluded_pct=round(100 * ratio, 1), longest_out_s=round(longest, 2),
        max_move_mm=round(float(np.nanmax(move)), 1) if not np.isnan(move).all() else None,
        median_move_used_mm=round(float(np.median(ok_move)), 1) if len(ok_move) else None,
        duration_s=round(float(frame_t[-1] - frame_t[0]), 2),
        depth_fps=round((len(frame_t) - 1) / max(float(frame_t[-1] - frame_t[0]), 1e-6), 1))


def save_set(outdir, rec, used, move, poses, quality, intr, color, args, torso=None):
    """capture.py와 같은 파일 이름으로 저장."""
    os.makedirs(outdir)
    raw, t0 = np.stack(rec["z"]), rec["t"][0]
    s1 = np.zeros(raw.shape[1:], np.float64)
    s2, count = np.zeros_like(s1), np.zeros(raw.shape[1:], np.int16)
    for z in raw[used]:
        v = z.astype(np.float64)
        s1 += v
        s2 += v * v
        count += z > 0
    n = np.maximum(count, 1)
    mean = (s1 / n).astype(np.float32)
    std = np.sqrt(np.clip(s2 / n - (s1 / n) ** 2, 0, None)).astype(np.float32)
    np.save(os.path.join(outdir, "depth_mean.npy"), mean)
    np.save(os.path.join(outdir, "depth_std.npy"), std)
    np.save(os.path.join(outdir, "depth_valid.npy"), count)
    np.savez(os.path.join(outdir, "depth_raw.npz"), raw=raw)  # 압축하면 오래 걸려 그대로 저장
    cv2.imwrite(os.path.join(outdir, "depth_view.png"), cam.depth_view(mean))
    cv2.imwrite(os.path.join(outdir, "color.png"), color)

    def table(name, head, rows):
        with open(os.path.join(outdir, name), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)
    table("frames.csv", ["frame", "t_s", "used"], [[i, round(t - t0, 4), int(u)] for i, (t, u) in enumerate(zip(rec["t"], used))])
    table("pose.csv", ["t_s", "ok", "x_mm", "y_mm", "dist_mm", "move_mm"],
          [[round(p[0] - t0, 3), int(p[1])] + (["", "", ""] if p[2] is None else [round(float(c), 1) for c in p[2]])
           + ["" if np.isnan(m) else round(float(m), 1)] for p, m in zip(poses, move)])
    table("imu.csv", ["t_s", "ax", "ay", "az"], [[round(r[0] - t0, 3), *r[1:]] for r in rec["imu"]])
    acc = np.mean([r[1:] for r in rec["imu"]], axis=0).tolist() if rec["imu"] else None
    h, w = mean.shape
    c = mean[h // 2 - 5:h // 2 + 6, w // 2 - 5:w // 2 + 6]
    c = c[c > 0]
    enough = count > used.sum() // 2
    meta = dict(
        label=args.label, time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), frames=len(raw), raw_frames=len(raw),
        width=w, height=h, intrinsics=intr, accel_mean=acc,
        tilt_down_deg=cam.tilt_deg(acc)[0] if acc else None, roll_deg=cam.tilt_deg(acc)[1] if acc else None,
        center_mm=float(np.median(c)) if c.size else None, fill_pct=float(100 * np.mean(count > 0)),
        temporal_std_median_mm=float(np.median(std[enough])) if enough.any() else None,
        note=args.note, view="front" if args.front else "back", quality=quality, torso_rgb_px=torso)
    with open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def run(args, read, model, cal, intr, show=True, hook=None, reader=None):
    """촬영 흐름. 반환: session 기록(dict).
    hook(정보 dict): 자세 결과가 나올 때마다 호출. True를 돌려주면 중단 (UI 서버용).
    reader: 이미 돌고 있는 Reader를 쓸 때 (끝나도 멈추지 않음)."""
    base = os.path.join(args.out, f"{args.label}_{time.strftime('%m%d_%H%M%S')}")
    os.makedirs(base)
    tmp = tempfile.TemporaryDirectory()
    sound = {k: os.path.join(tmp.name, k + ".wav") for k in ("go", "bad", "done")}
    pt.make_beep(sound["go"], (880, 1320))
    pt.make_beep(sound["bad"], (330, 330))
    pt.make_beep(sound["done"], (1320, 1320, 1320))
    log = dict(base=base, label=args.label, view="front" if args.front else "back", sets_target=args.sets,
               rules=dict(max_bad_ratio=MAX_BAD_RATIO, max_bad_s=MAX_BAD_S, stop_mm=pt.Guard.STOP_MM,
                          still_mm=pt.Guard.STILL_MM, dist_mm=args.dist, tol_mm=args.tol, score_thr=args.thr),
               attempts=[], finished=False)
    own_reader = reader is None
    if own_reader:
        reader = Reader(read)
        reader.start()
    guard, phase, done, fails = pt.Guard(), "WAIT", 0, 0
    rec_kpts = []
    poses, rec_color, left_since, last_t, t_rec, message = [], None, None, 0.0, 0.0, ""
    if show:
        cv2.namedWindow("auto_capture", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("auto_capture", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    print(f"저장 위치: {base}\n[1/{args.sets}세트] 자리를 잡고 가만히 서세요.")
    try:
        while done < args.sets and fails < MAX_FAIL:
            if reader.error:
                raise reader.error
            if time.time() - reader.t_any > 10:
                raise SystemExit("10초 동안 깊이 영상을 받지 못했습니다. 카메라 연결을 확인하세요.")
            img, depth, t_img = reader.latest()
            if img is None or depth is None or t_img == last_t:
                time.sleep(0.005)
                continue
            last_t = t_img
            tic = time.perf_counter()
            kpts, scores = model(img)
            kpts, scores = kpts[0], scores[0]
            ms = (time.perf_counter() - tic) * 1000
            ready, why = pt.judge(kpts, scores, img.shape, args.thr, args.front)
            dist = pt.back_distance(depth, cal, kpts, scores, args.thr)
            if ready:
                ready, why = pt.judge_distance(dist, args.dist, args.tol)
            center = pt.torso_center_mm(kpts, dist, cal)
            state = "WAIT"

            if phase == "STEP":  # 다음 세트 전에 자리를 벗어났는지 확인
                left_since = None if ready else (left_since or t_img)
                if left_since and t_img - left_since >= LEAVE_S:
                    phase, guard = "WAIT", pt.Guard()
                    message = ""
                    print(f"[{done + 1}/{args.sets}세트] 다시 자리를 잡고 가만히 서세요.")
            elif phase == "WAIT":
                state = guard.update(t_img, ready, center)
                if state == "GREEN":
                    reader.start_rec(args.frames)
                    phase, poses, rec_color, t_rec, message = "REC", [(t_img, ready, center)], img, time.time(), ""
                    rec_kpts = [kpts]
                    pt.play(sound["go"])
                    print("  촬영 시작")
            elif phase == "REC":
                state = guard.update(t_img, ready, center)
                poses.append((t_img, ready, center))
                if ready:
                    rec_kpts.append(kpts)
                full = reader.count() >= args.frames and t_img >= reader.rec["t"][-1]
                too_long = time.time() - t_rec > args.frames / MIN_FPS
                gave_up = guard.red_since is not None and t_img - guard.red_since >= MAX_BAD_S
                if full or too_long or gave_up:
                    ref = guard.ref
                    rec = reader.stop_rec()
                    if len(rec["z"]) < 2:
                        raise SystemExit("촬영 중 깊이 프레임을 받지 못했습니다.")
                    used, move, q = evaluate(rec["t"], poses, ref, guard.STOP_MM)
                    if len(rec["z"]) < args.frames:
                        q["ok"] = False
                        q["reason"] = "1초 이상 벗어남" if gave_up else f"시간 초과 ({len(rec['z'])}장만 받음)"
                    log["attempts"].append(dict(set=done + 1, time=datetime.now().strftime("%H:%M:%S"), **q))
                    if q["ok"]:
                        done, fails = done + 1, 0
                        save_set(os.path.join(base, f"set{done}"), rec, used, move, poses, q, intr, rec_color, args,
                                 {n: np.median([k[i] for k in rec_kpts], axis=0).round(1).tolist() for n, i in pt.POINTS.items()})
                        pt.play(sound["done"])
                        print(f"  {done}세트 저장: {q['frames_used']}/{q['frames']}장 사용, 최대 움직임 {q['max_move_mm']} mm, {q['depth_fps']} fps")
                        phase, left_since = "STEP", None
                        message = f"SET {done} SAVED - step out and come back"
                        if done < args.sets:
                            print("  한 걸음 나갔다가 다시 서세요.")
                    else:
                        fails += 1
                        pt.play(sound["bad"])
                        print(f"  재촬영 ({fails}/{MAX_FAIL}): {q['reason']}")
                        phase, guard, message = "WAIT", pt.Guard(), f"RETAKE {fails}/{MAX_FAIL}"
                    del rec
            if hook and hook(dict(img=img, kpts=kpts, scores=scores, ready=ready, why=why, dist=dist, state=state,
                                  phase=phase, set_no=min(done + 1, args.sets), saved=done, fails=fails,
                                  count=reader.count() if phase == "REC" else 0, move=guard.move,
                                  last=log["attempts"][-1] if log["attempts"] else None)):
                log["stopped"] = True
                break
            if show:
                view = pt.draw(img.copy(), kpts, scores, ready, why, ms, args.thr, dist, state, guard.move)
                text = f"set {min(done + 1, args.sets)}/{args.sets}  {phase}"
                if phase == "REC":
                    text += f"  {reader.count()}/{args.frames}"
                h = view.shape[0]
                cv2.putText(view, text, (40, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
                cv2.putText(view, message, (40, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
                cv2.imshow("auto_capture", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    print("사용자가 중단했습니다.")
                    break
        if fails >= MAX_FAIL:
            print("3번 연속 실패해서 멈췄습니다. 자세와 카메라 위치를 확인하세요.")
        log["finished"] = done >= args.sets
        time.sleep(0.8)  # 마지막 알림음이 끝날 시간
    finally:
        if own_reader:
            reader.stop_flag = True
            reader.join(timeout=3)
        else:
            reader.stop_rec()
        log["sets_saved"] = done
        log["retakes"] = sum(not a["ok"] for a in log["attempts"])
        with open(os.path.join(base, "session.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        if show:
            cv2.destroyAllWindows()
        tmp.cleanup()
    print(f"끝: {done}/{args.sets}세트 저장, 재촬영 {log['retakes']}번 | {base}")
    return log


def parser():
    ap = argparse.ArgumentParser(description="RTMPose 준비 확인 + 3세트 자동 깊이 촬영")
    ap.add_argument("--label", required=True)
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--front", action="store_true", help="앞모습일 때")
    ap.add_argument("--dist", type=float, default=700)
    ap.add_argument("--tol", type=float, default=30)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--res", default="848x480")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="data")
    ap.add_argument("--note", default="")
    return ap


def main():
    args = parser().parse_args()
    model = pt.RTMPose(pt.MODEL, model_input_size=(192, 256), backend="onnxruntime", device="cpu")
    pipeline, has_color, has_imu = cam.start_pipeline(args)
    try:
        if not has_color:
            raise SystemExit("컬러 영상이 없어 자세를 확인할 수 없습니다.")
        if not has_imu:
            print("[주의] IMU가 없어 중력 보정을 할 수 없습니다.")
        for _ in range(100):  # 첫 깊이 프레임을 받아 해상도 확인
            z, _, _ = cam.read_frames(pipeline)
            if z is not None:
                break
        else:
            raise SystemExit("깊이 영상을 받지 못했습니다.")
        intr = cam.get_intrinsics(pipeline, z.shape[1], z.shape[0])
        p = pipeline.get_camera_param()
        cal = dict(depth=p.depth_intrinsic, rgb=p.rgb_intrinsic,
                   R=np.array(p.transform.rot).reshape(3, 3), t=np.array(p.transform.transform).ravel())
        if z.shape[1] != cal["depth"].width:
            raise SystemExit("깊이 해상도와 카메라 보정값이 다릅니다.")
        run(args, lambda: cam.read_frames(pipeline), model, cal, intr)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
