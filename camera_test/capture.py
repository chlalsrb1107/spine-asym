"""
Gemini 335L 촬영 스크립트 (6조 PBL) — 단차판 · 굴곡 판 · 사람(정자세/전굴) 공용

사용법
  python capture.py --label step_box1          (단차판)
  python capture.py --label curve_A            (굴곡 판)
  python capture.py --label stand_minkyu       (정자세)
  python capture.py --label bend_minkyu        (전굴)
  옵션: --frames 150   --raw 30   --res 848x480 (또는 1280x800)   --fps 30

조작 (미리보기 창)
  화면 가운데 + 표시 = 거리 측정점. 위쪽 글자에 거리 · 기울기가 실시간으로 나옴
  SPACE = 1세트 저장 (기본 150프레임 ≈ 5초, 대상은 움직이지 말 것)
  Q / ESC = 종료

저장 (data/<label>/setN/)
  depth_mean.npy   150프레임 평균 깊이 (mm, float32, 빈 화소 = 0)
  depth_std.npy    화소별 표준편차 (mm)
  depth_valid.npy  화소별 유효 프레임 수
  depth_raw.npz    앞쪽 --raw 장의 원본 깊이 (uint16, 평균 효과 비교용)
  color.png        세트 중간의 RGB 사진 (있을 때)
  color.mp4        세트 5초 동안의 RGB 동영상 (--no-video 로 끌 수 있음)
  depth_view.png   깊이 색 지도
  imu.csv          촬영 중 가속도 (m/s², 카메라 축: X 오른쪽 · Y 아래 · Z 앞)
  meta.json        해상도, 내부 파라미터(fx, fy, cx, cy), 평균 가속도, 기울기, 시각

주의
  - Orbbec Viewer를 끄고 실행 (카메라 동시 사용 불가)
  - 측정 전 20분 예열 (화면 위 '켠 지' 시간 참고)
"""
import argparse
import csv
import json
import math
import os
import time
import warnings
from datetime import datetime

import cv2
import numpy as np
from pyorbbecsdk import Config, OBError, OBFormat, OBSensorType, Pipeline  # type: ignore

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:  # pyorbbecsdk2 에서만 있는 이름
    from pyorbbecsdk import OBFrameType  # type: ignore
except Exception:  # noqa: BLE001
    OBFrameType = None

PREVIEW_MIN_MM, PREVIEW_MAX_MM = 400, 1200
TARGET_MM, TOL_MM = 700, 30
DEPTH_HFOV, DEPTH_VFOV = 90.0, 65.0


# ---------------------------------------------------------------- 카메라 설정
def pick_profile(pipeline, sensor, w, h, fmt, fps):
    plist = pipeline.get_stream_profile_list(sensor)
    try:
        return plist.get_video_stream_profile(w, h, fmt, fps)
    except Exception:  # noqa: BLE001
        print(f"  [안내] {w}x{h}@{fps} 프로필이 없어 기본 프로필을 씁니다.")
        return plist.get_default_video_stream_profile()


def start_pipeline(args):
    pipeline = Pipeline()
    config = Config()
    w, h = (int(v) for v in args.res.lower().split("x"))
    config.enable_stream(pick_profile(pipeline, OBSensorType.DEPTH_SENSOR, w, h, OBFormat.Y16, args.fps))
    has_color = False
    try:
        cprof = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
        config.enable_stream(cprof)
        has_color = True
    except Exception as e:  # noqa: BLE001
        print(f"  [안내] 컬러 스트림을 켜지 못했습니다 ({e}). 깊이만 저장합니다.")
    has_imu = False
    try:
        config.enable_accel_stream()
        has_imu = True
    except Exception as e:  # noqa: BLE001
        print(f"  [안내] IMU를 켜지 못했습니다 ({e}). 기울기는 Orbbec Viewer로 따로 기록하세요.")
    try:
        pipeline.start(config)
    except OBError:
        if not has_imu:
            raise
        print("  [안내] IMU와 함께 시작하지 못해 IMU 없이 다시 시작합니다.")
        config = Config()
        config.enable_stream(pick_profile(pipeline, OBSensorType.DEPTH_SENSOR, w, h, OBFormat.Y16, args.fps))
        if has_color:
            config.enable_stream(cprof)
        pipeline.start(config)
        has_imu = False
    return pipeline, has_color, has_imu


def get_intrinsics(pipeline, w, h):
    """fx, fy, cx, cy (화소). SDK에서 못 얻으면 시야각으로 계산."""
    try:
        cp = pipeline.get_camera_param()
        di = cp.depth_intrinsic
        sx, sy = w / di.width, h / di.height
        return dict(fx=di.fx * sx, fy=di.fy * sy, cx=di.cx * sx, cy=di.cy * sy, source="sdk")
    except Exception:  # noqa: BLE001
        fx = (w / 2) / math.tan(math.radians(DEPTH_HFOV / 2))
        fy = (h / 2) / math.tan(math.radians(DEPTH_VFOV / 2))
        return dict(fx=fx, fy=fy, cx=w / 2, cy=h / 2, source="fov")


# ---------------------------------------------------------------- 프레임 읽기
def read_frames(pipeline, timeout_ms=1000):
    """(depth_mm float32 or None, color_bgr or None, accel (x,y,z) or None)"""
    frames = pipeline.wait_for_frames(timeout_ms)
    if frames is None:
        return None, None, None
    depth = None
    d = frames.get_depth_frame()
    if d is not None:
        raw = np.frombuffer(d.get_data(), dtype=np.uint16).reshape((d.get_height(), d.get_width()))
        depth = raw.astype(np.float32) * d.get_depth_scale()
    color = None
    try:
        c = frames.get_color_frame()
        if c is not None:
            buf = np.frombuffer(c.get_data(), dtype=np.uint8)
            fmt = c.get_format()
            if fmt == OBFormat.MJPG:
                color = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            elif fmt == OBFormat.RGB:
                color = cv2.cvtColor(buf.reshape((c.get_height(), c.get_width(), 3)), cv2.COLOR_RGB2BGR)
            elif fmt == OBFormat.YUYV:
                color = cv2.cvtColor(buf.reshape((c.get_height(), c.get_width(), 2)), cv2.COLOR_YUV2BGR_YUYV)
    except Exception:  # noqa: BLE001
        color = None
    accel = None
    if OBFrameType is not None:
        try:
            a = frames.get_frame(OBFrameType.ACCEL_FRAME)
            if a is not None:
                a = a.as_accel_frame()
                accel = (a.get_x(), a.get_y(), a.get_z())
        except Exception:  # noqa: BLE001
            accel = None
    return depth, color, accel


def tilt_deg(acc):
    """카메라 축 X 오른쪽 · Y 아래 · Z 앞. 반환: (수평 기준 숙임각, 좌우 기울기)."""
    x, y, z = acc
    pitch = math.degrees(math.atan2(abs(z), abs(y)))   # 수평 0°, 수직 기준 30° = 숙임 60°
    roll = math.degrees(math.atan2(x, abs(y)))
    return pitch, roll


# ---------------------------------------------------------------- 화면
def depth_view(z):
    zc = np.clip(np.nan_to_num(z), PREVIEW_MIN_MM, PREVIEW_MAX_MM)
    img8 = ((zc - PREVIEW_MIN_MM) / (PREVIEW_MAX_MM - PREVIEW_MIN_MM) * 255).astype(np.uint8)
    img = cv2.applyColorMap(img8, cv2.COLORMAP_JET)
    img[z <= 0] = 0
    return img


def overlay(img, z, acc, t0):
    h, w = z.shape
    cy, cx = h // 2, w // 2
    c = z[cy - 3:cy + 4, cx - 3:cx + 4]
    c = c[c > 0]
    d = float(np.median(c)) if c.size else 0.0
    ok = abs(d - TARGET_MM) <= TOL_MM
    cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
    line1 = f"center {d:.0f} mm ({'OK' if ok else 'target 700+-30'})"
    if acc is not None:
        p, r = tilt_deg(acc)
        line2 = f"tilt down {p:.1f} deg | roll {r:+.1f} deg"
    else:
        line2 = "IMU: n/a"
    line3 = f"on {int((time.time() - t0) // 60)} min | SPACE=save  Q=quit"
    for i, s in enumerate((line1, line2, line3)):
        col = (0, 255, 0) if (i == 0 and ok) else (255, 255, 255)
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return img


# ---------------------------------------------------------------- 저장
def capture_set(pipeline, args, outdir, intr):
    os.makedirs(outdir, exist_ok=True)
    n = args.frames
    acc_sum = None
    acc_rows = []
    count = None
    s1 = s2 = None
    raw = []
    color_mid = None
    video = None
    got = 0
    t_start = time.time()
    while got < n:
        z, col, acc = read_frames(pipeline)
        if acc is not None:
            acc_rows.append((round(time.time() - t_start, 3),) + tuple(acc))
        if col is not None and args.video:
            if video is None:
                hh, ww = col.shape[:2]
                video = cv2.VideoWriter(os.path.join(outdir, "color.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (ww, hh))
            video.write(col)
        if z is None:
            continue
        if s1 is None:
            s1 = np.zeros(z.shape, np.float64)
            s2 = np.zeros(z.shape, np.float64)
            count = np.zeros(z.shape, np.int32)
        valid = z > 0
        s1[valid] += z[valid]
        s2[valid] += z[valid].astype(np.float64) ** 2
        count += valid
        if got < args.raw:
            raw.append(np.round(z).astype(np.uint16))
        if col is not None and got >= n // 2 and color_mid is None:
            color_mid = col
        got += 1
    if video is not None:
        video.release()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, s1 / np.maximum(count, 1), 0).astype(np.float32)
        var = np.where(count > 1, s2 / np.maximum(count, 1) - (s1 / np.maximum(count, 1)) ** 2, 0)
    std = np.sqrt(np.clip(var, 0, None)).astype(np.float32)
    np.save(os.path.join(outdir, "depth_mean.npy"), mean)
    np.save(os.path.join(outdir, "depth_std.npy"), std)
    np.save(os.path.join(outdir, "depth_valid.npy"), count.astype(np.int16))
    np.savez_compressed(os.path.join(outdir, "depth_raw.npz"), raw=np.stack(raw))
    cv2.imwrite(os.path.join(outdir, "depth_view.png"), depth_view(mean))
    if color_mid is not None:
        cv2.imwrite(os.path.join(outdir, "color.png"), color_mid)
    acc_mean = None
    if acc_rows:
        with open(os.path.join(outdir, "imu.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["t_s", "ax", "ay", "az"])
            wr.writerows(acc_rows)
        a = np.array([r[1:] for r in acc_rows])
        acc_mean = a.mean(axis=0).tolist()
    h, w = mean.shape
    cy, cx = h // 2, w // 2
    c = mean[cy - 5:cy + 6, cx - 5:cx + 6]
    c = c[c > 0]
    meta = dict(
        label=args.label, time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        frames=n, raw_frames=len(raw), width=w, height=h, intrinsics=intr,
        accel_mean=acc_mean,
        tilt_down_deg=tilt_deg(acc_mean)[0] if acc_mean else None,
        roll_deg=tilt_deg(acc_mean)[1] if acc_mean else None,
        center_mm=float(np.median(c)) if c.size else None,
        fill_pct=float(100.0 * np.mean(count > 0)),
        temporal_std_median_mm=float(np.median(std[count > n // 2])) if np.any(count > n // 2) else None,
        note=args.note,
    )
    with open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Gemini 335L 촬영 (깊이 평균 · RGB · IMU 저장)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--raw", type=int, default=30, help="원본으로 저장할 앞쪽 프레임 수 (평균 효과 비교용)")
    ap.add_argument("--res", default="848x480")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="data")
    ap.add_argument("--note", default="", help="메모 (예: '박스 2장 6.1mm', '전굴 2회차')")
    ap.add_argument("--no-video", dest="video", action="store_false", help="RGB 동영상(color.mp4) 저장 끄기")
    args = ap.parse_args()

    try:
        pipeline, has_color, has_imu = start_pipeline(args)
    except OBError as e:
        print(f"카메라 시작 실패: {e}\nOrbbec Viewer를 끄고 USB 연결을 확인하세요.")
        return
    t0 = time.time()
    intr = None
    base = os.path.join(args.out, args.label)
    set_no = len([d for d in os.listdir(base) if d.startswith("set")]) if os.path.isdir(base) else 0
    print(f"컬러 {'O' if has_color else 'X'} | IMU {'O' if has_imu else 'X'} | 저장 위치 {base}")
    cv2.namedWindow("capture", cv2.WINDOW_NORMAL)
    last_acc = None
    try:
        while True:
            z, _, acc = read_frames(pipeline)
            if acc is not None:
                last_acc = acc
            if z is None:
                continue
            if intr is None:
                intr = get_intrinsics(pipeline, z.shape[1], z.shape[0])
                print(f"내부 파라미터 ({intr['source']}): fx={intr['fx']:.1f} fy={intr['fy']:.1f} cx={intr['cx']:.1f} cy={intr['cy']:.1f}")
            cv2.imshow("capture", overlay(depth_view(z), z, last_acc, t0))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                set_no += 1
                out = os.path.join(base, f"set{set_no}")
                print(f"[{args.label}] set {set_no}: {args.frames}프레임 수집 중... 움직이지 마세요")
                m = capture_set(pipeline, args, out, intr)
                tilt = f"숙임 {m['tilt_down_deg']:.1f}° · 좌우 {m['roll_deg']:+.1f}°" if m["tilt_down_deg"] is not None else "IMU 없음"
                print(f"  저장: {out} | 가운데 {m['center_mm']} mm | {tilt} | 채움 {m['fill_pct']:.1f}% | 시간 노이즈 {m['temporal_std_median_mm']}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
