"""
Gemini 335L 평판 노이즈 측정 스크립트 (6조 PBL)

사용법
  거리별 노이즈:  python measure_noise.py --label 75cm
  예열 기록:      python measure_noise.py --label warmup --warmup 30

조작 (미리보기 창)
  판이 화면 가운데 초록 사각형 안을 꽉 채우게 맞춘다
  SPACE = 측정 1세트 (기본 150프레임 = 약 5초)
  Q 또는 ESC = 종료

결과
  results/results.csv  : 세트마다 한 줄씩 누적
  results/<label>_set<N>.npy : 초록 사각형 영역의 원본 깊이 (나중에 재분석용)

주의
  - Orbbec Viewer를 끄고 실행할 것 (카메라를 동시에 쓸 수 없음)
  - 측정 중에는 센서와 판을 건드리지 말 것
"""
import argparse
import csv
import os
import time
import warnings
from datetime import datetime

import cv2
import numpy as np
from pyorbbecsdk import OBError, Pipeline  # type: ignore

warnings.filterwarnings("ignore", category=RuntimeWarning)  # 빈 화소 nan 경고 숨김

PREVIEW_MIN_MM = 300
PREVIEW_MAX_MM = 1500


def get_depth_mm(pipeline, timeout_ms=1000):
    """프레임 1장을 받아 mm 단위 깊이 배열(float32)로 반환. 실패하면 None."""
    frames = pipeline.wait_for_frames(timeout_ms)
    if frames is None:
        return None
    depth = frames.get_depth_frame()
    if depth is None:
        return None
    w, h = depth.get_width(), depth.get_height()
    raw = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape((h, w))
    return raw.astype(np.float32) * depth.get_depth_scale()


DEPTH_HFOV_DEG = 90.0  # Gemini 335L 깊이 수평 시야각 (제조사 사양)


def roi_px_from_mm(z, roi_mm):
    """가운데 거리로 화소 1개의 실제 크기를 계산해, roi_mm 크기에 해당하는 화소 수를 반환."""
    h, w = z.shape
    c = z[h // 2 - 10: h // 2 + 10, w // 2 - 10: w // 2 + 10]
    c = c[c > 0]
    if c.size == 0:
        return 80
    mm_per_px = 2 * float(np.median(c)) * np.tan(np.radians(DEPTH_HFOV_DEG / 2)) / w
    return int(np.clip(roi_mm / mm_per_px, 10, min(h, w) - 2))


def roi_slices(shape, size):
    """화면 가운데 size x size 영역."""
    h, w = shape
    r = size // 2
    return slice(h // 2 - r, h // 2 + r), slice(w // 2 - r, w // 2 + r)


def plane_fit(z, outlier_mm=10.0):
    """영역에 평면을 맞춘 뒤 평면에서 벗어난 정도(RMS, mm)와 판 밖 화소 비율(%).
    판이 기울어져도 상관없음. 평면에서 outlier_mm 이상 떨어진 화소(배경, 판 가장자리)는 제외하고 다시 맞춘다."""
    ys, xs = np.nonzero(~np.isnan(z))
    if xs.size < 50:
        return float("nan"), float("nan")
    a = np.c_[xs, ys, np.ones_like(xs)].astype(np.float64)
    vals = z[ys, xs].astype(np.float64)
    keep = np.ones(vals.size, dtype=bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(a[keep], vals[keep], rcond=None)
        resid = vals - a @ coef
        keep = np.abs(resid) < outlier_mm
        if keep.sum() < 50:
            return float("nan"), 100.0
    rms = float(np.sqrt(np.mean(resid[keep] ** 2)))
    return rms, float(100.0 * (1 - keep.mean()))


def plane_rms(z):
    return plane_fit(z)[0]


def collect(pipeline, n):
    stack = []
    while len(stack) < n:
        z = get_depth_mm(pipeline)
        if z is not None:
            stack.append(z)
    return np.stack(stack)  # (n, h, w)


def analyze(roi_stack):
    """roi_stack: (프레임, 높이, 너비) mm. 0은 빈 화소로 처리."""
    r = roi_stack.copy()
    r[r <= 0] = np.nan
    n, hh, ww = r.shape
    center = r[:, hh // 2, ww // 2]
    cv_ = center[~np.isnan(center)]
    per_pixel_std = np.nanstd(r, axis=0)
    mean_img = np.nanmean(r, axis=0)
    _, off_plate = plane_fit(mean_img)
    return {
        "off_plate_pct": off_plate,
        "frames": n,
        "roi_mean_mm": float(np.nanmean(r)),
        "center_min_mm": float(cv_.min()) if cv_.size else float("nan"),
        "center_max_mm": float(cv_.max()) if cv_.size else float("nan"),
        "center_range_mm": float(cv_.max() - cv_.min()) if cv_.size else float("nan"),
        "center_std_mm": float(cv_.std()) if cv_.size else float("nan"),
        "temporal_std_median_mm": float(np.nanmedian(per_pixel_std)),
        "plane_rms_1frame_mm": plane_rms(r[0]),
        "plane_rms_avg_mm": plane_rms(np.nanmean(r, axis=0)),
        "fill_rate_pct": float(100.0 * np.mean(~np.isnan(r))),
    }


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def preview_image(z, roi):
    zc = np.clip(np.nan_to_num(z), PREVIEW_MIN_MM, PREVIEW_MAX_MM)
    img8 = ((zc - PREVIEW_MIN_MM) / (PREVIEW_MAX_MM - PREVIEW_MIN_MM) * 255).astype(np.uint8)
    img = cv2.applyColorMap(img8, cv2.COLORMAP_JET)
    img[z <= 0] = 0
    sy, sx = roi
    cv2.rectangle(img, (sx.start, sy.start), (sx.stop, sy.stop), (0, 255, 0), 2)
    cy, cx = z.shape[0] // 2, z.shape[1] // 2
    txt = f"center {z[cy, cx]:.0f} mm | SPACE=measure  Q=quit"
    cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def run_interactive(pipeline, args):
    set_no = 0
    csv_path = os.path.join(args.out, "results.csv")
    cv2.namedWindow("depth", cv2.WINDOW_NORMAL)
    while True:
        z = get_depth_mm(pipeline)
        if z is None:
            continue
        roi_px = roi_px_from_mm(z, args.roi_mm) if args.roi_mm > 0 else args.roi
        roi = roi_slices(z.shape, roi_px)
        cv2.imshow("depth", preview_image(z, roi))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == ord(" "):
            set_no += 1
            print(f"[{args.label}] set {set_no}: {args.frames}프레임 수집 중... 건드리지 마세요"
                  f" (측정 영역 {roi_px}x{roi_px} 화소"
                  + (f" ≈ {args.roi_mm:.0f}mm)" if args.roi_mm > 0 else ")"))
            stack = collect(pipeline, args.frames)
            roi_stack = stack[:, roi[0], roi[1]]
            res = analyze(roi_stack)
            row = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "label": args.label,
                "set": set_no,
                "resolution": f"{z.shape[1]}x{z.shape[0]}",
                "roi_px": roi_px,
                "roi_mm": args.roi_mm if args.roi_mm > 0 else "",
                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()},
            }
            append_csv(csv_path, row)
            np.save(os.path.join(args.out, f"{args.label}_set{set_no}.npy"), roi_stack.astype(np.float32))
            print(
                f"  판까지 거리 {res['roi_mean_mm']:.1f} mm | 가운데 점 {res['center_min_mm']:.0f}~{res['center_max_mm']:.0f} mm"
                f" (흔들림 폭 {res['center_range_mm']:.1f}) | 시간 노이즈 {res['temporal_std_median_mm']:.2f} mm"
                f" | 평면 오차 1장 {res['plane_rms_1frame_mm']:.2f} → 평균 후 {res['plane_rms_avg_mm']:.2f} mm"
                f" | 채워진 화소 {res['fill_rate_pct']:.1f}%"
            )
            if res["off_plate_pct"] > 2 or res["fill_rate_pct"] < 98:
                print(f"  ⚠ 초록 사각형 안에 판이 아닌 것이 {res['off_plate_pct']:.1f}% 섞였거나 빈 화소가 많습니다."
                      f" 판이 사각형을 꽉 채우게 다시 맞추거나 --roi 값을 줄이세요. (이 세트의 평면 오차는 믿기 어려움)")


def run_warmup(pipeline, args):
    csv_path = os.path.join(args.out, "warmup.csv")
    t0 = time.time()
    print(f"예열 기록 시작: {args.warmup}분 동안 1분마다 측정. 센서·판을 건드리지 마세요.")
    minute = 0
    while minute <= args.warmup:
        target = t0 + minute * 60
        while time.time() < target:
            get_depth_mm(pipeline)  # 스트림 유지
        stack = collect(pipeline, 30)
        roi = roi_slices(stack.shape[1:], args.roi)
        res = analyze(stack[:, roi[0], roi[1]])
        append_csv(csv_path, {"minute": minute, "roi_mean_mm": round(res["roi_mean_mm"], 3),
                              "temporal_std_median_mm": round(res["temporal_std_median_mm"], 3)})
        print(f"  {minute:2d}분: 판까지 평균 거리 {res['roi_mean_mm']:.2f} mm")
        minute += 1


def main():
    ap = argparse.ArgumentParser(description="Gemini 335L 평판 노이즈 측정")
    ap.add_argument("--label", required=True, help="조건 이름 (예: 50cm, 75cm_filterOff)")
    ap.add_argument("--frames", type=int, default=150, help="세트당 프레임 수 (기본 150 = 약 5초)")
    ap.add_argument("--roi", type=int, default=80, help="가운데 측정 영역 크기(화소). --roi-mm를 주면 무시됨")
    ap.add_argument("--roi-mm", dest="roi_mm", type=float, default=100.0,
                    help="가운데 측정 영역의 실제 크기(mm, 기본 100 = 10cm). 거리와 상관없이 판 위 같은 면적을 잰다. 0이면 --roi 화소 사용")
    ap.add_argument("--warmup", type=int, default=0, help="예열 기록 시간(분). 0이면 거리 측정 모드")
    ap.add_argument("--out", default="results", help="결과 저장 폴더")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    try:
        pipeline = Pipeline()
        pipeline.start()
    except OBError as e:
        print(f"카메라 시작 실패: {e}\nOrbbec Viewer가 켜져 있으면 끄고, USB 연결을 확인하세요.")
        return
    try:
        if args.warmup > 0:
            run_warmup(pipeline, args)
        else:
            run_interactive(pipeline, args)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
