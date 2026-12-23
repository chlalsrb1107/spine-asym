"""
6조 PBL 분석 스크립트 — capture.py 로 저장한 세트를 분석

모드
  step     단차판: 바닥 영역에 평면을 맞추고, 위 영역이 그 평면에서 얼마나 떠 있는지 (mm)
           python analyze.py step data/step_box1/set1 --true 6.1
  profile  굴곡 판 · 사람: 5 mm 단면마다 좌우 높이차 Δh(±50 mm), θvs(볼록 껍질 막대), θeq(직선 맞춤)
           python analyze.py profile data/curve_A/set1 --ref plane          (굴곡 판: 판 가장자리 평면 기준)
           python analyze.py profile data/bend_minkyu/set1 --ref bend       (전굴: 중력 위쪽 기준)
           python analyze.py profile data/stand_minkyu/set1 --ref stand     (정자세: 카메라 쪽 수평 기준)
  average  프레임 평균 효과: 1·5·15·30장 평균이 150장 평균과 얼마나 다른지 (RMS, mm)
           python analyze.py average data/bend_minkyu/set1
  summary  같은 label의 세트끼리 반복성 (평균, 표준편차, MDC95)
           python analyze.py summary

영역 선택
  창이 뜨면 마우스로 사각형을 그리고 ENTER (취소는 c). 고른 좌표가 출력되므로
  다른 세트에도 같은 영역을 쓰려면 --roi x,y,w,h (step은 --base, --top) 로 넘기면 됨.
  profile은 등(또는 판) 가운데가 사각형 가운데에 오게 고를 것 → 사각형 가운데 = 정중선.

결과
  analysis/ 폴더에 그림(png)과 analysis.csv(한 줄씩 누적)
  부호: + 는 카메라에서 보아 오른쪽이 높음 (뒤에서 찍으므로 대상의 오른쪽)
"""
import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime

import cv2
import numpy as np

OUT_DIR = "analysis"
CSV_PATH = os.path.join(OUT_DIR, "analysis.csv")


# ---------------------------------------------------------------- 불러오기
def load_set(path):
    mean = np.load(os.path.join(path, "depth_mean.npy")).astype(np.float64)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    raw = None
    rp = os.path.join(path, "depth_raw.npz")
    if os.path.exists(rp):
        raw = np.load(rp)["raw"].astype(np.float64)
    return mean, raw, meta


def to_points(z, intr):
    """깊이(mm) → 카메라 좌표 X(오른쪽) Y(아래) Z(앞), 각 (h, w)."""
    h, w = z.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    X = (u - intr["cx"]) * z / intr["fx"]
    Y = (v - intr["cy"]) * z / intr["fy"]
    return X, Y, z


def depth_view(z, lo=None, hi=None):
    valid = z > 0
    if lo is None:
        lo, hi = (np.percentile(z[valid], 2), np.percentile(z[valid], 98)) if valid.any() else (400, 1200)
    zc = np.clip(z, lo, hi)
    img = cv2.applyColorMap(((zc - lo) / max(hi - lo, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[~valid] = 0
    return img


def parse_roi(s):
    return tuple(int(v) for v in s.split(",")) if s else None


def pick_roi(img, title, given):
    if given:
        return given
    print(f"  → '{title}' 영역을 마우스로 그리고 ENTER")
    r = cv2.selectROI(title, img, showCrosshair=True)
    cv2.destroyWindow(title)
    if r[2] == 0 or r[3] == 0:
        sys.exit("영역을 고르지 않아 종료합니다.")
    print(f"  선택 영역 {title}: --roi {r[0]},{r[1]},{r[2]},{r[3]}")
    return tuple(int(v) for v in r)


def roi_mask(shape, roi):
    m = np.zeros(shape, bool)
    x, y, w, h = roi
    m[y:y + h, x:x + w] = True
    return m


# ---------------------------------------------------------------- 기하
def fit_plane(P, outlier_mm=5.0, iters=4):
    """P (N,3) 에 평면 Z = aX + bY + c, 이상점 제거 반복. 반환: 단위 법선 n(카메라 쪽), 기준점, RMS."""
    keep = np.ones(len(P), bool)
    for _ in range(iters):
        A = np.c_[P[keep, 0], P[keep, 1], np.ones(keep.sum())]
        coef, *_ = np.linalg.lstsq(A, P[keep, 2], rcond=None)
        res = P[:, 2] - (coef[0] * P[:, 0] + coef[1] * P[:, 1] + coef[2])
        keep = np.abs(res) < outlier_mm
        if keep.sum() < 30:
            break
    n = np.array([coef[0], coef[1], -1.0])
    n /= np.linalg.norm(n)
    p0 = np.array([0.0, 0.0, coef[2]])
    if np.dot(n, -p0) < 0:  # 카메라(원점) 쪽을 향하게
        n = -n
    dist = (P - p0) @ n
    return n, p0, float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.any() else float("nan")


def gravity_up(meta, tilt_arg):
    if tilt_arg is not None:
        t = math.radians(tilt_arg)
        return np.array([0.0, -math.cos(t), -math.sin(t)])
    a = meta.get("accel_mean")
    if not a:
        return None
    a = np.array(a, float)
    return a / np.linalg.norm(a)  # 가속도계는 정지 시 위쪽을 가리킴 (11/12 실측: 숙이면 Y·Z 모두 음수)


def frame_axes(n):
    """n: 높이 방향. e1: 카메라 X를 n에 수직으로 투영(좌우), e2: n × e1 (단면 진행 방향)."""
    e1 = np.array([1.0, 0, 0]) - np.dot([1.0, 0, 0], n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def upper_hull(xs, ys):
    pts = sorted(zip(xs, ys))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (ox, oy), (ax, ay) = hull[-2], hull[-1]
            if (ax - ox) * (p[1] - oy) - (ay - oy) * (p[0] - ox) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def section_metrics(u, h, x0, win=100.0, binw=2.0):
    """한 단면 (u: 좌우 mm, h: 높이 mm). 반환 dict 또는 None."""
    sel = np.abs(u - x0) <= win + binw
    if sel.sum() < 30:
        return None
    u, h = u[sel] - x0, h[sel]
    edges = np.arange(-win, win + binw, binw)
    idx = np.digitize(u, edges)
    bu, bh = [], []
    for k in range(1, len(edges)):
        m = idx == k
        if m.sum() >= 2:
            bu.append(0.5 * (edges[k - 1] + edges[k]))
            bh.append(float(np.median(h[m])))
    bu, bh = np.array(bu), np.array(bh)
    if len(bu) < 20 or bu.min() > -40 or bu.max() < 40:
        return None
    hull = upper_hull(bu, bh)
    theta_vs = None
    bar = None
    for (ax, ay), (bx, by) in zip(hull[:-1], hull[1:]):
        if ax <= 0 <= bx and bx - ax > 0:
            theta_vs = math.degrees(math.atan2(by - ay, bx - ax))
            bar = ((ax, ay), (bx, by))
            break

    def h_at(c):
        m = np.abs(bu - c) <= 5
        return float(np.median(bh[m])) if m.any() else None
    hl, hr = h_at(-50), h_at(50)
    dh = (hr - hl) if (hl is not None and hr is not None) else None
    m = (np.abs(bu) >= 20) & (np.abs(bu) <= win)
    theta_eq = math.degrees(math.atan(np.polyfit(bu[m], bh[m], 1)[0])) if m.sum() >= 10 else None
    return dict(theta_vs=theta_vs, dh=dh, theta_eq=theta_eq, bu=bu, bh=bh, bar=bar)


# ---------------------------------------------------------------- 그림 (cv2)
def plot_profile(sec, title, path):
    W, H, pad = 900, 420, 50
    img = np.full((H, W, 3), 255, np.uint8)
    bu, bh = sec["bu"], sec["bh"]
    lo, hi = bh.min() - 2, bh.max() + 2
    X = lambda v: int(pad + (v - bu.min()) / max(bu.max() - bu.min(), 1) * (W - 2 * pad))  # noqa: E731
    Y = lambda v: int(H - pad - (v - lo) / max(hi - lo, 1) * (H - 2 * pad))  # noqa: E731
    cv2.line(img, (X(0), pad), (X(0), H - pad), (200, 200, 200), 1)
    for k in range(len(bu) - 1):
        cv2.line(img, (X(bu[k]), Y(bh[k])), (X(bu[k + 1]), Y(bh[k + 1])), (131, 93, 41), 2)
    if sec["bar"]:
        (ax, ay), (bx, by) = sec["bar"]
        cv2.line(img, (X(ax), Y(ay)), (X(bx), Y(by)), (46, 137, 232), 3)
    txt = f"{title} | theta_vs {fmt(sec['theta_vs'])} deg | dh(+-50mm) {fmt(sec['dh'])} mm | theta_eq {fmt(sec['theta_eq'])} deg"
    cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    cv2.putText(img, "left  <-  lateral (mm, height exaggerated)  ->  right", (pad, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110), 1)
    cv2.imwrite(path, img)


def plot_series(s_list, vals, title, path):
    W, H, pad = 900, 360, 50
    img = np.full((H, W, 3), 255, np.uint8)
    s, v = np.array(s_list), np.array(vals)
    vmax = max(1.0, float(np.nanmax(np.abs(v))) * 1.2)
    X = lambda q: int(pad + (q - s.min()) / max(s.max() - s.min(), 1) * (W - 2 * pad))  # noqa: E731
    Y = lambda q: int(H / 2 - q / vmax * (H / 2 - pad))  # noqa: E731
    cv2.line(img, (pad, Y(0)), (W - pad, Y(0)), (200, 200, 200), 1)
    for k in range(len(s) - 1):
        cv2.line(img, (X(s[k]), Y(v[k])), (X(s[k + 1]), Y(v[k + 1])), (131, 93, 41), 2)
    cv2.putText(img, f"{title} (+-{vmax:.1f} deg scale)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    cv2.putText(img, "section position along body/board (mm)", (pad, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110), 1)
    cv2.imwrite(path, img)


def fmt(v, d=2):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def append_csv(row):
    os.makedirs(OUT_DIR, exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    keys = ["time", "mode", "label", "set", "value1_name", "value1", "value2_name", "value2", "value3_name", "value3", "true", "error", "roi", "note"]
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in keys})


def set_name(path):
    p = os.path.normpath(path).split(os.sep)
    return (p[-2], p[-1]) if len(p) >= 2 else (p[-1], "")


# ---------------------------------------------------------------- 모드
def run_step(args):
    mean, raw, meta = load_set(args.set)
    X, Y, Z = to_points(mean, meta["intrinsics"])
    view = depth_view(mean)
    base = pick_roi(view, "base (flat area)", parse_roi(args.base))
    top = pick_roi(view, "top (step surface)", parse_roi(args.top))
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    valid = Z.ravel() > 0
    mb = roi_mask(mean.shape, base).ravel() & valid
    mt = roi_mask(mean.shape, top).ravel() & valid
    n, p0, rms = fit_plane(P[mb])
    ht = (P[mt] - p0) @ n
    step = float(np.median(ht))
    single = None
    if raw is not None:
        z1 = raw[0]
        X1, Y1, Z1 = to_points(z1, meta["intrinsics"])
        P1 = np.c_[X1.ravel(), Y1.ravel(), Z1.ravel()]
        v1 = Z1.ravel() > 0
        n1, q1, _ = fit_plane(P1[roi_mask(z1.shape, base).ravel() & v1])
        single = float(np.median((P1[roi_mask(z1.shape, top).ravel() & v1] - q1) @ n1))
    lab, sn = set_name(args.set)
    err = (step - args.true) if args.true is not None else None
    print(f"[step] {lab}/{sn}: 단차 {step:.2f} mm (150장 평균) | 1장 {fmt(single)} mm | 바닥 평면 RMS {rms:.2f} mm"
          + (f" | 실제 {args.true} mm → 오차 {err:+.2f} mm" if err is not None else ""))
    append_csv(dict(time=now(), mode="step", label=lab, set=sn, value1_name="step_mm", value1=round(step, 3),
                    value2_name="step_1frame_mm", value2=fmt(single, 3), value3_name="base_rms_mm", value3=round(rms, 3),
                    true=args.true if args.true is not None else "", error=fmt(err, 3),
                    roi=f"base={','.join(map(str, base))};top={','.join(map(str, top))}", note=args.note))
    v = view.copy()
    for (x, y, w, h), c in ((base, (255, 255, 255)), (top, (0, 255, 0))):
        cv2.rectangle(v, (x, y), (x + w, y + h), c, 2)
    os.makedirs(OUT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, f"{lab}_{sn}_step.png"), v)


def run_profile(args):
    mean, raw, meta = load_set(args.set)
    X, Y, Z = to_points(mean, meta["intrinsics"])
    view = depth_view(mean)
    roi = pick_roi(view, "object (center = midline)", parse_roi(args.roi))
    m = roi_mask(mean.shape, roi) & (Z > 0)
    zmed = np.median(Z[m])
    m &= np.abs(Z - zmed) < args.depth_window  # 배경 제거
    P = np.c_[X[m], Y[m], Z[m]]
    ref = args.ref
    if ref == "plane":
        bw = max(4, min(roi[2], roi[3]) // 8)  # 사각형 가장자리 띠 = 판의 평평한 부분
        x, y, w, h = roi
        ring = np.zeros(mean.shape, bool)
        ring[y:y + h, x:x + bw] = ring[y:y + h, x + w - bw:x + w] = True
        ring[y:y + bw, x:x + w] = ring[y + h - bw:y + h, x:x + w] = True
        ring &= m
        n, p0, rms = fit_plane(np.c_[X[ring], Y[ring], Z[ring]])
        print(f"  기준 평면 RMS {rms:.2f} mm (사각형 가장자리 {bw}px 띠)")
    else:
        up = gravity_up(meta, args.tilt)
        if up is None:
            print("  [경고] IMU 값이 없어 영역 전체 평면을 기준으로 씁니다. --tilt 각도를 주면 더 정확합니다.")
            n, p0, _ = fit_plane(P, outlier_mm=50)
        elif ref == "bend":
            n, p0 = up, np.zeros(3)
        else:  # stand: 카메라 쪽 수평 방향
            fwd = np.array([0.0, 0.0, 1.0])
            n = -(fwd - np.dot(fwd, up) * up)
            n /= np.linalg.norm(n)
            p0 = np.zeros(3)
    if np.mean(-P @ n) < 0:  # 높이 방향이 카메라 쪽(표면 바깥)을 향하게 (IMU 부호와 무관하게)
        n = -n
    e1, e2 = frame_axes(n)
    hgt = (P - p0) @ n
    lat = P @ e1
    along = P @ e2
    # 정중선: 사각형 가운데 세로줄의 좌우 좌표 중앙값
    cxp = roi[0] + roi[2] // 2
    cm = m[:, cxp - 2:cxp + 3]
    x0 = float(np.median((np.c_[X[:, cxp - 2:cxp + 3][cm], Y[:, cxp - 2:cxp + 3][cm], Z[:, cxp - 2:cxp + 3][cm]]) @ e1))
    rows = []
    best = None
    lo, hi = along.min(), along.max()
    for s0 in np.arange(lo, hi, args.step):
        sel = (along >= s0) & (along < s0 + args.step)
        sec = section_metrics(lat[sel], hgt[sel], x0, win=args.win)
        if sec is None or sec["theta_vs"] is None:
            continue
        rows.append((s0 - lo, sec))
        if best is None or abs(sec["theta_vs"]) > abs(best[1]["theta_vs"]):
            best = (s0 - lo, sec)
    if not rows:
        sys.exit("단면을 만들지 못했습니다. 영역을 더 넓게(좌우 ±40 mm 이상) 고르세요.")
    # 3단면 중앙값으로 매끄럽게 한 θvs의 최대
    tv = np.array([r[1]["theta_vs"] for r in rows])
    sm = np.array([np.median(tv[max(0, i - 1):i + 2]) for i in range(len(tv))])
    k = int(np.argmax(np.abs(sm)))
    lab, sn = set_name(args.set)
    if args.tag:  # 한 세트에서 영역을 여러 개 분석할 때 (예: 팬텀 블록별) 결과 파일이 덮어써지지 않게
        sn = f"{sn}_{args.tag}"
    sec = rows[k][1]
    print(f"[profile/{ref}] {lab}/{sn}: 단면 {len(rows)}개 (5 mm 간격 기본)")
    print(f"  최대 θvs {sm[k]:+.2f}° (3단면 중앙값) @ {rows[k][0]:.0f} mm | 그 단면 Δh {fmt(sec['dh'])} mm | θeq {fmt(sec['theta_eq'])}°")
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_profile(sec, f"{lab}/{sn} @ {rows[k][0]:.0f}mm", os.path.join(OUT_DIR, f"{lab}_{sn}_section.png"))
    plot_series([r[0] for r in rows], list(sm), f"{lab}/{sn} theta_vs per section", os.path.join(OUT_DIR, f"{lab}_{sn}_theta.png"))
    with open(os.path.join(OUT_DIR, f"{lab}_{sn}_sections.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["pos_mm", "theta_vs_deg", "theta_vs_smoothed", "dh_mm", "theta_eq_deg"])
        for (pos, s_), smv in zip(rows, sm):
            w.writerow([round(pos, 1), fmt(s_["theta_vs"], 3), round(float(smv), 3), fmt(s_["dh"], 3), fmt(s_["theta_eq"], 3)])
    v = view.copy()
    x, y, w_, h_ = roi
    cv2.rectangle(v, (x, y), (x + w_, y + h_), (255, 255, 255), 2)
    cv2.line(v, (cxp, y), (cxp, y + h_), (255, 255, 255), 1)
    cv2.imwrite(os.path.join(OUT_DIR, f"{lab}_{sn}_roi.png"), v)
    append_csv(dict(time=now(), mode=f"profile_{ref}", label=lab, set=sn, value1_name="theta_vs_max_deg", value1=round(float(sm[k]), 3),
                    value2_name="dh_at_max_mm", value2=fmt(sec["dh"], 3), value3_name="theta_eq_at_max_deg", value3=fmt(sec["theta_eq"], 3),
                    true=args.true if args.true is not None else "",
                    error=fmt(float(sm[k]) - args.true, 3) if args.true is not None else "",
                    roi=",".join(map(str, roi)), note=args.note))
    # 모든 단면의 중앙값: 각도가 일정한 팬텀에서는 최댓값보다 이 값이 정답과 비교하기 맞음
    # (최대 |θvs|는 잡음 때문에 위로 치우침)
    med = lambda key: float(np.median([r[1][key] for r in rows if r[1][key] is not None]))  # noqa: E731
    mtv, mdh, meq = med("theta_vs"), med("dh"), med("theta_eq")
    print(f"  단면 중앙값 θvs {mtv:+.2f}° | Δh {mdh:+.2f} mm | θeq {meq:+.2f}° (단면 {len(rows)}개)")
    append_csv(dict(time=now(), mode=f"profile_{ref}_median", label=lab, set=sn, value1_name="theta_vs_median_deg", value1=round(mtv, 3),
                    value2_name="dh_median_mm", value2=round(mdh, 3), value3_name="theta_eq_median_deg", value3=round(meq, 3),
                    true=args.true if args.true is not None else "",
                    error=fmt(mtv - args.true, 3) if args.true is not None else "",
                    roi=",".join(map(str, roi)), note=args.note))


def run_average(args):
    mean, raw, meta = load_set(args.set)
    if raw is None:
        sys.exit("depth_raw.npz 가 없습니다 (capture.py --raw 로 저장 필요).")
    view = depth_view(mean)
    roi = pick_roi(view, "area for averaging test", parse_roi(args.roi))
    m = roi_mask(mean.shape, roi) & (mean > 0)
    lab, sn = set_name(args.set)
    print(f"[average] {lab}/{sn}: N장 평균과 150장 평균의 차이 (RMS, mm) — 작을수록 노이즈가 줄어든 것")
    out = []
    for N in (1, 5, 15, 30):
        if N > len(raw):
            break
        stack = raw[:N].copy()
        stack[stack <= 0] = np.nan
        mN = np.nanmean(stack, axis=0)
        ok = m & ~np.isnan(mN)
        d = mN[ok] - mean[ok]
        rms = float(np.sqrt(np.mean(d ** 2)))
        out.append((N, rms))
        print(f"  {N:>3}장: {rms:.3f} mm")
    append_csv(dict(time=now(), mode="average", label=lab, set=sn,
                    value1_name="rms_1", value1=fmt(out[0][1], 3) if out else "",
                    value2_name="rms_15", value2=fmt(dict(out).get(15), 3),
                    value3_name="rms_30", value3=fmt(dict(out).get(30), 3), roi=",".join(map(str, roi)), note=args.note))


def run_summary(args):
    if not os.path.exists(CSV_PATH):
        sys.exit("analysis/analysis.csv 가 아직 없습니다.")
    groups = {}
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                v = float(r["value1"])
            except ValueError:
                continue
            groups.setdefault((r["mode"], r["label"], r["value1_name"]), []).append(v)
    print("mode | label | 값 | 세트 수 | 평균 | 표준편차 | MDC95(=1.96·√2·SD)")
    for (mode, lab, name), vals in sorted(groups.items()):
        a = np.array(vals)
        sd = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
        print(f"{mode} | {lab} | {name} | {len(a)} | {a.mean():.3f} | {fmt(sd, 3)} | {fmt(1.96 * math.sqrt(2) * sd, 3)}")
    print("※ 같은 사람·같은 조건 반복이면 표준편차 ≈ SEM 으로 보고 MDC95 를 참고값으로 씀 (세트가 적으면 신뢰도 낮음)")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser(description="6조 깊이 데이터 분석")
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("step"); p.add_argument("set"); p.add_argument("--base"); p.add_argument("--top")
    p.add_argument("--true", type=float, help="자로 잰 실제 단차 (mm)"); p.add_argument("--note", default="")
    p = sub.add_parser("profile"); p.add_argument("set"); p.add_argument("--roi")
    p.add_argument("--ref", choices=["plane", "bend", "stand"], default="plane")
    p.add_argument("--tilt", type=float, help="IMU가 없을 때 카메라 숙임각 (수평 기준, 예: 60)")
    p.add_argument("--step", type=float, default=5.0, help="단면 간격 mm")
    p.add_argument("--win", type=float, default=100.0, help="정중선 좌우 계산 범위 mm")
    p.add_argument("--depth-window", dest="depth_window", type=float, default=200.0, help="영역 중앙 깊이 ± 이 범위만 사용 (배경 제거)")
    p.add_argument("--true", type=float, help="굴곡 판의 실제 각도 (°)"); p.add_argument("--note", default="")
    p.add_argument("--tag", default="", help="결과 이름 꼬리표 (같은 세트에서 영역 여러 개 분석, 예: b5)")
    p = sub.add_parser("average"); p.add_argument("set"); p.add_argument("--roi"); p.add_argument("--note", default="")
    sub.add_parser("summary")
    args = ap.parse_args()
    {"step": run_step, "profile": run_profile, "average": run_average, "summary": run_summary}[args.mode](args)


if __name__ == "__main__":
    main()
