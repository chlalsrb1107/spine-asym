"""
기울기 보정 효과 시뮬레이션 (실험 전 예상값 · 분석 코드 검증용)

팬텀(tilt_phantom.py 형상)을 0.7 m 뒤 위에서 60° 숙인 카메라로 본 깊이 영상을 합성하고,
카메라를 좌우로 lean° 기울였을 때 analyze.py profile 결과를 두 방식으로 비교한다.
  IMU     : 가속도로 구한 중력 방향 (실제 측정과 같은 방식)
  nominal : 거치대 각도 60°만 가정하고 좌우 기울기는 0으로 봄 (보정 안 함)
잡음은 넣지 않았다 → 순수한 기하 효과만 본다.

사용법 (저장소 루트에서): python phantom/simulate_tilt.py
"""
import argparse
import io
import json
import math
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "camera_test"))
import analyze  # noqa: E402
import tilt_phantom as tp  # noqa: E402

W, H = 848, 480
FX = FY = 424.0          # 848 폭, 가로 화각 90°
CX, CY = W / 2, H / 2
DIST, TILT = 700.0, 60.0


def render(theta, lean):
    t, l = math.radians(TILT), math.radians(lean)
    x, z = tp.top_curve(theta, 0.2)
    z = z - z.min()
    ys = np.arange(-tp.L / 2 - 40, tp.L / 2 + 40, 0.5)  # 블록 3개 길이쯤 이어 붙인 것처럼
    X, Y = np.meshgrid(x, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.tile(z, (len(ys), 1)).ravel()], 1)
    cam = np.array([0, -DIST * math.cos(t), DIST * math.sin(t)])
    f = np.array([0, math.cos(t), -math.sin(t)])
    r = np.array([1.0, 0, 0])
    d = np.cross(f, r)
    k = np.array([0, 1.0, 0])  # 앞쪽 수평축으로 좌우 기울임

    def rot(v):
        return v * math.cos(l) + np.cross(k, v) * math.sin(l) + k * np.dot(k, v) * (1 - math.cos(l))
    r, d, f = rot(r), rot(d), rot(f)
    Q = P - cam
    Xc, Yc, Zc = Q @ r, Q @ d, Q @ f
    u = np.round(FX * Xc / Zc + CX).astype(int)
    v = np.round(FY * Yc / Zc + CY).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.zeros((H, W), np.float32)
    o = np.argsort(-Zc[ok])
    depth[v[ok][o], u[ok][o]] = Zc[ok][o]
    up = np.array([0, 0, 1.0])
    acc = [float(up @ r), float(up @ d), float(up @ f)]
    q = np.array([0, 0, z[len(z) // 2]]) - cam
    uc = int(round(FX * (q @ r) / (q @ f) + CX))   # 정중선이 보이는 열 (실험에선 표시로 맞춤)
    vv, uu = np.nonzero(depth)
    half = min(uc - uu.min(), uu.max() - uc) - 3
    roi = f"{uc - half},{vv.min() + 3},{2 * half},{vv.max() - vv.min() - 6}"
    return depth, acc, roi


def run(theta, lean, tilt_arg):
    depth, acc, roi = render(theta, lean)
    tmp = tempfile.mkdtemp()
    sd = os.path.join(tmp, "sim", "set1")
    os.makedirs(sd)
    np.save(os.path.join(sd, "depth_mean.npy"), depth)
    with open(os.path.join(sd, "meta.json"), "w") as fp:
        json.dump(dict(intrinsics=dict(fx=FX, fy=FY, cx=CX, cy=CY), accel_mean=acc), fp)
    cwd = os.getcwd()
    os.chdir(tmp)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            analyze.run_profile(argparse.Namespace(set=sd, roi=roi, ref="bend", tilt=tilt_arg, step=5.0, win=100.0,
                                                   depth_window=200.0, true=None, note="", tag="sim"))
    finally:
        os.chdir(cwd)
    line = [s for s in buf.getvalue().splitlines() if s.strip().startswith("단면 중앙값")][0]
    nums = [float(s) for s in line.replace("°", " ").replace("mm", " ").replace("|", " ").split() if s.lstrip("+-").replace(".", "", 1).isdigit()]
    return nums[0], nums[1], nums[2]  # θvs, Δh, θeq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, default=5.0)
    ap.add_argument("--leans", type=float, nargs="*", default=[-2, 0, 1, 2, 5])
    a = ap.parse_args()
    tr = tp.truth(a.theta)
    print(f"팬텀 θ = {a.theta}° (정답 θvs {tr['theta_vs']:.2f}°, Δh {tr['dh']:.2f} mm), 카메라 {TILT:.0f}° · {DIST / 1000:.1f} m")
    print(f"{'lean':>5} | {'IMU θvs':>8} {'Δh':>6} | {'보정 안 함 θvs':>12} {'Δh':>6} | θvs 오차 (IMU / 안 함)")
    for lean in a.leans:
        i = run(a.theta, lean, None)
        n = run(a.theta, lean, TILT)
        print(f"{lean:>4.0f}° | {i[0]:>7.2f}° {i[1]:>6.2f} | {n[0]:>11.2f}° {n[1]:>6.2f} | {i[0] - tr['theta_vs']:+.2f}° / {n[0] - tr['theta_vs']:+.2f}°")


if __name__ == "__main__":
    main()
