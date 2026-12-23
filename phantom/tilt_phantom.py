"""
기울기 보정 실험용 '회전 등 단면' 팬텀 — 형상 정의 · STL 출력 · 정답값 계산 (6조 PBL)

아이디어
  좌우 대칭인 등 단면(척추 양옆 근육 두 봉우리 + 가운데 척추 홈)을 정해진 각도 θ만큼 돌려,
  길이 방향으로 밀어낸 블록. 대칭 단면을 돌렸으므로 정답이 정의상 정해진다.
    - θvs (가상 측만계): 대칭 단면의 볼록 껍질 막대는 수평 → 돌리면 기울기 = θ
    - θeq (직선 맞춤):  대칭 단면의 좌우 20~100 mm 직선 기울기는 0 → 돌리면 θ
    - Δh (±50 mm 높이차): 아래에서 analyze.py와 같은 계산으로 구함
  바닥이 수평(중력 기준)이면 위 값이 '중력 기준 정답'이다.

부호: +θ = 블록의 R 표시 쪽(+u)이 높음. 카메라 오른쪽에 R이 오게 두면 analyze.py 부호(+ = 카메라 오른쪽 높음)와 같다.
블록을 수직축으로 180° 돌려 놓으면 −θ가 된다 (부호 확인 + 책상 기울기 상쇄).

사용법 (camera_test 의 analyze.py 가 있는 저장소 루트에서)
  python phantom/tilt_phantom.py                 # 정답표 출력 + phantom/stl/*.stl 저장
  python phantom/tilt_phantom.py --angles 0 5    # 일부 각도만
  python phantom/tilt_phantom.py --no-stl        # 정답표만

출력 자세: 단면(XY)을 베드에 눕히고 길이(L)를 Z로 쌓는다 → 곡면이 층 계단 없이 매끈하게 나옴.
"""
import argparse
import math
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "camera_test"))

# ---------------------------------------------------------------- 형상 값 (mm)
A = 15.0      # 봉우리 높이 (척추 홈 바닥 기준 대략 11 mm 솟음)
C = 45.0      # 봉우리 위치 (정중선에서 ±45 mm)
S = 22.0      # 봉우리 폭 (가우스 표준편차)
W = 100.0     # 단면 반폭 (±100 mm = analyze.py 기본 계산 범위)
L = 40.0      # 블록 길이 (단면 진행 방향). 5개를 이어 놓으면 200 mm
T = 5.0       # 가장 낮은 곳의 바닥 두께
DX = 0.5      # 곡선 표본 간격
ANGLES = [0.0, 3.0, 5.0, 7.0, 10.0]


def h0(u):
    """좌우 대칭 기본 단면 높이."""
    return A * (np.exp(-(u - C) ** 2 / (2 * S * S)) + np.exp(-(u + C) ** 2 / (2 * S * S)))


def top_curve(theta_deg, dx=DX):
    """θ만큼 돌린 윗면 곡선 (x 좌우, z 높이). 바닥은 z=0, 가장 낮은 윗면은 z=T."""
    t = math.radians(theta_deg)
    u = np.arange(-W, W + dx / 2, dx)
    h = h0(u)
    x = u * math.cos(t) - h * math.sin(t)
    z = u * math.sin(t) + h * math.cos(t)
    z = z - z.min() + T
    if np.any(np.diff(x) <= 0):
        raise ValueError("윗면이 x 방향으로 겹침 — 봉우리를 낮추거나 각도를 줄일 것")
    return x, z


def midline_x(theta_deg):
    t = math.radians(theta_deg)
    return -h0(np.array([0.0]))[0] * math.sin(t)


# ---------------------------------------------------------------- 정답값
def truth(theta_deg):
    from analyze import section_metrics  # 측정과 같은 정의로 계산
    x, z = top_curve(theta_deg, dx=0.1)
    sec = section_metrics(x, z, midline_x(theta_deg), win=W)
    return sec


# ---------------------------------------------------------------- STL
def write_stl(path, theta_deg):
    x, z = top_curve(theta_deg)
    n = len(x)
    tris = []

    def quad(a, b, c, d):  # a-b-c-d 반시계 (바깥에서 볼 때)
        tris.append((a, b, c))
        tris.append((a, c, d))

    for k in range(n - 1):
        x0, x1, z0, z1 = x[k], x[k + 1], z[k], z[k + 1]
        # 단면 앞(Z=0)과 뒤(Z=L) 면: x 방향 띠
        quad((x0, 0, 0), (x0, z0, 0), (x1, z1, 0), (x1, 0, 0))
        quad((x0, 0, L), (x1, 0, L), (x1, z1, L), (x0, z0, L))
        # 윗면
        quad((x0, z0, 0), (x0, z0, L), (x1, z1, L), (x1, z1, 0))
        # 바닥면
        quad((x0, 0, 0), (x1, 0, 0), (x1, 0, L), (x0, 0, L))
    # 양 끝 벽
    quad((x[0], 0, 0), (x[0], 0, L), (x[0], z[0], L), (x[0], z[0], 0))
    quad((x[-1], 0, 0), (x[-1], z[-1], 0), (x[-1], z[-1], L), (x[-1], 0, L))

    with open(path, "wb") as f:
        f.write(f"tilt phantom theta={theta_deg}".encode().ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            a, b, c = map(np.array, (a, b, c))
            nrm = np.cross(b - a, c - a)
            ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln else nrm
            f.write(struct.pack("<12fH", *nrm, *a, *b, *c, 0))
    return x.min(), x.max(), z.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--angles", type=float, nargs="*", default=ANGLES)
    ap.add_argument("--no-stl", dest="stl", action="store_false")
    args = ap.parse_args()
    out = os.path.join(HERE, "stl")
    if args.stl:
        os.makedirs(out, exist_ok=True)
    print(f"형상: 봉우리 ±{C:.0f} mm, 높이 {A:.0f} mm, 폭 σ {S:.0f} mm, 단면 ±{W:.0f} mm, 길이 {L:.0f} mm")
    print(f"{'θ 설계':>7} | {'θvs 정답':>8} | {'θeq 정답':>8} | {'Δh 정답 mm':>10} | {'정중선 x':>8} | 크기 (폭 × 높이 × 길이 mm)")
    for a in args.angles:
        sec = truth(a)
        size = ""
        if args.stl:
            x0, x1, zmax = write_stl(os.path.join(out, f"tilt_phantom_{a:g}deg.stl"), a)
            size = f"{x1 - x0:.0f} × {zmax:.1f} × {L:.0f}"
        print(f"{a:>6.1f}° | {sec['theta_vs']:>7.2f}° | {sec['theta_eq']:>7.2f}° | {sec['dh']:>10.2f} | {midline_x(a):>7.2f} | {size}")
    if args.stl:
        print(f"STL 저장: {out}")


if __name__ == "__main__":
    main()
