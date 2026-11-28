"""
평판 굴곡 지도 만들기 (measure_noise.py가 저장한 .npy 사용)

사용법
  python plot_residual.py results/50cm_set1.npy results/75cm_set1.npy results/100cm_set1.npy

결과
  각 파일 옆에 <이름>_residual.png 저장
  - 150프레임을 평균한 뒤 평면을 맞추고, 평면에서 벗어난 정도를 색으로 표시
  - 빨강 = 평면보다 센서 쪽으로 튀어나옴(가까움), 파랑 = 들어감(멀어짐), 범위 ±3mm
  - 그릇 모양(가운데만 다름) / 한쪽으로 기운 띠 / 한 점만 튐 등 모양으로 원인을 추정
"""
import sys
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
RANGE_MM = 3.0
SCALE = 6  # 확대 배율


def residual_map(stack):
    r = stack.astype(np.float64)
    r[r <= 0] = np.nan
    mean = np.nanmean(r, axis=0)
    ys, xs = np.nonzero(~np.isnan(mean))
    a = np.c_[xs, ys, np.ones_like(xs)].astype(np.float64)
    coef, *_ = np.linalg.lstsq(a, mean[ys, xs], rcond=None)
    plane = coef[0] * np.arange(mean.shape[1])[None, :] + coef[1] * np.arange(mean.shape[0])[:, None] + coef[2]
    return mean - plane  # +: 평면보다 멀다, -: 평면보다 가깝다


def to_image(res):
    # 가까움(-)을 빨강으로 보이게 부호를 뒤집어 색칠
    v = np.clip(-np.nan_to_num(res), -RANGE_MM, RANGE_MM)
    img8 = ((v + RANGE_MM) / (2 * RANGE_MM) * 255).astype(np.uint8)
    img = cv2.applyColorMap(img8, cv2.COLORMAP_JET)
    img[np.isnan(res)] = 0
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    return img


def main(paths):
    if not paths:
        print(__doc__)
        return
    for p in paths:
        stack = np.load(p)
        res = residual_map(stack)
        h, w = res.shape
        q = lambda a: np.nanmean(a)
        corners = [q(res[: h // 4, : w // 4]), q(res[: h // 4, -w // 4:]), q(res[-h // 4:, : w // 4]), q(res[-h // 4:, -w // 4:])]
        center = q(res[3 * h // 8: 5 * h // 8, 3 * w // 8: 5 * w // 8])
        out = p.replace(".npy", "_residual.png")
        cv2.imwrite(out, to_image(res))
        print(f"{p}")
        print(f"  평면 오차 RMS {np.sqrt(np.nanmean(res ** 2)):.2f} mm | 최소 {np.nanmin(res):.2f} / 최대 {np.nanmax(res):.2f} mm")
        print(f"  가운데 평균 {center:+.2f} mm | 네 귀퉁이 평균 {np.mean(corners):+.2f} mm (+는 평면보다 멂)")
        print(f"  그림 저장: {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
