"""가상 카메라·자세 모델. 카메라 없이 화면을 개발하거나 시연할 때 쓴다 (server.py --demo).
등 모양은 좌우로 TILT_DEG만큼 기울인 곡면이라, 분석이 맞으면 θ가 이 값 근처로 나온다."""
import math
import time
import types

import cv2
import numpy as np

import pose_test as pt

TILT_DEG = 4.0
FX_D, CX_D, CY_D, FX_C, CX_C, CY_C = 409.5, 420.0, 237.0, 613.3, 638.5, 346.3
CAL = dict(depth=types.SimpleNamespace(fx=FX_D, fy=FX_D, cx=CX_D, cy=CY_D, width=848, height=480),
           rgb=types.SimpleNamespace(fx=FX_C, fy=FX_C, cx=CX_C, cy=CY_C, width=1280, height=720),
           R=np.eye(3), t=np.array([-23.9, 0.1, 0.05]))
INTR = dict(fx=FX_D, fy=FX_D, cx=CX_D, cy=CY_D, source="demo")


class Demo:
    def __init__(self):
        self.t0, self.rng, self.phase = time.time(), np.random.default_rng(0), "WAIT"
        self.noise = self.rng.normal(0, 0.7, (480, 848)).astype(np.float32)
        self.uu = (np.arange(848) - CX_D) / FX_D

    def restart(self):
        self.t0, self.phase = time.time(), "WAIT"

    def follow(self, phase):
        """촬영 단계에 맞춰 움직인다: STEP이 되면 나갔다가 다시 들어온다."""
        if phase == "STEP" and self.phase != "STEP":
            self.t0 = time.time() + 2.5
        self.phase = phase

    def pose(self):
        """(있음, 좌우 mm, 거리 mm): 멀리서 다가와 서 있다가 잠깐 나갔다 온다."""
        t = time.time() - self.t0
        if t < 0:
            return False, 0.0, 700.0
        far = max(0.0, 2.0 - t) * 90
        return True, 3 * math.sin(2.5 * t), 700 + far + 2 * math.sin(1.9 * t)

    def read(self):
        time.sleep(1 / 30)
        on, x, d = self.pose()
        z = np.full((480, 848), 2200, np.float32)
        img = np.full((720, 1280, 3), (92, 88, 84), np.uint8)
        if on:
            lat = self.uu * d - x
            row = d + 0.0009 * lat ** 2 - math.tan(math.radians(TILT_DEG)) * lat
            cols = np.abs(lat) < 170
            z[45:440, cols] = row[cols]
            c = int(CX_C + (x - 23.9) * FX_C / d)
            k = FX_C / d
            cv2.ellipse(img, (c, int(CY_C - 330 * k)), (int(65 * k), int(85 * k)), 0, 0, 360, (128, 122, 118), -1, cv2.LINE_AA)
            body = np.array([(-55, -290), (55, -290), (175, -225), (180, 60), (150, 215), (165, 420), (-165, 420), (-150, 215),
                             (-180, 60), (-175, -225)], float) * k + (c, CY_C)
            cv2.fillPoly(img, [body.astype(np.int32)], (150, 144, 138), cv2.LINE_AA)
        return z + np.roll(self.noise, int(self.rng.integers(800))), img, (0.0, -9.81, 0.0)

    def model(self, img):
        time.sleep(0.09)
        on, x, d = self.pose()
        kpts, scores = np.zeros((26, 2)), np.full(26, 0.85 if on else 0.2)
        k = FX_C / d
        for n, (px, py) in dict(L_shoulder=(-150, -205), R_shoulder=(150, -205), L_hip=(-90, 195), R_hip=(90, 195),
                                neck=(0, -235), mid_hip=(0, 195)).items():
            kpts[pt.POINTS[n]] = CX_C + (px + x - 23.9) * k, CY_C + py * k
        return (kpts + self.rng.normal(0, 1.5, kpts.shape))[None], scores[None]
