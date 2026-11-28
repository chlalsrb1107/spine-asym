"""
Gemini 335L 기초 실험 코드 (실험 1 예열 / 실험 2 IMU / 실험 3·4 평판)
사용법 (Viewer는 반드시 닫고 실행)
  python sensor_test.py info                          # 장치 정보만 출력
  python sensor_test.py warmup                        # 실험1: 30분, 1분마다 중앙 거리 기록
  python sensor_test.py imu 15                        # 실험2: 폰으로 잰 각도(도) 입력, 5초 기록
  python sensor_test.py plate 700 off 0               # 실험3·4: 줄자거리(mm) 필터(on/off) 판기울기(도)
  python sensor_test.py angle 60                      # 거치대 각도 확인: 목표 숙임각(도), 실시간 표시
  python sensor_test.py step 10 off                   # 단차 측정: 물체 실제 두께(mm) 필터(on/off)
  python sensor_test.py stairs 700 v off              # 계단 측정: 거리라벨(mm) 방향(v세로/h가로) 필터(on/off)
  python sensor_test.py stairs 700_step h off 45 1.5  # + 측정선 위치(화면 %) + 경계 기준(mm). 사람 등 단차용
  python sensor_test.py view h 45                     # 측정 전 위치 맞추기 (방향, 선 위치 %), q로 종료
  python sensor_test.py posture 이름 150              # 기립 지표: 어깨 높이차·체간 이동·허리선 (어깨 측정폭 mm)
결과는 같은 폴더에 warmup.csv / imu.csv / plate.csv 로 한 줄씩 쌓인다.
pyorbbecsdk v2 예제 구조로 작성했고 실제 카메라에서 테스트하지 못했다. 오류가 나면 메시지를 보내 수정한다.
"""
import sys, os, csv, time, math, warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)   # 빈 화소 평균 경고 숨김 (결과에 영향 없음)
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat

ROI = 200          # 중앙 영역 크기(화소)
FRAMES = 150       # 5초 x 30fps
OFFSET_MM = 4.08   # 깊이 0점: 앞 유리에서 안쪽 (데이터시트)

def imwrite_u(path, img):
    """한글 파일 이름도 저장되게 (윈도우에서 cv2.imwrite는 한글 경로를 저장 못 하고 조용히 실패함)"""
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok: buf.tofile(path)
    return ok

def imread_u(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def save(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new: w.writerow(header)
        w.writerow(row)

def start_depth(pipeline):
    cfg = Config()
    pl = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    try:
        prof = pl.get_video_stream_profile(1280, 800, OBFormat.Y16, 30)
    except Exception:
        prof = pl.get_default_video_stream_profile()
    cfg.enable_stream(prof)
    pipeline.start(cfg)
    print(f"깊이 스트림: {prof.get_width()}x{prof.get_height()} @{prof.get_fps()}fps")

def start_depth_color(pipeline):
    """깊이 + 컬러 같이 켜기 (컬러 실패하면 깊이만)"""
    cfg = Config()
    pl = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    try: prof = pl.get_video_stream_profile(1280, 800, OBFormat.Y16, 30)
    except Exception: prof = pl.get_default_video_stream_profile()
    cfg.enable_stream(prof)
    has_color = False
    try:
        cl = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        cprof = None
        for fmt in (OBFormat.RGB, OBFormat.MJPG):
            try: cprof = cl.get_video_stream_profile(1280, 0, fmt, 30); break
            except Exception: pass
        if cprof is None: cprof = cl.get_default_video_stream_profile()
        cfg.enable_stream(cprof); has_color = True
    except Exception as e:
        print("컬러 스트림 켜기 실패(깊이만 진행):", e)
    pipeline.start(cfg)
    print(f"깊이 스트림: {prof.get_width()}x{prof.get_height()} @{prof.get_fps()}fps", "| 컬러 켬" if has_color else "")
    return has_color

def color_to_bgr(cf):
    import cv2
    w, h = cf.get_width(), cf.get_height()
    data = np.asanyarray(cf.get_data()); fmt = cf.get_format()
    if fmt == OBFormat.RGB: return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if fmt == OBFormat.BGR: return data.reshape(h, w, 3)
    if fmt == OBFormat.YUYV: return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    if fmt == OBFormat.UYVY: return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    if fmt == OBFormat.MJPG: return cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None

def grab_color(pipeline, tries=60):
    for _ in range(tries):
        fs = pipeline.wait_for_frames(1000)
        if fs is None: continue
        c = fs.get_color_frame()
        if c is not None:
            img = color_to_bgr(c)
            if img is not None: return img
    return None

def print_info(pipeline):
    try:
        info = pipeline.get_device().get_device_info()
        print("장치:", info.get_name(), "| SN:", info.get_serial_number(),
              "| FW:", info.get_firmware_version(), "| USB:", info.get_connection_type())
    except Exception as e:
        print("장치 정보 읽기 실패:", e)

def get_filters(pipeline, use):
    """use=True: Temporal·Spatial 필터만 켬 (HoleFilling 등은 사용 안 함)"""
    if not use: return []
    chosen = []
    try:
        sensor = pipeline.get_device().get_sensor(OBSensorType.DEPTH_SENSOR)
        for f in sensor.get_recommended_filters():
            name = f.get_name()
            if "Temporal" in name or "Spatial" in name:
                f.enable(True); chosen.append(f)
        print("사용 필터:", [f.get_name() for f in chosen])
    except Exception as e:
        print("필터 설정 실패(원본으로 진행):", e)
    return chosen

def grab(pipeline, filters=()):
    while True:
        frames = pipeline.wait_for_frames(1000)
        if frames is None: continue
        d = frames.get_depth_frame()
        if d is None: continue
        for f in filters:
            try:
                out = f.process(d)
                if out is not None: d = out.as_depth_frame()
            except Exception:
                pass
        h, w = d.get_height(), d.get_width()
        z = np.frombuffer(d.get_data(), dtype=np.uint16).reshape(h, w).astype(np.float32)
        return z * d.get_depth_scale()

def roi(img):
    h, w = img.shape
    return img[h//2-ROI//2:h//2+ROI//2, w//2-ROI//2:w//2+ROI//2]

def plane_rms(z, intr):
    """깊이 영역에 평면을 맞추고, 평면에서 벗어난 정도(RMS, mm)"""
    h, w = z.shape
    vv, uu = np.mgrid[0:h, 0:w]
    m = z > 0
    if m.sum() < 100: return float("nan")
    Z = z[m]
    X = (uu[m] - ROI/2) * Z / intr.fx
    Y = (vv[m] - ROI/2) * Z / intr.fy
    A = np.c_[X, Y, np.ones_like(X)]
    coef, *_ = np.linalg.lstsq(A, Z, rcond=None)
    return float(np.sqrt(np.mean((Z - A @ coef) ** 2)))

def plane_tilt(z, intr):
    """평판이 카메라 정면에서 얼마나 틀어졌는지 (좌우, 상하 각도). 0에 가까울수록 정면"""
    h, w = z.shape
    vv, uu = np.mgrid[0:h, 0:w]
    m = z > 0
    if m.sum() < 100: return float("nan"), float("nan")
    Z = z[m]; X = (uu[m] - ROI/2) * Z / intr.fx; Y = (vv[m] - ROI/2) * Z / intr.fy
    A = np.c_[X, Y, np.ones_like(X)]
    (a, b, c), *_ = np.linalg.lstsq(A, Z, rcond=None)
    return math.degrees(math.atan(a)), math.degrees(math.atan(b))

def mode_aim(pipeline):
    """평판을 정면으로 맞출 때 쓰는 실시간 표시"""
    start_depth(pipeline)
    intr = pipeline.get_camera_param().depth_intrinsic
    print("판이 정면이 되도록 좌우·상하가 0.0° 근처가 되게 맞추세요. 끝내려면 Ctrl+C")
    while True:
        z = np.mean([roi(grab(pipeline)) for _ in range(10)], axis=0)
        tx, ty = plane_tilt(z, intr)
        dist = float(np.mean(z[z > 0])) if (z > 0).any() else float("nan")
        ok = "  << 정면 OK" if abs(tx) < 0.5 and abs(ty) < 0.5 else ""
        print(f"\r거리 {dist:7.1f} mm   판 좌우 {tx:+5.2f}°   상하 {ty:+5.2f}°{ok}      ", end="", flush=True)

def mode_warmup(pipeline):
    start_depth(pipeline); print_info(pipeline)
    t0 = time.time()
    print("30분 동안 1분마다 기록합니다. 센서·벽·조명을 건드리지 마세요. 중단: Ctrl+C")
    for minute in range(31):
        while time.time() - t0 < minute * 60: time.sleep(0.5)
        vals = [roi(grab(pipeline)) for _ in range(30)]
        s = np.array(vals); s = np.where(s > 0, s, np.nan)
        mean = float(np.nanmean(s))
        print(f"{minute:2d}분  중앙 평균 {mean:.2f} mm")
        save("warmup.csv", ["시각", "경과_분", "중앙평균_mm"],
             [time.strftime("%H:%M:%S"), minute, round(mean, 3)])

def mode_imu(pipeline, phone_deg):
    cfg = Config()
    cfg.enable_accel_stream()
    pipeline.start(cfg)
    from pyorbbecsdk import OBFrameType
    acc, t0 = [], time.time()
    while time.time() - t0 < 5:
        fr = pipeline.wait_for_frames(100)
        if fr is None: continue
        a = fr.get_frame(OBFrameType.ACCEL_FRAME)
        if a is None: continue
        a = a.as_accel_frame()
        acc.append((a.get_x(), a.get_y(), a.get_z()))
    ax, ay, az = np.mean(acc, axis=0)
    g = math.sqrt(ax*ax + ay*ay + az*az)
    # 가장 큰 축을 "아래"로 보고, 나머지 두 축 합을 수평 성분으로 기울기 계산
    comp = {"x": ax, "y": ay, "z": az}
    down = max(comp, key=lambda k: abs(comp[k]))
    horiz = math.sqrt(g*g - comp[down]**2)
    tilt = math.degrees(math.atan2(horiz, abs(comp[down])))
    print(f"가속도 평균 x={ax:.3f} y={ay:.3f} z={az:.3f} (크기 {g:.3f})")
    print(f"아래 방향 축: {down} ({'+' if comp[down] > 0 else '-'}) | 계산 기울기 {tilt:.2f}° | 폰 {phone_deg}° | 차이 {tilt-phone_deg:+.2f}°")
    save("imu.csv", ["시각", "폰각도", "ax", "ay", "az", "아래축", "계산기울기", "차이"],
         [time.strftime("%H:%M:%S"), phone_deg, round(ax, 4), round(ay, 4), round(az, 4),
          down + ("+" if comp[down] > 0 else "-"), round(tilt, 2), round(tilt - phone_deg, 2)])

OFFSET_FILE = "imu_offset.json"

def read_tilt(pipeline, seconds=3.0):
    """IMU 가속도를 seconds 동안 평균해서 (좌우, 앞뒤) 기울기(도) 반환"""
    from pyorbbecsdk import OBFrameType
    acc, t0 = [], time.time()
    while time.time() - t0 < seconds:
        fr = pipeline.wait_for_frames(100)
        if fr is None: continue
        a = fr.get_frame(OBFrameType.ACCEL_FRAME)
        if a is None: continue
        a = a.as_accel_frame()
        acc.append((a.get_x(), a.get_y(), a.get_z()))
    ax, ay, az = np.mean(acc, axis=0)
    return math.degrees(math.atan2(ax, abs(ay))), math.degrees(math.atan2(az, abs(ay)))

def load_offset():
    import json
    if os.path.exists(OFFSET_FILE):
        d = json.load(open(OFFSET_FILE, encoding="utf-8"))
        return d["roll"], d["pitch"]
    return 0.0, 0.0

def mode_calib(pipeline):
    """180도 뒤집기 방법: 책상이 기울어져 있어도 IMU 자체의 0점 오차를 구한다"""
    import json
    cfg = Config(); cfg.enable_accel_stream(); pipeline.start(cfg)
    input("1) 카메라를 단단하고 평평한 면에 직접 놓고(삼각대 X), 바닥 윤곽을 테이프로 표시한 뒤 Enter")
    r1, p1 = read_tilt(pipeline)
    print(f"   첫 번째: 좌우 {r1:+.2f}°, 앞뒤 {p1:+.2f}°")
    input("2) 같은 자리에서 카메라를 180도 돌려(렌즈가 반대쪽을 보게) 표시한 윤곽에 맞춘 뒤 Enter")
    r2, p2 = read_tilt(pipeline)
    print(f"   두 번째: 좌우 {r2:+.2f}°, 앞뒤 {p2:+.2f}°")
    off_r, off_p = (r1 + r2) / 2, (p1 + p2) / 2
    print(f"\nIMU 자체 0점 오차: 좌우 {off_r:+.2f}°, 앞뒤 {off_p:+.2f}°")
    print(f"책상 기울기:       좌우 {(r1 - r2)/2:+.2f}°, 앞뒤 {(p1 - p2)/2:+.2f}°")
    json.dump({"roll": off_r, "pitch": off_p, "date": time.strftime("%Y-%m-%d %H:%M")},
              open(OFFSET_FILE, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"-> {OFFSET_FILE} 에 저장. 이제 level 모드가 이 오차를 자동으로 빼고 보여준다.")

def mode_level(pipeline):
    """카메라를 수평으로 맞출 때 쓰는 실시간 표시. 좌우·앞뒤 기울기가 0°가 되게 볼헤드를 조절"""
    cfg = Config()
    cfg.enable_accel_stream()
    pipeline.start(cfg)
    from pyorbbecsdk import OBFrameType
    off_r, off_p = load_offset()
    print(f"IMU 0점 보정값 적용: 좌우 {off_r:+.2f}°, 앞뒤 {off_p:+.2f}° (calib 안 했으면 0)")
    print("볼헤드를 조절해서 좌우·앞뒤가 모두 0.0° 근처가 되게 맞추세요. 끝내려면 Ctrl+C")
    buf = []
    while True:
        fr = pipeline.wait_for_frames(100)
        if fr is None: continue
        a = fr.get_frame(OBFrameType.ACCEL_FRAME)
        if a is None: continue
        a = a.as_accel_frame()
        buf.append((a.get_x(), a.get_y(), a.get_z()))
        if len(buf) < 30: continue              # 약 30개 평균해서 흔들림 줄이기
        ax, ay, az = np.mean(buf, axis=0); buf = []
        roll = math.degrees(math.atan2(ax, abs(ay))) - off_r     # 좌우 기울기
        pitch = math.degrees(math.atan2(az, abs(ay))) - off_p    # 앞뒤 기울기
        ok = "  << 수평 OK" if abs(roll) < 0.3 and abs(pitch) < 0.3 else ""
        print(f"\r좌우 {roll:+5.2f}°   앞뒤 {pitch:+5.2f}°{ok}          ", end="", flush=True)

def mode_plate(pipeline, tape_mm, use_filter, tilt_deg):
    start_depth(pipeline); print_info(pipeline)
    intr = pipeline.get_camera_param().depth_intrinsic
    filters = get_filters(pipeline, use_filter)
    for _ in range(30): grab(pipeline, filters)          # 필터 안정화용으로 버림
    stack = np.array([roi(grab(pipeline, filters)) for _ in range(FRAMES)])
    valid = stack > 0
    hole = 100 * (1 - valid.mean())
    s = np.where(valid, stack, np.nan)
    spatial = np.nanmean([plane_rms(f, intr) for f in stack[:10]])
    temporal = float(np.nanmedian(np.nanstd(s, axis=0)))
    avg = np.nan_to_num(np.nanmean(s, axis=0))
    spatial_avg = plane_rms(avg, intr)
    tx, ty = plane_tilt(avg, intr)
    mean = float(np.nanmean(s)); true = tape_mm + OFFSET_MM
    print(f"\n줄자 {tape_mm}mm (보정 {true:.1f}) | 필터 {'켬' if use_filter else '끔'} | 판기울기 {tilt_deg}°")
    print(f"평균 거리 {mean:.1f}mm  오차 {mean-true:+.1f}mm  | 판 틀어짐 좌우 {tx:+.2f}° 상하 {ty:+.2f}°")
    print(f"공간 노이즈 {spatial:.2f}mm | 시간 노이즈 {temporal:.2f}mm | "
          f"150장 평균 후 {spatial_avg:.2f}mm | 빈 곳 {hole:.1f}%")
    save("plate.csv", ["시각", "줄자_mm", "필터", "판기울기", "평균_mm", "오차_mm",
                       "공간노이즈_mm", "시간노이즈_mm", "평균후공간_mm", "빈곳_%", "판좌우_deg", "판상하_deg"],
         [time.strftime("%H:%M:%S"), tape_mm, "on" if use_filter else "off", tilt_deg,
          round(mean, 2), round(mean - true, 2), round(spatial, 3), round(temporal, 3),
          round(spatial_avg, 3), round(hole, 2), round(tx, 2), round(ty, 2)])

def mode_angle(pipeline, target=60.0):
    """거치대 확인용: 카메라 광축이 수평에서 아래로 몇 도 숙여졌는지, 좌우로 몇 도 돌았는지 실시간 표시.
    가속도계는 정지 시 '중력의 반대(위쪽 1g)'를 재므로, 아래로 숙이면 az가 음수가 된다."""
    cfg = Config(); cfg.enable_accel_stream(); pipeline.start(cfg)
    from pyorbbecsdk import OBFrameType
    off_r, off_p = load_offset()
    print(f"목표: 수평에서 아래로 {target:.1f}° (= 수직 기준 {90-target:.1f}°).  Ctrl+C로 끝내면 마지막 값이 angle.csv에 저장")
    buf, last = [], None
    try:
        while True:
            fr = pipeline.wait_for_frames(100)
            if fr is None: continue
            a = fr.get_frame(OBFrameType.ACCEL_FRAME)
            if a is None: continue
            a = a.as_accel_frame()
            buf.append((a.get_x(), a.get_y(), a.get_z()))
            if len(buf) < 60: continue
            ax, ay, az = np.mean(buf, axis=0); buf = []
            g = math.sqrt(ax*ax + ay*ay + az*az)
            down = math.degrees(math.asin(min(1.0, abs(az) / g))) + (off_p if az < 0 else -off_p)  # 광축 숙임각
            side = math.degrees(math.asin(max(-1.0, min(1.0, ax / g))))            # 좌우 기울어짐(X축)
            ratio = abs(ay) / abs(az) if abs(az) > 1e-6 else float("inf")
            ok = "  << OK" if abs(down - target) <= 1.0 and abs(side) <= 0.5 else ""
            print(f"\r숙임 {down:6.2f}° (목표와 {down-target:+.2f}°)  좌우 {side:+5.2f}°  |Y|/|Z| {ratio:.3f}{ok}      ",
                  end="", flush=True)
            last = (ax, ay, az, down, side, ratio)
    except KeyboardInterrupt:
        print()
    if last:
        ax, ay, az, down, side, ratio = last
        save("angle.csv", ["시각", "목표_deg", "ax", "ay", "az", "숙임_deg", "좌우_deg", "Y/Z"],
             [time.strftime("%H:%M:%S"), target, round(ax, 4), round(ay, 4), round(az, 4),
              round(down, 2), round(side, 2), round(ratio, 3)])
        print(f"저장: 숙임 {down:.2f}°, 좌우 {side:+.2f}° -> angle.csv")

STEP_IN = 30      # 물체 윗면을 재는 가운데 사각형 (화소)
STEP_OUT = 130    # 이 사각형 밖을 바닥면(기준 평면)으로 사용 (화소)
STEP_ROI = 300    # 전체 계산 영역 (화소)

def step_height(z, intr):
    """가운데 물체 윗면이 주변 평면보다 얼마나 튀어나왔는지(mm). 평면이 비스듬해도 됨"""
    H, W = z.shape
    cy, cx = H // 2, W // 2
    r = STEP_ROI // 2
    sub = z[cy-r:cy+r, cx-r:cx+r]
    vv, uu = np.mgrid[cy-r:cy+r, cx-r:cx+r]
    X = (uu - intr.cx) * sub / intr.fx
    Y = (vv - intr.cy) * sub / intr.fy
    dv, du = np.abs(vv - cy), np.abs(uu - cx)
    outer = (sub > 0) & ((dv > STEP_OUT // 2) | (du > STEP_OUT // 2))
    inner = (sub > 0) & (dv < STEP_IN // 2) & (du < STEP_IN // 2)
    if outer.sum() < 500 or inner.sum() < 50:
        return float("nan"), float(inner.sum()) / (STEP_IN * STEP_IN)
    A = np.c_[X[outer], Y[outer], np.ones(outer.sum())]
    (a, b, c), *_ = np.linalg.lstsq(A, sub[outer], rcond=None)
    n = math.sqrt(a * a + b * b + 1)
    h = (a * X[inner] + b * Y[inner] + c - sub[inner]) / n     # 카메라 쪽으로 튀어나오면 +
    return float(np.mean(h)), float(inner.sum()) / (STEP_IN * STEP_IN)

def mode_step(pipeline, true_mm, use_filter):
    """평평한 바닥(무광)에 두께를 아는 물체(5~10 cm 크기)를 화면 정가운데에 두고 높이차를 잰다"""
    start_depth(pipeline)
    intr = pipeline.get_camera_param().depth_intrinsic
    filters = get_filters(pipeline, use_filter)
    print("물체를 화면 정가운데에 두세요 (가로세로 5~10 cm, 무광). 3초 뒤 시작합니다.")
    time.sleep(3)
    for _ in range(30): grab(pipeline, filters)
    hs, frames = [], []
    for i in range(FRAMES):
        z = grab(pipeline, filters)
        frames.append(z)
        h, valid = step_height(z, intr)
        hs.append(h)
    hs = np.array(hs)
    zavg = np.nanmean(np.where(np.array(frames) > 0, np.array(frames), np.nan), axis=0)
    zavg = np.nan_to_num(zavg, nan=0.0)
    h_avg, valid = step_height(zavg, intr)
    one = float(np.nanmean(hs)); sd = float(np.nanstd(hs))
    print(f"실제 두께 {true_mm:.1f} mm")
    print(f"  프레임 1장씩: 평균 {one:.2f} mm, 표준편차 {sd:.2f} mm (흔들림)")
    print(f"  150프레임 평균 후: {h_avg:.2f} mm  →  오차 {h_avg - true_mm:+.2f} mm")
    print(f"  물체 윗면 유효 화소 {valid*100:.0f}%")
    save("step.csv", ["시각", "실제_mm", "필터", "1장평균_mm", "1장표준편차_mm", "평균후_mm", "오차_mm", "윗면유효_%"],
         [time.strftime("%H:%M:%S"), true_mm, "on" if use_filter else "off",
          round(one, 2), round(sd, 2), round(h_avg, 2), round(h_avg - true_mm, 2), round(valid * 100)])
    print("step.csv 에 저장")

def _fill_small_holes(p, max_hole=3):
    """깊이 0인 짧은 구멍(max_hole 화소 이하)만 양옆 값으로 채운다. 긴 구멍은 0으로 남겨 면을 끊는다"""
    p = p.astype(float).copy(); n = len(p); i = 0
    while i < n:
        if p[i] <= 0:
            j = i
            while j < n and p[j] <= 0: j += 1
            if 0 < i and j < n and j - i <= max_hole:
                p[i:j] = np.linspace(p[i - 1], p[j], j - i + 2)[1:-1]
            i = j
        else:
            i += 1
    return p

def seg_fit(prof, a, e):
    """구간 [a, e]에 직선을 맞춤 -> (기울기, 절편, 잔차RMS). x는 화소 번호 그대로"""
    x = np.arange(a, e + 1); v = prof[a:e + 1]; m = v > 0
    if m.sum() < 3: return 0.0, float(np.median(v[m])) if m.any() else 0.0, 0.0
    k, c = np.polyfit(x[m], v[m], 1)
    return float(k), float(c), float(np.sqrt(np.mean((v[m] - (k * x[m] + c)) ** 2)))

def find_steps(prof, min_len=6, edge_mm=1.5, L=12, w=1, merge_mm=1.0):
    """깊이 단면에서 단차 경계를 찾고, 경계 사이의 면을 돌려준다. 반환: [(시작, 끝, 깊이mm)]
    [사람 등 버전] 등은 휘어 있어서 '평평한 면'을 찾는 대신 '툭 끊기는 경계'를 찾는다.
    각 위치에서 왼쪽 L화소와 오른쪽 L화소에 각각 직선을 맞추고, 그 위치에서 두 직선의 높이 차이를 본다.
      - 등처럼 부드럽게 휘는 곳: 두 직선이 거의 이어져서 차이가 작음
      - 단차(종이·책 모서리): 두 직선이 edge_mm 이상 어긋남 -> 경계
    먼 곳은 노이즈가 커서 기준을 거리 제곱에 비례해 키운다 (먼 벽이 조각나지 않게)."""
    p = _fill_small_holes(prof)
    n = len(p); ok = p > 0
    jump = np.zeros(n)
    for i in range(L + w, n - L - w):
        li = np.arange(i - w - L, i - w); ri = np.arange(i + w + 1, i + w + 1 + L)
        if not (ok[li].all() and ok[ri].all()): continue
        kl, cl = np.polyfit(li, p[li], 1); kr, cr = np.polyfit(ri, p[ri], 1)
        jump[i] = (kr * i + cr) - (kl * i + cl)
    thr = edge_mm * np.maximum(1.0, p / 700.0) ** 2
    mag = np.abs(jump)
    edges = [i for i in range(n) if mag[i] >= thr[i] and mag[i] == mag[max(0, i - w - 2):i + w + 3].max()]
    cuts = sorted(set(edges))
    # 경계와 긴 구멍을 기준으로 구간 나누기
    bounds, start = [], 0
    for c in cuts + [n]:
        bounds.append((start, c - (w + 1) if c < n else n - 1)); start = c + w + 1
    segs = []
    for (a0, e0) in bounds:
        i = a0
        while i <= e0:                                    # 긴 구멍(0)으로 다시 나눔
            if p[i] <= 0: i += 1; continue
            j = i
            while j <= e0 and p[j] > 0: j += 1
            if j - i >= min_len:
                k, c, rms = seg_fit(p, i, j - 1); d = float(np.median(p[i:j]))
                if abs(k) < 1.5 * max(1.0, d / 700) ** 2 and rms < max(1.0, 0.002 * d):   # 비스듬한 책상·심하게 휜 곳 제외
                    segs.append([i, j - 1, d])
            i = j
    merged = []
    for s_ in segs:
        if merged and s_[0] - merged[-1][1] <= 2 * (w + 1) + 1 and abs(s_[2] - merged[-1][2]) < merge_mm:
            m_ = merged[-1]; m_[1] = s_[1]; v = p[m_[0]:m_[1] + 1]; m_[2] = float(np.median(v[v > 0]))
        else:
            merged.append(s_)
    return [tuple(m) for m in merged]

def step_diff(prof, prev, cur, near=12):
    """앞 면과 차이: 두 면이 붙어 있으면 경계 위치에서 두 면의 직선값 차이(기울어진 면도 정확),
    떨어져 있으면 중앙값 차이"""
    p = _fill_small_holes(prof)
    if cur[0] - prev[1] <= near:
        b = (prev[1] + cur[0]) / 2
        k1, c1, _ = seg_fit(p, prev[0], prev[1]); k2, c2, _ = seg_fit(p, cur[0], cur[1])
        return (k2 * b + c2) - (k1 * b + c1)
    return cur[2] - prev[2]

def mode_view(pipeline, orient="v", pos=50.0):
    """측정 전 위치 맞추기: RGB와 깊이를 실시간으로 보여주고 가운데 측정선을 표시 (q 또는 ESC로 종료)"""
    import cv2
    has_color = start_depth_color(pipeline)
    print("계단이 흰 선 위에 오도록 맞추세요. 끝내려면 창을 누르고 q")
    while True:
        fs = pipeline.wait_for_frames(1000)
        if fs is None: continue
        d = fs.get_depth_frame()
        if d is None: continue
        h, w = d.get_height(), d.get_width()
        z = np.frombuffer(d.get_data(), dtype=np.uint16).reshape(h, w).astype(np.float32) * d.get_depth_scale()
        m = z > 0
        if m.sum() < 100: continue
        c = z[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]; c = c[c > 0]
        if c.size:   # 가운데 거리 ±40mm만 색으로 펼쳐서 등 위 얇은 단차도 색 차이로 보이게
            lo, hi = float(np.median(c)) - 40, float(np.median(c)) + 40
        else:
            lo, hi = np.percentile(z[m], 2), np.percentile(z[m], 98)
        dimg = cv2.applyColorMap(np.clip((z - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        dimg[~m] = 0
        if orient == "h": y_ = int(h * pos / 100); cv2.line(dimg, (0, y_), (w, y_), (255, 255, 255), 2)
        else: x_ = int(w * pos / 100); cv2.line(dimg, (x_, 0), (x_, h), (255, 255, 255), 2)
        cv2.putText(dimg, f"center {np.median(c):.0f} mm" if c.size else "center --", (12, 40), 0, 1.0, (255, 255, 255), 2)
        panels = []
        if has_color:
            cf = fs.get_color_frame()
            if cf is not None:
                rgb = color_to_bgr(cf)
                if rgb is not None: panels.append(rgb)
        panels.append(dimg)
        hh = 480
        panels = [cv2.resize(p, (int(p.shape[1] * hh / p.shape[0]), hh)) for p in panels]
        cv2.imshow("view - press q to quit", cv2.hconcat(panels))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27): break
    cv2.destroyAllWindows()

def mode_stairs(pipeline, label, orient, use_filter, pos=50.0, edge_mm=1.5, sets=3):
    """계단 모양 물체의 각 앞면까지 거리와 앞면 사이 간격을 잰다 (5초 x sets번)"""
    has_color = start_depth_color(pipeline)
    filters = get_filters(pipeline, use_filter)
    depth_img = None
    print(f"계단을 화면 가운데에 두고 움직이지 마세요. 3초 뒤 5초씩 {sets}번 촬영합니다.")
    time.sleep(3)
    for _ in range(30): grab(pipeline, filters)
    all_sets = []
    for sidx in range(1, sets + 1):
        print(f"\n--- {sidx}/{sets}번째 촬영 (5초) ---")
        frames = np.array([grab(pipeline, filters) for _ in range(FRAMES)], dtype=np.float32)
        valid = frames > 0
        zavg = np.where(valid.sum(0) > FRAMES // 2, np.nanmean(np.where(valid, frames, np.nan), axis=0), 0)
        zavg = np.nan_to_num(zavg)
        H, W = zavg.shape; b = 10
        LY, LX = int(H * pos / 100), int(W * pos / 100)        # 측정선 위치 (화면의 pos %)
        LY = int(np.clip(LY, b, H - b)); LX = int(np.clip(LX, b, W - b))
        if orient == "h":
            band = zavg[LY - b:LY + b, :]; fband = frames[:, LY - b:LY + b, :]; axis_name = f"가로(왼→오), 위에서 {pos:.0f}%"
        else:
            band = zavg[:, LX - b:LX + b].T; fband = frames[:, :, LX - b:LX + b].transpose(0, 2, 1); axis_name = f"세로(위→아래), 왼쪽에서 {pos:.0f}%"
        prof = np.nan_to_num(np.median(np.where(band > 0, band, np.nan), axis=0))
        try: dist = float(label)
        except ValueError: dist = 700.0
        ml = int(np.clip(6 * 700 / dist, 3, 10))           # 멀수록 면이 화면에서 작아지므로 최소 길이를 줄임
        steps = find_steps(prof, min_len=ml, edge_mm=edge_mm)
        print(f"[{label} mm, {axis_name}, 필터 {'on' if use_filter else 'off'}, 경계 기준 {edge_mm}mm]  찾은 면 {len(steps)}개")
        print(" 번호  화소 범위      거리(mm)   앞 면과 차이(mm)   흔들림(mm)")
        rows, prev, info = [], None, []
        for k, st in enumerate(steps, 1):
            a_, e, d = st
            per = [np.median(f[:, a_:e + 1][f[:, a_:e + 1] > 0]) for f in fband if (f[:, a_:e + 1] > 0).any()]
            noise = float(np.std(per)) if per else float("nan")
            dd = None if prev is None else step_diff(prof, prev, st)
            diff = "" if dd is None else f"{dd:+.1f}"
            print(f" {k:>3}  {a_:>4}~{e:<4}   {d:9.1f}   {diff:>14}   {noise:9.2f}")
            rows.append([k, a_, e, round(d, 1), "" if dd is None else round(dd, 1), round(noise, 2)])
            if d < dist * 1.5: info.append((d, dd if (prev is not None and prev[2] < dist * 1.5) else None))
            prev = st
        for r in rows:
            save("stairs.csv", ["시각", "거리라벨_mm", "방향", "필터", "회차", "번호", "시작화소", "끝화소", "거리_mm", "앞면과차이_mm", "흔들림_mm"],
                 [time.strftime("%H:%M:%S"), label, orient, "on" if use_filter else "off", sidx] + r)
        all_sets.append(info)   # 요약은 물체 면만 (뒤쪽 벽 제외)
        with open(f"stairs_profile_{label}_{sidx}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["화소", "거리_mm"]); [w.writerow([i, round(float(v), 2)]) for i, v in enumerate(prof)]
        if sidx == 1:
            try:
                import cv2
                z = zavg.copy(); m = z > 0
                lo, hi = np.percentile(z[m], 2), np.percentile(z[m], 98)
                img = cv2.applyColorMap(np.clip((z - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
                img[~m] = 0
                for (a_, e, d) in steps:
                    if orient == "h": cv2.line(img, (a_, LY), (e, LY), (255, 255, 255), 3); cv2.putText(img, f"{d:.0f}", (a_, LY - 12), 0, 0.6, (255, 255, 255), 2)
                    else: cv2.line(img, (LX, a_), (LX, e), (255, 255, 255), 3); cv2.putText(img, f"{d:.0f}", (LX + 14, (a_ + e) // 2), 0, 0.8, (255, 255, 255), 2)
                imwrite_u(f"stairs_{label}.png", img); depth_img = img
                print(f"그림 저장: stairs_{label}.png")
            except Exception as ex:
                print("(그림 저장은 건너뜀:", ex, ")")
    # 3번 결과 요약
    n = min(len(x) for x in all_sets)
    print(f"\n===== {label} mm 요약 ({sets}번 평균 ± 표준편차, 뒤쪽 벽 제외) =====")
    if any(len(x) != n for x in all_sets):
        print("주의: 회차마다 찾은 면 개수가 달라서 앞에서부터", n, "개만 비교합니다.")
    for k in range(n):
        ds = np.array([x[k][0] for x in all_sets])
        line = f" 면 {k+1}: 거리 {ds.mean():7.1f} ± {ds.std():.2f} mm"
        dfs = [x[k][1] for x in all_sets if x[k][1] is not None]
        if k > 0 and dfs:
            dfs = np.array(dfs); line += f"   앞 면과 차이 {dfs.mean():+6.1f} ± {dfs.std():.2f} mm"
        print(line)
    print("결과 저장: stairs.csv")
    # RGB + 깊이 사진 나란히 보여주기
    try:
        import cv2
        rgb = grab_color(pipeline) if has_color else None
        panels = []
        if rgb is not None:
            imwrite_u(f"stairs_{label}_rgb.png", rgb); panels.append(rgb)
        if depth_img is not None: panels.append(depth_img)
        if panels:
            hh = 480
            panels = [cv2.resize(p, (int(p.shape[1] * hh / p.shape[0]), hh)) for p in panels]
            view = cv2.hconcat(panels)
            cv2.putText(view, f"{label} mm", (12, 32), 0, 1.0, (255, 255, 255), 2)
            imwrite_u(f"stairs_{label}_view.png", view)
            print(f"사진 저장: stairs_{label}_rgb.png, stairs_{label}_view.png (왼쪽 RGB, 오른쪽 깊이)")
            cv2.imshow(f"stairs {label} mm - press any key", view)
            cv2.waitKey(0); cv2.destroyAllWindows()
    except Exception as ex:
        print("(사진 표시는 건너뜀:", ex, ")")

# =====================================================================
# 기립(정자세) 보조 지표: 어깨 높이차 · 체간 이동(VP–둔부선) · 허리선 비대칭
# 사용법: python stairs_test.py posture 이름 [어깨측정폭mm=150]
#   예)  python stairs_test.py posture minsoo
# 모든 값은 IMU로 잰 중력 방향 기준 (카메라가 조금 기울어도 보정)
# =====================================================================
GRID = 2.5   # 중력 좌표 격자 크기 (mm)

def read_up_vector(pipeline, seconds=2.0, flip=False):
    """IMU로 '위쪽' 방향을 카메라 좌표(x오른쪽, y아래, z앞)로 구한다. calib 보정값이 있으면 적용"""
    try:
        cfg = Config(); cfg.enable_accel_stream(); pipeline.start(cfg)
        from pyorbbecsdk import OBFrameType
        acc, t0 = [], time.time()
        while time.time() - t0 < seconds:
            fr = pipeline.wait_for_frames(100)
            if fr is None: continue
            a = fr.get_frame(OBFrameType.ACCEL_FRAME)
            if a is None: continue
            a = a.as_accel_frame(); acc.append((a.get_x(), a.get_y(), a.get_z()))
        pipeline.stop()
        ax, ay, az = np.mean(acc, axis=0)
    except Exception as e:
        print("IMU 읽기 실패 -> 카메라가 수평이라고 보고 계산:", e)
        try: pipeline.stop()
        except Exception: pass
        return np.array([0.0, -1.0, 0.0]), 0.0, 0.0
    off_r, off_p = load_offset()
    r = math.atan2(ax, abs(ay)) - math.radians(off_r)
    p_ = math.atan2(az, abs(ay)) - math.radians(off_p)
    s = -1.0 if ay > 0 else 1.0                      # 위쪽은 화면 위(-y)를 향하게 부호를 맞춤
    sx = -s if flip else s                           # flip: IMU 좌우축 부호가 카메라와 반대일 때
    up = np.array([sx * math.tan(r), -1.0, s * math.tan(p_)]); up /= np.linalg.norm(up)
    tilt = math.degrees(math.acos(min(1.0, -up[1])))
    if tilt > 15:
        print(f"주의: IMU 기울기가 {tilt:.1f}°로 너무 큼 (축이 다를 수 있음) -> 카메라 수평으로 보고 계산")
        return np.array([0.0, -1.0, 0.0]), math.degrees(r), math.degrees(p_)
    return up, math.degrees(r), math.degrees(p_)

def body_mask(z):
    """화면 가운데(등)와 비슷한 거리에 있는, 가운데와 이어진 덩어리 = 사람"""
    import cv2
    H, W = z.shape
    c = z[H // 2 - 15:H // 2 + 15, W // 2 - 15:W // 2 + 15]; c = c[c > 0]
    if c.size == 0: return None, 0.0
    z0 = float(np.median(c))
    band = ((z > 0) & (np.abs(z - z0) < 200)).astype(np.uint8)        # 등 거리 ±20cm만
    # 가는 연결(옆 벽·의자·옷걸이와 살짝 붙은 곳)을 끊기 위해 크게 깎은 뒤 가운데 덩어리만 고르고 다시 키움
    k = np.ones((15, 15), np.uint8)
    core = cv2.erode(band, k)
    n, lab = cv2.connectedComponents(core)
    cl = lab[H // 2 - 15:H // 2 + 15, W // 2 - 15:W // 2 + 15]; cl = cl[cl > 0]
    if cl.size == 0: return None, z0
    body = (lab == np.bincount(cl).argmax()).astype(np.uint8)
    body = cv2.dilate(body, k) & band
    return body > 0, z0

def to_grid(z, mask, intr, up):
    """사람 점들을 중력 좌표(좌우 x, 높이 h, 깊이 d) 격자로 옮긴다. 행 0이 가장 높은 곳"""
    import cv2
    vv, uu = np.nonzero(mask); Z = z[vv, uu]
    P = np.c_[(uu - intr.cx) * Z / intr.fx, (vv - intr.cy) * Z / intr.fy, Z]
    ex = np.array([1.0, 0, 0]) - up[0] * up; ex /= np.linalg.norm(ex)
    ez = np.cross(up, ex)
    X, Hh, D = P @ ex, P @ up, P @ ez
    H_, W_ = z.shape; zc = z[H_ // 2, W_ // 2]
    pc = np.array([(W_ // 2 - intr.cx) * zc / intr.fx, (H_ // 2 - intr.cy) * zc / intr.fy, zc])
    keep = np.abs(X - pc @ ex) < 330                                   # 몸 가운데 ±33cm 밖(벽 등)은 버림
    X, Hh, D = X[keep], Hh[keep], D[keep]
    x0, htop = X.min(), Hh.max()
    ix = ((X - x0) / GRID).astype(int); ih = ((htop - Hh) / GRID).astype(int)
    nr, nc = ih.max() + 1, ix.max() + 1
    cnt = np.zeros((nr, nc)); dsum = np.zeros((nr, nc))
    np.add.at(cnt, (ih, ix), 1); np.add.at(dsum, (ih, ix), D)
    occ = cv2.morphologyEx((cnt > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    dep = np.where(cnt > 0, dsum / np.maximum(cnt, 1), np.nan)
    return occ, dep, x0, htop, int((pc @ ex - x0) / GRID), (X, Hh)

def run_at(row, j, look=12):
    """row(참/거짓)에서 j를 포함하는 연속 구간 [l, r]. j가 비어 있으면 가까운 칸에서 시작"""
    n = len(row)
    if not (0 <= j < n): return None
    if not row[j]:
        cand = [k for k in range(max(0, j - look), min(n, j + look + 1)) if row[k]]
        if not cand: return None
        j = min(cand, key=lambda k: abs(k - j))
    l = j
    while l > 0 and row[l - 1]: l -= 1
    r = j
    while r < n - 1 and row[r + 1]: r += 1
    return l, r

def analyze_posture(occ, dep, x0, htop, jc, shoulder_off=150.0, pts=None):
    """격자에서 목(VP 대용)·어깨·허리·둔부선을 찾아 지표 계산. 값과 표시용 좌표를 돌려준다"""
    g = GRID; nr, nc = occ.shape
    hh = lambda r: htop - (r + 0.5) * g          # 행 -> 높이(mm)
    xx = lambda j: x0 + (j + 0.5) * g             # 열 -> 좌우(mm)
    width = np.zeros(nr); runs = [None] * nr
    for r in range(nr):
        rr = run_at(occ[r], jc)
        if rr: runs[r] = rr; width[r] = (rr[1] - rr[0] + 1) * g
    res = {}
    # 1) 어깨 줄: 위에서부터 처음으로 폭이 280mm 넘는 행
    rs = next((r for r in range(nr) if width[r] >= 280), None)
    if rs is None: raise RuntimeError("어깨를 못 찾음 (상체 전체가 화면에 들어왔는지 확인)")
    # 2) 목: 어깨 위 240mm 안에서 가장 좁은 곳 -> 그 가운데를 VP(경추 7번) 위치 대용으로 사용
    cand = [r for r in range(max(0, rs - int(240 / g)), rs) if width[r] >= 40]
    if not cand: raise RuntimeError("목을 못 찾음 (머리·목 깊이값이 비었을 수 있음)")
    rn = min(cand, key=lambda r: width[r])
    near = [r for r in range(rn - 4, rn + 5) if 0 <= r < nr and runs[r]]
    jv = float(np.mean([(runs[r][0] + runs[r][1]) / 2 for r in near]))
    res["vp_x"], res["vp_h"] = xx(jv), hh(rn)
    # 3) 어깨 높이: 목 가운데에서 좌우 shoulder_off(mm) 떨어진 열들의 맨 위 높이
    k = int(round(shoulder_off / g)); hw = int(round(20 / g))
    def top_h(jcol):
        if pts is not None:                       # 점 그대로 사용: 좌우 ±20mm 띠 안에서 가장 높은 쪽(상위 1%) 높이
            X, Hh = pts; xc = xx(jcol); band = np.abs(X - xc) < 20
            band &= Hh < res["vp_h"] + 10          # 머리는 제외 (목 높이보다 아래만)
            return float(np.percentile(Hh[band], 99)) if band.sum() > 30 else float("nan")
        hs = []
        for j in range(int(jcol) - hw, int(jcol) + hw + 1):
            if 0 <= j < nc and occ[rn:, j].any(): hs.append(hh(rn + np.argmax(occ[rn:, j])))
        return float(np.median(hs)) if hs else float("nan")
    res["sh_L"], res["sh_R"] = top_h(jv - k), top_h(jv + k)
    res["shoulder_diff"] = res["sh_R"] - res["sh_L"]          # + : 오른쪽 어깨가 높음
    # 4) 허리선: 어깨 아래 200~560mm에서 좌/우 몸통 가장자리가 가운데에 가장 가까운 곳
    rows = [r for r in range(rs + int(200 / g), min(nr, rs + int(560 / g))) if runs[r]]
    if not rows: raise RuntimeError("허리 구간이 화면에 없음")
    dl = {r: (jv - runs[r][0]) * g for r in rows}; dr = {r: (runs[r][1] - jv) * g for r in rows}
    rl = min(dl, key=dl.get); rr_ = min(dr, key=dr.get)
    res["waist_L"], res["waist_R"] = dl[rl], dr[rr_]
    res["waist_hL"], res["waist_hR"] = hh(rl), hh(rr_)
    res["waist_wdiff"] = res["waist_R"] - res["waist_L"]       # + : 오른쪽 허리가 가운데에서 더 멂
    res["waist_hdiff"] = res["waist_hR"] - res["waist_hL"]     # + : 오른쪽 허리 들어간 곳이 더 높음
    # 5) 둔부선(엉덩이 골): 허리 아래 100~320mm, 가운데 ±80mm에서 양쪽 엉덩이보다 깊은(먼) 골
    rw = (rl + rr_) // 2; cl = []
    for r in range(rw + int(100 / g), min(nr, rw + int(320 / g))):
        if not runs[r]: continue
        a_, b_ = runs[r]; d = dep[r, a_:b_ + 1].copy()
        ok = ~np.isnan(d)
        if ok.sum() < 20: continue
        d = np.interp(np.arange(len(d)), np.nonzero(ok)[0], d[ok]); d = np.convolve(d, np.ones(3) / 3, "same")
        q = int(round(80 / g)); s2 = int(round(100 / g))
        lo, hi = int(jv - q - a_), int(jv + q - a_)
        lo, hi = max(8, lo), min(len(d) - 8, hi)
        if hi <= lo: continue
        jj = lo + int(np.argmax(d[lo:hi]))
        if jj <= lo + 1 or jj >= hi - 2: continue          # 찾는 범위 끝에 걸리면 골이 아니라 몸이 휘어 멀어지는 것
        w3 = int(round(30 / g))
        if d[jj] < d[max(0, jj - w3):jj + w3 + 1].max(): continue   # 주변 3cm 안에서 가장 깊은 점이어야 골
        lmin = d[max(0, jj - s2):jj - 2].min(); rmin = d[jj + 3:jj + s2 + 1].min()
        prom = d[jj] - max(lmin, rmin)                      # 양쪽 엉덩이가 모두 골보다 4mm 이상 가까워야 함
        if prom >= 4: cl.append((r, a_ + jj, prom))
    if cl:
        res["cleft_x"] = xx(float(np.median([c[1] for c in cl]))); res["cleft_h"] = hh(min(c[0] for c in cl))
        res["trunk_shift"] = res["vp_x"] - res["cleft_x"]       # + : VP가 둔부선보다 오른쪽
        res["trunk_angle"] = math.degrees(math.atan2(res["trunk_shift"], res["vp_h"] - res["cleft_h"]))
    else:
        res["cleft_x"] = res["cleft_h"] = res["trunk_shift"] = res["trunk_angle"] = float("nan")
    res["_draw"] = dict(rn=rn, jv=jv, k=k, rl=rl, rr=rr_, runs=runs, cl=cl, rs=rs)
    return res

def draw_posture(occ, dep, res, title):
    import cv2
    d = res["_draw"]; nr, nc = occ.shape
    med = np.nanmedian(dep[occ & ~np.isnan(dep)]) if np.any(~np.isnan(dep)) else 0
    img = cv2.applyColorMap(np.clip((np.nan_to_num(dep, nan=med) - (med - 60)) / 120 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[~occ] = 0
    S = 2; img = cv2.resize(img, (nc * S, nr * S), interpolation=cv2.INTER_NEAREST)
    P = lambda j, r: (int((j + 0.5) * S), int((r + 0.5) * S))
    rn, jv, k = d["rn"], d["jv"], d["k"]
    cv2.line(img, P(jv, 0), P(jv, nr - 1), (255, 255, 255), 1)                                  # 목 가운데 수직선(다림줄)
    cv2.circle(img, P(jv, rn), 6, (255, 255, 255), -1); cv2.putText(img, "VP", P(jv + 4, rn), 0, 0.6, (255, 255, 255), 2)
    for jj, key in ((jv - k, "sh_L"), (jv + k, "sh_R")):
        if not math.isnan(res[key]):
            r = int(round((d["rn"] * 0 + (res["_htop"] - res[key]) / GRID) - 0.5))
            cv2.circle(img, P(jj, r), 6, (0, 255, 255), -1)
    rl, rr_, runs = d["rl"], d["rr"], d["runs"]
    cv2.circle(img, P(runs[rl][0], rl), 6, (255, 0, 255), -1); cv2.circle(img, P(runs[rr_][1], rr_), 6, (255, 0, 255), -1)
    for (r, j, _) in d["cl"]: cv2.circle(img, P(j, r), 2, (255, 255, 255), -1)
    cv2.putText(img, title, (8, 24), 0, 0.7, (255, 255, 255), 2)
    cv2.putText(img, "L", (8, nr * S - 12), 0, 0.8, (255, 255, 255), 2); cv2.putText(img, "R", (nc * S - 24, nr * S - 12), 0, 0.8, (255, 255, 255), 2)
    return img

def mode_posture(pipeline, name, shoulder_off=150.0, flip=False, sets=3):
    """정자세(기립) 촬영 -> 어깨 높이차, 체간 이동(VP–둔부선), 허리선 비대칭 (5초 x 3세트)"""
    import cv2
    up, rdeg, pdeg = read_up_vector(pipeline, flip=flip)
    print(f"IMU 기울기(보정 후): 좌우 {rdeg:+.2f}°, 앞뒤 {pdeg:+.2f}°  -> 이 기울기를 빼고 계산합니다")
    start_depth(pipeline)
    intr = pipeline.get_camera_param().depth_intrinsic
    for _ in range(30): grab(pipeline)
    keys = [("shoulder_diff", "어깨 높이차 (R-L, +는 오른쪽이 높음)"),
            ("trunk_shift", "체간 이동 VP-둔부선 (+는 VP가 오른쪽)"),
            ("trunk_angle", "VP-둔부선 기울기 (도)"),
            ("waist_wdiff", "허리 들어간 거리 차 (R-L)"),
            ("waist_hdiff", "허리 들어간 높이 차 (R-L)")]
    allv = []
    for s in range(1, sets + 1):
        input(f"\n[{s}/{sets}] 대상자: 발 표시에 서서 자세를 다시 잡고, 숨을 내쉰 뒤 멈추면 Enter (5초 촬영)")
        frames = np.array([grab(pipeline) for _ in range(FRAMES)], dtype=np.float32)
        print("   촬영 끝, 숨 쉬어도 됩니다. 계산 중...")
        valid = frames > 0
        z = np.nan_to_num(np.where(valid.sum(0) > FRAMES // 2, np.nanmean(np.where(valid, frames, np.nan), axis=0), 0))
        mask, z0 = body_mask(z)
        if mask is None:
            print("   사람을 못 찾음: 화면 가운데에 등이 오게 하세요"); continue
        try:   # 사람으로 잡힌 영역 확인용 그림 (밝은 부분 = 사람으로 인식)
            zz = np.clip((z - (z0 - 300)) / 600 * 255, 0, 255).astype(np.uint8)
            chk = cv2.applyColorMap(zz, cv2.COLORMAP_JET); chk[~mask] = (chk[~mask] * 0.25).astype(np.uint8); chk[z <= 0] = 0
            imwrite_u(f"posture_{name}_{s}_mask.png", chk)
        except Exception:
            pass
        occ, dep, x0, htop, jc, pts = to_grid(z, mask, intr, up)
        try:
            res = analyze_posture(occ, dep, x0, htop, jc, shoulder_off, pts)
        except RuntimeError as e:
            print("   계산 실패:", e); continue
        res["_htop"] = htop
        print(f"   등 가운데 거리 {z0:.0f} mm")
        for k_, lab in keys:
            unit = "°" if k_ == "trunk_angle" else " mm"
            print(f"   {lab:<34} {res[k_]:+7.1f}{unit}")
        print(f"   (어깨 L {res['sh_L']:.0f} / R {res['sh_R']:.0f} mm, 허리 L {res['waist_L']:.0f} / R {res['waist_R']:.0f} mm, "
              f"둔부선 {'찾음' if not math.isnan(res['cleft_x']) else '못 찾음'})")
        save("posture.csv", ["시각", "이름", "세트", "등거리_mm", "IMU좌우_deg", "IMU앞뒤_deg", "어깨측정폭_mm"] + [k_ for k_, _ in keys]
             + ["어깨L_h", "어깨R_h", "허리L_mm", "허리R_mm"],
             [time.strftime("%H:%M:%S"), name, s, round(z0), round(rdeg, 2), round(pdeg, 2), shoulder_off]
             + [round(res[k_], 2) for k_, _ in keys] + [round(res["sh_L"], 1), round(res["sh_R"], 1), round(res["waist_L"], 1), round(res["waist_R"], 1)])
        img = draw_posture(occ, dep, res, f"{name} set{s}")
        imwrite_u(f"posture_{name}_{s}.png", img)
        allv.append(res)
    if not allv: return
    print(f"\n===== {name} 요약 ({len(allv)}세트 평균 ± 표준편차) =====")
    for k_, lab in keys:
        v = np.array([r[k_] for r in allv]); v = v[~np.isnan(v)]
        unit = "°" if k_ == "trunk_angle" else " mm"
        print(f" {lab:<34} " + (f"{v.mean():+7.1f} ± {v.std():.1f}{unit}" if v.size else "   (못 찾음)"))
    print(f"결과: posture.csv, 그림: posture_{name}_1~{len(allv)}.png (흰 점 VP, 노란 점 어깨, 분홍 점 허리, 작은 흰 점 둔부선)")
    print(f"사람 인식 영역 확인: posture_{name}_1_mask.png (밝은 부분이 사람으로 잡힌 곳, 어두운 부분은 제외)")
    try:
        im = imread_u(f"posture_{name}_1.png"); cv2.imshow(f"posture {name} - press any key", im); cv2.waitKey(0); cv2.destroyAllWindows()
    except Exception:
        pass


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "info"
    p = Pipeline()
    try:
        if mode == "info":
            start_depth(p); print_info(p)
        elif mode == "warmup":
            mode_warmup(p)
        elif mode == "aim":
            mode_aim(p)
        elif mode == "calib":
            mode_calib(p)
        elif mode == "level":
            mode_level(p)
        elif mode == "imu":
            mode_imu(p, float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
        elif mode == "plate":
            mode_plate(p, float(sys.argv[2]), sys.argv[3].lower() == "on",
                       float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
        elif mode == "view":
            mode_view(p, sys.argv[2] if len(sys.argv) > 2 else "v", float(sys.argv[3]) if len(sys.argv) > 3 else 50.0)
        elif mode == "stairs":
            mode_stairs(p, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "v", len(sys.argv) > 4 and sys.argv[4] == "on",
                        float(sys.argv[5]) if len(sys.argv) > 5 else 50.0, float(sys.argv[6]) if len(sys.argv) > 6 else 1.5)
        elif mode == "step":
            mode_step(p, float(sys.argv[2]), len(sys.argv) > 3 and sys.argv[3] == "on")
        elif mode == "angle":
            mode_angle(p, float(sys.argv[2]) if len(sys.argv) > 2 else 60.0)
        elif mode == "posture":
            mode_posture(p, sys.argv[2] if len(sys.argv) > 2 else "person", float(sys.argv[3]) if len(sys.argv) > 3 else 150.0,
                         len(sys.argv) > 4 and sys.argv[4] == "flip")
        else:
            print("모드: info / warmup / aim / calib / level / imu 각도 / plate 거리 on|off 기울기 / angle 60 / step 두께 on|off / stairs 거리 v|h on|off / view v|h")
    finally:
        try: p.stop()
        except Exception: pass
