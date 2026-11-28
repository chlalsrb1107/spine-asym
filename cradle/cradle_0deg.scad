// =====================================================================
//  Gemini 335L 0° 크래들 (기립 촬영용) v1  — 6조 PBL
//  치수 출처: Gemini 330 Series Datasheet V1.1, 3.2.3 Gemini 335L 도면
//  열기: OpenSCAD (무료) → F6(렌더) → File > Export > STL
//
//  구조 (아래에서 위로)
//    [바닥판]  삼각대·스탠드 1/4-20 나사가 들어오는 판 (안쪽에 1/4-20 너트 끼움)
//    [기둥 2개] USB-C 플러그가 아래로 빠질 공간(높이 36mm)을 만드는 벽
//    [받침판]  카메라가 올라가는 판. 1/4-20 볼트 슬롯 + USB-C 홈
//    [양끝 벽 + 뒤 턱] 카메라가 항상 같은 자리에 앉게 하는 멈춤턱
//  좌표: X = 카메라 길이 방향(왼쪽 0), Y = 앞(0) → 뒤, Z = 위
//  "왼쪽" = 렌즈 쪽(앞면)을 보고 섰을 때 기준이 아니라,
//          바닥면을 앞면이 위로 오게 보고 USB-C가 있는 쪽 (데이터시트 바닥 도면과 동일)
// =====================================================================

/* ---------- 카메라 치수 (데이터시트) ---------- */
cam_L = 124.02;   // 가로
cam_D = 27.00;    // 앞뒤 두께
cam_H = 29.03;    // 높이 (참고)
usb_c = 24;       // USB-C 중심: 왼쪽 끝에서 (사진 추정 24±2mm)
usb_half = 12;    // USB-C 홈 반폭 → 왼쪽 끝 기준 12~36mm 비움

/* ---------- 설계 값 ---------- */
tol      = 0.4;   // 카메라와 벽 사이 틈 (출력 후 헐거우면 0.3, 꽉 끼면 0.5)
wall     = 3;     // 벽 두께
base_t   = 5;     // 받침판 두께 (1/4-20 볼트 3/8" 사용 → 카메라 안 4.5mm, 최대 5mm 이하)
end_h    = 12;    // 양끝 멈춤 벽 높이 (카메라 높이 29mm의 아래쪽만 잡음)
lip_h    = 6;     // 뒤 턱 높이 (뒷면 방열 핀을 최대한 덮지 않게 낮게)
riser_h  = 36;    // 기둥 높이 = USB-C 플러그(약 20mm) + 케이블 휘는 공간
box_w    = 50;    // 기둥 바깥 간격 (가운데 1/4-20 주변)
riser_t  = 4;     // 기둥 두께
bot_t    = 8;     // 바닥판 두께 (너트 6mm + 바닥 2mm)
slot_w   = 6.8;   // 1/4-20 볼트 통과 폭
slot_len = 8;     // 카메라 볼트 슬롯 앞뒤 조절 범위 (구멍 앞뒤 위치 미확정 대응)
nut_af   = 11.4;  // 1/4-20 너트 맞변(11.1) + 여유. 사각 홈이라 너트가 돌지 않음
nut_h    = 6;

/* ---------- 계산 ---------- */
x0      = wall + tol;               // 카메라 왼쪽 끝 위치
outer_L = cam_L + 2*tol + 2*wall;   // 130.82
plate_D = cam_D + tol + wall;       // 30.4 (앞은 카메라 앞면과 일치, 뒤에 턱)
xc      = outer_L/2;
yc_cam  = cam_D/2;                  // 카메라 볼트 슬롯 중심 (앞뒤 가운데 가정)
yc_bot  = plate_D/2;
z_base  = bot_t + riser_h;          // 받침판 아래면 높이 (44)

module base_plate() {
  difference() {
    translate([0,0,z_base]) cube([outer_L, plate_D, base_t]);
    // USB-C 홈 (뒤쪽 3.4mm 띠는 남겨 강도 유지)
    translate([x0+usb_c-usb_half, -1, z_base-1]) cube([2*usb_half, cam_D+1, base_t+2]);
    // 카메라 1/4-20 볼트 슬롯 (앞뒤 방향)
    hull() for (dy=[-slot_len/2, slot_len/2])
      translate([xc, yc_cam+dy, z_base-1]) cylinder(d=slot_w, h=base_t+2, $fn=40);
  }
}

module stops() {
  // 양끝 벽
  translate([0, 0, z_base+base_t]) cube([wall, plate_D, end_h]);
  translate([outer_L-wall, 0, z_base+base_t]) cube([wall, plate_D, end_h]);
  // 뒤 턱 (카메라 뒷면 뒤 tol 만큼)
  translate([wall, cam_D+tol, z_base+base_t]) cube([outer_L-2*wall, wall, lip_h]);
}

module risers() {
  translate([xc-box_w/2, 0, bot_t]) cube([riser_t, plate_D, riser_h]);
  translate([xc+box_w/2-riser_t, 0, bot_t]) cube([riser_t, plate_D, riser_h]);
}

module bottom_plate() {
  difference() {
    translate([xc-box_w/2, 0, 0]) cube([box_w, plate_D, bot_t]);
    // 삼각대 나사 통과 구멍
    translate([xc, yc_bot, -1]) cylinder(d=slot_w, h=bot_t+2, $fn=40);
    // 너트 홈 (위에서 너트를 떨어뜨려 넣음)
    translate([xc-nut_af/2, yc_bot-nut_af/2, bot_t-nut_h]) cube([nut_af, nut_af, nut_h+1]);
  }
}

union() { base_plate(); stops(); risers(); bottom_plate(); }

// 출력 방향: 뒤 턱 면(Y 최대 면)을 베드에 대고 세워서 출력 → 서포트 거의 불필요
