// =====================================================================
//  Gemini 335L 0° 크래들 (기립 촬영용) v2  — 6조 PBL
//  60° 전굴 크래들(고범준)과 같은 방식으로 통일
//    - 1/4" D링 나사 1개로 카메라 고정 (받침판 6.5 mm → 카메라에 4.5 mm, 최대 5 mm)
//    - 바닥은 아르카 스위스 도브테일 (바닥 폭 38 mm, 45°) → 같은 클램프에 끼움
//    - 받침 폭 50 mm만 → 카메라 바닥 왼쪽 USB-C 플러그(끝에서 12~36 mm)는 자유
//    - 받침판 아래 터널: D링을 손으로 돌릴 공간 (앞뒤로 뚫림)
//  좌표: X = 카메라 길이 방향 (크래들 폭 50, 가운데 x=25가 카메라 1/4-20 구멍)
//        Y = 카메라 앞면(0) → 뒤, Z = 위
//  출력: 도브테일 바닥을 베드에 대고 똑바로 (서포트 없음, 터널 천장 30 mm 브리지)
// =====================================================================

W        = 50;     // 크래들 폭 (X)
cam_D    = 27.0;   // 카메라 앞뒤 두께 (데이터시트)
tol      = 0.4;
lip_t    = 3;      // 뒤 턱 두께
lip_h    = 6;      // 뒤 턱 높이 (방열 핀 덮지 않게 낮게)
D        = cam_D + tol + lip_t;   // 30.4 받침 앞뒤 길이
plate_t  = 6.5;    // 받침판 두께 (D링 나사: 머리 아래 11 mm → 카메라에 4.5 mm)
slot_w   = 6.8;    // 1/4" 통과 폭
slot_len = 4;      // 앞뒤 조절 (± 2 mm)
hole_y   = 15.0;   // 1/4-20 중심: 앞면에서 약 15 mm (데이터시트 바닥 도면 비례 + 실물 사진)

// 아르카 스위스 도브테일
dt_w     = 38;     // 바닥 폭
dt_h     = 6;      // 45° 경사 높이 → 윗폭 26
neck_h   = 2;      // 클램프 턱 위 여유
dt_yc    = cam_D/2;              // 도브테일 중심 = 카메라 무게중심 아래

// 터널 (D링 회전 공간)
floor_t  = 2;
wall_t   = 10;     // 좌우 벽 → 터널 폭 30
tun_h    = 26;     // 터널 높이 (링 16 mm 세워 돌리기 + 머리)

z_dt   = 0;
z_neck = dt_h;
z_body = dt_h + neck_h;               // 8
z_tun  = z_body + floor_t;            // 10
z_pl   = z_tun + tun_h;               // 36
z_lip  = z_pl + plate_t;              // 42.5

module dovetail(){
  // 아래가 넓은 사다리꼴 단면을 X 방향으로 밀어냄
  translate([0,0,0]) rotate([90,0,90])
    linear_extrude(W)
      polygon([[dt_yc-dt_w/2,0],[dt_yc+dt_w/2,0],[dt_yc+dt_w/2-dt_h,dt_h],[dt_yc-dt_w/2+dt_h,dt_h]]);
}
module body(){
  // 목
  translate([0, dt_yc-dt_w/2+dt_h, z_neck]) cube([W, dt_w-2*dt_h, neck_h]);
  // 바닥 + 좌우 벽 (가운데는 앞뒤로 뚫린 터널)
  translate([0,0,z_body]) cube([W, D, floor_t]);
  translate([0,0,z_tun]) cube([wall_t, D, tun_h]);
  translate([W-wall_t,0,z_tun]) cube([wall_t, D, tun_h]);
}
module plate(){
  difference(){
    translate([0,0,z_pl]) cube([W, D, plate_t]);
    hull() for(dy=[-slot_len/2, slot_len/2]) translate([W/2, hole_y+dy, z_pl-1]) cylinder(d=slot_w, h=plate_t+2, $fn=40);
  }
  translate([0, cam_D+tol, z_lip]) cube([W, lip_t, lip_h]);
}
union(){ dovetail(); body(); plate(); }
