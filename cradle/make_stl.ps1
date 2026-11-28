# cradle_0deg.scad 와 같은 형상을 직육면체 조합으로 만들어 STL로 저장 (OpenSCAD 없이 바로 출력용)
# 원형 구멍은 사각으로 근사: 볼트 슬롯 6.8mm 폭, 너트 홈 11.4mm 사각
$out = Join-Path $PSScriptRoot 'cradle_0deg_v1.stl'
$tol=0.4; $wall=3; $camL=124.02; $camD=27.0
$x0=$wall+$tol; $L=$camL+2*$tol+2*$wall; $D=$camD+$tol+$wall; $xc=$L/2
$bot=8; $riser=36; $baseT=5; $endH=12; $lipH=6; $boxW=50; $rt=4
$zb=$bot+$riser; $zt=$zb+$baseT
$u1=$x0+12; $u2=$x0+36           # USB-C 홈 X 범위
$s=3.4; $sy1=$camD/2-4-$s; $sy2=$camD/2+4+$s   # 카메라 볼트 슬롯
$bl=$xc-$boxW/2; $br=$xc+$boxW/2; $yb=$D/2; $n=5.7
$xs1=$xc-$s; $xs2=$xc+$s; $xn1=$xc-$n; $xn2=$xc+$n
$ztE=$zt+$endH; $ztL=$zt+$lipH; $Lw=$L-$wall; $ylip=$camD+$tol
$bl2=$bl+$rt; $br2=$br-$rt
$yh1=$yb-$s; $yh2=$yb+$s; $yn1=$yb-$n; $yn2=$yb+$n
$boxes = @(
  # 받침판 (USB 홈, 볼트 슬롯 제외)
  @(0,0,$zb,$u1,$D,$zt), @($u1,$camD,$zb,$u2,$D,$zt), @($u2,0,$zb,$xs1,$D,$zt),
  @($xs1,0,$zb,$xs2,$sy1,$zt), @($xs1,$sy2,$zb,$xs2,$D,$zt), @($xs2,0,$zb,$L,$D,$zt),
  # 양끝 벽, 뒤 턱
  @(0,0,$zt,$wall,$D,$ztE), @($Lw,0,$zt,$L,$D,$ztE),
  @($wall,$ylip,$zt,$Lw,$D,$ztL),
  # 기둥
  @($bl,0,$bot,$bl2,$D,$zb), @($br2,0,$bot,$br,$D,$zb),
  # 바닥판 아래층 (나사 구멍 6.8 사각 제외)
  @($bl,0,0,$xs1,$D,2), @($xs2,0,0,$br,$D,2), @($xs1,0,0,$xs2,$yh1,2), @($xs1,$yh2,0,$xs2,$D,2),
  # 바닥판 위층 (너트 홈 11.4 사각 제외)
  @($bl,0,2,$xn1,$D,$bot), @($xn2,0,2,$br,$D,$bot), @($xn1,0,2,$xn2,$yn1,$bot), @($xn1,$yn2,2,$xn2,$D,$bot)
)
$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine('solid cradle_0deg')
function F($v){ $v.ToString('0.####',[Globalization.CultureInfo]::InvariantCulture) }
function Tri($n,$a,$b,$c){
  [void]$sb.AppendLine("facet normal $(F $n[0]) $(F $n[1]) $(F $n[2])"); [void]$sb.AppendLine(' outer loop')
  foreach($p in @($a,$b,$c)){ [void]$sb.AppendLine("  vertex $(F $p[0]) $(F $p[1]) $(F $p[2])") }
  [void]$sb.AppendLine(' endloop'); [void]$sb.AppendLine('endfacet')
}
foreach($b in $boxes){
  $x1,$y1,$z1,$x2,$y2,$z2 = $b
  $p=@(@($x1,$y1,$z1),@($x2,$y1,$z1),@($x2,$y2,$z1),@($x1,$y2,$z1),@($x1,$y1,$z2),@($x2,$y1,$z2),@($x2,$y2,$z2),@($x1,$y2,$z2))
  Tri @(0,0,-1) $p[0] $p[2] $p[1]; Tri @(0,0,-1) $p[0] $p[3] $p[2]
  Tri @(0,0,1)  $p[4] $p[5] $p[6]; Tri @(0,0,1)  $p[4] $p[6] $p[7]
  Tri @(0,-1,0) $p[0] $p[1] $p[5]; Tri @(0,-1,0) $p[0] $p[5] $p[4]
  Tri @(0,1,0)  $p[3] $p[7] $p[6]; Tri @(0,1,0)  $p[3] $p[6] $p[2]
  Tri @(-1,0,0) $p[0] $p[4] $p[7]; Tri @(-1,0,0) $p[0] $p[7] $p[3]
  Tri @(1,0,0)  $p[1] $p[2] $p[6]; Tri @(1,0,0)  $p[1] $p[6] $p[5]
}
[void]$sb.AppendLine('endsolid cradle_0deg')
[IO.File]::WriteAllText($out, $sb.ToString())
"saved $out  boxes=$($boxes.Count)  size: $(F $L) x $(F $D) x $(F ($zt+$endH)) mm"
