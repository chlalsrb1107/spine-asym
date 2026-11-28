# cradle_0deg_v2.scad 와 같은 형상을 STL로 저장 (OpenSCAD 없이 출력용)
# 볼트 슬롯은 6.8 × 12.8 mm 사각으로 근사, 도브테일은 사다리꼴 기둥
$out = Join-Path $PSScriptRoot 'cradle_0deg_v2.stl'
$W=50; $camD=27.0; $tol=0.4; $lipT=3; $lipH=6; $D=$camD+$tol+$lipT; $plT=6.5
$slotW=6.8; $slotL=4; $hy=15.0   # 데이터시트 바닥 도면: 1/4-20 중심이 앞면에서 약 15 mm
$dtW=38; $dtH=6; $neckH=2; $yc=$camD/2
$floorT=2; $wallT=10; $tunH=26
$zNeck=$dtH; $zBody=$dtH+$neckH; $zTun=$zBody+$floorT; $zPl=$zTun+$tunH; $zLip=$zPl+$plT
$sx1=$W/2-$slotW/2; $sx2=$W/2+$slotW/2; $sy1=$hy-$slotL/2-$slotW/2; $sy2=$hy+$slotL/2+$slotW/2
$y0=$yc-$dtW/2; $y1=$yc+$dtW/2; $yt0=$y0+$dtH; $yt1=$y1-$dtH
$lipY=$camD+$tol; $zTop=$zPl+$plT; $zLipTop=$zLip+$lipH; $Ww=$W-$wallT

$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine('solid cradle_0deg_v2')
function F($v){ ([double]$v).ToString('0.####',[Globalization.CultureInfo]::InvariantCulture) }
function Tri($a,$b,$c){
  $ux=$b[0]-$a[0];$uy=$b[1]-$a[1];$uz=$b[2]-$a[2];$vx=$c[0]-$a[0];$vy=$c[1]-$a[1];$vz=$c[2]-$a[2]
  $nx=$uy*$vz-$uz*$vy;$ny=$uz*$vx-$ux*$vz;$nz=$ux*$vy-$uy*$vx;$l=[math]::Sqrt($nx*$nx+$ny*$ny+$nz*$nz); if($l -eq 0){$l=1}
  [void]$sb.AppendLine("facet normal $(F ($nx/$l)) $(F ($ny/$l)) $(F ($nz/$l))"); [void]$sb.AppendLine(' outer loop')
  foreach($p in @($a,$b,$c)){ [void]$sb.AppendLine("  vertex $(F $p[0]) $(F $p[1]) $(F $p[2])") }
  [void]$sb.AppendLine(' endloop'); [void]$sb.AppendLine('endfacet') }
# YZ 볼록 다각형(반시계, X+에서 볼 때)을 X 방향으로 x1..x2 밀어낸 기둥
function Prism($poly,$x1,$x2){
  $n=$poly.Count
  for($i=1;$i -lt $n-1;$i++){
    Tri @($x2,$poly[0][0],$poly[0][1]) @($x2,$poly[$i][0],$poly[$i][1]) @($x2,$poly[$i+1][0],$poly[$i+1][1])
    Tri @($x1,$poly[0][0],$poly[0][1]) @($x1,$poly[$i+1][0],$poly[$i+1][1]) @($x1,$poly[$i][0],$poly[$i][1]) }
  for($i=0;$i -lt $n;$i++){ $p=$poly[$i]; $q=$poly[($i+1)%$n]
    Tri @($x1,$p[0],$p[1]) @($x1,$q[0],$q[1]) @($x2,$q[0],$q[1])
    Tri @($x1,$p[0],$p[1]) @($x2,$q[0],$q[1]) @($x2,$p[0],$p[1]) } }
function Cube($x1,$y1,$z1,$x2,$y2,$z2){ Prism @(@($y1,$z1),@($y2,$z1),@($y2,$z2),@($y1,$z2)) $x1 $x2 }

Prism @(@($y0,0),@($y1,0),@($yt1,$dtH),@($yt0,$dtH)) 0 $W     # 도브테일
Cube 0 $yt0 $zNeck $W $yt1 $zBody                              # 목
Cube 0 0 $zBody $W $D $zTun                                    # 바닥
Cube 0 0 $zTun $wallT $D $zPl; Cube $Ww 0 $zTun $W $D $zPl      # 좌우 벽
Cube 0 0 $zPl $sx1 $D $zTop; Cube $sx2 0 $zPl $W $D $zTop       # 받침판 (슬롯 제외)
Cube $sx1 0 $zPl $sx2 $sy1 $zTop; Cube $sx1 $sy2 $zPl $sx2 $D $zTop
Cube 0 $lipY $zTop $W $D $zLipTop                               # 뒤 턱
[void]$sb.AppendLine('endsolid cradle_0deg_v2')
[IO.File]::WriteAllText($out,$sb.ToString())
"saved $out  size: $W x $(F ($y1-$y0)) x $(F $zLipTop) mm  (camera bottom z=$(F $zTop))"
