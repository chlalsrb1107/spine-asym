param([string]$Stl,[string]$Png,[int]$W=1200,[int]$H=860,[double[]]$Cam=@(),[double[]]$View=@(0.55,1.0,-0.62),[string]$Boxes="")
# STL을 z-버퍼로 렌더링 (주황 = 출력물, 회색 = 카메라 몸체). Cam = x1,y1,z1,x2,y2,z2
$cs=@'
using System; using System.Collections.Generic; using System.Drawing; using System.Drawing.Imaging; using System.Globalization; using System.IO;
public static class StlZ3 {
  static double[] V(double x,double y,double z){ return new double[]{x,y,z}; }
  static double Dot(double[] a,double[] b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
  static double[] Cross(double[] a,double[] b){ return V(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]); }
  static double[] Sub(double[] a,double[] b){ return V(a[0]-b[0],a[1]-b[1],a[2]-b[2]); }
  static double[] Norm(double[] a){ double l=Math.Sqrt(Dot(a,a)); return V(a[0]/l,a[1]/l,a[2]/l); }
  class T { public double[][] p; public int[] c; }
  static void Box(List<T> L,double[] b,int[] c){ double x1=b[0],y1=b[1],z1=b[2],x2=b[3],y2=b[4],z2=b[5];
    double[][] p={V(x1,y1,z1),V(x2,y1,z1),V(x2,y2,z1),V(x1,y2,z1),V(x1,y1,z2),V(x2,y1,z2),V(x2,y2,z2),V(x1,y2,z2)};
    int[][] f={new[]{0,2,1},new[]{0,3,2},new[]{4,5,6},new[]{4,6,7},new[]{0,1,5},new[]{0,5,4},new[]{3,7,6},new[]{3,6,2},new[]{0,4,7},new[]{0,7,3},new[]{1,2,6},new[]{1,6,5}};
    foreach(var q in f) L.Add(new T{p=new[]{p[q[0]],p[q[1]],p[q[2]]},c=c}); }
  public static void Render(string stl,string png,int W,int H,double[] cam,double[] view,string boxes){
    var L=new List<T>(); var cur=new List<double[]>(); int[] body={232,137,46};
    foreach(var line in File.ReadAllLines(stl)){ var s=line.Trim(); if(s.StartsWith("vertex")){ var q=s.Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries); cur.Add(V(double.Parse(q[1],CultureInfo.InvariantCulture),double.Parse(q[2],CultureInfo.InvariantCulture),double.Parse(q[3],CultureInfo.InvariantCulture))); if(cur.Count==3){ L.Add(new T{p=cur.ToArray(),c=body}); cur.Clear(); } } }
    if(cam!=null && cam.Length==6) Box(L,cam,new[]{48,50,54});
    if(!string.IsNullOrEmpty(boxes)) foreach(var bx in boxes.Split(new[]{';'},StringSplitOptions.RemoveEmptyEntries)){ var v=Array.ConvertAll(bx.Split(','),x=>double.Parse(x,CultureInfo.InvariantCulture)); Box(L,new[]{v[0],v[1],v[2],v[3],v[4],v[5]},new[]{(int)v[6],(int)v[7],(int)v[8]}); }
    double[] f=Norm(V(view[0],view[1],view[2])); double[] r=Norm(Cross(f,V(0,0,1))); double[] u=Cross(r,f); double[] Ld=Norm(V(-0.35,-0.75,1.0));
    double minx=1e9,maxx=-1e9,miny=1e9,maxy=-1e9;
    foreach(var t in L) foreach(var p in t.p){ double sx=Dot(p,r), sy=-Dot(p,u); minx=Math.Min(minx,sx);maxx=Math.Max(maxx,sx);miny=Math.Min(miny,sy);maxy=Math.Max(maxy,sy); }
    double sc=Math.Min((W-40)/(maxx-minx),(H-40)/(maxy-miny)); double ox=(W-(maxx-minx)*sc)/2-minx*sc, oy=(H-(maxy-miny)*sc)/2-miny*sc;
    var zb=new double[W*H]; for(int i=0;i<zb.Length;i++) zb[i]=1e18; var img=new int[W*H]; for(int i=0;i<img.Length;i++) img[i]=unchecked((int)0xFFFFFFFF);
    foreach(var t in L){ double[] n=Norm(Cross(Sub(t.p[1],t.p[0]),Sub(t.p[2],t.p[0]))); if(Dot(n,f)>0) continue;
      double k=0.42+0.58*Math.Max(0,Dot(n,Ld)); int cr=(int)(t.c[0]*k),cg=(int)(t.c[1]*k),cb=(int)(t.c[2]*k); int col=unchecked((int)(0xFF000000u|(uint)(cr<<16)|(uint)(cg<<8)|(uint)cb));
      double[] X=new double[3],Y=new double[3],Z=new double[3];
      for(int i=0;i<3;i++){ X[i]=Dot(t.p[i],r)*sc+ox; Y[i]=-Dot(t.p[i],u)*sc+oy; Z[i]=Dot(t.p[i],f); }
      int x0=(int)Math.Max(0,Math.Floor(Math.Min(X[0],Math.Min(X[1],X[2])))), x1=(int)Math.Min(W-1,Math.Ceiling(Math.Max(X[0],Math.Max(X[1],X[2]))));
      int y0=(int)Math.Max(0,Math.Floor(Math.Min(Y[0],Math.Min(Y[1],Y[2])))), y1=(int)Math.Min(H-1,Math.Ceiling(Math.Max(Y[0],Math.Max(Y[1],Y[2]))));
      double den=(Y[1]-Y[2])*(X[0]-X[2])+(X[2]-X[1])*(Y[0]-Y[2]); if(Math.Abs(den)<1e-9) continue;
      for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){ double px=x+0.5,py=y+0.5;
        double w0=((Y[1]-Y[2])*(px-X[2])+(X[2]-X[1])*(py-Y[2]))/den, w1=((Y[2]-Y[0])*(px-X[2])+(X[0]-X[2])*(py-Y[2]))/den, w2=1-w0-w1;
        if(w0<-1e-6||w1<-1e-6||w2<-1e-6) continue; double z=w0*Z[0]+w1*Z[1]+w2*Z[2]; int id=y*W+x; if(z<zb[id]-1e-6){ zb[id]=z; img[id]=col; } } }
    var outp=(int[])img.Clone();
    for(int y=1;y<H-1;y++) for(int x=1;x<W-1;x++){ int id=y*W+x; double z=zb[id]; double m=0; foreach(int d in new[]{1,-1,W,-W}){ double z2=zb[id+d]; if(z2>1e17&&z<1e17) m=99; else if(z<1e17) m=Math.Max(m,Math.Abs(z2-z)); } if(m>2) outp[id]=unchecked((int)0xFF3A2A1E); }
    using(var bmp=new Bitmap(W,H,PixelFormat.Format32bppArgb)){ var bd=bmp.LockBits(new Rectangle(0,0,W,H),ImageLockMode.WriteOnly,PixelFormat.Format32bppArgb); System.Runtime.InteropServices.Marshal.Copy(outp,0,bd.Scan0,outp.Length); bmp.UnlockBits(bd); bmp.Save(png); } } }
'@
Add-Type -TypeDefinition $cs -ReferencedAssemblies System.Drawing
[StlZ3]::Render($Stl,$Png,$W,$H,$Cam,$View,$Boxes)
"rendered $Png"
