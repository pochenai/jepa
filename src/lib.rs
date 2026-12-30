use std::{f64::consts::PI as P,ptr::copy_nonoverlapping as cp,slice::from_raw_parts as fp,sync::mpsc::*,thread::*};
type F=f64;type U=usize;type C=(F,F);type Cm=[F;8];
const S:F=0.7071067812;const H:F=P/2.;
const K:[F;14]=[0.55,0.28,-0.5,0.,0.35,0.,0.035,-0.55,0.28,-0.5,0.,0.35,0.,0.035];
const B:[C;2]=[(-220.,-260.),(220.,-260.)];
const CN:[[F;6];4]=[[9.79,-9.8,-177.,488.6,-13930.,-10205.],[-6.72,0.,-440.,0.,-6796.,0.],[-6.82,10.05,-78.4,270.8,13316.,4738.],[0.,1.97,-276.4,0.,0.,-10955.]];
const GT:[[F;7];4]=[[25.,17.,H,14.,3.,-0.5,-1.2],[-2.,35.,P,14.,3.,2.,3.2],[-25.,-24.,H,14.,3.,-0.9,-2.7],[0.,24.,H,28.,10.,-1.8,-0.4]];
fn wr(a:F)->F{(a+P).rem_euclid(2.*P)-P}
fn mn(s:&[C])->C{let n=s.len().max(1)as F;(s.iter().map(|p|p.0).sum::<F>()/n,s.iter().map(|p|p.1).sum::<F>()/n)}
fn pr(m:Cm,c:F,r:F,z:F)->C{let(u,v)=(c-159.5,119.5-r);let(fw,dn)=(m[3]*m[4]+v*m[5],m[3]*m[5]-v*m[4]);let t=(m[2]-z)/dn;(m[0]+t*(u*m[7]-fw*m[6]),m[1]+t*(u*m[6]+fw*m[7]))}
fn md(im:&[u8])->[F;3]{let mut m=[1.;3];for c in 0..3{let mut v:Vec<u8>=(70..220).step_by(8).flat_map(|r|(40..280).step_by(12).map(move|x|im[(r*320+x)*3+c])).collect();v.sort_unstable();m[c]=(v[v.len()/2]as F).max(1.);}m}
fn sc(im:&[u8],m:[F;3],r0:U,r1:U,c0:U,c1:U,mut f:impl FnMut([F;3],F,F)){for r in r0..r1{for c in c0..c1{let i=(r*320+c)*3;f([im[i]as F/m[0],im[i+1]as F/m[1],im[i+2]as F/m[2]],c as F,r as F);}}}
fn ci(p:[F;3])->Option<U>{if p[2]>1.45*p[1]&&p[2]>2.*p[0]{Some(0)}else if p[1]>1.6*p[0]&&p[1]>1.5*p[2]{Some(1)}else if p[0]>2.2*p[1]&&p[0]>2.2*p[2]{Some(2)}else if p[0]>2.5*p[2]&&p[1]>2.2*p[2]{Some(3)}else{None}}
fn mo(s:&[C],c:[F;6],o:F)->(F,F,F){
let((mx,my),mut r2,mut i2,mut r3,mut i3)=(mn(s),0.,0.,0.,0.);
for&(x,y)in s{let(dx,dy)=(x-mx,y-my);let(x2,y2)=(dx*dx-dy*dy,2.*dx*dy);r2+=x2;i2+=y2;r3+=x2*dx-y2*dy;i3+=x2*dy+y2*dx;}
let mut t=wr((i2.atan2(r2)-c[3].atan2(c[2]))*0.5);let(s3,c3)=(-3.*t).sin_cos();if(r3*c3-i3*s3)*c[4]+(r3*s3+i3*c3)*c[5]<0.{t=wr(t+P);}
let(st,ct)=t.sin_cos();
if o>0.{let u=s.iter().map(|&(x,y)|(x-mx)*ct+(y-my)*st).fold(-1e9f64,F::max)-o;(mx+u*ct,my+u*st,t)}else{(mx-(c[0]*ct-c[1]*st),my-(c[0]*st+c[1]*ct),t)}
}
fn ik(a:U,x:F,y:F,z:F,yw:F,o:F)->[F;6]{
let(dx,dy)=(x-B[a].0,y-B[a].1);let r=dx.hypot(dy);let q1=(-dx).atan2(dy)-1.4165/r;
let(er,ez)=(r-219.*o.cos(),z-123.+219.*o.sin());let d2=er*er+ez*ez;
let l=((144603.-d2)/143492.).clamp(-1.,1.).acos();
let(ar,ai)=(251.71*l.cos()-285.03,251.71*l.sin());
let q2=(ai*er-ar*ez).atan2(ar*er+ai*ez)-0.101;let q3=0.2757-l;
let q5=o-q2-q3+0.0872;let q6=if yw>9.5{P}else if yw>8.{0.}else{wr(q1-yw-H)};
[q1.clamp(-2.618,2.618),q2.clamp(0.,3.14),q3.clamp(-2.697,0.),0.,q5.clamp(-1.22,1.22),q6]
}
pub struct Policy{tx:SyncSender<Option<Vec<u8>>>,rx:Receiver<(i32,[F;14])>,th:Option<JoinHandle<()>>}
fn run(tx:SyncSender<(i32,[F;14])>,rx:Receiver<Option<Vec<u8>>>){
let mut q=K;
let mut act=|a:U,j:[F;6],g:F,h:U|->bool{
let mut d=q;if a<2{d[a*7..a*7+6].copy_from_slice(&j);d[a*7+6]=g/1e3;}else if a==2{d=K;}
let mut dm=0.0f64;for i in 0..14{dm=dm.max((d[i]-q[i]).abs()*if i==6||i==13{40.}else{1.});}
let n=if a==3{0}else{45usize.max((dm*140.).ceil()as U)};
for k in 1..=n{let u=k as F/n as F;let f=u*u*(3.-2.*u);let mut c=[0.;14];for i in 0..14{c[i]=q[i]+(d[i]-q[i])*f;}if tx.send((3,c)).is_err()||rx.recv().ok().flatten().is_none(){return false;}}
q=d;for _ in 0..h{if tx.send((3,q)).is_err()||rx.recv().ok().flatten().is_none(){return false;}}true
};
let see=|c:i32,tx:&SyncSender<(i32,[F;14])>,rx:&Receiver<Option<Vec<u8>>>|->Option<Vec<u8>>{tx.send((c,[0.;14])).ok()?;rx.recv().ok()?};
macro_rules! mv{($a:expr,$j:expr,$g:expr,$h:expr)=>{if!act($a,$j,$g,$h){return;}};}
macro_rules! go{($a:expr,$x:expr,$y:expr,$z:expr,$w:expr,$g:expr,$o:expr,$h:expr)=>{mv!($a,ik($a,$x,$y,$z,$w,$o),$g,$h);};}
macro_rules! pk{($a:expr,$h:expr)=>{mv!($a,[K[$a*7],K[$a*7+1],K[$a*7+2],K[$a*7+3],K[$a*7+4],K[$a*7+5]],35.,$h);};}
macro_rules! gr{($a:expr,$x:expr,$y:expr,$z:expr,$zh:expr,$w:expr,$g0:expr,$g1:expr,$o:expr)=>{go!($a,$x,$y,$zh,$w,$g0,$o,15);go!($a,$x,$y,$z,$w,$g0,$o,15);go!($a,$x,$y,$z,$w,$g1,$o,25);go!($a,$x,$y,$zh,$w,$g1,$o,15);};}
macro_rules! hv{($a:expr,$x:expr,$y:expr,$g:expr)=>{{
let(dx,dy)=($x-B[$a].0,$y-B[$a].1);let r=dx.hypot(dy);
let(bk,zh,oo)=if r>390.{(65.,130.,1.24)}else{(51.,145.,1.29)};
let(hx,hy)=($x-dx/r*bk,$y-dy/r*bk);let jj=ik($a,hx,hy,zh,9.,oo);mv!($a,jj,$g,55);
let(sn,cn)=jj[0].sin_cos();let(t1,t2)=(P-0.10095-jj[1],0.17471-jj[1]-jj[2]);
let(rw,zw)=(285.031*t1.cos()+251.714*t2.cos(),123.+285.031*t1.sin()+251.714*t2.sin());
let oa=jj[4]+jj[1]+jj[2]-0.08725;let(so,co)=oa.sin_cos();
let(cr,cz,an)=(rw+123.*co+62.*so,zw-123.*so+62.*co,H-oa-0.20944);
[B[$a].0-cr*sn-1.4165*cn,B[$a].1+cr*cn-1.4165*sn,cz,246.04,an.sin(),an.cos(),sn,cn]
}};}
if rx.recv().ok().flatten().is_none()||!act(3,[0.;6],0.,40){return;}
let hm:Cm=[0.,-420.,650.,304.65,S,S,0.,1.];
let Some(mut im)=see(0,&tx,&rx)else{return;};let m=md(&im);
let yl=|im:&[u8],m:[F;3]|{let mut v=vec![];sc(im,m,60,235,15,305,|p,c,r|{if(c<40.||c>280.)&&r>195.{return;}if p[0]>0.8&&p[1]>0.68&&p[2]<0.42{v.push(pr(hm,c,r,57.));}});v};
if m[2]>1.35*m[0]{
let(mut l,mut r)=(vec![],vec![]);sc(&im,m,65,230,25,295,|p,x,y|{if p[0]>2.4&&p[1]>1.4{let q=pr(hm,x,y,15.);if q.0<0.{l.push(q);}else{r.push(q);}}});
let(bp,cp)=(mn(&l),mn(&r));let cm=hv!(1,cp.0,cp.1,35.);let Some(im)=see(2,&tx,&rx)else{return;};
let(m,mut dp,mut dw)=(md(&im),vec![],vec![]);
sc(&im,m,10,205,10,310,|p,c,r|{let q=pr(cm,c,r,2.);if(q.0-cp.0).hypot(q.1-cp.1)>78.{return;}if p[0]>1.7&&p[0]<4.2&&p[2]<0.72{dp.push(q);}if p[0]<2.25&&p[2]<0.45{dw.push(pr(cm,c,r,30.));}});
let mut bs=(1e9,0.,cp.0,cp.1);
for k in -45..=45{let a=k as F*0.02;let(sa,ca)=a.sin_cos();let(mut u0,mut u1,mut v0,mut v1)=(1e9f64,-1e9f64,1e9f64,-1e9f64);for&(x,y)in&dp{let(u,v)=(x*ca+y*sa,-x*sa+y*ca);u0=u0.min(u);u1=u1.max(u);v0=v0.min(v);v1=v1.max(v);}let e=((u1-u0)-90.).abs()+((v1-v0)-68.).abs();if e<bs.0{let(uc,vc)=(0.5*(u0+u1),v0+33.2);bs=(e,a,uc*ca-vc*sa,uc*sa+vc*ca);}}
let(a,mut cx,mut cy)=(bs.1,bs.2,bs.3);let(sa,ca)=a.sin_cos();
let ct=|sd:F|->Vec<C>{let(sx,sy)=(cx+sd*15.*ca,cy+sd*15.*sa);dw.iter().copied().filter(|&(x,y)|(x-sx).hypot(y-sy)<7.).collect()};
let(wl,wr_)=(ct(-1.),ct(1.));let(em,wp)=if wl.len()>wr_.len(){(-1.,wl)}else{(1.,wr_)};
let(mut sx,mut sy)=(cx+em*15.*ca,cy+em*15.*sa);if wp.len()>=15{let q=mn(&wp);sx=q.0;sy=q.1;cx=sx-em*15.*ca;cy=sy-em*15.*sa;}
pk!(1,10);let cm=hv!(0,bp.0,bp.1,25.);let Some(im)=see(1,&tx,&rx)else{return;};
let(m,mut pt)=(md(&im),vec![]);sc(&im,m,10,230,10,310,|p,c,r|{if p[0]>3.2&&p[1]>1.7{let q=pr(cm,c,r,7.);if(q.0-bp.0).hypot(q.1-bp.1)<55.{pt.push(q);}}});
let(bx,by,dr)=mo(&pt,[0.,0.,1.,0.,-1.,0.],21.);
gr!(0,bx,by,10.,90.,dr,16.,1.,H);mv!(0,[-0.2911,1.5469,-0.7758,-1.0159,0.9222,-1.1991],1.,25);
mv!(1,[0.0572,1.4343,-0.8414,0.8672,1.1833,-1.9089],22.,15);mv!(1,[0.1997,1.5079,-0.7718,0.9664,1.0015,-1.9548],22.,15);mv!(1,[0.1997,1.5079,-0.7718,0.9664,1.0015,-1.9548],4.,25);
mv!(0,[-0.2911,1.5469,-0.7758,-1.0159,0.9222,-1.1991],18.,15);mv!(0,[-0.1386,1.451,-0.8381,-0.894,1.1159,-1.2651],18.,10);pk!(0,10);
let(sn,cn)=(-(sx-220.)).atan2(sy+260.).sin_cos();let(ex,ey)=(sx+3.1*sn+0.2*cn,sy-3.1*cn+0.2*sn);
for&(z,g)in&[(105.,4.),(72.,4.),(44.,4.),(44.,15.),(105.,15.)]{go!(1,ex,ey,z,9.,g,H-0.145,25);}
for&(v,z,g)in&[(38.,105.,4.),(38.,58.,4.),(12.,55.,4.),(-14.,47.,4.),(-14.,115.,25.)]{go!(1,cx-v*sa,cy+v*ca,z,wr(a+P),g,H,15);}
act(2,[0.;6],0.,500);
}else{
let(mut x0,mut x1,yp)=(1e9f64,-1e9f64,yl(&im,m));
sc(&im,m,60,235,15,305,|p,c,r|{if(c<40.||c>280.)&&r>195.{return;}if p[0].max(p[1]).max(p[2])-p[0].min(p[1]).min(p[2])>0.3{let x=pr(hm,c,r,25.).0;x0=x0.min(x);x1=x1.max(x);}});
if yp.len()>35&&x1-x0<165.{
let(mut cx,mut cy)=mn(&yp);let(mut r4,mut i4)=(0.,0.);for&(x,y)in&yp{let(dx,dy)=(x-cx,y-cy);let(x2,y2)=(dx*dx-dy*dy,2.*dx*dy);r4+=x2*x2-y2*y2;i4+=2.*x2*y2;}
let a=(-i4).atan2(-r4)/4.;let(sa,ca,or)=(a.sin(),a.cos(),(cx,cy));
let rl=(cx+9.5*sa-B[0].0).hypot(cy-9.5*ca-B[0].1)>415.;
let po=|a:U,x:F,y:F|{let d=(x-B[a].0).hypot(y-B[a].1)/1e3;if d>0.36{((d-0.36)*2.4).clamp(0.05,0.32)}else{0.}};
if rl{let p=po(1,or.0,or.1);cx-=80.;cy-=50.;gr!(1,or.0,or.1,31.+12.*p,85.,wr(a+H),35.,15.,H-p);gr!(1,cx,cy,31.,85.,wr(a+H),15.,35.,H);pk!(1,10);}
let(bx,by)=(cx+9.5*sa,cy-9.5*ca);let(p,zh)=(po(0,bx,by),if(bx-B[0].0).hypot(by-B[0].1)>400.{75.}else{88.});
let(ex_,ey_)=(cx+6.2*sa-24.*p*ca-14.*p*sa,cy-6.2*ca-24.*p*sa+14.*p*ca);
gr!(0,bx,by,31.,zh,wr(a+H),35.,12.,H-p);mv!(0,[-0.2627,1.5691,-0.7432,-1.0418,0.9123,-1.126],12.,25);
let(ca_,mut cr)=([-0.0096,1.3949,-0.8731,0.8318,1.22,1.2476],[0.217,1.4996,-0.7552,0.9763,0.9855,1.1879]);
mv!(1,ca_,35.,15);mv!(1,cr,35.,15);mv!(1,cr,12.,30);
for&t in&[0.825,1.63,1.73,1.81,1.73]{cr[5]=1.1879-t;mv!(1,cr,12.,30);}
mv!(1,cr,35.,20);mv!(1,ca_,35.,10);pk!(1,10);gr!(0,ex_,ey_,31.+12.*p,zh,wr(a+H),12.,35.,H-p);
if rl{act(2,[0.;6],0.,40);let Some(im)=see(0,&tx,&rx)else{return;};let(nx,ny)=mn(&yl(&im,md(&im)));let p=po(1,or.0,or.1);gr!(1,nx-9.5*sa,ny+9.5*ca,31.,85.,wr(a+H),35.,15.,H);gr!(1,or.0+5.*sa,or.1-5.*ca,31.+12.*p,85.,wr(a+H),15.,35.,H-p);}
act(2,[0.;6],0.,500);
}else if yp.len()>35{
let(mut ph,mut st)=(vec![],0);
for _ in 0..24{
if!ph.is_empty()&&ph.chunks_exact(3).zip(im.chunks_exact(3)).filter(|(a,b)|(a[0]as i32-b[0]as i32).abs()+(a[1]as i32-b[1]as i32).abs()+(a[2]as i32-b[2]as i32).abs()>55).count()>140{ph=im;if!act(3,[0.;6],0.,100){return;}let Some(x)=see(0,&tx,&rx)else{return;};im=x;continue;}
ph=im.clone();let(m,mut gp)=(md(&im),[vec![],vec![],vec![],vec![]]);
sc(&im,m,15,238,2,318,|p,c,r|{if(c<38.||c>282.)&&r>198.{return;}if let Some(i)=ci(p){let q=pr(hm,c,r,6.);if q.1<320.&&q.1> -160.&&q.0.abs()<420.{gp[i].push(q);}}});
let mut fd=[None;4];for i in 0..4{if gp[i].len()>=20{fd[i]=Some(mo(&gp[i],CN[i],0.));}}
let mut pf=None;for i in 0..4{if let Some((x,y,a))=fd[i]{if(x-(90.*i as F-135.)).hypot(y+75.)>9.||a.abs()>0.18{pf=Some((i,x,y));break;}}}
let Some((i,x,y))=pf else{if st<2{st+=1;if!act(3,[0.;6],0.,140){return;}let Some(x)=see(0,&tx,&rx)else{return;};im=x;continue;}act(3,[0.;6],0.,400);break;};
st=0;let(gx,gy,a)=(90.*i as F-135.,-75.,if x<0.{0}else{1});
let ry=if i==0&&fd[1].map_or(true,|p|p.1>0.){-65.}else{45.};
let(tx_,ty_)=if(gx-B[a].0).hypot(gy-B[a].1)>360.{(if a==1{-30.}else{30.},ry)}else{(gx,gy)};
let cm=hv!(a,x,y,35.);let mut p0=(x,y);let mut ok=true;let mut pt=vec![];
for step in 0..2{
let Some(w)=see(1+a as i32,&tx,&rx)else{return;};pt.clear();
sc(&w,md(&w),5,235,5,315,|p,c,r|{if ci(p)==Some(i){let q=pr(cm,c,r,6.);if(q.0-x).hypot(q.1-y)<70.{pt.push(q);}}});
if pt.len()<80{ok=false;break;}let q_=mn(&pt);
if(q_.0-p0.0).hypot(q_.1-p0.1)>if step==0{45.}else{3.}{ok=false;break;}
p0=q_;if step==0&&!act(3,[0.;6],0.,55){return;}
}
if ok{
let(bx,by,ba)=mo(&pt,CN[i],0.);let mut t=GT[i];if i==1&&by>135.{t[1]=-35.;}
let(sa,ca)=ba.sin_cos();let(px,py,qx,qy)=(bx+t[0]*ca-t[1]*sa,by+t[0]*sa+t[1]*ca,tx_+t[0]+t[5],ty_+t[1]+t[6]);
let(mut yp,mut yq)=(wr(ba+t[2]),wr(t[2]));if yp.abs()>P*0.75&&yq.abs()>H{yp=wr(yp+P);yq=wr(yq+P);}
let dp_=(px-B[a].0).hypot(py-B[a].1);let po_=if dp_>420.{H-0.14}else{H};
go!(a,px,py,72.,yp,t[3],1.25,15);go!(a,px,py,8.,yp,t[3],po_,15);go!(a,px,py,8.,yp,t[4],po_,25);go!(a,px,py,72.,yp,t[4],1.25,15);
go!(a,qx,qy,72.,yq,t[4],1.25,15);go!(a,qx,qy,8.,yq,t[4],H,25);go!(a,qx,qy,8.,yq,t[3],H,20);go!(a,qx,qy,72.,yq,t[3],1.25,15);
pk!(a,65);
}else{pk!(a,160);}
ph.clear();let Some(x)=see(0,&tx,&rx)else{return;};im=x;
}
}else{
let(mut g0,mut gr_,mut mp)=(240.0f64,vec![],[vec![],vec![]]);
sc(&im,m,60,235,15,305,|p,c,r|{if(c<42.||c>278.)&&r>195.{return;}if p[1]>1.18*p[0]&&p[1]>1.06*p[2]{let q=pr(hm,c,r,88.);if q.1>90.{g0=g0.min(r);gr_.push((r,q));}}else if p[0]<0.38&&p[1]<0.38&&p[2]<0.38{let q=pr(hm,c,r,13.);if q.0< -40.&&q.1> -150.&&q.1<130.{mp[0].push(q);}}else if p[0]>1.35*p[1]&&p[0]>1.35*p[2]{let q=pr(hm,c,r,13.);if q.0>40.&&q.1> -150.&&q.1<130.{mp[1].push(q);}}});
let gp:Vec<_>=gr_.into_iter().filter(|&(r,_)|r<=g0+12.).map(|(_,q)|q).collect();let(cx,cy)=mn(&gp);let cy=cy-16.;
for i in 0..2{
let(mx,my)=mn(&mp[i]);let cm=hv!(i,mx,my,30.);let Some(w)=see(1+i as i32,&tx,&rx)else{return;};
let(mw,mut wp)=(md(&w),vec![]);
sc(&w,mw,8,165,8,312,|p,c,r|{if if i==0{p[0]<0.42&&p[1]<0.42&&p[2]<0.42}else{p[0]>1.35*p[1]&&p[0]>1.35*p[2]}{let q=pr(cm,c,r,12.);if(q.0-mx).hypot(q.1-my)<85.{wp.push(q);}}});
let((gx,gy,dr),tx_,ty_)=(mo(if wp.len()>=15{&wp}else{&mp[i]},[0.,0.,1.,0.,-1.,0.],13.),cx+if i==0{-8.5}else{8.5},cy);
let dd=(tx_-B[i].0).hypot(ty_-B[i].1);let(ux,uy)=((tx_-B[i].0)/dd,(ty_-B[i].1)/dd);
gr!(i,gx,gy,8.,100.,dr,24.,5.,H);
for&(d,z,g)in&[(-60.,230.,5.),(0.,230.,5.),(0.,145.,5.),(0.,145.,28.),(0.,200.,28.),(-70.,200.,28.)]{go!(i,tx_+d*ux,ty_+d*uy,z,10.,g,0.0,20);}
pk!(i,20);
}
act(3,[0.;6],0.,500);
}
}
let _=tx.send((4,[0.;14]));
}
#[no_mangle]
pub extern "C" fn policy_new()->*mut Policy{let(t1,r1)=sync_channel(0);let(t2,r2)=sync_channel(0);Box::into_raw(Box::new(Policy{tx:t1,rx:r2,th:Some(spawn(move||run(t2,r1)))}))}
#[no_mangle]
pub unsafe extern "C" fn policy_free(p:*mut Policy){if!p.is_null(){let mut o=Box::from_raw(p);let _=o.tx.send(None);if let Some(h)=o.th.take(){let _=h.join();}}}
#[no_mangle]
pub unsafe extern "C" fn policy_step(p:*mut Policy,rgb:*const u8,out:*mut f64)->i32{
let o=&mut*p;
let msg=if rgb.is_null(){Some(vec![])}else{Some(fp(rgb,230400).to_vec())};
if o.tx.send(msg).is_err(){return 4;}
match o.rx.recv(){Ok((k,c))=>{if k==3{cp(c.as_ptr(),out,14);}k}_=>4}
}
