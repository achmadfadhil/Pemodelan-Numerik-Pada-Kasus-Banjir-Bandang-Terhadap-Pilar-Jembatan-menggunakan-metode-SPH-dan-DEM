
import argparse, csv, json
from pathlib import Path
from datetime import datetime
import numpy as np
from numba import njit


# ============================================================================
# PARAMETER UTAMA
# ============================================================================
# 1. SPH / AIR
TINGGI_AIR_AWAL = .70  #  m, bukan debit inlet
DP = .05              #  m, jarak partikel
T_AKHIR = 3.0         #  s
RHO0 = 1000.0         # kg/m3
G = 9.81              # m/s2
C0 = 40.0             # m/s, kecepatan suara numerik
ALPHA = .20           # viskositas artifisial
FRAME_DT = .025       # s, interval frame

# 2. GEOMETRI
PANJANG_RESERVOIR = 1.0 #  m
PANJANG_DOMAIN = 3.6    #  m
TINGGI_DOMAIN = 1.8     #  m
POSISI_PILAR = 2.20     #  m
LEBAR_PILAR = .30       #  m
TINGGI_PILAR = .55      #  m

# 3. DEM / BATUAN
JUMLAH_BATUAN = 12    #  N; 0 = air saja
RADIUS = .055         #  m, jari-jari
RHO_BATUAN = 2550.   #  kg/m3
KN = 1e6             # N/m efektif
E = .55              # restitusi target
MU = .45             # gesekan

# 4. COUPLING
CD = 1.0             # koefisien hambat
EKSKLUSI_VOLUME = True #  eksklusi geometris

# 5. STRUKTUR / KERUNTUHAN
KAPASITAS_KNM_M = .25 #  kapasitas sambungan hipotetis kN m/m
K_ROT = 20000.0       # N m/rad/m
RHO_PILAR = 2400.0    #  kg/m3
ZETA = .12            # rasio redaman
PILAR_KAKU = False    #  True = rotasi dikunci
# RASIO_RETAK versi lama tidak dipakai pada solver rotasi ini.

# 6. VISUALISASI DAN PENYIMPANAN
TAMPILKAN_ANIMASI = True  
SIMPAN_HASIL = False      
SIMPAN_GIF = True         
SIMPAN_MP4 = True         
FOLDER_HASIL = Path(__file__).resolve().parent / 'hasil'

# Alias internal 
L,H = PANJANG_DOMAIN,TINGGI_DOMAIN
PX,PW,PH = POSISI_PILAR,LEBAR_PILAR,TINGGI_PILAR
FRAME = FRAME_DT


# ============================================================================
# SPH / WCSPH - tekanan, densitas, kernel, viskositas
# ============================================================================

@njit(cache=True)
def rhs_moment(x,v,rho,b,kind,m,h,L,H,bv,pivot):
    n=len(x); nb=len(b); cs=2*h
    nx=int((L+8*h)/cs)+2; ny=int((H+8*h)/cs)+2
    head=np.full(nx*ny,-1,np.int64); nxt=np.full(n+nb,-1,np.int64)
    for j in range(n+nb):
        if j<n: xx,yy=x[j,0],x[j,1]
        else: xx,yy=b[j-n,0],b[j-n,1]
        ix=max(0,min(nx-1,int((xx+4*h)/cs))); iy=max(0,min(ny-1,int((yy+4*h)/cs)))
        k=iy*nx+ix; nxt[j]=head[k]; head[k]=j
    a=np.zeros((n,2)); a[:,1]=-G; dr=np.zeros(n); force=0.; moment=0.
    p=np.maximum(0.,C0*C0*(rho-RHO0)); fac=10/(7*np.pi*h**3)
    for i in range(n):
        ix=max(0,min(nx-1,int((x[i,0]+4*h)/cs))); iy=max(0,min(ny-1,int((x[i,1]+4*h)/cs)))
        for cy in range(max(0,iy-1),min(ny,iy+2)):
            for cx in range(max(0,ix-1),min(nx,ix+2)):
                j=head[cy*nx+cx]
                while j!=-1:
                    if j!=i:
                        if j<n:
                            dx=x[i,0]-x[j,0]; dy=x[i,1]-x[j,1]; dvx=v[i,0]-v[j,0]; dvy=v[i,1]-v[j,1]; pj=p[j]; rj=rho[j]
                        else:
                            k=j-n; dx=x[i,0]-b[k,0]; dy=x[i,1]-b[k,1]; dvx=v[i,0]-bv[k,0]; dvy=v[i,1]-bv[k,1]; pj=max(0.,p[i]+RHO0*G*dy); rj=RHO0+pj/(C0*C0)
                        r2=dx*dx+dy*dy
                        if 1e-18<r2<4*h*h:
                            r=np.sqrt(r2); q=r/h; dw=fac*(-3*q+2.25*q*q if q<1 else -.75*(2-q)**2); gx=dw*dx/r; gy=dw*dy/r
                            dot=dvx*dx+dvy*dy; visc=0.
                            if dot<0: visc=-ALPHA*C0*h*dot/((r2+.01*h*h)*.5*(rho[i]+rj))
                            c=-m*(p[i]/rho[i]**2+pj/rj**2+visc); ax=c*gx; ay=c*gy
                            a[i,0]+=ax; a[i,1]+=ay; dr[i]+=m*(dvx*gx+dvy*gy)
                            if j<n:
                                # Delta-SPH: difusi densitas dengan koreksi gradien hidrostatik
                                dr[i]+=2*.25*h*C0*m/rj*(rho[i]-rj+RHO0*G*dy/(C0*C0))*(dx*gx+dy*gy)/(r2+.01*h*h)
                            if j>=n and kind[j-n]==1:
                                force-=m*ax
                                moment+=-m*ax*b[j-n,1]+m*ay*(b[j-n,0]-pivot)
                    j=nxt[j]
    return a,dr,force,moment


# ============================================================================
# DEM - kontak, tumbukan, gesekan, rotasi batuan
# ============================================================================

@njit
def contact(vn,vt,ol,me):
    le=np.log(E); cn=-2*le*np.sqrt(KN*me/(np.pi**2+le**2)); fn=max(0.,KN*ol-cn*vn)
    return fn,min(MU*fn,max(-MU*fn,-.5*cn*vt))
@njit
def dem(x,v,w,r,m,theta,omega,pivot):
    f=np.zeros_like(x); f[:,1]=-m*G; torque=np.zeros(len(x)); force=0.; moment=0.; mo=0.
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            dx=x[i]-x[j]; dist=np.sqrt(np.sum(dx*dx)); ol=2*r-dist
            if ol<=0: continue
            n=dx/max(dist,1e-12)
            if dist<1e-12: n[0]=1.; n[1]=0.
            t=np.array([-n[1],n[0]]); dv=v[i]-v[j]; fn,ft=contact(np.dot(dv,n),np.dot(dv,t)-r*(w[i]+w[j]),ol,m/2)
            F=fn*n+ft*t; f[i]+=F; f[j]-=F; torque[i]-=r*ft; torque[j]-=r*ft; mo=max(mo,ol/(2*r))
        for k in range(5):
            xx,yy=x[i]; n=np.zeros(2)
            if k==0: ol=r-xx; n[0]=1.
            elif k==1: ol=r-(L-xx); n[0]=-1.
            elif k==2: ol=r-yy; n[1]=1.
            elif k==3: ol=r-(H-yy); n[1]=-1.
            else:
                sd,nx,ny,rx,ry=rect_contact(xx,yy,theta,pivot);ol=r-sd;n[0]=nx;n[1]=ny
            if ol<=0: continue
            t=np.array([-n[1],n[0]]);dv=v[i].copy()
            if k==4:dv[0]-=omega*ry;dv[1]+=omega*rx
            fn,ft=contact(np.dot(dv,n),np.dot(dv,t)-r*w[i],ol,m);F=fn*n+ft*t
            f[i]+=F;torque[i]-=r*ft;mo=max(mo,ol/(2*r))
            if k==4:force-=F[0];moment+=-F[0]*ry+F[1]*rx
    return f,torque,force,mo,moment


# ============================================================================
# COUPLING DEM-SPH DAN EKSKLUSI VOLUME
# ============================================================================

@njit
def coupling(x,v,rho,gx,gv,r,mf,h,buoyancy=True):
    ff=np.zeros_like(x); fg=np.zeros_like(gx); weights=np.zeros(len(x)); fac=10/(7*np.pi*h*h)
    for k in range(len(gx)):
        s=0.; u=np.zeros(2); dens=0.
        for i in range(len(x)):
            dx=x[i]-gx[k]; q=np.sqrt(np.sum(dx*dx))/h; a=0.
            if q<1: a=fac*(1-1.5*q*q+.75*q**3)
            elif q<2: a=fac*.25*(2-q)**3
            a*=mf/rho[i]; weights[i]=a; s+=a; u+=a*v[i]; dens+=a*rho[i]
        if s<1e-12: continue
        occ=min(1.,s); rel=u/s-gv[k]; dens/=s
        fg[k]=.5*dens*CD*(2*r)*occ*np.sqrt(np.sum(rel*rel))*rel
        if buoyancy: fg[k,1]+=dens*G*np.pi*r*r*occ
        for i in range(len(x)): ff[i]-=weights[i]/s*fg[k]
    return ff,fg

@njit(cache=True)
def exclude_disks(x,v,gx,gv,mf,mg,r,eps):
    count=0; impulse=0.; residual=0.
    for k in range(len(gx)):
        for i in range(len(x)):
            dx=x[i,0]-gx[k,0];dy=x[i,1]-gx[k,1];d=np.sqrt(dx*dx+dy*dy);ol=r+eps-d
            if ol<=0:continue
            nx=dx/max(d,1e-12);ny=dy/max(d,1e-12)
            if d<1e-12:nx=1.;ny=0.
            count+=1
            aa=mg/(mf+mg)*ol;bb=mf/(mf+mg)*ol
            x[i,0]+=aa*nx;x[i,1]+=aa*ny;gx[k,0]-=bb*nx;gx[k,1]-=bb*ny
            vn=(v[i,0]-gv[k,0])*nx+(v[i,1]-gv[k,1])*ny
            j=max(0.,-vn/(1/mf+1/mg));old=mf*v[i].copy()+mg*gv[k].copy()
            v[i,0]+=j*nx/mf;v[i,1]+=j*ny/mf;gv[k,0]-=j*nx/mg;gv[k,1]-=j*ny/mg
            residual=max(residual,np.sqrt(np.sum((mf*v[i]+mg*gv[k]-old)**2)));impulse+=j
    return count,impulse,residual

@njit(cache=True)
def solid_diag(x,gx,r):
    count=0;pen=0.
    for k in range(len(gx)):
        for i in range(len(x)):
            d=np.sqrt(np.sum((x[i]-gx[k])**2));a=r-d
            if a>1e-7:count+=1;pen=max(pen,a)
    return count,pen


# ============================================================================
# STRUKTUR - kontak pilar berotasi; keruntuhan di bagian 06
# ============================================================================

@njit(cache=True)
def rect_contact(xx,yy,theta,pivot):
    c=np.cos(theta);s=np.sin(theta);rx=xx-pivot;ry=yy;lx=c*rx-s*ry;ly=s*rx+c*ry
    cx=min(0.,max(-PW,lx));cy=min(PH,max(0.,ly));dx=lx-cx;dy=ly-cy;dist=np.sqrt(dx*dx+dy*dy)
    if dist>1e-12:nx=dx/dist;ny=dy/dist;sd=dist
    else:
        l=lx+PW;rr=-lx;bot=ly;top=PH-ly
        if l<=rr and l<=bot and l<=top:cx=-PW;nx=-1.;ny=0.;sd=-l
        elif rr<=bot and rr<=top:cx=0.;nx=1.;ny=0.;sd=-rr
        elif bot<=top:cy=0.;nx=0.;ny=-1.;sd=-bot
        else:cy=PH;nx=0.;ny=1.;sd=-top
    return sd,c*nx+s*ny,-s*nx+c*ny,c*cx+s*cy,-s*cx+c*cy

@njit(cache=True)
def project_moment(x,v,dp,L,H,obstacle,m,theta,omega,pivot):
    eps=.45*dp;impulse=0.;hits=0;moment=0.
    for i in range(len(x)):
        for k,limit in ((0,L),(1,H)):
            if x[i,k]<eps:x[i,k]=eps;v[i,k]=max(0.,v[i,k])
            if x[i,k]>limit-eps:x[i,k]=limit-eps;v[i,k]=min(0.,v[i,k])
        if obstacle:
            d,nx,ny,rx,ry=rect_contact(x[i,0],x[i,1],theta,pivot);ol=eps-d
            if ol>0:
                hits+=1;x[i,0]+=ol*nx;x[i,1]+=ol*ny
                vn=(v[i,0]-omega*ry)*nx+(v[i,1]+omega*rx)*ny
                if vn<0:
                    j=-m*vn;v[i,0]+=j*nx/m;v[i,1]+=j*ny/m;impulse-=j*nx;moment+=-ry*j*nx+rx*j*ny
    return impulse,hits,moment


# ============================================================================
# ALGORITMA UTAMA - integrasi waktu dan KERUNTUHAN STRUKTUR
# ============================================================================

def run(n=JUMLAH_BATUAN,depth=TINGGI_AIR_AWAL,dp=DP,end=T_AKHIR,exclude=EKSKLUSI_VOLUME,capacity=KAPASITAS_KNM_M,rigid=PILAR_KAKU,rho_pillar=RHO_PILAR):
    if n<0 or min(depth,dp,end,capacity,rho_pillar,RADIUS,KN,K_ROT)<=0 or depth>=H or not 0<E<1: raise ValueError("Parameter tidak valid")
    r=RADIUS; mg=RHO_BATUAN*np.pi*r*r; I=.5*mg*r*r; mf=RHO0*dp**2; h=1.3*dp
    xx,yy=np.meshgrid(np.arange(dp/2,PANJANG_RESERVOIR,dp),np.arange(dp/2,depth,dp)); x=np.column_stack((xx.ravel(),yy.ravel())); v=np.zeros_like(x); rho=RHO0+RHO0*G*(depth-x[:,1])/C0**2
    b=[]; kind=[]
    for iy in range(-3,int(np.ceil(H/dp))+3):
        for ix in range(-3,int(np.ceil(L/dp))+3):
            bx=(ix+.5)*dp; by=(iy+.5)*dp; outer=bx<0 or bx>L or by<0 or by>H; pier=PX<=bx<PX+PW and 0<=by<PH
            if outer or pier: b.append((bx,by)); kind.append(int(pier and not outer))
    b=np.array(b); kind=np.array(kind); pivot=PX+PW; mask=kind==1; loc=b[mask].copy();loc[:,0]-=pivot; bv=np.zeros_like(b)
    mass_p=rho_pillar*PW*PH; J=mass_p*(PW**2+PH**2)/3.; damp=2*ZETA*np.sqrt(K_ROT*J);theta=omega=0.;broken=False;tfail=-1.
    xs=np.arange(PANJANG_RESERVOIR+r+.025,PX-r-.10,2.25*r)
    if n<0 or (n and not len(xs)): raise ValueError('Jumlah/ruang batuan tidak valid')
    gx=np.array([(xs[i%len(xs)],r+.001+i//len(xs)*2.1*r) for i in range(n)],dtype=float).reshape(-1,2); gv=np.zeros_like(gx); w=np.zeros(n)
    if n and gx[:,1].max()+r>H: raise ValueError('Batuan melebihi domain')
    t=target=last=fi=gi=impulse=mo=residual=mi=mg_i=mp=0.; hits=clamps=0; ec=0; ei=0.; resid_imp=0.; data=[]; xp=[]; pp=[]; gp=[]
    print('Kasus N=',n,flush=True)
    while True:
        if t>=target-1e-9 or t>=end-1e-9:
            win=max(t-last,1e-12); p=np.maximum(0.,C0**2*(rho-RHO0)); fa=(fi+impulse)/win; fg=gi/win
            inside,pen=solid_diag(x,gx,r); data.append([t,fa,fg,fa+fg,np.linalg.norm(v,axis=1).max(),np.linalg.norm(gv,axis=1).max() if n else 0.,p.max(),mo,residual,hits,clamps,(mi+mp)/win,mg_i/win,(mi+mp+mg_i)/win,inside,pen,ec,ei,resid_imp,theta,omega,int(broken)]); xp.append(x.copy()); pp.append(p.copy()); gp.append(gx.copy()); fi=gi=impulse=mi=mg_i=mp=0.;last=t;target+=FRAME
        if t>=end-1e-9: break
        c=np.cos(theta); sn=np.sin(theta);rx=c*loc[:,0]+sn*loc[:,1];ry=-sn*loc[:,0]+c*loc[:,1];b[mask]=np.column_stack((pivot+rx,ry));bv[mask]=np.column_stack((omega*ry,-omega*rx))
        a,dr,F,Ms=rhs_moment(x,v,rho,b,kind,mf,h,L,H,bv,pivot); df,tq,Fg,ol,Mg=dem(gx,gv,w,r,mg,theta,omega,pivot); cf,cg=coupling(x,v,rho,gx,gv,r,mf,h,not exclude); a+=cf/mf; df+=cg
        residual=max(residual,float(np.linalg.norm(cf.sum(0)+cg.sum(0)))); mo=max(mo,ol)
        dt=min(.20*h/(C0+np.linalg.norm(v,axis=1).max()),.20*np.sqrt(h/max(np.linalg.norm(a,axis=1).max(),G)),.08*np.sqrt(mg/(2*KN)), .08*np.sqrt(J/K_ROT),end-t,max(target-t,1e-9))
        rho+=dt*dr;clamps+=np.count_nonzero((rho<.98*RHO0)|(rho>1.15*RHO0));rho=np.clip(rho,.98*RHO0,1.15*RHO0)
        v+=dt*a;x+=dt*v; imp,nh,Mp=project_moment(x,v,dp,L,H,True,mf,theta,omega,pivot); impulse+=imp;hits+=nh;fi+=dt*F;gi+=dt*Fg;mi+=dt*Ms;mg_i+=dt*Mg;mp+=Mp
        gv+=dt*df/mg;w+=dt*tq/I;gx+=dt*gv
        extra_moment=0.
        # === COUPLING VOLUME: koreksi posisi dan impuls ===
        if exclude:
            for _ in range(4):
                cc,ii,rr=exclude_disks(x,v,gx,gv,mf,mg,r,.10*dp);ec+=cc;ei+=ii;resid_imp=max(resid_imp,rr)
                im2,nh2,mm2=project_moment(x,v,dp,L,H,True,mf,theta,omega,pivot);impulse+=im2;hits+=nh2;mp+=mm2;extra_moment+=mm2
                for j in range(len(gx)):
                    for k,lim in ((0,L),(1,H)):
                        if gx[j,k]<r:gx[j,k]=r;gv[j,k]=max(gv[j,k],0.)
                        if gx[j,k]>lim-r:gx[j,k]=lim-r;gv[j,k]=min(gv[j,k],0.)
        # === KERUNTUHAN STRUKTUR: cek sambungan dan integrasi rotasi ===
        if not rigid:
            if not broken and K_ROT*theta>=1000*capacity:broken=True;tfail=t
            if broken:
                grav=mass_p*G*(-PW/2*np.cos(theta)+PH/2*np.sin(theta));rest=.05*damp*omega
            else:grav=0.;rest=K_ROT*theta+damp*omega
            correction=Mp
            if exclude: # sum correction impulses from all exclusion sweeps
                correction+=extra_moment
            omega+=(dt*(Ms+Mg+grav-rest)+correction)/J;theta+=dt*omega
            if theta<0:theta=0.;omega=max(0.,omega)
            if theta>=np.pi/2:theta=np.pi/2;omega=0.
        t+=dt
        if not np.isfinite(x).all() or not np.isfinite(gx).all(): raise RuntimeError('Tidak stabil')
    return dict(d=np.array(data),x=np.array(xp),p=np.array(pp),g=np.array(gp),n=n,depth=depth,dp=dp,capacity=capacity,tfail=tfail,exclude=exclude,rigid=rigid,J=J,rho_pillar=rho_pillar)


# ============================================================================
# SKENARIO BATCH DAN VERIFIKASI NUMERIK
# ============================================================================

# Kolom 1–3: gaya horizontal; 11–13: momen searah jarum jam terhadap kaki hilir.
HEADER='t_s,F_air_N_m,F_gran_N_m,F_total_N_m,v_air_max_m_s,v_gran_max_m_s,p_max_Pa,overlap_fraction,drag_residual_N_m,pier_corrections,rho_clamps,M_air_Nm_m,M_gran_Nm_m,M_total_Nm_m,fluid_inside_count,penetration_m,exclusion_events,exclusion_impulse_Ns_m,impulse_residual_Ns_m,theta_rad,omega_rad_s,hinge_broken'
CASES=[('N0',0,.7,.05,.25,True,True,2400.),('N6',6,.7,.05,.25,True,True,2400.),('N12',12,.7,.05,.25,True,True,2400.),('N12_fine',12,.7,.04,.25,True,True,2400.),('no_excl',12,.7,.05,.25,False,True,2400.),('H050',12,.5,.05,.25,True,True,2400.),('H090',12,.9,.05,.25,True,True,2400.),('strong',12,.7,.05,1.2,True,False,2400.),('weak_same',12,.7,.05,.10,True,False,2400.),('strong_high',12,.9,.05,1.2,True,False,2400.),('weak',12,.9,.05,.10,True,False,2400.),('light600',12,.9,.05,.10,True,False,600.),('light250',12,.9,.05,.10,True,False,250.)]

def tests():
    mg=RHO_BATUAN*np.pi*RADIUS**2; dt=2e-5;dist=2*RADIUS+.005;u=-2.;mo=0.
    for _ in range(100000):
        ol=2*RADIUS-dist
        if ol>0:
            fn,_=contact(u,0.,ol,mg/2);u+=2*fn/mg*dt;mo=max(mo,ol/(2*RADIUS))
        dist+=u*dt
        if dist>=2*RADIUS and u>0:break
    # manufactured single fluid–disk collision, conservation of linear momentum
    x=np.array([[.04,0.]]);v=np.array([[-1.,0.]]);gx=np.array([[0.,0.]]);gv=np.zeros((1,2));mf=RHO0*DP**2;p0=mf*v.sum(0)+mg*gv.sum(0);count,imp,res=exclude_disks(x,v,gx,gv,mf,mg,RADIUS,.1*DP)
    p1=mf*v.sum(0)+mg*gv.sum(0);dist2=float(np.linalg.norm(x[0]-gx[0]));
    # verification of semi-implicit rotation update in undamped linear harmonic case
    J=RHO_PILAR*PW*PH*(PW**2+PH**2)/3;wn=np.sqrt(K_ROT/J);tt=np.arange(0,2.,.0005);theta=.01;omega=0.;err=[]
    for t in tt:
        err.append(theta-.01*np.cos(wn*t));omega-=.0005*K_ROT*theta/J;theta+=.0005*omega
    return dict(restitusi_target=E,restitusi_hitung=u/2,overlap_tumbukan_pct=mo*100,jarak_pasca_proyeksi_m=dist2,jarak_target_m=RADIUS+.1*DP,residu_momentum_pasangan=float(np.linalg.norm(p1-p0)),impuls_uji_Ns_m=imp,rmse_rotasi_rad=float(np.sqrt(np.mean(np.array(err)**2))))


# ============================================================================
# VALIDASI EKSPERIMEN - Lobovsky et al. (2014), validasi parsial
# ============================================================================

@njit(cache=True)
def rhs_benchmark(x,v,rho,b,kind,m,h,L,H):
    n=len(x); nb=len(b); cs=2*h
    nx=int((L+8*h)/cs)+2; ny=int((H+8*h)/cs)+2
    head=np.full(nx*ny,-1,np.int64); nxt=np.full(n+nb,-1,np.int64)
    for j in range(n+nb):
        if j<n: xx,yy=x[j,0],x[j,1]
        else: xx,yy=b[j-n,0],b[j-n,1]
        ix=max(0,min(nx-1,int((xx+4*h)/cs))); iy=max(0,min(ny-1,int((yy+4*h)/cs)))
        k=iy*nx+ix; nxt[j]=head[k]; head[k]=j
    a=np.zeros((n,2)); a[:,1]=-G; dr=np.zeros(n); force=0.
    p=np.maximum(0.,C0*C0*(rho-RHO0)); fac=10/(7*np.pi*h**3)
    for i in range(n):
        ix=max(0,min(nx-1,int((x[i,0]+4*h)/cs))); iy=max(0,min(ny-1,int((x[i,1]+4*h)/cs)))
        for cy in range(max(0,iy-1),min(ny,iy+2)):
            for cx in range(max(0,ix-1),min(nx,ix+2)):
                j=head[cy*nx+cx]
                while j!=-1:
                    if j!=i:
                        if j<n:
                            dx=x[i,0]-x[j,0]; dy=x[i,1]-x[j,1]; dvx=v[i,0]-v[j,0]; dvy=v[i,1]-v[j,1]; pj=p[j]; rj=rho[j]
                        else:
                            k=j-n; dx=x[i,0]-b[k,0]; dy=x[i,1]-b[k,1]; dvx=v[i,0]; dvy=v[i,1]; pj=max(0.,p[i]+RHO0*G*dy); rj=RHO0+pj/(C0*C0)
                        r2=dx*dx+dy*dy
                        if 1e-18<r2<4*h*h:
                            r=np.sqrt(r2); q=r/h; dw=fac*(-3*q+2.25*q*q if q<1 else -.75*(2-q)**2); gx=dw*dx/r; gy=dw*dy/r
                            dot=dvx*dx+dvy*dy; visc=0.
                            if dot<0: visc=-ALPHA*C0*h*dot/((r2+.01*h*h)*.5*(rho[i]+rj))
                            c=-m*(p[i]/rho[i]**2+pj/rj**2+visc); ax=c*gx; ay=c*gy
                            a[i,0]+=ax; a[i,1]+=ay; dr[i]+=m*(dvx*gx+dvy*gy)
                            if j<n:
                                # Delta-SPH: difusi densitas dengan koreksi gradien hidrostatik
                                dr[i]+=2*.25*h*C0*m/rj*(rho[i]-rj+RHO0*G*dy/(C0*C0))*(dx*gx+dy*gy)/(r2+.01*h*h)
                            if j>=n and kind[j-n]==1: force-=m*ax
                    j=nxt[j]
    return a,dr,force

@njit(cache=True)
def project_benchmark(x,v,dp,L,H,obstacle,m):
    eps=.45*dp; impulse=0.; hits=0
    for i in range(len(x)):
        for k,limit in ((0,L),(1,H)):
            if x[i,k]<eps:
                x[i,k]=eps
                if v[i,k]<0: v[i,k]=0.
            if x[i,k]>limit-eps:
                x[i,k]=limit-eps
                if v[i,k]>0: v[i,k]=0.
        if obstacle and POSISI_PILAR-eps<x[i,0]<POSISI_PILAR+LEBAR_PILAR+eps and x[i,1]<TINGGI_PILAR+eps:
            dl=x[i,0]-(POSISI_PILAR-eps); rr=POSISI_PILAR+LEBAR_PILAR+eps-x[i,0]; tt=TINGGI_PILAR+eps-x[i,1]; hits+=1
            if dl<=rr and dl<=tt:
                x[i,0]=POSISI_PILAR-eps
                if v[i,0]>0: impulse+=m*v[i,0]; v[i,0]=0.
            elif rr<=tt:
                x[i,0]=POSISI_PILAR+LEBAR_PILAR+eps
                if v[i,0]<0: impulse+=m*v[i,0]; v[i,0]=0.
            else:
                x[i,1]=TINGGI_PILAR+eps
                if v[i,1]<0: v[i,1]=0.
    return impulse,hits

def benchmark(depth,dp=.02):
    L,H,res=1.61,.90,.60; m=RHO0*dp**2; h=1.3*dp
    xx,yy=np.meshgrid(np.arange(dp/2,res,dp),np.arange(dp/2,depth,dp));x=np.column_stack((xx.ravel(),yy.ravel()));v=np.zeros_like(x);rho=RHO0+RHO0*G*(depth-x[:,1])/C0**2
    b=np.array([( (ix+.5)*dp,(iy+.5)*dp) for iy in range(-3,int(np.ceil(H/dp))+3) for ix in range(-3,int(np.ceil(L/dp))+3) if (ix+.5)*dp<0 or (ix+.5)*dp>L or (iy+.5)*dp<0 or (iy+.5)*dp>H]);kind=np.zeros(len(b),dtype=np.int64)
    t=0.;target=0.;rows=[];end=.8
    while True:
        if t>=target-1e-10 or t>=end-1e-10:
            front=min(L,np.max(x[:,0])+dp/2);rows.append([t,front,(front-res)/depth,t*np.sqrt(G/depth)]);target+=.005
        if t>=end-1e-10:break
        a,dr,_=rhs_benchmark(x,v,rho,b,kind,m,h,L,H);dt=min(.20*h/(C0+np.linalg.norm(v,axis=1).max()),.20*np.sqrt(h/max(np.linalg.norm(a,axis=1).max(),G)),end-t,max(target-t,1e-10));rho=np.clip(rho+dt*dr,.98*RHO0,1.15*RHO0);v+=dt*a;x+=dt*v;project_benchmark(x,v,dp,L,H,False,m);t+=dt
    d=np.array(rows);mask=(d[:,3]>1)&(d[:,1]<L-2*dp)
    if mask.sum()<5:raise RuntimeError('Jendela fit kurang')
    fit=np.polyfit(d[mask,3],d[mask,2],1);return d,mask,fit

def summarize_benchmark(out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    out=Path(out);summary=[];fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(dep,ref) in zip(axs,[(.3,1.56),(.6,1.34)]):
        for dp,suffix in [(.02,''),(.01,'_fine')]:
            d=np.loadtxt(out/f'eksperimen_H{dep:.2f}{suffix}.csv',delimiter=',',skiprows=1);mask=d[:,4].astype(bool);fit=np.polyfit(d[mask,3],d[mask,2],1);err=(fit[0]-ref)/ref*100
            summary.append([dep,dp,ref,fit[0],err,mask.sum(),d[mask,3].min(),d[mask,3].max()]);ax.plot(d[:,3],d[:,2],label=f'dp={dp:.2f} m; v*={fit[0]:.3f}');ax.plot(d[mask,3],np.polyval(fit,d[mask,3]),'--',lw=1)
        t=np.array([1.,min(2.,d[mask,3].max())]);ax.plot(t,d[mask,2][0]+ref*(t-t[0]),':',lw=2,label=f'Kemiringan eksperimen {ref:.2f} (offset ilustratif)');ax.set(xlabel='t*',ylabel='x*',title=f'H={dep:.2f} m');ax.legend(fontsize=8);ax.grid(alpha=.2)
    np.savetxt(out/'validasi_eksperimen.csv',summary,delimiter=',',header='H_m,dp_m,vstar_eksperimen,vstar_simulasi,galat_signed_pct,N_fit,tstar_min,tstar_max',comments='');fig.savefig(out/'validasi_eksperimen.png',dpi=170);plt.close(fig);print(summary,flush=True)

def validasi_eksperimen(out=None):
    out=Path(out or Path(__file__).parent/'hasil');out.mkdir(exist_ok=True,parents=True)
    for dep in (.3,.6):
        for dp,suffix in [(.02,''),(.01,'_fine')]:
            d,mask,fit=benchmark(dep,dp);np.savetxt(out/f'eksperimen_H{dep:.2f}{suffix}.csv',np.column_stack((d,mask)),delimiter=',',header='t_s,front_m,xstar,tstar,fit_mask',comments='')
    summarize_benchmark(out)


# ============================================================================
# VISUALISASI DAN ANIMASI
# ============================================================================

def scene(ax,r,i,scale):
    from matplotlib.patches import Polygon,Circle
    d=r['d'];th=d[i,19];c=np.cos(th);sn=np.sin(th);lc=np.array([[-PW,0],[0,0],[0,PH],[-PW,PH]])
    poly=np.column_stack((PX+PW+c*lc[:,0]+sn*lc[:,1],-sn*lc[:,0]+c*lc[:,1]));broken=bool(d[i,21]);label='terguling' if th>=np.pi/2-1e-5 else ('sambungan putus' if broken else 'sambungan utuh')
    ax.clear();ax.set(xlim=(0,L),ylim=(0,1.4),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f't={d[i,0]:.2f} s | sudut={np.rad2deg(th):.1f}° | {label}')
    sc=ax.scatter(*r['x'][i].T,c=r['p'][i]/1000,cmap='Blues',s=15,vmin=0,vmax=scale,edgecolors='none')
    for x,y in r['g'][i]:ax.add_patch(Circle((x,y),RADIUS,facecolor='#e99b43',edgecolor='#8b4513',lw=.5,zorder=3))
    ax.add_patch(Polygon(poly,closed=True,facecolor='#c1594d' if broken else '#526976',edgecolor='#253142',lw=1.2,zorder=4));ax.plot(PX+PW,0,'ko',ms=3,zorder=5)
    return sc

def buat_animasi(r):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    d=r['d'];scale=max(1,np.percentile(r['p'],99)/1000);fig,(ax,af,aa)=plt.subplots(3,1,figsize=(10,8),layout='constrained',gridspec_kw={'height_ratios':[1.7,1,1]});fig.colorbar(ScalarMappable(norm=Normalize(0,scale),cmap='Blues'),ax=ax,label='Tekanan (kPa, P99)');lines=[]
    for col,label in [(1,'Air'),(2,'Granular'),(3,'Total')]:
        af.plot(d[:,0],d[:,col]/1000,alpha=.10);ln,=af.plot([],[],label=label);lines.append((ln,col))
    af.set(ylabel='Gaya x (kN/m)',xlim=(0,d[-1,0]));af.legend();af.grid(alpha=.2)
    aa.plot(d[:,0],np.rad2deg(d[:,19]),alpha=.12);ang,=aa.plot([],[],label='Rotasi pilar');aa.set(xlabel='Waktu (s)',ylabel='Sudut (derajat)',xlim=(0,d[-1,0]),ylim=(0,max(2,1.1*np.rad2deg(d[:,19].max()))));aa.grid(alpha=.2);aa.legend()
    fig.suptitle('DEM–WCSPH | eksklusi volume + blok berengsel hipotetis')
    def update(i):
        scene(ax,r,i,scale)
        for ln,col in lines:ln.set_data(d[:i+1,0],d[:i+1,col]/1000)
        ang.set_data(d[:i+1,0],np.rad2deg(d[:i+1,19]))
    anim=FuncAnimation(fig,update,frames=len(d),interval=FRAME*1000,repeat=True);paused=False
    def key(ev):
        nonlocal paused
        if ev.key==' ':paused=not paused;anim.pause() if paused else anim.resume()
        if ev.key=='escape':plt.close(fig)
    fig.canvas.mpl_connect('key_press_event',key)
    return fig, anim, update


# ============================================================================
# PENYIMPANAN HASIL - CSV, NPZ, PNG, GIF, MP4
# ============================================================================

def simpan_run(r, out, gif=True, mp4=True):
    """Simpan run saat ini tanpa menghitung ulang solver."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter, FFMpegWriter, writers
    out = Path(out) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    d = r['d']
    np.savetxt(out/'data_simulasi.csv',d,delimiter=',',header=HEADER,comments='')
    np.savez_compressed(out/'data_lengkap.npz',**r)
    meta = dict(N=int(r['n']), H0_m=float(r['depth']), dp_m=float(r['dp']),
                t_akhir_s=float(d[-1,0]), radius_m=RADIUS, rho_batuan=RHO_BATUAN,
                rho_pilar=float(r['rho_pillar']), kapasitas_kNm_m=float(r['capacity']),
                eksklusi=bool(r['exclude']), pilar_kaku=bool(r['rigid']),
                domain_m=[L,H], reservoir_m=PANJANG_RESERVOIR, pilar_m=[PX,PW,PH],
                KN=KN,E=E,MU=MU,CD=CD,K_ROT=K_ROT,ZETA=ZETA,G=G,RHO0=RHO0,C0=C0,
                ALPHA=ALPHA,FRAME_DT=FRAME_DT,gaya_puncak_kN_m=float(d[:,3].max()/1000),
                momen_abs_puncak_kNm_m=float(abs(d[:,13]).max()/1000),
                rotasi_max_deg=float(np.rad2deg(d[:,19]).max()),t_putus_s=float(r['tfail']))
    (out/'parameter_dan_ringkasan.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    fig,anim,update=buat_animasi(r)
    update(len(d)-1)
    fig.savefig(out/'hasil_simulasi.png',dpi=180)
    fps=max(1,round(1/FRAME))
    if gif:
        try: anim.save(out/'animasi_simulasi.gif',writer=PillowWriter(fps=fps),dpi=90)
        except Exception as e: print(f'GIF gagal: {e}')
    if mp4:
        if writers.is_available('ffmpeg'):
            try: anim.save(out/'animasi_simulasi.mp4',writer=FFMpegWriter(fps=fps),dpi=110)
            except Exception as e: print(f'MP4 gagal: {e}')
        else: print('FFmpeg tidak tersedia; MP4 dilewati.')
    if anim.event_source is not None: anim.event_source.stop()
    plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(9,7),layout='constrained',sharex=True)
    for col,label in [(1,'Air'),(2,'Granular'),(3,'Total')]:
        axs[0].plot(d[:,0],d[:,col]/1000,label=label)
    axs[0].set_ylabel('Gaya x (kN/m)');axs[0].legend()
    axs[1].plot(d[:,0],abs(d[:,13])/1000);axs[1].set_ylabel('|Momen| (kN m/m)')
    axs[2].plot(d[:,0],np.rad2deg(d[:,19]));axs[2].set(xlabel='Waktu (s)',ylabel='Rotasi (derajat)')
    for ax in axs: ax.grid(alpha=.2)
    fig.savefig(out/'grafik_gaya_momen_rotasi.png',dpi=160);plt.close(fig)
    print(f'Hasil tersimpan di: {out.resolve()}',flush=True)
    return out

def summarize(cases,out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    out.mkdir(exist_ok=True,parents=True);rows=[]
    for name,n,depth,dp,cap,ex,rigid,den in CASES:
        if name not in cases:continue
        r=cases[name];d=r['d'];np.savetxt(out/(name+'.csv'),d,delimiter=',',header=HEADER,comments='');theta=np.rad2deg(d[:,19]);status='kaku' if rigid else ('terguling' if theta.max()>=89.999 else ('sambungan putus' if d[-1,21] else 'utuh'))
        rows.append([name,n,depth,dp,cap,den,ex,rigid,len(r['x'][0]),n*np.pi*RADIUS**2,n*RHO_BATUAN*np.pi*RADIUS**2,*list(d[:,1:4].max(0)/1000),abs(d[:,13]).max()/1000,theta.max(),float(r['tfail']),status,d[:,14].max(),d[:,15].max(),d[:,7].max()*100,d[:,8].max(),d[:,18].max(),int(d[-1,10]),int(d[-1,16])])
    with (out/'ringkasan.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f);wr.writerow(['kasus','N_batu','H0_m','dp_m','kapasitas_kNm_m','rho_pilar_kg_m3','eksklusi','kaku','N_air','luas_padat_m2','massa_padat_kg_m','F_air_peak_kN_m','F_DEM_peak_kN_m','F_total_peak_kN_m','M_peak_kNm_m','theta_max_deg','t_putus_s','status','N_air_dalam_disk_max','penetrasi_max_m','overlap_DEM_pct','residu_drag_N_m','residu_impuls_Ns_m','clamp_rho','event_eksklusi']);wr.writerows(rows)
    (out/'uji_numerik.json').write_text(json.dumps(tests(),indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for name,keys,labels in [('variasi_granular',['N0','N6','N12'],['N=0','N=6','N=12']),('variasi_air',['H050','N12','H090'],['H=0.50 m','H=0.70 m','H=0.90 m']),('sensitivitas',['N12','N12_fine'],['dp=0.05 m','dp=0.04 m']),('perbandingan_volume',['no_excl','N12'],['Gaya hambat + apung (lama)','Hambat + eksklusi (baru)'])]:
        fig,axs=plt.subplots(2,1,figsize=(8,5.8),layout='constrained',sharex=True)
        for k,label in zip(keys,labels):
            d=cases[k]['d'];axs[0].plot(d[:,0],d[:,3]/1000,label=label);axs[1].plot(d[:,0],abs(d[:,13])/1000,label=label)
        for ax,y in zip(axs,['Gaya total x (kN/m)','|Momen kaki hilir| (kN m/m)']):ax.set_ylabel(y);ax.grid(alpha=.2);ax.legend(fontsize=9)
        axs[-1].set_xlabel('Waktu (s)');fig.savefig(out/(name+'.png'),dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,1,figsize=(8,5.6),layout='constrained',sharex=True)
    for k,label in [('strong_high','2400 kg/m³; Mc=1.2'),('weak','2400 kg/m³; Mc=0.1'),('light600','600 kg/m³; Mc=0.1')]:
        d=cases[k]['d'];axs[0].plot(d[:,0],np.rad2deg(d[:,19]),label=label);axs[1].plot(d[:,0],abs(d[:,13])/1000,label=label)
        tf=float(cases[k]['tfail']);
        if tf>=0:axs[0].axvline(tf,color='.5',ls=':',lw=.8)
    axs[0].set_ylabel('Sudut pilar (derajat)');axs[1].set(xlabel='Waktu (s)',ylabel='|Momen luar| (kN m/m)')
    for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'respons_dinamis.png',dpi=160);plt.close(fig)
    rr=cases['light600'];scale=max(1,np.percentile(rr['p'],99)/1000);fig,axs=plt.subplots(3,1,figsize=(8,6.5),layout='constrained');d=rr['d'];idx=[0,int(np.argmin(abs(d[:,19]-np.pi/4))),int(np.argmax(d[:,19]))]
    for ax,i in zip(axs,idx):scene(ax,rr,i,scale)
    fig.colorbar(ScalarMappable(norm=Normalize(0,scale),cmap='Blues'),ax=axs,label='Tekanan (kPa; P99)');fig.savefig(out/'tahapan_terguling.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained');
    for k,label in [('no_excl','Tanpa eksklusi'),('N12','Dengan eksklusi')]:d=cases[k]['d'];ax.plot(d[:,0],d[:,14],label=label)
    ax.set(xlabel='Waktu (s)',ylabel='Jumlah pusat air di dalam disk');ax.grid(alpha=.2);ax.legend();fig.savefig(out/'penetrasi_volume.png',dpi=160);plt.close(fig)


# ============================================================================
# BATCH DAN EKSEKUSI PROGRAM
# ============================================================================

def batch(out):
    out.mkdir(parents=True,exist_ok=True);cases={}
    for name,n,dep,dp,cap,ex,rigid,den in CASES:
        rr=run(n,dep,dp,exclude=ex,capacity=cap,rigid=rigid,rho_pillar=den);cases[name]=rr;np.savez_compressed(out/(name+'.npz'),**rr)
    summarize(cases,out)
    validasi_eksperimen(out)

def main():
    ap=argparse.ArgumentParser(description='RBL DEM-WCSPH satu file')
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--batch',action='store_true',help='Semua skenario laporan + validasi')
    modes.add_argument('--validasi',action='store_true',help='Benchmark eksperimen air murni')
    modes.add_argument('--uji',action='store_true',help='Verifikasi numerik')
    ap.add_argument('--out',type=Path,default=FOLDER_HASIL)
    ap.add_argument('--save',action='store_true',help='Simpan run tunggal')
    ap.add_argument('--no-show',action='store_true',help='Tanpa jendela animasi')
    ap.add_argument('--no-gif',action='store_true')
    ap.add_argument('--no-mp4',action='store_true')
    a=ap.parse_args()
    if a.batch: batch(a.out);return
    if a.validasi: validasi_eksperimen(a.out);return
    if a.uji: print(json.dumps(tests(),indent=2));return
    tampil=TAMPILKAN_ANIMASI and not a.no_show
    simpan=SIMPAN_HASIL or a.save
    if not tampil:
        import matplotlib
        matplotlib.use('Agg')
    r=run()
    if tampil:
        import matplotlib.pyplot as plt
        fig,anim,_=buat_animasi(r)
        plt.show()
        plt.close(fig)
    if simpan: simpan_run(r,a.out,SIMPAN_GIF and not a.no_gif,SIMPAN_MP4 and not a.no_mp4)
    if not tampil and not simpan: print('Simulasi selesai; tanpa penyimpanan.')

if __name__=='__main__':main()
