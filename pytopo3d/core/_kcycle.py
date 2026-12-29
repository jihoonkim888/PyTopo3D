"""Experimental CUDA K-cycle for matrix-free elasticity.

In OC, flexible CG reuses recent displacement changes. The preconditioner uses
single precision and diagonally scaled half-precision coarse matrices.
Always recompute equilibrium and residual work on the original double
precision problem before accepting a solution. A numerical rejection
retries the same field using the standard CUDA H8 solver.
"""

import itertools
import math

from ..utils.optional import HAS_CUPY, cp
from ._matrix_free import H8
from ._cuda_graph import GraphCycle, GraphUnsupported
import numpy as np
from scipy.linalg.lapack import dpotrf, dpotri

from pytopo3d.utils.stiffness import lk_H8

V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
F4, F8 = np.float32, np.float64
i32, f32 = np.int32, np.float32
T = 256  # threads per block


def corners(t, h):
    """8 x 8 interpolation from coarse corners to the corners of a cell at centre t in [-1, 1], size h."""
    p = (np.asarray(t)[None, :] + 1) / 2 + (V - 0.5) * h
    return np.prod(np.where(V[None], p[:, None, :], 1 - p[:, None, :]), axis=2)


def lift(t, h):
    return np.kron(corners(t, h), np.eye(3))


def moment_tables(KE, level):
    """C[27][24][24] with K_coarse = sum_p C_p m_p, m_p = sum_cells E tx^p0 ty^p1 tz^p2 on a level-`level` cell."""
    h, pts = 0.5**level, (-1.0, 0.0, 1.0)
    samples = np.array(
        [lift((x, y, z), h).T @ KE @ lift((x, y, z), h) for z in pts for y in pts for x in pts]
    )
    inv = np.linalg.inv(np.vander(pts, 3, increasing=True))  # values -> monomials, per axis
    a = samples.reshape(3, 3, 3, 24, 24)
    a = np.einsum("pz,qy,rx,zyxab->pqrab", inv, inv, inv, a)
    return a.reshape(27, 24, 24)  # index p = px + 3 py + 9 pz


HEAD = r"""
#include <cuda_fp16.h>
typedef unsigned char u8; typedef unsigned short u16;
#define NODE int i=blockIdx.x*blockDim.x+threadIdx.x; const int P=X*Y, N=P*Z;
#define INSIDE(i) (i%X>0&&i%X<X-1&&i/X%Y>0&&i/X%Y<Y-1&&i/P>0&&i/P<Z-1)
#define SUMS(M) __shared__ double sh[M][256]; double loc[M]; for(int k=0;k<M;k++)loc[k]=0.;
#define REDUCE(M,out) for(int k=0;k<M;k++)sh[k][threadIdx.x]=loc[k]; __syncthreads(); \
 for(int s=128;s>0;s/=2){ if(threadIdx.x<s)for(int k=0;k<M;k++)sh[k][threadIdx.x]+=sh[k][threadIdx.x+s]; __syncthreads(); } \
 if(threadIdx.x==0)for(int k=0;k<M;k++)out[blockIdx.x+k*gridDim.x]=sh[k][0];
#define TOTAL(M) __shared__ double sh[M][256]; for(int k=0;k<M;k++){double t=0.;for(int j=threadIdx.x;j<n;j+=256)t+=part[j+k*n];sh[k][threadIdx.x]=t;} __syncthreads(); \
 for(int s=128;s>0;s/=2){ if(threadIdx.x<s)for(int k=0;k<M;k++)sh[k][threadIdx.x]+=sh[k][threadIdx.x+s]; __syncthreads(); }
"""


def fine_operator(ke, real, centre=True):
    """Code that adds (A g)_i to u, v, w. G(k, t) reads component k of the field at offset t.

    Every row of A sums to zero for a translation. With centre=False G is the difference from node i, which
    keeps smooth fields accurate in single precision.
    """
    lit = (
        (lambda v: f"{v:.9g}f" if "e" in f"{v:.9g}" or "." in f"{v:.9g}" else f"{v:.9g}.f")
        if real == "float"
        else (lambda v: f"{v:.17g}")
    )
    off = lambda d: "+".join(f"({int(c)})*{s}" for c, s in zip(d, ("1", "X", "P")) if c) or "0"
    code = [f"{real} u=0,v=0,w=0;"] + [f"const {real} m{j}=e[i-({off(v)})];" for j, v in enumerate(V)]
    for d in itertools.product((-1, 0, 1), repeat=3):
        pairs = [(j, k) for j in range(8) for k in range(8) if np.all(V[k] - V[j] == d)]
        if not centre and not any(d):
            continue
        code.append("{" + "".join(f"const {real} x{k}=G({k},{off(d)});" for k in range(3)))
        sums = {}
        for j, z in enumerate("uvw"):
            for k in range(3):
                f = [(a, ke[3 * a + j, 3 * b + k]) for a, b in pairs]
                signs = tuple((a, 1 if r * f[0][1] >= 0 else -1) for a, r in f)
                if signs not in sums:
                    sums[signs] = f"s{len(sums)}"
                    code.append(
                        f"const {real} {sums[signs]}="
                        + "".join(("+" if g > 0 else "-") + f"m{a}" for a, g in signs)
                        + ";"
                    )
                code.append(f"{z}+=({lit(f[0][1])}*{sums[signs]})*x{k};")
        code.append("}")
    return "".join(code)


def coarse_operator():
    """A stored 27-point matrix in 16 bits, every row divided by its diagonal entry dg.

    The product works on differences from node i, which keeps smooth fields accurate. The place of the middle
    block holds the row sums instead. They are zero unless a fixed component is near.
    """
    c = [
        "float u=0,v=0,w=0;",
        "for(int dz=-1,q=0;dz<2;dz++)for(int dy=-1;dy<2;dy++)for(int dx=-1;dx<2;dx++,q+=9){const int t=dx+dy*X+dz*P;const float x0=q==117?g0:G(0,t)-g0,x1=q==117?g1:G(1,t)-g1,x2=q==117?g2:G(2,t)-g2;",
    ]
    for r, z in enumerate("uvw"):
        c.append(
            f"{z}+="
            + "+".join(
                f"__half2float(*(const __half*)(A+i+(size_t)N*(q+{3 * r + k})))*x{k}" for k in range(3)
            )
            + ";"
        )
    return (
        "const float g0=G(0,0),g1=G(1,0),g2=G(2,0);"
        + c[0]
        + "\n#pragma unroll\n"
        + "".join(c[1:])
        + "}u*=dg[i];v*=dg[i+N];w*=dg[i+2*N];"
    )


def solver_source(ke):
    """Kernels of both kinds of level. ST, FREE and MAT hide what differs."""
    fine = dict(
        tag="0",
        mat="const float* __restrict__ e,const float* __restrict__ st,const u8* __restrict__ mb,",
        op=fine_operator(ke, "float"),
        st=lambda k, t="0": f"st[i+({t})]",
        free=lambda k: f"((mb[i]>>{k})&1)",
    )
    coarse = dict(
        tag="1",
        mat="const u16* __restrict__ A,const float* __restrict__ dg,const float* __restrict__ st,const u8* __restrict__ mb,",
        op=coarse_operator(),
        st=lambda k, t="0": f"st[i+({t})+({k})*N]",
        free=lambda k: "1",
    )
    src = [HEAD]
    for lv in (fine, coarse):
        args, op, st, free, tag = lv["mat"], lv["op"], lv["st"], lv["free"], lv["tag"]
        dims = "int X,int Y,int Z,"
        zero = lambda y: f"{y}[i]={y}[i+N]={y}[i+2*N]=0.f;"

        def each(line):
            return "".join(line(k, z) for k, z in enumerate("uvw"))

        # x = S r + 4 S (r - A S r): both steps from zero in one pass
        src.append(
            f'extern "C" __global__ void first{tag}({dims}{args}const float* __restrict__ r,float* __restrict__ y){{NODE if(i>=N)return; if(!INSIDE(i)){{{zero("y")}return;}}\n#define G(k,t) (r[i+(t)+(k)*N]*{"st[i+(t)]" if tag == "0" else "st[i+(t)+(k)*N]"})\n{op}\n#undef G\n'
            + each(lambda k, z: f"y[i+{k}*N]={free(k)}?{st(k)}*(5.f*r[i+{k}*N]-4.f*{z}):0.f;")
            + "}"
        )
        G = (
            "#define G(k,t) x[i+(t)+(k)*N]\n"
            if tag == "1"
            else "const float c0=x[i],c1=x[i+N],c2=x[i+2*N];\n#define G(k,t) (x[i+(t)+(k)*N]-c##k)\n"
        )
        if tag == "0":
            op = fine_operator(ke, "float", False)
        src.append(
            f'extern "C" __global__ void resid{tag}({dims}{args}const float* __restrict__ x,const float* __restrict__ r,float* __restrict__ y){{NODE if(i>=N)return; if(!INSIDE(i)){{{zero("y")}return;}}\n{G}{op}\n#undef G\n'
            + each(lambda k, z: f"y[i+{k}*N]={free(k)}?r[i+{k}*N]-{z}:0.f;")
            + "}"
        )
        src.append(
            f'extern "C" __global__ void sweep{tag}({dims}{args}const float* __restrict__ x,const float* __restrict__ r,float* __restrict__ y,float c){{NODE if(i>=N)return; if(!INSIDE(i)){{{zero("y")}return;}}\n{G}{op}\n#undef G\n'
            + each(lambda k, z: f"y[i+{k}*N]={free(k)}?x[i+{k}*N]+c*{st(k)}*(r[i+{k}*N]-{z}):0.f;")
            + "}"
        )
        # last step of the cycle with r.y and q.y
        src.append(
            f'extern "C" __global__ void lastsweep{tag}({dims}{args}const float* __restrict__ x,const float* __restrict__ r,const float* __restrict__ q,float* __restrict__ y,double* part){{NODE SUMS(2) if(i<N){{ if(!INSIDE(i)){{{zero("y")}}}else{{\n{G}{op}\n#undef G\n'
            + each(
                lambda k, z: (
                    f"{{const float n={free(k)}?x[i+{k}*N]+{st(k)}*(r[i+{k}*N]-{z}):0.f;y[i+{k}*N]=n;loc[0]+=(double)(n*r[i+{k}*N]);loc[1]+=(double)(n*q[i+{k}*N]);}}"
                )
            )
            + "}} REDUCE(2,part)}"
        )
        # y = A x with x.y, x.a and x.b
        src.append(
            f'extern "C" __global__ void mul{tag}({dims}{args}const float* __restrict__ x,float* __restrict__ y,const float* __restrict__ a,const float* __restrict__ b,double* part){{NODE SUMS(3) if(i<N){{ if(!INSIDE(i)){{{zero("y")}}}else{{\n{G}{op}\n#undef G\n'
            + each(
                lambda k, z: (
                    f"{{const float n={free(k)}?{z}:0.f,h=x[i+{k}*N];y[i+{k}*N]=n;loc[0]+=(double)(n*h);loc[1]+=(double)(h*a[i+{k}*N]);loc[2]+=(double)(h*b[i+{k}*N]);}}"
                )
            )
            + "}} REDUCE(3,part)}"
        )
    src.append(r"""
extern "C" __global__ void down(int X,int Y,int Z,int U,int W,int H,const float* __restrict__ f,float* __restrict__ c){
 int i=blockIdx.x*blockDim.x+threadIdx.x; const int m=U*W*H,n=X*Y*Z; if(i>=m)return; const int x=i%U,y=i/U%W,z=i/(U*W); float a=0,b=0,d=0;
 if(x>0&&x<U-1&&y>0&&y<W-1&&z>0&&z<H-1){ const int cx=2*x-1,cy=2*y-1,cz=2*z-1;
  for(int t=0;t<27;t++){ const int dx=t%3-1,dy=t/3%3-1,dz=t/9-1; if(cx+dx>=X-1||cy+dy>=Y-1||cz+dz>=Z-1)continue; const int j=cx+dx+(cy+dy+(cz+dz)*Y)*X;
   const float w=(dx?.5f:1.f)*(dy?.5f:1.f)*(dz?.5f:1.f); a+=w*f[j];b+=w*f[j+n];d+=w*f[j+2*n]; } }
 c[i]=a;c[i+m]=b;c[i+2*m]=d; }
extern "C" __global__ void up(int X,int Y,int Z,int U,int W,int H,const float* __restrict__ c,const u8* __restrict__ mb,float* __restrict__ f){
 NODE const int m=U*W*H; if(i>=N||!INSIDE(i))return; const int x=i%X,y=i/X%Y,z=i/P;
 const int lo=(x+1)/2+U*((y+1)/2+W*((z+1)/2)),dx=(x+1)&1,dy=((y+1)&1)*U,dz=((z+1)&1)*U*W; float a=0,b=0,d=0;
 for(int t=0;t<8;t++){ const int j=lo+((t&1)?dx:0)+((t&2)?dy:0)+((t&4)?dz:0); a+=c[j];b+=c[j+m];d+=c[j+2*m]; }
 if(!mb){f[i]+=.125f*a;f[i+N]+=.125f*b;f[i+2*N]+=.125f*d;}
 else{const int g=mb[i]; if(g&1)f[i]+=.125f*a; if(g&2)f[i+N]+=.125f*b; if(g&4)f[i+2*N]+=.125f*d;} }
extern "C" __global__ void dense(int n,int m,const int* __restrict__ idx,const float* __restrict__ B,const float* __restrict__ r,float* __restrict__ y){
 const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; float t=0; for(int j=0;j<n;j++)t+=B[i+(size_t)j*n]*r[idx[j]]; y[idx[i]]=t; }
// scalars: 0 rz, 1 zq, 2 pq, 3 beta, 4 alpha, 5 rr
extern "C" __global__ void fin_beta(int n,const double* part,double* s,int begin){ TOTAL(2) if(threadIdx.x==0){ s[0]=sh[0][0]; s[1]=sh[1][0]; s[3]=begin?0.:-s[1]/s[2]; } }
extern "C" __global__ void fin_alpha(int n,const double* part,double* s){ TOTAL(1) if(threadIdx.x==0){ s[2]=sh[0][0]; s[4]=s[0]>0 && s[2]>0 ? s[0]/s[2] : nan(""); } }
extern "C" __global__ void fin_rr(int n,const double* part,double* s){ TOTAL(1) if(threadIdx.x==0)s[5]=sh[0][0]; }
extern "C" __global__ void fin_all(int n,int M,const double* part,double* s){ // plain totals of up to 32 sums, one per thread
 if(threadIdx.x<M){ double t=0.; for(int j=0;j<n;j++)t+=part[j+threadIdx.x*n]; s[threadIdx.x]=t; } }
extern "C" __global__ void pupd(int n,const double* s,const float* __restrict__ z,float* __restrict__ p){ const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)p[i]=s[3]==0. ? z[i] : z[i]+(float)s[3]*p[i]; }
extern "C" __global__ void xr(int n,const double* s,const float* __restrict__ p,const float* __restrict__ q,double* __restrict__ x,float* __restrict__ r,double* part){
 const int i=blockIdx.x*blockDim.x+threadIdx.x; SUMS(1) const float a=(float)s[4]; float t=0; for(int k=0;k<3;k++){const int j=i+k*n; if(i<n){x[j]+=(double)(a*p[j]); const float g=r[j]-a*q[j]; r[j]=g; t+=g*g;}} loc[0]=t; REDUCE(1,part) }
// K-cycle: k[0] step of the first direction, k[1], k[2] weights of both
extern "C" __global__ void fin_k1(int n,const double* part,double* s,float* k){ TOTAL(2) if(threadIdx.x==0){ const double pq=sh[0][0],pr=sh[1][0]; s[8]=pq; s[9]=pr; k[0]=pq>0?(float)(pr/pq):1.f; } }
extern "C" __global__ void fin_k2(int n,const double* part,double* s,float* k){ TOTAL(3) if(threadIdx.x==0){ const double be=sh[0][0],ga=sh[1][0],a2=sh[2][0],pq=s[8],a1=pq>0?s[9]/pq:1.;
  const double rho=pq>0?be-ga*ga/pq:be; if(rho>1e-7*be){const double f=a2/rho; k[2]=(float)f; k[1]=(float)(a1-(pq>0?ga*f/pq:0.));}else{k[1]=(float)a1;k[2]=0.f;} } }
extern "C" __global__ void kres(int n,const float* k,const float* __restrict__ r,const float* __restrict__ q,float* __restrict__ y){ const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)y[i]=r[i]-k[0]*q[i]; }
extern "C" __global__ void kcomb(int n,const float* k,float* __restrict__ c,const float* __restrict__ d){ const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)c[i]=k[1]*c[i]+k[2]*d[i]; }
""")
    src.append(residual_source(ke))
    return "\n".join(src)


def residual_source(ke, *, double=False):
    """Return the true residual with both work sums, casting only after subtraction."""
    vector = "double" if double else "float"
    return (
        'extern "C" __global__ void true_resid(int X,int Y,int Z,const double* __restrict__ e,const u8* __restrict__ mb,const double* __restrict__ x,const double* __restrict__ b,' + vector + '* __restrict__ y,double* part){NODE SUMS(3) if(i<N){ if(!INSIDE(i)){y[i]=y[i+N]=y[i+2*N]=0.f;}else{\n#define G(k,t) (x[i+(t)+(k)*N]-x[i+(k)*N])\n'
        + fine_operator(ke, "double", centre=False)
        + "\n#undef G\n"
        + "".join(
            f"{{const double n=((mb[i]>>{k})&1)?b[i+{k}*N]-{z}:0.;y[i+{k}*N]=({vector})n;loc[0]+=n*n;loc[1]+=x[i+{k}*N]*n;loc[2]+=x[i+{k}*N]*b[i+{k}*N];}}"
            for k, z in enumerate("uvw")
        )
        + "}} REDUCE(3,part)}"
    )


SETUP = (
    HEAD
    + r"""
#define CORNER(x,y,z) (((x)^(y))+2*(y)+4*(z))
extern "C" __global__ void fine(int X,int Y,int Z,const double* __restrict__ m,double k,float* __restrict__ e,float* __restrict__ st){ NODE if(i>=N)return; e[i]=(float)m[i]; double t=0.;
 if(INSIDE(i))for(int c=0;c<8;c++)t+=m[i-(c&1)-((c>>1)&1)*X-(c>>2)*P]; st[i]=t>0.?(float)(k/t):0.f; }
// moments of a cell two levels up, from 64 moduli
extern "C" __global__ void mom2(int X,int Y,int Z,int A,int B,int C,int U,int W,int H,const double* __restrict__ m,const int* __restrict__ held,double* __restrict__ M){ // X.. padded fine grid, U.. cells of the level
 const int c=blockIdx.x*blockDim.x+threadIdx.x,n=U*W*H; if(c>=n)return; const int x=4*(c%U),y=4*(c/U%W),z=4*(c/(U*W)); double s[27]; for(int p=0;p<27;p++)s[p]=0.;
 for(int k=0;k<4&&z+k<Z-3;k++){ double b[9]; for(int p=0;p<9;p++)b[p]=0.; for(int j=0;j<4&&y+j<Y-3;j++){ double a0=0.,a1=0.,a2=0.; for(int i=0;i<4&&x+i<X-3;i++){ if(held[(x+i)/2+A*((y+j)/2+B*((z+k)/2))]>=0)continue; const double t=.5*i-.75,v=m[x+i+1+X*(y+j+1+Y*(z+k+1))]; a0+=v;a1+=t*v;a2+=t*t*v; }
   const double t=.5*j-.75; b[0]+=a0;b[1]+=a1;b[2]+=a2;b[3]+=t*a0;b[4]+=t*a1;b[5]+=t*a2;b[6]+=t*t*a0;b[7]+=t*t*a1;b[8]+=t*t*a2; }
  const double t=.5*k-.75; for(int p=0;p<9;p++){s[p]+=b[p];s[p+9]+=t*b[p];s[p+18]+=t*t*b[p];} }
 for(int p=0;p<27;p++)M[c+(size_t)p*n]=s[p]; }
// moments from those of the eight children
extern "C" __global__ void momk(int A,int B,int C,int U,int W,int H,const double* __restrict__ f,const int* __restrict__ held,double* __restrict__ M){
 const int c=blockIdx.x*blockDim.x+threadIdx.x,n=U*W*H,nf=A*B*C; if(c>=n)return; const int x=2*(c%U),y=2*(c/U%W),z=2*(c/(U*W)); double s[27]; for(int p=0;p<27;p++)s[p]=0.;
 for(int q=0;q<8;q++){ const int fx=x+(q&1),fy=y+((q>>1)&1),fz=z+(q>>2); if(fx>=A||fy>=B||fz>=C)continue; const int j=fx+A*(fy+B*fz); if(held[j]>=0)continue; double v[27]; for(int p=0;p<27;p++)v[p]=f[j+(size_t)p*nf];
  for(int d=0,h=1;d<3;d++,h*=3){ const double g=((q>>d)&1)?1.:-1.; for(int p=0;p<27;p++)if(p/h%3==0){ const double a=v[p],b=v[p+h],e=v[p+2*h]; v[p+h]=.5*(b+g*a); v[p+2*h]=.25*(e+2.*g*b+a); } }
  for(int p=0;p<27;p++)s[p]+=v[p]; }
 for(int p=0;p<27;p++)M[c+(size_t)p*n]=s[p]; }
// restrained cells: what the fixed components take away from the plain coarse element matrices
extern "C" __global__ void corr1(int n,const int* __restrict__ cell,const int* __restrict__ pat,const float* __restrict__ tab,const double* __restrict__ m,float* __restrict__ D){
 const int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n*576)return; const int s=t/576,k=t%576; double v=0.; for(int q=0;q<8;q++){const int c=cell[8*s+q]; if(c>=0)v+=m[c]*(double)tab[576*pat[8*s+q]+k];} D[t]=(float)v; }
extern "C" __global__ void corrk(int n,int nc,const int* __restrict__ own,const double* __restrict__ M,const float* __restrict__ Cp,const int* __restrict__ kid,const float* __restrict__ T8,const float* __restrict__ D,float* __restrict__ E){
 const int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n*576)return; const int s=t/576,r=t%576/24,c=t%24,a=r/3,i=r%3,b=c/3,j=c%3; double v=0.;
 for(int q=0;q<8;q++){const int g=kid[8*s+q]; if(g<0)continue; for(int k=0;k<8;k++){const float w=T8[64*q+8*k+a]; if(w==0.f)continue; for(int l=0;l<8;l++){const float h=T8[64*q+8*l+b]; if(h!=0.f)v+=(double)(w*h*D[576*g+24*(3*k+i)+3*l+j]);}}} for(int p=0;p<27;p++)v+=M[own[s]+(size_t)p*nc]*(double)Cp[576*p+t%576]; E[t]=(float)v; }
#ifdef NM
// value of element entry (row, col) in the cell c of the level
#if NM==8
#define LOAD(c,cx,cy,cz) for(int q=0;q<8;q++)mo[q]=m[2*(cx)+1+(q&1)+FX*(2*(cy)+1+((q>>1)&1)+FY*(2*(cz)+1+(q>>2)))];
#else
#define LOAD(c,cx,cy,cz) for(int q=0;q<27;q++)mo[q]=m[(c)+(size_t)q*n];
#endif
extern "C" __global__ void diag(int X,int Y,int Z,int FX,int FY,const double* __restrict__ m,const float* __restrict__ C,const int* __restrict__ slot,const float* __restrict__ D,float* __restrict__ s,float* __restrict__ dg){
 NODE if(i>=N)return; const int nx=X-3,ny=Y-3,nz=Z-3,n=nx*ny*nz,x=i%X-1,y=i/X%Y-1,z=i/P-1; double d[3]={0.,0.,0.};
 if(x>=0&&x<=nx&&y>=0&&y<=ny&&z>=0&&z<=nz)for(int p=0;p<8;p++){ const int px=p&1,py=(p>>1)&1,pz=p>>2,cx=x-px,cy=y-py,cz=z-pz; if(cx<0||cx>=nx||cy<0||cy>=ny||cz<0||cz>=nz)continue; const int c=cx+nx*(cy+ny*cz),a=CORNER(px,py,pz);
  double mo[NM]; LOAD(c,cx,cy,cz) for(int k=0;k<3;k++){ const int e=25*(3*a+k); double v=0.; if(slot[c]>=0)v=(double)D[576*slot[c]+e]; else for(int q=0;q<NM;q++)v+=mo[q]*(double)C[576*q+e]; d[k]+=v; } }
 for(int k=0;k<3;k++){ const bool ok=d[k]>1e-25; const double r=ok?sqrt(d[k]):0.; s[i+k*N]=ok?(float)(1./r):0.f; dg[i+k*N]=ok?(float)d[k]:0.f; } }
extern "C" __global__ void matrix(int X,int Y,int Z,int FX,int FY,const double* __restrict__ m,const float* __restrict__ C,const int* __restrict__ slot,const float* __restrict__ D,const float* __restrict__ s,OUT* __restrict__ A,float* __restrict__ st){
 const int t=blockIdx.x*blockDim.x+threadIdx.x,P=X*Y,N=P*Z; if(t>=3*N)return; const int i=t%N,r=t/N,nx=X-3,ny=Y-3,nz=Z-3,n=nx*ny*nz,x=i%X-1,y=i/X%Y-1,z=i/P-1; const float si=s[t]; const real own=si>0.f?(real)si*(real)si:0; real sum=0,row[3]={0,0,0}; bool held=false;
 real mo_[8][NM]; int sl[8]; const bool in=x>=0&&x<=nx&&y>=0&&y<=ny&&z>=0&&z<=nz;
 if(in)for(int p=0;p<8;p++){ const int cx=x-(p&1),cy=y-((p>>1)&1),cz=z-(p>>2); sl[p]=-2; if(cx<0||cx>=nx||cy<0||cy>=ny||cz<0||cz>=nz)continue; const int c=cx+nx*(cy+ny*cz); sl[p]=slot[c]; held|=sl[p]>=0; real* mo=mo_[p]; LOAD(c,cx,cy,cz) }
 for(int d=0;d<27;d++){ const int dx=d%3-1,dy=d/3%3-1,dz=d/9-1; real v[3]={0,0,0};
  if(in&&si>0.f)for(int p=0;p<8;p++){ const int px=p&1,py=(p>>1)&1,pz=p>>2,ux=px+dx,uy=py+dy,uz=pz+dz; if(sl[p]==-2||(unsigned)ux>1||(unsigned)uy>1||(unsigned)uz>1)continue; const int e=24*(3*CORNER(px,py,pz)+r)+3*CORNER(ux,uy,uz);
    for(int k=0;k<3;k++){ real w=0; if(sl[p]>=0)w=(real)D[576*sl[p]+e+k]; else for(int q=0;q<NM;q++)w+=mo_[p][q]*(real)C[576*q+e+k]; v[k]+=w; } }
  const int j=i+dx+dy*X+dz*P; for(int k=0;k<3;k++){ const real w=in&&si>0.f&&s[j+k*N]>0.f?v[k]:0; if(in){row[k]+=w; sum+=fabs(w)*(real)s[j+k*N];}
#if LAST
   A[i+(size_t)N*(9*d+3*r+k)]=w;
#else
   if(d!=13)STORE(A[i+(size_t)N*(9*d+3*r+k)],w*own);
#endif
  } }
#if !LAST
 for(int k=0;k<3;k++)STORE(A[i+(size_t)N*(117+3*r+k)],held?row[k]*own:0);
#endif
 st[t]=sum>0?(float)(0.998*si/sum):0.f; }
#endif
"""
)


def blocks(n):
    return ((int(n) + T - 1) // T,)


class Level:
    def __init__(self, n, number):
        self.n, self.number = tuple(int(v) for v in n), number
        self.X, self.Y, self.Z = (v + 3 for v in self.n)
        self.N = self.X * self.Y * self.Z
        self.dims = (i32(self.X), i32(self.Y), i32(self.Z))
        self.grid = blocks(self.N)
        self.cells = math.prod(self.n)

    def vectors(self, *names):
        for name in names:
            setattr(self, name, cp.zeros(3 * self.N, F4))


class _Rejected(ArithmeticError):
    """Only a numerical failure can request the standard solver."""


class _CheckedCG:
    """Capture one complete iteration and check every solve on the full system."""

    def __init__(self, tolerance):
        self.tol = tolerance
        self.allow_fallback = True
        self.retries = {}
        self.worst_residual = self.worst_work = 0.0
        self.accepted = self.calls = self.refinements = self.cg_iterations = 0
        self.use_graph = self.allow_graph_fallback = False
        self.graph_unavailable = None
        self.graphs = {}

    def _run(self, begin):
        if not self.use_graph:
            return self._step(begin)
        if begin not in self.graphs:
            self._step(begin)  # once by hand, so that every kernel is loaded
            cp.cuda.get_current_stream().synchronize()
            # The warm-up above has already applied this step. Capture
            # only future launches and keep all graph pointers stable.
            try:
                if not all(hasattr(cp.cuda.Stream, method) for method in ("begin_capture", "end_capture")):
                    raise GraphUnsupported("CuPy does not provide stream capture")
                with cp.cuda.Stream(non_blocking=True) as stream:
                    self.graphs[begin] = GraphCycle._capture(stream, lambda: self._step(begin))
            except (GraphUnsupported, cp.cuda.runtime.CUDARuntimeError) as exc:
                name = str(exc).partition(":")[0]
                if not isinstance(exc, GraphUnsupported) and name not in (
                    "cudaErrorNotSupported",
                    "cudaErrorStreamCaptureUnsupported",
                ):
                    raise
                if not self.allow_graph_fallback:
                    raise
                self.use_graph = False
                self.graph_unavailable = name
            return
        self.graphs[begin].launch(cp.cuda.get_current_stream())
        self.calls += 1

    def _iterate(self, stop2):
        for it in range(128):
            self._run(it == 0)
            self.iterations += 1
            self.cg_iterations += 1
            rr = float(self.s[5])
            if not math.isfinite(rr):
                raise _Rejected("nonfinite CG")
            if rr <= stop2:
                break

    def _refine(self, r0):
        u = self.u
        goal, self.iterations, self.outer = self.tol, 0, 0
        for self.outer in range(4):
            if self.outer:
                self.refinements += 1
            if r0 > 0.9 * goal or (self.outer and r0 > 0 and self.work > goal):
                # A warm start can pass the norm test but miss the work
                # test. In that case the next correction must reduce r0.
                stop = (0.9 * goal if r0 > 0.9 * goal else 0.1 * r0) * self.nb
                self._iterate(stop * stop)
            res = self._resid(u)
            if res <= goal and self.work <= goal:
                break
            if not math.isfinite(res) or res > 1 or (self.outer and res >= 0.99 * r0):
                raise _Rejected("stalled refinement")
            r0 = res
        else:
            raise _Rejected("refinement limit")
        return res

    def _accepted(self, residual):
        self.accepted += 1
        self.worst_residual = max(self.worst_residual, residual)
        self.worst_work = max(self.worst_work, self.work)

    def reject(self, reason):
        if not self.allow_fallback:
            raise RuntimeError(f"CUDA {self.name} rejected a solve ({reason}). Standard CUDA retry disabled.")
        self.retries[reason] = self.retries.get(reason, 0) + 1

    def summary(self):
        return dict(
            target=self.tol,
            fallback_allowed=self.allow_fallback,
            accepted=self.accepted,
            cg_iterations=self.cg_iterations,
            refinements=self.refinements,
            retries=dict(self.retries),
            max_residual=self.worst_residual,
            max_accepted_work_error=self.worst_work,
        )


class KCycle(_CheckedCG):
    """Drop-in for pytopo3d.core._matrix_free.H8 with solve(q, scale) -> energies, residual."""

    name = "K-cycle"

    def __init__(self, shape, nu, F, free, *, recycle=4):
        super().__init__(1e-5)
        if not HAS_CUPY:
            raise RuntimeError("CUDA K-cycle requires CuPy")
        self.problem = (shape, nu, F, free)
        self.fallback = None
        coarsest = 80
        ny, nx, nz = shape
        coarse = tuple((v + 1) // 2 for v in shape)
        if (
            max(
                3 * math.prod(v + 3 for v in shape),
                576 * math.prod(coarse),
                243 * math.prod(v + 3 for v in coarse),
            )
            >= 2**31
        ):
            raise ValueError("Grid exceeds matrix-free CUDA indexing limits")
        self.nx, self.ny, self.nz = nx, ny, nz
        self.ss = (nz + 3, ny + 3, nx + 3)
        self.sl = np.s_[:, 1 : nz + 2, 1 : ny + 2, 1 : nx + 2]
        self.cells = np.s_[1 : nz + 1, 1 : ny + 1, 1 : nx + 1]
        self.KE = KE = lk_H8(nu)
        self.recycle = recycle
        self.deep = 2 if math.prod(shape) < 1_000_000 else 99
        self.fine = f = Level((nx, ny, nz), 0)
        self.N = f.N
        src = solver_source(KE)
        mod = cp.RawModule(code=src)
        self.k = {
            name: mod.get_function(name)
            for tag in "01"
            for name in (f"first{tag}", f"resid{tag}", f"sweep{tag}", f"lastsweep{tag}", f"mul{tag}")
        }
        self.k.update(
            {
                name: mod.get_function(name)
                for name in (
                    "down",
                    "up",
                    "dense",
                    "fin_beta",
                    "fin_alpha",
                    "fin_rr",
                    "fin_all",
                    "pupd",
                    "xr",
                    "fin_k1",
                    "fin_k2",
                    "kres",
                    "kcomb",
                    "true_resid",
                )
            }
        )
        base = cp.RawModule(code=SETUP)
        self.k.update({name: base.get_function(name) for name in ("fine", "mom2", "momk", "corr1", "corrk")})
        self.asm = {}
        for nm, last in ((8, 0), (27, 0), (8, 1), (27, 1)):
            head = f"#define NM {nm}\n#define LAST {last}\n" + (
                "typedef double real;\ntypedef double OUT;\n#define STORE(a,v) a=v\n"
                if last
                else "typedef float real;\ntypedef unsigned short OUT;\n#define STORE(a,v) *(__half*)&(a)=__float2half(v)\n"
            )
            m = cp.RawModule(code=head + SETUP)
            self.asm[nm, last] = m.get_function("diag"), m.get_function("matrix")

        self.mat = cp.zeros(self.ss)
        self.b = cp.zeros((3,) + self.ss)
        bits = np.zeros(self.ss, np.uint8)
        free = np.asarray(free, bool)
        bits[self.sl[1:]] = free[0] + 2 * free[1] + 4 * free[2]
        self.mb = cp.asarray(bits.ravel())
        self.b[self.sl] = cp.asarray(F * free)
        self.b = self.b.ravel()
        self.nb = float(cp.linalg.norm(self.b))
        self.e, self.st = cp.zeros(self.N, F4), cp.zeros(self.N, F4)
        self.omega = 1 / (1.01 * np.linalg.eigvalsh(KE / KE[0, 0])[-1]) / KE[0, 0]
        f.args = (*f.dims, self.e, self.st, self.mb)
        f.vectors("r", "z", "t", "p", "q")
        self.u = cp.zeros(3 * self.N)
        self.part = cp.zeros(16 * max(self.grid_of(self.N), 64))
        self.s, self.kk = cp.zeros(16), []
        self._hierarchy(free, coarsest)
        self.previous = None
        self.U = [cp.zeros(3 * self.N, F4) for _ in range(recycle)] if recycle else []
        self.W = [cp.zeros(3 * self.N, F4) for _ in range(recycle)] if recycle else []
        self.kept = 0
        self.big = cp.zeros((recycle + 1) * (recycle + 2) * self.grid_of(self.N)) if recycle else None
        if recycle:
            mod = cp.RawModule(code=HEAD + self._gram_source(recycle))
            self.gram, self.combine, self.remember = (
                mod.get_function(v) for v in ("gram", "combine", "remember")
            )
        self.iterations = self.solves = self.fp64 = 0
        for level in self.levels:
            level.w = cp.zeros(3 * level.N, F4)
            level.ks = cp.zeros(16)
        self.devK = cp.asarray(np.ascontiguousarray(self.KE))
        self.ekern = energy_kernel()

    @staticmethod
    def grid_of(n):
        return (int(n) + T - 1) // T

    def _hierarchy(self, free, coarsest):
        KE, f = self.KE, self.fine
        self.levels = [f]
        n = f.n
        while True:
            n = tuple((v + 1) // 2 for v in n)
            self.levels.append(Level(n, len(self.levels)))
            if math.prod(v + 1 for v in n) <= coarsest or max(n) == 1:
                break
        # restrained fine cells and their parents
        nz, ny, nx = self.nz, self.ny, self.nx
        flags = np.stack(
            [
                free[(k, *(slice(v[2 - a], None if v[2 - a] else -1) for a in range(3)))]
                for v in V
                for k in range(3)
            ],
            axis=-1,
        )
        z, y, x = np.nonzero(~flags.all(axis=-1))
        mask = flags[z, y, x]
        code = np.packbits(mask, axis=1) @ np.array([1, 256, 65536])
        where = (x % 2) + 2 * (y % 2) + 4 * (z % 2)  # child number with x fastest
        uniq, first, pat = np.unique(code * 8 + where, return_index=True, return_inverse=True)
        table = np.empty((len(uniq), 576), np.float32)
        half = [lift(((q & 1) - 0.5, ((q >> 1) & 1) - 0.5, (q >> 2) - 0.5), 0.5) for q in range(8)]
        for a, j in enumerate(first):
            t = half[where[j]]
            m = t * mask[j][:, None]
            table[a] = (m.T @ KE @ m).ravel()
        plain = len(table)  # rows after these: children without a restraint
        self.table = cp.asarray(
            np.concatenate([table, np.stack([(t.T @ KE @ t).ravel() for t in half]).astype(np.float32)])
        )
        cell = (x + 1) + (nx + 3) * ((y + 1) + (ny + 3) * (z + 1))
        spot = (x // 2, y // 2, z // 2)
        self.t8 = cp.asarray(
            np.stack([corners(((q & 1) - 0.5, ((q >> 1) & 1) - 0.5, (q >> 2) - 0.5), 0.5) for q in range(8)])
            .astype(np.float32)
            .ravel()
        )
        child, kind, kid = where, pat.ravel(), cell
        for lv in self.levels[1:]:
            lv.vectors("r", "z", "t", "s", "dg", "step", "q", "c", "r2")
            lv.k = cp.zeros(4, F4)
            a, b, c = lv.n
            flat = spot[0] + a * (spot[1] + b * spot[2])
            cells, back = np.unique(flat, return_inverse=True)
            slot = np.full(lv.cells, -1, np.int32)
            slot[cells] = np.arange(len(cells))
            lv.slot, lv.slots, lv.own = cp.asarray(slot), len(cells), cp.asarray(cells.astype(np.int32))
            index = np.full((max(len(cells), 1), 8), -1, np.int32)
            index[back.ravel(), child] = kid
            lv.kid = cp.asarray(index)
            if lv.number == 1:
                kinds = np.zeros_like(index)
                kinds[back.ravel(), child] = kind
                for q in range(8):  # the other children of a restrained cell, if they are on the grid
                    ox, oy, oz = (
                        2 * (cells % a) + (q & 1),
                        2 * (cells // a % b) + ((q >> 1) & 1),
                        2 * (cells // (a * b)) + (q >> 2),
                    )
                    other = (index[: len(cells), q] < 0) & (ox < nx) & (oy < ny) & (oz < nz)
                    index[: len(cells), q][other] = ((ox + 1) + (nx + 3) * ((oy + 1) + (ny + 3) * (oz + 1)))[
                        other
                    ]
                    kinds[: len(cells), q][other] = plain + q
                lv.kid, lv.pat = cp.asarray(index), cp.asarray(kinds)
            lv.D = cp.zeros((max(len(cells), 1), 576), F4)
            cx, cy, cz = cells % a, cells // a % b, cells // (a * b)
            child, kid, spot = (
                (cx % 2) + 2 * (cy % 2) + 4 * (cz % 2),
                np.arange(len(cells), dtype=np.int32),
                (cx // 2, cy // 2, cz // 2),
            )
            lv.last = lv is self.levels[-1]
            if lv.number == 1:
                t = np.stack([half[q].T @ KE @ half[q] for q in range(8)])
            else:
                t = moment_tables(KE, lv.number)
                lv.M = cp.zeros(27 * lv.cells)
            lv.C = cp.asarray(t.reshape(len(t), 576).astype(np.float32))
            lv.A = cp.zeros(243 * lv.N, F8 if lv.last else cp.uint16)
            lv.args = (*lv.dims, lv.A, lv.dg, lv.step, self.mb)
        lv = self.levels[-1]
        # positions of the coarsest matrix in the stencil
        X, Y, Z = lv.X, lv.Y, lv.Z
        node = np.arange(lv.N).reshape(Z, Y, X)[1:-1, 1:-1, 1:-1].ravel()
        inside = np.zeros(lv.N, bool)
        inside[node] = True
        self.dofs = (node[None, :] + lv.N * np.arange(3)[:, None]).ravel()
        number = np.full(3 * lv.N, -1)
        number[self.dofs] = np.arange(self.dofs.size)
        rows, cols, place = [], [], []
        for d in range(27):
            j = node + (d % 3 - 1) + X * (d // 3 % 3 - 1) + X * Y * (d // 9 - 1)
            ok = inside[j]
            for r in range(3):
                for k in range(3):
                    rows.append(number[node[ok] + lv.N * r])
                    cols.append(number[j[ok] + lv.N * k])
                    place.append(node[ok] + lv.N * (9 * d + 3 * r + k))
        self.rows, self.cols, self.place = map(np.concatenate, (rows, cols, place))
        self.idx = cp.asarray(self.dofs.astype(np.int32))
        a, b, c = lv.n
        ijk = np.indices((c, b, a)).reshape(3, -1)[::-1].T  # cells with x fastest
        at = (ijk[:, None, :] + V[None] + 1) @ np.array([1, X, X * Y])
        dof = number[(at[:, :, None] + lv.N * np.arange(3)).reshape(len(ijk), 24)]
        self.spread = (dof[:, :, None] * self.dofs.size + dof[:, None, :]).ravel()
        self.C64 = moment_tables(KE, lv.number).reshape(27, 576) if lv.number > 1 else None
        self.own = cp.asnumpy(lv.own)
        self.B = cp.zeros((self.dofs.size, self.dofs.size), F4)

    def _gram_source(self, m):
        """U_i . W_j for i <= j and U_i . r in one pass."""
        args = "".join(f"const float* __restrict__ u{i},const float* __restrict__ w{i}," for i in range(m))
        body, k = "", 0
        for i in range(m):
            for j in range(i, m):
                body += f"loc[{k}]+=(double)(u{i}[j]*w{j}[j]);" if i < m else ""
                k += 1
        for i in range(m):
            body += f"loc[{k}]+=(double)(u{i}[j]*r[j]);"
            k += 1
        self.sums = k
        upd = "".join(f"u[j]+=c[{i}]*(double)u{i}[j];g-=(float)c[{i}]*w{i}[j];" for i in range(m))
        self.combine_source = f'extern "C" __global__ void combine(int n,{args}const double* __restrict__ c,double* __restrict__ u,float* __restrict__ r,double* part){{const int i=blockIdx.x*blockDim.x+threadIdx.x; SUMS(1) if(i<n)for(int k=0;k<3;k++){{const int j=i+k*n;float g=r[j];{upd}r[j]=g;loc[0]+=(double)(g*g);}} REDUCE(1,part)}}\n'
        self.combine_source += 'extern "C" __global__ void remember(int n,const double* __restrict__ u,double* __restrict__ old,float* __restrict__ a,float* __restrict__ b,int first){const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){const double v=u[i]; a[i]=(float)v; if(!first)b[i]=(float)(v-old[i]); old[i]=v;}}\n'
        return (
            self.combine_source
            + f'extern "C" __global__ void gram(int n,{args}const float* __restrict__ r,double* part){{const int i=blockIdx.x*blockDim.x+threadIdx.x; SUMS({k}) if(i<n)for(int c=0;c<3;c++){{const int j=i+c*n;{body}}} REDUCE({k},part)}}'
        )

    # ---------------------------------------------------------------- setup
    def set(self, q):
        self.mat[self.cells] = q.transpose(2, 0, 1)
        k, f = self.k, self.fine
        k["fine"](f.grid, (T,), (*f.dims, self.mat, np.float64(self.omega), self.e, self.st))
        for lv in self.levels[1:]:
            size = tuple(i32(v) for v in lv.n)
            if lv.number == 1:
                source, extra = self.mat, (f.dims[0], f.dims[1])
                if lv.slots:
                    k["corr1"](
                        blocks(576 * lv.slots),
                        (T,),
                        (i32(lv.slots), lv.kid, lv.pat, self.table, self.mat, lv.D),
                    )
            else:
                if lv.number == 2:
                    k["mom2"](
                        blocks(lv.cells),
                        (T,),
                        (
                            *f.dims,
                            *(i32(v) for v in self.levels[1].n),
                            *size,
                            self.mat,
                            self.levels[1].slot,
                            lv.M,
                        ),
                    )
                else:
                    up = self.levels[lv.number - 1]
                    k["momk"](blocks(lv.cells), (T,), (*(i32(v) for v in up.n), *size, up.M, up.slot, lv.M))
                source, extra = lv.M, (i32(0), i32(0))
                if lv.slots:
                    k["corrk"](
                        blocks(576 * lv.slots),
                        (T,),
                        (
                            i32(lv.slots),
                            i32(lv.cells),
                            lv.own,
                            lv.M,
                            lv.C,
                            lv.kid,
                            self.t8,
                            self.levels[lv.number - 1].D,
                            lv.D,
                        ),
                    )
            if lv.last and lv.number > 1:
                break
            diag, matrix = self.asm[8 if lv.number == 1 else 27, int(lv.last)]
            diag(lv.grid, (T,), (*lv.dims, *extra, source, lv.C, lv.slot, lv.D, lv.s, lv.dg))
            matrix(
                blocks(3 * lv.N), (T,), (*lv.dims, *extra, source, lv.C, lv.slot, lv.D, lv.s, lv.A, lv.step)
            )
        n = self.dofs.size
        if lv.number > 1:
            blocks_ = cp.asnumpy(lv.M).reshape(27, -1).T @ self.C64
            if lv.slots:
                blocks_[self.own] = cp.asnumpy(lv.D[: lv.slots])
            K = np.bincount(self.spread, blocks_.ravel(), n * n).reshape(n, n)
        else:
            K = np.zeros((n, n))
            K[self.rows, self.cols] = cp.asnumpy(lv.A)[self.place]
        K = 0.5 * (K + K.T)
        d = np.diag(K).copy()
        w = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0)
        K *= w[:, None] * w
        K[np.diag_indices(n)] = 1 + 1e-7
        L, bad = dpotrf(K, lower=1)
        if bad:
            raise _Rejected("coarse factorization")
        inv, bad = dpotri(L, lower=1)
        if bad:
            raise _Rejected("coarse inverse")
        inv = np.tril(inv) + np.tril(inv, -1).T
        self.B[...] = cp.asarray((inv * (w[:, None] * w)).astype(np.float32))

    # ---------------------------------------------------------------- cycle
    def _cycle(self, l, r, out, dots=None):
        """out = M r on level l. Every buffer is fixed, so that the launches can be recorded."""
        k, lv, ch = self.k, self.levels[l], self.levels[l + 1] if l + 1 < len(self.levels) else None
        g, tag = lv.grid, "0" if l == 0 else "1"
        if ch is None:
            k["dense"](
                blocks(self.dofs.size), (T,), (i32(self.dofs.size), i32(lv.N), self.idx, self.B, r, out)
            )
            return
        k["first" + tag](g, (T,), (*lv.args, r, lv.t))
        k["resid" + tag](g, (T,), (*lv.args, lv.t, r, out))
        k["down"](ch.grid, (T,), (*lv.dims, *ch.dims, out, ch.r))
        if l == 0 or ch is self.levels[-1] or l > self.deep:
            self._cycle(l + 1, ch.r, ch.c)
        else:  # two steps of flexible CG on the coarse problem
            n = i32(3 * ch.N)
            self._cycle(l + 1, ch.r, ch.c)
            k["mul1"](ch.grid, (T,), (*ch.args, ch.c, ch.q, ch.r, ch.r, self.part))
            k["fin_k1"]((1,), (T,), (i32(ch.grid[0]), self.part, ch.ks, ch.k))
            k["kres"](blocks(3 * ch.N), (T,), (n, ch.k, ch.r, ch.q, ch.r2))
            self._cycle(l + 1, ch.r2, ch.z)
            k["mul1"](ch.grid, (T,), (*ch.args, ch.z, ch.t, ch.q, ch.r2, self.part))
            k["fin_k2"]((1,), (T,), (i32(ch.grid[0]), self.part, ch.ks, ch.k))
            k["kcomb"](blocks(3 * ch.N), (T,), (n, ch.k, ch.c, ch.z))
        k["up"](g, (T,), (*lv.dims, *ch.dims, ch.c, self.mb if l == 0 else self.null, lv.t))
        k["sweep" + tag](g, (T,), (*lv.args, lv.t, r, lv.w, f32(4)))
        if dots is None:
            k["sweep" + tag](g, (T,), (*lv.args, lv.w, r, out, f32(1)))
        else:
            k["lastsweep" + tag](g, (T,), (*lv.args, lv.w, r, dots, out, self.part))

    null = np.uint64(0)

    def _step(self, begin):
        k, f = self.k, self.fine
        blk, n = i32(f.grid[0]), i32(f.N)
        self._cycle(0, f.r, f.z, f.q)
        k["fin_beta"]((1,), (T,), (blk, self.part, self.s, i32(begin)))
        k["pupd"](blocks(3 * f.N), (T,), (i32(3 * f.N), self.s, f.z, f.p))
        k["mul0"](f.grid, (T,), (*f.args, f.p, f.q, f.p, f.p, self.part))
        k["fin_alpha"]((1,), (T,), (blk, self.part, self.s))
        k["xr"](f.grid, (T,), (n, self.s, f.p, f.q, self.u, f.r, self.part))
        k["fin_rr"]((1,), (T,), (blk, self.part, self.s))

    def _resid(self, u):
        f = self.fine
        self.k["true_resid"](f.grid, (T,), (*f.dims, self.mat, self.mb, u, self.b, f.r, self.part))
        self.fp64 += 1
        norm2, error, work = cp.asnumpy(self.part[: 3 * f.grid[0]].reshape(3, -1).sum(axis=1))
        self.work = float(abs(error) / work) if work > 0 and math.isfinite(work) else math.inf
        return math.sqrt(norm2) / self.nb

    def _start(self):
        """Best combination of the last displacements for the new moduli, in the energy norm."""
        f, k, u = self.fine, self.k, self.u
        if self.previous is None:
            f.r[:] = self.b
            u.fill(0)
            return 1.0
        res = self._resid(u)  # u still holds the last displacement
        m = self.kept
        if not m:
            return res
        cp.subtract(self.b, f.r, out=self.W[0], casting="unsafe")
        for i in range(1, m):
            k["mul0"](f.grid, (T,), (*f.args, self.U[i], self.W[i], self.U[i], self.U[i], self.part))
        self.gram(f.grid, (T,), (i32(f.N), *(v for p in zip(self.U, self.W) for v in p), f.r, self.big))
        sums = cp.asnumpy(self.big[: self.sums * f.grid[0]].reshape(self.sums, -1).sum(axis=1))
        G, at = np.zeros((self.recycle,) * 2), np.triu_indices(self.recycle)
        G[at] = sums[: len(at[0])]
        G = (G + np.triu(G, 1).T)[:m, :m]
        g = sums[len(at[0]) :][:m]
        d = 1 / np.sqrt(np.maximum(np.diag(G), 1e-300))
        w, v = np.linalg.eigh(d[:, None] * G * d)
        keep = w > 1e-5 * w[-1]
        c = d * (v[:, keep] @ ((v[:, keep].T @ (d * g)) / w[keep]))
        self.combine(
            f.grid,
            (T,),
            (
                i32(f.N),
                *(v for p in zip(self.U, self.W) for v in p),
                cp.asarray(np.r_[c, np.zeros(self.recycle - m)]),
                u,
                f.r,
                self.part,
            ),
        )
        return math.sqrt(float(self.part[: f.grid[0]].sum())) / self.nb

    def _solve(self):
        f, u = self.fine, self.u
        res = self._refine(self._start())
        first = self.previous is None
        if first:
            self.previous = cp.empty_like(u)
        if self.recycle:  # newest change first, the field itself stays in slot 0
            if not first:
                self.U[1:] = [self.U[-1]] + self.U[1:-1]
            self.kept = 1 if first else min(self.kept + 1, self.recycle)
            self.remember(
                blocks(3 * f.N),
                (T,),
                (i32(3 * f.N), u, self.previous, self.U[0], self.U[-1] if first else self.U[1], i32(first)),
            )
        else:
            self.previous[:] = u
        self.solves += 1
        return self.previous, res

    def reject(self, reason):
        # The first matrix product still reads these vectors with zero
        # coefficients. A stale NaN would poison the next right-hand side.
        self.fine.p.fill(0)
        self.fine.q.fill(0)
        self.kept = 0
        for field in (*self.U, *self.W):
            field.fill(0)
        # A caller catching a strict rejection may reuse this evaluator.
        # Restart from the last accepted displacement in that case.
        if self.previous is not None:
            self.u[:] = self.previous
        super().reject(reason)

    def solve(self, q, displacement_scale):
        try:
            self.set(q)
            u, residual = self._solve()
        except (_Rejected, np.linalg.LinAlgError) as exc:
            # A rejected vector must never enter a subsequent warm start.
            reason = str(exc) if isinstance(exc, _Rejected) else "recycling basis"
            self.reject(reason)
            if self.fallback is None:
                self.fallback = H8(*self.problem)
            self.fallback.previous = None
            energy, residual = self.fallback.solve(q, displacement_scale)
            self.previous = self.fallback.previous.copy()
            self.u[:] = self.previous
            self.worst_residual = max(self.worst_residual, residual)
            return energy, residual
        self._accepted(residual)
        if displacement_scale != 1:
            u = u * displacement_scale
        energy = cp.empty((self.nz, self.ny, self.nx))
        self.ekern(
            blocks(energy.size),
            (T,),
            (
                i32(self.nx + 3),
                i32(self.ny + 3),
                i32(self.nx),
                i32(self.ny),
                i32(self.nz),
                u,
                self.devK,
                energy,
            ),
        )
        return energy.transpose(1, 2, 0), residual


def energy_kernel():
    code = (
        HEAD
        + 'extern "C" __global__ void energy(int X,int Y,int nx,int ny,int nz,const double* __restrict__ x,const double* __restrict__ K,double* __restrict__ y){const int t=blockIdx.x*blockDim.x+threadIdx.x,P=X*Y,N=P*(nz+3); if(t>=nx*ny*nz)return; const int i=t%nx+1+(1+t/nx%ny)*X+(1+t/(nx*ny))*P; double s[24];'
    )
    for k, v in enumerate(V):
        for j in range(3):
            code += f"s[{3 * k + j}]=x[i+({v[0]})+({v[1]})*X+({v[2]})*P+{j}*N];"
    # Remove the six rigid modes exactly as in _matrix_free.stencil.
    code += "const double rx=s[11]-s[2],ry=s[2]-s[5],rz=s[4]-s[1];"
    for k in range(7, -1, -1):
        x, y, z = V[k]
        for j, rotation in enumerate((f"ry*{z}-rz*{y}", f"rz*{x}-rx*{z}", f"rx*{y}-ry*{x}")):
            code += f"s[{3 * k + j}]=(s[{3 * k + j}]-s[{j}])-({rotation});"
    code += "double z=0.;\n#pragma unroll 4\nfor(int j=0;j<24;j++){double q=0.;\n#pragma unroll\nfor(int k=0;k<24;k++)q+=s[k]*K[j*24+k];z+=q*s[j];}y[t]=z;}"
    return cp.RawKernel(code, "energy")
