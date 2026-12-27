import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter
G=30; NN=G*G; T=30; THETA=0.20; STEP=0.005; J=40
def build_world(seed=0):
    rng=np.random.default_rng(seed)
    # susceptibility field w_e (lowlands flood more), smooth
    w=gaussian_filter(rng.normal(size=(G,G)),4); w=(w-w.min())/(w.max()-w.min()); w=0.05+1.0*w**2
    off=0.04+0.03*rng.random((G,G))
    u=gaussian_filter(rng.normal(size=(G,G)),6); u=1+0.5*u/np.abs(u).max()   # spatial loading of storm bias
    idx=lambda x,y:x*G+y
    src=[];dst=[]
    for x in range(G):
        for y in range(G):
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                a,b=x+dx,y+dy
                if 0<=a<G and 0<=b<G: src.append(idx(x,y)); dst.append(idx(a,b))
    return dict(w=w.ravel(),off=off.ravel(),u=u.ravel(),src=np.array(src),dst=np.array(dst),rng_seed=seed)
def simulate_event(world,rng):
    S=0.30*rng.lognormal(0,0.7)
    t=np.arange(T); h=np.exp(-0.5*((t-15)/3.0)**2)
    base=np.outer(h,world['w'])*S
    d0=np.maximum(0,base-world['off'][None,:])
    # surge pulses: localized, short, NOT visible to forecasts ahead of time
    X,Y=np.meshgrid(np.arange(G),np.arange(G),indexing='ij'); X=X.ravel();Y=Y.ravel()
    P=np.zeros((T,NN))
    for _ in range(rng.poisson(5)):
        tp=rng.uniform(8,24); A=0.55*rng.lognormal(0,0.5); c=rng.integers(0,NN); sg=rng.uniform(4,8)
        space=np.exp(-0.5*((X-X[c])**2+(Y-Y[c])**2)/sg**2)
        P+=A*np.exp(-0.5*((t-tp)/1.8)**2)[:,None]*space[None,:]
    d=np.maximum(0,d0+P)
    rho=0.92; sb=1.0
    B=np.zeros(T); B[0]=rng.normal(0,sb)
    for i in range(1,T): B[i]=rho*B[i-1]+np.sqrt(1-rho**2)*rng.normal(0,sb)
    As=np.zeros((T,NN))
    A0=gaussian_filter(rng.normal(size=(G,G)),3).ravel(); As[0]=A0/A0.std()*0.5
    for i in range(1,T):
        n=gaussian_filter(rng.normal(size=(G,G)),3).ravel(); n=n/n.std()*0.5
        As[i]=rho*As[i-1]+np.sqrt(1-rho**2)*n
    eps={}
    for k in (1,2):
        scale=(0.03+0.30*d0)*(1+0.35*(k-1))
        struct=scale*(B[:,None]*world['u'][None,:]+As)
        Pl=np.zeros_like(P); Pl[k:]=P[:-k]
        eps[k]=np.where(d0>0,struct,0.0)+(P-Pl)      # forecast misses the surge's growth since issue time
    return d,eps
class Router:
    def __init__(self,world):
        self.src=world['src'];self.dst=world['dst']
        self.w=np.full(len(self.src),50.0)
    def route(self,o,dd,feas):
        if not(feas[o] and feas[dd]): return None
        m=feas[self.src]&feas[self.dst]
        A=sp.csr_matrix((self.w[m],(self.src[m],self.dst[m])),shape=(NN,NN))
        dist,pred=dijkstra(A,directed=True,indices=o,return_predecessors=True)
        if not np.isfinite(dist[dd]): return None
        p=[dd]
        while p[-1]!=o: p.append(pred[p[-1]])
        return p[::-1]
def crosses(route,d_t0,d_t1):
    n=len(route); frac=(np.arange(n)*60.0/3600.0)
    depth=d_t0[route]+(d_t1[route]-d_t0[route])*frac
    return bool((depth>=THETA).any())
def ladder(router,o,dd,r,world):
    """routes at settings j=0..J using exact pruned routing + breakpoint reuse. returns dict j->route (None=refuse)"""
    out=[None]*(J+1); j=0
    while j<=J:
        feas=(r+j*STEP)<THETA
        rt=router.route(o,dd,feas)
        if rt is None: break
        rr=r[rt]
        jb=int(np.min(np.ceil((THETA-rr)/STEP-1e-12)))  # first j at which some segment pruned
        jb=max(jb,j+1)
        for k in range(j,min(jb,J+1)): out[k]=rt
        j=jb
    return out

JNEG=20; JT=60            # extended margin index j in 0..60 ; margin = (j-JNEG)*STEP
def ladder_ext(router,o,dd,r,world):
    out=[None]*(JT+1); j=0
    while j<=JT:
        feas=(r+(j-JNEG)*STEP)<THETA
        rt=router.route(o,dd,feas)
        if rt is None: break
        rr=r[rt]
        jb=int(np.min(np.ceil((THETA-rr)/STEP-1e-12)))+JNEG
        jb=max(jb,j+1)
        for k in range(j,min(jb,JT+1)): out[k]=rt
        j=jb
    return out
