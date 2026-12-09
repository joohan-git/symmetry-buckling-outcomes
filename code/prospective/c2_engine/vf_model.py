"""Verifier model: same beam energy and atlas frame as the engine under test,
own evaluation wrapper (optional endpoint-order symmetrization), own symmetry
operators, own sector/Bloch/acoustic diagnostics."""
from vf_env import *
import itertools,time
from nonlinear_frame import NonlinearFrame,volume_terms
from nonlinear_beam import batch_energy,element_maps,quadrature
from inc_common import build
import computations.inclusions.soft_frame as SF
from computations.common.acoustic_atlas import volume_hessian
from scipy.spatial import cKDTree

PERM=np.zeros((12,12));PERM[:6,6:]=np.eye(6);PERM[6:,:6]=np.eye(6)

class Frame(NonlinearFrame):
    def __init__(self,name,div=4,mode='sym'):
        self.name=name;self.mode=mode;self.graph=graph(name);self.hyd=hydrate(self.graph)
        SF.graph_data=lambda n:self.hyd
        self.f,self.info=build(name,1,.34,div=div,uniform=.02);f=self.f
        self.maps=element_maps(f.delta)
        self.maps_rev=np.einsum('eij,jk->eik',element_maps(-f.delta),PERM)
        self.length=la.norm(f.delta,axis=1);self.EA=f.areas;self.EI=self.EA**2/(4*np.pi);self.quad=quadrature(6)
        self.n=len(f.free)+6
        self.K0=sp.bmat([[f.Kf,f.BK],[f.BK.T,f.MK]],format='csr');self.K0dense=self.K0.toarray()
        self.cf=la.cho_factor(f.Ctotal);self.dense=True;self.calls=0
        BH=f.cross(f.He);MH=np.einsum('aei,eij,bej->ab',f.affine,f.He,f.affine)-f.p0*f.volume*(f.S.T@volume_hessian(3)@f.S)
        self.Hlin=sp.bmat([[f.Hf,BH],[BH.T,MH]],format='csr').toarray()/f.p0
        self.Hlin=(self.Hlin+self.Hlin.T)/2
        self.bref={};self.C0=None
    # ---- energy
    def element(self,u):
        q=np.einsum('eij,ej->ei',self.maps,u)
        en,ef,ke=batch_energy(q,self.length,self.EA,self.EI,self.maps,*self.quad)
        if self.mode=='raw':return en,ef,ke
        q2=np.einsum('eij,ej->ei',self.maps_rev,u)
        en2,ef2,ke2=batch_energy(q2,self.length,self.EA,self.EI,self.maps_rev,*self.quad)
        if self.mode=='rev':return en2,ef2,ke2
        return (en+en2)/2,(ef+ef2)/2,(ke+ke2)/2
    def evaluate(self,x,p):
        f=self.f;u=self.element_displacements(x)
        en,ef,ke=self.element(u)
        node=f.scatter(ef)[f.free];cell=np.einsum('aei,ei->a',f.affine,ef)
        vol,vg,vh,F=volume_terms(x[-6:],f.basis,f.volume)
        r=np.r_[node,cell+p*vg]
        A=f.assemble(ke)[f.free,:][:,f.free].toarray();B=f.cross(ke)
        C=np.einsum('aei,eij,bej->ab',f.affine,ke,f.affine,optimize=True)+p*vh
        K=np.block([[A,B],[B.T,C]]);K=(K+K.T)/2
        self.calls+=1
        return float(en.sum()+p*(vol-f.volume)),r,K,dict(ef=ef,ke=ke,F=F,volume=vol,u=u)
    def fp(self,x):
        _,vg,_,_=volume_terms(x[-6:],self.f.basis,self.f.volume)
        return np.r_[np.zeros(self.n-6),vg]
    def linear(self,count=8):
        w,V=la.eigh(self.Hlin,self.K0dense,subset_by_index=[self.n-count,self.n-1]);ix=np.argsort(w)[::-1]
        return 1/w[ix],V[:,ix]
    def linear_bloch(self,k,count=2):
        f=self.f;A=f.assemble(f.Ke,k).toarray();B=f.assemble(f.He,k).toarray()/f.p0
        w=la.eigvalsh(B,A,subset_by_index=[len(A)-count,len(A)-1])
        return 1/w[::-1]
    # ---- symmetry
    def operators(self):
        """Sparse matrices G_g acting on the reduced vector (free nodal dofs + 6 strain)."""
        f=self.f;coords=f.posfrac%1;coords[coords>1-1e-9]=0;tree=cKDTree(coords,boxsize=1.);nn=len(coords)
        Ai=la.inv(f.A);Sb=f.basis.reshape(6,9)  # e_a = sum basis_a . E ; basis orthonormal?
        G6=la.pinv(Sb.T)  # maps vec(E) -> coefficients
        ops=[]
        for op in self.hyd['sg'].operations():
            R=np.array(op.rot,float)/op.DEN;t=np.array(op.tran,float)/op.DEN
            Q=f.A.T@R@Ai.T   # cartesian rotation: x' = Q x  (rows of A are lattice vectors)
            assert np.allclose(Q@Q.T,np.eye(3),atol=1e-8),'non-orthogonal op'
            img=(coords@R.T+t)%1;img[img>1-1e-9]=0
            dist,ix=tree.query(img);assert dist.max()<1e-6 and len(set(ix))==nn
            B6=np.zeros((6,6));B6[:3,:3]=Q;B6[3:,3:]=np.linalg.det(Q)*Q
            rows=(6*ix[:,None,None]+np.arange(6)[None,:,None]+np.zeros((1,1,6),int)).ravel()
            cols=(6*np.arange(nn)[:,None,None]+np.zeros((1,6,1),int)+np.arange(6)[None,None,:]).ravel()
            Gf=sp.coo_matrix((np.tile(B6.ravel(),nn),(rows,cols)),shape=(6*nn,6*nn)).tocsr()
            # gauge: subtract translation of node 0
            T=sp.identity(6*nn,format='lil')
            for c in range(3):
                T[np.arange(nn)*6+c,c]=T[np.arange(nn)*6+c,c].toarray()-1 if False else -1
                T[c,c]=0
            for c in range(3):
                for m in range(1,nn):T[6*m+c,6*m+c]=1
            Gn=(T.tocsr()@Gf)[3:,:][:,3:]
            E6=np.array([G6@(Q@b@Q.T).ravel() for b in f.basis]).T
            ops.append(sp.bmat([[Gn,None],[None,sp.csr_matrix(E6)]],format='csr'))
        return ops
    def setup_symmetry(self):
        self.ops=self.operators();self.Pm=sum(g for g in self.ops).toarray()/len(self.ops)
        # checks: projector, K0-invariance
        e1=la.norm(self.Pm@self.Pm-self.Pm)/la.norm(self.Pm)
        e2=max(la.norm((g.T@self.K0@g-self.K0).toarray())/la.norm(self.K0dense) for g in self.ops)
        # K0-orthonormal bases of invariant sector and complement
        Lc=la.cholesky(self.K0dense,lower=True)
        S=Lc.T@self.Pm@la.inv(Lc.T);S=(S+S.T)/2
        w,V=la.eigh(S);self.sym_asym=float(np.abs(w-np.around(w)).max())
        self.Ui=la.solve_triangular(Lc.T,V[:,w>.5]);self.Un=la.solve_triangular(Lc.T,V[:,w<=.5])
        self.symcheck=dict(projector_idempotence=float(e1),K0_invariance=float(e2),spectrum_defect=self.sym_asym,order=len(self.ops),dim_inv=int(self.Ui.shape[1]),dim_non=int(self.Un.shape[1]))
        return self.symcheck
    def characters(self,v):
        d=v@(self.K0@v);return [float(v@(self.K0@(g@v))/d) for g in self.ops]
    # ---- sectors
    def gamma(self,K,count=4):
        out={}
        for nm,U in (('inv',self.Ui),('non',self.Un)):
            if U.shape[1]==0:out[nm]=(np.array([np.inf]),None);continue
            Kr=U.T@K@U;Kr=(Kr+Kr.T)/2
            w,V=la.eigh(Kr,subset_by_index=[0,min(count,U.shape[1])-1]);out[nm]=(w,U@V)
        out['coupling']=float(np.abs(self.Ui.T@K@self.Un).max()) if self.Un.shape[1] else 0.
        return out
    def bloch(self,ke,k,count=1,vec=False):
        key=tuple(np.around(k,12))
        if key not in self.bref:
            A0=self.f.assemble(self.f.Ke,k).toarray();self.bref[key]=la.cholesky((A0+A0.conj().T)/2,lower=True)
        Lc=self.bref[key];A=self.f.assemble(ke,k).toarray()
        M=la.solve_triangular(Lc,la.solve_triangular(Lc,A,lower=True).conj().T,lower=True);M=(M+M.conj().T)/2
        if vec:
            w,V=la.eigh(M,subset_by_index=[0,count-1]);return w,la.solve_triangular(Lc.conj().T,V)
        return la.eigvalsh(M,subset_by_index=[0,count-1])
    def c9(self,ke):
        f=self.f;basis=np.eye(9).reshape(9,3,3);aff=np.zeros((9,len(ke),12));aff[:,:,6:9]=np.einsum('aij,ej->aei',basis,f.delta)
        A=f.assemble(ke)[f.free,:][:,f.free].toarray();B=np.array([f.scatter(np.einsum('eij,ej->ei',ke,a))[f.free] for a in aff]).T
        M=np.einsum('aei,eij,bej->ab',aff,ke,aff);C=M-B.T@la.solve(A,B,assume_a='sym')
        return ((C+C.T)/2).reshape(3,3,3,3)
    def acoustic(self,ke,nth=60,nph=120,refine=True):
        """min over directions n of lowest eigenvalue of Q(n)=C[i,j,k,l]n_j n_l relative to Q0(n)."""
        C=self.c9(ke)
        if self.C0 is None:self.C0=self.c9(self.f.Ke)
        def vals(N):
            Q=np.einsum('ijkl,nj,nl->nik',C,N,N);Q0=np.einsum('ijkl,nj,nl->nik',self.C0,N,N)
            Lc=np.linalg.cholesky(Q0);Li=np.linalg.inv(Lc);M=Li@Q@Li.transpose(0,2,1)
            return np.linalg.eigvalsh((M+M.transpose(0,2,1))/2)[:,0]
        th=np.arccos(np.linspace(1,0,nth));ph=np.linspace(0,2*np.pi,nph,endpoint=False)
        TH,PH=np.meshgrid(th,ph,indexing='ij');N=np.c_[(np.sin(TH)*np.cos(PH)).ravel(),(np.sin(TH)*np.sin(PH)).ravel(),np.cos(TH).ravel()]
        v=vals(N);i=int(np.argmin(v));best=(float(v[i]),N[i])
        if refine:
            n=N[i];step=.03
            for it in range(40):
                a=np.cross(n,[1,0,0] if abs(n[0])<.9 else [0,1,0]);a/=la.norm(a);b=np.cross(n,a)
                tt=np.linspace(-step,step,9);cand=n[None]+tt[:,None,None]*a[None,None]+tt[None,:,None]*b[None,None];cand=cand.reshape(-1,3);cand/=la.norm(cand,axis=1)[:,None]
                vv=vals(cand);j=int(np.argmin(vv))
                if vv[j]<best[0]:best=(float(vv[j]),cand[j])
                n=best[1];step*=.6
        return best
