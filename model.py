"""RBDR + EPT fitness model (paper Eqs 1-18), 24 h, 1 h step."""
import json, numpy as np
DATA=json.load(open('data.json'))
SEASONS=['autumn','winter','summer','spring']
CAP=600.0; PBMAX=150.0; SOC0=50.0; SOCL=20.0; SOCU=90.0
PENALTY=1e6
EXPORT_CREDIT=False  # exports earn nothing; this reproduces the paper ECC (EC = max(Pg,0)*PR)

class Season:
    def __init__(s,name):
        d=DATA[name]; s.name=name
        s.price=np.array(d['price']); s.load=np.array(d['load']); s.pv=np.array(d['pv'])
        s.lo=s.price.min(); s.hi=s.price.max()

def simulate(S,ept,detail=False):
    pr,Pd,Ppv=S.price,S.load,S.pv
    T=24
    td=(pr>ept)&(Pd>Ppv)                 # discharging state
    tc1=(pr<=ept)                        # charging state 1 (PV and/or grid)
    tc2=(pr>ept)&(Ppv>Pd)                # charging state 2 (PV only)
    Pbd=np.where(td,Pd-Ppv,0.0)          # Eq 2
    Ebd=Pbd.sum(); Ebc=Ebd               # Eq 3-4
    Ppvc=np.where(tc1,Ppv,0.0)+np.where(tc2,Ppv-Pd,0.0)   # Eq 5
    Epvc=Ppvc.sum()                      # Eq 6
    Pgc=np.where(tc1,PBMAX,0.0); Egc=Pgc.sum()            # Eq 8-9
    charge=np.zeros(T)
    if Ebc<=1e-9:
        pass
    elif Epvc<=Ebc:                      # Rules 2 and 4: PV (+grid in tc1) charging
        Cg=(Ebc-Epvc)/Egc if Egc>0 else 0.0               # Eq 10
        charge=Ppvc+Cg*Pgc
    else:                                # Rules 3 and 5: PV only, scaled
        Cpv=Ebc/Epvc                                      # Eq 7
        charge=Cpv*Ppvc
    # constraint violations (Eq 13-15), measured in kWh / kW / SoC %-points
    viol=0.0
    if Epvc+Egc<Ebc-1e-9: viol+=Ebc-Epvc-Egc                         # Eq 15
    viol+=np.maximum(charge-PBMAX,0).sum()+np.maximum(Pbd-PBMAX,0).sum()  # Eq 14
    soc=np.zeros(T+1); soc[0]=SOC0
    for t in range(T):
        soc[t+1]=soc[t]+(charge[t]-Pbd[t])/CAP*100.0
    viol+=np.maximum(soc[1:]-SOCU,0).sum()+np.maximum(SOCL-soc[1:],0).sum()
    soc_v=viol_soc=np.maximum(soc[1:]-SOCU,0).sum()+np.maximum(SOCL-soc[1:],0).sum()+abs(soc[-1]-SOC0)
    viol+=abs(soc[-1]-SOC0)                                           # SoC_f = SoC_i
    Pb=Pbd-charge                        # + discharge, - charge
    Pg=Pd-Ppv-Pb                         # Eq 12 (+ import, - export)
    EC=Pg*pr if EXPORT_CREDIT else np.maximum(Pg,0)*pr               # Eq 18
    cost=EC.sum()
    if not detail: return cost+PENALTY*viol
    peak=pr>ept
    return dict(cost=cost,viol=viol,soc=soc,Pb=Pb,Pg=Pg,EC=EC,
        soc_viol=float(soc_v),peak_import=float(np.maximum(Pg[peak],0).sum()),
        peak_import_max=float(np.maximum(Pg[peak],0).max() if peak.any() else 0.0))

if __name__=='__main__':
    paper={'autumn':(3954.17,7.3166),'winter':(1897.4,7.0423),'summer':(4718.79,8.1729),'spring':(2226.03,6.9894)}
    for n in SEASONS:
        S=Season(n); grid=np.linspace(S.lo,S.hi,4001)
        f=np.array([simulate(S,e) for e in grid]); i=f.argmin()
        pc,pe=paper[n]; r=simulate(S,pe,True)
        print(n,'scan min',round(f[i],1),'at EPT',round(grid[i],3),'| model@paperEPT',round(r['cost'],1),'viol',round(r['viol'],2),'| paper',pc,pe, 'PRmin/max',round(S.lo,2),round(S.hi,2))
