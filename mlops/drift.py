"""Reference-vs-current input drift with KS tests and quantile-bin PSI."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT=Path(__file__).resolve().parents[1]
NUMERIC=["items","order_value_inr","distance_km","prep_time_min","rider_load","promo_used"]
MODEL_FEATURES=set(NUMERIC)

def _numeric_psi(reference,actual):
    r=pd.to_numeric(reference,errors="coerce").dropna().to_numpy(float)
    a=pd.to_numeric(actual,errors="coerce").dropna().to_numpy(float)
    if np.unique(r).size<=1:
        return 1,0.0,float(ks_2samp(r,a).statistic),float(ks_2samp(r,a).pvalue)
    edges=np.unique(np.quantile(r,np.linspace(0,1,11)))
    edges[0]=-np.inf;edges[-1]=np.inf
    bins=len(edges)-1
    rc=np.histogram(r,bins=edges)[0].astype(float); ac=np.histogram(a,bins=edges)[0].astype(float)
    ep=rc/len(r); ap=ac/len(a)
    ep[ep==0]=1e-4; ap[ap==0]=1e-4
    ep/=ep.sum();ap/=ap.sum()
    psi=float(np.sum((ap-ep)*np.log(ap/ep)))
    ks=ks_2samp(r,a)
    return bins,psi,float(ks.statistic),float(ks.pvalue)

def _categorical_psi(reference,actual,categories):
    def counts(s):
        values=s.astype(object).where(s.notna(),"missing").astype(str)
        return np.array([(values==c).sum() for c in categories],dtype=float)
    rc,ac=counts(reference),counts(actual)
    ep=rc/rc.sum();ap=ac/ac.sum()
    ep[ep==0]=1e-4;ap[ap==0]=1e-4
    ep/=ep.sum();ap/=ap.sum()
    return float(np.sum((ap-ep)*np.log(ap/ep)))

def _level(psi):
    return "no drift" if psi<.1 else "monitor" if psi<=.2 else "significant drift"

def compare(reference,actual,label):
    rows=[]
    for col in NUMERIC:
        bins,psi,ks,p=_numeric_psi(reference[col],actual[col])
        rows.append({"feature":col,"model_feature":"yes" if col in MODEL_FEATURES else "no","bins":bins,"KS statistic":ks,"KS p-value":p,"PSI":psi,"status":_level(psi)})
    psi=_categorical_psi(reference.weather,actual.weather,["clear","rain","heavy_rain","missing"])
    rows.append({"feature":"weather","model_feature":"yes","bins":4,"KS statistic":"—","KS p-value":"—","PSI":psi,"status":_level(psi)})
    return pd.DataFrame(rows)

def shifted_test(test):
    result=test.copy()
    result["distance_km"]=result.distance_km+4
    target=int(round(.25*len(result)))
    current=int(result.weather.eq("heavy_rain").sum())
    to_change=max(0,target-current)
    candidates=result.index[~result.weather.eq("heavy_rain")].to_numpy()
    chosen=np.random.default_rng(42).choice(candidates,size=to_change,replace=False)
    result.loc[chosen,"weather"]="heavy_rain"
    return result

def main():
    reference=pd.read_csv(ROOT/"data/train.csv",keep_default_na=False,na_values=[""])
    test=pd.read_csv(ROOT/"data/test.csv",keep_default_na=False,na_values=[""])
    shifted=shifted_test(test)
    print("TRAIN vs TEST")
    print(compare(reference,test,"test").to_markdown(index=False))
    print("TRAIN vs SHIFTED TEST")
    print(compare(reference,shifted,"shifted").to_markdown(index=False))
if __name__=="__main__":main()
