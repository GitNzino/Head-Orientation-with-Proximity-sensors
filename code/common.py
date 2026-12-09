"""Shared loading, conditioning and metric functions for the offline data set."""
import os as _os; HERE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.path.join(HERE,'..')
import numpy as np, pandas as pd, glob, os
from scipy.signal import savgol_filter, medfilt
D=_os.path.join(ROOT,'data','offline')
def interpolate_outliers(df, col, thr):
    m=(df[col]<-thr)|(df[col]>thr)
    if not m.any(): return df
    df.loc[m,col]=np.nan; df[col]=df[col].interpolate(method='linear').ffill().bfill(); return df
def load(path, zero=False, clip=False):
    df=pd.read_csv(path); prox=[c for c in df.columns if c.startswith('p') and c!='pitch']
    if clip: df[prox]=df[prox].clip(upper=300)
    if zero:
        z=pd.read_csv(path.replace('.csv','_zero_frame.csv'))[prox].iloc[0].astype(float)
        if clip: z=z.clip(upper=300)
        df[prox]=df[prox].astype(float)-z
    df['roll']=(df['roll']+180)%360-180
    df=interpolate_outliers(df,'yaw',70)
    for a in ['roll','pitch','yaw']: df[a]=savgol_filter(df[a],11,2)
    return df, prox
def files(split): return sorted(f for f in glob.glob(f'{D}/{split}/*.csv') if not f.endswith('_zero_frame.csv'))
def build(split, zero=False, clip=False, delta=True):
    Xs,Ys,T=[],[],[]
    for f in files(split):
        df,prox=load(f,zero,clip)
        X=df[prox].values.astype(float)
        if delta: X=np.hstack([X, df[prox].diff().fillna(0).values])
        Xs.append(X); Ys.append(df[['roll','pitch','yaw']].values); T.append(df.timestamp_ms.values/1000)
    return Xs,Ys,T
def seq(X,Y,L=20):
    idx=np.arange(len(X)-L); 
    return np.stack([X[i:i+L] for i in idx]), Y[idx+L]
def metrics(y,p):
    e=p-y; ae=np.abs(e); out={}
    for j,a in enumerate(['roll','pitch','yaw']):
        out[a]=dict(median=float(np.median(ae[:,j])),rmse=float(np.sqrt(np.mean(e[:,j]**2))),p95=float(np.percentile(ae[:,j],95)),slope=float(np.polyfit(y[:,j],p[:,j],1)[0]))
    return out
