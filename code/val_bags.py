"""Online evaluation (Table IV). Usage: python val_bags.py ../data/online"""
import os as _os; HERE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.path.join(HERE,'..')
import numpy as np, pandas as pd, glob, os, json, sys
base=sys.argv[1]
out={}
for b in sorted(glob.glob(os.path.join(base,'*_bag'))):
    name=os.path.basename(b); ax=[a for a in ['pitch','roll','yaw'] if a in name][0]
    speed='normal' if 'slow' in name else 'fast'
    imu=pd.read_csv(f'{b}/imu_data.csv'); nn=pd.read_csv(f'{b}/predicted_imu_data.csv')
    ti=imu['header.stamp.sec']+imu['header.stamp.nanosec']*1e-9; tn=nn['header.stamp.sec']+nn['header.stamp.nanosec']*1e-9
    t0=ti.iloc[0]; ti=(ti-t0).values; tn=(tn-t0).values
    yi=imu[ax].values; yn=nn[ax].values
    # dedupe repeated IMU samples (held values)
    rate_imu=len(ti)/(ti[-1]-ti[0]); rate_nn=len(tn)/(tn[-1]-tn[0])
    # uniform grid 100 Hz
    g=np.arange(max(ti[0],tn[0]),min(ti[-1],tn[-1]),0.01)
    ri=np.interp(g,ti,yi); rn=np.interp(g,tn,yn)
    vel=np.abs(np.gradient(ri,g)); 
    def metrics(shift):
        k=int(round(shift/0.01)); 
        a=ri[:len(ri)-k] if k>0 else ri; p=rn[k:] if k>0 else rn
        e=p-a; ae=np.abs(e); sl=np.polyfit(a,p,1)
        return dict(median=np.median(ae),mae=ae.mean(),rmse=np.sqrt((e**2).mean()),p95=np.percentile(ae,95),max=ae.max(),slope=sl[0],bias=np.mean(e))
    # lag by xcorr on detrended signals, search 0..1.5 s
    lags=np.arange(0,151); 
    cc=[np.corrcoef(ri[:len(ri)-k] if k else ri, rn[k:])[0,1] for k in lags]
    best=lags[int(np.argmax(cc))]*0.01
    # amplitude: ref range vs est range
    out[name]=dict(axis=ax,speed=speed,dur=round(g[-1]-g[0],1),imu_hz=round(rate_imu,1),nn_hz=round(rate_nn,1),
        ref_range=[round(np.percentile(ri,1),1),round(np.percentile(ri,99),1)],est_range=[round(np.percentile(rn,1),1),round(np.percentile(rn,99),1)],
        vel_p95=round(np.percentile(vel,95),1),lag=best,raw=metrics(0),lagcomp=metrics(best),corr=round(max(cc),3))
for k,v in out.items():
    print(k,v['axis'],v['speed'],'dur',v['dur'],'Hz',v['imu_hz'],v['nn_hz'],'ref',v['ref_range'],'est',v['est_range'],'vel95',v['vel_p95'],'lag',v['lag'],'r',v['corr'])
    for m in ['raw','lagcomp']: print('   ',m,{kk:round(vv,2) for kk,vv in v[m].items()})
json.dump(out,open(_os.path.join(ROOT,'results','val_bags.json'),'w'),indent=1,default=float)
