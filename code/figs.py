"""Figures 5 to 8 of the paper (online tests) and the training-range percentiles quoted in Section IV-C. Usage: python figs.py"""
import os as _os; HERE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.path.join(HERE,'..')
import numpy as np, pandas as pd, json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=_os.path.join(ROOT,'data','online'); J=json.load(open(_os.path.join(ROOT,'results','val_bags.json'))); FIG=_os.path.join(ROOT,'figures'); _os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'cm','font.size':8,'axes.linewidth':0.6,'lines.linewidth':0.9,'pdf.fonttype':42})
REF='#222222'; EST='#1f6fb2'
lab={'pitch':r'Pitch $\vartheta$ [deg]','roll':r'Roll $\gamma$ [deg]','yaw':r'Yaw $\phi$ [deg]'}
def load(name,ax):
    imu=pd.read_csv(f'{B}/{name}/imu_data.csv'); nn=pd.read_csv(f'{B}/{name}/predicted_imu_data.csv')
    ti=imu['header.stamp.sec']+imu['header.stamp.nanosec']*1e-9; tn=nn['header.stamp.sec']+nn['header.stamp.nanosec']*1e-9
    t0=ti.iloc[0]; return (ti-t0).values, imu[ax].values, (tn-t0).values, nn[ax].values
for speed,suffix in [('normal','_slow'),('fast','')]:
    fig,axs=plt.subplots(3,1,figsize=(3.5,3.15))
    for a,ax in zip(['pitch','roll','yaw'],axs):
        ti,yi,tn,yn=load(f'{a}{suffix}_angle_bag',a)
        ax.plot(ti,yi,color=REF,label='IMU reference'); ax.plot(tn,yn,color=EST,ls='--',label='ToF estimate')
        ax.set_ylabel(lab[a]); ax.grid(alpha=0.3); ax.set_xlim(0,min(ti[-1],tn[-1]))
    axs[-1].set_xlabel('Time [s]'); axs[0].legend(loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=7,frameon=False,ncol=2)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig08_time_{speed}.pdf'); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(7.16,2.3))
    for a,ax in zip(['pitch','roll','yaw'],axs):
        ti,yi,tn,yn=load(f'{a}{suffix}_angle_bag',a); lag=J[f'{a}{suffix}_angle_bag']['lag']
        g=np.arange(max(ti[0],tn[0]),min(ti[-1],tn[-1])-lag,0.05); r=np.interp(g,ti,yi); e=np.interp(g+lag,tn,yn)
        lim=[min(r.min(),e.min())-3,max(r.max(),e.max())+3]
        ax.plot(lim,lim,color=REF,lw=0.8,label='Ideal'); ax.plot(r,e,'.',ms=1.6,color=EST,alpha=0.5,label='Estimate')
        k=np.polyfit(r,e,1); ax.plot(lim,np.polyval(k,lim),color='#c0392b',lw=0.8,ls=':',label=f'Fit, slope {k[0]:.2f}')
        ax.set_xlim(lim);ax.set_ylim(lim);ax.set_aspect('equal');ax.grid(alpha=0.3)
        ax.set_xlabel('IMU reference [deg]'); ax.set_ylabel(lab[a].replace(' [deg]',' estimate [deg]')); ax.legend(loc='upper left',fontsize=6,frameon=False)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig06_angle_{speed}.pdf'); plt.close(fig)
# training angle distribution
import glob,sys; sys.path.insert(0,HERE); from common import files, load as ld
Y=np.vstack([ld(f)[0][['roll','pitch','yaw']].values for f in files('training')])
fig,axs=plt.subplots(1,3,figsize=(7.16,1.8))
for j,(a,ax) in enumerate(zip(['roll','pitch','yaw'],axs)):
    ax.hist(Y[:,j],bins=60,color=EST,alpha=0.8); ax.set_xlabel(lab[a]); ax.grid(alpha=0.3)
axs[0].set_ylabel('Samples'); fig.tight_layout(); fig.savefig(f'{FIG}/training_range.pdf')
print(np.percentile(Y,[0.5,1,50,99,99.5],axis=0).round(1))
