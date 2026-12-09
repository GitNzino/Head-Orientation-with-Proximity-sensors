"""Offline evaluation (Table III). Usage: python bench.py <config> [<config> ...]; SEED=1 python bench.py lstm_zeroframe for the second seed."""
import os as _os; HERE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.path.join(HERE,'..')
import sys, os, json, time, warnings; warnings.filterwarnings('ignore'); os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,HERE)
from common import *
import numpy as np, tensorflow as tf
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge
from scipy.signal import medfilt
SEED=int(os.environ.get('SEED','0')); tf.random.set_seed(SEED); np.random.seed(SEED)
SENS={'U':0,'B':1,'L':2,'R':3}  # p1,p2,pL,pR order in csv
def prep(zero=False, clip=False, delta=True, drop=None):
    out={}
    for s in ['training','validation','testing']:
        Xs,Ys,_=build(s,zero,clip,delta)
        if drop is not None:
            k=SENS[drop]; keep=[i for i in range(Xs[0].shape[1]) if (i%64)//16!=k]
            Xs=[X[:,keep] for X in Xs]
        out[s]=(Xs,Ys)
    si=RobustScaler().fit(np.vstack(out['training'][0])); so=RobustScaler().fit(np.vstack(out['training'][1]))
    return out,si,so
def wmse(w):
    w=tf.constant(w,dtype=tf.float32)
    return lambda yt,yp: tf.reduce_mean(tf.square(yp-yt)*w,axis=-1)
def rnn(kind,nin,L=20):
    C=tf.keras.layers.LSTM if kind=='lstm' else tf.keras.layers.GRU
    return tf.keras.Sequential([tf.keras.Input((L,nin)),C(256,return_sequences=True),tf.keras.layers.Dropout(0.5),C(128),tf.keras.layers.Dropout(0.5),tf.keras.layers.Dense(3)])
def mlp(nin):
    return tf.keras.Sequential([tf.keras.Input((nin,)),tf.keras.layers.Dense(256,activation='relu'),tf.keras.layers.Dropout(0.3),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(3)])
def run(name, kind='lstm', zero=False, clip=False, delta=True, w=(1.5,1.0,1.5), drop=None, epochs=100):
    t0=time.time(); d,si,so=prep(zero,clip,delta,drop)
    def S(split, seqs=True):
        Xs,Ys=d[split]; XX=[];YY=[]
        for X,Y in zip(Xs,Ys):
            Xn=si.transform(X); Yn=so.transform(Y)
            if seqs: a,b=seq(Xn,Yn)
            else: a,b=Xn[20:],Yn[20:]
            XX.append(a);YY.append(b)
        return XX,YY
    seqs = kind in ('lstm','gru')
    tr=S('training',seqs); va=S('validation',seqs); te=S('testing',seqs)
    Xtr=np.concatenate(tr[0]);Ytr=np.concatenate(tr[1]);Xva=np.concatenate(va[0]);Yva=np.concatenate(va[1])
    if kind=='ridge':
        m=Ridge(alpha=1.0).fit(Xtr,Ytr); pred=lambda X: m.predict(X); ep=0
    else:
        m=rnn(kind,Xtr.shape[-1]) if seqs else mlp(Xtr.shape[-1])
        m.compile(optimizer=tf.keras.optimizers.Adam(5e-4,clipnorm=1.0),loss=wmse(list(w)))
        h=m.fit(Xtr,Ytr,epochs=epochs,batch_size=64,validation_data=(Xva,Yva),verbose=0,
            callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e,l: print(name,'epoch',e,round(l['val_loss'],4),time.strftime('%H:%M:%S'),flush=True)),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True),
                       tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.2,patience=2,min_lr=1e-6)])
        pred=lambda X: m.predict(X,verbose=0,batch_size=512); ep=len(h.history['loss'])
    res={}
    for split,(XX,YY) in [('validation',va),('testing',te)]:
        P=[];Y=[]
        for X,Yn in zip(XX,YY):
            p=so.inverse_transform(pred(X)); 
            for j in range(3): p[:,j]=medfilt(p[:,j],5)
            P.append(p);Y.append(so.inverse_transform(Yn))
        res[split]=metrics(np.vstack(Y),np.vstack(P))
    r=dict(name=name+('' if SEED==0 else f'_s{SEED}'),epochs=ep,sec=round(time.time()-t0),**res)
    with open(_os.path.join(ROOT,'results','bench_results.jsonl'),'a') as f: f.write(json.dumps(r)+'\n')
    print(name,ep,'ep',r['sec'],'s', {a:round(v['rmse'],2) for a,v in res['testing'].items()},flush=True)
if __name__=='__main__':
    cfgs={
     'ridge':dict(kind='ridge'),
     'mlp':dict(kind='mlp'),
     'lstm':dict(),
     'gru':dict(kind='gru'),
     'lstm_nodelta':dict(delta=False),
     'lstm_uniform':dict(w=(1,1,1)),
     'lstm_zeroframe':dict(zero=True,clip=True),
     'mlp_z':dict(kind='mlp',zero=True,clip=True),
     'ridge_z':dict(kind='ridge',zero=True,clip=True),'gru_z':dict(kind='gru',zero=True,clip=True),'lstm_nodelta_z':dict(delta=False,zero=True,clip=True),'lstm_uniform_z':dict(w=(1,1,1),zero=True,clip=True),
     'lstm_noU_z':dict(drop='U',zero=True,clip=True),'lstm_noB_z':dict(drop='B',zero=True,clip=True),'lstm_noL_z':dict(drop='L',zero=True,clip=True),'lstm_noR_z':dict(drop='R',zero=True,clip=True),
     'lstm_noU':dict(drop='U'),'lstm_noB':dict(drop='B'),'lstm_noL':dict(drop='L'),'lstm_noR':dict(drop='R'),
    }
    for n in sys.argv[1:]: run(n,**cfgs[n])
