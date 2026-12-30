"""Seeded simulation. No learner or institution records are used."""
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2, t
import matplotlib.pyplot as plt

rng=np.random.default_rng(731)
z=norm.ppf(.975)
target=(z+norm.ppf(.8))**2*2*.25/.03**2
print('Required per arm',np.ceil(target))
n=20000
x=rng.normal(size=n)
a=rng.integers(0,2,n)
remote=rng.integers(0,2,n)
p=np.clip(.52+.18*x+a*(.055-.064*remote),.01,.99)
y=rng.binomial(1,p)
learners=pd.DataFrame(dict(learner=np.arange(n),batch=np.arange(n)%40,arm=a,
    remote=remote,pretest=x,complete=y,assessment=np.clip(65+10*x+rng.normal(0,9,n)+a,0,100)))
events=learners[['learner','batch']].loc[learners.index.repeat(20)].reset_index(drop=True)
events['week']=np.tile(np.arange(1,21),n)
events['recorded']=events.week%4==0
events['attended']=np.where(events.recorded,np.nan,rng.binomial(1,.8,len(events)))
events['assignment']=rng.binomial(1,.8,len(events))
events['withdrawn']=(events.learner.map(learners.complete)==0)&(events.week>=18)
events['active']=True
events.loc[events.withdrawn,'active']=False
events['eligible_live']=~events.recorded & events.active
assert len(events)==400000 and events.loc[events.eligible_live,'attended'].notna().all()
raw=pd.concat([learners,learners.iloc[:100]])
clean=raw.drop_duplicates(['learner','batch'])
assert len(clean)==n and not events.loc[events.withdrawn,'active'].any()
print('Events, missing recorded, corrected active, duplicate enrollment',len(events),events.attended.isna().sum(),events.withdrawn.sum(),len(raw)-len(clean))
print('Arm sizes, SRM p',np.bincount(a),chi2.sf((a.sum()-n/2)**2/(n/4),1))

def diff(v,mask=None):
    v=np.asarray(v)
    mask=np.ones(n,bool) if mask is None else mask
    b,c=[v[mask & (a==arm)] for arm in [1,0]]
    d=b.mean()-c.mean()
    se=np.sqrt(b.var(ddof=1)/len(b)+c.var(ddof=1)/len(c))
    return np.array([d,d-z*se,d+z*se,se])

theta=np.cov(x,y)[0,1]/x.var(ddof=1)
adjusted=y-theta*(x-x.mean())
results=pd.DataFrame({k:diff(v,m) for k,v,m in [
 ('balance_pretest',x,None),('balance_remote',remote,None),
 ('completion',y,None),('dropoff',1-y,None),('assessment',learners.assessment,None),
 ('remote',y,remote==1),('campus',y,remote==0),('CUPED',adjusted,None)]},
 index=['difference','low','high','SE']).T
print(results.round(5))
print('variance saving',1-(diff(adjusted)[3]/diff(y)[3])**2)
results.to_csv('effects.csv')

# 30 independent matched pairs of branches, eight periods, common seasonal movement.
time=np.arange(8)
base=rng.normal(.5,.025,(30,1))+.009*time+.04*(time>=4)
region=base+rng.normal(0,.018,(30,8))+.022*(time>=4)
control=base+rng.normal(0,.018,(30,8))
gap=region-control
def interval(v):
    return v.mean()+np.array([0,-1,1])*t.ppf(.975,29)*v.std(ddof=1)/np.sqrt(30)
print('DID',interval(gap[:,4:].mean(1)-gap[:,:4].mean(1)))
print('Pre slope',interval(np.polyfit(time[:4],gap[:,:4].T,1)[0]))
pd.DataFrame(dict(branch_pair=np.repeat(np.arange(30),8),period=np.tile(time,30),
    exposed=region.ravel(),control=control.ravel())).to_csv('regional.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
r=results.loc[['completion','campus','remote','CUPED']]*100
axes[0].errorbar(r.difference,r.index,xerr=z*r.SE,fmt='o',capsize=5,color='#066a65')
axes[0].axvline(0,color='grey',ls='--')
axes[0].set_xlabel('Completion difference (pp), 95% interval')
for v,k in [(region,'Change'),(control,'Comparison')]:
    axes[1].plot(time,v.mean(0)*100,'o-',label=k)
axes[1].axvline(3.5,ls='--',color='grey')
axes[1].set(xlabel='Period',ylabel='Completion (%)')
axes[1].legend()
fig.savefig('effect.png',dpi=160)
