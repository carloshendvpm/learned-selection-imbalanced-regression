import csv, statistics as st, math, random
F={}
for r in csv.DictReader(open('fixed_frontier.csv')):
    F.setdefault(r['dataset'],[]).append((float(r['mae_change_vs_rf_pct']),float(r['sera_gain_vs_rf_pct'])))
R=list(csv.DictReader(open('e2_by_dataset.csv')))
def binom_p(k,n):  # one-sided P(X>=k)
    return sum(math.comb(n,i) for i in range(k,n+1))/2**n
for arm in ('G1','G2','G3','G0'):
  for b in ('1','3','5'):
    rows=[r for r in R if r['arm']==arm and r['budget']==b]
    gains=[];kinds=[]
    for r in rows:
        gm,gs=float(r['mae_change_vs_rf_pct']),float(r['sera_gain_vs_rf_pct'])
        curve=F[r['dataset']]
        feas=[s for m,s in curve if m<=gm+1e-9]
        if feas: fs=max(feas); kinds.append('matched')
        else:
            mmin=min(m for m,s in curve); fs=max(s for m,s in curve if m==mmin); kinds.append('gate_lower_mae')
        gains.append(100*(1-(1-gs/100)/(1-fs/100)))
    w=sum(g>1e-9 for g in gains); l=sum(g<-1e-9 for g in gains)
    print(f"{arm} +{b}%: median {st.median(gains):+.2f}%  wins {w} losses {l} ties {30-w-l}  sign-test p={binom_p(w,w+l):.3f}  | lower-MAE cases {kinds.count('gate_lower_mae')}")
