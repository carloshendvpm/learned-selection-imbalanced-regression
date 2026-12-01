import csv, statistics as st, random
F={}
for r in csv.DictReader(open('fixed_frontier.csv')):
    F.setdefault(r['dataset'],[]).append((float(r['mae_change_vs_rf_pct']),float(r['sera_gain_vs_rf_pct'])))
G={r['dataset']:r for r in csv.DictReader(open('e2_by_dataset.csv')) if r['arm']=='G3' and r['budget']=='3'}
T={r['dataset']:r for r in csv.DictReader(open('e3_tasks.csv'))}
def corrected(d):
    r=G[d]; gm,gs=float(r['mae_change_vs_rf_pct']),float(r['sera_gain_vs_rf_pct']); c=F[d]
    feas=[s for m,s in c if m<=gm+1e-9]
    fs=max(feas) if feas else max(s for m,s in c if m==min(mm for mm,_ in c))
    return 100*(1-(1-gs/100)/(1-fs/100))
def rank(v):
    o=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
    for k,i in enumerate(o): r[i]=k
    return r
def spearman(a,b):
    ra,rb=rank(a),rank(b); n=len(a); ma=sum(ra)/n; mb=sum(rb)/n
    num=sum((x-ma)*(y-mb) for x,y in zip(ra,rb)); den=(sum((x-ma)**2 for x in ra)*sum((y-mb)**2 for y in rb))**.5
    return num/den
ds=sorted(T)
auc=[float(T[d]['auc_oof_best']) for d in ds]; gain=[corrected(d) for d in ds]
rho=spearman(auc,gain)
fam={}
for d in ds: fam.setdefault(T[d]['family'],[]).append(d)
random.seed(1); boots=[]
fl=list(fam)
for _ in range(5000):
    pick=[d for f in random.choices(fl,k=len(fl)) for d in fam[f]]
    a=[float(T[d]['auc_oof_best']) for d in pick]; g=[corrected(d) for d in pick]
    if len(set(a))>2: boots.append(spearman(a,g))
boots.sort()
print(f"E3 com as 30 bases (ganho corrigido): Spearman AUC OOF x ganho = {rho:+.3f}, IC familia [{boots[int(.025*len(boots))]:+.3f}, {boots[int(.975*len(boots))]:+.3f}]")
ex=[d for d in ds if T[d]['matched_gain_pct'] in ('','nan')]
print('AUC OOF mediana: excluidas', round(st.median(float(T[d]['auc_oof_best']) for d in ex),3), '| incluidas', round(st.median(float(T[d]['auc_oof_best']) for d in ds if d not in ex),3))
