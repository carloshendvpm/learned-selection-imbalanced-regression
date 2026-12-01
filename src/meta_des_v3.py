"""V3 exploratória: controle de orçamento, combinação conjunta e robustez entre sementes."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
import contextlib
import hashlib
import importlib.metadata
import importlib
import json
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
import resreg
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from unittest.mock import patch
from sklearn.tree import DecisionTreeRegressor
import meta_des_experiments as base
import meta_des_v2 as previous

METHODS = ['pool_mean','single_best_val','local_mae','local_mean_selection','local_sera_shrink',
           'static_sera_stack','meta_relevance_fixed','meta_relevance_tuned','rf_pool',
           'rf_relevance_pool','bagging_full','rf_full','rf_relevance_full','rf_wercs_full','rf_smoter_full']
WEIGHT_METHODS = ['pool_mean','local_mean_selection','local_sera_shrink','static_sera_stack',
                  'meta_relevance_fixed','meta_relevance_tuned']
CODE_HASH = hashlib.sha256(Path(__file__).read_bytes()+Path(base.__file__).read_bytes()+Path(previous.__file__).read_bytes()).hexdigest()
UCI_URL = 'https://archive.ics.uci.edu/static/public/291/airfoil%2Bself%2Bnoise.zip'
UCI_SHA256 = '5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c'

@dataclass(frozen=True)
class V3Config(previous.V2Config):
    seed: int = 101
    outer_seeds: tuple = (101,202,303)
    alphas: tuple = (0.,.25,.5,.75,1.)
    stack_penalties: tuple = (0.,.01,.1,1.)

    def __post_init__(self):
        super().__post_init__()
        if not self.outer_seeds or len(set(self.outer_seeds))!=len(self.outer_seeds):
            raise ValueError('Sementes externas devem ser distintas e não vazias.')
        if not self.alphas or any(not 0<=v<=1 for v in self.alphas):raise ValueError('Alpha inválido.')
        if not self.stack_penalties or any(v<0 for v in self.stack_penalties):raise ValueError('Penalidade inválida.')

def versions():
    return {**base.versions(),'resreg':importlib.metadata.version('resreg')}

def protocol(c):
    return {'version':'v3.0','code_sha256':CODE_HASH,'config':asdict(c),'methods':METHODS,
        'primary_candidate':'meta_relevance_tuned','primary_comparator_same_pool_training':'rf_relevance_pool',
        'primary_metric':'sera_scaled','secondary_candidates':['local_sera_shrink','static_sera_stack'],
        'training_roles':{'pool_groups':.45,'dsel_groups':.2,'meta_groups':.2,'validation_groups':.15},
        'outer_evaluation':'GroupKFold shuffle, 5 folds por semente. Grupos por identidade dos preditores, disjuntos também nos quatro papéis internos. Proporções por grupos; tamanhos de linhas registrados. Agregar primeiro por dataset/semente e depois por dataset.',
        'data':'30 bases da versão fixa; Airfoil substituído pela fonte canônica UCI auditada. Demais CSVs preservados.',
        'relevance':'Mesma PCHIP da v2, ajustada só no pool e usada por todos os métodos, inclusive reamostragem.',
        'fairness':'rf_pool/rf_relevance_pool usam só o pool e o mesmo preprocessador. Full usa todo o treino externo. Todos os RF têm 100 árvores, min_leaf=2. Pool e bagging_full usam 30 árvores depth=6.',
        'stacking':'Pesos convexos globais ajustados no meta-treino; penalidade escolhida na validação. Objetivo SERA relativa à média do pool no meta-treino, com retração para pesos uniformes.',
        'local_sera':'MSE normalizado ponderado por phi nos vizinhos DSEL; se phi local soma zero, MSE local uniforme. Pesos inversos com epsilon=.05² e mistura com média escolhida na validação.',
        'drs_reference':'local_mean_selection: média dos membros com MAE local <= média dos MAEs locais; regra documentada em DESReg. Implementação própria, não reprodução completa de MINE.',
        'resampling':{'library':'resreg==0.2','wercs':{'over':.5,'under':.5,'noise':False},'smoter':{'over':'balance','threshold':.8,'max_k':5},
          'edge_policy':'WERCS sem soma positiva de phi: identidade. SMOTER sem raros, maioria rara ou cauda rara singleton: identidade, motivo explícito. k=min(5,menor cauda rara-1). Nenhuma falha numérica é convertida silenciosamente em baseline.',
          'smoter_compatibility':'resreg 0.2 com adaptador numérico explícito. Distância zero: média dos dois alvos; caso contrário combinação convexa por distâncias sem epsilon no denominador. Testado contra o caminho não degenerado e em X duplicado. Arquivos do pacote preservados.'},
        'smogn_status':'Fora desta rodada. Inspeção de smogn 0.1.2 identificou comportamento de subamostragem e clipping de negativos que exige validação independente; não foi modificado nem apresentado como referência validada.',
        'selection':'Todos os parâmetros candidatos são escolhidos só na validação, com empate numérico rtol=1e-10/atol=1e-12. Preferir limiar .5, alpha=0 e maior penalidade em empate.',
        'scope':'Exploratório: mesmas bases já examinadas, sementes novas não são confirmação independente. Não inferir superioridade geral de uma variante escolhida após o teste.',
        'not_included':['MINE completo','SMOGN','relevância IRon','F1 por utilidade','cross-fitting para refit do pool','novas bases de confirmação']}

def predictor_groups(X):
    values=X.to_numpy(dtype=float)
    if not np.isfinite(values).all():raise ValueError('Agrupamento exige revisar ausências ou infinitos nos preditores.')
    return np.unique(values,axis=0,return_inverse=True)[1]

def grouped_partition(indices,groups,seed):
    unique=np.random.default_rng(seed).permutation(np.unique(groups[indices]));n=len(unique)
    sizes=[max(2,int(n*f)) for f in (.45,.2,.2)]
    if sum(sizes)>n-2:raise ValueError('Poucos grupos para quatro papéis internos.')
    blocks=np.split(unique,np.cumsum(sizes))
    return {name:np.sort(indices[np.isin(groups[indices],block)]) for name,block in zip(['pool','dsel','meta','validation'],blocks)}

def interpolate_guard(X,y,k,size,nominal=None,random_state=None):
    """Adaptador numérico SMOTER resreg 0.2 (Gado et al., 2020).

    Preserva vizinhança/amostragem. Evita transformar y positivo em zero por 0/epsilon.
    """
    X,y=np.asarray(X),np.asarray(y);neighbors=resreg.get_neighbors(X,k)
    rng=np.random.RandomState(random_state);chosen=rng.choice(range(len(y)),size,replace=True)
    out_X=[];out_y=[]
    for i in chosen:
        j=rng.choice(neighbors[i]);r=rng.rand()*np.ones_like(X[i])
        if nominal is not None:r=np.array([rng.choice([0,1]) if q in nominal else r[q] for q in range(len(r))])
        point=X[j]+(X[i]-X[j])*r;d1=np.linalg.norm(point-X[i]);d2=np.linalg.norm(point-X[j]);distance=d1+d2
        target=(y[i]+y[j])/2 if distance==0 else (d2/distance)*y[i]+(d1/distance)*y[j]
        out_X.append(point);out_y.append(target)
    return np.asarray(out_X),np.asarray(out_y)

def prepare_data(source_dir, output_dir, uci_zip=None):
    source_dir,output_dir=Path(source_dir),Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    raw=Path(uci_zip).read_bytes() if uci_zip else urlopen(UCI_URL,timeout=60).read()
    assert hashlib.sha256(raw).hexdigest()==UCI_SHA256,'Fonte UCI mudou: auditar antes de usar.'
    z=zipfile.ZipFile(BytesIO(raw));content=z.read(next(n for n in z.namelist() if n.endswith('.dat')))
    original=pd.read_csv(BytesIO(content),sep=chr(9),header=None)
    paths=[]; hash_groups={};names=[];group_counts={}
    for name in base.DATASETS:
        path=source_dir/(name+'.csv');frame=pd.read_csv(path)
        original_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if name=='airfoild':
            assert np.allclose(frame.iloc[:,1:],original.iloc[:,:5]),'Preditores UCI divergentes.'
            ratios=frame.iloc[:,0].to_numpy()/original.iloc[:,5].to_numpy()
            audit={'source_url':UCI_URL,'sha256':UCI_SHA256,'same_scale':int(np.isclose(ratios,1).sum()),
                   'multiplied_by_1000':int(np.isclose(ratios,1000).sum()),'raw_benchmark_sha256':original_sha}
            base.atomic_json(output_dir/'airfoil_source_audit.json',audit)
            frame.iloc[:,0]=original.iloc[:,5].to_numpy()
        target=output_dir/(name+'.csv');frame.to_csv(target,index=False);paths.append(target);names.append(name)
        group_counts[name]=int(len(np.unique(predictor_groups(frame.iloc[:,1:]))))
        for key,values in [('predictors',frame.iloc[:,1:]),('target',frame.iloc[:,:1])]:
            # Identidade exata de valores/ordem é evidência de dependência, não independência das outras bases.
            arr=np.ascontiguousarray(values.to_numpy(dtype=float))
            digest=hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest()
            hash_groups.setdefault((key,digest),[]).append(name)
    groups=[g for g in hash_groups.values() if len(g)>1]
    family={n:n for n in names}
    for group in groups:
        labels={family[n] for n in group};label=min(labels)
        for n in names:
            if family[n] in labels:family[n]=label
    base.atomic_json(output_dir/'source_manifest.json',{'benchmark_commit':base.SOURCE_COMMIT,
        'uci_sha256':UCI_SHA256,'sha256':{p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'exact_value_dependency_groups':groups,'family_map':family,'predictor_group_counts':group_counts,
        'warning':'Agrupamento mínimo por identidade exata; não garante independência entre famílias.'})
    (output_dir/'uci_airfoil_original.zip').write_bytes(raw)
    return paths

def validation_score(y,pred,relevance):
    phi=relevance(y);error=(pred-y)/relevance.scale
    return float(np.mean(phi*error**2)) if phi.sum()>1e-12 else float(np.mean(np.abs(error)))

def choose_grid(rows,prefer):
    best=min(row['score'] for row in rows)
    tied=[row for row in rows if np.isclose(row['score'],best,rtol=1e-10,atol=1e-12)]
    return min(tied,key=lambda row:prefer(row['value']))['value']

def stack_weights(pred,y,relevance,penalty):
    M=pred.shape[1];u=np.full(M,1/M)
    P=(pred-relevance.center)/relevance.scale;target=(y-relevance.center)/relevance.scale
    phi=relevance(y);zero_phi=bool(phi.sum()<=1e-12)
    if zero_phi:phi=np.ones(len(y))
    reference=max(float(np.mean(phi*(P.mean(axis=1)-target)**2)),1e-12)
    gram=P.T@(phi[:,None]*P)/(len(y)*reference)
    linear=P.T@(phi*target)/(len(y)*reference)
    def objective(w):return float(w@gram@w-2*linear@w+penalty*np.sum((w-u)**2))
    def gradient(w):return 2*(gram@w-linear+penalty*(w-u))
    result=minimize(objective,u,jac=gradient,method='SLSQP',bounds=[(0,1)]*M,
                    constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(M)}],
                    options={'maxiter':500,'ftol':1e-10})
    if not result.success:raise RuntimeError('Otimização convexa: '+result.message)
    weights=np.maximum(result.x,0);weights/=weights.sum()
    return weights,{'success':bool(result.success),'iterations':int(result.nit),'zero_meta_relevance':zero_phi}

class ControlledSelector:
    def __init__(self,config,seed):self.config,self.seed=config,seed
    def features(self,X):
        batches=list(self.pool.feature_batches(X))
        return tuple(np.concatenate([b[i] for b in batches]) for i in range(3))
    def components(self,X):
        f,p,mae=self.features(X)
        proba=base.DynamicRegression.competent_probability(self.classifier,f.reshape(-1,f.shape[-1])).reshape(p.shape)
        transformed=self.pool.preprocessor.transform(X)
        neighbors=self.pool.feature_neighbors.kneighbors(transformed,return_distance=False)
        error=(self.pool.errors[neighbors]/self.relevance.scale)**2
        phi=self.relevance(self.y_dsel)[neighbors]
        denom=phi.sum(axis=1)
        local=np.sum(phi[:,:,None]*error,axis=1)/np.maximum(denom[:,None],1e-30)
        local[denom<=1e-12]=error[denom<=1e-12].mean(axis=1)
        weights=1/(self.config.inverse_error_epsilon**2+local)
        weights/=weights.sum(axis=1,keepdims=True)
        return {'pool':p,'probability':proba,'local_mae':mae,'local_weights':weights}
    def fit(self,X,y,parts):
        c=self.config;p,d,m,v=[parts[n] for n in ['pool','dsel','meta','validation']]
        self.pool=base.DynamicRegression(c,self.seed).fit_pool(X.iloc[p],y[p],X.iloc[d],y[d])
        self.relevance=self.pool.relevance;self.y_dsel=y[d]
        features,pred,_=self.features(X.iloc[m])
        labels=(np.abs(pred-y[m,None])/self.relevance.scale<=c.competence_tau).astype(int).ravel()
        weights=np.repeat(1+c.relevance_lambda*self.relevance(y[m]),c.pool_size)
        self.classifier=RandomForestClassifier(n_estimators=c.meta_trees,max_depth=8,min_samples_leaf=c.meta_min_leaf,
                                              n_jobs=c.n_jobs,random_state=self.seed).fit(features.reshape(-1,features.shape[-1]),labels,sample_weight=weights)
        self.meta_positive_fraction=float(labels.mean())
        validation=self.components(X.iloc[v]);P=validation['pool']
        threshold_grid=[{'value':t,'score':validation_score(y[v],previous.selection_from_probability(P,validation['probability'],t)[0],self.relevance)} for t in c.thresholds]
        self.threshold=choose_grid(threshold_grid,lambda t:(abs(t-.5),t))
        alpha_grid=[{'value':a,'score':validation_score(y[v],(P*(a*validation['local_weights']+(1-a)/c.pool_size)).sum(axis=1),self.relevance)} for a in c.alphas]
        self.alpha=choose_grid(alpha_grid,lambda a:a)
        stack_grid=[];stack_solutions={};optimizers={}
        for penalty in c.stack_penalties:
            w,info=stack_weights(pred,y[m],self.relevance,penalty);stack_solutions[penalty]=w;optimizers[penalty]=info
            stack_grid.append({'value':penalty,'score':validation_score(y[v],P@w,self.relevance)})
        self.penalty=choose_grid(stack_grid,lambda p:-p);self.stack=stack_solutions[self.penalty]
        self.best=int(np.argmin([validation_score(y[v],P[:,i],self.relevance) for i in range(c.pool_size)]))
        self.choices={'threshold':self.threshold,'alpha':self.alpha,'stack_penalty':self.penalty,'best_member':self.best,
                      'threshold_grid':threshold_grid,'alpha_grid':alpha_grid,'stack_grid':stack_grid,
                      'stack_optimizer':optimizers,'n_validation':len(v),'rare_validation':int((self.relevance(y[v])>=c.relevance_threshold).sum())}
        self.validation=self.predict_components(validation)
        return self
    def predict_components(self,trace):
        P=trace['pool'];M=P.shape[1];weights={'pool_mean':np.full(P.shape,1/M)};masks={};fallbacks={}
        for name,t in [('meta_relevance_fixed',.5),('meta_relevance_tuned',self.threshold)]:
            _,mask,fallback,w=previous.selection_from_probability(P,trace['probability'],t)
            weights[name]=w;masks[name]=mask;fallbacks[name]=fallback
        selected=trace['local_mae']<=trace['local_mae'].mean(axis=1,keepdims=True)
        weights['local_mean_selection']=selected/selected.sum(axis=1,keepdims=True)
        weights['local_sera_shrink']=self.alpha*trace['local_weights']+(1-self.alpha)/M
        weights['static_sera_stack']=np.broadcast_to(self.stack,P.shape).copy()
        for name in WEIGHT_METHODS:
            masks.setdefault(name,weights[name]>0);fallbacks.setdefault(name,np.zeros(len(P),bool))
        predictions={name:(P*w).sum(axis=1) for name,w in weights.items()}
        predictions['pool_mean']=P.mean(axis=1)
        predictions['single_best_val']=P[:,self.best]
        predictions['local_mae']=P[np.arange(len(P)),trace['local_mae'].argmin(axis=1)]
        return {**trace,'weights':weights,'masks':masks,'fallbacks':fallbacks,'predictions':predictions}
    def predict_trace(self,X):return self.predict_components(self.components(X))

def fit_rf(X,y,test,c,seed,weights=None):
    model=RandomForestRegressor(n_estimators=c.rf_trees,min_samples_leaf=2,n_jobs=c.n_jobs,random_state=seed)
    model.fit(X,y,sample_weight=weights)
    return model.predict(test)

def resample_training(X,y,relevance,method,seed,threshold):
    phi=relevance(y)
    info={'method':method,'n_before':len(y),'n_rare_before':int((phi>=threshold).sum()),'identity':False}
    if method=='wercs':
        if phi.sum()<=1e-12 or np.sum(1-phi)<=1e-12:
            new_X,new_y=X,y;info.update(identity=True,reason='relevância degenerada')
        else:new_X,new_y=resreg.wercs(X,y,phi,over=.5,under=.5,noise=False,random_state=seed)
    else:
        rare=y[phi>=threshold];median=np.median(y)
        sizes=[int((rare<median).sum()),int((rare>=median).sum())];nonzero=[n for n in sizes if n]
        if not nonzero or min(nonzero)<2 or len(rare)>=len(y)/2:
            new_X,new_y=X,y;info.update(identity=True,reason='SMOTER inaplicável: cauda singleton, sem raros ou maioria rara',rare_tail_sizes=sizes)
        else:
            k=min(5,min(nonzero)-1);info['k']=k
            module=importlib.import_module(resreg.smoter.__module__)
            with patch.object(module,'smoter_interpolate',interpolate_guard):
                new_X,new_y=resreg.smoter(X,y,phi,relevance_threshold=threshold,k=k,over='balance',random_state=seed)
            info['zero_distance_adapter']=True
    new_X,new_y=np.asarray(new_X,dtype=float),np.asarray(new_y,dtype=float)
    if not len(new_y) or not np.isfinite(new_X).all() or not np.isfinite(new_y).all():raise ValueError('Reamostragem produziu dados inválidos.')
    if method=='smoter' and (new_y.min()<y.min()-1e-10 or new_y.max()>y.max()+1e-10):raise ValueError('SMOTER extrapolou alvos do treino.')
    info.update(n_after=len(new_y),n_rare_after=int((relevance(new_y)>=threshold).sum()),
                resampled_sha256=hashlib.sha256(new_X.tobytes()+new_y.tobytes()).hexdigest())
    return new_X,new_y,info

def baselines(X,y,parts,test_trace,selector,c,seed):
    p=parts['pool'];train=np.sort(np.concatenate([parts[n] for n in ['pool','dsel','meta','validation']]))
    test=parts['test'];pred={};info={};times={}
    for budget,ids in [('pool',p),('full',train)]:
        started=time.perf_counter()
        prep=selector.pool.preprocessor if budget=='pool' else base.fit_preprocessor(X.iloc[ids])
        data,query=prep.transform(X.iloc[ids]),prep.transform(X.iloc[test])
        if hasattr(data,'toarray'):data=data.toarray();query=query.toarray()
        data=np.asarray(data);query=np.asarray(query)
        pred['rf_'+budget]=fit_rf(data,y[ids],query,c,seed)
        pred['rf_relevance_'+budget]=fit_rf(data,y[ids],query,c,seed,1+c.relevance_lambda*selector.relevance(y[ids]))
        if budget=='full':
            rng=np.random.default_rng(seed);pool=[]
            for _ in range(c.pool_size):
                rows=rng.integers(0,len(ids),len(ids))
                model=DecisionTreeRegressor(max_depth=c.tree_depth,min_samples_leaf=c.tree_min_leaf,random_state=int(rng.integers(0,2**31-1)))
                model.fit(data[rows],y[ids][rows]);pool.append(model.predict(query))
            pred['bagging_full']=np.mean(pool,axis=0)
            for method in ['wercs','smoter']:
                new_X,new_y,report=resample_training(data,y[ids],selector.relevance,method,seed,c.relevance_threshold)
                pred['rf_'+method+'_full']=fit_rf(new_X,new_y,query,c,seed);info[method]=report
        times[budget+'_baselines']=time.perf_counter()-started
    return pred,info,times

def diagnostics(y,trace,relevance,c):
    truth=np.abs(trace['pool']-y[:,None])/relevance.scale<=c.competence_tau
    rows=[]
    for group,ids in [('all',np.ones(len(y),bool)),('rare',relevance(y)>=c.relevance_threshold)]:
        for method in ['meta_relevance_fixed','meta_relevance_tuned']:
            actual=truth[ids];selected=trace['masks'][method][ids];n_pred=int(selected.sum());n_true=int(actual.sum());tp=int((actual&selected).sum())
            rows.append({'group':group,'method':method,'n_queries':int(ids.sum()),'predicted_positive':n_pred,'actual_positive':n_true,
                         'true_positive':tp,'precision':tp/n_pred if n_pred else None,'recall':tp/n_true if n_true else None,
                         'fallback_queries':int(trace['fallbacks'][method][ids].sum()),'no_competent_queries':int((~actual.any(axis=1)).sum())})
    return truth,rows

def frame_and_arrays(indices,y,trace,relevance,c):
    truth,_=diagnostics(y,trace,relevance,c)
    frame=pd.DataFrame({'row_index':indices,'y_true':y,'phi':relevance(y),'n_true_competent':truth.sum(axis=1),**trace['predictions']})
    frame['oracle_convex']=np.clip(y,trace['pool'].min(axis=1),trace['pool'].max(axis=1))
    arrays={'pool_predictions':trace['pool'],'probability_relevance':trace['probability'],'local_weights':trace['local_weights'],'local_mae':trace['local_mae']}
    for method in WEIGHT_METHODS:
        frame['fallback__'+method]=trace['fallbacks'][method]
        frame['effective_members__'+method]=1/(trace['weights'][method]**2).sum(axis=1)
        arrays['weights__'+method]=trace['weights'][method];arrays['mask__'+method]=trace['masks'][method]
    return frame,arrays

def run_fold(X,y,train,test,c,fold):
    started=time.perf_counter();groups=predictor_groups(X);parts=grouped_partition(train,groups,c.seed+1000+fold);parts['test']=np.sort(test)
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(len(y)))
    names=list(parts)
    for i,name in enumerate(names):
        for other in names[i+1:]:assert not np.intersect1d(groups[parts[name]],groups[parts[other]]).size,'Mesmo X em papéis distintos.'
    fitted=time.perf_counter();selector=ControlledSelector(c,c.seed+fold).fit(X,y,parts);fit_seconds=time.perf_counter()-fitted
    trace=selector.predict_trace(X.iloc[parts['test']])
    extra,resampling,timings=baselines(X,y,parts,trace,selector,c,c.seed+fold);trace['predictions'].update(extra)
    test_frame,test_arrays=frame_and_arrays(parts['test'],y[parts['test']],trace,selector.relevance,c)
    val_frame,val_arrays=frame_and_arrays(parts['validation'],y[parts['validation']],selector.validation,selector.relevance,c)
    if not all(np.isfinite(test_frame[n]).all() for n in METHODS):raise ValueError('Predição inválida.')
    metrics={n:base.evaluate(y[parts['test']],test_frame[n].to_numpy(),selector.relevance,c.relevance_threshold) for n in METHODS}
    _,competence=diagnostics(y[parts['test']],trace,selector.relevance,c)
    report={'fold':fold,'seed':c.seed,'metrics':metrics,'choices':selector.choices,'competence':competence,
            'resampling':resampling,'relevance':selector.relevance.metadata(),'sizes':{n:len(v) for n,v in parts.items()},
            'group_counts':{n:int(len(np.unique(groups[v]))) for n,v in parts.items()},
            'rare_counts':{n:int((selector.relevance(y[v])>=c.relevance_threshold).sum()) for n,v in parts.items()},
            'timings':{**timings,'selector_fit':fit_seconds,'total':time.perf_counter()-started},
            'meta_positive_fraction':selector.meta_positive_fraction}
    return report,test_frame,test_arrays,val_frame,val_arrays,parts

def save_fold(folder,values):
    report,test_frame,test_arrays,val_frame,val_arrays,parts=values;folder.mkdir(parents=True,exist_ok=True)
    for name,frame,arrays in [('test',test_frame,test_arrays),('validation',val_frame,val_arrays)]:
        tmp=folder/(name+'.tmp.csv.gz');frame.to_csv(tmp,index=False,compression='gzip');tmp.replace(folder/(name+'.csv.gz'))
        np.savez_compressed(folder/(name+'_arrays.npz'),**arrays)
    np.savez_compressed(folder/'splits.npz',**parts)
    base.atomic_json(folder/'result.json',report)

def run_suite(paths,output_dir,c,max_folds=None):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    frozen={**protocol(c),'versions':versions(),'selected_datasets':[Path(p).stem for p in paths]}
    base.atomic_json(output/'protocol_before_execution.json',frozen)
    rows=[];failures=[];resampling=[]
    for path in paths:
        path=Path(path);X,y,target=base.load_dataset(path)
        info={'protocol':frozen,'dataset':path.stem,'target':target,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        key=json.loads(json.dumps(info));key['protocol'].pop('selected_datasets')
        run_id=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]
        run=output/path.stem/run_id;base.atomic_json(run/'run.json',info)
        groups=predictor_groups(X)
        for seed in c.outer_seeds:
            config=replace(c,seed=seed)
            for fold,(train,test) in enumerate(GroupKFold(n_splits=c.n_splits,shuffle=True,random_state=seed).split(X,groups=groups)):
                if max_folds is not None and fold>=max_folds:break
                folder=run/f'seed_{seed}'/f'fold_{fold:03d}';marker=folder/'result.json'
                required=['test.csv.gz','test_arrays.npz','validation.csv.gz','validation_arrays.npz','splits.npz']
                try:
                    if marker.exists() and all((folder/name).exists() for name in required):report=json.loads(marker.read_text());status='retomado'
                    else:
                        values=run_fold(X,y,train,test,config,fold);save_fold(folder,values);report=values[0];status='calculado'
                    for method,metrics in report['metrics'].items():rows.append({'dataset':path.stem,'run_id':run_id,'seed':seed,'fold':fold,'method':method,**metrics})
                    for method,metadata in report['resampling'].items():resampling.append({'dataset':path.stem,'seed':seed,'fold':fold,**metadata})
                    print(f'{path.stem} | seed {seed} | fold {fold+1}/{c.n_splits}: {status}',flush=True)
                except Exception as exc:
                    item={'dataset':path.stem,'seed':seed,'fold':fold,'error':str(exc),'traceback':traceback.format_exc()};failures.append(item)
                    base.atomic_json(folder/'error.json',item);print(f'FALHA {path.stem} seed {seed} fold {fold}: {exc}',flush=True)
                # Checkpoints e consolidação por fold: um erro posterior não apaga resultados prévios.
                pd.DataFrame(rows).to_csv(output/'results_current.csv',index=False)
                pd.DataFrame(resampling).to_csv(output/'resampling_current.csv',index=False)
                base.atomic_json(output/'failures_current.json',failures)
    print(f'CONCLUÍDOS {len(rows)//len(METHODS)} folds; FALHAS {len(failures)}.',flush=True)
    return pd.DataFrame(rows),failures
