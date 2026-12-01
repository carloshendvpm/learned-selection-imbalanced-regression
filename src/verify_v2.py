"""Auditoria independente dos artefatos da rodada v2, sem reestimar modelos."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import meta_des_v2 as v2


def verify(root, source=None):
    root=Path(root)
    protocol=json.loads((root/'protocol_current.json').read_text())
    results=pd.read_csv(root/'results_current.csv')
    config=v2.V2Config(**{**protocol['config'], 'thresholds':tuple(protocol['config']['thresholds']), 'topk':tuple(protocol['config']['topk'])})
    records=[]
    for dataset, run_id in results[['dataset','run_id']].drop_duplicates().itertuples(index=False):
        folder=root/dataset/run_id
        info=json.loads((folder/'run.json').read_text())
        assert info['protocol']['code_sha256']==protocol['code_sha256']
        if source:
            path=Path(source)/(dataset+'.csv')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==info['dataset_sha256']
        for fold in sorted(results.loc[results.dataset==dataset,'fold'].unique()):
            path=folder/f'fold_{fold:03d}'
            report=json.loads((path/'result.json').read_text())
            scale=report['relevance']['scale']
            val=pd.read_csv(path/'validation.csv.gz'); arr=np.load(path/'validation_arrays.npz')
            phi=val.phi.to_numpy(); y=val.y_true.to_numpy()
            def score(pred):
                err=(pred-y)/scale
                return float(np.mean(phi*err**2)) if phi.sum()>1e-12 else float(np.mean(np.abs(err)))
            grid=[]
            for threshold in config.thresholds:
                pred,*_=v2.selection_from_probability(arr['pool_predictions'],arr['probability_relevance'],threshold)
                grid.append((score(pred),abs(threshold-.5),threshold))
            expected_threshold=min(grid)[2]
            grid_k=[]
            for k in sorted(set(min(k,config.pool_size) for k in config.topk)):
                pred,*_=v2.topk_selection(arr['pool_predictions'],arr['predicted_error'],k)
                grid_k.append((score(pred),-k,k))
            expected_k=min(grid_k)[2]
            choice=report['validation_choices']
            assert choice['chosen_threshold']==expected_threshold
            assert choice['chosen_k']==expected_k
            expected_best=int(np.argmin([score(arr['pool_predictions'][:,i]) for i in range(config.pool_size)]))
            assert choice['best_member']==expected_best
            frame=pd.read_csv(path/'test.csv.gz'); arr=np.load(path/'test_arrays.npz')
            for method,proba,threshold in [('meta_uniform_fixed','probability_uniform',.5),('meta_relevance_fixed','probability_relevance',.5),('meta_relevance_tuned','probability_relevance',expected_threshold)]:
                pred,mask,fallback,weights=v2.selection_from_probability(arr['pool_predictions'],arr[proba],threshold)
                np.testing.assert_array_equal(mask,arr[f'mask__{method}'])
                np.testing.assert_allclose(pred,frame[method],atol=1e-8,rtol=1e-10)
                np.testing.assert_array_equal(fallback,frame[f'fallback__{method}'])
                np.testing.assert_allclose(weights,arr[f'weights__{method}'])
            pred,mask,_,weights=v2.topk_selection(arr['pool_predictions'],arr['predicted_error'],expected_k)
            np.testing.assert_allclose(pred,frame.meta_error_topk,atol=1e-8,rtol=1e-10)
            np.testing.assert_array_equal(mask,arr['mask__meta_error_topk'])
            w=1/(config.inverse_error_epsilon+arr['predicted_error']); w/=w.sum(axis=1,keepdims=True)
            np.testing.assert_allclose(w,arr['weights__meta_error_weighted'])
            np.testing.assert_allclose((w*arr['pool_predictions']).sum(axis=1),frame.meta_error_weighted,atol=1e-8,rtol=1e-10)
            truth=np.abs(arr['pool_predictions']-frame.y_true.to_numpy()[:,None])/scale<=config.competence_tau
            np.testing.assert_array_equal(truth.sum(axis=1),frame.n_true_competent)
            for method in v2.METHODS+v2.ORACLES:
                error=frame[method]-frame.y_true
                sera=float(np.mean(frame.phi*error**2)/scale**2)
                recorded=(report['metrics'] if method in v2.METHODS else report['oracle_metrics'])[method]
                np.testing.assert_allclose(sera,recorded['sera_scaled'],atol=1e-9,rtol=1e-10)
            records.append({'dataset':dataset,'fold':int(fold),'threshold_validated':True,'topk_validated':True,'predictions_reconstructed':True,'metrics_recomputed':True,'source_hash_validated':bool(source)})
    audit=pd.DataFrame(records);audit.to_csv(root/'independent_audit.csv',index=False)
    print(f'Auditoria independente: {len(audit)} folds sem divergências.')
    return audit

if __name__=='__main__':
    import sys
    verify(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
