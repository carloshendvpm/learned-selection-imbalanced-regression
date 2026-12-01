"""Pesos condicionais por SERA com especialistas RF e históricos honestos.

Adaptação experimental inspirada em META-DES.W; não implementação oficial.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from itertools import combinations
import hashlib
import importlib.metadata
import json
import time
import traceback

import numpy as np
import pandas as pd
import resreg
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

import meta_des_experiments as base

EXPERTS = ['rf_full', 'rf_relevance_full', 'rf_ro_full', 'rf_wercs_full']
METHODS = EXPERTS + ['pool_mean', 'single_best_val', 'static_sera_raw',
                     'static_guarded', 'dynamic_sera', 'dynamic_sera_hardness']
BASE_FEATURES = ['local_mae', 'local_mse', 'local_sera', 'local_signed_bias',
                 'deviation_from_pool', 'query_pool_spread', 'relative_prediction',
                 'neighbor_distance']
HARD_FEATURES = ['historical_hardness', 'historical_hardness_spread']
CODE_HASH = hashlib.sha256(Path(__file__).read_bytes() + Path(base.__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class V4Config:
    n_splits: int = 5
    outer_seeds: tuple = (101,)
    crossfit_splits: int = 3
    validation_fraction: float = .2
    rf_trees: int = 100
    rf_min_leaf: int = 2
    relevance_lambda: float = 4.
    relevance_threshold: float = .8
    neighbors: int = 7
    gate_penalties: tuple = (.01, .1, 1.)
    gate_prior_smoothing: float = .1
    alphas: tuple = (0., .5, 1.)
    max_iter: int = 300
    n_jobs: int = 2

    def __post_init__(self):
        if min(self.n_splits, self.crossfit_splits) < 3:
            raise ValueError('São necessários >=3 folds para históricos de dois folds excluídos.')
        if self.rf_trees < 1 or self.neighbors < 1 or self.max_iter < 1:
            raise ValueError('Tamanhos devem ser positivos.')
        if not .05 <= self.validation_fraction <= .4:
            raise ValueError('Fração de validação fora do intervalo declarado.')
        if not self.outer_seeds or len(set(self.outer_seeds)) != len(self.outer_seeds):
            raise ValueError('Sementes ausentes ou repetidas.')
        if not self.gate_penalties or any(p <= 0 for p in self.gate_penalties):
            raise ValueError('O gate exige regularização positiva.')
        if not 0 < self.gate_prior_smoothing <= 1:
            raise ValueError('Suavização positiva evita excluir especialistas na inicialização.')
        if not self.alphas or any(not 0 <= a <= 1 for a in self.alphas) or 0. not in self.alphas:
            raise ValueError('Alphas inválidos; incluir zero como controle estático.')


def protocol(config):
    return {'version': 'v4.1', 'code_sha256': CODE_HASH, 'config': asdict(config),
            'experts': EXPERTS, 'methods': METHODS,
            'primary_candidate': 'dynamic_sera', 'primary_reference': 'static_guarded',
            'primary_metric': 'sera_scaled',
            'scope': 'Exploratório: as mesmas 30 bases já foram examinadas. Sem confirmação independente.',
            'data': 'Fontes fixas da V3, Airfoil UCI canônico; grupos por preditores idênticos.',
            'relevance': 'PCHIP exploratória preservada para controle entre métodos; não equivale à função IRon. Ajustada só no treino de seleção e congelada até a avaliação externa.',
            'inner_validation': '20% dos grupos externos retidos. Nenhum alvo de validação entra nas features OOF ou nos ajustes candidatos. Configurações escolhidas só nessa validação.',
            'crossfit': 'K=3 por grupos: cabeça consulta exclui seu fold; cada banco histórico usa modelo que exclui simultaneamente fold da consulta e fold histórico. Modelos por pares não ordenados são compartilhados.',
            'refit': 'Após escolha, quatro especialistas são reajustados em todo treino externo. Gate mantém ajuste feito nos 80% internos; banco final OOF usa todo treino externo. Diferenças de tamanho entre treino OOF e refit são registradas.',
            'specialists': 'RF 100 árvores min_leaf2. Ponderado usa 1+4phi. RO replica raros até paridade, sem interpolar. WERCS resreg0.2 over=.5 under=.5 noise=False. Reamostragem somente no treino de cada ajuste.',
            'gate': 'Escores lineares com inclinações e interceptos por especialista; softmax. 36 parâmetros sem hardness e 44 com hardness. Prior (1-eps)*estático+eps/M, eps=.1 fixo, evita aprisionamento quando peso estático é zero. Otimização conjunta da SERA normalizada pela SERA estática no meta-treino; regularização L2 ao logit do prior.',
            'static': 'Pesos convexos globais por SERA OOF, sem penalidade adicional. static_guarded escolhe RF ou estático na mesma validação.',
            'conservative_choice': 'Empates rtol1e-10/atol1e-12 preferem RF, estático, menor alpha e maior penalidade. Zero relevância na seleção usa MSE normalizado e é registrado.',
            'hardness': 'Ablação própria: média e desvio de h=mean(error_normalizado²)/(1+mean(error_normalizado²)) nos vizinhos históricos honestos. Não é reprodução da fórmula InHaR.',
            'features': BASE_FEATURES + HARD_FEATURES,
            'statistics': 'Agregação por dataset/semente e dataset; sensibilidade de famílias mínimas da V3. Comparações e Holm definidos em analyze_v4.py.',
            'practical_progression': 'Diagnosticar efeito vs mesmo pool estático e RF; não atribuir ganho do pool ao gate. Sem nova busca após consultar teste.',
            'practical_screen': {'wins_vs_static_guarded': 18, 'median_sera_gain_vs_static_pct': 2.,
                                 'median_rare_mae_degradation_max_pct': 0.,
                                 'median_sera_gain_vs_rf_must_be_positive': True,
                                 'note': 'Triagem prática exploratória, não padrão científico universal; significância pareada corrigida é reportada separadamente.'},
            'references': ['https://www.cin.ufpe.br/~gdcc/papers/2015-ijcnn-cruz.pdf',
                           'https://arxiv.org/abs/2206.09991',
                           'https://arxiv.org/html/2607.20173v1']}


def groups_for(X):
    a = X.to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError('Revisar preditores ausentes/infinitos antes de agrupar.')
    return np.unique(a, axis=0, return_inverse=True)[1]


def fold_ids(X, config, seed):
    groups = groups_for(X)
    assignment = np.full(len(X), -1, dtype=int)
    for k, (_, held) in enumerate(GroupKFold(n_splits=config.crossfit_splits, shuffle=True,
                                             random_state=seed).split(X, groups=groups)):
        assignment[held] = k
    assert (assignment >= 0).all()
    return assignment


def ro_indices(y, relevance, config, seed):
    rare = np.flatnonzero(relevance(y) >= config.relevance_threshold)
    normal = len(y) - len(rare)
    if not len(rare) or normal <= len(rare):
        return np.arange(len(y)), 'sem raros ou raros já majoritários'
    extra = np.random.default_rng(seed).choice(rare, normal - len(rare), replace=True)
    return np.r_[np.arange(len(y)), extra], None


class ExpertPool:
    """Um ajuste de quatro pipelines, reutilizado por todas as regras de combinação."""
    def __init__(self, config, seed):
        self.config, self.seed = config, seed

    def fit(self, X, y):
        c = self.config
        self.relevance = base.PilotRelevance(y)
        self.preprocessor = base.fit_preprocessor(X)
        data = np.asarray(self.preprocessor.transform(X), dtype=float)
        self.models, self.sampling = [], []
        phi = self.relevance(y)
        for name in EXPERTS:
            sampled_X, sampled_y, weight = data, y, None
            info = {'method': name, 'n_before': len(y), 'identity': False}
            if name == 'rf_relevance_full':
                weight = 1 + c.relevance_lambda * phi
            elif name == 'rf_ro_full':
                ids, reason = ro_indices(y, self.relevance, c, self.seed)
                sampled_X, sampled_y = data[ids], y[ids]
                info.update(identity=reason is not None, reason=reason)
            elif name == 'rf_wercs_full':
                if phi.sum() < 1e-12 or (1 - phi).sum() < 1e-12:
                    info.update(identity=True, reason='relevância degenerada')
                else:
                    sampled_X, sampled_y = resreg.wercs(data, y, phi, over=.5, under=.5,
                                                       noise=False, random_state=self.seed)
            sampled_X, sampled_y = np.asarray(sampled_X), np.asarray(sampled_y)
            if not len(sampled_y) or not np.isfinite(sampled_X).all() or not np.isfinite(sampled_y).all():
                raise ValueError('Especialista recebeu reamostragem inválida.')
            model = RandomForestRegressor(n_estimators=c.rf_trees, min_samples_leaf=c.rf_min_leaf,
                                          random_state=self.seed, n_jobs=c.n_jobs)
            model.fit(sampled_X, sampled_y, sample_weight=weight)
            self.models.append(model)
            info.update(n_after=len(sampled_y), sha256=hashlib.sha256(
                sampled_X.tobytes() + sampled_y.tobytes()).hexdigest())
            self.sampling.append(info)
        return self

    def predict(self, X):
        data = self.preprocessor.transform(X)
        return np.column_stack([model.predict(data) for model in self.models])


def meta_features(X_history, y_history, bank, X_query, predictions, relevance, config):
    """O único y aceito pertence ao histórico; não há argumento y_query."""
    prep = base.fit_preprocessor(X_history)
    history = prep.transform(X_history)
    query = prep.transform(X_query)
    k = min(config.neighbors, len(history))
    distances, ids = NearestNeighbors(n_neighbors=k).fit(history).kneighbors(query)
    # Peso geométrico; amostras coincidentes têm distância finita protegida.
    proximity = 1 / (1 + distances)
    proximity /= proximity.sum(axis=1, keepdims=True)
    errors = (bank - y_history[:, None]) / relevance.scale
    e = errors[ids]
    local_mae = (np.abs(e) * proximity[:, :, None]).sum(axis=1)
    local_mse = (e ** 2 * proximity[:, :, None]).sum(axis=1)
    local_bias = (e * proximity[:, :, None]).sum(axis=1)
    weighted = relevance(y_history)[ids] * proximity
    total = weighted.sum(axis=1, keepdims=True)
    weights = np.divide(weighted, total, out=proximity.copy(), where=total > 1e-12)
    local_sera = (e ** 2 * weights[:, :, None]).sum(axis=1)
    average = predictions.mean(axis=1, keepdims=True)
    spread = np.broadcast_to(predictions.std(axis=1, keepdims=True) / relevance.scale, predictions.shape)
    relative = (predictions - relevance.center) / relevance.scale
    distance = np.broadcast_to((distances * proximity).sum(axis=1, keepdims=True), predictions.shape)
    features = [local_mae, local_mse, local_sera, local_bias,
                (predictions - average) / relevance.scale, spread, relative, distance]
    squared = np.mean(errors ** 2, axis=1)
    hardness = squared / (1 + squared)
    mean_h = (hardness[ids] * proximity).sum(axis=1)
    sd_h = np.sqrt(((hardness[ids] - mean_h[:, None]) ** 2 * proximity).sum(axis=1))
    features += [np.broadcast_to(a[:, None], predictions.shape) for a in [mean_h, sd_h]]
    z = np.stack(features, axis=2)
    if not np.isfinite(z).all():
        raise ValueError('Meta-features não finitas.')
    return z


def honest_crossfit(X, y, config, seed):
    """Predições OOF e bancos que excluem os alvos de cada fold consultado.

    O modelo do par {a,b} é treinado no complemento de ambos e serve a dois
    bancos históricos, evitando ajustes duplicados sem alterar o isolamento.
    """
    assignment = fold_ids(X, config, seed)
    K, M = config.crossfit_splits, len(EXPERTS)
    predictions = np.empty((len(y), M))
    z = np.empty((len(y), M, len(BASE_FEATURES) + len(HARD_FEATURES)))
    banks = {q: np.full((len(y), M), np.nan) for q in range(K)}
    ledger = []
    for a, b in combinations(range(K), 2):
        train = np.flatnonzero((assignment != a) & (assignment != b))
        model = ExpertPool(config, seed + 100 + 13*a + b).fit(X.iloc[train], y[train])
        for query_fold, historical_fold in [(a, b), (b, a)]:
            historical = np.flatnonzero(assignment == historical_fold)
            banks[query_fold][historical] = model.predict(X.iloc[historical])
        ledger.append({'role': 'history_pair', 'excluded_folds': [a, b],
                       'n_train': len(train), 'sampling': model.sampling})
    for q in range(K):
        train, query = np.flatnonzero(assignment != q), np.flatnonzero(assignment == q)
        model = ExpertPool(config, seed + q).fit(X.iloc[train], y[train])
        predictions[query] = model.predict(X.iloc[query])
        assert np.isfinite(banks[q][train]).all()
        z[query] = meta_features(X.iloc[train], y[train], banks[q][train], X.iloc[query],
                                 predictions[query], model.relevance, config)
        ledger.append({'role': 'query_head', 'excluded_folds': [q],
                       'n_train': len(train), 'sampling': model.sampling})
    return predictions, z, assignment, ledger, np.stack([banks[q] for q in range(K)])


def ordinary_oof(X, y, config, seed):
    assignment = fold_ids(X, config, seed)
    bank = np.empty((len(y), len(EXPERTS)))
    ledger = []
    for q in range(config.crossfit_splits):
        train, held = np.flatnonzero(assignment != q), np.flatnonzero(assignment == q)
        model = ExpertPool(config, seed + q).fit(X.iloc[train], y[train])
        bank[held] = model.predict(X.iloc[held])
        ledger.append({'role': 'final_history_oof', 'excluded_folds': [q],
                       'n_train': len(train), 'sampling': model.sampling})
    return bank, assignment, ledger


def selection_weights(y, relevance):
    weights = relevance(y)
    if weights.sum() <= 1e-12:
        return np.ones(len(y)), 'normalized_mse_zero_relevance'
    return weights, 'sera_scaled'


def score(y, pred, relevance):
    weights, _ = selection_weights(y, relevance)
    return float(np.mean(weights * ((pred - y) / relevance.scale) ** 2))


def static_weights(P, y, relevance):
    target = (y - relevance.center) / relevance.scale
    pred = (P - relevance.center) / relevance.scale
    phi, _ = selection_weights(y, relevance)
    normalizer = max(float(np.mean(phi * (pred[:, 0] - target)**2)), 1e-8)
    def objective(w):
        error = pred @ w - target
        return float(np.mean(phi * error**2) / normalizer), 2*pred.T@(phi*error)/len(y)/normalizer
    result = minimize(objective, np.full(P.shape[1], 1/P.shape[1]), jac=True,
                      bounds=[(0., 1.)]*P.shape[1], constraints=[{'type': 'eq',
                      'fun': lambda w: w.sum()-1, 'jac': lambda w: np.ones_like(w)}],
                      method='SLSQP', options={'ftol': 1e-11, 'maxiter': 500})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Otimização estática falhou: '+str(result.message))
    w = np.maximum(result.x, 0); w /= w.sum()
    return w, {'success': bool(result.success), 'iterations': int(result.nit), 'loss': float(result.fun)}


def gate_objective(params, z, P, y, phi, initial_logits, penalty, normalizer):
    M, F = P.shape[1], z.shape[2]
    logits = initial_logits + params[:M] + np.einsum('nmf,mf->nm', z, params[M:].reshape(M, F))
    w = softmax(logits, axis=1)
    pred = (P*w).sum(axis=1)
    error = pred-y
    loss = np.mean(phi*error**2)/normalizer + penalty*np.dot(params, params)
    derivative = 2*phi[:, None]*error[:, None]*w*(P-pred[:, None])/len(y)/normalizer
    grad = np.r_[derivative.sum(axis=0), np.einsum('nm,nmf->mf', derivative, z).ravel()] + 2*penalty*params
    return float(loss), grad


class SeraGate:
    def __init__(self, penalty, hardness=False):
        self.penalty, self.hardness = penalty, hardness

    def transform(self, z):
        return np.clip((z[:, :, :len(self.mean)]-self.mean)/self.sd, -5, 5)

    def fit(self, z, P, y, relevance, initial, config):
        F = len(BASE_FEATURES) + (len(HARD_FEATURES) if self.hardness else 0)
        selected = z[:, :, :F]
        self.mean = selected.mean(axis=(0, 1)); self.sd = selected.std(axis=(0, 1))
        self.sd = np.where(self.sd > 1e-8, self.sd, 1.)
        inputs = self.transform(z)
        phi, loss_name = selection_weights(y, relevance)
        target = (y-relevance.center)/relevance.scale
        pred = (P-relevance.center)/relevance.scale
        prior = (1-config.gate_prior_smoothing)*initial+config.gate_prior_smoothing/P.shape[1]
        self.initial_logits = np.log(prior)
        start = np.zeros(P.shape[1]*(1+F))
        normalizer = max(float(np.mean(phi*(pred@initial-target)**2)), 1e-8)
        result = minimize(gate_objective, start, args=(inputs, pred, target, phi,
            self.initial_logits, self.penalty, normalizer), jac=True, method='L-BFGS-B',
            options={'maxiter': config.max_iter, 'ftol': 1e-11, 'gtol': 1e-7})
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError('Otimização do gate falhou: '+str(result.message))
        self.params = result.x
        self.info = {'penalty': self.penalty, 'hardness': self.hardness,
                     'success': bool(result.success), 'iterations': int(result.nit),
                     'objective': float(result.fun), 'loss_name': loss_name,
                     'params': self.params.tolist(), 'mean': self.mean.tolist(),
                     'sd': self.sd.tolist(), 'initial_logits': self.initial_logits.tolist()}
        return self

    def weights(self, z):
        M = len(self.initial_logits)
        return softmax(self.initial_logits+self.params[:M]+
                       np.einsum('nmf,mf->nm', self.transform(z), self.params[M:].reshape(M, len(self.mean))), axis=1)


def choose(rows):
    best = min(r['score'] for r in rows)
    ties = [r for r in rows if np.isclose(r['score'], best, rtol=1e-10, atol=1e-12)]
    return min(ties, key=lambda r: (['rf', 'static', 'dynamic'].index(r['kind']),
                                  r.get('alpha', 0), -r.get('penalty', 0)))


class CrossfitSelector:
    def __init__(self, config, seed):
        self.config, self.seed = config, seed

    def fit(self, X, y):
        c = self.config
        groups = groups_for(X)
        a, v = next(GroupShuffleSplit(n_splits=1, test_size=c.validation_fraction,
                                     random_state=self.seed).split(X, groups=groups))
        a, v = np.sort(a), np.sort(v)
        if len(np.unique(groups[a])) < c.crossfit_splits:
            raise ValueError('Poucos grupos para o meta-treino honesto.')
        self.selection_rows, self.validation_rows = a, v
        self.relevance = base.PilotRelevance(y[a])
        P, z, assignment, ledger, banks = honest_crossfit(X.iloc[a], y[a], c, self.seed+100)
        self.static, self.static_info = static_weights(P, y[a], self.relevance)
        selection_pool = ExpertPool(c, self.seed+200).fit(X.iloc[a], y[a])
        Pv = selection_pool.predict(X.iloc[v])
        zv = meta_features(X.iloc[a], y[a], P, X.iloc[v], Pv, selection_pool.relevance, c)
        alternatives = [{'kind': 'rf', 'score': score(y[v], Pv[:, 0], self.relevance)},
                        {'kind': 'static', 'score': score(y[v], Pv@self.static, self.relevance)}]
        self.static_choice = choose(alternatives)
        self.best_expert = int(np.argmin([score(y[v], Pv[:, j], self.relevance) for j in range(len(EXPERTS))]))
        self.gates, self.choices, candidates = {}, {}, {}
        for hardness, name in [(False, 'dynamic_sera'), (True, 'dynamic_sera_hardness')]:
            candidate_rows = [dict(r) for r in alternatives]
            for penalty in c.gate_penalties:
                gate = SeraGate(penalty, hardness).fit(z, P, y[a], self.relevance, self.static, c)
                self.gates[(name, penalty)] = gate
                for alpha in c.alphas:
                    if alpha == 0:
                        continue
                    w = (1-alpha)*self.static + alpha*gate.weights(zv)
                    candidate_rows.append({'kind': 'dynamic', 'alpha': alpha, 'penalty': penalty,
                                           'score': score(y[v], (Pv*w).sum(axis=1), self.relevance)})
            self.choices[name] = dict(choose(candidate_rows))
            candidates[name] = candidate_rows
        self.training = {'P': P, 'z': z, 'assignment': assignment, 'validation_P': Pv,
                         'validation_z': zv, 'banks': banks}
        self.selection_ledger = ledger + [{'role': 'validation_head', 'n_train': len(a),
                                           'sampling': selection_pool.sampling}]
        self.report = {'static_weights': self.static.tolist(), 'static_optimizer': self.static_info,
                       'static_choice': self.static_choice, 'best_expert': self.best_expert,
                       'choices': self.choices, 'candidates': candidates,
                       'gates': {name: {str(p): self.gates[(name, p)].info for p in c.gate_penalties}
                                 for name in ['dynamic_sera', 'dynamic_sera_hardness']},
                       'n_selection': len(a), 'n_validation': len(v),
                       'rare_validation': int((self.relevance(y[v]) >= c.relevance_threshold).sum()),
                       'validation_loss': selection_weights(y[v], self.relevance)[1],
                       'relevance': self.relevance.metadata()}
        # Até aqui o refit e seu banco nunca foram usados para escolher parâmetros.
        self.final_bank, self.final_assignment, self.final_ledger = ordinary_oof(X, y, c, self.seed+300)
        self.pool = ExpertPool(c, self.seed+400).fit(X, y)
        self.history_X, self.history_y = X.copy(), y.copy()
        self.validation_trace = self.combine(Pv, zv)
        return self

    def combine(self, P, z):
        n, M = P.shape
        rf = np.zeros((n, M)); rf[:, 0] = 1
        static = np.broadcast_to(self.static, P.shape).copy()
        weights = {'pool_mean': np.full(P.shape, 1/M), 'static_sera_raw': static,
                   'static_guarded': rf if self.static_choice['kind'] == 'rf' else static}
        for name, row in self.choices.items():
            if row['kind'] == 'rf':
                weights[name] = rf
            elif row['kind'] == 'static':
                weights[name] = static
            else:
                weights[name] = (1-row['alpha'])*static + row['alpha']*self.gates[(name, row['penalty'])].weights(z)
        best = np.zeros_like(P); best[:, self.best_expert] = 1
        weights['single_best_val'] = best
        predictions = {name: (P*w).sum(axis=1) for name, w in weights.items()}
        predictions.update({name: P[:, j] for j, name in enumerate(EXPERTS)})
        return {'P': P, 'z': z, 'weights': weights, 'predictions': predictions}

    def predict_trace(self, X):
        P = self.pool.predict(X)
        z = meta_features(self.history_X, self.history_y, self.final_bank, X, P,
                          self.pool.relevance, self.config)
        return self.combine(P, z)


def run_fold(X, y, train, test, config, seed):
    start = time.perf_counter()
    model = CrossfitSelector(config, seed).fit(X.iloc[train], y[train])
    trace = model.predict_trace(X.iloc[test])
    metrics = {name: base.evaluate(y[test], trace['predictions'][name], model.relevance,
                                  config.relevance_threshold) for name in METHODS}
    frame = pd.DataFrame({'row_index': test, 'y_true': y[test], 'phi': model.relevance(y[test]),
                          **trace['predictions']})
    arrays = {'test_P': trace['P'], 'test_z': trace['z'], 'train_P': model.training['P'],
              'train_z': model.training['z'], 'validation_P': model.training['validation_P'],
              'validation_z': model.training['validation_z'], 'final_bank': model.final_bank,
              'historical_banks': model.training['banks']}
    for name, w in trace['weights'].items():
        arrays['weights__'+name] = w
    for name, w in model.validation_trace['weights'].items():
        arrays['validation_weights__'+name] = w
    splits = {'outer_train': train, 'test': test, 'selection': train[model.selection_rows],
              'validation': train[model.validation_rows],
              'selection_assignment': model.training['assignment'], 'final_assignment': model.final_assignment}
    report = {**model.report, 'metrics': metrics, 'seconds': time.perf_counter()-start,
              'rare_test': int((frame.phi >= config.relevance_threshold).sum()),
              'selection_ledger': model.selection_ledger, 'final_ledger': model.final_ledger,
              'final_sampling': model.pool.sampling,
              'final_relevance_for_features': model.pool.relevance.metadata(),
              'n_outer_train': len(train), 'n_test': len(test)}
    return report, frame, arrays, splits


def versions():
    return {**base.versions(), 'resreg': importlib.metadata.version('resreg')}


def run_suite(paths, output_dir, config, max_folds=None):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    frozen = {**protocol(config), 'versions': versions(), 'datasets': [Path(p).stem for p in paths]}
    if (output/'protocol_before_execution.json').exists():
        if json.loads((output/'protocol_before_execution.json').read_text()) != json.loads(json.dumps(frozen)):
            raise ValueError('Pasta pertence a outro protocolo/versões. Usar outra pasta.')
    else:
        base.atomic_json(output/'protocol_before_execution.json', frozen)
    rows, failures = [], []
    for path in paths:
        path = Path(path); X, y, target = base.load_dataset(path)
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        key = {'protocol': frozen, 'source_sha256': source_hash}
        run_id = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        run = output/path.stem/run_id
        base.atomic_json(run/'run.json', {'source_sha256': source_hash, 'target': target, 'run_id': run_id})
        groups = groups_for(X)
        for seed in config.outer_seeds:
            for fold, (train, test) in enumerate(GroupKFold(n_splits=config.n_splits, shuffle=True,
                                                random_state=seed).split(X, groups=groups)):
                if max_folds is not None and fold >= max_folds:
                    break
                folder = run/f'seed_{seed}'/f'fold_{fold:03d}'
                marker = folder/'result.json'
                try:
                    required = ['predictions.csv.gz', 'trace_arrays.npz', 'splits.npz']
                    if marker.exists() and all((folder/n).exists() for n in required):
                        report = json.loads(marker.read_text()); status = 'retomado'
                    else:
                        report, frame, arrays, splits = run_fold(X, y, train, test, config, seed+1000+fold)
                        folder.mkdir(parents=True, exist_ok=True)
                        frame.to_csv(folder/'predictions.csv.gz', index=False, compression='gzip')
                        np.savez_compressed(folder/'trace_arrays.npz', **arrays)
                        np.savez_compressed(folder/'splits.npz', **splits)
                        base.atomic_json(marker, report); status = 'calculado'
                    for name, values in report['metrics'].items():
                        rows.append({'dataset': path.stem, 'seed': seed, 'fold': fold,
                                     'run_id': run_id, 'method': name, **values})
                    print(f'{path.stem} | seed {seed} | fold {fold+1}/{config.n_splits}: {status}', flush=True)
                except Exception as error:
                    failures.append({'dataset': path.stem, 'seed': seed, 'fold': fold,
                                     'error': str(error), 'traceback': traceback.format_exc()})
                    base.atomic_json(folder/'error.json', failures[-1])
                    print(f'FALHA {path.stem}: {error}', flush=True)
                pd.DataFrame(rows).to_csv(output/'results_current.csv', index=False)
                base.atomic_json(output/'failures_current.json', failures)
    return pd.DataFrame(rows), failures
