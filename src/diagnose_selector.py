"""Diagnóstico descritivo das previsões existentes; não treina modelos."""

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

META_METHODS = ("meta_uniform", "meta_relevance")
LABELS = {"meta_uniform": "Meta-seleção uniforme", "meta_relevance": "Meta-seleção com relevância"}
TOLERANCE = 1e-10  # Na escala do alvo ajustada no treino do pool.


def exact_count(mean, denominator, name):
    value = float(mean) * denominator
    result = int(round(value))
    if not np.isclose(value, result, rtol=0, atol=1e-6):
        raise ValueError(f"{name} não corresponde a uma contagem inteira: {value}")
    return result


def fallback_bounds(unchanged, rare, fallback_count, absolute_pool_loss):
    """Limites identificáveis sem inventar a máscara de fallback por consulta."""
    equal_count = int(unchanged.sum())
    equal_rare = int((unchanged & rare).sum())
    if not 0 <= fallback_count <= equal_count:
        raise ValueError("Fallback incompatível com as previsões iguais ao pool.")
    losses = np.sort(absolute_pool_loss[unchanged])
    minimum = float(losses[:fallback_count].sum()) if fallback_count else 0.0
    maximum = float(losses[-fallback_count:].sum()) if fallback_count else 0.0
    return {
        "fallback_rare_lower": max(0, fallback_count - (equal_count - equal_rare)),
        "fallback_rare_upper": min(fallback_count, equal_rare),
        "fallback_abs_loss_normalized_lower": minimum,
        "fallback_abs_loss_normalized_upper": maximum,
    }


def diagnose_fold(frame, report, config, dataset, run_id, method):
    scale = float(report["relevance"]["scale"])
    n = len(frame)
    if scale <= 0 or not np.isfinite(scale) or n != report["sizes"]["test"]:
        raise ValueError("Escala ou tamanho de teste inválidos.")
    y = frame.y_true.to_numpy(float)
    phi = frame.phi.to_numpy(float)
    pool = frame.pool_mean.to_numpy(float)
    candidate = frame[method].to_numpy(float)
    if not np.isfinite(np.column_stack([y, phi, pool, candidate])).all():
        raise ValueError("Previsões ou alvos não finitos.")
    rare = phi >= config["relevance_threshold"]
    unchanged = np.abs(candidate - pool) <= TOLERANCE * scale
    changed = ~unchanged
    pool_abs = np.abs(pool - y)
    candidate_abs = np.abs(candidate - y)
    gain_abs = pool_abs - candidate_abs
    gain_sera = phi * ((pool - y)**2 - (candidate - y)**2) / scale**2
    diagnostics = report["diagnostics"][method]
    fallback_count = exact_count(diagnostics["fallback_fraction"], n, "fallback")
    used_sum = exact_count(diagnostics["mean_selected"], n, "regressores usados")
    selected_count = n - fallback_count
    selected_sum = used_sum - fallback_count * config["pool_size"]
    if not selected_count <= selected_sum <= selected_count * config["pool_size"]:
        raise ValueError("Contagem de regressores selecionados incompatível com o relatório.")
    base = {"dataset": dataset, "run_id": run_id, "fold": report["fold"],
            "repeat": report["repeat"], "method": method}
    row = {
        **base, "n": n, "n_rare": int(rare.sum()), "scale": scale,
        "fallback_count": fallback_count, "selected_count": selected_count,
        "unchanged_count": int(unchanged.sum()), "changed_count": int(changed.sum()),
        "selected_unchanged_count": int(unchanged.sum()) - fallback_count,
        "used_regressors_sum": used_sum, "selected_regressors_sum": selected_sum,
        "fallback_fraction": fallback_count / n,
        "changed_fraction": float(changed.mean()),
        "mean_used_regressors": used_sum / n,
        "mean_selected_without_fallback": selected_sum / selected_count if selected_count else np.nan,
        "meta_positive_fraction": report["meta_positive_fraction"],
        "n_meta": report["sizes"]["meta"],
        "n_rare_meta": report["rare_counts"]["meta"],
        "n_rare_dsel": report["rare_counts"]["dsel"],
        "sera_pool_fold": report["metrics"]["pool_mean"]["sera_scaled"],
        "sera_candidate_fold": report["metrics"][method]["sera_scaled"],
        "mae_pool_fold": report["metrics"]["pool_mean"]["mae"],
        "mae_candidate_fold": report["metrics"][method]["mae"],
        "mae_rare_pool_fold": report["metrics"]["pool_mean"]["mae_rare"],
        "mae_rare_candidate_fold": report["metrics"][method]["mae_rare"],
        **fallback_bounds(unchanged, rare, fallback_count, pool_abs / scale),
    }
    groups = []
    behavior_groups = {"all": np.ones(n, bool), "changed": changed, "unchanged": unchanged}
    target_groups = {"all": np.ones(n, bool), "rare": rare, "ordinary": ~rare}
    for behavior, behavior_mask in behavior_groups.items():
        for target_group, target_mask in target_groups.items():
            mask = behavior_mask & target_mask
            count = int(mask.sum())
            groups.append({
                **base, "behavior": behavior, "target_group": target_group, "n": count,
                "pool_abs_sum": float(pool_abs[mask].sum()),
                "candidate_abs_sum": float(candidate_abs[mask].sum()),
                "pool_abs_normalized_sum": float((pool_abs[mask] / scale).sum()),
                "candidate_abs_normalized_sum": float((candidate_abs[mask] / scale).sum()),
                "pool_sera_normalized_sum": float((phi[mask] * ((pool[mask] - y[mask]) / scale)**2).sum()),
                "candidate_sera_normalized_sum": float((phi[mask] * ((candidate[mask] - y[mask]) / scale)**2).sum()),
                "abs_gain_normalized_sum": float((gain_abs[mask] / scale).sum()),
                "sera_gain_normalized_sum": float(gain_sera[mask].sum()),
                "sera_benefit_normalized_sum": float(np.maximum(gain_sera[mask], 0).sum()),
                "sera_harm_normalized_sum": float(np.maximum(-gain_sera[mask], 0).sum()),
                "improved_count": int((gain_abs[mask] > TOLERANCE * scale).sum()),
                "worsened_count": int((gain_abs[mask] < -TOLERANCE * scale).sum()),
                "tied_loss_count": int((np.abs(gain_abs[mask]) <= TOLERANCE * scale).sum()),
            })
    return row, groups


def query_effects(frame, report, config, dataset, method):
    """Efeitos observáveis; não infere máscaras individuais de fallback."""
    scale = report["relevance"]["scale"]
    pool_error = frame.pool_mean.to_numpy() - frame.y_true.to_numpy()
    candidate_error = frame[method].to_numpy() - frame.y_true.to_numpy()
    changed = np.abs(frame[method].to_numpy() - frame.pool_mean.to_numpy()) > TOLERANCE * scale
    return pd.DataFrame({
        "dataset": dataset, "fold": report["fold"], "repeat": report["repeat"],
        "row_index": frame.row_index.to_numpy(), "method": method,
        "y_true": frame.y_true.to_numpy(), "phi": frame.phi.to_numpy(), "training_scale": scale,
        "rare": frame.phi.to_numpy() >= config["relevance_threshold"],
        "prediction_changed": changed, "pool_prediction": frame.pool_mean.to_numpy(),
        "candidate_prediction": frame[method].to_numpy(),
        "pool_absolute_error": np.abs(pool_error), "candidate_absolute_error": np.abs(candidate_error),
        "sera_harm_normalized": frame.phi.to_numpy() * (candidate_error**2 - pool_error**2) / scale**2,
    })


def aggregate_folds(folds, keys):
    sum_columns = ["n", "n_rare", "fallback_count", "selected_count", "unchanged_count", "changed_count",
                   "selected_unchanged_count", "used_regressors_sum", "selected_regressors_sum",
                   "fallback_rare_lower", "fallback_rare_upper", "fallback_abs_loss_normalized_lower",
                   "fallback_abs_loss_normalized_upper"]
    aggregated = folds.groupby(keys, as_index=False)[sum_columns].sum()
    for numerator, name in [("fallback_count", "fallback_fraction"),
                            ("selected_unchanged_count", "selected_unchanged_fraction"),
                            ("changed_count", "changed_fraction")]:
        aggregated[name] = aggregated[numerator] / aggregated.n
    aggregated["mean_used_regressors"] = aggregated.used_regressors_sum / aggregated.n
    aggregated["mean_selected_without_fallback"] = aggregated.selected_regressors_sum / aggregated.selected_count.replace(0, np.nan)
    aggregated["rare_fraction"] = aggregated.n_rare / aggregated.n
    return aggregated


def aggregate_groups(groups, keys):
    summed = groups.groupby(keys, as_index=False).sum(numeric_only=True)
    summed = summed.drop(columns=[c for c in ["fold", "repeat"] if c in summed], errors="ignore")
    denominator = summed.n.replace(0, np.nan)
    for source, name in [
        ("pool_abs_sum", "pool_mae"), ("candidate_abs_sum", "candidate_mae"),
        ("pool_abs_normalized_sum", "pool_mae_normalized"),
        ("candidate_abs_normalized_sum", "candidate_mae_normalized"),
        ("pool_sera_normalized_sum", "pool_sera_per_query_normalized"),
        ("candidate_sera_normalized_sum", "candidate_sera_per_query_normalized"),
    ]:
        summed[name] = summed[source] / denominator
    summed["improved_fraction"] = summed.improved_count / denominator
    summed["worsened_fraction"] = summed.worsened_count / denominator
    return summed


def make_figures(dataset, global_stats, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    palette = ["#64748b", "#e5ac39", "#2563eb"]
    columns = ["fallback_fraction", "selected_unchanged_fraction", "changed_fraction"]
    names = ["Fallback conhecido", "Selecionou, previsão igual ao pool*", "Previsão diferente do pool*"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    order = list(META_METHODS)
    selected = global_stats.set_index("method").loc[order]
    left = np.zeros(len(order))
    for column, label, color in zip(columns, names, palette):
        values = selected[column].to_numpy() * 100
        ax.barh(np.arange(len(order)), values, left=left, color=color, label=label)
        for i, (value, offset) in enumerate(zip(values, left)):
            if value >= 7:
                ax.text(offset + value / 2, i, f"{value:.1f}%", ha="center", va="center", color="white" if color != palette[1] else "#172033")
        left += values
    ax.set(yticks=np.arange(len(order)), yticklabels=[LABELS[m] for m in order], xlim=(0, 100),
           xlabel="Percentual das consultas de teste (duas repetições)", title="O seletor modifica a média do pool em cerca de metade das consultas")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8, frameon=False)
    fig.text(0.01, 0.015, "* Igualdade com tolerância de 1e-10 × escala do treino. Igualdade não identifica fallback individual.", fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(directory / "behavior_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    selected = dataset.query('method == "meta_relevance"').sort_values("fallback_fraction", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 11))
    left = np.zeros(len(selected))
    for column, label, color in zip(columns, names, palette):
        values = selected[column].to_numpy() * 100
        ax.barh(selected.dataset, values, left=left, color=color, label=label)
        left += values
    ax.set(xlim=(0, 100), xlabel="Percentual das consultas de teste", title="Meta-seleção com relevância: comportamento por dataset")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.055), fontsize=8, ncol=1, frameon=False)
    fig.tight_layout()
    fig.savefig(directory / "behavior_by_dataset.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.7))
    points = ax.scatter(selected.fallback_fraction * 100, selected.sera_relative_gain_percent,
                        c=selected.rare_fraction * 100, cmap="viridis", s=65, edgecolors="white", linewidth=0.6)
    ax.axhline(0, color="#64748b", lw=1)
    annotate = set(selected.nlargest(3, "fallback_fraction").dataset) | set(selected.nlargest(2, "sera_relative_gain_percent").dataset) | set(selected.nsmallest(2, "sera_relative_gain_percent").dataset)
    for row in selected.itertuples():
        if row.dataset in annotate:
            offsets = {"sensory": (-38, 20), "abalone": (-57, 40), "lungcancer_shedden": (-135, -28)}
            offset = offsets.get(row.dataset, (5, 5))
            ax.annotate(row.dataset, (row.fallback_fraction * 100, row.sera_relative_gain_percent),
                        xytext=offset, textcoords="offset points", fontsize=8,
                        arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6} if row.dataset in offsets else None)
    ax.set(xlabel="Fallback conhecido (%)", ylabel="Redução relativa de SERA vs. média do pool (%)",
           title="Fallback e ganho por dataset: associação descritiva")
    fig.colorbar(points, ax=ax, label="Consultas relevantes (%)")
    fig.text(0.01, 0.01, "Acima de zero favorece o seletor. Cada ponto é um dataset; o gráfico não demonstra causalidade.", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(directory / "fallback_vs_gain.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(destination, source, global_stats, dataset, global_groups, summary):
    selected = global_stats.set_index("method").loc["meta_relevance"]
    changed = global_groups.query('method == "meta_relevance" and behavior == "changed"').set_index("target_group")
    overview = global_stats[["method", "n", "fallback_count", "selected_unchanged_count", "changed_count", "mean_selected_without_fallback"]].copy()
    overview.columns = ["Método", "Consultas", "Fallback", "Seleção sem mudança*", "Previsão alterada*", "Regressores quando há seleção"]
    ranking = dataset.query('method == "meta_relevance"').sort_values("fallback_fraction", ascending=False)[
        ["dataset", "fallback_fraction", "changed_fraction", "sera_relative_gain_percent", "mae_rare_relative_gain_percent"]].copy()
    ranking.columns = ["Dataset", "Fallback", "Previsões alteradas", "Redução SERA (%)", "Redução MAE raros (%)"]
    for column in ["Fallback", "Previsões alteradas"]:
        ranking[column] *= 100
    changed_table = changed[["n", "improved_count", "worsened_count", "tied_loss_count", "pool_mae_normalized", "candidate_mae_normalized"]].copy()
    changed_table.index = changed_table.index.map({"all": "Todas", "rare": "Relevantes", "ordinary": "Demais"})
    changed_table.columns = ["Consultas alteradas", "Erro menor", "Erro maior", "Erro igual*", "MAE pool / escala", "MAE seletor / escala"]
    effects = pd.read_csv(destination / "groups_by_dataset.csv").query('method == "meta_relevance" and behavior == "changed" and target_group == "rare" and n > 0')
    worst = effects.nsmallest(5, "sera_gain_normalized_sum")[["dataset", "n", "improved_count", "worsened_count", "sera_gain_normalized_sum"]].copy()
    worst.columns = ["Dataset", "Consultas relevantes alteradas", "Erro menor", "Erro maior", "Ganho somado de SERA / escala²"]
    meta_cases = effects.query('dataset == "meta"')
    meta_note = ""
    if not meta_cases.empty:
        entry = meta_cases.iloc[0]
        meta_note = f"Em <code>meta</code>, {int(entry.n)} consultas relevantes tiveram a previsão alterada, e {int(entry.worsened_count)} pioraram. "
    examples = pd.read_csv(destination / "most_harmful_queries.csv").query('method == "meta_relevance"').head(5)[
        ["dataset", "fold", "row_index", "y_true", "pool_prediction", "candidate_prediction"]].copy()
    examples.columns = ["Dataset", "Fold (começa em 0)", "Linha original", "Alvo real", "Média do pool", "Seletor"]
    def picture(name, alt):
        data = base64.b64encode((destination / "figures" / name).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'
    html_text = f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>Diagnóstico do seletor META-DES</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#172033;max-width:1120px;margin:40px auto;padding:0 24px}}h1,h2{{line-height:1.2}}h2{{margin-top:38px}}table{{border-collapse:collapse;font-size:13px;width:100%;margin:20px 0}}th,td{{padding:8px;border-bottom:1px solid #d6dce5;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%;height:auto}}.note{{background:#eef2f7;padding:18px;border-left:4px solid #64748b}}code{{font-size:14px}}.small{{font-size:13px;color:#475569}}</style>
<h1>Diagnóstico do seletor e do fallback</h1><p>Dados de {summary['datasets']} datasets e {summary['folds']} folds; nenhum modelo foi treinado novamente. A origem dos resultados está registrada no manifesto.</p>
<p class="note"><b>Conclusão:</b> a variante com relevância usa fallback em {selected.fallback_fraction:.1%} das consultas e altera a previsão do pool em {selected.changed_fraction:.1%}. Igualdade de previsão não comprova fallback. Os registros identificam sua quantidade por fold, mas não quais consultas o usaram.</p>
<h2>1. O que foi possível identificar</h2>{overview.to_html(index=False,float_format=lambda x:f"{x:.3f}",border=0)}
<p>Consultas são avaliações, não exemplos independentes: cada linha original participa de duas repetições. As taxas globais acima são ponderadas pelo número de consultas. A média simples das taxas dos folds é outra quantidade e está no JSON de resumo.</p>
{picture('behavior_overview.png','Composição do comportamento dos dois seletores')}
<p>A contagem de “seleção sem mudança” é a quantidade de previsões coincidentes com a média menos a contagem conhecida de fallback. Ela não fornece a identidade dessas consultas. Pode envolver seleção do pool inteiro, previsões iguais entre membros ou coincidência da média de um subconjunto.</p>
<h2>2. O que acontece quando a previsão muda</h2>{changed_table.to_html(float_format=lambda x:f"{x:.5f}",border=0)}
<p>Comparamos o seletor e a média do pool nas mesmas consultas. Os erros normalizados dividem o erro pela escala ajustada no treino do pool de cada fold. Não são o MAE original da publicação. A composição das consultas alteradas depende do próprio seletor: esta análise é condicional e descritiva, não causal.</p>
<p>A decomposição de ganho está em <code>groups_by_dataset.csv</code>: o ganho total é a soma do ganho nas previsões alteradas e do ganho numericamente residual nas coincidentes. As métricas do fallback verdadeiro por consulta não são identificáveis a partir deste lote.</p>
<p><b>Frequência de acertos e magnitude dos erros são diferentes:</b> entre as {int(changed.loc['rare','n'])} consultas relevantes alteradas, {changed.loc['rare','improved_count']/changed.loc['rare','n']:.1%} tiveram erro absoluto menor. Isso não garante SERA menor, pois poucos erros grandes recebem penalização quadrática. A tabela abaixo localiza os maiores saldos negativos na soma normalizada; ela serve para diagnosticar concentração, não para substituir os ranks por dataset.</p>
{worst.to_html(index=False,float_format=lambda x:f"{x:.5f}",border=0)}
<p>{meta_note}Os maiores casos de perda estão identificados em <code>most_harmful_queries.csv</code>. Os tamanhos e as distribuições diferem entre bases; uma soma global normalizada pode ser dominada por poucos datasets. A comparação principal continua sendo a média dos folds por dataset.</p>
{examples.to_html(index=False,float_format=lambda x:f"{x:.5f}",border=0)}
<p>Esta tabela usa as unidades originais de cada dataset. Ela permite localizar as consultas para inspeção; não mistura suas escalas em uma média global. Ainda não é possível atribuir as perdas a um regressor específico ou demonstrar a causa da decisão sem as probabilidades e máscaras individuais.</p>
<h2>3. Onde o seletor está inativo ou perde desempenho</h2>
{picture('behavior_by_dataset.png','Composição do comportamento da variante com relevância por dataset')}
{ranking.to_html(index=False,float_format=lambda x:f"{x:.3f}",border=0)}
<p>Ganhos relativos positivos indicam erro menor. As métricas desta tabela preservam o protocolo do experimento: primeiro a média dos folds por dataset. Nas métricas dos relevantes, folds sem relevantes não entram na média. O denominador muda e está documentado na auditoria original.</p>
{picture('fallback_vs_gain.png','Relação descritiva entre fallback e ganho de SERA')}
<h2>4. Limites do registro atual</h2>
<ul><li>Não foram salvas probabilidades de competência, máscaras de seleção antes do fallback, previsões individuais do pool nem a máscara de fallback por consulta.</li>
<li>Portanto, não é possível calcular precisão/recall da competência, calibração, erro exato do fallback nos raros, curva de limiares ou oracle do pool sem nova instrumentação e reexecução.</li>
<li><code>fold_diagnostics.csv</code> registra limites inferiores e superiores para a quantidade de raros em fallback e para sua soma de erros absolutos normalizados. São limites, não estimativas. A divisão por <code>fallback_count</code>, quando positivo, fornece limites para seu erro médio.</li>
<li>Não houve meta-rótulos constantes neste lote, mas a prevalência global do meta-treino não informa a prevalência nos raros ou a capacidade de discriminação do meta-modelo.</li>
<li>{summary['folds_without_rare']} folds não têm relevantes no teste; {summary['folds_fewer_than_five_rare']} têm menos de cinco. Não tratamos os 600 folds como observações independentes, nem fizemos testes de significância.</li></ul>
<h2>5. Próximo experimento recomendado</h2>
<ol><li>Instrumentar uma execução de diagnóstico, mantendo o algoritmo atual, para salvar por consulta: fallback, número selecionado antes do fallback e máscara de selecionados; salvar também probabilidades e previsões individuais do pool.</li>
<li>Usar inicialmente <code>sensory</code> (fallback total), <code>abalone</code> (fallback elevado), <code>meta</code> (perdas raras grandes) e <code>available_power</code> (baixo fallback e ganho) como contraste. Essa seleção serve ao diagnóstico e não à confirmação de superioridade.</li>
<li>Medir competência e calibração nos raros e demais exemplos, comparar seleção com o melhor regressor do pool por amostra apenas como referência diagnóstica, e verificar se o pool contém especialistas úteis nos raros. A referência individual não é um limite para todas as combinações de regressores.</li>
<li>Só depois comparar limiares ajustados em validação interna e a proposta de meta-regressão do erro. Manter as avaliações externas separadas da escolha de hiperparâmetros e confirmar a variante final nas 30 bases.</li></ol>
<h2>6. Reproduzir e conferir</h2><p>Entrada: <code>{html.escape(str(source))}</code>. Os resultados originais foram lidos sem alteração. Script: <code>diagnose_selector.py</code>. As contagens inteiras de fallback e regressores usados foram recuperadas dos agregados e verificadas contra o tamanho de cada fold. Foi verificado que o número de fallback nunca supera o número de previsões coincidentes.</p>
<p class="small">* Igualdade numérica: diferença absoluta da previsão ≤ 1e-10 × escala do treino do pool. Os CSVs conservam as somas de perdas e os denominadores; ausências são mantidas como ausências. Não é possível deduzir causalidade de gráficos ou correlações entre datasets.</p></html>'''
    (destination / "relatorio.html").write_text(html_text, encoding="utf-8")


def run_diagnosis(source, destination):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    fold_rows, group_rows, query_tables = [], [], []
    sources = []
    for path in sorted(source.glob("*/*/fold_*/result.json")):
        report = json.loads(path.read_text())
        run = json.loads((path.parent.parent / "run.json").read_text())
        frame = pd.read_csv(path.parent / "predictions.csv.gz")
        sources.append({"dataset": run["dataset"], "run_id": path.parent.parent.name,
                        "fold": report["fold"], "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "predictions_sha256": hashlib.sha256((path.parent / "predictions.csv.gz").read_bytes()).hexdigest()})
        for method in META_METHODS:
            row, groups = diagnose_fold(frame, report, run["config"], run["dataset"], path.parent.parent.name, method)
            fold_rows.append(row)
            group_rows.extend(groups)
            query_tables.append(query_effects(frame, report, run["config"], run["dataset"], method))
    if not fold_rows:
        raise ValueError("Nenhum fold encontrado na pasta de resultados.")
    folds = pd.DataFrame(fold_rows)
    if folds.duplicated(["dataset", "fold", "method"]).any():
        raise ValueError("Há múltiplas configurações por dataset/fold. Selecione uma execução para analisar.")
    groups = pd.DataFrame(group_rows)
    queries = pd.concat(query_tables, ignore_index=True)
    dataset = aggregate_folds(folds, ["dataset", "method"])
    original_metrics = folds.groupby(["dataset", "method"], as_index=False)[[
        "sera_pool_fold", "sera_candidate_fold", "mae_pool_fold", "mae_candidate_fold",
        "mae_rare_pool_fold", "mae_rare_candidate_fold"]].mean()
    dataset = dataset.merge(original_metrics, on=["dataset", "method"], validate="one_to_one")
    for prefix in ["sera", "mae", "mae_rare"]:
        dataset[f"{prefix}_relative_gain_percent"] = 100 * (
            dataset[f"{prefix}_pool_fold"] - dataset[f"{prefix}_candidate_fold"]
        ) / dataset[f"{prefix}_pool_fold"].replace(0, np.nan)
    global_stats = aggregate_folds(folds, ["method"])
    global_groups = aggregate_groups(groups, ["method", "behavior", "target_group"])
    # Não misturar erros nas unidades originais de datasets diferentes.
    global_groups = global_groups.drop(columns=["pool_abs_sum", "candidate_abs_sum", "pool_mae", "candidate_mae"])
    dataset_groups = aggregate_groups(groups, ["dataset", "method", "behavior", "target_group"])
    originals = folds.query('method == "meta_relevance"')
    summary = {
        "datasets": int(originals.dataset.nunique()), "folds": len(originals),
        "test_queries_including_repetitions": int(originals.n.sum()),
        "tolerance_in_training_scale": TOLERANCE,
        "folds_without_rare": int((originals.n_rare == 0).sum()),
        "folds_fewer_than_five_rare": int((originals.n_rare < 5).sum()),
        "mean_fold_fallback": folds.groupby("method").fallback_fraction.mean().to_dict(),
        "query_weighted_fallback": global_stats.set_index("method").fallback_fraction.to_dict(),
        "query_weighted_changed": global_stats.set_index("method").changed_fraction.to_dict(),
        "query_weighted_selected_unchanged": global_stats.set_index("method").selected_unchanged_fraction.to_dict(),
        "identification_limit": "No per-query fallback/selection masks or competence probabilities were saved. Prediction equality alone does not identify fallback.",
    }
    harmful = queries.query("prediction_changed and sera_harm_normalized > 0").sort_values("sera_harm_normalized", ascending=False)
    harmful.groupby(["dataset", "method"], sort=False).head(10).to_csv(destination / "most_harmful_queries.csv", index=False)
    tail_rows = []
    for method in META_METHODS:
        for target, mask in [("all", np.ones(len(queries), bool)), ("rare", queries.rare.to_numpy())]:
            values = queries.loc[(queries.method == method) & queries.prediction_changed & mask, "sera_harm_normalized"]
            positive = values[values > 0].sort_values(ascending=False)
            k = max(1, int(np.ceil(len(positive) * 0.01)))
            tail_rows.append({"method": method, "target_group": target, "harmful_queries": len(positive),
                              "total_harm_normalized": float(positive.sum()), "worst_one_percent_n": min(k, len(positive)),
                              "worst_one_percent_harm_share": float(positive.head(k).sum() / positive.sum()) if positive.sum() else np.nan})
    pd.DataFrame(tail_rows).to_csv(destination / "harm_concentration.csv", index=False)
    telemetry = {
        "purpose": "Identificar fallback e avaliar competência por consulta sem alterar o algoritmo.",
        "datasets_for_debugging_only": ["sensory", "abalone", "meta", "available_power"],
        "per_query_fields": ["dataset", "fold", "repeat", "row_index", "y_true", "phi", "training_scale",
                             "fallback", "n_selected_before_fallback", "n_used_after_fallback"],
        "per_query_model_arrays": {"pool_predictions": "float64[n_queries,n_models]",
                                   "competence_probabilities": "float32[n_queries,n_models] para cada meta-modelo",
                                   "selected_before_fallback": "bool[n_queries,n_models] para cada meta-modelo"},
        "constraint": "Alvos de teste são usados só depois de congeladas as previsões, para diagnóstico. Escolha de limiares apenas na validação interna.",
    }
    (destination / "next_run_telemetry.json").write_text(json.dumps(telemetry, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, table in [("fold_diagnostics", folds), ("global_behavior", global_stats),
                        ("behavior_by_dataset", dataset), ("groups_by_fold", groups),
                        ("groups_by_dataset", dataset_groups), ("groups_global_normalized", global_groups),
                        ("source_manifest", pd.DataFrame(sources))]:
        table.to_csv(destination / f"{name}.csv", index=False)
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    make_figures(dataset, global_stats, destination / "figures")
    write_report(destination, source, global_stats, dataset, global_groups, summary)
    return folds, dataset, global_stats, global_groups, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/colab_2026-11-20/full"))
    parser.add_argument("--output", type=Path, default=Path("results/colab_2026-11-20/diagnostic"))
    args = parser.parse_args()
    _, _, behavior, groups, summary = run_diagnosis(args.source, args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(behavior.to_string(index=False))
    print(groups.query('method == "meta_relevance" and behavior == "changed"').to_string(index=False))
