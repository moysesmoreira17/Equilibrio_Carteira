"""E se, nas recompras, você tivesse seguido o site?

Compara a sua carteira de bolsa (ações, FIIs, Fiagro e ETFs) com uma cópia dela em que só
muda uma coisa: **o dinheiro das recompras**.

- Compra de um ativo que você não tinha naquele dia: a cópia compra igual (entrar com um ativo
  novo é decisão sua).
- Recompra de um ativo que você já tinha: o dinheiro vai para o que o site recomendaria naquele
  dia, calculado só com o que se sabia até ali (cotações anteriores, os ativos que você tinha e
  as suas metas por classe), comprando o que falta sem vender nada.
- Vendas, resgates, conversões, desdobros e proventos: iguais aos seus, na proporção do que a
  cópia tem de cada ativo (se você vendeu metade do seu KISU11, ela vende metade do dela).

Os proventos e as vendas são dinheiro que volta para você; as curvas mostram patrimônio +
proventos + vendas recebidos, contra o que você colocou em compras. Tesouro e renda fixa ficam
de fora.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from carteira import config, limpeza, otimizacao, rentabilidade

COMO_VOCE_FEZ = "Como você fez"
APLICADO = "Dinheiro que você colocou"
ENTRADAS = rentabilidade.ENTRADAS_DE_CAIXA
SAIDAS_DE_COTAS = ("venda", "resgate", "leilão de fração")
PASSO = 0.0001  # compra frações de cota
ORDEM_NO_DIA = {"desdobro": 0, "bonificação em ativos": 0, "grupamento": 0, "resgate": 1, "venda": 1,
                "leilão de fração": 1, "amortização": 1, "atualização": 2, "compra": 3}


@dataclass
class Simulacao:
    total: pd.DataFrame  # por dia: patrimônio + proventos + vendas recebidos, e o dinheiro colocado
    patrimonio: pd.DataFrame  # por dia: só o patrimônio
    resumo: pd.DataFrame  # por carteira: valor hoje, proventos, vendas, total, TIR, retorno, risco, queda
    pesos_hoje: pd.DataFrame  # % de cada ativo hoje em cada carteira
    trocas: dict[str, pd.DataFrame]  # por critério: cada recompra sua e o que o site compraria
    revisoes: int  # dias com recompra
    revisoes_com_modelo: dict[str, int]
    primeira_com_modelo: dict[str, pd.Timestamp]
    sem_cotacao: list[str]  # ativos sem cotação (avaliados pelo custo)
    inicio: pd.Timestamp
    fluxos: pd.DataFrame  # por dia: compras − vendas de cada carteira
    proventos: pd.DataFrame  # por dia: proventos de cada carteira

    def risco_desde(self, data) -> pd.DataFrame:
        """Rendimento, risco e maior queda de cada carteira a partir de uma data."""
        return pd.DataFrame({n: _risco_e_retorno(self.patrimonio[n][data:], self.proventos[n][data:],
                                                 self.fluxos[n][data:]) for n in self.patrimonio.columns}).T


def _risco_e_retorno(valor: pd.Series, proventos: pd.Series, fluxo: pd.Series) -> dict:
    """Retorno ponderado pelo tempo (desconta a entrada e a saída de dinheiro), risco anual e
    maior queda, com semanas."""
    v_ant = valor.shift(1)
    r = (valor + proventos - fluxo) / v_ant - 1.0
    r = r[(v_ant > 50.0)].replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < 30:
        return {"retorno_anual": np.nan, "risco": np.nan, "maior_queda": np.nan, "fundo_da_queda": pd.NaT}
    indice = (1 + r).cumprod()
    semanal = indice.resample("W-FRI").last().pct_change().dropna()
    anos = (indice.index[-1] - indice.index[0]).days / 365.25
    queda = indice / indice.cummax() - 1
    return {
        "retorno_anual": float(indice.iloc[-1] ** (1 / anos) - 1) if anos > 0 else np.nan,
        "risco": float(semanal.std(ddof=1) * np.sqrt(config.SEMANAS_POR_ANO)),
        "maior_queda": float(queda.min()),
        "fundo_da_queda": queda.idxmin(),
    }


def _alvo_na_data(data: pd.Timestamp, universo: list[str], valores: pd.Series, classes: pd.Series,
                  retornos: pd.DataFrame, metas: pd.Series, criterio: str, anos: float,
                  teto: float) -> tuple[pd.Series, bool]:
    """% ideal de cada ativo do universo naquela data, só com o passado, como o site faria com
    a carteira `valores`. Devolve (alvo, usou o modelo)."""
    passado = retornos.loc[retornos.index < data]
    minimo = config.MIN_SEMANAS_ATIVO
    dentro = [a for a in universo if a in passado.columns and passado[a].notna().sum() >= minimo]
    if dentro and len(passado[dentro].dropna()) < minimo // 2:
        dentro = []
    presentes = classes.reindex(universo).fillna("Ação")
    metas_aqui = metas[metas.index.isin(presentes.unique()) & (metas > 0)]
    if metas_aqui.empty:
        metas_aqui = pd.Series(1.0, index=presentes.unique())
    carteira = pd.DataFrame({"ativo": universo, "classe": presentes.to_numpy(),
                             "valor_atual": valores.reindex(universo).fillna(0.0).to_numpy() + 1e-6})
    m = otimizacao.distribuir_metas(carteira, metas_aqui / metas_aqui.sum(), dentro)
    fatia = float(sum(m.fatia_modelo.values()))
    modelados = [a for a in dentro if presentes[a] in m.fatia_modelo]
    fixo = m.ideal_fixo[[not str(a).endswith("(a definir)") for a in m.ideal_fixo.index]]
    if modelados and fatia > 0:
        try:
            e = otimizacao.estimar(passado, modelados, anos)
            w = otimizacao.pesos_com_classes(e, [presentes[a] for a in modelados],
                                             {k: v / fatia for k, v in m.fatia_modelo.items()}, teto / fatia, criterio)
            alvo = pd.concat([fixo, pd.Series(w * fatia, index=modelados)])
            return alvo / alvo.sum(), True
        except (ValueError, np.linalg.LinAlgError):
            pass
    alvo = fixo if fixo.sum() > 0 else pd.Series(1.0, index=universo)
    return alvo / alvo.sum(), False


def _conversoes(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Numa conversão (um fundo vira outro), a B3 lança as cotas novas ("atualização") e só
    dias depois o resgate das antigas. A saída das antigas passa para o dia em que as novas
    entraram (o dinheiro do resgate continua na data real). Devolve (transações, {índice da
    atualização: ativo antigo})."""
    t = t.copy()
    pares = {}
    novas = t[t["tipo"] == "atualização"]
    for i, r in t[t["tipo"] == "resgate"].iterrows():
        perto = novas[(novas["ativo"] != r["ativo"]) & ((novas["data"] - r["data"]).abs() <= pd.Timedelta(days=10))]
        if perto.empty:
            continue
        j = perto["data"].idxmin()
        pares[j] = r["ativo"]
        t.loc[len(t) + 10_000 + i] = {**r.to_dict(), "data": t.at[j, "data"], "valor_total": 0.0, "custos": 0.0}
        t.at[i, "quantidade"] = 0.0  # o resgate original fica só com o dinheiro
    return t, pares


def simular(transacoes: pd.DataFrame, fechamento: pd.DataFrame, por_cota: pd.DataFrame,
            classes: pd.Series, metas: pd.Series, criterios: dict[str, str], anos: float, teto: float,
            hoje: pd.Timestamp, proventos_reais: pd.DataFrame | None = None) -> Simulacao:
    """`fechamento` e `por_cota`: Yahoo, já corrigidos por desdobros. `classes`: classe de cada
    ativo. `metas`: fração do patrimônio de cada classe (as de bolsa são reescaladas para somar
    100%). `criterios`: chave do critério → nome da curva. `teto`: máximo por ativo, em fração
    da parte de bolsa. `proventos_reais`: proventos do extrato (data, ativo, valor)."""
    bolsa = set(config.CLASSES_BOLSA)
    t = transacoes[transacoes["classe"].isin(bolsa) & transacoes["tipo"].isin(ORDEM_NO_DIA)].copy()
    if t.empty or not (t["tipo"] == "compra").any():
        raise ValueError("Nenhuma compra de ações, FIIs, Fiagro ou ETFs no extrato.")
    t, pares = _conversoes(t)
    t["_ordem"] = t["tipo"].map(ORDEM_NO_DIA)
    t = t.sort_values(["data", "_ordem"], kind="stable")
    inicio = t["data"].min()
    dias = pd.bdate_range(inicio, hoje)
    ativos = sorted(t["ativo"].unique())
    eventos_cotas = rentabilidade.eventos_de_desdobro(t)

    # preço corrigido; um ativo que começou a ser negociado dias depois de entrar na sua conta
    # usa o primeiro fechamento que houver
    preco = fechamento.reindex(columns=ativos)
    preco = preco.reindex(preco.index.union(dias)).ffill().reindex(dias).bfill(limit=20)
    primeira = t.groupby("ativo")["data"].min()
    com_preco = [a for a in ativos if pd.notna(preco.at[dias[dias.searchsorted(primeira[a])], a])]
    sem_cotacao = [a for a in ativos if a not in com_preco and (t.loc[t["ativo"] == a, "tipo"] == "compra").any()]
    P = preco.to_numpy()
    col = {a: i for i, a in enumerate(ativos)}
    tem = np.array([a in com_preco for a in ativos])

    def fator_depois(a: str, data: pd.Timestamp) -> float:
        """Cotas de hoje por cota daquela data (desdobros posteriores, pelo extrato)."""
        ev = eventos_cotas[(eventos_cotas["ativo"] == a) & (eventos_cotas["data"] > data)]
        return float(ev["razao"].prod()) if not ev.empty else 1.0

    # proventos por dia e ativo (do extrato; sem ele, estimados pelo Yahoo)
    prov_por_dia, por_cota_dia = {}, None
    if proventos_reais is not None and not proventos_reais.empty:
        pr = proventos_reais[proventos_reais["ativo"].isin(ativos)]
        pos = dias.searchsorted(pr["data"])
        ok = pos < len(dias)
        pr = pd.DataFrame({"dia": dias[pos[ok]], "ativo": pr["ativo"].to_numpy()[ok], "valor": pr["valor"].to_numpy()[ok]})
        prov_por_dia = {d: g.groupby("ativo")["valor"].sum() for d, g in pr.groupby("dia")}
    else:
        pc = por_cota.reindex(columns=ativos).fillna(0.0)
        pc = pc[(pc.index >= inicio) & (pc.index <= hoje)]
        pos = dias.searchsorted(pc.index)
        pc = pc[pos < len(dias)]
        pc.index = dias[pos[pos < len(dias)]]
        por_cota_dia = pc.groupby(level=0).sum().reindex(dias).fillna(0.0).to_numpy() * tem

    indice = limpeza.indice_retorno_total(fechamento.reindex(columns=com_preco), por_cota.reindex(columns=com_preco))
    retornos = otimizacao.retornos_semanais(indice)
    metas_bolsa = metas[metas.index.isin(bolsa)].astype(float)
    por_dia = {d: g for d, g in t.groupby("data")}

    def rodar(criterio: str | None):
        """criterio None = como você fez."""
        u = np.zeros(len(ativos))  # cotas corrigidas (ativos com preço) ou custo (sem preço)
        u_voce = np.zeros(len(ativos))  # as suas, para a proporção
        qtd = dict.fromkeys(ativos, 0.0)  # cotas nominais suas
        razao = np.ones(len(ativos))  # cópia ÷ sua, de cada ativo (a última conhecida)
        pat, provs, fluxo, vendas = (np.zeros(len(dias)) for _ in range(4))
        trocas, usados, primeira_modelo = [], 0, pd.NaT
        for i, dia in enumerate(dias):
            if por_cota_dia is not None:
                provs[i] = float(np.nansum(u * por_cota_dia[i]))
            elif dia in prov_por_dia:
                for a, v in prov_por_dia[dia].items():
                    provs[i] += float(v) * razao[col[a]]
            if dia in por_dia:
                novos_hoje = {a for a in ativos if qtd[a] <= 1e-9}
                recompra = {}
                for idx, x in por_dia[dia].iterrows():
                    a, tipo, q = x["ativo"], x["tipo"], float(x["quantidade"])
                    k = col[a]
                    if tipo == "compra":
                        valor = float(x["valor_total"]) + float(x["custos"])
                        fluxo[i] += valor
                        add = valor / P[i, k] if tem[k] else valor
                        u_voce[k] += add
                        if criterio is not None and tem[k] and a not in novos_hoje:
                            recompra[a] = recompra.get(a, 0.0) + valor
                        else:
                            u[k] += add
                    elif tipo == "atualização":
                        add = q * fator_depois(a, dia) if tem[k] else 0.0
                        u_voce[k] += add
                        u[k] += add * (razao[col[pares[idx]]] if idx in pares else 1.0)
                    elif tipo in ENTRADAS:
                        dinheiro = (float(x["valor_total"]) - float(x["custos"])) * razao[k]
                        vendas[i] += dinheiro
                        fluxo[i] -= dinheiro
                        if tipo in SAIDAS_DE_COTAS and qtd[a] > 1e-9:
                            f = min(q / qtd[a], 1.0)
                            u[k] *= 1 - f
                            u_voce[k] *= 1 - f
                    sinal = rentabilidade.SINAL_QUANTIDADE.get(tipo)
                    if sinal is not None:
                        qtd[a] = max(qtd[a] + sinal * q, 0.0)
                        if qtd[a] <= 1e-9:
                            u[k] = u_voce[k] = 0.0
                if recompra:
                    total = sum(recompra.values())
                    universo = [a for a in com_preco if qtd[a] > 1e-9 and np.isfinite(P[i, col[a]])]
                    p_dia = pd.Series({a: P[i, col[a]] for a in universo})
                    valores = pd.Series({a: u[col[a]] * p_dia[a] for a in universo})
                    alvo, usou = _alvo_na_data(dia, universo, valores, classes, retornos, metas_bolsa,
                                               criterio, anos, teto)
                    usados += int(usou)
                    if usou and pd.isna(primeira_modelo):
                        primeira_modelo = dia
                    plano, sobra = otimizacao.plano_aporte(valores.reindex(alvo.index).fillna(0.0), alvo,
                                                           p_dia.reindex(alvo.index), total,
                                                           pd.Series(PASSO, index=alvo.index))
                    compra = plano["comprar_rs"][plano["comprar_rs"] > 0.005].astype(float)
                    for a, v in compra.items():
                        u[col[a]] += v / p_dia[a]
                    if sobra > 0.005:  # o que não coube vai como nas suas recompras
                        for a, v in recompra.items():
                            u[col[a]] += sobra * v / total / p_dia[a]
                    trocas.append({"data": dia, "voce": recompra, "site": compra.to_dict(), "valor": total,
                                   "com_modelo": usou})
                vivos = u_voce > 1e-12
                razao[vivos] = u[vivos] / u_voce[vivos]
            pat[i] = float(np.nansum(u[tem] * P[i, tem])) + float(u[~tem].sum())
        return pat, provs, fluxo, vendas, u, trocas, usados, primeira_modelo

    resultados = {COMO_VOCE_FEZ: rodar(None)}
    for criterio, nome in criterios.items():
        resultados[nome] = rodar(criterio)

    def quadro(j):
        return pd.DataFrame({n: pd.Series(r[j], index=dias) for n, r in resultados.items()})

    patrimonio, provs, fluxos, vendas = quadro(0), quadro(1), quadro(2), quadro(3)
    compras = fluxos[COMO_VOCE_FEZ] + vendas[COMO_VOCE_FEZ]
    total = patrimonio + provs.cumsum() + vendas.cumsum()
    total[APLICADO] = compras.cumsum()

    linhas = {}
    for nome in patrimonio.columns:
        fl = pd.concat([-compras[compras > 0], vendas[nome][vendas[nome] > 0], provs[nome][provs[nome] > 0]])
        fl = fl.groupby(level=0).sum()
        final = float(patrimonio[nome].iloc[-1])
        linhas[nome] = {"valor_hoje": final, "proventos": float(provs[nome].sum()), "vendas": float(vendas[nome].sum()),
                        "total": float(total[nome].iloc[-1]), "tir": rentabilidade.tir(fl[fl != 0], final, dias[-1]),
                        **_risco_e_retorno(patrimonio[nome], provs[nome], fluxos[nome])}

    ultimo = np.where(tem, preco.iloc[-1].to_numpy(), 1.0)
    pesos = {}
    for nome, r in resultados.items():
        v = pd.Series(np.nan_to_num(r[4] * ultimo), index=ativos)
        pesos[nome] = v / v.sum() if v.sum() > 0 else v
    pesos = pd.DataFrame(pesos)
    pesos = pesos[(pesos > 1e-4).any(axis=1)]

    nomes = list(criterios.values())
    return Simulacao(
        total, patrimonio, pd.DataFrame(linhas).T.infer_objects(), pesos,
        {n: pd.DataFrame(resultados[n][5], columns=["data", "voce", "site", "valor", "com_modelo"]) for n in nomes},
        len(resultados[nomes[0]][5]) if nomes else 0,
        {n: resultados[n][6] for n in nomes}, {n: resultados[n][7] for n in nomes},
        sem_cotacao, inicio, fluxos, provs,
    )
