"""E se você tivesse seguido o site desde o começo?

Compara duas carteiras de bolsa (ações, FIIs, Fiagro e ETFs) que recebem exatamente o mesmo
dinheiro novo, mês a mês:

- **Como você fez**: as suas compras e vendas de verdade, avaliadas pelo fechamento de cada dia.
- **Seguindo o site**: em cada mês em que você colocou dinheiro, o site recalcula a carteira
  ideal só com o que se sabia até aquele dia (cotações anteriores, os ativos que você tinha
  naquela data e as suas metas por classe) e compra o que falta, sem vender nada. Num mês em
  que você tirou dinheiro, ela vende um pouco de tudo, na mesma proporção.

Nas duas, os proventos são dinheiro que volta para você (não são reinvestidos sozinhos); por
isso as curvas mostram patrimônio + proventos recebidos. Tesouro e outros títulos de renda
fixa ficam de fora das duas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from carteira import config, limpeza, otimizacao, rentabilidade

COMO_VOCE_FEZ = "Como você fez"
APLICADO = "Dinheiro que você colocou"
TIPOS_DE_CAIXA = ("compra",) + rentabilidade.ENTRADAS_DE_CAIXA
PASSO = 0.0001  # compra frações de cota (aproximação: a sobra em dinheiro fica de fora)


@dataclass
class Simulacao:
    total: pd.DataFrame  # por dia: patrimônio + proventos recebidos de cada carteira, e o dinheiro colocado
    patrimonio: pd.DataFrame  # por dia: só o patrimônio
    resumo: pd.DataFrame  # por carteira: valor hoje, proventos, TIR, retorno ao ano, risco, maior queda
    pesos_hoje: pd.DataFrame  # % de cada ativo hoje em cada carteira
    revisoes: int  # meses em que o site recalculou e comprou
    revisoes_com_modelo: dict[str, int]  # quantas dessas tinham histórico para o modelo
    primeira_com_modelo: dict[str, pd.Timestamp]  # quando o modelo decidiu pela primeira vez
    sem_cotacao: list[str]  # ativos seus sem cotação (avaliados pelo custo)
    inicio: pd.Timestamp
    fluxos: pd.DataFrame | None = None  # por dia: dinheiro novo que entrou em cada carteira
    proventos: pd.DataFrame | None = None  # por dia: proventos pagos por cada carteira

    def risco_desde(self, data) -> pd.DataFrame:
        """Rendimento, risco e maior queda de cada carteira a partir de uma data."""
        return pd.DataFrame({n: _risco_e_retorno(self.patrimonio[n][data:], self.proventos[n][data:],
                                                 self.fluxos[n][data:]) for n in self.patrimonio.columns}).T


# ==========================================
# PREÇOS E QUANTIDADES
# ==========================================
def _fator_futuro(eventos: pd.Series, dias: pd.DatetimeIndex) -> np.ndarray:
    """Produto dos fatores de desdobro posteriores a cada dia (desfaz o ajuste do Yahoo)."""
    fator = np.ones(len(dias))
    for data, razao in eventos[eventos > 0].items():
        fator = np.where(dias < data, fator * float(razao), fator)
    return fator


def _desdobros_da_b3(t: pd.DataFrame, ativo: str) -> pd.Series:
    """Fatores de desdobro/bonificação/grupamento tirados do próprio extrato."""
    linhas = t[t["ativo"] == ativo].sort_values("data")
    qtd, eventos = 0.0, {}
    for _, x in linhas.iterrows():
        sinal = rentabilidade.SINAL_QUANTIDADE.get(x["tipo"])
        if sinal is None:
            continue
        q = float(x["quantidade"])
        if x["tipo"] in ("desdobro", "bonificação em ativos", "grupamento") and qtd > 0:
            novo = qtd + sinal * q
            if novo > 0:
                eventos[x["data"]] = eventos.get(x["data"], 1.0) * novo / qtd
        qtd = max(qtd + sinal * q, 0.0)
    return pd.Series(eventos, dtype=float)


def _conversoes_na_mesma_data(t: pd.DataFrame) -> pd.DataFrame:
    """Numa conversão (um fundo vira outro), a B3 lança as cotas novas ("atualização") e só
    dias depois o resgate das antigas. Para não contar as duas ao mesmo tempo, a saída das
    antigas passa para o dia em que as novas entraram (o dinheiro continua na data real)."""
    t = t.copy()
    novas = t[t["tipo"] == "atualização"]
    for i, r in t[t["tipo"] == "resgate"].iterrows():
        perto = novas[(novas["ativo"] != r["ativo"]) & ((novas["data"] - r["data"]).abs() <= pd.Timedelta(days=10))]
        if not perto.empty:
            t.loc[len(t) + 10_000 + i] = {**r.to_dict(), "data": perto["data"].min(), "valor_total": 0.0,
                                          "custos": 0.0, "tipo": "resgate"}
            t.at[i, "quantidade"] = 0.0  # o resgate original fica só com o dinheiro
    return t.sort_values("data").reset_index(drop=True)


def _custo_no_tempo(t: pd.DataFrame, ativo: str, dias: pd.DatetimeIndex) -> pd.Series:
    """Quanto custou a posição ainda aberta, dia a dia (para ativos sem cotação)."""
    linhas = t[t["ativo"] == ativo].sort_values("data")
    qtd, custo, pontos = 0.0, 0.0, {}
    for _, x in linhas.iterrows():
        sinal = rentabilidade.SINAL_QUANTIDADE.get(x["tipo"])
        q = float(x["quantidade"])
        if x["tipo"] == "compra":
            custo += float(x["valor_total"]) + float(x["custos"])
        elif sinal is not None and sinal < 0 and x["tipo"] != "grupamento" and qtd > 0:
            custo *= max(1.0 - q / qtd, 0.0)
        if sinal is not None:
            qtd = max(qtd + sinal * q, 0.0)
        if qtd <= 1e-9:
            custo = 0.0
        pontos[x["data"]] = custo
    s = pd.Series(pontos, dtype=float).groupby(level=0).last()
    return s.reindex(s.index.union(dias)).ffill().reindex(dias).fillna(0.0)


def _risco_e_retorno(valor: pd.Series, proventos: pd.Series, fluxo: pd.Series) -> dict[str, float]:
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
    return {
        "retorno_anual": float(indice.iloc[-1] ** (1 / anos) - 1) if anos > 0 else np.nan,
        "risco": float(semanal.std(ddof=1) * np.sqrt(config.SEMANAS_POR_ANO)),
        "maior_queda": float((indice / indice.cummax() - 1).min()),
        "fundo_da_queda": (indice / indice.cummax() - 1).idxmin(),
    }


# ==========================================
# O QUE O SITE MANDARIA COMPRAR NUMA DATA
# ==========================================
def _alvo_na_data(data: pd.Timestamp, universo: list[str], valores_reais: pd.Series, classes: pd.Series,
                  retornos: pd.DataFrame, metas: pd.Series, criterio: str, anos: float,
                  teto: float) -> tuple[pd.Series, bool]:
    """% ideal de cada ativo do universo naquela data, só com o passado. Devolve (alvo, usou o modelo).
    Como no site, um ativo sem histórico para o modelo mantém, dentro da classe, a fatia que
    você mesmo dava a ele naquela data (`valores_reais`)."""
    passado = retornos.loc[retornos.index < data]
    min_semanas = config.MIN_SEMANAS_ATIVO
    dentro = [a for a in universo if a in passado.columns and passado[a].notna().sum() >= min_semanas]
    if dentro and len(passado[dentro].dropna()) < min_semanas // 2:
        dentro = []
    presentes = classes.reindex(universo)
    metas_aqui = metas[metas.index.isin(presentes.unique())]
    metas_aqui = metas_aqui[metas_aqui > 0]
    if metas_aqui.empty:  # nenhuma meta para as classes que você tinha: partes iguais por classe
        metas_aqui = pd.Series(1.0, index=presentes.unique())
    carteira = pd.DataFrame({"ativo": universo, "classe": presentes.to_numpy(),
                             "valor_atual": valores_reais.reindex(universo).fillna(0.0).to_numpy() + 1e-6})
    m = otimizacao.distribuir_metas(carteira, metas_aqui / metas_aqui.sum(), dentro)
    fatia = float(sum(m.fatia_modelo.values()))
    modelados = [a for a in dentro if presentes[a] in m.fatia_modelo]
    if not modelados or fatia <= 0:
        alvo = m.ideal_fixo
        return (alvo / alvo.sum()), False
    try:
        e = otimizacao.estimar(passado, modelados, anos)
        grupos = [presentes[a] for a in modelados]
        alvo_grupo = {k: v / fatia for k, v in m.fatia_modelo.items()}
        w = otimizacao.pesos_com_classes(e, grupos, alvo_grupo, teto / fatia, criterio)
    except (ValueError, np.linalg.LinAlgError):
        return (m.ideal_fixo / m.ideal_fixo.sum()) if m.ideal_fixo.sum() > 0 else pd.Series(
            1.0 / len(universo), index=universo), False
    alvo = pd.concat([m.ideal_fixo, pd.Series(w * fatia, index=modelados)])
    alvo = alvo[~alvo.index.str.endswith("(a definir)")]
    return alvo / alvo.sum(), True


# ==========================================
# SIMULAÇÃO
# ==========================================
def simular(transacoes: pd.DataFrame, fechamento: pd.DataFrame, por_cota: pd.DataFrame,
            desdobros: pd.DataFrame | None, classes: pd.Series, metas: pd.Series, criterios: dict[str, str],
            anos: float, teto: float, hoje: pd.Timestamp, proventos_reais: pd.DataFrame | None = None) -> Simulacao:
    """`fechamento`, `por_cota` e `desdobros` vêm do Yahoo (corrigidos por desdobros).
    `classes`: classe de cada ativo. `metas`: fração do patrimônio de cada classe (as de bolsa
    são reescaladas para somar 100%). `criterios`: chave do critério → nome da curva. `teto`:
    máximo por ativo, em fração da parte de bolsa."""
    bolsa = set(config.CLASSES_BOLSA)
    t = transacoes[transacoes["classe"].isin(bolsa) & transacoes["tipo"].isin(
        set(rentabilidade.SINAL_QUANTIDADE) | set(TIPOS_DE_CAIXA))].copy()
    if t.empty:
        raise ValueError("Nenhuma compra de ações, FIIs, Fiagro ou ETFs no extrato.")
    t = _conversoes_na_mesma_data(t)
    inicio = t["data"].min()
    dias = pd.bdate_range(inicio, hoje)
    ativos = sorted(t["ativo"].unique())
    com_cotacao = [a for a in ativos if a in fechamento.columns and fechamento[a].notna().any()]
    sem_cotacao = [a for a in ativos if a not in com_cotacao and (t.loc[t["ativo"] == a, "tipo"] == "compra").any()]

    # preço corrigido (Yahoo) e preço como estava na corretora naquele dia
    preco = fechamento.reindex(columns=com_cotacao)
    preco = preco.reindex(preco.index.union(dias)).ffill().reindex(dias)
    fator = pd.DataFrame(1.0, index=dias, columns=com_cotacao)
    for a in com_cotacao:
        ev = desdobros[a] if desdobros is not None and a in desdobros.columns else pd.Series(dtype=float)
        ev = ev[ev > 0]
        if ev.empty:
            ev = _desdobros_da_b3(t, a)
        fator[a] = _fator_futuro(ev, dias)
    # para avaliar a sua carteira, um ativo que começou a ser negociado dias depois de entrar na
    # sua conta (ex.: fundo novo de uma conversão) usa o primeiro fechamento que houver
    preco_nominal = (preco * fator).bfill(limit=20)

    # proventos por cota corrigidos, no pregão seguinte se caírem fora de um
    prov = por_cota.reindex(columns=com_cotacao).fillna(0.0)
    prov = prov[(prov.index >= inicio) & (prov.index <= hoje)]
    pos = dias.searchsorted(prov.index)
    prov = prov[pos < len(dias)]
    prov.index = dias[pos[pos < len(dias)]]
    prov = prov.groupby(level=0).sum().reindex(dias).fillna(0.0)

    # ===== como você fez =====
    qtd = rentabilidade.quantidades_no_tempo(t, ativos, dias)
    valor_real = (qtd[com_cotacao] * preco_nominal.fillna(0.0)).sum(axis=1)
    # sem cotação ainda (antes do primeiro pregão no Yahoo) ou nunca: pelo custo
    faltou = qtd[com_cotacao].gt(0) & preco_nominal.isna()
    for a in com_cotacao:
        if faltou[a].any():
            valor_real = valor_real + _custo_no_tempo(t, a, dias).where(faltou[a], 0.0)
    for a in sem_cotacao:
        valor_real = valor_real + _custo_no_tempo(t, a, dias)

    caixa = t[t["tipo"].isin(TIPOS_DE_CAIXA)].copy()
    caixa["fluxo"] = np.where(caixa["tipo"] == "compra", caixa["valor_total"] + caixa["custos"],
                              -(caixa["valor_total"] - caixa["custos"]))  # + = dinheiro que entrou na carteira
    fluxo_dia = caixa.groupby("data")["fluxo"].sum()
    fluxo_real = fluxo_dia.reindex(dias).fillna(0.0)
    if proventos_reais is not None and not proventos_reais.empty:
        pr = proventos_reais[proventos_reais["ativo"].isin(ativos)]
        pr_pos = dias.searchsorted(pr["data"])
        ok = pr_pos < len(dias)
        prov_real = pd.Series(pr["valor"].to_numpy()[ok], index=dias[pr_pos[ok]]).groupby(level=0).sum()
        prov_real = prov_real.reindex(dias).fillna(0.0)
    else:
        vespera = qtd[com_cotacao].shift(1).fillna(0.0)
        prov_real = (vespera * prov * fator).sum(axis=1)

    # ===== seguindo o site =====
    mes = caixa["data"].dt.to_period("M")
    por_mes = caixa.groupby(mes).agg(fluxo=("fluxo", "sum"), data=("data", "max"))
    por_mes = por_mes[por_mes["fluxo"].abs() > 0.005]
    indice = limpeza.indice_retorno_total(fechamento.reindex(columns=com_cotacao), por_cota.reindex(columns=com_cotacao))
    retornos = otimizacao.retornos_semanais(indice)
    metas_bolsa = metas[metas.index.isin(bolsa)].astype(float)

    curvas_pat, curvas_prov, fluxos_sim, pesos_hoje, com_modelo, primeiras = {}, {}, {}, {}, {}, {}
    for criterio, nome in criterios.items():
        cotas = pd.Series(0.0, index=com_cotacao)
        sobra = 0.0
        pat = pd.Series(0.0, index=dias)
        provs = pd.Series(0.0, index=dias)
        fluxos = {}
        usados, primeira = 0, pd.NaT
        eventos = dict(zip(por_mes["data"], por_mes["fluxo"]))
        p_arr, d_arr = preco.to_numpy(), prov.to_numpy()
        for i, dia in enumerate(dias):
            provs.iat[i] = float(cotas.to_numpy() @ d_arr[i])  # cotas da véspera × provento por cota
            if dia in eventos:
                f = float(eventos[dia])
                p_dia = pd.Series(p_arr[i], index=com_cotacao)
                valores = (cotas * p_dia).fillna(0.0)
                if f > 0:
                    universo = [a for a in com_cotacao if qtd.at[dia, a] > 0 and pd.notna(p_dia[a])]
                    if universo:
                        reais = (qtd.loc[dia, universo] * preco_nominal.loc[dia, universo]).fillna(0.0)
                        alvo, usou = _alvo_na_data(dia, universo, reais, classes, retornos, metas_bolsa,
                                                   criterio, anos, teto)
                        usados += int(usou)
                        if usou and pd.isna(primeira):
                            primeira = dia
                        plano, resto = otimizacao.plano_aporte(valores.reindex(alvo.index).fillna(0.0), alvo,
                                                               p_dia.reindex(alvo.index), f + sobra,
                                                               pd.Series(PASSO, index=alvo.index))
                        compra = plano["comprar_rs"] / p_dia.reindex(plano.index)
                        cotas = cotas.add(compra.fillna(0.0), fill_value=0.0).reindex(com_cotacao).fillna(0.0)
                        sobra = resto
                    else:
                        sobra += f
                else:
                    total = float(valores.sum()) + sobra
                    tirar = min(-f, total)
                    if total > 0:
                        cotas = cotas * (1 - tirar / total)
                        sobra *= 1 - tirar / total
                fluxos[dia] = f
            pat.iat[i] = float(np.nansum(cotas.to_numpy() * p_arr[i])) + sobra
        curvas_pat[nome], curvas_prov[nome], fluxos_sim[nome] = pat, provs, pd.Series(fluxos)
        com_modelo[nome] = usados
        primeiras[nome] = primeira
        v = (cotas * preco.iloc[-1]).fillna(0.0)
        pesos_hoje[nome] = v / v.sum() if v.sum() > 0 else v

    curvas_pat = {COMO_VOCE_FEZ: valor_real, **curvas_pat}
    curvas_prov = {COMO_VOCE_FEZ: prov_real, **curvas_prov}
    patrimonio = pd.DataFrame(curvas_pat)
    total = patrimonio + pd.DataFrame({k: v.cumsum() for k, v in curvas_prov.items()})
    total[APLICADO] = fluxo_real.cumsum()

    linhas, fluxos_d, provs_d = {}, {}, {}
    for nome in patrimonio.columns:
        if nome == COMO_VOCE_FEZ:
            entradas, fluxo_d = fluxo_dia, fluxo_real
        else:
            entradas = fluxos_sim[nome]
            fluxo_d = entradas.reindex(dias).fillna(0.0)
        prov_d = curvas_prov[nome]
        fluxos_d[nome], provs_d[nome] = fluxo_d, prov_d
        fl = (-entradas).add(prov_d[prov_d > 0], fill_value=0.0).sort_index()
        final = float(patrimonio[nome].iloc[-1])
        linhas[nome] = {"valor_hoje": final, "proventos": float(prov_d.sum()), "total": final + float(prov_d.sum()),
                        "tir": rentabilidade.tir(fl[fl != 0], final, dias[-1]),
                        **_risco_e_retorno(patrimonio[nome], prov_d, fluxo_d)}
    v_real = (qtd[com_cotacao].iloc[-1] * preco_nominal.iloc[-1]).fillna(0.0)
    pesos = pd.DataFrame({COMO_VOCE_FEZ: v_real / v_real.sum() if v_real.sum() > 0 else v_real, **pesos_hoje})
    pesos = pesos[(pesos > 1e-4).any(axis=1)]
    return Simulacao(total, patrimonio, pd.DataFrame(linhas).T.infer_objects(), pesos, len(por_mes[por_mes["fluxo"] > 0]),
                     com_modelo, primeiras, sem_cotacao, inicio, pd.DataFrame(fluxos_d), pd.DataFrame(provs_d))
