"""Quanto a carteira rendeu de verdade e quanto ela paga de proventos.

Rentabilidade real
- Cada compra é dinheiro que saiu do seu bolso; cada venda, resgate, amortização, leilão de
  fração e provento é dinheiro que voltou. O valor de hoje fecha a conta.
- A taxa interna de retorno (TIR) desses fluxos é o quanto o seu dinheiro rendeu ao ano,
  levando em conta quando cada real entrou.
- Para comparar, os mesmos fluxos (mesmas datas e valores) vão para o CDI, o Ibovespa e o
  IFIX: quanto você teria hoje se tivesse feito exatamente os mesmos aportes neles.

Proventos por data
- Com o extrato da B3, os proventos vêm com data e valor exatos. Sem ele, as datas vêm do Yahoo
  (provento por cota na data ex) × a quantidade que você tinha na véspera, reconstruída das
  suas transações; depois cada ativo é ajustado para bater com o total informado.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

# Como cada tipo de transação mexe na quantidade de cotas
SINAL_QUANTIDADE = {
    "compra": 1.0, "venda": -1.0, "desdobro": 1.0, "bonificação em ativos": 1.0, "atualização": 1.0,
    "resgate": -1.0, "leilão de fração": -1.0, "grupamento": -1.0,
}
# Dinheiro que volta para você (além dos proventos)
ENTRADAS_DE_CAIXA = ("venda", "leilão de fração", "resgate", "amortização")
TIPO_PROVENTO = "provento"


EVENTOS_DE_COTAS = ("desdobro", "bonificação em ativos", "grupamento")


def eventos_de_desdobro(transacoes: pd.DataFrame) -> pd.DataFrame:
    """Desdobros, bonificações e grupamentos do extrato, com a razão (cotas depois ÷ antes)."""
    linhas = []
    t = transacoes[transacoes["tipo"].isin(SINAL_QUANTIDADE)].sort_values("data", kind="stable")
    for ativo, grupo in t.groupby("ativo"):
        qtd = 0.0
        for _, x in grupo.iterrows():
            novo = max(qtd + SINAL_QUANTIDADE[x["tipo"]] * float(x["quantidade"]), 0.0)
            if x["tipo"] in EVENTOS_DE_COTAS and qtd > 0 and novo > 0:
                linhas.append({"ativo": ativo, "data": x["data"], "razao": novo / qtd})
            qtd = novo
    return pd.DataFrame(linhas, columns=["ativo", "data", "razao"])


# ==========================================
# QUANTIDADES E PROVENTOS POR DATA
# ==========================================
def quantidades_no_tempo(transacoes: pd.DataFrame, ativos: list[str], datas: pd.DatetimeIndex) -> pd.DataFrame:
    """Cotas de cada ativo ao fim de cada data, a partir das transações (quantidade nominal,
    como estava na corretora naquele dia)."""
    t = transacoes[transacoes["ativo"].isin(ativos) & transacoes["tipo"].isin(SINAL_QUANTIDADE)].copy()
    t["delta"] = t["tipo"].map(SINAL_QUANTIDADE) * t["quantidade"].astype(float)
    diario = t.pivot_table(index="data", columns="ativo", values="delta", aggfunc="sum").reindex(columns=ativos).fillna(0.0)
    todas = diario.index.union(datas).sort_values()
    acumulado = diario.reindex(todas).fillna(0.0).cumsum()
    return acumulado.reindex(datas).clip(lower=0.0)


def _fator_desdobros_futuros(desdobros: pd.Series, datas: pd.DatetimeIndex) -> np.ndarray:
    """Para cada data, o produto dos fatores de desdobro/bonificação que vêm depois dela.
    O Yahoo corrige os proventos passados por esses eventos; multiplicar desfaz a correção."""
    eventos = desdobros[desdobros > 0]
    fator = np.ones(len(datas))
    for data, razao in eventos.items():
        fator = np.where(datas < data, fator * float(razao), fator)
    return fator


def proventos_por_data(transacoes: pd.DataFrame, por_cota: pd.DataFrame, desdobros: pd.DataFrame | None,
                       totais_ward: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Proventos recebidos por data e ativo (estimados), já ajustados ao total informado.
    Devolve (tabela data/ativo/valor, fator de ajuste por ativo)."""
    linhas, fatores = [], {}
    for ativo, total in totais_ward.items():
        if ativo not in por_cota.columns:
            continue
        p = por_cota[ativo]
        p = p[p > 0]
        if p.empty:
            continue
        nominal = p.to_numpy() * _fator_desdobros_futuros(
            desdobros[ativo] if desdobros is not None and ativo in desdobros.columns else pd.Series(dtype=float), p.index)
        vespera = p.index - pd.Timedelta(days=1)
        qtd = quantidades_no_tempo(transacoes, [ativo], vespera)[ativo].to_numpy()
        valor = nominal * qtd
        estimado = float(valor.sum())
        if estimado <= 0:
            continue
        fator = float(total) / estimado if pd.notna(total) and total > 0 else 1.0
        fatores[ativo] = fator
        for d, v in zip(p.index, valor * fator):
            if v > 0:
                linhas.append({"data": d, "ativo": ativo, "valor": float(v)})
    df = pd.DataFrame(linhas, columns=["data", "ativo", "valor"])
    return df.sort_values("data").reset_index(drop=True), pd.Series(fatores, dtype=float)


# ==========================================
# FLUXOS DE CAIXA E TIR
# ==========================================
def fluxos_de_caixa(transacoes: pd.DataFrame, proventos: pd.DataFrame) -> pd.Series:
    """Por data: negativo = dinheiro que você colocou; positivo = dinheiro que voltou."""
    t = transacoes.copy()
    saidas = t[t["tipo"] == "compra"]
    saidas = -(saidas["valor_total"].astype(float) + saidas["custos"].astype(float)).groupby(saidas["data"]).sum()
    entra = t[t["tipo"].isin(ENTRADAS_DE_CAIXA)]
    entra = (entra["valor_total"].astype(float) - entra["custos"].astype(float)).groupby(entra["data"]).sum()
    prov = proventos.groupby("data")["valor"].sum() if not proventos.empty else pd.Series(dtype=float)
    f = pd.concat([saidas, entra, prov]).groupby(level=0).sum()
    return f[f != 0].sort_index()


def tir(fluxos: pd.Series, valor_final: float, hoje: pd.Timestamp) -> float:
    """Taxa interna de retorno anual (XIRR) dos fluxos com o valor de hoje no fim."""
    datas = list(fluxos.index) + [hoje]
    valores = np.array(list(fluxos.to_numpy(dtype=float)) + [float(valor_final)])
    anos = np.array([(d - datas[0]).days / 365.25 for d in datas])

    def vpl(taxa):
        return float(np.sum(valores / (1.0 + taxa) ** anos))

    try:
        return float(brentq(vpl, -0.95, 10.0, maxiter=500))
    except ValueError:
        return float("nan")


def valor_num_indice(fluxos: pd.Series, nivel: pd.Series, hoje: pd.Timestamp) -> float:
    """Quanto você teria hoje fazendo os mesmos aportes e retiradas num índice.
    `nivel` é o índice (qualquer base), um valor por pregão."""
    nivel = nivel.dropna().sort_index()
    if nivel.empty:
        return float("nan")
    posicao = nivel.index.searchsorted(fluxos.index, side="right") - 1
    posicao = np.clip(posicao, 0, len(nivel) - 1)
    no_dia = nivel.to_numpy()[posicao]
    unidades = float(np.sum(-fluxos.to_numpy(dtype=float) / no_dia))
    return unidades * float(nivel.asof(hoje) if hoje >= nivel.index[0] else nivel.iloc[0])


def nivel_do_cdi(cdi_diario: pd.Series) -> pd.Series:
    """CDI (% ao dia, série 12 do BC) → índice acumulado."""
    return (1.0 + cdi_diario.sort_index() / 100.0).cumprod()


@dataclass
class Comparacao:
    tabela: pd.DataFrame  # por referência: valor hoje e TIR
    investido_liquido: float  # aportes − retiradas (sem proventos)
    proventos_total: float
    inicio: pd.Timestamp


def comparar(transacoes: pd.DataFrame, proventos: pd.DataFrame, valor_atual: float, hoje: pd.Timestamp,
             indices: dict[str, pd.Series]) -> Comparacao:
    """Sua carteira contra as mesmas datas e valores aplicados em cada índice."""
    fluxos = fluxos_de_caixa(transacoes, proventos)
    linhas = {"Sua carteira": {"valor_hoje": float(valor_atual), "tir": tir(fluxos, valor_atual, hoje)}}
    for nome, nivel in indices.items():
        if nivel is None or nivel.dropna().empty or nivel.dropna().index[0] > fluxos.index[0] + pd.Timedelta(days=10):
            continue
        final = valor_num_indice(fluxos, nivel, hoje)
        linhas[nome] = {"valor_hoje": final, "tir": tir(fluxos, final, hoje)}
    sem_prov = fluxos_de_caixa(transacoes, proventos.iloc[0:0] if not proventos.empty else proventos)
    return Comparacao(pd.DataFrame(linhas).T, float(-sem_prov.sum()),
                      float(proventos["valor"].sum()) if not proventos.empty else 0.0, fluxos.index[0])


# ==========================================
# RENDA PASSIVA
# ==========================================
def renda_por_ativo(carteira: pd.DataFrame, por_cota: pd.DataFrame, hoje: pd.Timestamp) -> pd.DataFrame:
    """Proventos dos últimos 12 meses por cota (base de cotas de hoje), dividend yield e a
    renda que a posição de hoje geraria em um ano."""
    c = carteira.set_index("ativo")
    inicio = hoje - pd.DateOffset(years=1)
    ultimos = por_cota.loc[(por_cota.index > inicio) & (por_cota.index <= hoje)]
    por_ativo = ultimos.sum().reindex(c.index).fillna(0.0)
    com_dado = c.index.isin(por_cota.columns)
    df = pd.DataFrame({
        "classe": c["classe"],
        "provento_12m_por_cota": por_ativo.where(com_dado, np.nan),
        "dy_12m": (por_ativo / c["preco_atual"]).where(com_dado, np.nan),
        "renda_12m": (por_ativo * c["quantidade"]).where(com_dado, np.nan),
        "valor_atual": c["valor_atual"],
    })
    return df


def historico_mensal(proventos: pd.DataFrame) -> pd.Series:
    if proventos.empty:
        return pd.Series(dtype=float)
    mes = proventos["data"].dt.to_period("M").dt.to_timestamp()
    return proventos.groupby(mes)["valor"].sum().sort_index()


def renda_com_pesos(valores: pd.Series, dy: pd.Series) -> float:
    """Renda anual de uma carteira com esses valores por ativo, pelo dividend yield de 12 meses."""
    dy = dy.reindex(valores.index)
    return float((valores * dy.fillna(0.0)).sum())
