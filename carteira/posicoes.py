"""Posição atual de cada ativo e histórico de compras (a "calculadora" de preço médio)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from carteira import config


def montar_carteira(posicoes: pd.DataFrame, precos_atuais: pd.Series | None = None) -> pd.DataFrame:
    """Uma linha por ativo, com o valor atual pela cotação mais recente disponível
    (Yahoo) ou, sem ela, pelo preço de referência (Posição da B3 ou último negócio)."""
    df = posicoes.copy()
    precos_atuais = precos_atuais if precos_atuais is not None else pd.Series(dtype=float)
    ao_vivo = df["ativo"].map(precos_atuais)
    df["preco_atual"] = ao_vivo.where(ao_vivo.notna(), df["preco_referencia"])
    df["fonte_preco"] = np.where(ao_vivo.notna(), "Yahoo", "Referência")
    df["valor_atual"] = (df["quantidade"] * df["preco_atual"]).fillna(0.0)
    investido = df["valor_investido"].where(df["valor_investido"] > 0)
    df["variacao"] = df["valor_atual"] / investido - 1
    df["retorno_total"] = (df["valor_atual"] + df["proventos"] - df["valor_investido"]) / investido
    df["peso"] = df["valor_atual"] / df["valor_atual"].sum()
    return df


def incluir_ativos_novos(posicoes: pd.DataFrame, novos: dict[str, list[str]]) -> pd.DataFrame:
    """Acrescenta, com quantidade zero, os ativos que você quer passar a ter e ainda não tem
    (ex.: IVVB11 para a meta de Exterior). Eles entram no modelo e no plano de aporte."""
    existentes = set(posicoes["ativo"])
    linhas = []
    for classe, ativos in novos.items():
        for ativo in ativos:
            if ativo not in existentes:
                linhas.append({"ativo": ativo, "classe": classe, "quantidade": 0.0, "preco_medio": 0.0,
                               "preco_medio_ajustado": 0.0, "valor_investido": 0.0, "proventos": 0.0,
                               "preco_referencia": np.nan, "data_referencia": posicoes["data_referencia"].max()})
    if not linhas:
        return posicoes
    return pd.concat([posicoes, pd.DataFrame(linhas)], ignore_index=True)


def resumo(carteira: pd.DataFrame) -> dict[str, float]:
    investido, atual, proventos = carteira["valor_investido"].sum(), carteira["valor_atual"].sum(), carteira["proventos"].sum()
    return {
        "investido": investido,
        "atual": atual,
        "proventos": proventos,
        "variacao": atual / investido - 1,
        "retorno_total": (atual + proventos - investido) / investido,
    }


def alocacao_por_classe(carteira: pd.DataFrame) -> pd.DataFrame:
    g = carteira.groupby("classe", sort=False)[["valor_investido", "valor_atual", "proventos"]].sum()
    g["peso"] = g["valor_atual"] / g["valor_atual"].sum()
    return g.sort_values("valor_atual", ascending=False)


def compras_e_vendas(transacoes: pd.DataFrame) -> pd.DataFrame:
    return transacoes[transacoes["tipo"].isin(["compra", "venda"])].copy()


def historico_ativo(transacoes: pd.DataFrame, ativo: str) -> pd.DataFrame:
    """Cada compra e venda do ativo, com a quantidade acumulada e o preço médio depois
    dela (vendas não mudam o preço médio). Eventos como desdobros e conversões não
    entram aqui: a posição oficial continua sendo a do extrato."""
    t = compras_e_vendas(transacoes)
    t = t[t["ativo"] == ativo].sort_values("data", kind="stable")
    linhas, quantidade, custo = [], 0.0, 0.0
    for _, r in t.iterrows():
        if r["tipo"] == "compra":
            custo += r["valor_total"]
            quantidade += r["quantidade"]
        else:
            if quantidade > 0:
                custo *= max(0.0, quantidade - r["quantidade"]) / quantidade
            quantidade = max(0.0, quantidade - r["quantidade"])
        linhas.append({
            "data": r["data"], "tipo": r["tipo"], "quantidade": r["quantidade"], "preco": r["preco"],
            "valor": r["valor_total"], "quantidade_acumulada": quantidade,
            "preco_medio": custo / quantidade if quantidade > 0 else np.nan,
        })
    return pd.DataFrame(linhas)


def datas_de_compra(transacoes: pd.DataFrame) -> pd.DataFrame:
    """Primeira e última compra, número de compras e total comprado por ativo."""
    c = transacoes[transacoes["tipo"] == "compra"]
    g = c.groupby("ativo").agg(
        primeira_compra=("data", "min"), ultima_compra=("data", "max"),
        compras=("data", "size"), total_comprado=("valor_total", "sum"),
    )
    return g


def aportes_mensais(transacoes: pd.DataFrame) -> pd.DataFrame:
    """Compras, vendas e aporte líquido por mês."""
    t = compras_e_vendas(transacoes).copy()
    t["mes"] = t["data"].dt.to_period("M").dt.to_timestamp()
    t["sinal"] = np.where(t["tipo"] == "compra", 1.0, -1.0)
    g = t.pivot_table(index="mes", columns="tipo", values="valor_total", aggfunc="sum", fill_value=0.0)
    for coluna in ("compra", "venda"):
        if coluna not in g:
            g[coluna] = 0.0
    g["liquido"] = g["compra"] - g["venda"]
    return g[["compra", "venda", "liquido"]]


def ativos_de_bolsa(carteira: pd.DataFrame) -> list[str]:
    return carteira.loc[carteira["classe"].isin(config.CLASSES_BOLSA), "ativo"].tolist()
