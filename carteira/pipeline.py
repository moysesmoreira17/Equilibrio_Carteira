"""Do que a pessoa tem (posições e transações) ao contexto completo da página: cotações,
limpeza, carteira a preço de hoje, proventos com data, rentabilidade contra os índices.

Cada visitante sobe o próprio extrato da B3. O cache aqui guarda só dados públicos
(cotações, CDI, índices), compartilhados entre visitantes; nada pessoal entra nele.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from carteira import config, dados, limpeza, posicoes, rentabilidade, telas


@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def carregar_cotacoes(ativos: tuple[str, ...], inicio: str) -> dados.Cotacoes:
    return dados.buscar_cotacoes(list(ativos), inicio)


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=8)
def carregar_cdi(inicio: str) -> pd.Series:
    return dados.buscar_cdi(inicio)


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=8)
def carregar_indices(inicio: str) -> dict[str, pd.Series]:
    return dados.buscar_indices(inicio)


def _inicio(transacoes: pd.DataFrame, hoje: pd.Timestamp) -> str:
    """Começo do mês da primeira transação (ou 6 anos atrás), arredondado para o cache ser
    reaproveitado por quem começou no mesmo mês."""
    padrao = hoje - pd.DateOffset(years=config.ANOS_HISTORICO)
    primeira = transacoes["data"].min() if not transacoes.empty else padrao
    inicio = min(padrao, primeira - pd.DateOffset(months=1))
    return inicio.replace(day=1).strftime("%Y-%m-%d")


def montar_contexto(posicoes_brutas: pd.DataFrame, transacoes: pd.DataFrame, metas: pd.Series, *,
                    origem: str, proventos_exatos: pd.DataFrame | None = None,
                    proventos_novos: pd.DataFrame | None = None) -> tuple[telas.Contexto, list[str]]:
    """Monta o contexto da página. `origem` aparece nos textos ("extrato da B3").
    Com `proventos_exatos` (extrato da B3 com o histórico inteiro), eles valem; sem eles, os
    proventos com data são estimados e ajustados ao total de cada ativo."""
    avisos: list[str] = []
    hoje = pd.Timestamp.today().normalize()
    ativos_bolsa = posicoes_brutas.loc[posicoes_brutas["classe"].isin(config.CLASSES_BOLSA), "ativo"].tolist()
    todos_bolsa = dados.tickers_de_bolsa(transacoes, posicoes_brutas)
    inicio = _inicio(transacoes, hoje)
    vazio = pd.DataFrame()
    desdobros = None
    with st.spinner("🔄 Buscando cotações, proventos e índices..."):
        try:
            if not todos_bolsa:
                raise dados.ErroFonteDados("Nenhum ativo de bolsa para cotar")
            cot = carregar_cotacoes(tuple(sorted(todos_bolsa)), inicio)
            atuais = [a for a in ativos_bolsa if a in cot.fechamento.columns]
            indice, fechamento, removidos = limpeza.preparar(cot.fechamento[atuais], cot.proventos[atuais])
            conferencia = limpeza.conferir_com_compras(fechamento, transacoes, cot.desdobros, hoje - pd.DateOffset(years=3))
            por_cota, desdobros = cot.proventos, cot.desdobros
        except dados.ErroFonteDados as erro:
            indice = fechamento = por_cota = conferencia = vazio
            removidos = pd.Series(dtype=int)
            avisos.append(f"{erro}. Valores pelo preço de referência; carteira ideal e proventos indisponíveis.")
        try:
            cdi = carregar_cdi(inicio)
            cdi_ano = dados.cdi_anual(cdi)
        except dados.ErroFonteDados as erro:
            cdi, cdi_ano = None, None
            avisos.append(str(erro))
        indices = carregar_indices(inicio)

    ultimos = fechamento.ffill().iloc[-1] if not fechamento.empty else pd.Series(dtype=float)
    carteira = posicoes.montar_carteira(posicoes_brutas, ultimos)

    sem_proventos: list[str] = []
    if proventos_exatos is not None:
        proventos = proventos_exatos
        fonte = "extrato de Movimentação da B3 (datas e valores exatos)"
    elif not por_cota.empty:
        totais = posicoes_brutas.set_index("ativo")["proventos"].reindex(todos_bolsa)
        proventos, _ = rentabilidade.proventos_por_data(transacoes, por_cota, desdobros, totais)
        if proventos_novos is not None and not proventos_novos.empty:
            proventos = pd.concat([proventos, proventos_novos], ignore_index=True).sort_values("data")
        sem_proventos = [a for a in todos_bolsa if a not in por_cota.columns]
        fonte = ("estimados: provento por cota do Yahoo na data ex × as cotas que você tinha, ajustados para "
                 f"bater com o total do {origem} nos ativos atuais")
    else:
        proventos = pd.DataFrame(columns=["data", "ativo", "valor"])
        fonte = "indisponíveis agora"

    referencias = {}
    if cdi is not None:
        referencias["CDI"] = rentabilidade.nivel_do_cdi(cdi)
    referencias.update(indices)
    comparacao = None
    if not transacoes.empty:
        try:
            comparacao = rentabilidade.comparar(transacoes, proventos, float(carteira["valor_atual"].sum()), hoje,
                                                referencias)
        except (ValueError, ZeroDivisionError) as erro:
            avisos.append(f"Não foi possível calcular a rentabilidade ({type(erro).__name__}).")

    ctx = telas.Contexto(
        carteira=carteira, transacoes=transacoes, fechamento=fechamento, indice=indice,
        cdi_anual=cdi_ano, removidos=removidos, conferencia=conferencia, metas=metas,
        proventos=proventos, fonte_proventos=fonte, sem_proventos=sem_proventos,
        por_cota=por_cota, comparacao=comparacao, hoje=hoje, origem=origem,
    )
    return ctx, avisos
