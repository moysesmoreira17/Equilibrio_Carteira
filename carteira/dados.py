"""Leitura da carteira (arquivos do repositório privado) e das cotações.

Regras:
- Posições e transações vêm do extrato da B3 que cada visitante sobe (`b3.py`).
- Cotações (fechamento negociado, proventos e desdobros) vêm do Yahoo Finance (`.SA`); o
  retorno total é montado em `limpeza`, porque o fechamento ajustado do Yahoo tem erros.
- O CDI vem do Banco Central (SGS, série 12), para a taxa livre de risco.
- Nenhum valor é inventado: se uma fonte falhar, o painel avisa e usa só o que tem.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import date

import pandas as pd
import requests

from carteira import config

log = logging.getLogger(__name__)
URL_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados"


class ErroFonteDados(RuntimeError):
    """Uma fonte de dados não respondeu ou respondeu algo inutilizável."""


def ticker_yahoo(ativo: str) -> str:
    return ativo if ativo.startswith("^") else f"{ativo}.SA"


def _normalizar_indice(indice) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(indice)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


@dataclass
class Cotacoes:
    """O que vem do Yahoo, uma coluna por ativo, linhas por pregão."""
    fechamento: pd.DataFrame  # preço negociado (já corrigido por desdobros, sem proventos)
    proventos: pd.DataFrame  # R$ por cota na data ex (0 nos outros dias)
    desdobros: pd.DataFrame  # fator do desdobro/bonificação na data (0 nos outros dias)


def _coluna(bruto: pd.DataFrame, campo: str, tickers: dict[str, str]) -> pd.DataFrame:
    if isinstance(bruto.columns, pd.MultiIndex):
        if campo not in bruto.columns.get_level_values(0):
            return pd.DataFrame(index=bruto.index)
        df = bruto[campo].copy()
    else:
        if campo not in bruto.columns:
            return pd.DataFrame(index=bruto.index)
        df = bruto[[campo]].copy()
        df.columns = list(tickers)[:1]
    df = df.rename(columns=tickers)
    df.index = _normalizar_indice(df.index)
    return df


def buscar_cotacoes(ativos: list[str], inicio: str, tentativas: int = 3) -> Cotacoes:
    """Fechamentos, proventos e desdobros diários do Yahoo. Ativos que o Yahoo não devolver
    ficam de fora (sem coluna). O retorno total é montado depois, em `limpeza`."""
    import yfinance as yf

    tickers = {ticker_yahoo(a): a for a in ativos}
    motivo = "resposta vazia"
    for tentativa in range(tentativas):
        try:
            bruto = yf.download(list(tickers), start=inicio, auto_adjust=False, actions=True,
                                progress=False, threads=True)
            if bruto is not None and not bruto.empty:
                fechamento = _coluna(bruto, "Close", tickers)
                fechamento = fechamento.loc[:, fechamento.notna().any()].sort_index()
                if not fechamento.empty:
                    colunas = fechamento.columns
                    proventos = _coluna(bruto, "Dividends", tickers).reindex(index=fechamento.index, columns=colunas)
                    desdobros = _coluna(bruto, "Stock Splits", tickers).reindex(index=fechamento.index, columns=colunas)
                    return Cotacoes(fechamento, proventos.fillna(0.0), desdobros.fillna(0.0))
        except Exception as erro:  # o yfinance levanta muitos tipos diferentes
            motivo = type(erro).__name__
        log.warning("Yahoo: tentativa %d falhou (%s)", tentativa + 1, motivo)
        if tentativa < tentativas - 1:
            time.sleep(1.5)
    raise ErroFonteDados(f"Yahoo Finance: {motivo}")


INDICES_YAHOO = {"^BVSP": "Ibovespa", "IFIX.SA": "IFIX", "XFIX11.SA": "IFIX (via ETF XFIX11)"}


def buscar_indices(inicio: str) -> dict[str, pd.Series]:
    """Ibovespa e IFIX (índices de retorno total) do Yahoo. Se o IFIX não vier, usa o ETF
    XFIX11, que o replica. Devolve só o que veio."""
    import yfinance as yf

    try:
        bruto = yf.download(list(INDICES_YAHOO), start=inicio, auto_adjust=True, progress=False, threads=True)
        fechamento = bruto["Close"] if isinstance(bruto.columns, pd.MultiIndex) else bruto[["Close"]]
    except Exception as erro:  # o yfinance levanta muitos tipos diferentes
        log.warning("Yahoo (índices): %s", type(erro).__name__)
        return {}
    fechamento.index = _normalizar_indice(fechamento.index)
    saida = {}
    for ticker, nome in INDICES_YAHOO.items():
        if ticker in fechamento and fechamento[ticker].notna().sum() > 20:
            saida[nome] = fechamento[ticker].dropna()
    if "IFIX" in saida:
        saida.pop("IFIX (via ETF XFIX11)", None)
    return saida


def tickers_de_bolsa(transacoes: pd.DataFrame, posicoes: pd.DataFrame) -> list[str]:
    """Todos os códigos de bolsa que você já teve (para os proventos dos que já vendeu),
    sem direitos e recibos de subscrição (finais 12 a 15)."""
    atuais = posicoes.loc[posicoes["classe"].isin(config.CLASSES_BOLSA), "ativo"].tolist()
    historico = transacoes.loc[transacoes["tipo"] == "compra", "ativo"].unique().tolist()
    validos = [a for a in historico if re.fullmatch(r"[A-Z]{4}\d{1,2}", a) and not re.fullmatch(r"[A-Z]{4}1[2-5]", a)]
    return list(dict.fromkeys(atuais + validos))


def buscar_cdi(inicio: str, hoje: date | None = None) -> pd.Series:
    """CDI diário (% ao dia) do Banco Central, em janelas de até 10 anos."""
    hoje = pd.Timestamp(hoje or date.today())
    partes, atual = [], pd.Timestamp(inicio)
    while atual <= hoje:
        fim = min(hoje, atual + pd.DateOffset(years=9))
        params = {"formato": "json", "dataInicial": atual.strftime("%d/%m/%Y"), "dataFinal": fim.strftime("%d/%m/%Y")}
        try:
            resposta = requests.get(URL_SGS, params=params, timeout=15)
            dados = resposta.json() if resposta.status_code == 200 else None
        except (requests.RequestException, ValueError) as erro:
            raise ErroFonteDados(f"Banco Central (CDI): {type(erro).__name__}") from erro
        if not isinstance(dados, list):
            raise ErroFonteDados(f"Banco Central (CDI): HTTP {resposta.status_code}")
        partes.extend(dados)
        atual = fim + pd.Timedelta(days=1)
    if not partes:
        raise ErroFonteDados("Banco Central (CDI): nenhum dado")
    serie = pd.Series(
        pd.to_numeric([p["valor"] for p in partes], errors="coerce"),
        index=pd.to_datetime([p["data"] for p in partes], dayfirst=True),
        name="CDI",
    )
    return serie[~serie.index.duplicated(keep="last")].dropna().sort_index()


def cdi_anual(cdi_diario: pd.Series, dias: int = 21) -> float:
    """CDI anualizado (fração), pela média dos últimos `dias` dias úteis."""
    taxa_dia = cdi_diario.iloc[-dias:].mean() / 100
    return float((1 + taxa_dia) ** config.DIAS_UTEIS_ANO - 1)
