"""Constantes da carteira OEM."""
from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

# Classes negociadas em bolsa: entram nos preços ao vivo e no otimizador.
CLASSES_BOLSA = ("Ação", "FII", "Fiagro", "Exterior")  # classes com cotação na B3 (Exterior = ETF/BDR)
TICKER_IBOVESPA = "^BVSP"

ANOS_HISTORICO = 6  # quanto histórico de preços buscar (no mínimo)
ANOS_ANTES_DA_PRIMEIRA_COMPRA = 3  # cotações antes da 1ª compra, para a simulação usar o modelo desde o começo
TETO_PADRAO = 0.10  # nenhum ativo passa de 10% do patrimônio
PASSO_RENDA_FIXA = 0.01  # o Tesouro Direto vende frações de 0,01 título
MIN_SEMANAS_ATIVO = 104  # um ativo precisa de 2 anos de cotações para entrar no otimizador
SEMANAS_POR_ANO = 52
DIAS_UTEIS_ANO = 252
