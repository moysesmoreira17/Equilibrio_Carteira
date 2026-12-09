"""Metas no endereço da página, para o visitante salvar nos favoritos.

Exemplo: ?acao=30&fii=34.17&fiagro=5.83&rf=20&exterior=10&novos_exterior=IVVB11
Nada vai para o servidor: o link é do visitante.
"""
from __future__ import annotations

import pandas as pd

CHAVES = {"Ação": "acao", "FII": "fii", "Fiagro": "fiagro", "Renda Fixa": "rf", "Exterior": "exterior"}


def montar(metas: pd.Series, novos: dict[str, list[str]]) -> dict[str, str]:
    params = {}
    for classe, chave in CHAVES.items():
        v = float(metas.get(classe, 0.0)) * 100
        if v > 0:
            params[chave] = f"{v:g}"
        if novos.get(classe):
            params[f"novos_{chave}"] = ",".join(novos[classe])
    return params


def ler(params) -> tuple[pd.Series, dict[str, list[str]]] | None:
    """Metas do link, se houver e se somarem 100% (±0,1); senão None."""
    from carteira.sessao import ler_codigos

    metas, novos = {}, {}
    for classe, chave in CHAVES.items():
        texto = params.get(chave)
        if texto not in (None, ""):
            try:
                v = float(str(texto).replace(",", "."))
            except ValueError:
                return None
            if v > 0:
                metas[classe] = v / 100.0
        codigos, _ = ler_codigos(params.get(f"novos_{chave}", ""))
        if codigos:
            novos[classe] = codigos
    if not metas or abs(sum(metas.values()) - 1.0) > 0.001:
        return None
    return pd.Series(metas), novos
