"""Dados de cada visitante do site aberto, guardados só na sessão dele (st.session_state).

Cada aba do navegador é uma sessão separada no Streamlit: o que uma pessoa sobe não aparece
para outra, e nada é gravado em disco. Ao subir uma planilha nova, tudo o que dependia da
anterior (metas digitadas, critério, validação, tipos corrigidos) é apagado.
"""
from __future__ import annotations

from collections.abc import MutableMapping

from carteira import b3

CHAVE_DADOS = "usuario"
CHAVE_ASSINATURA = "assinatura_planilhas"
PREFIXOS_DEPENDENTES = ("meta_", "criterio", "walk_forward", "editor_classes")


def limpar(estado: MutableMapping) -> None:
    """Apaga os dados do visitante e tudo o que dependia deles."""
    for chave in list(estado.keys()):
        if chave in (CHAVE_DADOS, CHAVE_ASSINATURA) or str(chave).startswith(PREFIXOS_DEPENDENTES):
            del estado[chave]


def carregar(estado: MutableMapping, movimentacao, posicao=None, nome_posicao: str | None = None,
             assinatura=None) -> b3.CarteiraDoExtrato | None:
    """Lê as planilhas e guarda a carteira na sessão. Se a assinatura (ids dos arquivos) não
    mudou, devolve o que já estava lá; se mudou, recomeça do zero."""
    if movimentacao is None:
        limpar(estado)
        return None
    if assinatura is not None and estado.get(CHAVE_ASSINATURA) == assinatura and CHAVE_DADOS in estado:
        return estado[CHAVE_DADOS]
    limpar(estado)
    mov = b3.ler_movimentacao(movimentacao)
    pos = b3.ler_posicao(posicao, nome_posicao) if posicao is not None else None
    carteira = b3.carteira_do_extrato(mov, pos)
    estado[CHAVE_DADOS] = carteira
    estado[CHAVE_ASSINATURA] = assinatura
    return carteira
