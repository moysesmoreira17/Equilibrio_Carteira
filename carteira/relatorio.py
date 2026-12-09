"""O "Baixar meu plano": as tabelas da página, com números de verdade, num Excel.

A página registra cada tabela enquanto é desenhada (`registrar`); no fim, `excel` monta o
arquivo. Fica tudo na sessão do visitante, como o resto: nada é gravado no servidor.
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

CHAVE = "_relatorio"


def comecar() -> None:
    st.session_state[CHAVE] = {}


def registrar(aba: str, tabela: pd.DataFrame) -> None:
    st.session_state.setdefault(CHAVE, {})[aba] = tabela.copy()


def tabelas() -> dict[str, pd.DataFrame]:
    return st.session_state.get(CHAVE, {})


def excel(abas: dict[str, pd.DataFrame]) -> bytes:
    """Colunas que começam com "%" saem como porcentagem; as que terminam em "(R$)", em reais."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nome, df in abas.items():
            nome = nome[:31]
            df.to_excel(w, sheet_name=nome, index=False)
            ws = w.sheets[nome]
            for j, coluna in enumerate(df.columns, start=1):
                letra = ws.cell(row=1, column=j).column_letter
                largura = max(len(str(coluna)), *(len(str(v)) for v in df[coluna].head(200))) if len(df) else len(str(coluna))
                ws.column_dimensions[letra].width = min(60, largura + 2)
                formato = "0.0%" if str(coluna).startswith("%") else "#,##0.00" if str(coluna).endswith("(R$)") else None
                if formato:
                    for i in range(2, len(df) + 2):
                        ws.cell(row=i, column=j).number_format = formato
    return buf.getvalue()
