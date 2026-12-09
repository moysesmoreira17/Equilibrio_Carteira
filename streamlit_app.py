"""Carteira em Equilíbrio: cada visitante sobe o próprio extrato da B3 e vê a análise.

Nada é gravado: os dados ficam só na sessão de quem subiu (a aba do navegador).
"""
import pandas as pd
import streamlit as st

from carteira import b3, pipeline, sessao, telas

st.set_page_config(page_title="Carteira em Equilíbrio", page_icon="📒", layout="wide")

TIPOS = ["Ação", "FII", "Fiagro", "Renda Fixa", "Exterior"]
PRIVACIDADE = (
    "🔒 **Nada é gravado.** A planilha fica só nesta aba do seu navegador: ninguém mais vê, e ao fechar a aba "
    "(ou apertar F5) tudo some."
)


def como_baixar() -> None:
    st.markdown(
        "**Como pegar os arquivos na B3 (2 minutos):**\n"
        "1. Entre em **investidor.b3.com.br** com o seu CPF.\n"
        "2. **Movimentação (obrigatória):** no menu da esquerda, **Extratos → Movimentação**. Em **Filtrar**, "
        "escolha o período **desde a sua primeira compra até hoje** e clique em **Baixar** (Excel).\n"
        "3. **Posição (opcional):** no menu da esquerda, **Minha carteira → Investimentos**. Na aba **Posição**, "
        "clique em **Baixar** (Excel). Ela mostra o Tesouro e outra renda fixa pelo valor de hoje e confere as "
        "quantidades.\n"
        "4. Suba os arquivos abaixo."
    )


# ==========================================
# BARRA LATERAL
# ==========================================
st.sidebar.title("📒 Carteira em Equilíbrio")
st.sidebar.markdown(
    "Suba o extrato da B3 e leia de cima para baixo:\n\n"
    "1️⃣ Sua carteira hoje (e quanto rendeu)\n\n"
    "2️⃣ Como seria a carteira ideal\n\n"
    "3️⃣ Onde aportar este mês"
)
st.sidebar.markdown("---")
st.sidebar.caption(PRIVACIDADE)
st.sidebar.caption(telas.AVISO_LEGAL)

# ==========================================
# PLANILHAS DO VISITANTE
# ==========================================
tem_dados = sessao.CHAVE_DADOS in st.session_state
if not tem_dados:
    st.title("📒 Carteira em Equilíbrio")
    st.markdown(
        "Veja a sua carteira de um jeito diferente: **quanto ela rendeu de verdade** contra o CDI, o Ibovespa e o "
        "IFIX, **quanto paga de proventos**, como seria a **divisão ideal** para diminuir o risco e **onde colocar "
        "o próximo aporte**, sem vender nada. Tudo a partir do extrato da Área do Investidor da B3."
    )
    st.info(PRIVACIDADE)

with st.expander("📤 Sua planilha", expanded=not tem_dados):
    if not tem_dados:
        como_baixar()
    arq_mov = st.file_uploader("Movimentação da B3 (.xlsx) — obrigatória", type=["xlsx"], key="up_mov")
    arq_pos = st.file_uploader("Posição da B3 (.xlsx) — opcional", type=["xlsx"], key="up_pos")
    assinatura = (getattr(arq_mov, "file_id", None), getattr(arq_pos, "file_id", None))
    if arq_mov is not None or tem_dados:
        try:
            if arq_mov is not None:
                sessao.carregar(st.session_state, arq_mov, arq_pos, getattr(arq_pos, "name", None), assinatura)
            elif isinstance(st.session_state.get(sessao.CHAVE_ASSINATURA), tuple):
                sessao.limpar(st.session_state)  # a pessoa tirou o arquivo: apaga tudo
        except b3.ErroExtrato as erro:
            sessao.limpar(st.session_state)
            st.error(str(erro))
        except Exception as erro:  # arquivo corrompido ou formato inesperado
            sessao.limpar(st.session_state)
            st.error(f"Não consegui ler o arquivo ({type(erro).__name__}). Confira se é o Excel baixado da B3.")
    if sessao.CHAVE_DADOS in st.session_state and st.button("🗑️ Apagar meus dados desta aba"):
        sessao.limpar(st.session_state)
        for chave in ("up_mov", "up_pos"):
            st.session_state.pop(chave, None)
        st.rerun()

usuario: b3.CarteiraDoExtrato | None = st.session_state.get(sessao.CHAVE_DADOS)
if usuario is None:
    st.stop()
if usuario.posicoes.empty:
    st.warning("A planilha não tem nenhuma posição em aberto. Confira se o período vai desde a sua primeira compra.")
    st.stop()

for aviso in usuario.avisos:
    st.caption(f"ℹ️ {aviso}")

# Tipo de cada ativo: o site adivinha pelo código; a pessoa pode corrigir (vale só nesta aba)
with st.expander("🏷️ Conferir o tipo de cada ativo"):
    st.caption("O site adivinha pelo código (final 11 = FII, por exemplo). Corrija o que estiver errado: ETFs de "
               "ações brasileiras são *Ação*; ETFs e BDRs de fora são *Exterior*.")
    tipos = st.data_editor(
        usuario.posicoes[["ativo", "classe"]].rename(columns={"ativo": "Ativo", "classe": "Tipo"}),
        column_config={"Ativo": st.column_config.TextColumn(disabled=True),
                       "Tipo": st.column_config.SelectboxColumn(options=TIPOS, required=True)},
        hide_index=True, key="editor_classes", width="stretch",
    )
mapa = dict(zip(tipos["Ativo"], tipos["Tipo"]))
posicoes_usuario = usuario.posicoes.assign(classe=usuario.posicoes["ativo"].map(mapa).fillna(usuario.posicoes["classe"]))
transacoes_usuario = usuario.transacoes.assign(
    classe=usuario.transacoes["ativo"].map(mapa).fillna(usuario.transacoes["classe"]))

ctx, avisos = pipeline.montar_contexto(
    posicoes_usuario, transacoes_usuario, pd.Series(dtype=float), origem="extrato da B3",
    proventos_exatos=usuario.proventos,
)
for aviso in avisos:
    st.warning(f"⚠️ {aviso}")
telas.pagina(ctx)
