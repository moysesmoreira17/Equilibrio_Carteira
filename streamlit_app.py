"""Carteira em Equilíbrio: cada visitante sobe o próprio extrato da B3 e vê a análise.

Nada é gravado: os dados ficam só na sessão de quem subiu (a aba do navegador).
"""
import pandas as pd
import streamlit as st

from carteira import b3, link, pipeline, posicoes, relatorio, sessao, telas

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

# ==========================================
# METAS DO VISITANTE (obrigatórias para os passos 2 e 3)
# ==========================================
hoje_classe = (posicoes_usuario.assign(v=posicoes_usuario["quantidade"] * posicoes_usuario["preco_referencia"])
               .groupby("classe")["v"].sum())
hoje_classe = hoje_classe / hoje_classe.sum() if hoje_classe.sum() > 0 else hoje_classe
do_link = link.ler(st.query_params)
if do_link is not None and "metas_usuario" not in st.session_state:
    st.session_state.metas_usuario, st.session_state.novos_usuario = do_link
metas_ok = "metas_usuario" in st.session_state
with st.expander("🎯 Suas metas: quanto você quer em cada tipo de investimento", expanded=not metas_ok):
    st.markdown(
        "Coloque a **% do patrimônio** que você quer em cada classe, **inclusive as que ainda não tem** (por "
        "exemplo, Exterior). Para uma classe nova, ou para começar a comprar um ativo que você ainda não tem, "
        "escreva o código (ex.: **IVVB11** para Exterior, **KNRI11** para FII). Com isso o site diz o que comprar."
    )
    with st.form("form_metas"):
        colunas = st.columns(len(TIPOS))
        metas_digitadas, novos_digitados = {}, {}
        for col, classe in zip(colunas, TIPOS):
            atual = float(hoje_classe.get(classe, 0.0))
            col.caption(f"Hoje: {atual * 100:.1f}%".replace(".", ","))
            inicial = float(st.session_state.metas_usuario.get(classe, 0.0)) if metas_ok else atual
            metas_digitadas[classe] = col.number_input(f"{classe} (%)", 0.0, 100.0, round(inicial * 100, 2), 0.5,
                                                       key=f"meta_{classe}")
            if classe != "Renda Fixa":
                ja = ", ".join(st.session_state.get("novos_usuario", {}).get(classe, [])) if metas_ok else ""
                novos_digitados[classe] = col.text_input("Ativos novos", value=ja, key=f"novos_{classe}",
                                                         placeholder="IVVB11" if classe == "Exterior" else "códigos")
        confirmar = st.form_submit_button("✅ Confirmar metas", type="primary")
    if confirmar:
        soma = sum(metas_digitadas.values())
        novos, invalidos = {}, []
        for classe, texto in novos_digitados.items():
            bons, ruins = sessao.ler_codigos(texto)
            invalidos += ruins
            if bons:
                novos[classe] = bons
        if abs(soma - 100.0) > 0.1:
            st.error(f"As metas somam {soma:.1f}%. Ajuste para fechar 100%.".replace(".", ","))
        elif invalidos:
            st.error(f"Códigos que não reconheci: {', '.join(invalidos)}. Use o código da B3 (ex.: IVVB11).")
        else:
            st.session_state.metas_usuario = pd.Series({k: v / 100.0 for k, v in metas_digitadas.items() if v > 0})
            st.session_state.novos_usuario = novos
            st.session_state.pop("walk_forward", None)
            st.query_params.from_dict(link.montar(st.session_state.metas_usuario, novos))
            st.rerun()
    if metas_ok:
        m = st.session_state.metas_usuario
        st.caption("Metas em uso: " + " · ".join(f"{k} {v * 100:.1f}%".replace(".", ",") for k, v in m.items())
                   + (" · Ativos novos: " + ", ".join(sum(st.session_state.novos_usuario.values(), []))
                      if st.session_state.get("novos_usuario") else ""))
        st.caption("🔖 **Salve o endereço desta página nos favoritos:** as suas metas ficam no link, e na próxima "
                   "visita é só subir a planilha. (Elas ficam só no link, que é seu; o site não grava nada.)")

metas = st.session_state.get("metas_usuario", pd.Series(dtype=float))
novos = st.session_state.get("novos_usuario", {})
posicoes_usuario = posicoes.incluir_ativos_novos(posicoes_usuario, novos)
ctx, avisos = pipeline.montar_contexto(
    posicoes_usuario, transacoes_usuario, metas, origem="extrato da B3",
    proventos_exatos=usuario.proventos,
)
for aviso in avisos:
    st.warning(f"⚠️ {aviso}")
telas.pagina(ctx)

# ==========================================
# BAIXAR MEU PLANO
# ==========================================
abas = relatorio.tabelas()
if abas:
    resumo = pd.DataFrame({
        "Item": ["Data", "Metas", "Ativos novos", "Aviso"],
        "Valor": [ctx.hoje.strftime("%d/%m/%Y"),
                  " · ".join(f"{k} {v * 100:.1f}%" for k, v in metas.items()) or "não definidas",
                  ", ".join(sum(novos.values(), [])) or "—",
                  "Ferramenta de estudo; não é recomendação de investimento."],
    })
    arquivo = relatorio.excel({"Resumo": resumo, **abas})
    nome = f"meu-plano-{ctx.hoje:%Y-%m-%d}.xlsx"
    st.download_button("📥 Baixar meu plano (Excel)", arquivo, nome, width="stretch", key="baixar_plano_fim",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.sidebar.download_button("📥 Baixar meu plano (Excel)", arquivo, nome, key="baixar_plano_lado",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
