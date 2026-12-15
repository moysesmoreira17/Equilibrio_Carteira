"""Página guiada do Terminal OEM · Carteira: três passos, do que você tem ao que comprar.

1. Sua carteira hoje
2. Como seria a carteira ideal (todos os ativos, % hoje × % ideal do patrimônio)
3. Onde aportar este mês (só compras)
e, recolhido no fim, os detalhes técnicos para quem quiser conferir o modelo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from carteira import config, otimizacao, posicoes, relatorio, rentabilidade, simulacao

AVISO_LEGAL = (
    "⚠️ Ferramenta de estudo. Os números saem de dados passados e de um modelo; não garantem resultados "
    "futuros e não são recomendação de investimento."
)
CORES = {"Ação": "#00BFFF", "FII": "#F7931A", "Fiagro": "#00FF7F", "Renda Fixa": "#FFD700", "Exterior": "#FF4B4B"}
NOMES_CLASSE = {"Ação": "ações", "FII": "FIIs", "Fiagro": "Fiagro", "Renda Fixa": "renda fixa (Tesouro)", "Exterior": "exterior"}
ROTULO_CLASSE = {"Ação": "Ações", "FII": "FIIs", "Fiagro": "Fiagro", "Renda Fixa": "Renda Fixa", "Exterior": "Exterior"}
TOLERANCIA = 0.0025  # diferença de até 0,25 p.p. conta como "no ideal"


@dataclass
class Contexto:
    carteira: pd.DataFrame  # uma linha por ativo, com valor atual
    transacoes: pd.DataFrame
    fechamento: pd.DataFrame  # preço negociado limpo (sem os pregões errados), uma coluna por ativo
    indice: pd.DataFrame  # retorno total (proventos reinvestidos), base 1
    cdi_anual: float | None
    removidos: pd.Series  # pregões descartados por ativo na limpeza
    conferencia: pd.DataFrame  # preço pago × fechamento do Yahoo
    metas: pd.Series  # meta de cada classe (fração do patrimônio), do arquivo dados/metas.csv
    proventos: pd.DataFrame  # data, ativo, valor (recebidos)
    fonte_proventos: str
    sem_proventos: list[str]  # ativos (inclusive vendidos) sem dados de proventos
    por_cota: pd.DataFrame  # provento por cota na data ex (Yahoo)
    comparacao: rentabilidade.Comparacao | None
    hoje: pd.Timestamp
    origem: str = "extrato da B3"  # de onde vieram posições e preço médio
    fechamento_todos: pd.DataFrame | None = None  # inclusive ativos já vendidos (para a simulação)
    desdobros: pd.DataFrame | None = None
    classes: pd.Series | None = None  # classe de cada ativo que você já teve


@dataclass
class Modelo:
    dentro: list[str]  # ativos com histórico suficiente
    fora: list[str]  # com o motivo
    retornos: pd.DataFrame
    estimativa: otimizacao.Estimativa
    grupos: list[str]  # classe de cada ativo do modelo
    alvo_grupo: dict[str, float]  # fração da parte do modelo em cada classe
    metas: otimizacao.Metas
    criterio: str
    pesos: dict[str, np.ndarray]  # pesos (parte do modelo) de cada regra
    ideal: pd.Series  # % ideal do patrimônio de cada linha
    teto: float  # máximo por ativo, em fração do patrimônio
    anos: float

    @property
    def fatia(self) -> float:
        return float(sum(self.metas.fatia_modelo.values()))

    @property
    def w(self) -> np.ndarray:
        return self.pesos[self.criterio]


# ==========================================
# FORMATOS
# ==========================================
def _brl(v: float) -> str:
    return "—" if v is None or not np.isfinite(v) else f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(v: float, casas: int = 1) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.{casas}f}%".replace(".", ",")


def _pp(v: float) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.1f}".replace(".", ",") + " p.p."


def _num(v: float, casas: int = 2) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{casas}f}".replace(".", ",")


def _anual(retorno_log: float) -> float:
    """Retorno esperado em log por ano → % ao ano, comparável ao CDI."""
    return float(np.expm1(retorno_log))


# ==========================================
# MODELO (em cache: só refaz quando algo muda)
# ==========================================
NOME_REGRA = {
    otimizacao.PARIDADE: "Paridade de risco",
    otimizacao.MENOR_RISCO_CLASSE: "Menor risco",
    otimizacao.RETORNO_RISCO: "Retorno ÷ risco",
}


@st.cache_data(show_spinner=False, max_entries=64)
def _otimizar(retornos: pd.DataFrame, dentro: tuple[str, ...], anos: float, grupos: tuple[str, ...],
              alvo: tuple[tuple[str, float], ...], teto: float):
    e = otimizacao.estimar(retornos, list(dentro), anos)
    alvo_grupo = dict(alvo)
    pesos = {k: otimizacao.pesos_com_classes(e, list(grupos), alvo_grupo, teto, k) for k in otimizacao.CRITERIOS}
    return e, pesos


def montar_modelo(ctx: Contexto, metas: pd.Series, criterio: str, anos: float, teto: float) -> Modelo | None:
    candidatos = ctx.carteira.loc[ctx.carteira["classe"].isin(config.CLASSES_BOLSA), "ativo"].tolist()
    com_preco = [a for a in candidatos if a in ctx.indice.columns]
    retornos = otimizacao.retornos_semanais(ctx.indice[com_preco]) if com_preco else pd.DataFrame()
    dentro = otimizacao.ativos_com_historico(retornos) if com_preco else []
    fora = [f"{a} (sem cotação)" for a in candidatos if a not in com_preco]
    fora += [f"{a} (menos de 2 anos de cotações)" for a in com_preco if a not in dentro]
    m = otimizacao.distribuir_metas(ctx.carteira, metas, dentro)
    fatia = float(sum(m.fatia_modelo.values()))
    if len(dentro) < 2 or fatia <= 0:
        return None
    classe = ctx.carteira.set_index("ativo")["classe"]
    grupos = [classe[a] for a in dentro]
    alvo_grupo = {k: v / fatia for k, v in m.fatia_modelo.items()}
    e, pesos = _otimizar(retornos, tuple(dentro), anos, tuple(grupos), tuple(sorted(alvo_grupo.items())), teto / fatia)
    ideal = pd.concat([m.ideal_fixo, pd.Series(pesos[criterio] * fatia, index=dentro)])
    return Modelo(dentro, fora, retornos, e, grupos, alvo_grupo, m, criterio, pesos, ideal, teto, anos)


# ==========================================
# CABEÇALHO
# ==========================================
def cabecalho() -> None:
    st.title("📒 Minha Carteira")
    st.markdown(
        "Esta página responde a três perguntas, nesta ordem: **1)** como está a sua carteira hoje, "
        "**2)** como ela seria no ideal e **3)** onde colocar o próximo aporte para chegar lá, **sem vender nada**."
    )


# ==========================================
# PASSO 1: SUA CARTEIRA HOJE
# ==========================================
def passo_1_carteira(ctx: Contexto) -> None:
    st.header("1️⃣ Sua carteira hoje")
    c = ctx.carteira[ctx.carteira["quantidade"] > 0]
    r = posicoes.resumo(c)
    resultado = r["atual"] + r["proventos"] - r["investido"]
    m = st.columns(4)
    m[0].metric("Patrimônio hoje", _brl(r["atual"]))
    m[1].metric("Quanto você investiu", _brl(r["investido"]))
    m[2].metric("Proventos recebidos", _brl(r["proventos"]))
    m[3].metric("Resultado", _brl(resultado), delta=_pct(r["retorno_total"]))
    st.caption("Resultado = quanto a carteira vale hoje + proventos recebidos − quanto você investiu.")

    classes = posicoes.alocacao_por_classe(c)
    col1, col2 = st.columns([1, 1])
    with col1:
        fig = go.Figure(go.Pie(labels=[NOMES_CLASSE.get(k, k) for k in classes.index], values=classes["valor_atual"],
                               hole=0.55, sort=False, textinfo="percent",
                               marker=dict(colors=[CORES.get(k, "#888") for k in classes.index])))
        fig.update_layout(template="plotly_dark", height=300, margin=dict(l=0, r=0, t=10, b=0), showlegend=True)
        st.plotly_chart(fig, width="stretch")
    with col2:
        partes = [f"**{_pct(p, 0)}** em {NOMES_CLASSE.get(k, k)}" for k, p in classes["peso"].items()]
        maiores = c.sort_values("valor_atual", ascending=False).head(3)
        st.markdown(
            "Hoje o seu dinheiro está assim: " + ", ".join(partes) + ".\n\n"
            "As três maiores posições são "
            + ", ".join(f"**{a}** ({_pct(p)})" for a, p in zip(maiores["ativo"], maiores["peso"]))
            + f". Ao todo são {len(c)} ativos."
        )

    ordem = c.sort_values("valor_atual", ascending=False)
    relatorio.registrar("Carteira hoje", pd.DataFrame({
        "Ativo": ordem["ativo"], "Tipo": ordem["classe"], "Quantidade": ordem["quantidade"],
        "Preço médio (R$)": ordem["preco_medio"], "Preço hoje (R$)": ordem["preco_atual"],
        "Valor hoje (R$)": ordem["valor_atual"], "% da carteira": ordem["peso"],
        "% resultado (com proventos)": ordem["retorno_total"]}))
    st.markdown("##### Seus ativos")
    st.dataframe(pd.DataFrame({
        "Ativo": ordem["ativo"],
        "Tipo": ordem["classe"],
        "Quantidade": ordem["quantidade"].map(lambda q: _num(q, 0) if float(q).is_integer() else _num(q, 2)),
        "Preço médio": ordem["preco_medio"].map(_brl),
        "Preço hoje": ordem["preco_atual"].map(_brl),
        "Valor hoje": ordem["valor_atual"].map(_brl),
        "% da carteira": ordem["peso"].map(_pct),
        "Resultado (com proventos)": ordem["retorno_total"].map(_pct),
    }), width="stretch", hide_index=True, height=min(900, 36 * (len(ordem) + 1)))
    sem_cotacao = c.loc[c["fonte_preco"] != "Yahoo", "ativo"].tolist()
    st.caption(
        f"Quantidade, preço médio e proventos vêm do {ctx.origem}. "
        + (f"Sem cotação ao vivo (vale o preço do {ctx.origem}): {', '.join(sem_cotacao)}." if sem_cotacao else "")
    )

    with st.expander("🧾 Ver as compras e o preço médio de um ativo"):
        _historico_de_compras(ctx)

    _rentabilidade_real(ctx)
    _renda_passiva(ctx)


def _rentabilidade_real(ctx: Contexto) -> None:
    st.subheader("📈 Quanto a sua carteira rendeu de verdade")
    cmp = ctx.comparacao
    if cmp is None or cmp.tabela.empty:
        st.caption("Sem dados suficientes para calcular agora.")
        return
    st.markdown(
        "Esta conta usa **cada compra, venda e provento na data em que aconteceu**, inclusive dos ativos que você já "
        "vendeu, e compara com fazer **exatamente os mesmos aportes, nas mesmas datas**, no CDI, no Ibovespa e no IFIX. "
        "É diferente do *Resultado* acima, que olha só o preço médio dos ativos que você tem hoje."
    )
    t = cmp.tabela
    relatorio.registrar("Rentabilidade", pd.DataFrame({
        "Referência": t.index, "Valor hoje (R$)": t["valor_hoje"], "% rendimento ao ano": t["tir"]}))
    sua = t.loc["Sua carteira"]
    colunas = st.columns(len(t))
    for col, (nome, linha) in zip(colunas, t.iterrows()):
        delta = None if nome == "Sua carteira" else f"{_pp(linha['tir'] - sua['tir'])} vs. você".replace("p.p.", "p.p.")
        col.metric(f"{nome}: rendimento ao ano", _pct(linha["tir"]), delta=delta, delta_color="inverse")
    st.dataframe(pd.DataFrame({
        "Referência": t.index,
        "Valor hoje": t["valor_hoje"].map(_brl),
        "Rendimento ao ano": t["tir"].map(_pct),
        "Diferença para a sua carteira": (t["valor_hoje"] - sua["valor_hoje"]).map(
            lambda v: "—" if abs(v) < 0.005 else ("+" if v > 0 else "−") + _brl(abs(v))),
    }), width="stretch", hide_index=True)
    fig = go.Figure(go.Bar(x=t.index, y=t["valor_hoje"], marker_color=["#FFD700"] + ["#888888"] * (len(t) - 1),
                           text=[_brl(v) for v in t["valor_hoje"]], textposition="outside"))
    fig.add_hline(y=cmp.investido_liquido, line_dash="dash", line_color="#00BFFF",
                  annotation_text=f"Você colocou (compras − vendas): {_brl(cmp.investido_liquido)}")
    fig.update_layout(template="plotly_dark", title="Quanto você teria hoje com os mesmos aportes", height=380,
                      margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Desde {cmp.inicio:%d/%m/%Y}. Rendimento ao ano = taxa interna de retorno (TIR) dos seus fluxos de caixa. "
        f"Proventos recebidos na conta: {_brl(cmp.proventos_total)} ({ctx.fonte_proventos}). "
        + (f"Sem dados de proventos de: {', '.join(ctx.sem_proventos)} (a rentabilidade fica subestimada; "
           "o extrato de Movimentação da B3 corrige isso). " if ctx.sem_proventos else "")
        + "Ibovespa e IFIX são índices de retorno total (com proventos reinvestidos)."
    )


def _renda_passiva(ctx: Contexto) -> None:
    st.subheader("💰 Renda passiva")
    if ctx.por_cota.empty:
        st.caption("Sem dados de proventos agora.")
        return
    renda = rentabilidade.renda_por_ativo(ctx.carteira, ctx.por_cota, ctx.hoje)
    mensal = rentabilidade.historico_mensal(ctx.proventos)
    ultimos_12 = ctx.proventos[ctx.proventos["data"] > ctx.hoje - pd.DateOffset(years=1)]["valor"].sum() \
        if not ctx.proventos.empty else 0.0
    anual = float(renda["renda_12m"].sum())
    bolsa = float(renda.loc[renda["renda_12m"].notna(), "valor_atual"].sum())
    m = st.columns(4)
    m[0].metric("Recebido nos últimos 12 meses", _brl(ultimos_12))
    m[1].metric("Média por mês", _brl(ultimos_12 / 12))
    m[2].metric("Se a carteira de hoje pagar como nos últimos 12 meses", f"{_brl(anual / 12)}/mês",
                help="Proventos por cota dos últimos 12 meses × as cotas que você tem hoje.")
    m[3].metric("Dividend yield (ações, FIIs e Fiagro)", _pct(anual / bolsa if bolsa > 0 else float("nan")),
                help="Proventos de 12 meses ÷ valor de hoje. O Tesouro que você tem não paga juros no caminho.")
    if not mensal.empty:
        recorte = mensal[mensal.index >= ctx.hoje - pd.DateOffset(months=36)]
        fig = go.Figure(go.Bar(x=recorte.index, y=recorte.values, marker_color="#00FF7F"))
        fig.update_layout(template="plotly_dark", title="Proventos recebidos por mês (R$)", height=320,
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    tabela = renda.dropna(subset=["renda_12m"])
    tabela = tabela[tabela["valor_atual"] > 0].sort_values("renda_12m", ascending=False)
    relatorio.registrar("Renda passiva", pd.DataFrame({
        "Ativo": tabela.index, "Tipo": tabela["classe"], "Proventos por cota 12 meses (R$)": tabela["provento_12m_por_cota"],
        "% dividend yield": tabela["dy_12m"], "Renda por ano (R$)": tabela["renda_12m"]}))
    st.dataframe(pd.DataFrame({
        "Ativo": tabela.index,
        "Tipo": tabela["classe"],
        "Proventos por cota (12 meses)": tabela["provento_12m_por_cota"].map(_brl),
        "Dividend yield": tabela["dy_12m"].map(_pct),
        "Renda por ano (posição de hoje)": tabela["renda_12m"].map(_brl),
        "% da sua renda": (tabela["renda_12m"] / anual if anual > 0 else tabela["renda_12m"] * 0).map(_pct),
    }), width="stretch", hide_index=True)
    st.caption(f"Valores brutos (antes do imposto sobre JCP). Histórico: {ctx.fonte_proventos}.")


def _historico_de_compras(ctx: Contexto) -> None:
    t = ctx.transacoes
    ativo = st.selectbox("Ativo", ctx.carteira[ctx.carteira["quantidade"] > 0].sort_values(
        "valor_atual", ascending=False)["ativo"].tolist())
    hist = posicoes.historico_ativo(t, ativo)
    pos = ctx.carteira.set_index("ativo").loc[ativo]
    if hist.empty:
        st.caption("Sem compras registradas com esse código (pode ter vindo de conversão, como BCFF11 → BTHF11).")
    else:
        k = st.columns(4)
        k[0].metric("Primeira compra", hist["data"].min().strftime("%d/%m/%Y"))
        k[1].metric("Compras", int((hist["tipo"] == "compra").sum()))
        k[2].metric(f"Preço médio ({ctx.origem})", _brl(pos["preco_medio"]))
        k[3].metric("Preço hoje", _brl(pos["preco_atual"]))
        if ativo in ctx.fechamento.columns:
            serie = ctx.fechamento[ativo].dropna()
            compras = hist[hist["tipo"] == "compra"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=serie.index, y=serie, name="Cotação", line=dict(color="white", width=1.5)))
            fig.add_trace(go.Scatter(x=compras["data"], y=compras["preco"], mode="markers", name="Suas compras",
                                     marker=dict(color="#00FF7F", size=np.clip(np.sqrt(compras["valor"]) * 1.2, 6, 30),
                                                 line=dict(color="black", width=1))))
            fig.add_hline(y=pos["preco_medio"], line_dash="dash", line_color="#FFD700", annotation_text="Seu preço médio")
            fig.update_layout(template="plotly_dark", height=380, hovermode="x unified", margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption("Cada bolinha verde é uma compra (maior = mais dinheiro). A linha amarela é o seu preço médio.")
        st.dataframe(pd.DataFrame({
            "Data": hist["data"].dt.strftime("%d/%m/%Y"), "Tipo": hist["tipo"], "Quantidade": hist["quantidade"],
            "Preço": hist["preco"].map(_brl), "Valor": hist["valor"].map(_brl),
            "Qtd. depois": hist["quantidade_acumulada"], "Preço médio depois": hist["preco_medio"].map(_brl),
        }), width="stretch", hide_index=True)
        st.caption("Recalculado só com compras e vendas deste código; desdobros, bonificações e conversões mudam o "
                   f"preço médio oficial, e nesses casos vale o do {ctx.origem}.")

    mensal = posicoes.aportes_mensais(t)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=mensal.index, y=mensal["compra"], name="Compras", marker_color="#00BFFF"))
    fig.add_trace(go.Bar(x=mensal.index, y=-mensal["venda"], name="Vendas", marker_color="#FF4B4B"))
    fig.add_trace(go.Scatter(x=mensal.index, y=mensal["liquido"].cumsum(), name="Total aportado (acumulado)",
                             yaxis="y2", line=dict(color="#FFD700", width=2)))
    fig.update_layout(template="plotly_dark", barmode="relative", title="Seus aportes por mês (R$)", height=360,
                      yaxis2=dict(overlaying="y", side="right", showgrid=False),
                      hovermode="x unified", margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")


# ==========================================
# PASSO 2: A CARTEIRA IDEAL
# ==========================================
def _ajustes(ctx: Contexto) -> tuple[pd.Series, str, float, float]:
    """As metas por classe vêm do quadro 🎯 Suas metas; aqui ficam só os ajustes do modelo."""
    with st.expander("⚙️ Ajustar o modelo (opcional)"):
        criterio = st.radio("Como dividir o dinheiro **dentro** de cada classe", list(otimizacao.CRITERIOS),
                            format_func=lambda k: otimizacao.CRITERIOS[k], key="criterio")
        teto = st.slider("Máximo por ativo (% do patrimônio)", 2, 25, int(config.TETO_PADRAO * 100), step=1,
                         help="Vale para 'menor risco' e 'retorno ÷ risco'. A paridade de risco já espalha sozinha.") / 100.0
        anos = st.slider("Quantos anos de histórico o modelo olha", 1.0, 5.0, 3.0, step=0.5,
                         help="Só entram as semanas em que todos os ativos tinham cotação.")
    return ctx.metas, criterio, teto, anos


def passo_2_ideal(ctx: Contexto) -> Modelo | None:
    st.header("2️⃣ Como seria a carteira ideal")
    if ctx.metas.empty:
        st.info("🎯 Defina as suas metas por classe no quadro **Suas metas**, acima, para ver a carteira ideal e "
                "o plano de aporte.")
        return None
    metas, criterio, teto, anos = _ajustes(ctx)
    texto_criterio = {
        otimizacao.PARIDADE: "cada ativo contribui **igual para o risco** da classe: quem oscila menos (e anda menos "
                             "junto com os outros) recebe mais, e nenhum ativo fica de fora",
        otimizacao.MENOR_RISCO_CLASSE: "a combinação com o **menor risco possível**; alguns ativos podem ficar com 0%",
        otimizacao.RETORNO_RISCO: "a combinação com o **maior retorno para cada unidade de risco**",
    }[criterio]
    st.markdown(
        "**Entre as classes**, vale a sua meta (FIIs, ações, renda fixa...). **Dentro de cada classe**, o site escolhe "
        f"quanto de cada ativo para diminuir o risco: {texto_criterio}. *Risco* é o quanto o valor costuma oscilar em "
        "um ano. O que não tem histórico de cotação suficiente (Tesouro, fundos novos) mantém a fatia que tem hoje "
        "dentro da sua classe."
    )
    if ctx.indice.empty:
        st.warning("Sem cotações agora, não dá para calcular a carteira ideal. Tente recarregar a página mais tarde.")
        return None
    modelo = montar_modelo(ctx, metas, criterio, anos, teto)
    if modelo is None:
        st.warning("São precisos pelo menos 2 ativos com 2 anos de cotações (e meta acima de zero) para montar a carteira ideal.")
        return None

    df = otimizacao.alocacao_ideal(ctx.carteira, modelo.ideal, modelo.metas.linhas_novas, modelo.dentro)
    total = float(df["valor_atual"].sum())
    st.markdown("##### Por classe")
    g = df.groupby("classe")[["peso_atual", "valor_atual", "peso_ideal", "valor_ideal"]].sum()
    g = g.reindex([k for k in metas.index if k in g.index] + [k for k in g.index if k not in metas.index])
    relatorio.registrar("Metas por classe", pd.DataFrame({
        "Classe": g.index, "% hoje": g["peso_atual"], "Valor hoje (R$)": g["valor_atual"],
        "% meta": g["peso_ideal"], "Valor na meta (R$)": g["valor_ideal"],
        "Diferença (R$)": g["valor_ideal"] - g["valor_atual"]}))
    st.dataframe(pd.DataFrame({
        "Classe": [ROTULO_CLASSE.get(k, k) for k in g.index],
        "% hoje": g["peso_atual"].map(_pct), "Valor hoje": g["valor_atual"].map(_brl),
        "% ideal (meta)": g["peso_ideal"].map(_pct), "Valor ideal": g["valor_ideal"].map(_brl),
        "Diferença": (g["valor_ideal"] - g["valor_atual"]).map(lambda v: ("+" if v >= 0 else "−") + _brl(abs(v))),
    }), width="stretch", hide_index=True)

    e = modelo.estimativa
    c = ctx.carteira.set_index("ativo").loc[modelo.dentro]
    w_hoje = (c["valor_atual"] / c["valor_atual"].sum()).to_numpy()
    w_metas_hoje = otimizacao.pesos_de_hoje_nas_metas(c["valor_atual"], modelo.grupos, modelo.alvo_grupo)
    hoje, ideal = otimizacao.desempenho(w_hoje, e), otimizacao.desempenho(modelo.w, e)
    so_metas = otimizacao.desempenho(w_metas_hoje, e)
    st.markdown("##### O risco na parte de ações, FIIs e Fiagro")
    st.table(pd.DataFrame(
        {"Sua carteira hoje": [_pct(hoje["volatilidade"]), _pct(_anual(hoje["retorno"]))],
         "Ideal": [_pct(ideal["volatilidade"]), _pct(_anual(ideal["retorno"]))]},
        index=["Risco: quanto oscila em um ano", "Retorno esperado (ao ano, estimativa)"],
    ))
    st.caption(
        f"Só levar as classes às metas, sem mudar nada dentro delas, deixaria o risco em {_pct(so_metas['volatilidade'])}. "
        "A divisão dentro de cada classe é o que traz o risco para baixo. O retorno esperado é a parte menos confiável "
        "da conta (vem de poucos anos de histórico)."
        + (f" CDI hoje: {_pct(ctx.cdi_anual)} ao ano." if ctx.cdi_anual else "")
    )

    if not ctx.por_cota.empty:
        dy = rentabilidade.renda_por_ativo(ctx.carteira, ctx.por_cota, ctx.hoje)["dy_12m"]
        renda_hoje = rentabilidade.renda_com_pesos(df["valor_atual"], dy)
        renda_ideal = rentabilidade.renda_com_pesos(df["valor_ideal"], dy)
        st.caption(
            f"💰 Renda passiva estimada (proventos dos últimos 12 meses): **hoje {_brl(renda_hoje / 12)}/mês → "
            f"na carteira ideal {_brl(renda_ideal / 12)}/mês**, com o mesmo patrimônio. A parte em Exterior e no Tesouro "
            "não entra (o Tesouro que você tem não paga juros no caminho)."
        )

    st.markdown("##### Cada ativo: quanto você tem e quanto seria o ideal")
    relatorio.registrar("Carteira ideal", pd.DataFrame({
        "Ativo": df.index, "Tipo": df["classe"], "% hoje": df["peso_atual"], "% ideal": df["peso_ideal"],
        "Valor hoje (R$)": df["valor_atual"], "Valor ideal (R$)": df["valor_ideal"],
        "Falta (+) ou sobra (−) (R$)": df["diferenca_rs"],
        "O que fazer": [_o_que_fazer(sem, d, h) for sem, d, h in zip(df["sem_ativo"], df["diferenca_pp"], df["peso_atual"])],
    }))
    st.dataframe(pd.DataFrame({
        "Ativo": df.index,
        "Tipo": df["classe"],
        "% hoje": df["peso_atual"].map(_pct),
        "% ideal": df["peso_ideal"].map(_pct),
        "Diferença": df["diferenca_pp"].map(_pp),
        "O que fazer": [_o_que_fazer(sem, d, h) for sem, d, h in zip(df["sem_ativo"], df["diferenca_pp"], df["peso_atual"])],
    }), width="stretch", hide_index=True, height=min(950, 36 * (len(df) + 1)))
    fixos = [a for a in df.index if not df.at[a, "no_modelo"] and not df.at[a, "sem_ativo"]]
    st.caption(
        "Percentuais sobre o patrimônio inteiro (somam 100%). Como nada é vendido, quem está acima do ideal só deixa "
        "de receber aporte até os outros alcançarem."
        + (f" Sem dados para o modelo, mantêm a fatia de hoje dentro da classe: {', '.join(fixos)}." if fixos else "")
    )

    ordem = df.sort_values("peso_ideal", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=ordem.index, x=ordem["peso_atual"] * 100, orientation="h", name="Hoje", marker_color="#888888"))
    fig.add_trace(go.Bar(y=ordem.index, x=ordem["peso_ideal"] * 100, orientation="h", name="Ideal", marker_color="#FFD700"))
    fig.update_layout(template="plotly_dark", barmode="group", title="% do patrimônio: hoje × ideal",
                      height=max(420, 30 * len(ordem)), margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, width="stretch")
    return modelo


def _o_que_fazer(sem_ativo: bool, diferenca: float, peso_hoje: float = 1.0) -> str:
    if sem_ativo:
        return "➕ Escolher um ativo" if diferenca > TOLERANCIA else "—"
    if peso_hoje <= 0 and diferenca > TOLERANCIA:
        return "🆕 Começar a comprar"
    if diferenca > TOLERANCIA:
        return "⬆️ Comprar mais"
    if diferenca < -TOLERANCIA:
        return "⏸️ Acima do ideal: pausar compras"
    return "✅ No ideal"


# ==========================================
# PASSO 3: ONDE APORTAR
# ==========================================
def _quanto_comprar(linha) -> str:
    if linha["sem_preco"]:
        return "valor em R$ (escolha o ativo)" if "(a definir)" in str(linha.name) else "valor em R$ (sem cotação agora)"
    if linha["classe"] == "Renda Fixa":
        return f"{_num(linha['cotas'], 2)} título"
    return f"{int(round(linha['cotas']))} cota" + ("s" if round(linha["cotas"]) != 1 else "")


def passo_3_aporte(ctx: Contexto, modelo: Modelo | None) -> None:
    st.header("3️⃣ Onde aportar este mês")
    aporte = st.number_input("Quanto você vai investir agora (R$)", min_value=0.0, value=1000.0, step=100.0)
    st.markdown(
        "O dinheiro vai para o que está **mais abaixo do ideal**, cada ativo com uma parte proporcional ao que falta: "
        "cotas inteiras na bolsa e frações de 0,01 título no Tesouro. **O ativo mais longe da meta tem prioridade**: "
        "ele completa a cota dele com as sobras dos outros; se nem assim couber, a parte dele fica guardada para o "
        "próximo aporte. Nada é vendido. Um aporte só não fecha a diferença: repetindo a cada mês, a carteira vai se "
        "aproximando do ideal."
    )
    if modelo is None:
        st.warning("Sem a carteira ideal (passo 2), não dá para montar o plano. Defina as suas metas em 🎯 Suas metas.")
        return
    df = otimizacao.alocacao_ideal(ctx.carteira, modelo.ideal, modelo.metas.linhas_novas, modelo.dentro)
    c = ctx.carteira.set_index("ativo")
    precos = c["preco_atual"].reindex(df.index)
    passos = pd.Series(np.where(df["classe"] == "Renda Fixa", config.PASSO_RENDA_FIXA, 1.0), index=df.index)
    plano, sobra = otimizacao.plano_aporte(df["valor_atual"], df["peso_ideal"], precos, aporte, passos)
    plano["classe"] = df["classe"].reindex(plano.index)
    comprar = plano[plano["comprar_rs"] > 0.005]
    for ativo, valor in plano.attrs.get("guardado", {}).items():
        st.info(f"💰 **Guarde {_brl(valor)} para {ativo}**: é o que está mais longe da meta, mas esse valor ainda não "
                f"paga uma cota ({_brl(float(plano.at[ativo, 'preco']))}). Junte com o próximo aporte.")
    if comprar.empty:
        st.info("Com esse valor não dá para comprar nenhuma cota inteira do que está abaixo do ideal.")
        return
    st.dataframe(pd.DataFrame({
        "Ativo": comprar.index,
        "Comprar": comprar.apply(_quanto_comprar, axis=1),
        "Preço": comprar["preco"].map(_brl),
        "Total": comprar["comprar_rs"].map(_brl),
        "% hoje": comprar["peso_atual"].map(_pct),
        "% depois": comprar["peso_depois"].map(_pct),
        "% ideal": comprar["peso_alvo"].map(_pct),
    }), width="stretch", hide_index=True)
    m = st.columns(3)
    relatorio.registrar(f"Plano de aporte", pd.concat([pd.DataFrame({
        "Ativo": comprar.index, "Comprar": comprar.apply(_quanto_comprar, axis=1), "Preço (R$)": comprar["preco"],
        "Total (R$)": comprar["comprar_rs"], "% hoje": comprar["peso_atual"], "% depois": comprar["peso_depois"],
        "% ideal": comprar["peso_alvo"]}), pd.DataFrame({
        "Ativo": ["Aporte", "Sobra (guarde para o próximo)"], "Comprar": ["", ""], "Preço (R$)": [None, None],
        "Total (R$)": [aporte, sobra]})], ignore_index=True))
    m[0].metric("Total das compras", _brl(float(comprar["comprar_rs"].sum())))
    m[1].metric("Sobra", _brl(sobra), help="O que não dá para usar em cotas inteiras, mais o que ficou guardado para o ativo mais longe da meta. "
                       "Fica para o próximo aporte.")
    m[2].metric("Itens comprados", len(comprar))
    if comprar["sem_preco"].any():
        st.caption("Linha \"(a definir)\": a sua meta tem essa classe, mas a carteira ainda não tem nenhum ativo dela. "
                   "O valor fica reservado até você escolher onde investir.")
    nao = [a for a in plano.index if a not in comprar.index and not plano.at[a, "sem_preco"]]
    if nao:
        st.caption(f"Não recebem agora: {', '.join(nao)} (já estão no ideal, acima dele ou o passo mínimo não coube).")


# ==========================================
# E SE VOCÊ TIVESSE SEGUIDO O SITE?
# ==========================================
def e_se(ctx: Contexto, modelo: Modelo | None) -> None:
    st.header("🔁 E se, nas recompras, você tivesse seguido o site?")
    if modelo is None or ctx.fechamento_todos is None or ctx.fechamento_todos.empty or ctx.transacoes.empty:
        st.caption("Defina as suas metas (e tenha cotações disponíveis) para ver esta comparação.")
        return
    st.markdown(
        "A sua carteira é comparada com uma **cópia dela em que só muda o dinheiro das recompras**:\n"
        "- **Ativo novo** (que você não tinha naquele dia): a cópia compra igual. Entrar com um ativo é decisão sua.\n"
        "- **Recompra** de um ativo que você já tinha: o dinheiro vai para o que o site recomendaria **naquele dia**, "
        "calculado só com o que se sabia até ali (cotações anteriores, os ativos que você tinha e as suas metas por "
        "classe), comprando o que falta, sem vender nada.\n"
        "- **Vendas, conversões, desdobros e proventos**: iguais aos seus, na proporção do que a cópia tem de cada "
        "ativo (se você vendeu metade de um ativo, ela vende metade do dela)."
    )
    bolsa = ctx.metas[ctx.metas.index.isin(config.CLASSES_BOLSA)]
    if bolsa.sum() <= 0:
        st.caption("As suas metas não têm ações, FIIs, Fiagro nem exterior: não há o que simular.")
        return
    nomes = {k: f"Seguindo o site: {v.lower()}" for k, v in NOME_REGRA.items()}
    escolhida = nomes[modelo.criterio]
    teto = modelo.teto / float(bolsa.sum())
    chave = (modelo.anos, round(teto, 6), tuple(sorted(ctx.metas.round(6).items())), len(ctx.transacoes))
    salvo = st.session_state.get("simulacao")
    if not salvo or salvo[0] != chave:
        with st.spinner("Refazendo as suas recompras uma a uma..."):
            try:
                sim = simulacao.simular(ctx.transacoes, ctx.fechamento_todos, ctx.por_cota, ctx.classes, ctx.metas,
                                        nomes, modelo.anos, teto, ctx.hoje, ctx.proventos)
            except ValueError as erro:
                st.caption(str(erro))
                return
        st.session_state.simulacao = salvo = (chave, sim)
    sim = salvo[1]
    r = sim.resumo
    voce, site = r.loc[simulacao.COMO_VOCE_FEZ], r.loc[escolhida]

    dif = site["total"] - voce["total"]
    st.info(
        f"Com as mesmas compras e vendas, **seguindo o site nas recompras ({NOME_REGRA[modelo.criterio].lower()}) "
        f"você teria {_brl(site['total'])}** (patrimônio + proventos + vendas recebidos), contra "
        f"**{_brl(voce['total'])}** como você fez: "
        f"{'**' + _brl(dif) + ' a mais**' if dif >= 0 else '**' + _brl(-dif) + ' a menos**'}. Rendimento de "
        f"{_pct(site['tir'])} ao ano contra {_pct(voce['tir'])}; oscilação (risco) de {_pct(site['risco'])} ao ano "
        f"contra {_pct(voce['risco'])}."
    )
    m = st.columns(4)
    m[0].metric("Seguindo o site: total hoje", _brl(site["total"]), delta=f"{'+' if dif >= 0 else '−'}{_brl(abs(dif))} vs. você")
    m[1].metric("Rendimento ao ano", _pct(site["tir"]), delta=_pp(site["tir"] - voce["tir"]) + " vs. você")
    m[2].metric("Risco (oscilação ao ano)", _pct(site["risco"]), delta=_pp(site["risco"] - voce["risco"]) + " vs. você",
                delta_color="inverse")
    m[3].metric("Maior queda", _pct(site["maior_queda"]), delta=_pp(site["maior_queda"] - voce["maior_queda"]) + " vs. você")

    fig = go.Figure()
    cores = {simulacao.COMO_VOCE_FEZ: "#FFD700", escolhida: "#00FF7F"}
    for nome in sim.total.columns:
        if nome == simulacao.APLICADO:
            fig.add_trace(go.Scatter(x=sim.total.index, y=sim.total[nome], name=nome,
                                     line=dict(color="#888888", dash="dash", width=1.5)))
        elif nome in cores:
            fig.add_trace(go.Scatter(x=sim.total.index, y=sim.total[nome], name=nome, line=dict(color=cores[nome], width=2.5)))
        else:
            fig.add_trace(go.Scatter(x=sim.total.index, y=sim.total[nome], name=nome, visible="legendonly",
                                     line=dict(width=1.5, dash="dot")))
    fig.update_layout(template="plotly_dark", height=440, hovermode="x unified", yaxis_tickprefix="R$ ",
                      title="Patrimônio + proventos + vendas recebidos",
                      legend=dict(orientation="h", y=-0.15), margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Clique na legenda para mostrar os outros critérios do site.")

    st.dataframe(pd.DataFrame({
        "Patrimônio hoje": r["valor_hoje"].map(_brl),
        "Proventos recebidos": r["proventos"].map(_brl),
        "Vendas recebidas": r["vendas"].map(_brl),
        "Total": r["total"].map(_brl),
        "Rendimento ao ano (TIR)": r["tir"].map(_pct),
        "Risco (oscilação ao ano)": r["risco"].map(_pct),
        "Maior queda": r["maior_queda"].map(_pct),
    }), width="stretch")
    desde = sim.primeira_com_modelo.get(escolhida)
    if pd.notna(desde) and desde > sim.inicio + pd.Timedelta(days=60):
        parte = sim.risco_desde(desde).loc[[simulacao.COMO_VOCE_FEZ, escolhida]]
        st.markdown(f"**Só a partir de {desde:%m/%Y}**, quando o modelo passou a ter 2 anos de cotações e a decidir "
                    "(antes disso, o site seguia a divisão que a carteira já tinha dentro de cada classe):")
        st.dataframe(pd.DataFrame({
            "Rendimento ao ano": parte["retorno_anual"].map(_pct),
            "Risco (oscilação ao ano)": parte["risco"].map(_pct),
            "Maior queda": parte["maior_queda"].map(_pct),
        }), width="stretch")
        st.caption("Aqui o rendimento é o da cota (desconta a entrada e a saída de dinheiro), por isso não é igual à TIR.")
    trocas = sim.trocas[escolhida]
    if not trocas.empty:
        with st.expander(f"🔀 Suas {len(trocas)} recompras × o que o site compraria naquele dia", expanded=True):
            def _lista(d: dict, maximo: int = 6) -> str:
                itens = sorted(d.items(), key=lambda kv: -kv[1])
                texto = ", ".join(f"{a} {_brl(v)}" for a, v in itens[:maximo])
                return texto + (f" e mais {len(itens) - maximo}" if len(itens) > maximo else "")
            tabela = trocas.iloc[::-1]
            st.dataframe(pd.DataFrame({
                "Data": tabela["data"].dt.strftime("%d/%m/%Y"),
                "Valor": tabela["valor"].map(_brl),
                "Você recomprou": tabela["voce"].map(_lista),
                "O site compraria": tabela["site"].map(_lista),
            }), width="stretch", hide_index=True, height=min(38 + 35 * len(tabela), 420))
            st.caption("Mais recentes primeiro. Compras de ativos novos não aparecem aqui: nelas a cópia fez igual a "
                       "você. O site compra frações de cota; numa compra de verdade, arredonde para cotas inteiras.")
            relatorio.registrar("Recompras x site", pd.DataFrame({
                "Data": trocas["data"].dt.strftime("%d/%m/%Y"), "Valor (R$)": trocas["valor"],
                "Você recomprou": trocas["voce"].map(lambda d: _lista(d, 99)),
                "O site compraria": trocas["site"].map(lambda d: _lista(d, 99))}))
    with st.expander("Como cada carteira estaria hoje (% de cada ativo)"):
        pesos = sim.pesos_hoje.sort_values(escolhida, ascending=False)
        st.dataframe(pesos.map(lambda v: "—" if v < 1e-4 else _pct(v)), width="stretch",
                     height=min(38 + 35 * len(pesos), 600))
    revisoes = sim.revisoes_com_modelo[escolhida]
    st.caption(
        f"Desde {sim.inicio:%d/%m/%Y}, só a parte de ações, FIIs, Fiagro e ETFs (o Tesouro fica de fora das duas). "
        f"Você fez recompras em {sim.revisoes} dias; em {revisoes} deles já havia 2 anos de cotações para o modelo, nos "
        "outros o site seguiu as suas metas por classe e, dentro da classe, a divisão que a carteira já tinha. "
        "As duas carteiras são avaliadas do mesmo jeito: cada compra pelo valor pago, e depois pelo fechamento de cada "
        "dia. Rendimento ao ano = TIR das compras, vendas e proventos; risco e maior queda descontam a entrada e a "
        "saída de dinheiro. "
        + (f"Sem cotação no Yahoo (avaliados pelo custo enquanto você os teve; nas recompras deles, a cópia fez igual "
           f"a você): {', '.join(sim.sem_cotacao)}. " if sim.sem_cotacao else "")
        + "O passado não garante o futuro."
    )
    relatorio.registrar("E se seguisse o site", pd.DataFrame({
        "Carteira": r.index, "Patrimônio hoje (R$)": r["valor_hoje"], "Proventos recebidos (R$)": r["proventos"],
        "Vendas recebidas (R$)": r["vendas"], "Total (R$)": r["total"], "% rendimento ao ano": r["tir"],
        "% risco ao ano": r["risco"], "% maior queda": r["maior_queda"]}))
    mensal = sim.total.resample("ME").last()
    relatorio.registrar("E se, mês a mês", pd.DataFrame({"Mês": mensal.index.strftime("%m/%Y")}).join(
        mensal.reset_index(drop=True).rename(columns=lambda c: f"{c} (R$)")))


# ==========================================
# DETALHES TÉCNICOS (recolhido)
# ==========================================
def detalhes_tecnicos(ctx: Contexto, modelo: Modelo | None) -> None:
    with st.expander("🔬 Detalhes técnicos: como o modelo chegou nisso"):
        if modelo is None:
            st.caption("Sem modelo calculado.")
            return
        e = modelo.estimativa
        livre_risco = ctx.cdi_anual if ctx.cdi_anual is not None else 0.0
        c = ctx.carteira.set_index("ativo").loc[modelo.dentro]
        w_hoje = (c["valor_atual"] / c["valor_atual"].sum()).to_numpy()
        carteiras = {"Sua carteira hoje": w_hoje,
                     "Metas, pesos de hoje dentro da classe": otimizacao.pesos_de_hoje_nas_metas(c["valor_atual"], modelo.grupos, modelo.alvo_grupo),
                     "Metas, pesos iguais dentro da classe": otimizacao.pesos_iguais_nas_metas(modelo.grupos, modelo.alvo_grupo)}
        for k, nome in NOME_REGRA.items():
            carteiras[f"Metas + {nome.lower()}" + (" (escolhida)" if k == modelo.criterio else "")] = modelo.pesos[k]
        t = pd.DataFrame({k: otimizacao.desempenho(w, e, livre_risco) for k, w in carteiras.items()}).T
        st.markdown("**Comparação, só da parte de ações, FIIs e Fiagro**")
        st.dataframe(pd.DataFrame({
            "Risco (a.a.)": t["volatilidade"].map(_pct),
            "Retorno esperado (a.a.)": t["retorno"].map(lambda v: _pct(_anual(v))),
            "Retorno ÷ risco": t["retorno_por_risco"].map(_num),
            "Ativos com 0%": [int((w < 1e-3).sum()) for w in carteiras.values()],
        }), width="stretch")
        st.caption(
            f"Janela: {e.inicio:%d/%m/%Y} a {e.fim:%d/%m/%Y} ({e.semanas} semanas em que todos tinham cotação). "
            f"Médias encolhidas {_pct(e.encolhimento_media, 0)} para o centro (Bayes-Stein) e covariância "
            f"{_pct(e.encolhimento_cov, 0)} (Ledoit-Wolf). Semanas extremas limitadas (winsorização robusta): "
            f"{e.semanas_limitadas}."
        )

        # O que cada carteira tira e quanto fica de cada ativo
        pesos = pd.DataFrame(carteiras, index=modelo.dentro)
        zerado = pesos < 1e-3
        st.markdown("**O que cada carteira tira e quanto fica de cada ativo**")
        notas = []
        for nome in pesos.columns:
            fora = list(pesos.index[zerado[nome]])
            if nome == "Sua carteira hoje":
                notas.append(f"- **{nome}**: " + (f"você ainda não tem {', '.join(fora)}." if fora else "tem todos os ativos."))
            else:
                notas.append(f"- **{nome}**: " + (f"retira {', '.join(fora)} ({len(fora)} de {len(pesos)})."
                                                  if fora else "não retira nenhum ativo."))
        st.markdown("\n".join(notas))
        escolhida = next(n for n in pesos.columns if n.endswith("(escolhida)"))
        ordem = pesos.assign(_g=modelo.grupos).sort_values(["_g", escolhida], ascending=[True, False]).index
        tabela = pesos.loc[ordem]
        st.dataframe(
            pd.DataFrame({"Tipo": pd.Series(modelo.grupos, index=modelo.dentro).loc[ordem]})
            .join(tabela.where(~zerado.loc[ordem]).map(lambda v: "— retirado" if pd.isna(v) else _pct(v))),
            width="stretch", height=min(38 + 35 * len(tabela), 600),
        )
        st.caption(
            f"% de cada ativo **dentro da parte de ações, FIIs e Fiagro**, que pelas suas metas é "
            f"{_pct(modelo.fatia)} da carteira inteira (para ter o % da carteira inteira, multiplique por "
            f"{_num(modelo.fatia)}). “— retirado” = o modelo deixa o ativo em 0%. O site nunca manda vender: "
            "um ativo retirado só deixa de receber aportes e vai perdendo peso. Ativos sem histórico suficiente "
            "não entram nesta comparação."
        )
        relatorio.registrar("Modelos comparados", pd.DataFrame({
            "Ativo": tabela.index, "Tipo": pd.Series(modelo.grupos, index=modelo.dentro).loc[ordem].to_numpy(),
            **{f"% {nome}": tabela[nome].where(~zerado.loc[ordem, nome], 0.0).to_numpy() for nome in tabela.columns},
        }))

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            cores = dict(zip(sorted(set(modelo.grupos)), ("#00BFFF", "#F7931A", "#00FF7F", "#FFD700")))
            vols = np.sqrt(np.diag(e.cov)) * 100
            for k in sorted(set(modelo.grupos)):
                idx = [i for i, g in enumerate(modelo.grupos) if g == k]
                fig.add_trace(go.Scatter(x=vols[idx], y=np.expm1(e.retorno[idx]) * 100, mode="markers+text",
                                         text=[modelo.dentro[i] for i in idx], textposition="top center", name=k,
                                         marker=dict(size=8, color=CORES.get(k, cores[k])), textfont=dict(size=9)))
            fig.update_layout(template="plotly_dark", title="Cada ativo: risco × retorno esperado (% ao ano)", height=480,
                              xaxis_title="Risco", yaxis_title="Retorno esperado", margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch")
        with col2:
            corr = modelo.retornos[modelo.dentro].dropna().iloc[-e.semanas:].corr()
            fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".1f", aspect="auto")
            fig.update_layout(template="plotly_dark", title="Correlação dos retornos semanais", height=480,
                              margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch")

        st.markdown("**Qualidade das cotações**")
        removidos = ctx.removidos[ctx.removidos > 0]
        st.caption(
            "O retorno total é montado com o preço negociado e os proventos (o ajustado do Yahoo tem erros). "
            + (f"Pregões com preço errado descartados: {', '.join(f'{a} ({n})' for a, n in removidos.items())}. "
               if not removidos.empty else "Nenhum pregão com preço errado encontrado. ")
        )
        if not ctx.conferencia.empty:
            conf = ctx.conferencia.sort_values("desvio_maximo", ascending=False)
            st.dataframe(pd.DataFrame({
                "Compras conferidas": conf["compras"],
                "Diferença típica": conf["desvio_mediano"].map(_pct),
                "Maior diferença": conf["desvio_maximo"].map(_pct),
                "Compras com mais de 10%": conf["compras_fora"],
            }), width="stretch")
            st.caption("Preço que você pagou × fechamento do Yahoo no mesmo dia, nos últimos 3 anos. Diferenças de "
                       "poucos % são normais (você compra durante o pregão); muitas acima de 10% indicariam cotação errada.")

        st.markdown("**Validação fora da amostra**")
        semanas = len(modelo.retornos[modelo.dentro].dropna())
        anos_val = min(modelo.anos, np.floor((semanas - 52) / 52 * 2) / 2)
        st.caption(
            "Refaz as carteiras a cada 4 semanas usando só o passado (sempre com as suas metas por classe) e mede o "
            "resultado nas semanas seguintes."
            + (f" Para sobrar pelo menos 1 ano de teste, a validação usa {_num(anos_val, 1)} ano(s) de histórico."
               if anos_val < modelo.anos else "")
        )
        if anos_val < 0.5:
            st.caption("Histórico em comum curto demais para validar.")
            return
        grupos, alvo, teto_rel = modelo.grupos, modelo.alvo_grupo, modelo.teto / modelo.fatia
        regras = {nome: (lambda e_, k=k: otimizacao.pesos_com_classes(e_, grupos, alvo, teto_rel, k))
                  for k, nome in NOME_REGRA.items()}
        regras["Pesos iguais na classe"] = lambda e_: otimizacao.pesos_iguais_nas_metas(grupos, alvo)
        chave = (tuple(modelo.dentro), anos_val, tuple(sorted(alvo.items())), round(teto_rel, 6))
        if st.button("▶️ Rodar a validação", width="stretch"):
            with st.spinner("Refazendo as carteiras semana a semana..."):
                try:
                    st.session_state.walk_forward = (chave, otimizacao.walk_forward(
                        modelo.retornos, modelo.dentro, anos_val, teto_rel, livre_risco, regras=regras))
                except ValueError as erro:
                    st.warning(str(erro))
        salvo = st.session_state.get("walk_forward")
        if salvo and salvo[0] == chave:
            wf = salvo[1]
            mt = wf.metricas
            st.dataframe(pd.DataFrame({
                "Retorno ao ano": mt["retorno_anual"].map(_pct), "Risco": mt["volatilidade"].map(_pct),
                "Retorno ÷ risco": mt["retorno_por_risco"].map(_num), "Maior queda": mt["drawdown_max"].map(_pct),
            }), width="stretch")
            fig = go.Figure()
            for nome, cor in zip(mt.index, ("#FFD700", "#00FF7F", "#00BFFF", "#FF00FF")):
                fig.add_trace(go.Scatter(x=wf.curvas.index, y=wf.curvas[nome], name=nome, line=dict(color=cor, width=2)))
            fig.update_layout(template="plotly_dark", title="R$ 1 aplicado em cada regra, fora da amostra", height=400,
                              hovermode="x unified", margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch")


def pagina(ctx: Contexto) -> None:
    relatorio.comecar()
    cabecalho()
    passo_1_carteira(ctx)
    st.divider()
    modelo = passo_2_ideal(ctx)
    st.divider()
    passo_3_aporte(ctx, modelo)
    st.divider()
    e_se(ctx, modelo)
    st.divider()
    detalhes_tecnicos(ctx, modelo)
    st.caption(AVISO_LEGAL)
