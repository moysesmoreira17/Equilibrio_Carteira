"""Cada sessão vê só a planilha que subiu."""
import io

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from carteira import b3, dados, sessao
from tests.conftest import RAIZ, precos_sinteticos


def _excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Movimentação", index=False)
    return buf.getvalue()


def _movimentacao(ativos: dict[str, tuple[float, float]]) -> bytes:
    """Uma compra por ativo em 2021 e um rendimento por FII; ativos = {código: (qtd, preço)}."""
    linhas = []
    for codigo, (q, p) in ativos.items():
        linhas.append(["Credito", "05/03/2021", "Transferência - Liquidação", f"{codigo} - EMPRESA {codigo}", "XP", q, p, q * p])
        if codigo.endswith("11"):
            linhas.append(["Credito", "15/04/2021", "Rendimento", f"{codigo} - EMPRESA {codigo}", "XP", q, "-", round(q * 0.08, 2)])
    return _excel(pd.DataFrame(linhas, columns=["Entrada/Saída", "Data", "Movimentação", "Produto", "Instituição",
                                                "Quantidade", "Preço unitário", "Valor da Operação"]))


@pytest.fixture
def fontes(monkeypatch):
    def cotacoes(ativos, inicio, tentativas=3):
        fech = precos_sinteticos(list(ativos))
        zeros = pd.DataFrame(0.0, index=fech.index, columns=fech.columns)
        prov = zeros.copy()
        prov.iloc[::21] = 0.05
        return dados.Cotacoes(fech, prov, zeros)

    def cdi(inicio, hoje=None):
        return pd.Series(0.045, index=pd.bdate_range(inicio, pd.Timestamp.today().normalize()))

    def indices(inicio):
        d = pd.bdate_range(inicio, pd.Timestamp.today().normalize())
        return {"Ibovespa": pd.Series(np.exp(np.linspace(0, 0.3, len(d))), index=d)}

    monkeypatch.setattr(dados, "buscar_cotacoes", cotacoes)
    monkeypatch.setattr(dados, "buscar_cdi", cdi)
    monkeypatch.setattr(dados, "buscar_indices", indices)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _app_com(planilha: bytes | None) -> AppTest:
    at = AppTest.from_file(str(RAIZ / "streamlit_app.py"), default_timeout=300)
    if planilha is not None:
        estado = {}
        sessao.carregar(estado, planilha, assinatura="teste")
        for k, v in estado.items():
            at.session_state[k] = v
    return at


AMIGO_A = {"PETR4": (100, 30.0), "VALE3": (50, 60.0), "MXRF11": (200, 10.0), "HGLG11": (10, 160.0),
           "ITUB4": (40, 30.0), "KNRI11": (8, 150.0)}
AMIGO_B = {"WEGE3": (30, 40.0), "BBAS3": (60, 25.0), "XPML11": (15, 100.0), "BTLG11": (12, 100.0)}


def test_sem_planilha_mostra_so_as_instrucoes(fontes):
    at = _app_com(None).run()
    assert not at.exception
    assert not any(h.value.startswith("1️⃣") for h in at.header)
    assert any("Nada é gravado" in i.value for i in at.info)


def test_cada_sessao_ve_so_a_propria_planilha(fontes):
    a = _app_com(_movimentacao(AMIGO_A)).run()
    b = _app_com(_movimentacao(AMIGO_B)).run()
    assert not a.exception and not b.exception, (a.exception, b.exception)

    def ativos(at):
        t = [d.value for d in at.dataframe if "Preço médio" in d.value.columns and "Valor hoje" in d.value.columns][0]
        return set(t["Ativo"])

    assert ativos(a) == set(AMIGO_A) and ativos(b) == set(AMIGO_B)
    assert any(h.value.startswith("3️⃣") for h in a.header)
    # proventos exatos do extrato
    assert any("datas e valores exatos" in c.value for c in a.caption)


def test_planilha_nova_apaga_o_que_dependia_da_anterior():
    estado = {"meta_FII": 0.5, "criterio": "menor_risco", "walk_forward": object(), "outra_coisa": 1}
    sessao.carregar(estado, _movimentacao(AMIGO_A), assinatura=("a", None))
    assert "meta_FII" not in estado and "criterio" not in estado and "walk_forward" not in estado
    assert estado["outra_coisa"] == 1 and set(estado[sessao.CHAVE_DADOS].posicoes["ativo"]) == set(AMIGO_A)
    estado["meta_FII"] = 0.3
    sessao.carregar(estado, _movimentacao(AMIGO_B), assinatura=("b", None))
    assert "meta_FII" not in estado and set(estado[sessao.CHAVE_DADOS].posicoes["ativo"]) == set(AMIGO_B)
    sessao.carregar(estado, None)
    assert sessao.CHAVE_DADOS not in estado


def test_mesma_planilha_nao_e_relida():
    estado = {}
    primeira = sessao.carregar(estado, _movimentacao(AMIGO_A), assinatura=("a", None))
    estado["meta_FII"] = 0.4
    segunda = sessao.carregar(estado, _movimentacao(AMIGO_A), assinatura=("a", None))
    assert segunda is primeira and estado["meta_FII"] == 0.4


def test_carteira_do_extrato_com_classes_e_proventos():
    c = b3.carteira_do_extrato(b3.ler_movimentacao(_movimentacao({"SNAG11": (100, 10.0), "IVVB11": (2, 300.0),
                                                                   "BOVA11": (5, 120.0), "PETR4F": (7, 30.0)})))
    p = c.posicoes.set_index("ativo")
    assert p.at["SNAG11", "classe"] == "Fiagro" and p.at["IVVB11", "classe"] == "Exterior"
    assert p.at["BOVA11", "classe"] == "Ação" and "PETR4" in p.index  # sem o F do fracionário
    assert p.at["SNAG11", "proventos"] == pytest.approx(8.0)
    assert len(c.proventos) == 3  # SNAG11, IVVB11 e BOVA11 terminam em 11 no gerador


def test_sem_metas_os_passos_2_e_3_pedem_as_metas(fontes):
    at = _app_com(_movimentacao(AMIGO_A)).run()
    assert not at.exception
    assert any("Defina as suas metas" in i.value for i in at.info)
    assert not any("% depois" in d.value.columns for d in at.dataframe)


def test_metas_com_classe_nova_dizem_o_que_comprar(fontes):
    at = _app_com(_movimentacao(AMIGO_A))
    at.session_state["metas_usuario"] = pd.Series({"Ação": 0.40, "FII": 0.40, "Exterior": 0.20})
    at.session_state["novos_usuario"] = {"Exterior": ["IVVB11"]}
    at.run()
    assert not at.exception, at.exception
    ideal = [d.value for d in at.dataframe if "O que fazer" in d.value.columns][0].set_index("Ativo")
    assert ideal.at["IVVB11", "O que fazer"] == "🆕 Começar a comprar"
    classes = [d.value for d in at.dataframe if "% ideal (meta)" in d.value.columns][0].set_index("Classe")
    assert classes.at["Exterior", "% ideal (meta)"] == "20,0%"
    assert any("% depois" in d.value.columns for d in at.dataframe)


def test_codigos_digitados():
    assert sessao.ler_codigos("ivvb11, knri11 PETR4F") == (["IVVB11", "KNRI11", "PETR4"], [])
    assert sessao.ler_codigos("IVVB, 123") == ([], ["IVVB", "123"])


def test_metas_no_link_ida_e_volta():
    from carteira import link
    metas = pd.Series({"Ação": 0.30, "FII": 0.3417, "Fiagro": 0.0583, "Renda Fixa": 0.20, "Exterior": 0.10})
    params = link.montar(metas, {"Exterior": ["IVVB11"]})
    assert params["fii"] == "34.17" and params["novos_exterior"] == "IVVB11"
    lidas, novos = link.ler(params)
    assert lidas.round(4).to_dict() == metas.round(4).to_dict() and novos == {"Exterior": ["IVVB11"]}
    assert link.ler({"acao": "50", "fii": "20"}) is None  # não soma 100%


def test_link_com_metas_aplica_sozinho_e_gera_o_excel(fontes):
    from openpyxl import load_workbook
    from carteira import relatorio
    at = _app_com(_movimentacao(AMIGO_A))
    at.query_params["acao"] = "40"
    at.query_params["fii"] = "40"
    at.query_params["exterior"] = "20"
    at.query_params["novos_exterior"] = "IVVB11"
    at.run()
    assert not at.exception, at.exception
    assert any("% depois" in d.value.columns for d in at.dataframe)  # metas do link valeram
    abas = at.session_state["_relatorio"]
    assert {"Carteira hoje", "Rentabilidade", "Metas por classe", "Carteira ideal", "Plano de aporte",
            "Modelos comparados"} <= set(abas)
    assert any("O que cada carteira tira" in m.value for m in at.markdown)
    assert any("nas recompras, você tivesse seguido o site" in h.value for h in at.header)
    assert any("seguindo o site" in i.value for i in at.info)
    assert {"E se seguisse o site", "E se, mês a mês"} <= set(abas)
    wb = load_workbook(io.BytesIO(relatorio.excel(abas)))
    assert wb["Metas por classe"]["B2"].number_format == "0.0%"
    assert "IVVB11" in set(abas["Carteira ideal"]["Ativo"])
