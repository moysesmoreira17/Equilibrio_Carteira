import numpy as np
import pandas as pd
import pytest

from carteira import otimizacao as O
from tests.conftest import precos_sinteticos

ATIVOS = [f"A{i}" for i in range(8)]


@pytest.fixture
def retornos():
    return O.retornos_semanais(precos_sinteticos(ATIVOS, curtos=("A7",)))


def test_ativo_com_historico_curto_fica_de_fora(retornos):
    dentro = O.ativos_com_historico(retornos)
    assert "A7" not in dentro and len(dentro) == 7


def test_ledoit_wolf_e_simetrica_e_positiva(retornos):
    x = retornos[ATIVOS[:7]].dropna().to_numpy()
    cov, intensidade = O.covariancia_ledoit_wolf(x)
    assert 0.0 <= intensidade <= 1.0
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_bayes_stein_puxa_medias_para_o_centro(retornos):
    x = retornos[ATIVOS[:7]].dropna().to_numpy()
    cov, _ = O.covariancia_ledoit_wolf(x)
    medias, intensidade = O.medias_bayes_stein(x, cov)
    assert 0.0 < intensidade <= 1.0
    assert medias.std() <= x.mean(axis=0).std() + 1e-15


@pytest.mark.parametrize("teto", [0.15, 0.30])
def test_maximo_sharpe_respeita_teto_e_soma_um(retornos, teto):
    dentro = O.ativos_com_historico(retornos)
    e = O.estimar(retornos, dentro, 3)
    w = O.maximo_sharpe(e, 0.10, teto)
    assert np.isclose(w.sum(), 1.0) and (w >= -1e-9).all() and (w <= max(teto, 1 / len(w)) + 1e-6).all()
    s_otimo = O.desempenho(w, e, 0.10)["sharpe"]
    s_iguais = O.desempenho(np.full(len(w), 1 / len(w)), e, 0.10)["sharpe"]
    assert s_otimo >= s_iguais - 1e-9  # dentro da amostra, nunca pior que pesos iguais


def test_teto_menor_que_um_sobre_n_e_ajustado(retornos):
    e = O.estimar(retornos, ["A0", "A1", "A2"], 3)
    w = O.maximo_sharpe(e, 0.10, 0.10)  # 3 ativos não cabem em 10% cada
    assert np.isclose(w.sum(), 1.0)


def test_fronteira_e_crescente_em_risco(retornos):
    e = O.estimar(retornos, O.ativos_com_historico(retornos), 3)
    f = O.fronteira(e, 0.3, pontos=10)
    assert len(f) >= 5
    assert (np.diff(f["retorno"]) >= -1e-9).all()


def test_plano_de_aporte_so_compra_e_cabe_no_aporte():
    alvo = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    valores = pd.Series({"A": 100.0, "B": 600.0, "C": 300.0})  # A muito abaixo do alvo
    precos = pd.Series({"A": 10.0, "B": 25.0, "C": 7.0})
    plano, sobra = O.plano_aporte(valores, alvo, precos, 500.0)
    assert (plano["cotas"] >= 0).all() and plano["comprar_rs"].sum() <= 500.0 + 1e-9
    assert sobra == pytest.approx(500.0 - plano["comprar_rs"].sum())
    assert plano.loc["A", "comprar_rs"] > plano.loc["B", "comprar_rs"]
    assert sobra < precos.min()  # nada que ainda falte cabia na sobra
    assert np.isclose(plano["peso_depois"].sum(), 1.0)


def test_walk_forward_compara_tres_regras(retornos):
    dentro = O.ativos_com_historico(retornos)
    wf = O.walk_forward(retornos, dentro, 2, 0.25, 0.10)
    assert set(wf.metricas.index) == {O.IDEAL, O.MENOR_RISCO, O.IGUAIS}
    assert (wf.curvas > 0).all().all()


def test_walk_forward_nao_olha_o_futuro(retornos):
    dentro = O.ativos_com_historico(retornos)
    a = O.walk_forward(retornos, dentro, 2, 0.25, 0.10)
    alterado = retornos.copy()
    corte = a.curvas.index[40]
    alterado.loc[alterado.index > corte, dentro] *= 3
    b = O.walk_forward(alterado, dentro, 2, 0.25, 0.10)
    pd.testing.assert_frame_equal(a.curvas.loc[:corte], b.curvas.loc[:corte])


def test_walk_forward_recusa_historico_curto(retornos):
    with pytest.raises(ValueError, match="curto"):
        O.walk_forward(retornos.iloc[:60], ["A0", "A1"], 2, 0.25, 0.10)


def _carteira_pequena():
    return pd.DataFrame({
        "ativo": ["A", "B", "C", "F1", "F2", "NOVO", "RF"],
        "classe": ["Ação", "Ação", "Ação", "FII", "FII", "FII", "Renda Fixa"],
        "valor_atual": [100.0, 100.0, 100.0, 300.0, 200.0, 100.0, 100.0],
    })


def test_distribuir_metas_respeita_classes_e_fixos():
    c = _carteira_pequena()
    metas = pd.Series({"Ação": 0.40, "FII": 0.40, "Renda Fixa": 0.10, "Exterior": 0.10})
    m = O.distribuir_metas(c, metas, ["A", "B", "C", "F1", "F2"])
    # NOVO (sem histórico) mantém a fatia de hoje dentro dos FIIs: 100 / 600 da meta de 40%
    assert m.ideal_fixo["NOVO"] == pytest.approx(0.40 * 100 / 600)
    assert m.ideal_fixo["RF"] == pytest.approx(0.10)
    assert m.ideal_fixo["Exterior (a definir)"] == pytest.approx(0.10)
    assert m.linhas_novas == {"Exterior (a definir)": "Exterior"}
    assert m.fatia_modelo["FII"] == pytest.approx(0.40 * 500 / 600)
    assert m.fatia_modelo["Ação"] == pytest.approx(0.40)
    total = m.ideal_fixo.sum() + sum(m.fatia_modelo.values())
    assert total == pytest.approx(1.0)


def test_classe_sem_meta_mantem_o_peso_de_hoje():
    c = _carteira_pequena()
    m = O.distribuir_metas(c, pd.Series({"Ação": 0.5, "FII": 0.5}), ["A", "B", "C", "F1", "F2"])
    assert m.ideal_fixo["RF"] == pytest.approx(0.10)  # 100 de 1000
    assert m.ideal_fixo.sum() + sum(m.fatia_modelo.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("criterio", list(O.CRITERIOS))
def test_pesos_com_classes_respeitam_as_metas(retornos, criterio):
    dentro = O.ativos_com_historico(retornos)
    e = O.estimar(retornos, dentro, 3)
    grupos = ["X" if i < 4 else "Y" for i in range(len(dentro))]
    w = O.pesos_com_classes(e, grupos, {"X": 0.7, "Y": 0.3}, 0.5, criterio)
    assert np.isclose(w.sum(), 1.0) and (w >= -1e-9).all()
    assert w[:4].sum() == pytest.approx(0.7, abs=1e-6) and w[4:].sum() == pytest.approx(0.3, abs=1e-6)
    if criterio == O.PARIDADE:
        assert (w > 0).all()  # ninguém fica de fora


def test_paridade_de_risco_iguala_contribuicoes():
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.01]])
    w = O.paridade_de_risco(cov)
    contrib = w * (cov @ w)
    assert np.allclose(contrib, contrib.mean(), rtol=1e-4)
    assert w[2] > w[0] > w[1]  # menos volátil recebe mais


def test_menor_risco_com_classes_tem_menos_risco_que_pesos_iguais(retornos):
    dentro = O.ativos_com_historico(retornos)
    e = O.estimar(retornos, dentro, 3)
    grupos = ["X" if i < 4 else "Y" for i in range(len(dentro))]
    alvo = {"X": 0.6, "Y": 0.4}
    w = O.pesos_com_classes(e, grupos, alvo, 0.5, O.MENOR_RISCO_CLASSE)
    iguais = O.pesos_iguais_nas_metas(grupos, alvo)
    assert O.desempenho(w, e)["volatilidade"] <= O.desempenho(iguais, e)["volatilidade"] + 1e-9


def test_alocacao_ideal_inclui_classe_sem_ativo():
    c = _carteira_pequena()
    ideal = pd.Series({"A": 0.1, "B": 0.1, "C": 0.1, "F1": 0.2, "F2": 0.2, "NOVO": 0.05, "RF": 0.15,
                       "Exterior (a definir)": 0.1})
    df = O.alocacao_ideal(c, ideal, {"Exterior (a definir)": "Exterior"}, ["A", "B", "C", "F1", "F2"])
    assert len(df) == 8 and df["peso_ideal"].sum() == pytest.approx(1.0) and df["peso_atual"].sum() == pytest.approx(1.0)
    assert df.at["Exterior (a definir)", "sem_ativo"] and df.at["Exterior (a definir)", "valor_atual"] == 0


def test_plano_com_tesouro_fracionado_e_linha_sem_ativo():
    valores = pd.Series({"A": 500.0, "RF": 400.0, "EXT": 0.0})
    alvo = pd.Series({"A": 0.5, "RF": 0.4, "EXT": 0.1})
    precos = pd.Series({"A": 30.0, "RF": 584.23, "EXT": np.nan})
    passos = pd.Series({"A": 1.0, "RF": 0.01, "EXT": 1.0})
    plano, sobra = O.plano_aporte(valores, alvo, precos, 300.0, passos)
    assert plano.at["EXT", "sem_preco"] and plano.at["EXT", "comprar_rs"] > 0
    assert plano.at["RF", "cotas"] == pytest.approx(round(plano.at["RF", "cotas"] / 0.01) * 0.01)
    assert plano["comprar_rs"].sum() + sobra == pytest.approx(300.0)
    assert sobra >= -1e-9


def test_walk_forward_com_regras_proprias(retornos):
    dentro = O.ativos_com_historico(retornos)
    grupos = ["X" if i < 4 else "Y" for i in range(len(dentro))]
    regras = {"Paridade": lambda e: O.pesos_com_classes(e, grupos, {"X": 0.5, "Y": 0.5}, 1.0, O.PARIDADE),
              "Iguais": lambda e: O.pesos_iguais_nas_metas(grupos, {"X": 0.5, "Y": 0.5})}
    wf = O.walk_forward(retornos, dentro, 2, 1.0, 0.10, regras=regras)
    assert set(wf.metricas.index) == {"Paridade", "Iguais"}


def test_carteira_ideal_tem_o_maior_retorno_por_risco(retornos):
    dentro = O.ativos_com_historico(retornos)
    e = O.estimar(retornos, dentro, 3)
    w = O.carteira_ideal(e, 0.25)
    rr = O.desempenho(w, e)["retorno_por_risco"]
    for outra in (O.minima_variancia(e, 0.25), np.full(len(w), 1 / len(w))):
        assert rr >= O.desempenho(outra, e)["retorno_por_risco"] - 1e-9


def test_ideal_nao_premia_risco_quando_o_cdi_esta_acima():
    # dois ativos com o mesmo retorno esperado, um muito mais arriscado; CDI acima de ambos
    e = O.Estimativa(["A", "B"], np.array([0.08, 0.08]), np.diag([0.01, 0.16]), 150,
                     pd.Timestamp("2024-01-05"), pd.Timestamp("2026-12-04"), 0.5, 0.1)
    w = O.carteira_ideal(e, 1.0)
    assert w[0] > 0.9  # fica no menos arriscado
    w_sharpe_cdi = O.maximo_sharpe(e, 0.136, 1.0)
    assert w_sharpe_cdi[1] > w[1]  # o Sharpe contra o CDI empurraria para o arriscado


def test_plano_prioriza_o_mais_longe_da_meta():
    """O mais longe da meta completa a cota com as sobras; sem cota possível, a parte dele fica guardada."""
    import pandas as pd
    from carteira import otimizacao as o
    v = pd.Series({"IVVB11": 0.0, "SNME11": 400.0, "BBSE3": 470.0, "VALE3": 470.0, "PETR4": 470.0, "OUTRO": 18000.0})
    alvo = pd.Series({"IVVB11": .10, "SNME11": .04, "BBSE3": .037, "VALE3": .033, "PETR4": .034, "OUTRO": .756})
    px = pd.Series({"IVVB11": 453.33, "SNME11": 8.24, "BBSE3": 34.6, "VALE3": 55.5, "PETR4": 39.0, "OUTRO": 10.0})
    plano, sobra = o.plano_aporte(v, alvo, px, 675.0)
    assert plano.at["IVVB11", "cotas"] == 1 and not plano.attrs["guardado"]  # a parte dele (≈R$ 380) não pagava a cota
    assert plano["comprar_rs"].sum() + sobra == __import__("pytest").approx(675.0)
    plano, sobra = o.plano_aporte(v, alvo, px, 300.0)
    guardado = plano.attrs["guardado"]["IVVB11"]
    assert plano.at["IVVB11", "cotas"] == 0 and guardado > 150
    assert sobra >= guardado  # a parte dele não foi para os outros
