import numpy as np
import pandas as pd
import pytest

from carteira import rentabilidade as R


def _t(linhas):
    df = pd.DataFrame(linhas, columns=["data", "ativo", "tipo", "quantidade", "preco", "valor_total"])
    df["data"] = pd.to_datetime(df["data"])
    df["custos"] = 0.0
    return df


def test_tir_de_um_aporte_que_dobra_em_um_ano():
    fluxos = pd.Series([-100.0], index=[pd.Timestamp("2024-01-01")])
    assert R.tir(fluxos, 200.0, pd.Timestamp("2024-12-31") + pd.Timedelta(hours=6)) == pytest.approx(1.0, rel=1e-2)


def test_quantidades_com_desdobro_e_venda():
    t = _t([["2024-01-02", "X", "compra", 10, 10, 100], ["2024-03-01", "X", "desdobro", 90, 0, 0],
            ["2024-06-01", "X", "venda", 50, 1.2, 60]])
    q = R.quantidades_no_tempo(t, ["X"], pd.DatetimeIndex(["2024-02-01", "2024-04-01", "2024-07-01"]))
    assert list(q["X"]) == [10, 100, 50]


def test_proventos_desfazem_correcao_de_desdobro_e_batem_com_o_total():
    t = _t([["2024-01-02", "X", "compra", 10, 10, 100], ["2024-03-01", "X", "desdobro", 90, 0, 0]])
    datas = pd.DatetimeIndex(["2024-02-15", "2024-04-15"])
    por_cota = pd.DataFrame({"X": [0.01, 0.01]}, index=datas)  # Yahoo já corrigido pelo desdobro de 10:1
    desdobros = pd.DataFrame({"X": [10.0]}, index=[pd.Timestamp("2024-03-01")])
    prov, fator = R.proventos_por_data(t, por_cota, desdobros, pd.Series({"X": np.nan}))
    # antes do desdobro: 10 cotas × R$ 0,10; depois: 100 cotas × R$ 0,01
    assert list(prov["valor"].round(6)) == [1.0, 1.0] and fator["X"] == 1.0
    prov2, fator2 = R.proventos_por_data(t, por_cota, desdobros, pd.Series({"X": 3.0}))
    assert prov2["valor"].sum() == pytest.approx(3.0) and fator2["X"] == pytest.approx(1.5)


def test_mesmos_aportes_no_indice():
    datas = pd.bdate_range("2024-01-01", "2024-12-31")
    nivel = pd.Series(np.linspace(100, 200, len(datas)), index=datas)  # dobra no ano
    fluxos = pd.Series([-100.0], index=[datas[0]])
    assert R.valor_num_indice(fluxos, nivel, datas[-1]) == pytest.approx(200.0)


def test_comparacao_tem_carteira_e_indices():
    t = _t([["2024-01-02", "X", "compra", 10, 10, 100], ["2024-07-01", "X", "venda", 5, 12, 60]])
    prov = pd.DataFrame({"data": [pd.Timestamp("2024-04-01")], "ativo": ["X"], "valor": [5.0]})
    datas = pd.bdate_range("2023-12-01", "2024-12-31")
    cdi = pd.Series(0.04, index=datas)
    c = R.comparar(t, prov, 70.0, datas[-1], {"CDI": R.nivel_do_cdi(cdi)})
    assert set(c.tabela.index) == {"Sua carteira", "CDI"}
    assert c.investido_liquido == pytest.approx(40.0) and c.proventos_total == pytest.approx(5.0)
    assert c.tabela.at["CDI", "tir"] == pytest.approx((1.0004) ** 252 - 1, rel=0.05)


def test_renda_por_ativo_usa_12_meses():
    hoje = pd.Timestamp("2026-12-04")
    carteira = pd.DataFrame({"ativo": ["X", "RF"], "classe": ["FII", "Renda Fixa"], "quantidade": [100.0, 1.0],
                             "preco_atual": [10.0, 500.0], "valor_atual": [1000.0, 500.0]})
    por_cota = pd.DataFrame({"X": [0.1] * 14}, index=pd.date_range("2025-10-15", periods=14, freq="MS"))
    r = R.renda_por_ativo(carteira, por_cota, hoje)
    assert r.at["X", "provento_12m_por_cota"] == pytest.approx(1.2)
    assert r.at["X", "dy_12m"] == pytest.approx(0.12) and r.at["X", "renda_12m"] == pytest.approx(120.0)
    assert np.isnan(r.at["RF", "renda_12m"])
