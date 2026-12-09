import numpy as np
import pandas as pd
import pytest

from carteira import limpeza as L


def _serie(valores, inicio="2026-01-01"):
    return pd.DataFrame({"X": valores}, index=pd.bdate_range(inicio, periods=len(valores)))


def test_pico_que_volta_e_removido():
    # como o XPML11 em jan/2026: R$ 110 → R$ 1,07 por três dias → R$ 109
    f = _serie([110, 110.1, 1.07, 1.07, 1.06, 109.6, 109.1])
    limpo, removidos = L.remover_picos(f)
    assert removidos["X"] == 3
    assert limpo["X"].iloc[2:5].isna().all() and limpo["X"].notna().sum() == 4


def test_queda_que_fica_nao_e_removida():
    f = _serie([15.6, 15.9, 9.34, 8.97, 8.06, 7.61, 7.49])  # queda real (não volta)
    limpo, removidos = L.remover_picos(f)
    assert removidos["X"] == 0 and limpo["X"].notna().all()


def test_retorno_total_reinveste_proventos():
    f = _serie([10.0, 10.0, 9.0, 9.0])  # cai 1 no dia ex de um provento de 1
    prov = pd.DataFrame({"X": [0.0, 0.0, 1.0, 0.0]}, index=f.index)
    idx = L.indice_retorno_total(f, prov)
    assert idx["X"].iloc[-1] == pytest.approx(1.0)  # sem ganho nem perda
    assert L.indice_retorno_total(f)["X"].iloc[-1] == pytest.approx(0.9)


def test_provento_fora_de_pregao_vai_para_o_seguinte():
    f = _serie([10.0, 10.0, 9.0])
    prov = pd.DataFrame({"X": [1.0]}, index=[f.index[1] + pd.Timedelta(hours=12)])
    idx = L.indice_retorno_total(f, prov)
    assert idx["X"].iloc[-1] == pytest.approx(1.0)


def test_winsorizacao_limita_so_o_extremo():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.02, (200, 2))
    x[50, 0] = -0.8
    y, cortes = L.winsorizar(x)
    assert cortes >= 1 and y[50, 0] > -0.2
    assert np.allclose(y[:, 1], np.clip(x[:, 1], y[:, 1].min(), y[:, 1].max()))


def test_conferencia_com_compras_corrige_bonificacao():
    f = _serie([9.13, 9.20, 9.10, 9.15])
    t = pd.DataFrame({"data": [f.index[0]], "ativo": ["X"], "tipo": ["compra"], "preco": [11.86]})
    sem = L.conferir_com_compras(f, t)
    assert sem.loc["X", "compras_fora"] == 1
    desdobros = pd.DataFrame({"X": [0.0, 0.0, 1.3, 0.0]}, index=f.index)  # bonificação de 30%
    com = L.conferir_com_compras(f, t, desdobros)
    assert com.loc["X", "compras_fora"] == 0
