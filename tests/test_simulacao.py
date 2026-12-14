"""E se, nas recompras, você tivesse seguido o site: só o dinheiro das recompras muda."""
import numpy as np
import pandas as pd
import pytest

from carteira import limpeza, otimizacao, rentabilidade, simulacao
from tests.conftest import precos_sinteticos

ATIVOS = ["PETR4", "VALE3", "ITUB4", "MXRF11", "HGLG11", "KNRI11"]
CLASSES = pd.Series({"PETR4": "Ação", "VALE3": "Ação", "ITUB4": "Ação", "MXRF11": "FII", "HGLG11": "FII",
                     "KNRI11": "FII", "XXXX11": "FII"})
METAS = pd.Series({"Ação": 0.4, "FII": 0.4, "Renda Fixa": 0.2})
CRIT = {otimizacao.PARIDADE: "site"}


def _linha(d, a, tipo, q, p):
    return {"data": d, "ativo": a, "tipo": tipo, "quantidade": q, "preco": p, "classe": CLASSES[a],
            "valor_total": q * p, "custos": 0.0, "vencimento": ""}


def _transacoes(fech, datas, vende_vale=True):
    """Começa com os 6 ativos; depois todo mês recompra só PETR4 e MXRF11; vende todo o VALE3."""
    linhas = [_linha(datas[0], a, "compra", 10, fech.at[datas[0], a]) for a in ATIVOS]
    for d in datas[1:]:
        linhas += [_linha(d, "PETR4", "compra", 5, fech.at[d, "PETR4"]), _linha(d, "MXRF11", "compra", 5, fech.at[d, "MXRF11"])]
    if vende_vale:
        d = datas[5]
        linhas.append(_linha(d, "VALE3", "venda", 10, fech.at[d, "VALE3"]))
    return pd.DataFrame(linhas)


@pytest.fixture
def cenario():
    fech = precos_sinteticos(ATIVOS, dias=1500)
    prov = pd.DataFrame(0.0, index=fech.index, columns=fech.columns)
    prov.iloc[::21, 3:] = 0.1
    datas = list(fech.index[[800 + 21 * k for k in range(20)]])
    return fech, prov, datas, fech.index[-1]


def _rodar(fech, prov, t, hoje):
    return simulacao.simular(t, fech, prov, CLASSES, METAS, CRIT, 3.0, 0.2, hoje)


def test_mesmas_compras_e_a_sua_carteira_bate(cenario):
    fech, prov, datas, hoje = cenario
    t = _transacoes(fech, datas)
    s = _rodar(fech, prov, t, hoje)
    compras = float(t.loc[t["tipo"] == "compra", "valor_total"].sum())
    assert s.total[simulacao.APLICADO].iloc[-1] == pytest.approx(compras)
    qtd = t.assign(q=np.where(t["tipo"] == "compra", 1, -1) * t["quantidade"]).groupby("ativo")["q"].sum()
    assert s.patrimonio[simulacao.COMO_VOCE_FEZ].iloc[-1] == pytest.approx(float((qtd * fech.iloc[-1][qtd.index]).sum()))
    assert s.resumo.loc[simulacao.COMO_VOCE_FEZ, "vendas"] == pytest.approx(10 * fech.at[datas[5], "VALE3"])


def test_recompras_vao_para_o_que_o_site_recomenda(cenario):
    fech, prov, datas, hoje = cenario
    s = _rodar(fech, prov, _transacoes(fech, datas), hoje)
    voce, site = s.pesos_hoje[simulacao.COMO_VOCE_FEZ], s.pesos_hoje["site"]
    for a in ("ITUB4", "HGLG11", "KNRI11"):  # você só recomprava PETR4 e MXRF11
        assert site[a] > voce[a] + 0.03
    assert site.get("VALE3", 0.0) == 0.0  # vendeu tudo: a cópia também
    assert len(s.trocas["site"]) == len(datas) - 1
    assert s.trocas["site"]["valor"].sum() == pytest.approx(
        sum(5 * fech.at[d, "PETR4"] + 5 * fech.at[d, "MXRF11"] for d in datas[1:]))


def test_sem_recompra_as_duas_sao_iguais(cenario):
    fech, prov, datas, hoje = cenario
    t = pd.DataFrame([_linha(datas[k], a, "compra", 10, fech.at[datas[k], a]) for k, a in enumerate(ATIVOS)])
    s = _rodar(fech, prov, t, hoje)
    pd.testing.assert_series_equal(s.patrimonio["site"], s.patrimonio[simulacao.COMO_VOCE_FEZ], check_names=False)
    assert s.trocas["site"].empty


def test_so_usa_o_passado(cenario):
    fech, prov, datas, hoje = cenario
    t = _transacoes(fech, datas)
    s = _rodar(fech, prov, t, hoje)
    mexido = fech.copy()
    corte = datas[-1] + pd.Timedelta(days=3)
    mexido.loc[mexido.index > corte, "ITUB4"] *= 3.0  # o futuro muda...
    s2 = _rodar(mexido, prov, t, hoje)
    antes = s.patrimonio.index <= corte
    pd.testing.assert_series_equal(s.patrimonio["site"][antes], s2.patrimonio["site"][antes])  # ...o passado não


def test_ativo_sem_cotacao_vale_pelo_custo(cenario):
    fech, prov, datas, hoje = cenario
    t = _transacoes(fech, datas)
    extra = pd.DataFrame([_linha(datas[0], "XXXX11", "compra", 10, 50.0)])
    s = _rodar(fech, prov, pd.concat([t, extra], ignore_index=True), hoje)
    s0 = _rodar(fech, prov, t, hoje)
    assert s.sem_cotacao == ["XXXX11"]
    diff = s.patrimonio[simulacao.COMO_VOCE_FEZ] - s0.patrimonio[simulacao.COMO_VOCE_FEZ]
    assert diff.iloc[-1] == pytest.approx(500.0)


def test_desdobro_que_o_yahoo_nao_corrigiu():
    fech = precos_sinteticos(["XPSF11", "MXRF11"], dias=600)
    dia = fech.index[300]
    sem_ajuste = fech.copy()
    sem_ajuste.loc[sem_ajuste.index < dia, "XPSF11"] *= 10  # como o Yahoo guardou
    eventos = pd.DataFrame({"ativo": ["XPSF11"], "data": [dia + pd.Timedelta(days=3)], "razao": [10.0]})
    f, _, d, corrigidos = limpeza.corrigir_desdobros_esquecidos(sem_ajuste, None, pd.DataFrame(), eventos)
    assert corrigidos == ["XPSF11"] and d.loc[dia, "XPSF11"] == 10.0
    pd.testing.assert_frame_equal(f, fech)
    _, _, _, nada = limpeza.corrigir_desdobros_esquecidos(fech, None, None, eventos)  # já corrigido: não mexe
    assert nada == []


def test_eventos_de_desdobro_do_extrato():
    t = pd.DataFrame([
        {"data": pd.Timestamp("2021-01-04"), "ativo": "KISU11", "tipo": "compra", "quantidade": 5.0},
        {"data": pd.Timestamp("2021-07-27"), "ativo": "KISU11", "tipo": "desdobro", "quantidade": 45.0},
    ])
    ev = rentabilidade.eventos_de_desdobro(t)
    assert ev.iloc[0]["razao"] == pytest.approx(10.0)
