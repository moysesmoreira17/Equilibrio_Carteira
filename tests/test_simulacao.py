"""E se você tivesse seguido o site: mesmo dinheiro, só o passado, sem vender."""
import numpy as np
import pandas as pd
import pytest

from carteira import otimizacao, simulacao
from tests.conftest import precos_sinteticos

ATIVOS = ["PETR4", "VALE3", "ITUB4", "MXRF11", "HGLG11", "KNRI11"]
CLASSES = pd.Series({"PETR4": "Ação", "VALE3": "Ação", "ITUB4": "Ação", "MXRF11": "FII", "HGLG11": "FII",
                     "KNRI11": "FII", "XXXX11": "FII"})
METAS = pd.Series({"Ação": 0.4, "FII": 0.4, "Renda Fixa": 0.2})
CRIT = {otimizacao.PARIDADE: "site"}


def _transacoes(datas):
    """Começa com os 6 ativos; depois todo mês compra só PETR4 e MXRF11; vende um pouco de VALE3."""
    linhas = []
    for a in ATIVOS:
        linhas.append({"data": datas[0], "ativo": a, "tipo": "compra", "quantidade": 10, "preco": 20.0})
    for d in datas[1:]:
        linhas.append({"data": d, "ativo": "PETR4", "tipo": "compra", "quantidade": 5, "preco": 20.0})
        linhas.append({"data": d, "ativo": "MXRF11", "tipo": "compra", "quantidade": 5, "preco": 20.0})
    linhas.append({"data": datas[5] + pd.Timedelta(days=1), "ativo": "VALE3", "tipo": "venda", "quantidade": 4, "preco": 22.0})
    t = pd.DataFrame(linhas)
    t["classe"] = t["ativo"].map(CLASSES)
    t["valor_total"] = t["quantidade"] * t["preco"]
    t["custos"] = 0.0
    t["vencimento"] = ""
    return t.sort_values("data").reset_index(drop=True)


@pytest.fixture
def cenario():
    fech = precos_sinteticos(ATIVOS, dias=1500)
    prov = pd.DataFrame(0.0, index=fech.index, columns=fech.columns)
    prov.iloc[::21, 3:] = 0.1
    datas = list(fech.index[[800 + 21 * k for k in range(20)]])
    return fech, prov, _transacoes(datas), fech.index[-1]


def _rodar(fech, prov, t, hoje):
    return simulacao.simular(t, fech, prov, None, CLASSES, METAS, CRIT, 3.0, 0.2, hoje)


def test_mesmo_dinheiro_nas_duas(cenario):
    fech, prov, t, hoje = cenario
    s = _rodar(fech, prov, t, hoje)
    colocado = float((t["valor_total"] * np.where(t["tipo"] == "compra", 1, -1)).sum())
    assert s.total[simulacao.APLICADO].iloc[-1] == pytest.approx(colocado)
    assert s.fluxos["site"].sum() == pytest.approx(colocado)
    assert s.fluxos[simulacao.COMO_VOCE_FEZ].sum() == pytest.approx(colocado)
    # a sua carteira vale as suas cotas ao fechamento de hoje
    qtd = t.assign(q=np.where(t["tipo"] == "compra", 1, -1) * t["quantidade"]).groupby("ativo")["q"].sum()
    assert s.patrimonio[simulacao.COMO_VOCE_FEZ].iloc[-1] == pytest.approx(float((qtd * fech.iloc[-1][qtd.index]).sum()))


def test_o_site_espalha_o_dinheiro_e_respeita_as_metas(cenario):
    fech, prov, t, hoje = cenario
    s = _rodar(fech, prov, t, hoje)
    pesos = s.pesos_hoje["site"]
    assert (pesos[["ITUB4", "HGLG11", "KNRI11"]] > 0.08).all()  # você só comprava PETR4 e MXRF11
    por_classe = pesos.groupby(CLASSES.reindex(pesos.index)).sum()
    assert por_classe["Ação"] == pytest.approx(0.5, abs=0.06) and por_classe["FII"] == pytest.approx(0.5, abs=0.06)
    assert s.revisoes_com_modelo["site"] == s.revisoes  # 800 pregões antes: sempre havia histórico


def test_so_usa_o_passado(cenario):
    fech, prov, t, hoje = cenario
    s = _rodar(fech, prov, t, hoje)
    mexido = fech.copy()
    corte = t["data"].iloc[-1] + pd.Timedelta(days=3)
    mexido.loc[mexido.index > corte, "PETR4"] *= 3.0  # o futuro muda...
    s2 = _rodar(mexido, prov, t, hoje)
    antes = s.patrimonio.index <= corte
    pd.testing.assert_series_equal(s.patrimonio["site"][antes], s2.patrimonio["site"][antes])  # ...o passado não
    assert s2.patrimonio["site"].iloc[-1] > s.patrimonio["site"].iloc[-1]


def test_ativo_sem_cotacao_vale_pelo_custo(cenario):
    fech, prov, t, hoje = cenario
    extra = pd.DataFrame([{"data": t["data"].iloc[0], "ativo": "XXXX11", "tipo": "compra", "quantidade": 10,
                           "preco": 50.0, "classe": "FII", "valor_total": 500.0, "custos": 0.0, "vencimento": ""}])
    s = _rodar(fech, prov, pd.concat([t, extra], ignore_index=True), hoje)
    s0 = _rodar(fech, prov, t, hoje)
    assert s.sem_cotacao == ["XXXX11"]
    diff = s.patrimonio[simulacao.COMO_VOCE_FEZ] - s0.patrimonio[simulacao.COMO_VOCE_FEZ]
    assert diff.iloc[-1] == pytest.approx(500.0)
