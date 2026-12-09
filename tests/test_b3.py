"""Extratos da B3 simulados no formato da Área do Investidor."""
import io

import pandas as pd
import pytest

from carteira import b3


def _excel(abas: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nome, df in abas.items():
            df.to_excel(w, sheet_name=nome, index=False)
    return buf.getvalue()


def _posicao() -> bytes:
    acoes = pd.DataFrame({
        "Produto": ["PETR4 - PETROLEO BRASILEIRO S.A. PETROBRAS", "WEGE3 - WEG S.A.", None],
        "Instituição": ["XP INVESTIMENTOS CCTVM S/A"] * 2 + [None],
        "Conta": ["123", "123", None],
        "Código de Negociação": ["PETR4", "WEGE3", None],
        "CNPJ da Empresa": ["33.000.167/0001-01", "84.429.695/0001-11", None],
        "Código ISIN / Distribuição": ["BRPETRACNPR6", "BRWEGEACNOR0", None],
        "Tipo": ["PN", "ON", None], "Escriturador": ["BRADESCO", "BRADESCO", None],
        "Quantidade": [13, 12, None], "Quantidade Disponível": [13, 12, None], "Quantidade Indisponível": [0, 0, None],
        "Motivo": ["-", "-", None], "Preço de Fechamento": [41.78, 49.59, None], "Valor Atualizado": [543.14, 595.08, 1138.22],
    })
    fundos = pd.DataFrame({
        "Produto": ["SNAG11 - SUNO AGRO FIAGRO", "KNRI11 - KINEA RENDA IMOBILIARIA FII"],
        "Instituição": ["XP"] * 2, "Conta": ["1", "1"], "Código de Negociação": ["SNAG11", "KNRI11"],
        "CNPJ do Fundo": ["x", "y"], "Código ISIN / Distribuição": ["a", "b"], "Tipo": ["Cotas", "Cotas"],
        "Administrador": ["a", "b"], "Quantidade": [121, 5], "Quantidade Disponível": [121, 5],
        "Quantidade Indisponível": [0, 0], "Motivo": ["-", "-"], "Preço de Fechamento": [9.57, 160.0],
        "Valor Atualizado": [1157.97, 800.0],
    })
    tesouro = pd.DataFrame({
        "Produto": ["Tesouro Prefixado 2031", "Total"], "Instituição": ["XP", None], "Código ISIN": ["BRSTN", None],
        "Indexador": ["Prefixado", None], "Vencimento": ["01/01/2031", None], "Quantidade": [4.8, None],
        "Quantidade Disponível": [4.8, None], "Quantidade Indisponível": [0, None], "Motivo": ["-", None],
        "Valor Aplicado": [2091.31, None], "Valor bruto": [2810.0, None], "Valor líquido": [2700.0, None],
        "Valor Atualizado": [2810.0, None],
    })
    return _excel({"Acoes": acoes, "Fundo de Investimento": fundos, "Tesouro Direto": tesouro})


def _movimentacao(desde="05/12/2026") -> bytes:
    return _excel({"Movimentação": pd.DataFrame({
        "Entrada/Saída": ["Credito", "Credito", "Credito", "Credito", "Debito"],
        "Data": [desde, "08/12/2026", "10/12/2026", "15/12/2026", "15/12/2026"],
        "Movimentação": ["Transferência - Liquidação", "Rendimento", "Transferência - Liquidação", "Dividendo",
                         "Transferência - Liquidação"],
        "Produto": ["PETR4 - PETROLEO BRASILEIRO S.A. PETROBRAS", "SNAG11 - SUNO AGRO FIAGRO",
                    "KNRI11 - KINEA RENDA IMOBILIARIA FII", "PETR4 - PETROLEO BRASILEIRO S.A. PETROBRAS",
                    "CURY3 - CURY CONSTRUTORA"],
        "Instituição": ["XP"] * 5,
        "Quantidade": [2, 121, 5, 13, 18],
        "Preço unitário": [41.0, "-", 158.0, "-", 26.0],
        "Valor da Operação": [82.0, 12.10, 790.0, 9.88, 468.0],
    })})


def test_le_posicao_com_classes_e_tesouro():
    pos = b3.ler_posicao(_posicao(), "posicao-2026-12-16-10-00-00.xlsx").set_index("ativo")
    assert set(pos.index) == {"PETR4", "WEGE3", "SNAG11", "KNRI11", "Tesouro Prefixado 2031"}
    assert pos.at["SNAG11", "classe"] == "Fiagro" and pos.at["KNRI11", "classe"] == "FII"
    assert pos.at["Tesouro Prefixado 2031", "classe"] == "Renda Fixa"
    assert pos.at["Tesouro Prefixado 2031", "preco_referencia"] == pytest.approx(2810.0 / 4.8)
    assert pos["data_referencia"].iloc[0] == pd.Timestamp("2026-12-16")


def test_le_movimentacao_com_compras_vendas_e_proventos():
    mov = b3.ler_movimentacao(_movimentacao())
    assert list(mov["tipo"]) == ["compra", "provento", "compra", "provento", "venda"]
    assert mov["ativo"].tolist()[0] == "PETR4" and mov["data"].iloc[0] == pd.Timestamp("2026-12-05")
    assert mov.loc[1, "valor_total"] == pytest.approx(12.10)


def test_arquivo_errado_avisa():
    with pytest.raises(b3.ErroExtrato):
        b3.ler_movimentacao(_excel({"x": pd.DataFrame({"a": [1]})}))
    with pytest.raises(b3.ErroExtrato):
        b3.ler_posicao(_excel({"x": pd.DataFrame({"a": [1]})}))


def test_atualizacao_so_soma_cotas_quando_o_ativo_e_novo():
    mov = b3.ler_movimentacao(_excel({"Movimentação": pd.DataFrame({
        "Entrada/Saída": ["Credito", "Credito", "Credito", "Credito", "Credito"],
        "Data": ["09/03/2026", "25/03/2026", "13/12/2024", "19/12/2024", "13/12/2024"],
        "Movimentação": ["Transferência - Liquidação", "Atualização", "Atualização", "Resgate", "Atualização"],
        "Produto": ["PETR4 - PETROBRAS", "PETR4 - PETROBRAS", "BTHF11 - BTG", "BCFF11 - BTG FOF", "BCFF11 - BTG FOF"],
        "Instituição": ["XP"] * 5, "Quantidade": [6, 6, 108.8, 136, 136],
        "Preço unitário": [40.39, "-", "-", 0.561, "-"], "Valor da Operação": [242.34, "-", "-", 76.29, "-"],
    })}))
    tipos = dict(zip(zip(mov["ativo"], mov["tipo"]), mov["quantidade"]))
    assert ("PETR4", "atualização informativa") in tipos  # só informa o saldo de 6
    assert ("BTHF11", "atualização") in tipos  # ativo novo: as cotas entram
    pos = b3.carteira_do_extrato(mov).posicoes.set_index("ativo")
    assert pos.at["PETR4", "quantidade"] == 6 and pos.at["BTHF11", "quantidade"] == pytest.approx(108.8)


def test_nome_do_tesouro_fica_como_no_tesouro_direto():
    assert b3._nome_tesouro("TESOURO IPCA+ 2032") == "Tesouro IPCA+ 2032"
    assert b3._nome_tesouro("TESOURO PREFIXADO 2031") == "Tesouro Prefixado 2031"
    assert b3._nome_tesouro("TESOURO SELIC 2029") == "Tesouro Selic 2029"


def test_posicao_no_formato_novo_da_b3():
    """Minha carteira → Investimentos → Posição: sem a coluna de código e com 'Preço Fechamento'/'Valor Total'."""
    df = pd.DataFrame({
        "Produto": ["BBSE3 - BB SEGURIDADE PARTICIPAÇÕES S.A.", "MXRF11 - MAXI RENDA FII", "SNAG11 - SUNO AGRO FIAGRO"],
        "Tipo": ["ON", "CI", "CI"], "Instituição": ["XP"] * 3, "Quantidade": [12, 118, 121],
        "Preço Fechamento": ["R$ 35,84", "R$ 9,70", "R$ 9,50"], "Valor Total": ["R$ 430,08", "R$ 1.144,60", "R$ 1.149,50"],
    })
    pos = b3.ler_posicao(_excel({"Posição": df}), "posicao-2026-12-08.xlsx").set_index("ativo")
    assert pos.at["BBSE3", "quantidade"] == 12 and pos.at["BBSE3", "preco_referencia"] == pytest.approx(35.84)
    assert pos.at["MXRF11", "classe"] == "FII" and pos.at["SNAG11", "classe"] == "Fiagro"
    assert pos.at["MXRF11", "valor_atualizado"] == pytest.approx(1144.60)
