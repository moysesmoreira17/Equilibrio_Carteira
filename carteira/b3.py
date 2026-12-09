"""Leitura dos extratos da Área do Investidor da B3 (Excel) para atualizar a carteira.

Arquivos aceitos (baixados em investidor.b3.com.br → Extratos):
- **Posição** (`posicao-AAAA-MM-DD-....xlsx`): uma aba por tipo (Ações, Fundos, ETF, BDR,
  Tesouro Direto...), com a quantidade e o preço de fechamento de cada ativo.
- **Movimentação** (`movimentacao-AAAA-MM-DD-....xlsx`): cada evento com data, tipo, produto,
  quantidade e valor, inclusive os proventos pagos.

A carteira (posições, preço médio e proventos exatos) sai só do extrato, em
`carteira_do_extrato`; a Posição, se vier, confere as quantidades e dá o valor de hoje da
renda fixa.
Os nomes das colunas são procurados sem acento e sem diferença de maiúsculas.
"""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from carteira import rentabilidade

TIPOS_PROVENTO = ("rendimento", "dividendo", "juros sobre capital proprio", "juros", "reembolso")
ETF_EXTERIOR = {"IVVB11", "SPXI11", "NASD11", "WRLD11", "ACWI11", "EURP11", "XINA11", "ASIA11", "BNDX11", "USTK11",
                "SPXB11", "QQQQ11", "TECK11", "IVVB11F"}
ETF_BRASIL = {"BOVA11", "BOVV11", "BOVB11", "XBOV11", "SMAL11", "DIVO11", "PIBB11", "BRAX11", "ECOO11", "FIND11",
              "MATB11", "SMAC11", "BOVX11"}
FIAGROS = {"SNAG11", "KNCA11", "RZAG11", "VGIA11", "FGAA11", "XPCA11", "BTRA11", "OIAG11", "RURA11", "CPTR11",
           "EGAF11", "GCRA11", "VCRA11", "AAZQ11", "KNCR11F", "JGPX11", "RZTR11", "NCRA11", "AGRX11", "LSAG11"}
PALAVRAS_EXTERIOR = ("S&P", "SP500", "NASDAQ", "MSCI", "USA", "EUA", "GLOBAL", "WORLD", "INTERNACIONAL")


def _norm(texto) -> str:
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", texto).strip().lower()


def _colunas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [_norm(c) for c in df.columns]
    return df


def _numero(serie: pd.Series) -> pd.Series:
    """'-', '', 'R$ 1.234,56' e números → float."""
    def um(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v)
        s = str(v).strip().replace("R$", "").strip()
        if s in ("", "-", "--"):
            return np.nan
        if "," in s:
            s = s.replace(".", "").replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return np.nan
    return serie.map(um)


def _achar(df: pd.DataFrame, *opcoes: str) -> str | None:
    for o in opcoes:
        if o in df.columns:
            return o
    return None


def _data_no_nome(nome: str | None) -> pd.Timestamp | None:
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", nome or "")
    return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}") if m else None


def _ler_excel(arquivo) -> dict[str, pd.DataFrame]:
    dados = arquivo.getvalue() if hasattr(arquivo, "getvalue") else arquivo
    if isinstance(dados, (bytes, bytearray)):
        dados = io.BytesIO(dados)
    return pd.read_excel(dados, sheet_name=None, engine="openpyxl")


class ErroExtrato(ValueError):
    """O arquivo não parece um extrato da B3."""


# ==========================================
# POSIÇÃO
# ==========================================
def _classe_da_aba(aba: str, produto: str, ticker: str, conhecidas: dict[str, str]) -> str:
    if ticker in conhecidas:
        return conhecidas[ticker]
    a, p = _norm(aba), str(produto).upper()
    if "bdr" in a:
        return "Exterior"
    if "etf" in a:
        return "Exterior" if any(k in p for k in PALAVRAS_EXTERIOR) else "Ação"
    if "fundo" in a:
        return "Fiagro" if ("AGRO" in p or "FIAGRO" in p) else "FII"
    if "aco" in a:
        return "Ação"
    return classe_provavel(ticker, produto)


def ler_posicao(arquivo, nome: str | None = None, classes_conhecidas: dict[str, str] | None = None) -> pd.DataFrame:
    """Uma linha por ativo: ativo, classe, quantidade, preco_referencia, valor_atualizado,
    valor_aplicado (Tesouro e renda fixa) e data_referencia.

    Baixado em Minha carteira → Investimentos → aba Posição → Baixar. Aceita as variações de
    cabeçalho da B3 ("Preço de Fechamento"/"Preço Fechamento", "Valor Atualizado"/"Valor
    Total") e tira o código do "Produto" quando não há a coluna "Código de Negociação"."""
    conhecidas = classes_conhecidas or {}
    linhas = []
    for aba, bruto in _ler_excel(arquivo).items():
        df = _colunas(bruto)
        qtd = _achar(df, "quantidade")
        if qtd is None:
            continue
        codigo = _achar(df, "codigo de negociacao", "codigo")
        produto = _achar(df, "produto")
        valor = _achar(df, "valor atualizado", "valor atualizado (r$)", "valor total", "valor total (r$)", "valor")
        preco = _achar(df, "preco de fechamento", "preco de fechamento (r$)", "preco fechamento",
                       "preco fechamento (r$)", "preco")
        aplicado = _achar(df, "valor aplicado")
        for _, r in df.iterrows():
            q = _numero(pd.Series([r[qtd]])).iloc[0]
            if not np.isfinite(q) or q <= 0:
                continue
            texto = str(r[produto]).strip() if produto and pd.notna(r[produto]) else ""
            if codigo and pd.notna(r[codigo]) and str(r[codigo]).strip():
                ticker = _ticker(r[codigo])
            else:
                candidato = _ticker(texto.split(" - ")[0])
                ticker = candidato if re.fullmatch(r"[A-Z]{4}\d{1,2}", candidato) else ""
            v = _numero(pd.Series([r[valor]])).iloc[0] if valor else np.nan
            if ticker:
                p = _numero(pd.Series([r[preco]])).iloc[0] if preco else np.nan
                if not np.isfinite(p) and np.isfinite(v):
                    p = v / q
                classe = conhecidas.get(ticker) or (_classe_da_aba(aba, texto, ticker, conhecidas)
                                                    if _norm(aba) not in ("", "posicao") else classe_provavel(ticker, texto))
                linhas.append({"ativo": ticker, "classe": classe, "quantidade": q, "preco_referencia": p,
                               "valor_atualizado": v, "valor_aplicado": np.nan})
            elif texto and _norm(texto) != "total" and np.isfinite(v):  # Tesouro Direto e outra renda fixa
                nome_ativo = _nome_tesouro(texto)
                linhas.append({
                    "ativo": nome_ativo, "classe": conhecidas.get(nome_ativo, "Renda Fixa"), "quantidade": q,
                    "preco_referencia": v / q, "valor_atualizado": v,
                    "valor_aplicado": _numero(pd.Series([r[aplicado]])).iloc[0] if aplicado else np.nan,
                })
    if not linhas:
        raise ErroExtrato("Não achei ativos no arquivo. É o extrato de **Posição** da Área do Investidor da B3?")
    df = pd.DataFrame(linhas).groupby(["ativo", "classe"], as_index=False).agg(
        quantidade=("quantidade", "sum"), preco_referencia=("preco_referencia", "last"),
        valor_atualizado=("valor_atualizado", "sum"), valor_aplicado=("valor_aplicado", "sum"))
    df["data_referencia"] = _data_no_nome(nome) or pd.Timestamp.today().normalize()
    return df


# ==========================================
# MOVIMENTAÇÃO
# ==========================================
def _ativo_do_produto(produto: str) -> str:
    p = str(produto).strip()
    if " - " in p:
        return p.split(" - ")[0].strip().upper()
    return p


def _tipo(movimento: str, credito: bool) -> str:
    m = _norm(movimento)
    if m.startswith("transferencia - liquidacao"):
        return "compra" if credito else "venda"
    if m in ("compra", "venda"):
        return m
    if any(m.startswith(p) for p in TIPOS_PROVENTO):
        return rentabilidade.TIPO_PROVENTO
    original = str(movimento).strip().lower()
    if not credito and original in ("atualização", "desdobro", "bonificação em ativos"):
        return "grupamento"  # baixa de cotas por evento (ex.: código antigo numa conversão)
    return original


def _ticker(codigo: str) -> str:
    """PETR4F (fracionário) → PETR4."""
    c = str(codigo).strip().upper()
    return c[:-1] if re.fullmatch(r"[A-Z]{4}\d{1,2}F", c) else c


def classe_provavel(ativo: str, produto: str = "") -> str:
    a, p = str(ativo).upper(), str(produto).upper()
    if a.lower().startswith("tesouro") or "TESOURO" in p:
        return "Renda Fixa"
    if a in ETF_EXTERIOR or ("BDR" in p) or re.fullmatch(r"[A-Z]{4}3[2-5]", a):
        return "Exterior"
    if a in FIAGROS or "FIAGRO" in p or "AGRO" in p and a.endswith("11"):
        return "Fiagro"
    if a in ETF_BRASIL:
        return "Ação"
    if a.endswith("11") and ("ETF" in p or "INDEX" in p or "ÍNDICE" in p):
        return "Exterior" if any(k in p for k in PALAVRAS_EXTERIOR) else "Ação"
    if a.endswith("11"):
        return "FII"
    if re.fullmatch(r"[A-Z]{4}\d{1,2}", a):
        return "Ação"
    return "Renda Fixa"  # CDB, LCI e outros papéis de renda fixa registrados na B3


def eh_direito(ativo: str) -> bool:
    """Direitos e recibos de subscrição (finais 12 a 15): não são posição de verdade."""
    return bool(re.fullmatch(r"[A-Z]{4}1[2-5]", str(ativo)))


def ler_movimentacao(arquivo, classes_conhecidas: dict[str, str] | None = None) -> pd.DataFrame:
    """Movimentações no formato das transações do site, com os proventos como tipo 'provento'."""
    conhecidas = classes_conhecidas or {}
    abas = _ler_excel(arquivo)
    df = None
    for bruto in abas.values():
        d = _colunas(bruto)
        if _achar(d, "movimentacao") and _achar(d, "produto") and _achar(d, "data"):
            df = d
            break
    if df is None:
        raise ErroExtrato("Não achei as colunas de movimentação. É o extrato de **Movimentação** da Área do Investidor da B3?")
    es = _achar(df, "entrada/saida", "entrada / saida", "entrada/saida (credito/debito)")
    preco = _achar(df, "preco unitario", "preco unitario (r$)")
    valor = _achar(df, "valor da operacao", "valor da operacao (r$)")
    inst = _achar(df, "instituicao")
    df = df[df["produto"].notna()].copy()
    credito = df[es].astype(str).map(_norm).str.startswith("cred") if es else pd.Series(True, index=df.index)
    datas = pd.to_datetime(df["data"], dayfirst=True, errors="coerce")
    out = pd.DataFrame({
        "data": datas,
        "ativo": df["produto"].map(_ativo_do_produto).map(_ticker),
        "vencimento": "",
        "tipo": [_tipo(m, c) for m, c in zip(df["movimentacao"], credito)],
        "quantidade": _numero(df["quantidade"]).abs().fillna(0.0) if "quantidade" in df else 0.0,
        "preco": _numero(df[preco]).fillna(0.0) if preco else 0.0,
        "custos": 0.0,
        "valor_total": _numero(df[valor]).abs().fillna(0.0) if valor else 0.0,
        "corretora": df[inst].astype(str) if inst else "",
    })
    out["classe"] = [conhecidas.get(a) or classe_provavel(a, p) for a, p in zip(out["ativo"], df["produto"])]
    out = out.dropna(subset=["data"])
    out = out[["data", "ativo", "vencimento", "classe", "tipo", "quantidade", "preco", "custos", "valor_total",
               "corretora"]].sort_values("data", kind="stable").reset_index(drop=True)
    return _marcar_atualizacoes_informativas(out)


def _nome_tesouro(ativo: str) -> str:
    """TESOURO IPCA+ 2032 → Tesouro IPCA+ 2032 (como no Tesouro Direto)."""
    if not str(ativo).upper().startswith("TESOURO"):
        return ativo
    siglas = {"IPCA", "IPCA+", "IGPM", "IGP-M", "IGPM+", "RENDA+", "SELIC"}
    return " ".join(w if w.upper() in siglas - {"SELIC"} else w.capitalize() for w in str(ativo).split())


def _marcar_atualizacoes_informativas(mov: pd.DataFrame) -> pd.DataFrame:
    """Na B3, "Atualização" quase sempre só informa o saldo que você já tem (ex.: 6 PETR4
    depois de comprar 6). Ela só traz cotas novas quando o ativo não existia na sua conta
    (ex.: BTHF11 nascendo da conversão do BCFF11). As informativas viram outro tipo, que
    não mexe na quantidade."""
    mov = mov.copy()
    mov["ativo"] = mov["ativo"].map(_nome_tesouro)
    saldo: dict[str, float] = {}
    for i, r in mov.iterrows():
        a, q, t = r["ativo"], float(r["quantidade"]), r["tipo"]
        atual = saldo.get(a, 0.0)
        if t == "atualização":
            if atual > 1e-9:
                mov.at[i, "tipo"] = "atualização informativa"
                continue
            saldo[a] = atual + q
        elif t in ("compra", "desdobro", "bonificação em ativos"):
            saldo[a] = atual + q
        elif t in ("venda", "resgate", "grupamento", "leilão de fração"):
            saldo[a] = max(0.0, atual - q)
    return mov


def para_csv(df: pd.DataFrame) -> bytes:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out.to_csv(index=False).encode("utf-8")


# ==========================================
# CARTEIRA SÓ PELO EXTRATO (site aberto)
# ==========================================
COLUNAS_POSICOES = ["ativo", "classe", "quantidade", "preco_medio", "preco_medio_ajustado", "valor_investido",
                    "proventos", "preco_referencia", "data_referencia"]


@dataclass
class CarteiraDoExtrato:
    posicoes: pd.DataFrame
    transacoes: pd.DataFrame
    proventos: pd.DataFrame  # data, ativo, valor (exatos, do extrato)
    avisos: list[str] = field(default_factory=list)


def carteira_do_extrato(movimentacao: pd.DataFrame, posicao_b3: pd.DataFrame | None = None) -> CarteiraDoExtrato:
    """Monta posições, preço médio e proventos só com o extrato de Movimentação (e, se vier,
    a Posição para conferir quantidades e preços). O preço médio considera compras, vendas e
    eventos de quantidade; bonificações entram sem custo e conversões (ex.: BCFF11 → BTHF11)
    começam do zero, então nesses casos ele fica aproximado."""
    mov = movimentacao.copy()
    avisos = []
    provs = mov[mov["tipo"] == rentabilidade.TIPO_PROVENTO]
    proventos = provs.rename(columns={"valor_total": "valor"})[["data", "ativo", "valor"]].reset_index(drop=True)
    trans = mov[mov["tipo"] != rentabilidade.TIPO_PROVENTO].reset_index(drop=True)
    # Conversões (ex.: BCFF11 → BTHF11): a B3 lança a "atualização" do código novo e o
    # "resgate" do antigo com alguns dias de diferença. O custo que sai do antigo (menos o
    # dinheiro recebido pelas frações) entra no novo. Duas passadas: a primeira descobre esse
    # custo; a segunda o aplica na data da atualização.
    ordem = trans.sort_values("data", kind="stable")

    def percorrer(entradas: dict[int, float]):
        qtd, custo, ultimo, classe, data_ref, saidas = {}, {}, {}, {}, {}, []
        for i, r in ordem.iterrows():
            ativo, q = r["ativo"], float(r["quantidade"])
            if eh_direito(ativo):
                continue
            qtd.setdefault(ativo, 0.0)
            custo.setdefault(ativo, 0.0)
            classe[ativo], data_ref[ativo] = r["classe"], r["data"]
            if r["tipo"] == "compra":
                custo[ativo] += float(r["valor_total"]) + float(r["custos"])
                qtd[ativo] += q
                if r["preco"] > 0:
                    ultimo[ativo] = float(r["preco"])
            elif r["tipo"] in ("venda", "resgate", "leilão de fração", "grupamento"):
                saiu = custo[ativo] * min(1.0, q / qtd[ativo]) if qtd[ativo] > 0 else 0.0
                custo[ativo] -= saiu
                qtd[ativo] = max(0.0, qtd[ativo] - q)
                if r["tipo"] == "resgate" and saiu > 0:
                    saidas.append((r["data"], ativo, max(0.0, saiu - float(r["valor_total"]))))
                if r["tipo"] == "venda" and r["preco"] > 0:
                    ultimo[ativo] = float(r["preco"])
            elif r["tipo"] in ("desdobro", "bonificação em ativos", "atualização"):
                qtd[ativo] += q
                custo[ativo] += entradas.get(i, 0.0)
        return qtd, custo, ultimo, classe, data_ref, saidas

    *_, saidas = percorrer({})
    entradas, usadas = {}, set()
    for i, r in ordem[ordem["tipo"] == "atualização"].iterrows():
        for k, (data, antigo, valor) in enumerate(saidas):
            if k not in usadas and antigo != r["ativo"] and valor > 0 and abs((data - r["data"]).days) <= 10:
                entradas[i] = valor
                usadas.add(k)
                break
    qtd, custo, ultimo, classe, data_ref, _ = percorrer(entradas)
    linhas = {}
    for ativo, q in qtd.items():
        if q > 1e-9:
            linhas[ativo] = {"ativo": ativo, "classe": classe[ativo], "quantidade": round(q, 6),
                             "preco_medio": custo[ativo] / q, "valor_investido": custo[ativo],
                             "preco_referencia": ultimo.get(ativo, np.nan), "data_referencia": data_ref[ativo]}
    pos = pd.DataFrame(list(linhas.values()), columns=[c for c in COLUNAS_POSICOES if c not in
                                                        ("preco_medio_ajustado", "proventos")])
    if posicao_b3 is not None and not posicao_b3.empty:
        b = posicao_b3.set_index("ativo")
        pos = pos.set_index("ativo")
        for ativo in b.index:
            q, preco = float(b.at[ativo, "quantidade"]), float(b.at[ativo, "preco_referencia"])
            aplicado = b.at[ativo, "valor_aplicado"]
            if ativo not in pos.index:
                investido = float(aplicado) if pd.notna(aplicado) and aplicado > 0 else q * preco
                pos.loc[ativo] = [b.at[ativo, "classe"], q, investido / q, investido, preco, b.at[ativo, "data_referencia"]]
                avisos.append(f"{ativo} está na Posição mas não nas movimentações: preço médio pelo valor aplicado/de hoje.")
            else:
                antes = float(pos.at[ativo, "quantidade"])
                if abs(antes - q) > 1e-6:
                    avisos.append(f"{ativo}: as movimentações somam {antes:g} cotas; a Posição da B3 diz {q:g} (vale a Posição).")
                    if antes > 0:
                        pos.at[ativo, "valor_investido"] = float(pos.at[ativo, "valor_investido"]) * q / antes
                    pos.at[ativo, "quantidade"] = q
                    pos.at[ativo, "preco_medio"] = float(pos.at[ativo, "valor_investido"]) / q
                pos.at[ativo, "preco_referencia"] = preco
                pos.at[ativo, "data_referencia"] = b.at[ativo, "data_referencia"]
        fora = [a for a in pos.index if a not in b.index]
        if fora:
            avisos.append(f"Pelas movimentações você ainda teria {', '.join(fora)}, mas não estão na Posição da B3 (removidos).")
            pos = pos.drop(index=fora)
        pos = pos.reset_index()
    pos["proventos"] = pos["ativo"].map(proventos.groupby("ativo")["valor"].sum()).fillna(0.0)
    pos["preco_medio_ajustado"] = (pos["valor_investido"] - pos["proventos"]) / pos["quantidade"]
    pos["data_referencia"] = pd.to_datetime(pos["data_referencia"])
    sem_preco = pos.loc[pos["classe"] == "Renda Fixa", "ativo"].tolist()
    if sem_preco and posicao_b3 is None:
        avisos.append("Renda fixa (Tesouro, CDB...) aparece pelo valor aplicado: suba também a Posição da B3 para ver o valor de hoje.")
    return CarteiraDoExtrato(pos[COLUNAS_POSICOES].reset_index(drop=True), trans, proventos, avisos)
