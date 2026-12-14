"""Limpeza das cotações antes de qualquer conta.

O Yahoo Finance tem erros conhecidos nos papéis da B3, e eles distorcem o risco medido:
- dias isolados com o preço errado (por exemplo XPML11 a R$ 1,07 por três dias em jan/2026,
  quando valia R$ 110), que voltam ao nível normal logo depois;
- o fechamento "ajustado" às vezes vem com um fator errado em todo o passado.

Por isso o retorno total é montado aqui, a partir do fechamento negociado e dos proventos
(reinvestidos no dia ex), em vez de usar o ajustado do Yahoo. Picos que vão e voltam em
poucos dias são descartados; saltos que ficam (quedas reais, ou erros que não dá para provar)
ficam, mas têm o peso limitado na estimação (winsorização robusta).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMIAR_PICO = 0.15  # salto diário (em log) que desperta suspeita: ~16%
TOLERANCIA_VOLTA = 0.05  # o preço volta a ~5% do nível de antes
MAX_DIAS_PICO = 5  # em até 5 pregões
LIMITE_WINSOR = 5.0  # desvios robustos (MAD) além da mediana


def _picos_de_uma_serie(v: np.ndarray) -> np.ndarray:
    """Máscara dos pregões com preço errado: saltos que voltam ao nível anterior."""
    ruim = np.zeros(len(v), dtype=bool)
    i, ref = 1, v[0]
    while i < len(v):
        if abs(np.log(v[i] / ref)) > LIMIAR_PICO:
            fim = None
            for j in range(i + 1, min(len(v), i + MAX_DIAS_PICO + 1)):
                if abs(np.log(v[j] / ref)) < TOLERANCIA_VOLTA:
                    fim = j
                    break
            if fim is not None:
                ruim[i:fim] = True
                i = fim
                continue
        ref = v[i]
        i += 1
    return ruim


def remover_picos(fechamento: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Troca por NaN os pregões com preço errado. Devolve (limpo, pregões removidos por ativo)."""
    limpo = fechamento.copy()
    removidos = {}
    for ativo in fechamento.columns:
        s = fechamento[ativo].dropna()
        s = s[s > 0]
        if len(s) < 3:
            removidos[ativo] = 0
            continue
        ruim = _picos_de_uma_serie(s.to_numpy(dtype=float))
        limpo.loc[s.index[ruim], ativo] = np.nan
        removidos[ativo] = int(ruim.sum())
    return limpo, pd.Series(removidos, dtype=int)


def indice_retorno_total(fechamento: pd.DataFrame, proventos: pd.DataFrame | None = None) -> pd.DataFrame:
    """Índice de retorno total (base 1) com proventos reinvestidos no dia ex.
    Um provento com data ex fora de um pregão vai para o pregão seguinte."""
    preco = fechamento.ffill()
    if proventos is None or proventos.empty:
        divs = pd.DataFrame(0.0, index=preco.index, columns=preco.columns)
    else:
        prov = proventos.reindex(columns=preco.columns).fillna(0.0)
        posicao = preco.index.searchsorted(prov.index)
        dentro = posicao < len(preco.index)
        prov = prov[dentro]
        prov.index = preco.index[posicao[dentro]]
        divs = prov.groupby(level=0).sum().reindex(preco.index).fillna(0.0)
    bruto = (preco + divs) / preco.shift(1)
    bruto = bruto.where(preco.shift(1).notna())
    indice = bruto.fillna(1.0).cumprod()
    return indice.where(preco.notna())


def winsorizar(retornos: np.ndarray, limite: float = LIMITE_WINSOR) -> tuple[np.ndarray, int]:
    """Limita cada coluna a mediana ± `limite` desvios robustos (1,4826 × MAD).
    Devolve (retornos limitados, quantos valores foram cortados)."""
    x = np.asarray(retornos, dtype=float)
    med = np.nanmedian(x, axis=0)
    mad = np.nanmedian(np.abs(x - med), axis=0) * 1.4826
    mad = np.where(mad > 0, mad, np.nanstd(x, axis=0))
    baixo, alto = med - limite * mad, med + limite * mad
    cortado = np.clip(x, baixo, alto)
    return cortado, int(np.sum((x < baixo) | (x > alto)))


def conferir_com_compras(fechamento: pd.DataFrame, transacoes: pd.DataFrame, desdobros: pd.DataFrame | None = None,
                         desde: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compara o preço que você pagou em cada compra com o fechamento do Yahoo no mesmo dia.
    O Yahoo corrige o passado pelos desdobros e bonificações seguintes, então o preço pago é
    corrigido pelo mesmo fator antes da comparação. Diferenças grandes e repetidas indicam
    cotação errada naquele período."""
    compras = transacoes[(transacoes["tipo"] == "compra") & transacoes["ativo"].isin(fechamento.columns)]
    if desde is not None:
        compras = compras[compras["data"] >= desde]
    linhas = []
    for ativo, grupo in compras.groupby("ativo"):
        serie = fechamento[ativo].dropna()
        if serie.empty:
            continue
        posicao = serie.index.searchsorted(grupo["data"].to_numpy())
        validas = posicao < len(serie)
        fech = serie.to_numpy()[posicao[validas]]
        pago = grupo["preco"].to_numpy()[validas].astype(float)
        if desdobros is not None and ativo in desdobros.columns:
            eventos = desdobros[ativo]
            eventos = eventos[eventos > 0]
            for data, fator in eventos.items():
                pago = np.where(grupo["data"].to_numpy()[validas] < np.datetime64(data), pago / fator, pago)
        ok = (pago > 0) & (fech > 0)
        if not ok.any():
            continue
        desvio = np.abs(pago[ok] / fech[ok] - 1)
        linhas.append({"ativo": ativo, "compras": int(ok.sum()), "desvio_mediano": float(np.median(desvio)),
                       "desvio_maximo": float(desvio.max()), "compras_fora": int((desvio > 0.10).sum())})
    return pd.DataFrame(linhas).set_index("ativo") if linhas else pd.DataFrame(
        columns=["compras", "desvio_mediano", "desvio_maximo", "compras_fora"])


def preparar(fechamento: pd.DataFrame, proventos: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """(índice de retorno total, fechamento sem os pregões errados, pregões removidos por ativo)."""
    limpo, removidos = remover_picos(fechamento)
    return indice_retorno_total(limpo, proventos), limpo, removidos


def corrigir_desdobros_esquecidos(fechamento: pd.DataFrame, proventos: pd.DataFrame | None,
                                  desdobros: pd.DataFrame | None, eventos: pd.DataFrame,
                                  folga: float = 1.25) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, list[str]]:
    """O Yahoo às vezes guarda o preço de um ativo sem corrigir um desdobro (ex.: XPSF11 em 2022):
    o fechamento cai 10 vezes de um dia para o outro. Com os desdobros do extrato da B3
    (`eventos`: ativo, data, razão), procura essa queda perto da data e, se ela bater com a
    razão, divide os preços e proventos anteriores por ela e registra o desdobro. Devolve
    (fechamento, proventos, desdobros, ativos corrigidos)."""
    fech = fechamento.copy()
    prov = proventos.copy() if proventos is not None else None
    desd = desdobros.copy() if desdobros is not None else None
    corrigidos = []
    for _, ev in eventos.iterrows():
        a, data, razao = ev["ativo"], pd.Timestamp(ev["data"]), float(ev["razao"])
        if a not in fech.columns or abs(np.log(razao)) < np.log(1.2):
            continue
        serie = fech[a].dropna()
        perto = serie[(serie.index >= data - pd.Timedelta(days=15)) & (serie.index <= data + pd.Timedelta(days=7))]
        if len(perto) < 2:
            continue
        antes = serie.shift(1).reindex(perto.index)
        salto = np.log(antes / perto).dropna()
        if salto.empty:
            continue
        dia = (salto - np.log(razao)).abs().idxmin()
        if abs(salto[dia] - np.log(razao)) > np.log(folga):
            continue  # o preço já estava corrigido
        fech.loc[fech.index < dia, a] = fech.loc[fech.index < dia, a] / razao
        if prov is not None and a in prov.columns:
            prov.loc[prov.index < dia, a] = prov.loc[prov.index < dia, a] / razao
        if desd is not None:
            if a not in desd.columns:
                desd[a] = 0.0
            if dia not in desd.index:
                desd.loc[dia] = 0.0
                desd = desd.sort_index()
            desd.loc[dia, a] = razao
        corrigidos.append(a)
    return fech, prov, desd, corrigidos
