"""Carteira ideal pelo maior retorno por unidade de risco, e plano de aporte sem vendas.

Critério: retorno esperado ÷ volatilidade (sem descontar o CDI). Com o CDI acima do retorno
esperado de qualquer combinação, o Sharpe clássico (retorno − CDI) ÷ risco fica negativo e
passa a premiar a carteira mais arriscada (dividir um número negativo por um risco maior o
aproxima de zero). Retorno ÷ risco não tem esse defeito; o CDI aparece só como referência.

Escolhas para não otimizar ruído:
- Retornos semanais em log, só das janelas em que todos os ativos têm cotação, a partir do
  retorno total montado em `limpeza` (picos de cotação errada já removidos).
- Winsorização robusta: semanas extremas (além de 5 desvios robustos) contam no limite, para
  um único salto (real ou erro do Yahoo) não decidir a carteira.
- Retorno esperado com encolhimento de Bayes-Stein (Jorion): as médias históricas são
  puxadas para a média da carteira, tanto mais quanto mais ruidosas elas forem.
- Covariância com encolhimento de Ledoit-Wolf, que estabiliza a matriz com poucos dados.
- Teto por ativo, para nenhum ativo dominar a carteira.
- Validação walk-forward: a regra é reestimada só com o passado e comparada, fora da
  amostra, com pesos iguais e com a variância mínima.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from carteira import config, limpeza

S = config.SEMANAS_POR_ANO


def retornos_semanais(precos: pd.DataFrame) -> pd.DataFrame:
    semanal = precos.resample("W-FRI").last()
    return np.log(semanal).diff().iloc[1:]


def ativos_com_historico(retornos: pd.DataFrame, min_semanas: int = config.MIN_SEMANAS_ATIVO) -> list[str]:
    return [c for c in retornos.columns if retornos[c].notna().sum() >= min_semanas]


def covariancia_ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit e Wolf (2004): mistura a covariância amostral com um alvo escalar
    (variância média na diagonal). Devolve (matriz, intensidade do encolhimento)."""
    t, n = x.shape
    xc = x - x.mean(axis=0)
    amostral = xc.T @ xc / t
    m = np.trace(amostral) / n
    alvo = m * np.eye(n)
    d2 = np.sum((amostral - alvo) ** 2) / n
    b_barra2 = sum(np.sum((np.outer(linha, linha) - amostral) ** 2) for linha in xc) / n / t**2
    intensidade = 0.0 if d2 <= 0 else min(1.0, min(b_barra2, d2) / d2)
    return intensidade * alvo + (1 - intensidade) * amostral, float(intensidade)


def medias_bayes_stein(x: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, float]:
    """Jorion (1986): encolhe as médias para a média da carteira de variância mínima."""
    t, n = x.shape
    media = x.mean(axis=0)
    inv = np.linalg.pinv(cov)
    um = np.ones(n)
    media_alvo = float(um @ inv @ media / (um @ inv @ um))
    desvio = media - media_alvo
    denominador = t * float(desvio @ inv @ desvio)
    intensidade = 1.0 if denominador <= 0 else min(1.0, (n + 2) / ((n + 2) + denominador))
    return (1 - intensidade) * media + intensidade * media_alvo, float(intensidade)


@dataclass
class Estimativa:
    ativos: list[str]
    retorno: np.ndarray  # retorno esperado anual (log)
    cov: np.ndarray  # covariância anual
    semanas: int
    inicio: pd.Timestamp
    fim: pd.Timestamp
    encolhimento_media: float
    encolhimento_cov: float
    semanas_limitadas: int = 0  # valores cortados pela winsorização
    semanais: np.ndarray | None = None  # os retornos semanais da janela, já limitados (para estimar classe por classe)


def estimar(retornos: pd.DataFrame, ativos: list[str], anos: float) -> Estimativa:
    janela = retornos[ativos].dropna()
    janela = janela.iloc[-int(round(anos * S)):]
    x, cortes = limpeza.winsorizar(janela.to_numpy(dtype=float))
    cov, ic = covariancia_ledoit_wolf(x)
    media, im = medias_bayes_stein(x, cov)
    return Estimativa(list(ativos), media * S, cov * S, len(janela), janela.index[0], janela.index[-1], im, ic, cortes, x)


def _desempenho(w: np.ndarray, e: Estimativa, livre_risco: float) -> tuple[float, float, float]:
    ret = float(w @ e.retorno)
    vol = float(np.sqrt(max(w @ e.cov @ w, 1e-18)))
    return ret, vol, (ret - livre_risco) / vol


def _resolver(objetivo, n: int, teto: float, restricoes=()) -> np.ndarray:
    teto = max(teto, 1.0 / n + 1e-9)  # com poucos ativos o teto precisa caber em 100%
    limites = [(0.0, teto)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *restricoes]
    melhor = None
    for inicio in (np.full(n, 1.0 / n), np.linspace(1.5, 0.5, n) / np.linspace(1.5, 0.5, n).sum()):
        r = minimize(objetivo, np.clip(inicio, 0, teto), method="SLSQP", bounds=limites, constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-12})
        if r.success and (melhor is None or r.fun < melhor.fun):
            melhor = r
    if melhor is None:
        raise ValueError("O otimizador não convergiu.")
    w = np.clip(melhor.x, 0, None)
    return w / w.sum()


def maximo_sharpe(e: Estimativa, livre_risco: float, teto: float) -> np.ndarray:
    return _resolver(lambda w: -_desempenho(w, e, livre_risco)[2], len(e.ativos), teto)


def carteira_ideal(e: Estimativa, teto: float) -> np.ndarray:
    """Maior retorno esperado por unidade de risco (retorno ÷ volatilidade), com teto por ativo."""
    return maximo_sharpe(e, 0.0, teto)


def minima_variancia(e: Estimativa, teto: float) -> np.ndarray:
    return _resolver(lambda w: float(w @ e.cov @ w), len(e.ativos), teto)


PARIDADE, MENOR_RISCO_CLASSE, RETORNO_RISCO = "paridade", "menor_risco", "retorno_risco"
CRITERIOS = {
    PARIDADE: "Paridade de risco: cada ativo pesa o mesmo no risco da classe (ninguém fica de fora)",
    MENOR_RISCO_CLASSE: "Menor risco possível (alguns ativos podem ficar com 0%)",
    RETORNO_RISCO: "Maior retorno ÷ risco (depende das estimativas de retorno, as mais frágeis)",
}


def paridade_de_risco(cov: np.ndarray) -> np.ndarray:
    """Pesos em que cada ativo contribui igual para o risco total (Maillard, Roncalli e
    Teïletche, 2010), pela formulação convexa: min ½ y'Σy − (1/n) Σ ln y, depois normaliza."""
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    y0 = 1.0 / np.sqrt(np.diag(cov))
    r = minimize(lambda y: 0.5 * y @ cov @ y - np.sum(np.log(y)) / n, y0,
                 jac=lambda y: cov @ y - 1.0 / (n * y), method="L-BFGS-B", bounds=[(1e-12, None)] * n)
    y = np.clip(r.x, 1e-12, None)
    return y / y.sum()


def pesos_com_classes(e: Estimativa, grupos: list[str], alvo_grupo: dict[str, float], teto: float,
                      criterio: str) -> np.ndarray:
    """Pesos dos ativos do modelo (somam 1) com a soma de cada classe fixada em `alvo_grupo`
    (frações que somam 1). `teto` é o máximo por ativo na mesma escala; numa classe com poucos
    ativos ele sobe o necessário para a meta caber."""
    grupos = np.asarray(grupos)
    n = len(e.ativos)
    alvo = {k: float(v) for k, v in alvo_grupo.items() if (grupos == k).any()}
    if criterio == PARIDADE:
        # O risco de cada classe é estimado só com os ativos dela (o encolhimento de Ledoit-Wolf
        # puxa para a variância média da própria classe). Com todos juntos, a variância dos FIIs
        # seria puxada para a das ações e os pesos deles ficariam artificialmente parecidos.
        w = np.zeros(n)
        for k, a in alvo.items():
            idx = np.where(grupos == k)[0]
            cov = covariancia_ledoit_wolf(e.semanais[:, idx])[0] if e.semanais is not None else e.cov[np.ix_(idx, idx)]
            w[idx] = paridade_de_risco(cov) * a
        return w / w.sum()
    limites = []
    for k in grupos:
        limites.append((0.0, max(teto, alvo.get(k, 0.0) / (grupos == k).sum() + 1e-9)))
    cons = [{"type": "eq", "fun": (lambda w, idx=np.where(grupos == k)[0], a=a: w[idx].sum() - a)}
            for k, a in alvo.items()]
    inicio = np.zeros(n)
    for k, a in alvo.items():
        idx = np.where(grupos == k)[0]
        inicio[idx] = a / len(idx)
    if criterio == MENOR_RISCO_CLASSE:
        objetivo = lambda w: float(w @ e.cov @ w)
    elif criterio == RETORNO_RISCO:
        objetivo = lambda w: -float(w @ e.retorno) / float(np.sqrt(max(w @ e.cov @ w, 1e-18)))
    else:
        raise ValueError(f"Critério desconhecido: {criterio}")
    r = minimize(objetivo, inicio, method="SLSQP", bounds=limites, constraints=cons,
                 options={"maxiter": 1000, "ftol": 1e-14})
    if not r.success:
        raise ValueError("O otimizador não convergiu com essas metas.")
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def pesos_de_hoje_nas_metas(valores: pd.Series, grupos: list[str], alvo_grupo: dict[str, float]) -> np.ndarray:
    """Referência: cada classe na meta, mantendo dentro dela as proporções de hoje."""
    grupos = np.asarray(grupos)
    v = valores.to_numpy(dtype=float)
    w = np.zeros(len(v))
    for k, a in alvo_grupo.items():
        idx = np.where(grupos == k)[0]
        if len(idx):
            w[idx] = (v[idx] / v[idx].sum() if v[idx].sum() > 0 else 1 / len(idx)) * a
    return w / w.sum()


def pesos_iguais_nas_metas(grupos: list[str], alvo_grupo: dict[str, float]) -> np.ndarray:
    grupos = np.asarray(grupos)
    w = np.zeros(len(grupos))
    for k, a in alvo_grupo.items():
        idx = np.where(grupos == k)[0]
        if len(idx):
            w[idx] = a / len(idx)
    return w / w.sum()


@dataclass
class Metas:
    """Como as metas por classe viram metas por ativo."""
    ideal_fixo: pd.Series  # % ideal (do patrimônio) de quem não entra no modelo e das classes sem ativo
    fatia_modelo: dict[str, float]  # % do patrimônio de cada classe que fica para os ativos do modelo
    linhas_novas: dict[str, str]  # linha sem ativo ("Exterior (a definir)") → classe


def distribuir_metas(carteira: pd.DataFrame, metas: pd.Series, dentro: list[str]) -> Metas:
    """Metas por classe (fração do patrimônio) → meta de cada ativo.
    - Classe da carteira sem meta: mantém o peso de hoje.
    - Ativos sem dados para o modelo (Tesouro, histórico curto) mantêm a fatia que têm hoje
      dentro da classe; o resto da meta da classe fica para os ativos do modelo.
    - Classe com meta e sem nenhum ativo vira uma linha "(a definir)"."""
    c = carteira.set_index("ativo")
    total = float(c["valor_atual"].sum())
    peso = c["valor_atual"] / total
    metas = metas[metas.index.notna()].astype(float).clip(lower=0)
    sem_meta = [k for k in c["classe"].unique() if k not in metas.index]
    livre = 1.0 - float(peso[c["classe"].isin(sem_meta)].sum())
    metas = metas / metas.sum() * livre if metas.sum() > 0 else metas
    ideal_fixo, fatia, novas = {}, {}, {}
    for k in sem_meta:
        for a in c.index[c["classe"] == k]:
            ideal_fixo[a] = float(peso[a])
    for k, m in metas.items():
        ativos = list(c.index[c["classe"] == k])
        if not ativos:
            if m > 0:
                nome = f"{k} (a definir)"
                ideal_fixo[nome] = float(m)
                novas[nome] = k
            continue
        v_classe = float(c.loc[ativos, "valor_atual"].sum())
        modelados = [a for a in ativos if a in dentro]
        for a in ativos:
            if a not in modelados:
                ideal_fixo[a] = float(m) * (float(c.at[a, "valor_atual"]) / v_classe if v_classe > 0 else 1 / len(ativos))
        if modelados:
            parte = float(c.loc[modelados, "valor_atual"].sum()) / v_classe if v_classe > 0 else 1.0
            fatia[k] = float(m) * parte
    return Metas(pd.Series(ideal_fixo, dtype=float), fatia, novas)


def fronteira(e: Estimativa, teto: float, pontos: int = 25) -> pd.DataFrame:
    """Menor volatilidade para cada retorno-alvo entre a variância mínima e o máximo possível."""
    w_min = minima_variancia(e, teto)
    r_min = float(w_min @ e.retorno)
    w_max = _resolver(lambda w: -float(w @ e.retorno), len(e.ativos), teto)
    r_max = float(w_max @ e.retorno)
    linhas = []
    for alvo in np.linspace(r_min, r_max, pontos):
        try:
            w = _resolver(lambda w: float(w @ e.cov @ w), len(e.ativos), teto,
                          [{"type": "eq", "fun": lambda w, a=alvo: float(w @ e.retorno) - a}])
        except ValueError:
            continue
        linhas.append({"retorno": float(w @ e.retorno), "volatilidade": float(np.sqrt(w @ e.cov @ w))})
    return pd.DataFrame(linhas)


def desempenho(w: np.ndarray, e: Estimativa, livre_risco: float = 0.0) -> dict[str, float]:
    """Retorno esperado, volatilidade, retorno ÷ risco e Sharpe contra `livre_risco` (o CDI)."""
    ret, vol, sharpe = _desempenho(w, e, livre_risco)
    return {"retorno": ret, "volatilidade": vol, "retorno_por_risco": ret / vol, "sharpe": sharpe}


def plano_aporte(valores: pd.Series, alvo: pd.Series, precos: pd.Series, aporte: float,
                 passos: pd.Series | None = None) -> tuple[pd.DataFrame, float]:
    """Distribui o aporte só com compras (nada é vendido):

    1. Cada ativo abaixo do peso-alvo recebe uma parte proporcional à sua falta (se o aporte
       cobre todas as faltas, o resto vai pelos pesos-alvo), em múltiplos de `passos`
       (1 cota na bolsa, 0,01 título no Tesouro).
    2. Prioridade: o ativo mais longe da meta (maior falta em R$) completa a cota dele com as
       sobras dos outros.
    3. Se nem assim cabe uma cota dele, a parte dele fica guardada para o próximo aporte e não
       vai para os outros.
    4. O resto compra um passo por vez do ativo que mais falta e que ainda cabe.

    Linha sem preço (uma classe ainda sem ativo) recebe o valor em reais. Devolve (plano, sobra
    em R$; a sobra inclui o que ficou guardado)."""
    ativos = alvo.index
    alvo = alvo / alvo.sum()
    valores = valores.reindex(ativos).fillna(0.0)
    total = valores.sum() + aporte
    falta = (alvo * total - valores).clip(lower=0.0)
    if falta.sum() >= aporte:
        desejado = aporte * falta / falta.sum() if falta.sum() > 0 else falta
    else:
        desejado = falta + (aporte - falta.sum()) * alvo
    precos = precos.reindex(ativos).astype(float)
    passos = (passos.reindex(ativos) if passos is not None else pd.Series(1.0, index=ativos)).fillna(1.0)
    sem_preco = precos.isna() | (precos <= 0)
    lote = (precos * passos).where(~sem_preco, np.nan)
    n_lotes = np.floor(desejado / lote + 1e-9).where(~sem_preco, 0.0)
    em_reais = (np.floor(desejado * 100) / 100).where(sem_preco, 0.0)
    gasto = (n_lotes * lote).fillna(0.0) + em_reais
    sobra = aporte - float(gasto.sum())

    # 2 e 3: o mais longe da meta passa na frente; se não couber, a parte dele fica guardada
    guardado, prioridade = 0.0, None
    candidatos = falta[(~sem_preco) & (falta > 1e-9)]
    if not candidatos.empty:
        prioridade = candidatos.idxmax()
        if desejado[prioridade] - gasto[prioridade] > 1e-9 and lote[prioridade] <= sobra + 1e-9:
            n_lotes[prioridade] += 1
            gasto[prioridade] += float(lote[prioridade])
            sobra -= float(lote[prioridade])
        guardado = max(float(desejado[prioridade] - gasto[prioridade]), 0.0)

    # 4: o resto, um passo por vez, do que mais falta e ainda cabe
    while True:
        livre = sobra - guardado
        faltando = (desejado - gasto)[(~sem_preco) & (lote <= livre + 1e-9)]
        faltando = faltando[(faltando > 1e-9) & (faltando.index != prioridade)]
        if faltando.empty:
            break
        ativo = faltando.idxmax()
        n_lotes[ativo] += 1
        gasto[ativo] += float(lote[ativo])
        sobra -= float(lote[ativo])
    cotas = (n_lotes * passos).where(~sem_preco, np.nan)
    plano = pd.DataFrame({
        "peso_atual": valores / valores.sum() if valores.sum() > 0 else 0.0,
        "peso_alvo": alvo,
        "comprar_rs": gasto,
        "cotas": cotas,
        "preco": precos,
        "sem_preco": sem_preco,
    })
    plano["peso_depois"] = (valores + plano["comprar_rs"]) / (valores.sum() + plano["comprar_rs"].sum())
    plano.attrs["guardado"] = {prioridade: guardado} if guardado > 0.005 else {}
    return plano.sort_values("comprar_rs", ascending=False), float(sobra)


def alocacao_ideal(carteira: pd.DataFrame, ideal: pd.Series, linhas_novas: dict[str, str] | None = None,
                   dentro: list[str] | None = None) -> pd.DataFrame:
    """Todas as linhas (ativos da carteira e classes ainda sem ativo), com o % de hoje e o %
    ideal do patrimônio inteiro."""
    c = carteira.set_index("ativo")
    linhas_novas = linhas_novas or {}
    indice = list(c.index) + [n for n in linhas_novas if n not in c.index]
    classe = pd.concat([c["classe"], pd.Series(linhas_novas, dtype=object)]).reindex(indice)
    valor = c["valor_atual"].reindex(indice).fillna(0.0)
    total = float(valor.sum())
    df = pd.DataFrame({
        "classe": classe,
        "valor_atual": valor,
        "peso_atual": valor / total,
        "peso_ideal": ideal.reindex(indice).fillna(0.0),
        "no_modelo": [a in (dentro or []) for a in indice],
        "sem_ativo": [a in linhas_novas for a in indice],
    })
    df["peso_ideal"] = df["peso_ideal"] / df["peso_ideal"].sum()
    df["diferenca_pp"] = df["peso_ideal"] - df["peso_atual"]
    df["valor_ideal"] = df["peso_ideal"] * total
    df["diferenca_rs"] = df["valor_ideal"] - df["valor_atual"]
    return df.sort_values("diferenca_pp", ascending=False)


IDEAL, MENOR_RISCO, IGUAIS = "Carteira ideal", "Menor risco", "Pesos iguais"


@dataclass
class ResultadoWalkForward:
    curvas: pd.DataFrame  # valor de R$ 1 em cada regra, fora da amostra
    metricas: pd.DataFrame


def walk_forward(retornos: pd.DataFrame, ativos: list[str], anos: float, teto: float, livre_risco: float,
                 a_cada: int = 4, regras: dict | None = None) -> ResultadoWalkForward:
    """A cada `a_cada` semanas, reestima com a janela de `anos` anos anterior e segura os
    pesos até a próxima revisão. Compara a carteira ideal (retorno ÷ risco), a de menor risco
    e pesos iguais."""
    dados = retornos[ativos].dropna()
    janela = int(round(anos * S))
    if len(dados) < janela + 26:
        raise ValueError(f"Histórico curto: são precisos {janela + 26} semanas em comum, há {len(dados)}.")
    r = np.expm1(dados.to_numpy(dtype=float))  # retornos simples para compor a carteira
    if regras is None:  # sem metas por classe: as três regras livres
        n_ = len(ativos)
        regras = {IDEAL: lambda e: carteira_ideal(e, teto), MENOR_RISCO: lambda e: minima_variancia(e, teto),
                  IGUAIS: lambda e: np.full(n_, 1.0 / n_)}
    saidas = {k: [] for k in regras}
    datas = []
    n = len(ativos)
    pesos = {k: np.full(n, 1.0 / n) for k in regras}
    for i in range(janela, len(dados)):
        if (i - janela) % a_cada == 0:
            e = estimar(dados.iloc[i - janela:i], ativos, anos)
            for k, regra in regras.items():
                pesos[k] = regra(e)
        for k in regras:
            saidas[k].append(float(pesos[k] @ r[i]))
            # os pesos andam com os preços até a próxima revisão
            w = pesos[k] * (1 + r[i])
            pesos[k] = w / w.sum()
        datas.append(dados.index[i])
    rets = pd.DataFrame(saidas, index=pd.DatetimeIndex(datas))
    curvas = (1 + rets).cumprod()
    linhas = {}
    for k in regras:
        x = rets[k]
        anos_oos = len(x) / S
        ret_anual = float(curvas[k].iloc[-1] ** (1 / anos_oos) - 1)
        vol = float(x.std(ddof=1) * np.sqrt(S))
        dd = float((curvas[k] / curvas[k].cummax() - 1).min())
        linhas[k] = {"retorno_anual": ret_anual, "volatilidade": vol,
                     "retorno_por_risco": ret_anual / vol if vol > 0 else np.nan,
                     "sharpe": (ret_anual - livre_risco) / vol if vol > 0 else np.nan, "drawdown_max": dd}
    return ResultadoWalkForward(curvas, pd.DataFrame(linhas).T)
