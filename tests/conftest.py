import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def precos_sinteticos(ativos, dias=1500, semente=11, curtos=()) -> pd.DataFrame:
    """Cotações diárias plausíveis (fator comum + ruído), sem internet."""
    rng = np.random.default_rng(semente)
    datas = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=dias)
    comum = rng.normal(0, 0.008, dias)
    colunas = {}
    for i, a in enumerate(ativos):
        r = 0.0002 + 0.00005 * (i % 5) + 0.6 * comum + rng.normal(0, 0.012 + 0.001 * (i % 7), dias)
        serie = pd.Series(20 * np.exp(np.cumsum(r)), index=datas)
        if a in curtos:
            serie.iloc[: dias - 300] = np.nan
        colunas[a] = serie
    return pd.DataFrame(colunas)
