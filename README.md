# 📒 Carteira em Equilíbrio

**No ar:** https://carteira-equilibrio.streamlit.app

Suba o extrato da **Área do Investidor da B3** e veja a sua carteira de um jeito diferente:

1. **Sua carteira hoje**: patrimônio, preço médio, resultado de cada ativo; **quanto ela rendeu
   de verdade** (taxa interna de retorno de todas as compras, vendas e proventos) contra os
   mesmos aportes no CDI, no Ibovespa e no IFIX; **renda passiva** (proventos por mês,
   dividend yield).
2. **Como seria a carteira ideal**: você define a % que quer em cada classe (Ações, FIIs,
   Fiagro, Renda Fixa, Exterior), inclusive as que ainda não tem, e os ativos novos que quer
   começar a comprar (ex.: IVVB11 para Exterior). Dentro de cada classe, o site escolhe a
   divisão que diminui o risco (paridade de risco, menor risco ou retorno ÷ risco).
3. **Onde aportar este mês**: quantas cotas comprar com o valor do aporte, sem vender nada.

## Como usar

1. Entre em investidor.b3.com.br com o seu CPF.
2. **Movimentação (obrigatória):** menu da esquerda **Extratos → Movimentação** → **Filtrar**
   desde a sua primeira compra até hoje → **Baixar** (Excel).
3. **Posição (opcional):** menu da esquerda **Minha carteira → Investimentos** → aba
   **Posição** → **Baixar** (Excel). Mostra o Tesouro e outra renda fixa pelo valor de hoje e
   confere as quantidades.
4. Abra o site, suba os arquivos e preencha **🎯 Suas metas**.

## E se, nas recompras, você tivesse seguido o site?

Depois do plano de aporte, o site compara a sua carteira com uma cópia dela em que só muda o
dinheiro das **recompras**: comprar um ativo novo fica igual (é decisão sua); recomprar um ativo
que você já tinha vira a compra que o site recomendaria naquele dia, calculada só com o que se
sabia até ali. Vendas, conversões, desdobros e proventos seguem os seus, na proporção. Mostra o
gráfico, TIR, risco, maior queda e a lista de cada recompra × o que o site compraria. Fica de
fora o Tesouro.

Se o Yahoo guardar o preço de um ativo sem corrigir um desdobro, o site corrige com os
desdobros do seu extrato.

## Metas no link e plano em Excel

- Ao confirmar as metas, elas vão para o endereço da página (ex.:
  `?acao=30&fii=34.17&fiagro=5.83&rf=20&exterior=10&novos_exterior=IVVB11`). Salve nos
  favoritos: na próxima visita, é só subir a planilha.
- **📥 Baixar meu plano (Excel)**: resumo, carteira, rentabilidade, renda passiva, metas por
  classe, carteira ideal e plano de aporte, com números (não texto) para mexer à vontade.

## Privacidade

Nada é gravado. A planilha fica só na sessão daquela aba do navegador (`st.session_state`):
outra pessoa usando o site ao mesmo tempo não vê, e ao fechar a aba (ou apertar F5) tudo
some. Ao subir uma planilha nova, tudo o que dependia da anterior é apagado
(`carteira/sessao.py`). O cache compartilhado entre visitantes guarda só dados públicos:
cotações (Yahoo), CDI (Banco Central), Ibovespa e IFIX.

## Como a carteira é montada

- `carteira/b3.py` lê a Movimentação e a Posição. Compras e vendas vêm de "Transferência -
  Liquidação"; "Atualização" só soma cotas quando o ativo é novo na conta (nos outros casos
  a B3 só informa o saldo); em conversões (ex.: BCFF11 → BTHF11) o custo passa para o código
  novo. Bonificações entram sem custo, então o preço médio fica aproximado nesses casos.
- O tipo de cada ativo é adivinhado pelo código (final 11 = FII, listas de Fiagros e ETFs) e
  pode ser corrigido na página.
- Cotações com erro do Yahoo são limpas antes de qualquer conta (`carteira/limpeza.py`).

## Rodar no seu computador

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Testes: `pip install -r requirements-dev.txt && pytest`.

⚠️ Ferramenta de estudo. Os números saem de dados passados e de um modelo; não garantem
resultados futuros e não são recomendação de investimento.
