# Análise de Dados — Gestão Hospitalar

Pipeline analítico completo (limpeza → estatística descritiva → testes de
hipótese → modelos preditivos) sobre o dataset sintético
[Hospital Management System](https://www.kaggle.com/datasets/mshamoonbutt/hospital-management-system)
(Kaggle, licença MIT), mais um painel executivo em Streamlit que resume os
achados em linguagem simples.

> ⚠️ **Este é um dataset sintético/gerado para fins didáticos, não uma
> exportação de um hospital real.** Nenhum número deste projeto deve embasar
> decisão operacional real. Ver a última seção do notebook e a aba "Sobre os
> dados" do painel para as limitações completas.

## Estrutura

```
data/
  raw/            arquivos originais baixados do Kaggle (SQL, Excel, ERD, readme)
  csv/            14 tabelas extraídas do dump SQL, uma por CSV
notebook/
  hospital_analysis.ipynb   notebook completo, já executado (17 seções)
dashboard/
  app.py          painel executivo Streamlit (linguagem simples, 4 abas)
scripts/
  parse_sql_to_csv.py    parseia o dump SQL -> data/csv/*.csv
  build_notebook.py      gera notebook/hospital_analysis.ipynb a partir de templates Python
  screenshot_dashboard.py utilitário (Playwright) para conferir o painel visualmente
```

## Setup

```bash
python -m venv venv
venv/Scripts/activate        # Windows
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn \
            openpyxl jupyter nbconvert notebook ipykernel streamlit plotly
python -m ipykernel install --user --name hospital-venv --display-name "Python (hospital-venv)"
```

Os dados já vêm parseados em `data/csv/`. Para regenerar a partir do dump SQL:

```bash
python scripts/parse_sql_to_csv.py
```

## Reproduzir o notebook

O notebook é gerado programaticamente (mais fácil de manter/corrigir que editar
JSON de `.ipynb` na mão) e depois executado de verdade via `nbconvert`:

```bash
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=hospital-venv \
  --ExecutePreprocessor.timeout=600 \
  notebook/hospital_analysis.ipynb
```

## Rodar o painel

```bash
streamlit run dashboard/app.py
```

## O que o notebook cobre

Limpeza com data de referência fixa (derivada do próprio dataset, nunca
`hoje()`), KPIs por setor, estatística univariada + outliers (IQR), tabelas de
frequência, correlação bivariada com testes de significância (Pearson/Spearman,
correlation ratio + ANOVA, Cramér's V + qui-quadrado), análise temporal com
teste de tendência, Information Value com checagem de construto do alvo
binário, regressão logística (com checagem multi-seed de AUC), regressão
linear com diagnóstico de resíduos, séries temporais (médias móveis + ARIMA),
VIF, regressão multinomial, regressão ordinal, Random Forest para comparação
direta e correção de múltiplas comparações (FDR/Benjamini-Hochberg) sobre
todos os p-valores gerados no pipeline.
