# Classificação Multirrótulo de Avaliações de Fintechs Brasileiras

Projeto desenvolvido para a disciplina de **Processamento de Linguagem Natural (PLN)** da **Pontifícia Universidade Católica de Minas Gerais (PUC Minas)**.

Este repositório reúne os dados brutos, a base anotada e o notebook completo que executa todo o pipeline experimental: análise exploratória (EDA), vetorização TF-IDF, treinamento de modelos clássicos, fine-tuning do BERTimbau Base, ajuste de limiares na validação, avaliação com Bootstrap (IC 95% e Bootstrap Pareado) e análise por classe, aplicados a avaliações públicas da Google Play Store de duas fintechs brasileiras (**Banco Inter** e **Nubank**).

## Entregáveis da Disciplina

| Item | Arquivo / Link Direto |
| :--- | :--- |
| **1. Notebook Python (Pipeline Completo)** | [`notebooks/pipeline_completo_multirrotulo.ipynb`](notebooks/pipeline_completo_multirrotulo.ipynb) |
| **2. Slides de Apresentação** | [`apresentacao/apresentacao_final_slides.pdf`](apresentacao/apresentacao_final_slides.pdf) / [`apresentacao/apresentacao_final.pptx`](apresentacao/apresentacao_final.pptx) |
| **3. Vídeo-Apresentação (.mp4)** | [`apresentacao_final_video.mp4` (GitHub Release v1.0)](https://github.com/gustavocosta2/puc-nlp-fintech-reviews/releases/download/v1.0/apresentacao_final_video.mp4) |
| **4. Paper com Resultados (Padrão SBC)** | [`artigo/main.pdf`](artigo/main.pdf) |

---

## Sumário

1. [Contexto e Formulação do Problema](#contexto-e-formulação-do-problema)
2. [Estrutura do Repositório](#estrutura-do-repositório)
3. [Corpus e Taxonomia Multirrótulo](#corpus-e-taxonomia-multirrótulo)
4. [Protocolo Experimental e Modelos](#protocolo-experimental-e-modelos)
5. [Resultados Consolidados (Teste N = 200)](#resultados-consolidados-teste-n--200)
6. [Como Reproduzir](#como-reproduzir)

---

## Contexto e Formulação do Problema

Bancos digitais operam sem agências físicas, tornando o aplicativo e as lojas digitais os principais canais de contato e percepção pública dos clientes. Em avaliações reais, um mesmo usuário frequentemente mistura percepções positivas e falhas operacionais no mesmo texto. Na amostra anotada deste projeto, **56,3% das avaliações** (`563` de `1.000`) apresentam dois ou mais rótulos simultâneos, e **70,5% dos elogios** (`191` de `271`) coocorrem com pelo menos uma demanda operacional.

Por isso, o problema é formulado como **Classificação Textual Multirrótulo** sobre seis categorias funcionais não excludentes, avaliando o compromisso operacional entre **Recall** (evitar falsos negativos em demandas críticas) e **Precisão** (evitar triagem incorreta).

---

## Estrutura do Repositório

```text
.
├── README.md
├── requirements.txt
├── apresentacao/
│   ├── apresentacao_final_slides.pdf          # Slides finais em PDF
│   └── apresentacao_final.pptx                # Slides finais editáveis
├── artigo/
│   └── main.pdf                               # Artigo científico final compilado (padrão SBC)
├── data/
│   ├── raw/
│   │   ├── inter_reviews_raw.csv              # 7.000 avaliações brutas do Banco Inter
│   │   └── nubank_reviews_raw.csv             # 5.800 avaliações brutas do Nubank
│   └── annotated/
│       └── gold_dataset.csv                   # Base anotada (1.000 avaliações)
└── notebooks/
    └── pipeline_completo_multirrotulo.ipynb   # Notebook único com todo o pipeline
```

---

## Corpus e Taxonomia Multirrótulo

* **Corpus bruto (`12.800` avaliações):** `7.000` do Banco Inter e `5.800` do Nubank coletadas da Google Play Store. Na análise exploratória, `25,0%` (`3.204` textos) tinham menos de 5 palavras.
* **Amostra anotada (`1.000` avaliações):** `500` de cada instituição, selecionadas com redução de notas 5 estrelas e priorização de textos com 5 ou mais palavras (`900` do grupo principal e `100` do grupo curto) para aumentar a densidade informacional.

| Classe | Escopo Funcional | Suporte no Teste ($N=200$) |
| :--- | :--- | :---: |
| `problema_tecnico` | Falhas de sistema, crashes, bugs de tela e travamentos | 112 (56,0%) |
| `operacoes_financeiras` | Pix, cartões, transferências, saldo, faturas e limites | 95 (47,5%) |
| `acesso_login` | Autenticação, biometria, senhas, tokens e bloqueio de conta | 55 (27,5%) |
| `elogio` | Usabilidade, praticidade, fluidez e satisfação geral | 51 (25,5%) |
| `generico` | Avaliações vagas, ruído ou sem detalhamento técnico/operacional | 21 (10,5%) |
| `atendimento_suporte` | Canais de atendimento, SAC, ouvidoria, chat e tempo de resposta | 18 (9,0%) |

---

## Protocolo Experimental e Modelos

Para evitar vazamento de dados, o conjunto anotado (`1.000` textos) segue uma partição estratificada sem sobreposição:
* **Treino (`640` textos):** ajuste do TF-IDF (unigramas e bigramas, até `2.500` termos, `min_df=2`, `sublinear_tf=True`, preservando negações como `não`, `nunca`, `nem`, `sem`), treinamento dos modelos clássicos e *fine-tuning* do Transformer.
* **Validação (`160` textos):** seleção do melhor checkpoint do BERTimbau Base e otimização dos limiares de decisão por classe para todos os cinco modelos.
* **Teste (`200` textos):** `100` avaliações de cada instituição, avaliadas apenas ao final com Bootstrap (`B = 1.000`, IC 95%) e Bootstrap Pareado.

Modelos avaliados:
1. **Complement Naive Bayes** (`OneVsRest`, `alpha=0.8`)
2. **LinearSVC Calibrado** (`OneVsRest`, `C=1.0`, `class_weight='balanced'`)
3. **Regressão Logística** (`OneVsRest`, `C=2.0`, `class_weight='balanced'`)
4. **Random Forest** (`OneVsRest`, `n_estimators=150`, `class_weight='balanced'`)
5. **BERTimbau Base** (`neuralmind/bert-base-portuguese-cased`, perda `BCEWithLogitsLoss`)

---

## Resultados Consolidados (Teste N = 200)

Métricas com limiares ajustados na validação e intervalos de confiança de 95% via Bootstrap (`B = 1.000`):

| Modelo (limiares ajustados) | F1-Macro [IC 95%] | F1-Micro [IC 95%] | Recall Micro [IC 95%] | Precisão Micro [IC 95%] |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **0,674** [0,632; 0,706] | 0,723 [0,691; 0,754] | **0,821** [0,781; 0,859] | 0,645 [0,610; 0,682] |
| **Regressão Logística** | 0,634 [0,583; 0,673] | 0,720 [0,684; 0,755] | 0,770 [0,727; 0,810] | 0,676 [0,634; 0,719] |
| **LinearSVC (calibrado)** | 0,630 [0,573; 0,677] | 0,737 [0,698; 0,773] | 0,761 [0,716; 0,804] | 0,715 [0,669; 0,757] |
| **BERTimbau Base** | 0,559 [0,504; 0,608] | **0,738** [0,699; 0,773] | 0,727 [0,685; 0,768] | **0,749** [0,702; 0,791] |
| **Complement Naive Bayes** | 0,569 [0,529; 0,605] | 0,643 [0,608; 0,680] | 0,756 [0,713; 0,800] | 0,560 [0,517; 0,604] |

* **Bootstrap Pareado (Random Forest ajustada - BERTimbau ajustado):**
  * `F1-Macro`: `+0,115` (IC 95% `[0,054; 0,176]`) — vantagem da Random Forest.
  * `F1-Micro`: `-0,015` (IC 95% `[-0,055; 0,023]`) — intervalo cruza zero (diferença inconclusiva).
  * `Recall Micro`: `+0,094` (IC 95% `[0,048; 0,142]`) — vantagem da Random Forest.
  * `Precisão Micro`: `-0,103` (IC 95% `[-0,148; -0,057]`) — vantagem do BERTimbau.

---

## Como Reproduzir

1. Crie e ative um ambiente virtual Python:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
3. Execute todas as células do notebook principal:
   ```bash
   jupyter notebook notebooks/pipeline_completo_multirrotulo.ipynb
   ```

*(Observação: caso o checkpoint do BERTimbau não esteja presente localmente em `results_bertimbau/`, o próprio notebook executa o download do modelo base `neuralmind/bert-base-portuguese-cased` e o fine-tuning automaticamente sobre os 640 textos de treino.)*
