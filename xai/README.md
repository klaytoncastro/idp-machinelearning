# XAI — Inteligência Artificial Explicável (SHAP e LIME)

## 1. Visão Geral

Modelos de *Machine Learning* podem alcançar bom desempenho em classificação e regressão, mas nem sempre é simples compreender **por que uma previsão foi produzida**. A Inteligência Artificial Explicável (*Explainable Artificial Intelligence* — XAI) oferece técnicas para investigar a influência das variáveis na saída de modelos.

Nesta atividade, aplicaremos **SHAP** e **LIME** a um modelo **Random Forest**, retomando conceitos já abordados nas atividades de classificação e redes neurais. O objetivo não é treinar um modelo mais complexo, mas **interpretar e comparar explicações de suas previsões**.

### Objetivos de aprendizagem

- Distinguir **desempenho preditivo** de **explicabilidade**.
- Diferenciar interpretações **globais** e **locais** de um modelo.
- Explicar o funcionamento básico do **SHAP** e do **LIME**.
- Interpretar gráficos de contribuição das características (*features*).
- Reconhecer que uma explicação de um modelo **não prova causalidade**.

## 2. Conceitos Fundamentais

### 2.1. Explicabilidade global e local

- **Global:** quais variáveis costumam ter maior influência nas previsões de um conjunto de exemplos?
- **Local:** quais características contribuíram para **uma previsão específica**?

Um modelo pode ter alta acurácia e, ainda assim, utilizar variáveis inesperadas ou produzir previsões difíceis de justificar.

### 2.2. SHAP (*SHapley Additive exPlanations*)

O SHAP utiliza contribuições inspiradas nos valores de Shapley, da teoria dos jogos, para atribuir a cada característica uma parcela da diferença entre uma **previsão de referência** e a **saída explicada**. Essas contribuições dependem do modelo, do conjunto de referência e das hipóteses adotadas pelo método.

Nesta atividade, usaremos **TreeExplainer**, indicado para modelos baseados em árvores, como Random Forest.

- `shap_global.png`: importância média dos atributos nos exemplos selecionados.
- `shap_local.png`: contribuições que elevaram ou reduziram a saída para uma determinada classe em uma previsão individual.

### 2.3. LIME (*Local Interpretable Model-agnostic Explanations*)

O LIME aproxima o comportamento de um modelo **na vizinhança de uma previsão**, gerando exemplos perturbados e ajustando um modelo interpretável local (por exemplo, uma regressão linear ponderada).

- `lime_local.html`: explicação interativa local.
- `lime_local.png`: representação gráfica das contribuições locais.

**Atenção:** os coeficientes do LIME são da aproximação local, não pesos internos da Random Forest. Não é correto comparar diretamente suas magnitudes com os valores SHAP.

### 2.4. SHAP x LIME

| Critério | SHAP | LIME |
|---|---|---|
| Ideia central | Atribuir contribuições às características | Aproximar o modelo em uma vizinhança |
| Foco da prática | Explicação global e individual | Explicação individual |
| Método utilizado | TreeExplainer | Perturbações + aproximação local |
| Cuidado | Depende das escolhas de referência e dependência entre variáveis | Pode variar conforme amostragem e vizinhança |

## 3. Dataset e Modelo de Classificação

Usaremos o **Wine Dataset**, disponível no `scikit-learn`. Os registros contêm **13 medições químicas** de vinhos associados a **três classes de origem**. A tarefa é identificar a classe a partir dessas medições. **Não se trata de classificação de qualidade do vinho.**

Modelo: `RandomForestClassifier`, com divisão estratificada de 75% dos dados para treinamento e 25% para teste, utilizando `random_state=42`.

O próprio script apresenta a **acurácia**, o **relatório de classificação** e a **matriz de confusão**. Em seguida, seleciona um exemplo do teste e gera as explicações SHAP e LIME para **a mesma classe prevista**.

## 4. Preparação do Ambiente

### 4.1. Execução local (Linux, Windows ou macOS)

Pré-requisito: Python 3.10 ou superior, preferencialmente em um ambiente virtual.

Na pasta `xai/`:

```bash
python -m venv .venv
```

Ative o ambiente virtual:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

Execute:

```bash
python xai_lab.py
```

**Google Colab:** carregue os arquivos `xai_lab.py` e `requirements.txt` para o ambiente do notebook e execute:

```python
!pip install -r requirements.txt
!python xai_lab.py
```

No Colab, os arquivos do diretório `resultados/` podem ser abertos ou baixados pelo painel de arquivos. Não é necessário configurar banco de dados, GPU ou Docker para este laboratório.

## 5. Resultados Esperados

Após a execução, será criada a pasta `resultados/`, com:

```text
xai/
├── README.md
├── requirements.txt
├── xai_lab.py
└── resultados/                 # Gerada automaticamente
    ├── shap_global.png
    ├── shap_local.png
    ├── lime_local.html
    └── lime_local.png
```

O terminal também mostrará as métricas da Random Forest, a classe e suas probabilidades para o exemplo selecionado e os pesos locais fornecidos pelo LIME.

**Observação:** resultados numéricos podem apresentar pequenas variações entre versões das bibliotecas, embora a semente aleatória esteja definida.

## 6. Atividade Prática

### Tarefa 1 — Executar e avaliar o modelo

1. Execute o laboratório e registre a acurácia do conjunto de teste.
2. Identifique a classe prevista para o primeiro exemplo de teste.
3. Registre as probabilidades atribuídas às três classes.
4. Explique por que uma boa acurácia **não significa**, necessariamente, que a previsão seja fácil de interpretar.

### Tarefa 2 — Interpretação global com SHAP

1. Abra `shap_global.png`.
2. Identifique os três atributos mais influentes **para a classe escolhida**, considerando a média das magnitudes SHAP na amostra utilizada.
3. Explique a diferença entre *importância global* e *explicação de uma previsão individual*.

### Tarefa 3 — Explicação individual com SHAP

1. Abra `shap_local.png`.
2. Identifique dois atributos que aumentam e, quando houver, dois que diminuem a saída explicada para a classe prevista.
3. Explique o que significa o valor de referência (*baseline*) no gráfico.

### Tarefa 4 — Explicação individual com LIME

1. Abra `lime_local.html` ou `lime_local.png`.
2. Identifique os atributos com maior influência local no LIME.
3. Compare com a explicação **SHAP local da mesma previsão**.
4. Discuta uma semelhança e uma diferença entre os resultados, considerando que as escalas dos métodos não são diretamente comparáveis.

### Tarefa 5 — Experimento e análise crítica

Altere `INDICE_EXEMPLO = 0` no início de `xai_lab.py` para outro índice válido (por exemplo, `1` ou `2`). O script utilizará automaticamente esse exemplo nas explicações SHAP e LIME. Registre o novo exemplo, sua classe e as diferenças nas explicações.

Responda: **é possível concluir que um atributo causa determinado resultado apenas porque apresentou contribuição alta no SHAP ou no LIME? Justifique.**

## 7. Conclusão

SHAP e LIME permitem investigar o comportamento de modelos preditivos, mas não substituem avaliação estatística, validação dos dados ou análise causal. O próximo passo do curso será estudar **LLMs e Ollama** para compreender inferência local, geração de texto e aplicações de IA generativa.

### Referências

- [SHAP — Documentação oficial](https://shap.readthedocs.io/en/latest/)
- [LIME — Repositório oficial](https://github.com/marcotcr/lime)
- [scikit-learn — Wine Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)
