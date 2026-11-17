# Introdução ao Aprendizado de Máquina

Bem-vindo ao repositório do curso de **Aprendizado de Máquina**! Este espaço foi criado para proporcionar uma experiência prática e imersiva em Machine Learning, por meio de desafios que desenvolvem habilidades em análise de dados, modelagem preditiva, visualização e storytelling.

## 1. Visão Geral

O **Aprendizado de Máquina (Machine Learning - ML)** é um ramo da **Inteligência Artificial** que permite que computadores aprendam **padrões e comportamentos** a partir de dados, sem a necessidade de programação explícita para cada tarefa.  

### Definição Clássica  

> *"Diz-se que um programa de computador aprende com a experiência **E**, com relação a alguma tarefa **T** e alguma medida de desempenho **P**, se seu desempenho em **T**, medido por **P**, melhora com a experiência **E**."* (Mitchell, 1997)  

Em outras palavras, um sistema aprende quando, ao ser exposto a mais dados (**experiência E**), ele melhora seu desempenho (**P**) em determinada tarefa (**T**). Ou seja, na **programação tradicional** utilizamos linguagens como **C ou Java** para escrever um conjunto de **regras de negócio** que processam **dados de entrada** e produzem uma **saída**:

```text
Entrada (Dados) + Regras (Código) → Saída
```

Já com Machine Learning, em vez de definir essas regras manualmente, a abordagem do programa é aprender essas regras automaticamente a partir dos dados:

```text
Entrada (Dados) + Saída (Rótulos) → Algoritmo aprende as Regras
```

Por exemplo, se quisermos escrever um programa em abordagem tradicional para classificar e-mails como spam ou não spam, precisaríamos definir regras fixas, como:

- Se o e-mail contém palavras como "dinheiro fácil", "ganhe agora", então ele é SPAM.
- Se o remetente está na lista de contatos, então NÃO é SPAM.

Esse tipo de abordagem depende totalmente das regras que foram programadas, o que pode ser limitado e difícil de manter conforme novas variações aparecem. Já em Machine Learning, temos o contrário, o modelo se adapta a novos padrões e variações sem precisar reescrever as regras manualmente: 

- O algoritmo analisa milhares de e-mails rotulados como spam ou não spam.
- O modelo descobre padrões nesses e-mails, identificando quais palavras, remetentes e estruturas são mais comuns em cada categoria.
- Depois, o modelo pode classificar novos e-mails automaticamente, mesmo sem ter regras programadas manualmente.

---

### Principais Tipos de Aprendizado  

O aprendizado de máquina pode ser dividido em **quatro categorias principais**, dependendo da forma como os dados são apresentados ao modelo e do objetivo do aprendizado.  

| **Tipo de Aprendizado**        | **Descrição** | **Exemplo de Aplicação** |
|--------------------------------|--------------|--------------------------|
| **Aprendizado Supervisionado**  | O modelo aprende a partir de um conjunto de dados **rotulado** (com respostas conhecidas). | Classificação de e-mails como spam ou não-spam. |
| **Aprendizado Não Supervisionado** | O modelo encontra **padrões ocultos** nos dados sem que haja respostas pré-definidas. | Agrupamento de clientes por comportamento de compra (*clustering*). |
| **Aprendizado Semi-Supervisionado** | Combina aprendizado supervisionado e não supervisionado, utilizando um **pequeno conjunto de dados rotulado** e um grande conjunto de dados sem rótulo. | Diagnóstico médico onde apenas alguns exames têm diagnóstico confirmado. |
| **Aprendizado por Reforço** | O modelo interage com um **ambiente dinâmico**, recebendo **recompensas ou penalidades** por suas ações. | Treinamento de robôs e agentes para jogar xadrez ou dirigir veículos autônomos. |

---

### Por que Machine Learning é importante?  

O aprendizado de máquina está presente em diversas **aplicações do nosso dia a dia**, como:  

- **Recomendações personalizadas** – Filmes e músicas (*YouTube*, *Netflix, Spotify*).  
- **Assistentes Virtuais** – Alexa, Google Assistant, Siri.  
- **Diagnósticos médicos automatizados** – Modelos que auxiliam médicos na detecção de doenças.  
- **Carros autônomos** – Sistemas que aprendem a dirigir de forma segura e eficiente.  

Neste curso, você terá a oportunidade de **explorar diferentes abordagens de Machine Learning**, aplicando-as a desafios reais e desenvolvendo modelos capazes de tomar decisões **baseadas em dados**. 

## 2. Como Usar Este Repositório

O repositório é organizado em subpastas, cada uma correspondente a um desafio específico. Dentro de cada pasta, você encontrará um `README.md` com detalhes do desafio, incluindo objetivos de aprendizado, tarefas a serem realizadas e critérios de avaliação.

- **Instruções:** Cada desafio vem com um conjunto de orientações e requisitos necessários para completá-lo com sucesso.

- **Recursos Adicionais:** Para ajudá-lo a entender melhor os conceitos ou ferramentas específicas usadas nos desafios consulte o material disponível no [Canvas](https://ambientevirtual.idp.edu.br/courses/8242). 

- **Feedback e Avaliação:** Ao longo do curso, você terá a oportunidade de receber feedback sobre seu trabalho e ver como seus colegas abordaram os mesmos problemas.

## 3. Desafios de Machine Learning

Cada desafio é uma experiência prática, onde você aplicará o conhecimento adquirido para explorar novas ferramentas, técnicas e resolver problemas reais. Desde a análise exploratória de dados até a construção, implantação e otimização de modelos de Machine Learning, você terá a oportunidade de aprofundar seu aprendizado de forma progressiva.


| **#** | **Atividade** | **Desafio / Conteúdo** | **Data de referência** |
| --- | --- | --- | --- |
| 01 | [Jupyter & Python](./jupyter/) | Preparação do ambiente e análise exploratória de dados com notebooks | 11/08/2026 |
| 02 | [Datasets](./datasets/) | Seleção, compreensão e preparação de bases de dados para ML | 18/08/2026 |
| 03 | [Iris](./iris/) | Classificação de espécies e exploração de técnicas de agrupamento | 20/08/2026 |
| 04 | [Wine Quality](./winequality/) | Classificação da qualidade do vinho com dados físico-químicos | 25/08/2026 |
| 05 | [Bank](./bank/) | Classificação e avaliação de modelos com dados bancários | 27/08/2026 |
| 06 | [California Housing](./california/) | Regressão e avaliação de modelos preditivos | 03/09/2026 |
| 07 | [Air Quality](./airquality/) | Regressão aplicada à qualidade do ar e comparação de modelos | 08/09/2026 |
| 08 | [Optimization](./optimization/) | Seleção de modelos, validação cruzada e otimização de hiperparâmetros | 10/09/2026 |
| 09 | [Rules](./rules/) | Descoberta de regras de associação com Apriori e FP-Growth | 15/09/2026 |
| 10 | [Mall Customers](./mall/) | Segmentação de clientes por técnicas não supervisionadas | 17/09/2026 |
| 11 | [Clustering](./clustering/) | Agrupamento e avaliação de modelos não supervisionados | 22/09/2026 |
| 12 | [MLOps](./mlops/) | Exportação de modelos e disponibilização de inferência por API Flask e Docker | 29/09/2026 |
| 13 | [CRISP-DM](./crisp-dm/) | Metodologia e organização de um projeto de Machine Learning de ponta a ponta | 01/10/2026 |
| 14 | [AutoML](./automl/) | Automação e comparação de modelos com PyCaret | 06/10/2026 |
| 15 | [MLflow & DVC](./mlflow/) | Versionamento de dados, pipelines e rastreamento de experimentos | 08/10/2026 |
| 16 | [RNA](./rna/) | Redes neurais artificiais, perceptrons, treinamento e funções de ativação | 13/10/2026 |
| 17 | [MongoDB](./mongodb/) | Armazenamento e consulta de dados para aplicações de ML | 15/10/2026 |
| 18 | [MinIO](./minio/) | Armazenamento de objetos e integração com pipelines e Data Lake | 20/10/2026 |
| 19 | [NLP](./nlp/) | Análise de sentimentos, TF-IDF, embeddings, similaridade e Transformers | 03/11/2026 |
| 20 | [Ollama](./ollama/) | Execução local de LLMs, APIs, embeddings e introdução a RAG | 12/11/2026 |

<!--
| 21 | XAI (SHAP/LIME) | Explicabilidade e interpretação de modelos de Machine Learning | 19/11/2026 |
| 22 | Fine-tuning (LoRA/QLoRA) | Transfer Learning, ajuste fino e adaptação eficiente de LLMs | 24/11/2026 |
| 23 | [Reinforcement Learning](./reinforcement/) | Aprendizado por reforço, recompensas, exploração e Q-Learning | 26/11/2026 |
-->

### Colabore e Aprenda Junto!

**Fique atento(a) às atualizações, pois novos desafios serão adicionados ao longo do curso!** Seu engajamento e troca de conhecimento são fundamentais para o sucesso do curso. Participe das discussões, compartilhe insights e aprenda com diferentes abordagens!

- **Boa Sorte!**
