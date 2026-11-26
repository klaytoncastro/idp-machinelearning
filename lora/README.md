# Fine-tuning com LoRA
 

## Introdução 

O objetivo deste laboratório é ajustar um modelo de linguagem pré-treinado para categorizar chamados fictícios de TI em `REDE`, `BANCO` e `ACESSO`. O modelo responde com um JSON. 
O modelo é `HuggingFaceTB/SmolLM2-135M-Instruct`, Os pesos foram pré-treinados pelo publicador do modelo. Faremos uma comparação com o mesmo modelo após treinamento dos adaptadores LoRA.

- Treinamento real: a função de perda considera os tokens da resposta, calcula gradientes e o otimizador atualiza os adaptadores.
- Base congelada: a aplicação verifica, com hashes, que todos os parâmetros congelados mantiveram seus valores.
- Adaptadores alterados: a aplicação verifica a diferença numérica dos parâmetros treináveis.
- Persistência: salva os adaptadores e verifica sua recarga.
- Avaliação: usa os mesmos chamados de teste antes e depois.  


## Preparação

No seu ambiente Docker, disponibilize ao menos 4 GiB para o container, além dos recursos necessários aos demais serviços. 

```bash
docker compose build finetuning
docker compose run --rm finetuning python labs/finetuning.py --prepare
```

O primeiro comando instala as bibliotecas. O segundo baixa o modelo e o tokenizador para um volume persistente. 

## Execução

```bash
docker compose run --rm finetuning python labs/finetuning.py --offline
```

O comando faz avaliação inicial, treina por 60 atualizações e avalia novamente. Cada atualização usa um minibatch de dois exemplos de treinamento. O script usa quatro threads e cálculos em float32, sem quantização.

Os arquivos de uma execução ficam em `resultados/finetuning/`. Essa pasta é separada dos resultados de referência incluídos no pacote.

| Arquivo | Evidência |
|---|---|
| `metricas.json` | Métricas antes/depois, loss de validação, parâmetros treinados, verificações e recursos medidos |
| `comparacao.csv` | Chamados e respostas antes/depois, linha a linha |
| `predicoes.json` | Respostas livres, categoria esperada e scores dos candidatos |
| `historico.json` | Loss e norma dos gradientes por atualização |
| `comparacao.png` | Comparação visual das métricas de teste |
| `adaptador/` | Configuração e pesos dos adaptadores treinados |

As métricas medem coisas distintas:

1. **Acurácia por ranking:** o programa calcula o log-score médio dos tokens de cada uma das três respostas candidatas, incluindo o token de término. Escolhe a resposta com maior score. Esse procedimento restringe a decisão às categorias conhecidas.
2. **JSON válido:** o programa pede uma geração livre e verifica se ela contém exatamente o objeto JSON esperado, com uma categoria permitida. Não corrige a saída nem força um esquema.
3. **Acurácia da geração livre:** exige JSON válido e categoria correta.

A geração usa o mesmo limite de 24 novos tokens antes e depois. Uma saída truncada conta como JSON inválido. O formato de prompt, as regras de avaliação e os candidatos permanecem idênticos na comparação. 



A loss de validação também é registrada. O programa usa o checkpoint final definido pelo número de passos, sem escolher parâmetros ou checkpoint a partir do teste.

## Investigação

Para variar o número de passos, preserve cada execução em uma pasta própria:

```bash
docker compose run --rm finetuning python labs/finetuning.py --offline --steps 20 --output resultados/ft_20
docker compose run --rm finetuning python labs/finetuning.py --offline --steps 60 --output resultados/ft_60
```

## Limites e relação com QLoRA

Os 54 exemplos de treinamento, nove de validação e 18 de teste são sintéticos e pequenos. Há uma semente de referência e um vocabulário de domínio restrito. Desempenho alto neste conjunto não estabelece generalização para chamados reais. Melhorias não são garantidas para outras configurações.

Este laboratório executa **LoRA em float32**. QLoRA acrescenta uma base quantizada ao treinamento dos adaptadores e exige uma preparação diferente. 

## Referências

- Modelo e licença: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314
- PEFT: https://huggingface.co/docs/peft/v0.13.2/en/index
