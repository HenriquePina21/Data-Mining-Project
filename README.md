# Expected Goals Personalizado: Identificação de Zonas de Perigo Máximo

**Projeto final de Data Mining — Universidade de Évora**  
**Autor:** Henrique Rosa  
**Email:** m74744@alunos.uevora.pt

## 1. Sobre o projeto

Este projeto investiga se um modelo de *Expected Goals* (xG), adaptado às características e ao histórico de finalização de cada jogador, consegue identificar **Zonas de Perigo Máximo** individuais.

O xG representa a probabilidade estimada de um remate resultar em golo. Os modelos tradicionais avaliam principalmente as condições do remate, como a distância e o ângulo em relação à baliza. Neste trabalho, começámos por construir modelos gerais e fomos acrescentando informação sobre os jogadores, os tipos de finalização e o histórico espacial dos remates.

**Pergunta de investigação:** será que um modelo de xG adaptado ao histórico individual consegue identificar zonas de maior periculosidade que não são evidentes num modelo global?

O objetivo não é afirmar que os mapas comprovam a qualidade técnica de um jogador ou que representam um plano de treino. São uma ferramenta exploratória para estudar padrões de finalização e identificar possíveis pontos fortes, sujeitos à quantidade e à qualidade dos dados disponíveis.

## 2. Dataset

Utilizamos o **Wyscout Soccer Match Event Dataset**, disponibilizado publicamente na plataforma Figshare:

- [Coleção Wyscout no Figshare](https://figshare.com/collections/Soccer_match_event_dataset/4415000)
- Pappalardo et al. (2019), *A public data set of spatio-temporal match events in soccer competitions*, Scientific Data. [DOI: 10.1038/s41597-019-0247-7](https://doi.org/10.1038/s41597-019-0247-7)

O conjunto original inclui dados de sete competições: Inglaterra, França, Alemanha, Itália, Espanha, Campeonato da Europa e Campeonato do Mundo. Os dados contêm eventos de jogo, partidas, jogadores, equipas e informação relacionada.

A exploração inicial identificou aproximadamente **643 150 eventos, 3 603 jogadores e 1 941 partidas**. Estes valores descrevem o conjunto explorado, não o número de exemplos utilizados por todos os modelos.

Na experiência original do M6 foram utilizados **31 562 remates no treino** e **2 215 remates no teste oficial**. O M6-Profile foi posteriormente ajustado com os **33 777 remates preparados**; destes, **27 894** tinham previsões históricas de referência adequadas às correções individuais.

> **Importante:** os dados brutos não são da autoria deste projeto. Devem ser citados de acordo com a publicação original. Parte dos ficheiros de dados é gerida através de Git LFS.

## 3. Metodologia — evolução do trabalho

O projeto foi desenvolvido por etapas, com experiências e diagnósticos sucessivos:

1. **Escolha do tema e do dataset:** definição do futebol como domínio de estudo e seleção do Wyscout.
2. **Exploração dos dados:** identificação das estruturas JSON, dos tipos de eventos e das relações entre partidas, equipas e jogadores.
3. **Limpeza e preparação:** correção de problemas, criação de dicionários legíveis, resolução de identificadores, extração dos remates e validação das coordenadas.
4. **Modelos iniciais:** construção de referências simples e teste das características geométricas dos remates.
5. **Histórico individual:** introdução de informação sobre o desempenho anterior de cada jogador.
6. **Informação espacial e tipo de finalização:** análise da proximidade entre remates, do pé utilizado e de diferentes formas de finalizar.
7. **Modelo global e personalização:** comparação de versões do M6 e criação dos mapas individuais do M6-Profile.
8. **Validação adicional:** estudos de ablação, estabilidade temporal e comparação entre famílias de algoritmos com o M7-CART.

### Modelos desenvolvidos

| Modelo | Ideia principal |
|---|---|
| **M0** | Referência constante para comparação (*baseline*). |
| **M1** | Regressão logística baseada na geometria do remate. |
| **M2** | Incorporação de informação do histórico dos jogadores. |
| **M3 / M3.1** | Correções espaciais e utilização de coordenadas reais do campo. |
| **M4 / M4.1** | Experiências com modelos locais e correções hierárquicas. |
| **M5 / M5.1 / M5.2** | Análise do tipo de finalização e novas correções individuais; testes de componentes. |
| **M6-Global** | Modelo global com *Histogram Gradient Boosting*. |
| **M6-H / M6-Profile** | Personalização com histórico do jogador, tipo de remate e informação espacial. |
| **M7-CART** | Árvore de decisão para comparação com o M6-Global. |

As experiências incluíram **três famílias de algoritmos**: regressão logística (modelos lineares), árvore de decisão CART e *Gradient Boosting* (ensemble).

O M7 é uma experiência comparativa adicional; não substitui a proposta central do M6-Profile.

## 4. Zonas de Perigo Máximo

O M6-Profile produz mapas que apresentam, para um jogador e um tipo de finalização:

- A probabilidade estimada de golo em diferentes posições do campo;
- A diferença entre o xG personalizado e o xG global;
- A quantidade de informação histórica disponível na região.

As **Zonas de Perigo Máximo** são identificadas quando coincidem uma probabilidade de golo elevada, uma diferença positiva relativamente ao modelo global e evidência histórica mínima. Os critérios também exigem uma quantidade mínima de remates, golos e área, para evitar que um resultado isolado determine uma zona.

O estudo inclui exemplos de **Mohamed Salah, Harry Kane e Riyad Mahrez**, com mapas por pé dominante, pé não dominante e cabeça/outras finalizações. Os mapas permitem observar padrões diferentes entre jogadores e alterações entre períodos históricos.

As zonas são **descritivas**: os mesmos remates históricos ajudam a identificá-las, pelo que o excesso de golos observado nessas regiões não deve ser interpretado, por si só, como validação independente.

## 5. Avaliação e principais resultados

A avaliação dos modelos utiliza sobretudo:

- **Brier Score:** erro médio das probabilidades previstas (menor é melhor);
- **Log Loss:** penaliza previsões probabilísticas erradas, especialmente quando são demasiado confiantes (menor é melhor);
- **ROC-AUC:** mede a capacidade de distinguir remates que resultam ou não em golo (maior é melhor).

A seleção dos parâmetros foi realizada com validação cronológica interna, preservando o teste oficial para a avaliação dos modelos. Os estudos avançados incluem a comparação de componentes (*ablation study*), análise da estabilidade temporal e *bootstrap* emparelhado por partida.

### M6-Global vs. M7-CART — teste oficial

| Métrica | M6-Global | M7-CART |
|---|---:|---:|
| Remates avaliados | 2 215 | 2 215 |
| Brier Score | **0,081959** | 0,082865 |
| Log Loss | **0,284764** | 0,288415 |
| ROC-AUC | **0,786457** | 0,776589 |

Os 2 215 remates correspondem a **99 partidas**, com **239 golos observados**. O M6-Global apresentou melhor desempenho nas três métricas.

Num *bootstrap* emparelhado por partida (2 000 repetições), os intervalos de confiança de 95% para as diferenças **M7 − M6** foram:

| Métrica | Diferença observada | Intervalo de confiança de 95% |
|---|---:|---:|
| Brier Score | +0,000906 | [+0,000059; +0,001752] |
| Log Loss | +0,003651 | [+0,000206; +0,007042] |
| ROC-AUC | −0,009868 | [−0,018035; −0,001160] |

Esta comparação utiliza modelos já treinados e um conjunto de teste previamente analisado durante o projeto; os intervalos não incluem a incerteza de voltar a treinar os modelos.

Na CART, a análise de importância por permutação destacou o **ângulo do remate** e a **distância à baliza**. Na análise temporal do M6-Profile, a zona associada ao pé dominante de Salah apresentou elevada estabilidade espacial, enquanto uma zona para o pé não dominante surgiu após a inclusão de novos remates. Esta alteração descreve uma mudança no perfil estimado, não uma melhoria técnica comprovada.

## 6. Estrutura do repositório

```text
Data-Mining-Project/
├── data/
│   ├── raw/                    # Dados originais do Wyscout
│   ├── dictionaries/           # Dicionários de identificadores
│   └── processed/              # Dados limpos, remates e divisões
│       ├── cleaned/
│       ├── modeling/
│       └── m6/
├── src/
│   ├── fase1/                  # Exploração, limpeza e dicionários
│   ├── fase2/                  # Extração e validação dos remates
│   └── fase3/
│       ├── models/             # Modelos M0–M6 e M7
│       ├── splits/             # Preparação de divisões temporais
│       └── *.py                # Comparações, mapas e análises
├── results/                    # Relatórios, métricas e figuras
├── requirements.txt
└── README.md
```

Alguns ficheiros são grandes e podem estar armazenados através de **Git LFS**. Um ZIP descarregado do GitHub pode conter apenas apontadores para esses ficheiros, em vez dos dados completos.

## 7. Instalação

**Ambiente utilizado:** Python **3.13.14**. As versões das bibliotecas estão especificadas em `requirements.txt`.

Na raiz do repositório:

```bash
git clone https://github.com/HenriquePina21/Data-Mining-Project.git
cd Data-Mining-Project
git lfs install
git lfs pull
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux/macOS:**

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Antes de executar os scripts, confirma que os ficheiros necessários estão presentes em `data/raw/` e `data/processed/`. Se não estiverem, obtém os dados originais do Wyscout e executa as fases de preparação correspondentes.

> Nota: `requirements.txt` deve estar guardado num formato de texto compatível com `pip` (preferencialmente UTF-8). A versão do Python deve ser verificada com `python --version`.

## 8. Exemplos de execução

Os comandos seguintes devem ser executados **a partir da raiz do repositório** e pressupõem que os ficheiros de entrada de cada etapa já foram preparados.

### Explorar e preparar os dados

```bash
python src/fase1/01_explore_Data.py
python src/fase2/create_shots_dataset.py
python src/fase3/prepare_m6_dataset.py
```

### Treinar o M6

```bash
python src/fase3/models/m6_global_xg.py
python src/fase3/models/m6_hierarchical_xg.py
python src/fase3/compare_m6_ablation.py
python src/fase3/models/m6_profile_xg.py
```

### Criar os mapas e analisar a evolução temporal

```bash
python src/fase3/player_danger_profile.py --player Salah
python src/fase3/mark_profile_danger_zones.py --player Salah
python src/fase3/audit_profile_danger_zones.py --player Salah
python src/fase3/analyze_m6_profile_temporal_stability.py --players Salah Kane Mahrez
python src/fase3/consolidate_m6_results.py
```

### Executar a comparação com a CART (M7)

```bash
python src/fase3/models/m7_decision_tree_xg.py
python src/fase3/analyze_m7_decision_tree.py
```

**Atenção:** estes dois scripts M7 foram desenvolvidos após a versão do ZIP da `master` analisada para a preparação deste README. É necessário incluí-los no commit, caso ainda não estejam no repositório remoto.

Os modelos mais antigos estão igualmente disponíveis em `src/fase3/models/` e os respetivos relatórios encontram-se em `results/`.

## 9. Reprodutibilidade e limitações

- A **semente 42** é utilizada, entre outras experiências, no M6 e no M7. As sementes de outros scripts devem ser verificadas individualmente.
- As divisões cronológicas procuram reduzir a utilização indevida de informação de partidas futuras na previsão de partidas anteriores.
- A avaliação preditiva do M6-Global é diferente do ajuste posterior do **M6-Profile**: este último utiliza também os remates do antigo conjunto de teste para construir perfis históricos e não deve ser apresentado como uma nova avaliação independente nesse mesmo teste.
- As Zonas de Perigo Máximo dependem da quantidade de observações, dos parâmetros espaciais e do período considerado.
- Comparações realizadas depois da consulta dos resultados do teste devem ser interpretadas como análises complementares, não como uma validação inteiramente nova.
- A ausência de uma zona identificada não demonstra que o jogador tenha uma fraqueza técnica nessa região.

Para reproduzir uma experiência, consulta o código do respetivo script, os ficheiros de entrada utilizados e os relatórios guardados na pasta `results/`.

## 10. Referência e autoria

**Autor:** Henrique Rosa  
**Instituição:** Universidade de Évora  
**Contacto:** m74744@alunos.uevora.pt

Dataset: Pappalardo, L. et al. (2019). *A public data set of spatio-temporal match events in soccer competitions*. **Scientific Data**. https://doi.org/10.1038/s41597-019-0247-7

Repositório: https://github.com/HenriquePina21/Data-Mining-Project
