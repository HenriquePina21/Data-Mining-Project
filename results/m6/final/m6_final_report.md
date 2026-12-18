# M6 — Relatório consolidado

Gerado em: 2026-12-18 00:04 UTC

## 1. Objetivo

O M6-Global estima a probabilidade de golo a partir das características do remate, sem utilizar a identidade individual do jogador.

O M6-Profile adapta essa referência ao histórico individual por tipo de finalização e posição.

O resultado principal é um conjunto de mapas individuais de periculosidade e de Zonas de Perigo Máximo.

## 2. Dados e cobertura

- Remates preparados: 33777
- Treino original: 31562
- Antigo teste incorporado: 2215
- Referências históricas válidas: 27894
- Remates iniciais sem OOF: 5883
- Jogadores: 2161

A cobertura corresponde ao conjunto M6 atualmente preparado, não necessariamente ao arquivo Wyscout integral.

## 3. Avaliação preditiva original

| Modelo | Brier | Log Loss | AUC |
| --- | --- | --- | --- |
| M6-Global | 0.081959 | 0.284764 | 0.786457 |
| M6-Player | 0.081940 | 0.284435 | 0.787792 |
| M6-Player-Type | 0.081938 | 0.284419 | 0.787985 |
| M6-H | 0.082001 | 0.284614 | 0.787546 |


Estes valores pertencem à avaliação cronológica anterior. O M6-Profile atual já utiliza o antigo teste para construir os perfis e, por isso, não possui uma avaliação independente nesse mesmo conjunto.

## 4. Zonas de Perigo Máximo

| Jogador | Finalização | Remates OOF | Golos | xG | G − xG | G/xG |
| --- | --- | --- | --- | --- | --- | --- |
| H. Kane | Pé dominante | 31 | 8 | 6.764 | 1.236 | 1.18 |
| H. Kane | Cabeça/outra | 16 | 5 | 2.504 | 2.496 | 2.00 |
| H. Kane | Pé não dominante | 29 | 9 | 5.550 | 3.450 | 1.62 |
| Mohamed Salah | Pé dominante | 87 | 20 | 13.645 | 6.355 | 1.47 |
| Mohamed Salah | Pé não dominante | 11 | 5 | 1.772 | 3.228 | 2.82 |
| R. Mahrez | Pé dominante | 28 | 5 | 3.280 | 1.720 | 1.52 |


As zonas foram selecionadas com base nos próprios resultados históricos. Os valores positivos de golos menos xG são descritivos, não evidência de superioridade futura.

As contagens OOF são diferentes das contagens brutas: os remates do período inicial sem previsão OOF não entram no cálculo G − xG.

## 5. Estabilidade temporal

| Jogador | Finalização | Existência | IoU | Remates posteriores | Golos | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| H. Kane | Pé dominante | Ambas | 0.383 | 1 | 0 | 0.003920 |
| H. Kane | Cabeça/outra | Ambas | 0.797 | 3 | 0 | 0.017592 |
| H. Kane | Pé não dominante | Ambas | 0.853 | 4 | 1 | -0.011962 |
| Mohamed Salah | Pé dominante | Ambas | 0.906 | 27 | 5 | -0.002850 |
| Mohamed Salah | Pé não dominante | Apenas atual | 0.000 | 0 | 0 | N/A |
| R. Mahrez | Pé dominante | Ambas | 0.385 | 7 | 0 | 0.005926 |


IoU elevado indica maior sobreposição espacial entre as duas versões.

IoU = 0 quando existe zona apenas numa das versões. Quando não existe zona em nenhuma versão, o indicador não é definido.

Um Δ Brier negativo favorece o perfil antigo; um valor positivo favorece o modelo global antigo.

## 6. Avaliação retrospetiva agregada

- Remates posteriores em zonas antigas: **42**
- Golos observados: **6**
- xG Global antigo: **5.934**
- xG Profile antigo: **7.483**
- Brier Global: **0.103382**
- Brier Profile: **0.102748**
- Diferença Brier: **-0.000634**

O Brier agregado é calculado ao nível dos remates, não pela média simples dos Briers das zonas.

## 7. Limitações metodológicas

1. As zonas foram definidas usando resultados históricos e não constituem validação independente.

2. O M6-Profile atual incorpora os remates do antigo teste.

3. A análise temporal é retrospetiva; esse período já foi examinado durante o desenvolvimento.

4. A comparação temporal altera simultaneamente o modelo global e os ajustes individuais.

5. As correções espaciais utilizam bandwidth de 6 m e raio máximo de 18 m.

6. O suporte de uma zona pode incluir remates fora do contorno.

7. A categoria cabeça/outra não corresponde exclusivamente a cabeceamentos.

8. As métricas preditivas originais não devem ser apresentadas como avaliação do modelo final treinado com todos os dados.

## 8. Conclusão

O M6-Profile permite representar a periculosidade individual por posição e tipo de finalização, complementando o xG básico do M6-Global.

A estabilidade espacial varia entre jogadores e tipos de remate. Algumas regiões persistem após a atualização do histórico, enquanto outras surgem ou se expandem significativamente.

A existência de zonas estáveis não demonstra, por si só, melhoria preditiva ou uma capacidade individual permanente.

