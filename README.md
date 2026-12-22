# Detecção de fraude em cartão de crédito

## O problema
A base tem 284.807 transações e apenas 0,173% são fraude.
Responder "não é fraude" para tudo dá acurácia altíssima e recall zero. Por isso os modelos são
comparados pelo recall, pela precisão e pelo F1 da classe de fraude.

Base (lida direto pelo link, não incluída no repositório): https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

## Preparação dos dados
- Remoção de 1.081 linhas duplicadas antes da divisão.
- `Amount_log = log1p(Amount)` e hora relativa derivada de `Time`.
- Divisão estratificada 80/20 (semente 42).
- `StandardScaler` e reamostragem dentro do Pipeline, ajustados só no treino.

## Comparação dos modelos (conjunto de teste)
| Modelo | Limiar | Recall | Precisão | F1 | Alarmes falsos | Fraudes perdidas |
|---|---|---|---|---|---|---|
| Logística + undersampling | 0.3 | 88,4% | 2,6% | 5,1% | 3147 | 11 |
| Logística balanced | 0.5 | 87,4% | 5,5% | 10,3% | 1434 | 12 |
| Logística + SMOTE | 0.5 | 87,4% | 5,2% | 9,8% | 1521 | 12 |
| Logística + undersampling | 0.5 | 87,4% | 5,0% | 9,4% | 1583 | 12 |
| Logística balanced | 0.3 | 87,4% | 2,6% | 5,0% | 3155 | 12 |
| Logística + SMOTE | 0.3 | 87,4% | 2,5% | 4,8% | 3246 | 12 |
| XGBoost GridSearch | 0.3 | 86,3% | 9,2% | 16,6% | 808 | 13 |
| XGBoost + undersampling | 0.5 | 86,3% | 4,9% | 9,3% | 1593 | 13 |
| XGBoost + undersampling | 0.3 | 86,3% | 3,1% | 6,0% | 2560 | 13 |
| XGBoost GridSearch | 0.5 | 85,3% | 20,0% | 32,4% | 324 | 14 |
| XGBoost + SMOTE | 0.3 | 85,3% | 18,4% | 30,2% | 360 | 14 |
| XGBoost + SMOTE | 0.5 | 84,2% | 36,9% | 51,3% | 137 | 15 |
| Random Forest balanced | 0.3 | 81,1% | 66,4% | 73,0% | 39 | 18 |
| XGBoost ponderado | 0.3 | 81,1% | 64,2% | 71,6% | 43 | 18 |
| XGBoost ponderado | 0.5 | 80,0% | 74,5% | 77,2% | 26 | 19 |
| Random Forest balanced | 0.5 | 75,8% | 80,9% | 78,3% | 17 | 23 |
| Logística | 0.3 | 64,2% | 83,6% | 72,6% | 12 | 34 |
| Logística | 0.5 | 58,9% | 84,8% | 69,6% | 10 | 39 |
| Sempre normal | 0.5 | 0,0% | 0,0% | 0,0% | 0 | 95 |
| Sempre normal | 0.3 | 0,0% | 0,0% | 0,0% | 0 | 95 |

## Modelo e limiar escolhidos
**XGBoost ponderado, limiar 0.3.** A escolha usou só validação cruzada no treino: maior recall com precisão
mínima de 75,0% (se nenhuma opção atingir o piso, maior F1).

No teste: recall 81,1%, precisão 64,2%, F1 71,6%.

Treinando no passado e testando no futuro: recall 77,0%, precisão 50,9%, F1 61,3%.

## O que o SHAP mostrou
Variáveis de maior peso médio na amostra explicada:

- **V14**: valores baixos tendem a empurrar para fraude
- **V4**: valores altos tendem a empurrar para fraude
- **V12**: valores baixos tendem a empurrar para fraude
- **V10**: valores baixos tendem a empurrar para fraude
- **V11**: valores altos tendem a empurrar para fraude

A amostra tem proporcionalmente mais fraudes e alarmes que a base real. V1 a V28 são componentes de PCA,
então não têm significado de negócio direto.

## Leitura dos resultados
- **Recall alto sozinho engana.** A Logística balanced (limiar 0,5) acha 87,4% das fraudes, mas gera 1.434 alarmes falsos. O XGBoost ponderado (0,3) acha 81,1% com 43.
- **O piso de precisão não se manteve no teste.** Na validação, o modelo escolhido teve recall 84,1% e precisão 76,4%; no teste, 81,1% e 64,2%.
- **Limiar 0,3 contra 0,5 (teste, XGBoost ponderado).** Baixar o limiar pegou 1 fraude a mais e criou 17 alarmes falsos a mais. A escolha foi mantida porque foi feita na validação.
- **Random Forest e XGBoost ficaram muito próximos.** No limiar 0,3, ambos perdem 18 fraudes; a diferença é de 4 alarmes falsos, pouco para afirmar que um é melhor.
- **GridSearchCV pelo recall.** A combinação vencedora chegou a 86,5% de recall na validação, com apenas 28,3% de precisão.
- **Tempo.** Treinando no passado e testando no futuro, o desempenho caiu (F1 de 71,6% para 61,3%).

## Três casos explicados pelo SHAP
Nos gráficos, os valores das variáveis estão padronizados e as contribuições em log-odds.
- **Fraude detectada:** V14, V10 e V12 baixos empurraram fortemente para fraude.
- **Fraude que passou:** apesar de V14 baixo e V4 alto, V11 e V1 puxaram a decisão para normal.
- **Alarme falso:** V14 e V10 baixos pesaram mais que V3, V8 e V2.

## O que fiz além do roteiro
- Modelo "sempre normal" como referência.
- Escolha de modelo e limiar sem olhar o teste.
- Comparação entre peso de classe, undersampling e SMOTE.
- Piso de precisão para o recall não ser o único critério.
- Teste temporal.

## Limitações
A base cobre um período curto, há poucas fraudes no teste (cada uma muda o recall de forma visível)
e não há identificador de cartão para analisar sequências de compras.

## Como executar
Abra `deteccao_fraude.ipynb` no Google Colab e use "Executar tudo".
