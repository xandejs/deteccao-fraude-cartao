# Detecção de fraude em cartão de crédito

Notebook: [deteccao\_fraude.ipynb](deteccao_fraude.ipynb)


## O problema

Só 0.167% das transações são fraude. Responder "normal" para tudo dá 99.83% de acurácia no teste e recall zero. A avaliação usa recall, precisão e F1 da classe de fraude, além da curva de precisão e recall.

Base (lida por link, não versionada): https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv


Preparação dos dados
---

* Remoção de 1081 linhas duplicadas antes da divisão.
* `log1p` do valor e ciclo de 24 h a partir de `Time`.
* Divisão 80/20 com `stratify`.
* `StandardScaler` e reamostragem dentro do Pipeline, sem vazamento para o teste.


Comparação entre os modelos (teste, limiar 0,5)
---

||Recall|Precisão|F1|PR-AUC|Fraudes pegas|Fraudes perdidas|Alarmes falsos|
|-|-:|-:|-:|-:|-:|-:|-:|
|Sempre normal|0|0|0|0.0017|0|95|0|
|Logística (baseline)|0.5895|0.8485|0.6957|0.6963|56|39|10|
|Logística balanced|0.8737|0.0547|0.103|0.681|83|12|1434|
|Random Forest balanced|0.7474|0.8875|0.8114|0.7675|71|24|9|
|XGBoost ponderado|0.8105|0.7404|0.7739|0.8142|77|18|27|

**Leitura:** a Logística balanced tem o maior recall (87%), mas gera 1.434 alarmes falsos para pegar 83 fraudes. O Random Forest tem o melhor F1 e a melhor precisão no limiar 0,5, porém deixa passar 24 fraudes. O XGBoost ficou no meio, com 81% de recall, 27 alarmes falsos e a maior PR-AUC desta tabela. Recall sozinho não basta para escolher.


Undersampling e oversampling
---

||Recall|Precisão|F1|PR-AUC|Fraudes pegas|Fraudes perdidas|Alarmes falsos|
|-|-:|-:|-:|-:|-:|-:|-:|
|Logística + undersampling|0.8737|0.0498|0.0942|0.5744|83|12|1584|
|Logística + SMOTE|0.8737|0.0521|0.0983|0.6825|83|12|1510|
|XGBoost + undersampling|0.8632|0.0506|0.0955|0.7005|82|13|1540|
|XGBoost + SMOTE|0.8421|0.3883|0.5316|0.8227|80|15|126|

**Leitura:** nas quatro combinações o recall fica entre 84% e 87%. A diferença está no custo: o XGBoost + SMOTE gerou 126 alarmes falsos, contra mais de 1.500 nas outras. Ele também teve a maior PR-AUC no teste (0,8227), mas não estava entre os candidatos ao modelo final, escolhido só com o treino. Vale avaliar em uma próxima rodada.

## Limiar de decisão

Modelo final: **XGBoost ponderado**, escolhido pela PR-AUC no treino. Limiar: **0.30**, pela regra de maior recall com precisão de pelo menos 75% no treino.

||Recall|Precisão|F1|PR-AUC|Fraudes pegas|Fraudes perdidas|Alarmes falsos|
|-|-:|-:|-:|-:|-:|-:|-:|
|limiar 0.30|0.8421|0.6202|0.7143|0.8142|80|15|49|
|limiar 0.50|0.8105|0.7404|0.7739|0.8142|77|18|27|

**Leitura:** baixar o limiar de 0,5 para 0,3 pegou 3 fraudes a mais e criou 22 alarmes falsos a mais. No teste, a precisão com 0,30 foi de 62%, abaixo do mínimo de 75% que a regra usou no treino (onde chegou a 78%). Ou seja, a regra não garante essa precisão em dados novos. Se revisar um alerta custar caro, 0,5 é uma opção defensável.

GridSearchCV do Random Forest (critério recall): `{'modelo\_\_max\_depth': 6, 'modelo\_\_min\_samples\_leaf': 10}`

Na validação cruzada, `max\_depth=6` teve o maior recall (0,839), com precisão de 0,69. Já `max\_depth=10` com `min\_samples\_leaf=10` perdeu pouco recall (0,823) e subiu a precisão para 0,84. Escolher só pelo recall tem esse custo.


O que o SHAP mostrou
---

Variáveis com maior peso médio na amostra explicada: V14, V4, V12, V10, V11.

* **Fraude detectada:** V14 (aumentou o risco), V10 (aumentou o risco), V12 (aumentou o risco).
* **Alarme falso:** V14 (aumentou o risco), V10 (aumentou o risco), V3 (reduziu o risco).
* **Fraude perdida:** V11 (reduziu o risco), V14 (aumentou o risco), V4 (aumentou o risco).

No gráfico geral do SHAP, valores **baixos de V14, V12 e V10** e valores **altos de V4** tendem a empurrar a previsão para fraude.

Na fraude perdida (probabilidade 0,127, abaixo do limiar), V14 e V4 apontavam para fraude, mas V11 puxou a previsão para o lado contrário.

A amostra inclui todas as fraudes e alertas do teste, então não representa a proporção real. As variáveis V são componentes de PCA e não têm significado de negócio conhecido.


O que mudei em relação ao roteiro
---

* Removi duplicatas antes de separar treino e teste.
* Coloquei a padronização dentro do Pipeline, ajustada só no treino.
* Escolhi modelo e limiar com previsões out-of-fold do treino, sem olhar o teste.
* Além do limiar 0,3, apliquei uma regra com precisão mínima.
* Comparei undersampling e SMOTE e levei o Random Forest para o Pipeline.


Limitações
---

A base cobre cerca de dois dias e não identifica o cartão, então não há variáveis de comportamento por cliente. A divisão é aleatória; em produção, o ideal é validar em um período posterior ao do treino.

