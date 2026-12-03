# Resultados e análise de erros

> **Atualização (etapa 9).** A secção 0 é a avaliação atual: modelos D e E, uma só classe, dataset v2/v3. **A demo usa o E.** As secções 1 a 7 são a avaliação original da etapa 6 (modelos A, B e C) e ficam como histórico. Os clips sintéticos foram regenerados com caixas mais variadas, por isso os números de contagem sintética das secções 1 a 7 referem-se aos clips antigos.

## 0. Modelos D e E (etapa 9)

Reproduzir:
```bash
uv run python -m conveyor_counter.evaluate_v2
```
Os dados brutos estão em [`evaluation_v2/`](evaluation_v2/). Os modelos A, B e C têm 3 classes; deles só contam as previsões `box`, porque só se contam caixas: uma caixa que o modelo chama "mala" conta como caixa falhada.

### Deteção (teste da v3: 282 imagens, 407 caixas, 5 fontes)

| Modelo | mAP50 | mAP50-95 | IC 95 % | sem Open Images (= teste da v2) | box_conveyor | count | Glamma | Parcel2D | Open Images |
|---|---|---|---|---|---|---|---|---|---|
| A: só real (v1) | 0,289 | 0,173 | 0,13–0,21 | 0,520 | 0,813 | 0,774 | 0,017 | 0,527 | 0,022 |
| B: + sintético | 0,228 | 0,150 | 0,12–0,19 | 0,455 | 0,849 | 0,834 | 0,000 | 0,411 | 0,019 |
| C: + pseudo-labels | 0,264 | 0,175 | 0,14–0,22 | 0,544 | 0,832 | 0,788 | 0,104 | 0,552 | 0,038 |
| D: v2 | 0,328 | 0,246 | 0,20–0,29 | 0,763 | 0,728 | 0,856 | 0,834 | 0,766 | 0,012 |
| **E: v3** | **0,821** | **0,600** | **0,55–0,66** | **0,796** | **0,877** | 0,845 | 0,803 | **0,771** | **0,502** |

Diferenças emparelhadas em mAP50-95 (bootstrap, mesmas 1000 reamostragens): **E − D = +0,36** [0,31; 0,40], **E − A = +0,43** [0,38; 0,48], D − A = +0,07 [0,04; 0,11]. Todos os intervalos excluem o zero.

**O que isto diz:**
- Cada modelo é bom nas fontes que viu e fraco nas que não viu: o D tem 0,83 no Glamma e 0,01 no Open Images.
- O E é o único razoável em todas as fontes.
- Juntar o Open Images não piorou as fontes de passadeira: sem o Open Images, o E (0,796) fica pelo menos ao nível do D (0,763).
- Nota: os ficheiros `.pt` usam letterbox retangular. O ONNX da demo (letterbox quadrado de 640) dá 0,668 no mesmo teste.

### Contagem nos clips sintéticos (6 cenários, 104 caixas)

| | A | B | C | D | E |
|---|---|---|---|---|---|
| F1 de eventos | 0,562 | 0,675 | 0,412 | **0,784** | 0,757 |
| Contagens a mais (FP) | 1 | 0 | 0 | 0 | 1 |

Recall por tipo de caixa:

| Tipo de caixa | n | A | B | C | D | E |
|---|---|---|---|---|---|---|
| Parcel2D (fotografias reais) | 63 | 0,51 | 0,65 | 0,29 | **0,86** | 0,73 |
| Preta (recolorida) | 30 | 0,03 | 0,07 | 0,00 | 0,13 | **0,53** |
| Resma (dataset 1) | 11 | 0,73 | **0,91** | 0,82 | 0,82 | 0,18 |

- **Os sacos e as garrafas (distratores) quase nunca são contados:** em todos os modelos, o número de contagens a mais é 0 ou 1.
- **O E perde as resmas**, que vêm de uma única fábrica e pesam pouco no treino depois de entrar o Open Images. Em contrapartida, é o único que apanha metade das caixas pretas.
- O D e o E estão próximos no F1 global. Com 104 caixas, a diferença de 0,03 não é conclusiva.

### Contagem nos vídeos reais (contagens à mão em `data/raw/videos/contagens.csv`)

| Vídeo | Real | A | B | C | D | **E** |
|---|---|---|---|---|---|---|
| 332263 (animação 3D) | 2 | 0 | 1 | 2 | 0 | **2** |
| 5370836 (armazém) | 4 | 0 | 1 | 2 | 0 | **4** |
| mixkit-20770 (caixas grandes de perto) | 3 | 3 | 0 | 3 | 0 | **3** |
| 5903898 (triagem de encomendas) | 4 | 4 | 1 | 6 | 3 | 8 |

Os totais escondem erros que se anulam. Por isso, verifiquei frame a frame cada passagem contada pelo E:

| Vídeo | Caixas de cartão contadas | Falhadas | Contagens a mais |
|---|---|---|---|
| 332263 | 2 de 2 | 0 | 0 |
| 5370836 | 3 de 4 | a caixa branca (≈10,5 s) | o saco desportivo (≈15,7 s) |
| mixkit | 3 de 3 | 0 | 0 |
| 5903898 | 4 de 4 | 0 | 4 embalagens embrulhadas em plástico (1 azul, 2 pretas, 1 branca) |
| **Total** | **12 de 13** | **1** | **1 saco + 4 embalagens de plástico** |

- As 4 embalagens de plástico do 5903898 têm forma de caixa. A regra deste projeto, fixada antes de ver os resultados, diz que não contam. Com uma regra "encomenda retangular", seriam acertos. É uma ambiguidade da definição, não um erro visual grosseiro.
- O vídeo 10472351 não tem contagem: as caixas vêm dentro de cestos, há desfocagem forte e saltos de enquadramento, e não há nenhuma linha onde a passagem seja inequívoca.

![C (antigo) e E (novo) nos mesmos frames reais](figures/evaluation_v2/c_vs_e.jpg)

*Linha de cima (mixkit): o E deteta as caixas grandes, mas parte a segunda em várias caixas sobrepostas. Meio (5370836): o E apanha a pilha do fundo e a caixa pequena, mas falha a caixa branca, que o C deteta. Baixo (5903898): os dois detetam as caixas; o C marca os sacos como `bag`.*

### Honestidade sobre o processo
- **Os 4 vídeos reais foram usados para diagnosticar o D.** Foi ao ver o D falhar no mixkit e no 5370836 que decidi juntar o Open Images.
- Para limitar o risco de afinar o modelo ao teste, o E **só muda os dados**: hiperparâmetros, augmentations e seed são os de A a D, e treinei-o uma única vez.
- Mesmo assim, estes 4 vídeos já não são um teste totalmente "cego" para o E. A medida independente é o teste da v3, com 5 fontes e 407 caixas.
- **As caixas "de cenário" (pilhas paradas ao lado da passadeira)** passaram a ser detetadas pelo E e geravam alertas falsos de encravamento. A regra mudou: só há encravamento se um objeto que **já se moveu** parar enquanto os outros andam (`operations.jam_alerts`). Com isso, os exemplos reais ficam sem alertas falsos.

### Limitações que continuam
1. **Caixas brancas lisas em fundo claro** (5370836) e **caixas desfocadas muito próximas** (mixkit) ainda dão deteções falhadas ou partidas.
2. **Embalagens de plástico com forma de caixa** são contadas. Distingui-las exigiria anotar essa classe em imagens reais.
3. **As resmas do dataset 1** perderam recall nos clips sintéticos.
4. **A linha automática da demo** (`auto_line.py`) usa o movimento dos primeiros 4 s. Numa passadeira em S pode atravessar dois troços, por isso a linha manual continua disponível.

---

# Etapa 6 (histórico): modelos A, B e C

Reproduzir:
```bash
uv run python -m conveyor_counter.evaluate                         # mAP + intervalos bootstrap
uv run --group export python -m conveyor_counter.cpu_benchmark      # velocidade em CPU por formato
uv run python -m conveyor_counter.error_analysis                   # contagens reais, domínio, erros
uv run python -m conveyor_counter.count_benchmark                  # contagem nos clips sintéticos (etapa 5)
```
Os dados brutos estão em [`evaluation/`](evaluation/) e [`counting/`](counting/).

## Resumo

| Pergunta | Resposta curta |
|---|---|
| O fine-tuning vale a pena? | **Sim.** O mAP50-95 no teste real passa de 0,09 (COCO, no melhor caso) para 0,80–0,84 |
| Qual é o melhor modelo nas caixas? | **No teste do mesmo domínio, não há diferença estatística** entre A, B e C. Fora do domínio, só o C conta corretamente o vídeo 3D |
| A contagem é fiável? | No sintético, o F1 de eventos fica entre 0,91 e 0,96, com quase zero contagens a mais. Nos vídeos reais, o C conta 4 das 6 caixas: acerta o 332263 (2/2) e subconta o 5370836 (2/4) por domain shift |
| Corre em CPU em tempo real? | **Sim.** O pipeline completo corre a 29 fps em ONNX e a 43 fps em OpenVINO INT8, num vídeo de 30 fps |

## 1. Deteção: mAP no mesmo teste real

Teste real: 26 imagens e 27 caixas, das duas câmaras do dataset 1 e do dataset 2, sem imagens quase iguais às do treino (etapa 3). Todos os modelos foram avaliados com a mesma implementação de mAP (estilo COCO, `supervision`), com confiança 0,001.

| Modelo | mAP50 | mAP50-95 | IC 95 % (bootstrap) |
|---|---|---|---|
| COCO `yolo26n` (baseline)* | 0,114 | 0,088 | 0,053 – 0,171 |
| A: só real | 0,995 | 0,804 | 0,747 – 0,859 |
| B: real + sintético | 0,989 | **0,844** | 0,779 – 0,899 |
| C: B + pseudo-labels | 0,969 | 0,829 | 0,744 – 0,902 |

\* O COCO não tem a classe "caixa". Foi avaliado sem olhar à classe e sem `person`, isto é, qualquer deteção conta como caixa. É o **melhor caso possível** para o baseline, e mesmo assim fica perto de zero.

**As diferenças entre A, B e C não são significativas.** Fiz um bootstrap emparelhado (1000 reamostragens das 26 imagens, as mesmas para todos os modelos):

| Diferença em mAP50-95 | Média | IC 95 % |
|---|---|---|
| B − A | +0,039 | −0,027 a +0,100 |
| C − A | +0,024 | −0,071 a +0,100 |
| C − B | −0,016 | −0,080 a +0,028 |

Todos os intervalos incluem o zero. Com 27 caixas, uma caixa a mais ou a menos muda o mAP em cerca de 2 pontos. **A conclusão honesta é que, neste domínio, os três modelos são equivalentes.** O que os distingue é o comportamento fora do domínio (secções 3 e 4).

**Confirmação com o `val` do Ultralytics** (outra interpolação): A 0,816, B 0,872, C 0,852 de mAP50-95. Os valores são 1 a 3 pontos mais altos, mas a ordem é a mesma.

**Por tamanho:** as 27 caixas do teste real são todas "grandes" na definição COCO (mais de 96² píxeis). Por isso este teste **não mede caixas pequenas**, e são precisamente essas que falham no vídeo 5370836 (secção 4).

### Teste sintético (box / bag / bottle)
52 imagens e 146 objetos colados sobre fundos do teste real ([`evaluation/detection_metrics.csv`](evaluation/detection_metrics.csv)):

| Modelo | mAP50-95 | AP box | AP bag | AP bottle |
|---|---|---|---|---|
| A | 0,264 | 0,792 | 0,000 | 0,000 |
| B | 0,810 | 0,847 | 0,775 | 0,807 |
| C | 0,808 | 0,848 | 0,781 | 0,794 |

O A nunca viu malas nem garrafas, por isso tem AP 0 nessas classes. Entre B e C não há diferença.

Matriz de confusão (confiança 0,25, IoU 0,5; linhas = classe real, colunas = classe prevista):

| | B: box | B: bag | B: bottle | B: falhado | C: box | C: bag | C: bottle | C: falhado |
|---|---|---|---|---|---|---|---|---|
| box | 66 | 4 | 0 | 1 | 67 | 1 | 0 | 3 |
| bag | 0 | 38 | 1 | 1 | 0 | 37 | 1 | 2 |
| bottle | 0 | 0 | 35 | 0 | 0 | 1 | 31 | 3 |
| fundo (falso positivo) | 3 | 2 | 4 | – | 8 | **23** | 5 | – |

**Efeito secundário das pseudo-labels:** o C confunde muito menos caixas com malas (1 contra 4). Em troca, tem **23 falsos `bag` no fundo**, contra 2 no B. O professor (Grounding DINO com o prompt "plastic bag") marcava objetos de fundo como malas, e o aluno aprendeu esse ruído. Como só se contam caixas, isto não afeta a contagem. Afetaria se um dia se quisesse contar malas.

## 2. Erros do C no teste real

Ponto de operação do pipeline: confiança 0,25, IoU 0,5. Resultado: **26 TP, 15 FP, 1 FN** ([`evaluation/real_test_errors.csv`](evaluation/real_test_errors.csv)).

![Erros no teste real](figures/evaluation/real_test_errors.jpg)

*Azul: deteção correta. Vermelho: falso positivo. Amarelo: caixa anotada não detetada. A imagem está recortada à passadeira e as pessoas estão desfocadas (ver secção 6).*

| Tipo de erro | FP / FN | Causa | Afeta a contagem? |
|---|---|---|---|
| Sensor escuro ao lado da passadeira detetado como `bag` | 5 FP | Objeto escuro e retangular, parecido com as malas pretas das pseudo-labels | Não: está parado e não é `box` |
| Pessoa, braço ou pé junto à passadeira detetado como `bag` | 4 FP | Mesmo ruído do professor | Não: não é `box` |
| A mesma caixa detetada como `box` e como `bag` | 1 FP | O modelo dá duas classes ao mesmo objeto, com confiança parecida. O pós-processamento não remove duplicados entre classes diferentes | Não: o track fica com a classe da maioria |
| `bag` sobre um objeto não anotado (câmara B) | 1 FP | Incerto: mala real ou erro | – |
| Resma a entrar no topo da imagem, sem anotação | 1 FP | **Erro de anotação** | – |
| Pilha de resmas anotada como 1 objeto e detetada como 2 | 3 FP + 1 FN (2 imagens) | **Ambiguidade de anotação**: o que é "uma caixa"? | Sim: contaria a mais |

Dos 15 FP, 11 são `bag` (não afetam a contagem de caixas) e 4 vêm de anotação incompleta ou ambígua. **A única caixa "falhada" é a da pilha**: o modelo viu-a, mas como duas.

## 3. Domain shift (qualitativo)

O utilizador decidiu não anotar frames de domínio. Por isso não há mAP fora do domínio. Usei os **frames de teste reservados** (os últimos 30 % de cada vídeo de domínio, 10 por vídeo), que nunca foram usados para treino nem para pseudo-labels. O código calcula o mAP automaticamente se `data/labels/dominio/test` existir.

![Domain shift](figures/evaluation/domain_shift.jpg)

Deteções por frame, com confiança 0,25 ([`evaluation/domain_stats.csv`](evaluation/domain_stats.csv)):

| Vídeo | A box/bag | B box/bag | C box/bag | O que se vê |
|---|---|---|---|---|
| 10472351 (caixas castanhas dentro de caixotes azuis) | 0,0 / 0,0 | 0,0 / 0,5 | 0,0 / 1,1 | **Todos falham.** Os caixotes azuis são detetados como `bag` e as caixas dentro deles não são detetadas. O professor também falhava aqui, por isso o vídeo foi excluído das pseudo-labels |
| 5903898 (encomendas variadas) | 3,0 / 0,0 | 0,8 / 3,0 | 4,1 / 5,3 | O B chama `bag` às caixas castanhas. O C deteta mais caixas e também as malas reais |
| mixkit-20770 (caixa de cartão em primeiro plano, desfocada) | 0,7 / 0,0 | 0,1 / 0,5 | 2,0 / 0,3 | Só o C deteta a caixa em primeiro plano |

**Leitura:**
1. **O A não generaliza:** só viu resmas brancas e verdes, e não chama caixa ao cartão castanho.
2. **O B piora a confusão caixa/mala:** a única referência que tem de "objeto castanho que não é resma" são as malas coladas.
3. **O C é o melhor fora do domínio**, mas com uma ressalva honesta: as pseudo-labels vieram dos primeiros 60 % **destes mesmos vídeos**. Os frames de teste são de outro momento, mas da mesma cena. O teste realmente independente são os vídeos de contagem (secção 4), que nunca foram usados.

## 4. Contagem: erro por vídeo

### Vídeos reais
| Vídeo | A | B | C | Contagem real |
|---|---|---|---|---|
| 332263 (3D, passadeira em S) | 0 (−2) | 1 (−1) | **2 (0)** | 2 |
| 5370836 (armazém) | 0 (−4) | 1 (−3) | **2 (−2)** | 4 |

Entre parênteses está o erro. A contagem real foi feita à mão, frame a frame junto à linha, e confirmada pelo *slit-scan*. Está em `data/raw/videos/contagens.csv`, com notas por objeto. **Regra usada:** conta-se uma caixa se o cartão for visível. Não contam os sacos, o saco desportivo e uma embalagem embrulhada em plástico sem cartão visível (~12,5 s no 5370836). Se essa embalagem contasse, a contagem real seria 5. É um caso de fronteira da definição e não do modelo.

**Erro total nos 2 vídeos (6 caixas): A −6, B −4, C −2.** No 5370836, as duas caixas que o C não conta (a pequena castanha aos ~5 s e a pequena "FRAGILE" aos ~9 s) não são detetadas em nenhum frame. São caixas pequenas e diferentes das do treino (domain shift). Não é um problema do tracking nem da posição da linha. Ver [`counting.md`](counting.md#4-vídeos-reais-verificação-qualitativa).

### Clips sintéticos (ground truth exato; detalhe em `counting.md`)
| Modelo | Real | Contado | TP | FP | FN | F1 eventos |
|---|---|---|---|---|---|---|
| A | 122 | 104 | 103 | 1 | 19 | 0,912 |
| B | 122 | 112 | 112 | 0 | 10 | 0,957 |
| C | 122 | 105 | 103 | 2 | 19 | 0,907 |

Real e sintético ficam separados de propósito. Os clips sintéticos favorecem o B, porque usam o mesmo copy-paste do treino dele. Medem a lógica de tracking e contagem, não a deteção em vídeo real.

## 5. Velocidade em CPU (modelo C)

Máquina: Intel Core i7-13620H (10 núcleos, 16 threads), Windows 11, número de threads por omissão de cada biblioteca. A latência é medida por frame 1080p (pré-processamento, inferência e pós-processamento) em 100 frames, depois de 10 de aquecimento. O "pipeline" é deteção, tracking e contagem, sem escrever vídeo.

| Formato | Tamanho | Latência mediana | p90 | FPS deteção | FPS pipeline | mAP50-95 real | mAP50-95 sint. | Contagem 5370836 |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 5,5 MB* | 34,7 ms | 41,5 ms | 28,8 | 23,5 | 0,829** | 0,808** | 2 |
| ONNX FP32 | 9,9 MB | 29,0 ms | 32,8 ms | 34,4 | 29,0 | 0,862 | 0,821 | 2 |
| OpenVINO FP32 | 10,0 MB | 28,8 ms | 36,9 ms | 34,8 | 29,5 | 0,862 | 0,821 | 2 |
| **OpenVINO INT8** | **3,3 MB** | **18,1 ms** | 22,2 ms | **55,1** | **43,2** | 0,864 | 0,809 | 2 |

\* O `.pt` do Ultralytics guarda os pesos em FP16. Em memória, e durante a inferência, são FP32.
\*\* **O mAP do PyTorch não difere por causa da exportação.** O PyTorch acrescenta só o enchimento necessário para chegar a um múltiplo de 32 (imagem retangular), enquanto os modelos exportados têm entrada fixa de 640×640. Testei o PyTorch com entrada quadrada (`rect=False`) e deu **exatamente 0,862**, o mesmo valor do ONNX. A exportação FP32 não perde nada.

**Leitura:**
- **INT8 dá 1,6× mais velocidade e 3× menos tamanho.** O custo é −0,012 de mAP no sintético e nada no real (dentro do ruído). A contagem fica igual.
- ONNX e OpenVINO FP32 têm a mesma velocidade neste CPU. O OpenVINO só ganha com INT8.
- **Tempo real:** o vídeo tem 30 fps. O PyTorch não chega lá (23,5 fps), o ONNX fica no limite (29) e o INT8 passa com folga (43).
- **Escolha para a demo: ONNX FP32.** O ONNX Runtime funciona em qualquer CPU, incluindo o servidor do Streamlit Cloud, que não é necessariamente Intel. A demo processa clips gravados de até 15 s, por isso não precisa de tempo real estrito. Numa máquina Intel em produção, usaria OpenVINO INT8.

## 6. Privacidade nas figuras
- O dataset 1 mostra trabalhadores. O detetor de pessoas (COCO `yolo26s`, confiança 0,15, margem de 15 %) **falha pessoas meio escondidas atrás dos corrimões**. Vi isto ao inspecionar as imagens, por isso a desfocagem sozinha não chega.
- Solução: como a câmara A é fixa, as figuras publicadas são **recortadas à zona da passadeira** e só depois desfocadas. Sobra no máximo um antebraço ou um pé, que não identificam ninguém. As imagens da câmara B (quase só pessoas) e as do dataset 2 (marca de terceiros) **nunca** são publicadas.
- Os frames de domínio (Pexels e Mixkit) passam pela mesma desfocagem. Nos frames escolhidos não aparecem pessoas.

## 7. Limitações e o que faria a seguir
1. **O teste real é pequeno** (27 caixas, todas grandes). Por isso as diferenças entre modelos não são significativas e não há medição em caixas pequenas. O passo seguinte com mais impacto seria anotar cerca de 100 frames de domínio com caixas pequenas: isso mediria o domain shift e corrigiria a subcontagem do 5370836.
2. **As pseudo-labels trazem ruído para a classe `bag`.** Podia-se usar um limiar mais alto só para `bag`, ou verificar à mão uma amostra das pseudo-labels.
3. **Ambiguidade na anotação de caixas empilhadas.** É preciso uma regra explícita, por exemplo "uma pilha que se move junta é um objeto", aplicada ao treino, ao teste e à contagem.
4. A velocidade foi medida numa só máquina, ligada à corrente. Um portátil na bateria ou um servidor partilhado darão outros números.
