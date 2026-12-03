# Etapa 5: tracking, contagem e alertas operacionais

Reproduzir:
```bash
uv run python -m conveyor_counter.synthetic_clips          # gera os 6 clips sintéticos + ground truth
uv run python -m conveyor_counter.count_benchmark          # 3 modelos x 6 cenários + alertas + linha
uv run python -m conveyor_counter.pipeline --video data/raw/videos/contagem/<ficheiro>.mp4
```

## 1. Pipeline

```
frame -> YOLO26n (deteção) -> ByteTrack (IDs) -> ponto de ancoragem -> LineCounter -> eventos
                                                                    \-> posições -> operations (estatísticas + alertas)
```

| Peça | Escolha | Porquê |
|---|---|---|
| Tracker | ByteTrack do Ultralytics (`configs/bytetrack.yaml`) | O `supervision` 0.32 deixou de incluir o ByteTrack. O ByteTrack aproveita também as deteções de baixa confiança para manter IDs, o que ajuda em caixas parcialmente tapadas. Não usa modelo de *re-identification* de aparência (o DeepSORT usa). A alternativa no Ultralytics, o BoT-SORT, acrescenta compensação do movimento da câmara, o que é desnecessário com câmara fixa e custa tempo de CPU |
| `track_buffer` | 45 frames (1,5 s) | Mantém o ID de uma caixa que desaparece durante pouco tempo (oclusão) |
| Ponto de ancoragem | centro da base da caixa | É o ponto que toca na passadeira, por isso a perspetiva desloca-o menos do que o centro da caixa |
| Contagem | `LineCounter` próprio (`counting.py`) e não o `LineZone` do supervision | O `LineZone` conta todas as passagens nos dois sentidos. Uma caixa que recua e volta a passar seria contada duas vezes |

Regras do `LineCounter`, todas com teste em `tests/test_counting.py`:
1. Cada ID conta **no máximo uma vez**, por isso paragens, recuos e tremores não somam contagens.
2. Só conta o **sentido** configurado, dado por um ponto a jusante da linha.
3. **Histerese:** o ponto tem de ficar 3 frames seguidos do outro lado antes de a passagem ser confirmada, porque as caixas tremem alguns píxeis em cima da linha.
4. **Classe por voto maioritário** ao longo de todo o track, porque o detetor às vezes alterna entre box e bag no mesmo objeto.
5. A passagem só conta se acontecer **dentro do segmento** e não no prolongamento da linha.

### Linha em cada vídeo real (`configs/lines.yaml`)
- **332263 (passadeira em S, 3D):** a linha está no troço reto de baixo. Nas curvas as caixas rodam, por isso a caixa delimitadora e o ponto de ancoragem saltam. Além disso, uma linha numa curva do S seria atravessada por dois troços diferentes da passadeira.
- **5370836 (armazém):** a linha fica à direita da pilha de caixas estática. Se a linha passasse sobre a pilha, as caixas paradas ficariam perto dela e podiam gerar falsas passagens.

## 2. Avaliação nos clips sintéticos (ground truth exato)

Foram gerados 6 clips de 40 s, com uma dificuldade cada. Os objetos são recortes do split de **teste**, que o detetor nunca viu, colados numa passadeira desenhada. Como somos nós a mover os objetos, sabemos o frame exato em que cada caixa passa a linha.

A avaliação é **ao nível do evento** (`count_eval.match_events`): cada contagem prevista é emparelhada com uma passagem real a menos de 0,5 s. Assim, uma caixa perdida e uma contagem fantasma não se anulam no total.

F1 por cenário (a tabela completa, com TP/FP/FN, está em [`counting/synthetic_scores.csv`](counting/synthetic_scores.csv)):

| Cenário | Real | A (real) | B (real + sintético) | C (B + pseudo-labels) |
|---|---|---|---|---|
| normal | 20 | 0,947 | **0,974** | 0,919 |
| encostadas (0–12 px entre caixas) | 41 | 0,935 | **0,975** | 0,950 |
| distratores (40 % malas e garrafas) | 11 | **1,000** | **1,000** | **1,000** |
| paragens (2 × 4 s) | 15 | **0,966** | 0,929 | 0,846 |
| oclusão (pilar junto à linha) | 19 | 0,571 | **0,848** | 0,710 |
| recuo (2 × 1 s para trás) | 16 | **1,000** | **1,000** | 0,968 |
| **Total** (TP / FP / FN) | 122 | 0,912 (103/1/19) | **0,957** (112/0/10) | 0,907 (103/2/19) |

**O que a lógica de contagem resolve:** quase não há contagens a mais. Em 321 contagens nos três modelos há apenas 3 falsos positivos. Recuos e paragens **nunca** geraram contagens duplicadas, e nenhuma mala ou garrafa foi contada como caixa.

### Análise de erros
Para cada caixa perdida, vi que tracks existiam perto da linha nesse instante:

1. **Caixa classificada como mala.** Foram 2 das 3 falhas do C no "normal" e 3 das 4 no "paragens". O track existe e atravessa a linha, mas o voto maioritário dá `bag`, por isso não é contado. É um erro do detetor e não do tracking. Nas paragens o problema agrava-se: a caixa fica parada vários segundos e todos esses frames entram na votação.
2. **ID perdido atrás do pilar.** Responde por 6 das 8 falhas do C na oclusão. O pilar está imediatamente antes da linha. A caixa desaparece, a caixa delimitadora encolhe ao entrar e sair do pilar, e o ByteTrack cria um **ID novo que nasce já depois da linha**. Nenhum track viu os dois lados, por isso a passagem fica invisível.
3. **Caixas encostadas fundidas.** Duas caixas coladas são detetadas como uma só caixa grande, que conta uma vez.

### A posição da linha importa mais do que o modelo
Mesmo clip de oclusão, com a linha afastada do pilar (os tempos reais foram deslocados de forma exata, porque a velocidade é constante). Dados em [`counting/oclusao_line_sweep.csv`](counting/oclusao_line_sweep.csv).

| Linha | A | B | C |
|---|---|---|---|
| x = 640 (encostada ao pilar) | 0,571 | 0,848 | 0,710 |
| x = 560 (25 px depois do pilar) | 0,914 | 0,973 | 0,919 |
| x = 480 (105 px depois do pilar) | 0,914 | **1,000** | 0,944 |

**Regra de configuração:** a linha deve ficar num sítio onde as caixas estejam inteiras e visíveis durante alguns frames dos dois lados, longe de oclusões, curvas e zonas onde as caixas ficam paradas. É mais barato mudar uma linha num YAML do que treinar outro modelo. Por isso o problema fica resolvido com uma regra documentada e não com mais código, por exemplo para juntar tracks partidos.

### Porque é que B ganha aqui e C nos vídeos reais
Os clips são feitos com a **mesma técnica de copy-paste** dos dados sintéticos de treino do B. Para o B, estes clips são parecidos com o treino. Para o C, que aprendeu também com frames reais auto-anotados, são menos parecidos. Por isso este benchmark mede bem a **lógica de tracking e contagem**, que é a mesma nos três modelos, mas favorece o B na deteção. Nos vídeos reais (secção 4 e etapa 4) a ordem inverte-se, e a demo usa o **C**.

## 3. Estatísticas e alertas operacionais (`operations.py`)

| Alerta | Como é detetado |
|---|---|
| **Linha parada** | Todos os objetos visíveis estão parados (deslocam-se menos de 5 px durante pelo menos 2 s). É visto na imagem, por isso funciona mesmo que alguma caixa não seja contada |
| **Encravamento** | Um objeto está parado enquanto os outros continuam a mexer-se |
| **Sem passagens** | Nada contado durante mais de 3 × o intervalo mediano entre caixas, que é um limiar que se adapta a cada linha. O intervalo antes da primeira caixa é ignorado. É um **sintoma** (pode ser passadeira vazia ou caixas não detetadas) e não um diagnóstico |
| **Abrandamento** | Uma janela com contagem abaixo do limite inferior de uma carta de controlo c (c ± 3√c, modelo de Poisson) |

Resultado com o modelo C ([`counting/synthetic_ops.csv`](counting/synthetic_ops.csv)):
- **paragens:** foram detetadas as paragens **10,0–14,0 s e 25,0–29,0 s**, exatamente as que foram simuladas. A disponibilidade estimada é **0,798**, para um valor real de 0,800.
- **recuo** (recuos de 1 s) e restantes cenários: **nenhum falso alarme** de paragem ou encravamento.
- **oclusão:** há dois alertas de "sem passagens", provocados pelas caixas perdidas no pilar. É precisamente por isto que "sem passagens" é mostrado como sintoma e a paragem é detetada a partir do movimento.
- **Abrandamento:** não dispara em nenhum clip, e isso é esperado. O limite inferior da carta c só é maior que 0 quando cada janela tem em média mais de 9 caixas (c > 9). A ~25 caixas/min, isso exige janelas de pelo menos ~22 s (`min_window_s`). Clips de 40 s não têm janelas suficientes para estimar a linha de base. Na demo, a janela é calculada a partir do ritmo da linha, em vez de ser escolhida à mão.

Outras estatísticas calculadas: total, caixas/min, intervalo médio e desvio entre caixas (regularidade) e tempo de passagem mediano, isto é, quanto tempo cada caixa está visível (indicador da velocidade da passadeira).

## 4. Vídeos reais (verificação qualitativa)

| Vídeo | Contagem (C) | Verificação | Notas |
|---|---|---|---|
| 332263 (3D, S) | 2 (1,9 s e 4,5 s) | Uma imagem *slit-scan* da coluna da linha mostra **2** passagens (~1,8 s e ~4,3 s) | Correto. A e B contam 0 e 1 |
| 5370836 (armazém) | 2 (1,4 s e 10,6 s) | Contagem manual: **4** caixas de cartão. Não conta uma embalagem embrulhada em plástico sem cartão visível | **Subcontagem.** A e B contam 0 e 1 |

Um *slit-scan* junta a coluna de píxeis da linha de todos os frames numa só imagem: cada objeto que passa aparece uma vez, com a posição ao longo do tempo. Serve para contar passagens a olho sem ver o vídeo frame a frame. A contagem oficial, feita à mão frame a frame com notas por objeto, está em `data/raw/videos/contagens.csv`.

**Porque falha no 5370836:** vi os frames anotados nos instantes das passagens. As caixas perdidas (uma caixa pequena aos ~5 s e outra caixa pequena com etiqueta vermelha aos ~9 s) **não são detetadas em nenhum frame**. Não é um problema do tracking nem da linha: as caixas são pequenas e diferentes das do treino (*domain shift*). Baixar a confiança de 0,25 para 0,10 não muda a contagem em nenhum modelo. Não afinei limiares neste vídeo: são 17 s e seria otimizar no conjunto de teste.

## 5. Velocidade
Na RTX 4060, o pipeline completo (deteção, tracking, desenho e escrita do vídeo 1080p) corre a ~19–20 fps. A velocidade em CPU (PyTorch, ONNX e OpenVINO) é medida na etapa 6.

## 6. Limitações
- Os clips sintéticos são mais fáceis do que a realidade em textura e iluminação, e favorecem o modelo B (ver acima). Medem a **lógica**, não a qualidade da deteção em vídeo real.
- Há só 2 vídeos reais curtos, por isso não há números estatisticamente fiáveis em dados reais.
- A tolerância de 0,5 s no emparelhamento de eventos é adequada a esta velocidade de passadeira. Em passadeiras muito rápidas teria de ser menor.
- Cada cenário tem uma só seed. Os resultados são determinísticos (duas execuções deram números iguais), mas outra seed dá outra sequência de objetos.
