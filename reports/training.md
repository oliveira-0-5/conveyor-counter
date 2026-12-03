# Etapa 4: fine-tuning do YOLO26n

Reproduzir:
```bash
uv run python -m conveyor_counter.train --data real    # experiência A
uv run python -m conveyor_counter.train --data mixed   # experiência B
uv run --group teacher python -m conveyor_counter.autolabel   # pseudo-labels para C
uv run python -m conveyor_counter.train --data pseudo  # experiência C
uv run python -m conveyor_counter.train --data v2      # experiência D (uma classe, dataset v2)
uv run python -m conveyor_counter.train --data v3      # experiência E (v2 + Open Images)
uv run python -m conveyor_counter.plot_training
```

## Configuração (igual nas três experiências)

| | Valor | Porquê |
|---|---|---|
| Modelo | `yolo26n`, a partir dos pesos COCO | *Transfer learning*: o backbone já conhece formas e texturas; com cerca de 140 imagens reais, treinar de raiz não funcionaria. O nano cabe no limite de 1 GB da demo e corre em CPU |
| Épocas / paciência | 100 / 25 | Pára se o mAP50-95 de validação não melhorar em 25 épocas. Guarda a melhor época, não a última |
| Imagem / batch | 640 px / 16 | Por omissão do YOLO; cabe nos 8 GB da RTX 4060 |
| Seed | 42, `deterministic=True` | Reprodutível (algumas operações CUDA continuam a não ser 100 % determinísticas) |
| Augmentation do Ultralytics | HSV (cor e brilho), escala ±50 %, translação, rotação ±10°, espelho horizontal, *mosaic* | Luz e ângulos diferentes dos do treino |
| Augmentation extra (Albumentations) | Desfocagem de movimento (p=0,2), desfocagem gaussiana (p=0,1), compressão JPEG (p=0,2) | Passadeiras em movimento e artefactos de vídeo; o Ultralytics sozinho só desfoca com p=0,01 |
| `close_mosaic` | Últimas 10 épocas sem *mosaic* | Ajuste final em imagens completas, como as que o modelo vai ver |

Tempo de treino na RTX 4060: **A: 3,7 min** (94 épocas) · **B: 11 min** (100 épocas).

## Curvas

![Curvas de treino](figures/training_curves.png)

### A: só real
- **Convergência:** o mAP50-95 de validação sobe depressa até à época ~40 e estabiliza em **0,82–0,84** a partir da época ~60. O melhor valor (0,837) é na época 69. A paragem antecipada termina o treino na época 94.
- **Sobreajuste: não há sinal claro.** As perdas de treino e de validação descem juntas até ao fim, e a de validação estabiliza sem subir.
- **A queda brusca da perda de treino na época ~90 não é sobreajuste.** Coincide com o fim do *mosaic* (`close_mosaic`): sem mosaicos, as imagens de treino ficam mais fáceis e a perda de treino baixa. A de validação não acompanha a queda, mas também não sobe.
- **As curvas de validação são muito irregulares**, porque a validação é pequena (39 imagens, 47 caixas): uma caixa a mais ou a menos muda o resultado em cerca de 2 pontos. Este ruído também se vai notar no teste.

### B: real + sintético
- **Convergência:** estabiliza em ~0,70–0,75. O melhor valor (0,747) é na época 78.
- **Sobreajuste ligeiro a partir da época ~60:** a perda de treino continua a descer, mas a de validação estabiliza e depois sobe ligeiramente (0,68 → 0,76). Com o fim do *mosaic*, o mAP de validação cai de 0,74 para 0,70. Uma explicação provável: o modelo começa a decorar os recortes concretos colados, que se repetem entre imagens (122 sacos e 43 garrafas no treino). **Como se guarda a melhor época (78) e não a última, o modelo final não é afetado.**
- **O mAP de B não é comparável com o de A,** porque a validação de B também tem imagens sintéticas com sacos e garrafas, que são mais difíceis. Por classe, na melhor época:

| Classe | Validação de B | mAP50 | mAP50-95 |
|---|---|---|---|
| `box` | real + sintético | 0,936 | 0,797 |
| `bag` | só sintético | 0,894 | 0,748 |
| `bottle` | só sintético | 0,830 | 0,701 |

**Qual é melhor nas caixas?** Isso decide-se na etapa 6, no mesmo teste real para A e B. Os 0,83 de A são valores **dentro do domínio**: as mesmas duas câmaras do treino. Não se esperam valores destes nos vídeos de contagem.

### C: B + pseudo-labels de vídeos de domínio
**Porquê:** nos vídeos de contagem, o B confundia caixas de cartão castanho com sacos. Os recortes colados de caixas são todos resmas brancas do dataset 1, e não há cartão castanho no treino. Em vez de anotar à mão, usei *knowledge distillation*. Um modelo grande de vocabulário aberto, o **Grounding DINO tiny** (Apache-2.0), anota frames dos vídeos de domínio a partir de texto ("cardboard box", "plastic bag", ...). O YOLO26n treina com essas anotações e continua rápido o suficiente para CPU. O processo está descrito em `dataset.md`, secção 8.

- **Convergência:** a melhor época é a 31, e a paragem antecipada termina o treino na época 56. Converge mais cedo do que A e B porque há mais imagens por época.
- **mAP50-95 de validação: 0,770 no total e 0,837 na classe `box`**. A validação é a mesma de B (real + sintético), por isso o número é comparável com o de B e não com o de A. As pseudo-labels não entram na validação nem no teste, porque são ruidosas e mediriam o professor e não o aluno.
- **Efeito nos vídeos de contagem**, onde está a diferença que interessa: no vídeo 3D (332263), que só tem caixas, o C dá 87 deteções `box` e 1 `bag`, contra 60 e 41 no B. No 5370836, as deteções `box` sobem de 19 para 67 nos mesmos 52 frames amostrados. As caixas castanhas passam a ser `box`. Continuam a falhar caixas pequenas e distantes, e a porta preta é detetada como `bag` (está parada, por isso não afeta a contagem). Ver `counting.md`.
- **Riscos:** os erros do professor passam para o aluno. Mitigações: excluí o vídeo 10472351, onde o professor errava muito; retirei o prompt "bottle", que gerava falsas garrafas; e usei filtros de confiança, tamanho e NMS independente da classe. **A demo usa o C.**

### D e E: uma só classe, só imagens reais (dataset v2 e v3)
**Porquê:** o C chamava "mala" a caixas de cartão castanhas num vídeo novo, e corria mal nos outros vídeos reais. A causa estava nos dados (`dataset.md`, secção 9): havia mais exemplos sintéticos e pseudo-labels de "mala" do que caixas de cartão reais. O D e o E têm só a classe `box` e treinam só com imagens reais.

**Configuração igual à de A, B e C**, incluindo as mesmas augmentations, seed e paciência. Assim, as diferenças vêm dos dados e não de afinações feitas depois de ver os resultados.

| | Dados de treino | Épocas | Melhor época | mAP50-95 de validação | Tempo (RTX 4060) |
|---|---|---|---|---|---|
| D | v2: datasets 1 e 2, Glamma, Parcel2D (683 imagens, 1125 caixas) | 75 (paragem antecipada) | 50 | 0,856 | 18 min |
| E | v3: v2 + 1200 fotografias "Box" do Open Images (1883 imagens, 3650 caixas) | 100 | 84 | 0,787 | 61 min |

- **Os dois mAP de validação não são comparáveis:** a validação da v3 inclui fotografias do Open Images, que são mais difíceis e variadas.
- **D:** a perda de validação desce até à época ~50 e depois sobe ligeiramente (0,57 → 0,67), um sinal de sobreajuste leve. Fica a melhor época, a 50.
- **E:** ainda melhorava perto do fim. A melhor época é a 84, e a perda de validação está praticamente estável nas últimas épocas (0,67 → 0,69). Com mais épocas talvez ganhasse um pouco, mas mantive as 100 para a comparação com o D ser justa.
- **Porque existe o E:** o D foi excelente no teste da v2, mas não encontrou nenhuma caixa em dois vídeos reais (`resultados.md`, secção 0). O E testa a hipótese de que faltava variedade de cenas, juntando só dados. **A demo usa o E.**

Curvas: `reports/training/yolo26n_v2/` e `reports/training/yolo26n_v3/`.

## Ficheiros
- Pesos: `models/yolo26n_real.pt`, `models/yolo26n_mixed.pt`, `models/yolo26n_pseudo.pt`, `models/yolo26n_v2.pt` e `models/yolo26n_v3.pt` (fora do Git). O `models/yolo26n_v3.onnx` da demo está no Git.
- Curvas e matrizes de confusão: `reports/training/<run>/`. Não se copiam os mosaicos de batch do Ultralytics, porque mostram os trabalhadores sem desfocagem.
