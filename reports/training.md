# Etapa 4: fine-tuning do YOLO26n

Reproduzir:
```bash
uv run python -m conveyor_counter.train --data real    # experiência A
uv run python -m conveyor_counter.train --data mixed   # experiência B
uv run python -m conveyor_counter.plot_training
```

## Configuração (igual nas duas experiências)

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

## Ficheiros
- Pesos: `models/yolo26n_real.pt`, `models/yolo26n_mixed.pt` (fora do Git).
- Curvas e matrizes de confusão: `reports/training/<run>/`. Não se copiam os mosaicos de batch do Ultralytics, porque mostram os trabalhadores sem desfocagem.
