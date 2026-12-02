# Etapa 2: baseline sem treino (YOLO26 pré-treinado em COCO)

**Pergunta:** um detetor genérico, sem fine-tuning, chega para encontrar as caixas?

**Método:** `yolo26n` e `yolo26s` com os pesos COCO, 1 em cada 10 frames dos dois vídeos de contagem, limiar de confiança 0,10 (baixo de propósito, para ver também o que o modelo *quase* deteta). O COCO não tem classe "caixa", por isso regista-se a classe atribuída a cada deteção.

Reproduzir: `uv run python -m conveyor_counter.baseline --model yolo26n.pt --step 10`

## Resultados

| Vídeo | Caixas visíveis por frame | yolo26n (conf ≥ 0,25) | yolo26s (conf ≥ 0,25) |
|---|---|---|---|
| 332263 (3D) | ≈ 12 | 6 deteções `suitcase` em 16 frames (≈ 3 % das caixas) | 0 caixas; deteta a passadeira como `train`/`bench` |
| 5370836 (real) | 4–10 na passadeira | caixas repartidas por `microwave`, `suitcase`, `refrigerator`, `tv`, `handbag` | idem, com mais falsos positivos |

Contagens completas: `reports/baseline/summary_*.csv` e `detections_*.csv`.
Exemplos: `reports/figures/baseline/`.

## Acertos
- Caixas grandes e isoladas no vídeo real (`microwave` 0,86 para a caixa branca; `suitcase` 0,48 para a caixa com etiqueta vermelha).
- Sacos e a mochila preta (`handbag`, `backpack`, `suitcase`): estão mais próximos das classes do COCO.

## Falhas
1. **Falsos negativos massivos no vídeo 3D:** caixas de cartão idênticas sobre fundo branco quase nunca são detetadas.
2. **Classes incoerentes:** a mesma caixa muda de classe entre frames (`microwave` → `suitcase` → `refrigerator`). Um tracker que filtrasse por classe perderia o ID.
3. **Falsos positivos:** a porta preta e a grade lateral aparecem como `refrigerator`/`tv`; a passadeira inteira como `bench`/`train`.
4. **O modelo maior não resolve:** o `yolo26s` é pior no vídeo 3D. O problema não é capacidade, é a classe não existir no treino.
5. A pilha de caixas paradas ao fundo quase nunca é detetada. Aqui isso ajuda, mas um modelo afinado vai detetá-las, e a contagem terá de as ignorar (linha só sobre a passadeira).

## Conclusão
O baseline não serve para contar: recall muito baixo, classes instáveis e falsos positivos estruturais. **O fine-tuning com uma classe `box` justifica-se.** Fica este baseline como referência para a etapa 6 (mAP antes vs depois).
