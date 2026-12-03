# Etapa 3: preparação do dataset

Reproduzir:
```bash
uv run python -m conveyor_counter.prepare_dataset        # datasets Roboflow -> data/processed/boxes
uv run python -m conveyor_counter.extract_domain_frames  # vídeos de domínio -> data/frames/dominio
```

## 1. O que há nos dados

| | Dataset 1: box_conveyor | Dataset 2: count |
|---|---|---|
| Origem | 2 câmaras de videovigilância de uma fábrica de papel | 1 vídeo promocional de um fabricante de balanças, editado com 4 planos |
| Imagens no export | 193 | 71 (27 frames × cerca de 3 cópias com brilho alterado) |
| Classes originais | 6 marcas de resma (`jk_alpha`, `jk_xerox`, …) | `boxes` |
| Formato das anotações | **Maioritariamente polígonos** (segmentação) | Retângulos |
| Caixas por imagem (média / máx.) | 1,19 / 4 | 1,38 / 2 |
| Área da caixa (mediana, % da imagem) | 11 % | 12,5 % |
| Pessoas visíveis | Sim, trabalhadores em quase todas as imagens | Não |

Todas as classes de origem passam a ser `box` (id 0 em `classes.py`). As classes `bag` e `bottle` ficam definidas desde já, para os IDs serem estáveis, mas só vão ter exemplos com os dados sintéticos e os frames de domínio.

## 2. Problemas encontrados e decisões

| Problema | Como foi detetado | Decisão |
|---|---|---|
| A maioria das anotações são polígonos e não retângulos | A primeira versão marcava 133/193 imagens como "duplicadas" (polígonos ignorados → imagens sem caixas → todas "iguais") | Cada polígono passa ao retângulo mínimo que o contém. Há teste |
| Com câmara fixa, o hash da imagem inteira mede o fundo | Pares à distância 2 tinham caixas **diferentes** | Duplicados detetados pelas **anotações**; fugas verificadas pelo **hash dos recortes** de cada caixa |
| Frames quase iguais (passadeira parada) | Mesmas caixas na mesma posição, com segundos de diferença no relógio da câmara | 15 imagens removidas (IoU ≥ 0,85 com uma imagem já mantida do mesmo grupo) |
| Cópias de brilho pré-geradas no dataset 2 | Nomes dos ficheiros: o mesmo frame de origem 3 vezes | Fica uma por frame (mesma regra de duplicados). A augmentation é feita no treino |
| A mesma caixa física em dois grupos | O hash dos recortes ligou blocos de tempo diferentes | Grupos fundidos: `cam_a_g05`+`g06` e `count_shot_b`+`c` |
| Cliques acidentais (caixas de 1–2 px) | Estatística de área: mínimo ≈ 0 | 6 caixas removidas (lado < 0,5 % da imagem) |
| A divisão original do Roboflow tinha fugas | Recortes do teste/validação quase iguais a recortes do treino | Nova divisão por grupos (abaixo) |

## 3. Critério da divisão

1. **Grupo = um "momento" de uma câmara.**
   - Dataset 1: frames seguidos com menos de 30 frames (cerca de 1 s) de intervalo, ou capturas de ecrã com menos de 30 s de intervalo, pertencem ao mesmo grupo.
   - Dataset 2: um grupo por plano de câmara, definido à vista. A deteção automática de cortes falhou: dentro do mesmo plano havia saltos de 79 e um regresso a um ângulo anterior dava 118.
2. Os grupos que partilham uma caixa quase idêntica fundem-se.
3. Os **grupos inteiros** são distribuídos por treino/validação/teste (alvo 70/15/15), **separadamente por câmara**. O algoritmo é guloso, com seed 42: grupos maiores primeiro, cada um para o conjunto mais abaixo do alvo.

| | Treino | Validação | Teste |
|---|---|---|---|
| Imagens | 139 (68 %) | 39 (19 %) | 26 (13 %) |
| Caixas | 171 | 47 | 27 |
| … do dataset 1 | 150 | 38 | 23 |
| … do dataset 2 | 21 | 9 | 4 |

Com tão poucos grupos (16 no total), os rácios não podem ser exatos: um grupo de 73 imagens não se pode partir.

## 4. Verificação de fugas

Para cada caixa da validação e do teste, procurou-se a caixa do treino com o recorte mais parecido (dHash, 64 bits).

| Divisão | Subconjunto | Caixas | Com "gémea" no treino (distância ≤ 6) |
|---|---|---|---|
| Original (Roboflow) | val | 26 | 3 |
| Original (Roboflow) | teste | 14 | 1 |
| **Nova** | val | 47 | **0** |
| **Nova** | teste | 27 | **0** |

## 5. Limitações a ter presentes
- **O teste do Roboflow é pequeno** (27 caixas) e mede desempenho **dentro do domínio**: as mesmas câmaras e o mesmo produto do treino, mas noutros momentos. O mAP vai ter muita variância.
- **As mesmas caixas físicas** podem repetir-se no dataset 2 (vídeo promocional com poucas caixas); o hash dos recortes só apanha as repetições mais evidentes.
- **Pouca variedade:** quase não há cartão castanho nem vista lateral, que é exatamente o que aparece nos vídeos de contagem. É isso que o teste de domínio vai medir.

## 6. Frames de domínio (para anotar)

25 frames por vídeo: 15 de **adaptação** (primeiros 60 % do vídeo) e 10 de **teste** (últimos 30 %). Os 10 % do meio são descartados, para o último frame de adaptação e o primeiro de teste não serem quase iguais. Lista completa em `reports/dataset/domain_frames.csv`. Como anotar: [`docs/anotacao.md`](../docs/anotacao.md).

| Vídeo | Conteúdo | Dificuldade principal |
|---|---|---|
| 5903898 | Triagem: caixas variadas e sacos de plástico | Muitos objetos, sacos e caixas misturados |
| mixkit-20770 | Caixas castanhas, vista lateral | Desfocagem, caixas grandes cortadas |
| 10472351 | Caixas pequenas dentro de cestos azuis | Desfocagem forte, oclusão pelo cesto |

Não aparecem pessoas nestes vídeos.

## 7. Dados sintéticos (copy-paste) para as classes `bag` e `bottle`

Reproduzir:
```bash
uv run python -m conveyor_counter.cutouts          # recortes -> data/processed/cutouts
uv run python -m conveyor_counter.build_synthetic  # imagens -> data/processed/synthetic
```

**Recortes com contorno exato:**

| Classe | Origem | Treino | Val | Teste |
|---|---|---|---|---|
| `bag` | COCO val2017: `suitcase`, `handbag`, `backpack` | 122 | 25 | 24 |
| `bottle` | COCO val2017: `bottle` | 43 | 10 | 11 |
| `box` | Polígonos do dataset 1 | 78 | 8 | 16 |

**Filtros do COCO:** um só polígono (vários pedaços indicam que o objeto está tapado), pelo menos 60 px de lado, sem tocar na borda da imagem e com o polígono a ocupar pelo menos 45 % do retângulo. As imagens do COCO são divididas 70/15/15 com o mesmo algoritmo por grupos, por isso dois objetos da mesma foto nunca ficam em conjuntos diferentes.

**Geração:** cada imagem real dá origem a 2 variantes, com 1 a 3 objetos colados de recortes **do mesmo conjunto**.
- O tamanho segue a altura mediana das caixas reais da imagem: caixas a 0,8–1,2×, sacos a 0,6–1,1× e garrafas a 0,5–0,9×.
- A posição fica na faixa vertical onde estão as caixas reais, com sobreposição máxima de IoU 0,05.
- Três técnicas de realismo: bordas suavizadas, brilho ajustado ao fundo e sombra suave.

| | Treino | Val | Teste |
|---|---|---|---|
| Imagens sintéticas | 278 | 78 | 52 |
| `bag` colados | 215 | 57 | 40 |
| `bottle` colados | 184 | 51 | 35 |
| `box` colados | 85 | 22 | 17 |

**Configurações de treino:**
- `data_real.yaml`: só imagens reais (experiência A).
- `data_mixed.yaml`: imagens reais e sintéticas no treino e na validação (experiência B). O teste é o mesmo teste real de A, o que torna a comparação justa.
- `data_syn_test.yaml`: teste só sintético, para medir `bag` e `bottle`.

**Limitações:**
- **As métricas de `bag` e `bottle` são medidas em imagens sintéticas.** Não há sacos ou garrafas anotados em imagens reais de passadeiras. O único teste real é qualitativo: os sacos dos vídeos 5370836 e 5903898.
- Os objetos podem ficar colados sobre pessoas (não anotadas) ou fora da passadeira, porque só a posição vertical é limitada.
- Há poucas garrafas (64), porque a maioria das garrafas do COCO é pequena demais para o filtro de 60 px.
- As caixas coladas são todas resmas do dataset 1; continua a não haver cartão castanho.

## 8. Pseudo-labels automáticas (Grounding DINO -> YOLO26n)

O professor é o `IDEA-Research/grounding-dino-tiny` (Apache-2.0, via Hugging Face transformers), num grupo opcional de dependências (`uv run --group teacher ...`). A demo nunca o carrega.

| | Valor | Porquê |
|---|---|---|
| Frames | 1 em cada 3, só nos primeiros 60 % de cada vídeo de domínio | Os últimos 30 % ficam reservados para teste. Os vídeos de contagem nunca são usados, por isso continuam a ser um teste justo |
| Prompts | "cardboard box" -> `box`; "plastic bag", "backpack", "suitcase" -> `bag` | A garrafa não tem prompt porque gerava falsos positivos |
| Filtros | *score* >= 0,35; texto >= 0,25; área < 50 % do frame; lado >= 12 px; NMS independente da classe (IoU 0,6) | As anotações do professor são ruidosas. Caixas enormes costumam ser a passadeira ou o fundo, e o NMS impede que um objeto receba as duas classes |
| Vídeo excluído | 10472351 | O professor anotava mal este vídeo, depois de verificado visualmente |
| Resultado | 203 frames, 1043 objetos (`box` 523, `bag` 520) | Lista em [`dataset/pseudo_labels.csv`](dataset/pseudo_labels.csv) |

As pseudo-labels entram **só no treino** (`data_pseudo.yaml`). A validação e o teste continuam a ser os de B. Limitação: não há anotação manual destes frames, por isso a qualidade das pseudo-labels foi verificada visualmente por amostragem e não medida.

## 9. Dataset v2 e v3: uma só classe e mais variedade (depois do primeiro teste público)

**O que motivou a mudança.** Num vídeo de caixas de cartão castanhas sobre roletes, o modelo C chamava "mala" a várias caixas. Os outros vídeos reais também corriam mal. A causa estava nos dados do treino de C:
- cerca de 600 caixas, todas resmas de papel da mesma fábrica, sem cartão castanho;
- contra cerca de 735 exemplos de "mala": 215 malas do COCO coladas nas imagens e 520 pseudo-labels "suitcase", algumas das quais eram, na verdade, caixas.

O modelo aprendeu que um objeto castanho, retangular e isolado é uma mala.

**Decisões:**
- **Uma só classe, `box`.** As classes `bag` e `bottle` só existiam em dados sintéticos ou pseudo-labels e nunca foram validadas em imagens reais.
- **Só imagens reais no treino.** Saem os dados sintéticos (copy-paste) e as pseudo-labels.
- **Duas fontes novas na v2**, ambas CC BY 4.0, ambas com cartão:

| Fonte | Conteúdo | Divisão |
|---|---|---|
| [Boxes on Glamma Conveyor v3](https://universe.roboflow.com/boxes-jdugd/boxes-on-glamma-conveyor-4anp5) | 589 frames de **um único vídeo**: caixas castanhas numa passadeira azul, vista de cima. Fica só `Box` (`Hand` e `Person` saem). Aparecem pessoas: estas imagens nunca são publicadas | **Pelo tempo:** primeiros 70 % para treino, 15 % para validação e 15 % para teste. São descartados 30 frames de cada lado de cada fronteira. Com 15 frames de intervalo havia 2 caixas da validação quase iguais a caixas do treino; com 45 frames, a validação ficava quase vazia |
| [Parcel2D Real](https://zenodo.org/records/8031971) (Naumann et al., CVPRW 2023) | 390 fotografias (1280×960) de 1 a 3 caixas no exterior: castanhas, brancas, impressas e danificadas. As classes `normal box` e `damaged box` passam a `box` | **Por grupos.** As imagens que partilham um modelo 3D (`model_N.obj`, ou seja, a mesma caixa física) formam um grupo, e depois fundem-se os grupos que partilham recortes quase iguais (regra da v1) |

- **Rejeitado:** [box_conveyor v2 (ws-006sc)](https://universe.roboflow.com/ws-006sc/box_conveyor), também CC BY 4.0. Mostra packs de garrafas em tabuleiros de plástico, e não caixas de cartão. Tem só 140 frames únicos, cada um exportado 3 vezes com augmentation, e muitos não têm anotações.

**v3 = v2 + Open Images.** O modelo D, treinado na v2, foi muito bom no teste da v2, mas não encontrou nenhuma caixa em dois vídeos reais:
- caixas grandes e desfocadas, filmadas de perto (mixkit);
- um armazém com pouca luz (5370836).

Cada fonte da v2 é um só tipo de cena; faltava variedade de pontos de vista, escalas e contextos. A v3 junta fotografias da classe "Box" do [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (anotações CC BY 4.0, imagens CC BY 2.0):
- Entram só imagens em que todas as caixas são objetos individuais e reais: sem `IsGroupOf` (um retângulo à volta de uma pilha), sem `IsDepiction` (um desenho ou fotografia de uma caixa) e sem `IsInside`.
- No treino entra uma amostra de 1200 imagens (seed 42), para o Open Images não abafar as fontes de passadeiras.
- A validação e o teste do Open Images são os nossos.
- A classe "Box" do Open Images é larga: também inclui caixas de presente, de madeira e de plástico.

| v3 | Treino | Validação | Teste |
|---|---|---|---|
| box_conveyor (dataset 1) | 123 imagens / 150 caixas | 32 / 38 | 23 / 23 |
| count (dataset 2) | 16 / 21 | 7 / 9 | 3 / 4 |
| Glamma | 271 / 565 | 29 / 119 | 10 / 17 |
| Parcel2D | 273 / 389 | 59 / 70 | 58 / 73 |
| Open Images | 1200 / 2525 | 65 / 107 | 188 / 290 |
| **Total** | **1883 / 3650** | **192 / 343** | **282 / 407** |

A v2 é a mesma tabela sem a linha do Open Images: 683 / 1125, 127 / 236 e 94 / 117.

**Verificação de fugas (dHash dos recortes, distância ≤ 6):**
- **v2:** 1 caixa da validação, em 236, com "gémea" no treino; no teste, 0 em 117.
- **v3:** 6 caixas em 343 na validação e 3 em 407 no teste. As do teste são todas do Open Images: fotografias diferentes de caixas lisas, que dão hashes parecidos.

**Clips sintéticos de teste.** As caixas passam a ser:
- 73 recortes reais do Parcel2D (castanhas, brancas e impressas, com máscara de segmentação, só do conjunto de teste);
- 25 versões **pretas**, feitas por recoloração (`synthetic.recolour`: saturação a 15 %, brilho médio 45, contraste a metade), porque nenhuma fonte tem caixas pretas reais;
- as 16 resmas antigas.

Os sacos e as garrafas do COCO continuam nos clips, **sem label**, como distratores: se forem contados, contam como falsos positivos.

Reproduzir:
```bash
uv run python -m conveyor_counter.prepare_dataset_v2                     # v2
uv run python -m conveyor_counter.openimages_boxes                       # descarrega Open Images
uv run python -m conveyor_counter.prepare_dataset_v2 --with-openimages   # v3
uv run python -m conveyor_counter.cutouts && uv run python -m conveyor_counter.synthetic_clips
```
