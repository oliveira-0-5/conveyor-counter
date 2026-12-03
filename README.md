# Contagem de caixas numa passadeira rolante com visão computacional

Deteção, seguimento (*tracking*) e contagem de caixas que atravessam uma linha virtual num vídeo de câmara fixa, com métricas de operação (total, ritmo por minuto, tempo de passagem, disponibilidade), alertas (linha parada, encravamento, abrandamento) e uma análise honesta de onde o modelo falha quando muda de ambiente.

![Demo: contagem num armazém real](reports/figures/demo.gif)

*Vídeo real (Pexels 5370836) processado pelo modelo final. A verde estão as caixas já contadas, numeradas pela ordem da contagem; a cinzento, as que ainda não passaram. A linha vermelha é o ponto de contagem e a seta indica o sentido. As caixas empilhadas ao fundo são detetadas, mas nunca contam, porque não atravessam a linha. Neste vídeo o modelo acerta 3 das 4 caixas, falha a caixa branca e conta o saco desportivo do fim.*

**Em resumo**
- **O modelo final (E) deteta uma só classe, `box`, e treina só com imagens reais**, de 5 fontes: 1883 imagens e 3650 caixas.
- **Deteção:** num teste de 407 caixas de 5 fontes, o mAP50-95 sobe de **0,17** (primeiro modelo) para **0,60** [IC 95 %: 0,55–0,66].
- **Vídeos reais:** conta **12 das 13 caixas de cartão** em 4 vídeos verificados frame a frame. Erra num saco e em 4 embalagens embrulhadas em plástico com forma de caixa.
- **Clips sintéticos** com ground truth exato: F1 de eventos de **0,76**. Os sacos e as garrafas pelo meio quase nunca são contados (1 contagem a mais em 104).
- **Corre em CPU em tempo real:** cerca de 29 fps em ONNX e 43 fps em OpenVINO INT8, num vídeo de 30 fps.
- **Demo em Streamlit:** tem exemplos processados e upload de vídeos. A linha de contagem é colocada automaticamente a partir do movimento das caixas.
- **A primeira versão falhou em público e a falha está documentada:** chamava "mala" às caixas de cartão. A causa estava nos dados, e o processo de correção está em [resultados.md, secção 0](reports/resultados.md#0-modelos-d-e-e-etapa-9).

## Problema

Em armazéns e linhas de produção, saber quantas caixas passam numa passadeira, e a que ritmo, é a base de indicadores como o throughput e a disponibilidade. Também permite detetar problemas cedo, como uma passadeira parada ou uma caixa encravada. Uma câmara já instalada pode fazer isto sem sensores novos.

O problema técnico tem três partes:
1. **Detetar** caixas de cartão em cenas muito diferentes (armazéns, fábricas, triagem de encomendas), sem contar sacos nem outros objetos, com poucos dados anotados de passadeiras.
2. **Seguir** cada caixa entre frames e **contá-la uma só vez**, mesmo quando a passadeira pára, recua ou há oclusões.
3. **Saber quando não confiar no sistema:** perceber quanto perde numa câmara ou num armazém diferente do treino.

**Definição de contagem:** contam-se caixas de cartão que atravessam a linha no sentido do movimento. Sacos, malas e embalagens sem cartão visível não contam.

## Abordagem

```mermaid
flowchart LR
    subgraph dados["Dados (uma classe: box, só imagens reais)"]
        R["Roboflow: 2 fábricas<br/>+ Glamma (passadeira)"] --> S["Divisão por grupos<br/>e por tempo, sem fugas"]
        P2["Parcel2D Real<br/>caixas no exterior"] --> S
        OI["Open Images 'Box'<br/>1200 fotografias variadas"] --> S
    end
    subgraph treino["Treino YOLO26n"]
        S --> E["E: modelo final"]
    end
    subgraph pipeline["Pipeline"]
        F["Frame"] --> D["Deteção<br/>YOLO26n ONNX"]
        D --> T["Tracking<br/>ByteTrack"]
        T --> AL0["Linha automática<br/>(movimento nos primeiros 4 s)"]
        AL0 --> L
        T --> L["Contador na linha<br/>1× por ID, 1 sentido"]
        T --> O["Posições"]
        L --> EV["Eventos"]
        EV & O --> AL["Estatísticas e alertas<br/>carta de controlo c"]
    end
    E --> D
    AL --> UI["Demo Streamlit"]
```

A história completa tem cinco modelos. **A, B e C** (etapas 4–6) tinham 3 classes (`box`, `bag`, `bottle`), com dados sintéticos e pseudo-labels do Grounding DINO. **D** e **E** (etapa 9) substituíram-nos depois de o C falhar num vídeo novo; o porquê está na tabela abaixo.

| Decisão | Alternativa | Porquê |
|---|---|---|
| **YOLO26n**, a partir de pesos COCO | Modelo maior; treino de raiz | Com poucos dados de passadeiras, o *transfer learning* é obrigatório. O nano cabe na demo e corre em CPU em tempo real |
| **Uma só classe, `box`, só imagens reais** (etapa 9) | Classes `bag`/`bottle` com copy-paste e pseudo-labels (modelos B e C) | Havia mais "malas" sintéticas do que caixas de cartão reais, e o modelo C chamava "mala" às caixas castanhas. As classes extra nunca tinham sido validadas em imagens reais |
| **Variedade de cenas**: Parcel2D e Open Images "Box" | Mais imagens das mesmas fábricas | O modelo D (sem Open Images) teve 0,83 no Glamma e 0,01 no Open Images, e não viu nenhuma caixa em dois vídeos reais. Cada fonte ensina um só tipo de cena |
| **Divisão por grupos temporais** e verificação de fugas com hash dos recortes | Divisão aleatória | Frames seguidos de um vídeo são quase iguais. Uma divisão aleatória põe o "mesmo" frame no treino e no teste e infla as métricas (a divisão original tinha 4 fugas) |
| **Contador próprio** em vez do `LineZone` do supervision | `LineZone` | O `LineZone` conta nos dois sentidos, por isso uma caixa que recua contava duas vezes. O contador próprio usa histerese, voto maioritário da classe e passagem dentro do segmento |
| **Avaliação da contagem ao nível do evento**, em clips sintéticos | Comparar só totais | Uma caixa perdida e uma contagem fantasma anulam-se no total. Os clips sintéticos dão o instante exato de cada passagem |
| **Carta de controlo c** para abrandamentos | Limiar fixo ("menos de X/min") | As chegadas seguem aproximadamente uma distribuição de Poisson, por isso os limites c ± 3√c vêm dos dados, sem valores escolhidos à mão |
| **Encravamento = objeto que se moveu e parou** | Qualquer objeto parado | O modelo final deteta pilhas de caixas ao lado da passadeira. Um objeto que nunca se moveu é cenário, não está encravado |
| **Linha automática** na demo | O utilizador escolhe sentido e posição | A linha fica perpendicular ao movimento medido nos primeiros 4 s, a meio do percurso das caixas. A linha manual continua disponível como opção |
| **Mostrar "caixa N" pela ordem da contagem** | Mostrar o ID do tracker | O ByteTrack gasta IDs em tracks curtos (1, 5, 6…), o que confunde quem vê o vídeo |
| **ONNX** na demo | PyTorch; OpenVINO | É portátil (corre em qualquer CPU). O OpenVINO INT8 é mais rápido, mas é mais indicado para produção em CPU Intel |

Detalhes de cada etapa: [dados](reports/dataset.md) · [baseline](reports/baseline.md) · [treino](reports/training.md) · [contagem](reports/counting.md) · [resultados](reports/resultados.md).

## Resultados

Todos os números estão em [resultados.md](reports/resultados.md). A secção 0 tem a avaliação atual; as secções 1 a 7 são o histórico dos modelos A, B e C.

### Deteção (teste: 282 imagens, 407 caixas, 5 fontes)

| Modelo | mAP50-95 | IC 95 % | Sem Open Images |
|---|---|---|---|
| A: 2 datasets de fábricas (etapa 4) | 0,173 | 0,13–0,21 | 0,520 |
| C: + sintético e pseudo-labels (etapa 4) | 0,175 | 0,14–0,22 | 0,544 |
| D: + Glamma e Parcel2D, uma classe | 0,246 | 0,20–0,29 | 0,763 |
| **E: D + Open Images (final)** | **0,600** | **0,55–0,66** | **0,796** |

**E − D = +0,36 [0,31; 0,40]** (bootstrap emparelhado). Cada modelo é bom nas fontes que viu e fraco nas outras; o E é o único razoável em todas.

### Contagem

| | Real | A | C | D | **E** |
|---|---|---|---|---|---|
| 6 clips sintéticos (F1 de eventos) | 104 caixas | 0,56 | 0,41 | 0,78 | 0,76 |
| 332263 (animação 3D) | 2 | 0 | 2 | 0 | **2** |
| 5370836 (armazém) | 4 | 0 | 2 | 0 | **4**\* |
| mixkit-20770 (caixas grandes de perto) | 3 | 3 | 3 | 0 | **3** |
| 5903898 (triagem de encomendas) | 4 | 4 | 6 | 3 | 8\*\* |

\* 3 caixas certas, 1 falhada (branca) e 1 saco contado: os erros anulam-se no total.
\*\* As 4 caixas de cartão certas, mais 4 embalagens embrulhadas em plástico, com forma de caixa, que pela regra deste projeto não contam.

- **Os clips sintéticos** juntam caixas reais recortadas (castanhas, brancas e impressas), caixas pretas recoloridas, resmas de papel, e sacos e garrafas como distratores. Os cenários são: normal, caixas encostadas, distratores, paragens, oclusão e recuo. Os recuos e as paragens nunca geraram contagens duplicadas.
- **A posição da linha conta mais do que o modelo:** afastar a linha de um pilar sobe muito o F1 (etapa 5).

![C (antigo) e E (final) nos mesmos frames reais](reports/figures/evaluation_v2/c_vs_e.jpg)

*Em cima: o E deteta as caixas grandes, mas parte a segunda em várias caixas. Ao meio: apanha a pilha do fundo e a caixa pequena, mas falha a caixa branca. Em baixo: os dois detetam as caixas, e o C marca os sacos como `bag`.*

### Velocidade em CPU (i7-13620H, 1080p)

| Formato | Tamanho | Latência mediana | Pipeline completo |
|---|---|---|---|
| PyTorch FP32 | 5,5 MB | 34,7 ms | 23,5 fps |
| ONNX FP32 | 9,9 MB | 29,0 ms | 29,0 fps |
| OpenVINO INT8 | 3,3 MB | 18,1 ms | **43,2 fps** |

Medido com o modelo C. O E tem a mesma arquitetura (2,39 M parâmetros, 5,4 GFLOPs), por isso a velocidade é a mesma. Os detalhes estão em [resultados.md](reports/resultados.md#5-velocidade-em-cpu-modelo-c).

### Alertas operacionais
No turno sintético de 5 minutos da demo, a paragem simulada (240–246 s) é detetada exatamente. O abrandamento simulado (120–200 s) aparece como "sem passagens" entre 129 e 197 s. Como o modelo falha algumas caixas pretas e quase todas as resmas desse clip, há também alertas "sem passagens" que não deviam existir, e a demo explica-o. Nos três exemplos reais não há alertas falsos.

## Limitações e próximos passos

**Limitações**
1. **Há poucos vídeos reais de contagem:** 4 com contagem à mão e 13 caixas. Além disso, foram usados para diagnosticar o modelo D, por isso já não são um teste totalmente cego para o E. A medida independente é o teste de 407 caixas.
2. **Caixas brancas lisas em fundos claros e caixas desfocadas muito próximas** ainda falham ou ficam partidas em várias deteções.
3. **Embalagens embrulhadas em plástico com forma de caixa são contadas.** Distingui-las exigiria anotar essa classe em imagens reais.
4. **A classe "Box" do Open Images é larga** (caixas de presente, de madeira) e algumas anotações são pouco cuidadas.
5. **A carta c só deteta quedas grandes** (para cerca de ¼ do ritmo nominal) e precisa de janelas com pelo menos 16 caixas. As caixas falhadas também se confundem com quebras de ritmo.
6. **A linha automática** usa os primeiros 4 s. Numa passadeira em S pode atravessar dois troços.

**Próximos passos, por ordem de impacto**
1. Anotar frames de 2 ou 3 armazéns novos (com o guia em [docs/anotacao.md](docs/anotacao.md)) para ter um teste real cego e maior.
2. Juntar uma classe "embalagem de plástico", anotada em imagens reais, para separar as encomendas que não são caixas.
3. Treinar mais épocas e com imagens a 960 px. O E ainda melhorava no fim, e as caixas pequenas ganham com mais resolução.
4. Usar cartas **CUSUM/EWMA**, que detetam abrandamentos subtis.
5. Em produção numa CPU Intel, usar OpenVINO INT8.

## Como correr

Requisitos: [uv](https://docs.astral.sh/uv/). Para treinar, uma GPU NVIDIA (o projeto foi desenvolvido numa RTX 4060 Laptop com 8 GB). A demo e a avaliação correm em CPU.

```bash
uv sync                               # ambiente com Python 3.12 e as versões fixadas em uv.lock
uv run pytest                         # 98 testes
uv run streamlit run demo/app.py      # demo (os exemplos e o modelo ONNX estão no repositório)
```

**Reproduzir tudo** (primeiro descarregue os dados das fontes abaixo para as pastas indicadas):
```bash
uv run python -m conveyor_counter.prepare_dataset          # 3. limpeza, divisão sem fugas
uv run python -m conveyor_counter.cutouts                  #    recortes COCO e de caixas
uv run python -m conveyor_counter.build_synthetic          #    imagens sintéticas e data_*.yaml
uv run python -m conveyor_counter.extract_domain_frames    #    frames dos vídeos de domínio
uv run --group teacher python -m conveyor_counter.autolabel  # pseudo-labels (Grounding DINO)
uv run python -m conveyor_counter.train --data real        # 4. modelos A, B e C
uv run python -m conveyor_counter.train --data mixed
uv run python -m conveyor_counter.train --data pseudo
uv run python -m conveyor_counter.synthetic_clips          # 5. clips sintéticos com ground truth
uv run python -m conveyor_counter.count_benchmark          #    contagem: 3 modelos x 6 cenários
uv run python -m conveyor_counter.pipeline --video <vídeo> # vídeo anotado e CSV de eventos
uv run python -m conveyor_counter.evaluate                 # 6. mAP e intervalos bootstrap
uv run --group export python -m conveyor_counter.cpu_benchmark
uv run python -m conveyor_counter.error_analysis
# etapa 9: uma classe, dados reais variados (modelos D e E)
uv run python -m conveyor_counter.prepare_dataset_v2                     # v2
uv run python -m conveyor_counter.openimages_boxes                       # Open Images "Box"
uv run python -m conveyor_counter.prepare_dataset_v2 --with-openimages   # v3
uv run python -m conveyor_counter.train --data v2                        # D
uv run python -m conveyor_counter.train --data v3                        # E
uv run python -m conveyor_counter.evaluate_v2
uv run python -m conveyor_counter.make_samples                           # exemplos da demo + GIF
```
As seeds estão fixadas (42) e as versões estão em `uv.lock`. O treino usa `deterministic=True`, mas algumas operações CUDA não são 100 % determinísticas.

## Dados

Nenhum vídeo ou imagem bruta está no repositório. A exceção são os exemplos da demo em `data/samples/`, cerca de 8 MB.

### Imagens anotadas (treino e teste)

| Dataset | Autor | Licença | Pasta | Link |
|---|---|---|---|---|
| box_conveyor (v4) | aimllearning-pe3ai (Roboflow Universe) | CC BY 4.0 | `data/raw/roboflow/` | <https://universe.roboflow.com/aimllearning-pe3ai/box_conveyor-o0ess/dataset/4> |
| count (v1) | cmp-vs (Roboflow Universe) | CC BY 4.0 | `data/raw/roboflow2/` | <https://universe.roboflow.com/cmp-vs/count-wh25l/dataset/1> |

- **box_conveyor:** 193 imagens de 2 câmaras de videovigilância de uma fábrica de papel. As 6 classes de produto foram agrupadas numa só, `box`.
- **count:** 71 imagens, que são 27 frames únicos de um vídeo promocional de um fabricante de equipamento industrial. **As imagens deste dataset não são mostradas** neste repositório nem na demo, porque têm a marca de terceiros sobreposta. São usadas só para treino e avaliação.
- Depois de remover duplicados e refazer a divisão, ficam 139 imagens de treino, 39 de validação e 26 de teste ([detalhes](reports/dataset.md)).

**Fontes acrescentadas na etapa 9** (modelos D e E):

| Dataset | Autor | Licença | Pasta | Link |
|---|---|---|---|---|
| Boxes on Glamma Conveyor (v3) | boxes-jdugd (Roboflow Universe) | CC BY 4.0 | `data/raw/roboflow_extra/glamma/` | <https://universe.roboflow.com/boxes-jdugd/boxes-on-glamma-conveyor-4anp5/dataset/3> |
| Parcel2D Real | Naumann et al., KIT/FZI | CC BY 4.0 | `data/raw/parcel2d/` | <https://zenodo.org/records/8031971> |
| Open Images V7, classe "Box" | Google | Anotações CC BY 4.0; imagens CC BY 2.0 | `data/raw/openimages/` | <https://storage.googleapis.com/openimages/web/index.html> |

- **Glamma:** um vídeo, vista de cima, caixas castanhas numa passadeira azul. Fica só a classe `Box`. A divisão é feita por tempo. **Aparecem pessoas, por isso estas imagens nunca são publicadas.**
- **Parcel2D Real:** 390 fotografias de caixas castanhas, brancas, impressas e danificadas, no exterior.
- **Open Images:** 1200 imagens de treino, sem anotações de grupo nem de representações. As imagens não são redistribuídas.
- **Rejeitado:** box_conveyor de ws-006sc (packs de garrafas em tabuleiros, não caixas de cartão). Detalhes em [dataset.md, secção 9](reports/dataset.md#9-dataset-v2-e-v3-uma-só-classe-e-mais-variedade-depois-do-primeiro-teste-público).

### Outras fontes

| Fonte | Uso | Licença | Link |
|---|---|---|---|
| COCO 2017 (val) | Recortes de sacos, malas, mochilas e garrafas: classes `bag` e `bottle` dos modelos B e C; hoje só distratores nos clips sintéticos | Anotações CC BY 4.0. Imagens com as licenças do Flickr indicadas em cada uma | <https://cocodataset.org> |
| Grounding DINO tiny (IDEA-Research) | Professor para as pseudo-labels do modelo C; corre só offline | Apache-2.0 | <https://huggingface.co/IDEA-Research/grounding-dino-tiny> |

As imagens do COCO só são usadas para gerar dados de treino e não são redistribuídas.

### Vídeos

| Vídeo | Uso | Tipo | Fonte | Licença | Pasta |
|---|---|---|---|---|---|
| 5370836 | Teste de contagem (exemplo da demo) | Real, vista lateral | [Pexels](https://www.pexels.com/video/5370836/) | Licença Pexels | `data/raw/videos/contagem/` |
| 332263 | Teste de contagem (exemplo da demo) | Animação 3D | [Pexels](https://www.pexels.com/video/332263/) | Licença Pexels | `data/raw/videos/contagem/` |
| 5903898 | Teste de contagem (exemplo da demo); pseudo-labels do C | Real, câmara à mão | [Pexels](https://www.pexels.com/video/5903898/) | Licença Pexels | `data/raw/videos/dominio/` |
| mixkit-20770 | Teste de contagem; pseudo-labels do C | Real, câmara em movimento | [Mixkit](https://mixkit.co/free-stock-video/parcels-on-a-conveyor-belt-20770/) | Mixkit Free License | `data/raw/videos/dominio/` |
| 10472351 | Só qualitativo (sem linha de passagem inequívoca) | Real, câmara em movimento | [Pexels](https://www.pexels.com/video/10472351/) | Licença Pexels | `data/raw/videos/dominio/` |

- **Contagens reais**, feitas à mão frame a frame, com notas por objeto: `data/raw/videos/contagens.csv`.
- **Os modelos D e E não usam nenhum frame destes vídeos.** As pseudo-labels do modelo C usavam os primeiros 60 % do 5903898 e do mixkit.

**Privacidade:** o dataset box_conveyor mostra trabalhadores. As imagens publicadas dele são recortadas à zona da passadeira **e** têm as pessoas desfocadas. Só a desfocagem não chega, porque o detetor de pessoas falha trabalhadores atrás dos corrimões ([detalhes](reports/resultados.md#6-privacidade-nas-figuras)). Nenhuma imagem com pessoas entra na demo.

## Estrutura

```
demo/                   demo Streamlit (app.py e requirements.txt só para CPU)
configs/                linha de contagem por vídeo, configuração do ByteTrack, Label Studio
src/conveyor_counter/   código (dados, treino, pipeline, contagem, alertas, avaliação)
tests/                  98 testes (pytest): contagem, divisão, alertas, linha automática, avaliação, demo
docs/                   guia de anotação
reports/                relatórios por etapa, métricas (CSV) e figuras
data/samples/           exemplos já processados para a demo (única pasta de dados no Git)
models/                 só o modelo ONNX da demo está no Git
```

## Licenças e citações

- **Código deste projeto:** AGPL-3.0, herdada do Ultralytics.
- **Ultralytics YOLO:** [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). É uma licença *copyleft* forte. Quem distribui software que usa o Ultralytics, **ou o disponibiliza como serviço numa rede** (por exemplo, a demo), tem de publicar o código-fonte completo sob uma licença compatível. Num projeto de portfolio público, isto cumpre-se publicando o repositório. Uma empresa que quisesse usar este sistema num produto fechado teria três opções: abrir o código, comprar a licença Enterprise da Ultralytics ou trocar o detetor por um com licença permissiva (por exemplo, YOLOX ou RT-DETR, ambos Apache-2.0 nos repositórios originais).
- **Dados:** cada fonte mantém a sua licença (ver as tabelas acima). O CC BY 4.0 obriga a citar o autor, o que é feito acima.
- **Parcel2D:** Naumann et al., *Parcel3D: Shape Reconstruction From Single RGB Images for Applications in Transportation Logistics*, CVPR Workshops 2023.
- **Open Images:** Kuznetsova et al., *The Open Images Dataset V4*, IJCV 2020.
- **Métodos:**
  - ByteTrack: Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
  - Grounding DINO: Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024.
  - Copy-paste: Ghiasi et al., *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*, CVPR 2021.
