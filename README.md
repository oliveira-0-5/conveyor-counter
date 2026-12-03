# Contagem de caixas numa passadeira rolante com visão computacional

Deteção, seguimento (*tracking*) e contagem de caixas que atravessam uma linha virtual num vídeo de câmara fixa, com métricas de operação (total, ritmo por minuto, tempo de passagem, disponibilidade), alertas (linha parada, encravamento, abrandamento) e uma análise honesta de onde o modelo falha quando muda de ambiente.

![Demo: contagem num clip sintético, com a passadeira a parar](reports/figures/demo.gif)

*Clip sintético do projeto: cada caixa recebe um ID e só conta uma vez, ao atravessar a linha vermelha da direita para a esquerda. Aos 240 s a passadeira pára, e a demo gera o alerta «Linha parada».*

**Em resumo**
- O fine-tuning do YOLO26n eleva o mAP50-95 no teste real de **0,09** (modelo COCO, no melhor caso) para **0,80–0,84**.
- A contagem em clips sintéticos com ground truth exato atinge um **F1 de eventos de 0,91–0,96**, com 3 contagens a mais em 321.
- Nos vídeos reais, o melhor modelo conta **4 das 6 caixas** (2/2 e 2/4). As que falham são caixas pequenas, que o modelo nunca viu em treino (domain shift).
- O pipeline completo corre em **CPU em tempo real**: 29 fps em ONNX e 43 fps em OpenVINO INT8, num vídeo de 30 fps.
- Há uma **demo em Streamlit** com exemplos já processados e upload de vídeos ([como publicar](docs/publicar.md)).

## Problema

Em armazéns e linhas de produção, saber quantas caixas passam numa passadeira, e a que ritmo, é a base de indicadores como o throughput e a disponibilidade. Também permite detetar problemas cedo, como uma passadeira parada ou uma caixa encravada. Uma câmara já instalada pode fazer isto sem sensores novos.

O problema técnico tem três partes:
1. **Detetar** caixas, distinguindo-as de outros objetos (sacos, garrafas), com poucos dados anotados.
2. **Seguir** cada caixa entre frames e **contá-la uma só vez**, mesmo quando a passadeira pára, recua ou há oclusões.
3. **Saber quando não confiar no sistema:** perceber quanto perde numa câmara ou num armazém diferente do treino.

**Definição de contagem:** contam-se caixas de cartão que atravessam a linha no sentido do movimento. Sacos, malas e embalagens sem cartão visível não contam.

## Abordagem

```mermaid
flowchart LR
    subgraph dados["Dados (etapas 3–4)"]
        R["2 datasets Roboflow<br/>264 imagens reais"] --> S["Divisão por grupos<br/>sem fugas"]
        C["Recortes COCO<br/>sacos, garrafas"] --> P["Copy-paste<br/>sintético"]
        V["Frames de vídeos<br/>de domínio"] --> G["Grounding DINO<br/>(professor)"]
        G --> PL["Pseudo-labels"]
    end
    subgraph treino["Treino YOLO26n"]
        S --> A["A: real"]
        S & P --> B["B: + sintético"]
        S & P & PL --> M["C: + pseudo-labels"]
    end
    subgraph pipeline["Pipeline (etapa 5)"]
        F["Frame"] --> D["Deteção<br/>YOLO26n ONNX"]
        D --> T["Tracking<br/>ByteTrack"]
        T --> L["Contador na linha<br/>1× por ID, 1 sentido"]
        T --> O["Posições"]
        L --> E["Eventos"]
        E & O --> AL["Estatísticas e alertas<br/>carta de controlo c"]
    end
    M --> D
    AL --> UI["Demo Streamlit"]
```

| Decisão | Alternativa | Porquê |
|---|---|---|
| **YOLO26n**, a partir de pesos COCO | Modelo maior; treino de raiz | Com ~140 imagens de treino, o *transfer learning* é obrigatório. O nano cabe na demo e corre em CPU em tempo real |
| **Divisão por grupos temporais** e verificação de fugas com hash dos recortes | Divisão aleatória | Frames seguidos de um vídeo são quase iguais. Uma divisão aleatória põe o "mesmo" frame no treino e no teste e infla as métricas (a divisão original tinha 4 fugas) |
| **Dados sintéticos por copy-paste** para `bag` e `bottle` | Anotar à mão | Não existem malas nem garrafas anotadas em passadeiras. O modelo tem de aprender o que **não** é uma caixa |
| **Pseudo-labels com Grounding DINO** (*knowledge distillation*) | Anotar frames de domínio | Um modelo grande de vocabulário aberto anota frames novos a partir de texto, e o YOLO pequeno aprende com ele. Corrigiu a confusão entre cartão castanho e sacos |
| **Contador próprio** em vez do `LineZone` do supervision | `LineZone` | O `LineZone` conta nos dois sentidos, por isso uma caixa que recua contava duas vezes. O contador próprio usa histerese, voto maioritário da classe e passagem dentro do segmento |
| **Avaliação da contagem ao nível do evento**, em clips sintéticos | Comparar só totais | Uma caixa perdida e uma contagem fantasma anulam-se no total. Os clips sintéticos dão o instante exato de cada passagem |
| **Carta de controlo c** para abrandamentos | Limiar fixo ("menos de X/min") | As chegadas seguem aproximadamente uma distribuição de Poisson, por isso os limites c ± 3√c vêm dos dados, sem valores escolhidos à mão |
| **ONNX** na demo | PyTorch; OpenVINO | É portátil (corre em qualquer CPU) e dá exatamente o mesmo mAP que o PyTorch. O OpenVINO INT8 é mais rápido, mas é mais indicado para produção em CPU Intel |

Detalhes de cada etapa: [dados](reports/dataset.md) · [baseline](reports/baseline.md) · [treino](reports/training.md) · [contagem](reports/counting.md) · [resultados](reports/resultados.md).

## Resultados

### Deteção (teste real: 26 imagens, 27 caixas)

| Modelo | mAP50 | mAP50-95 | IC 95 % (bootstrap) |
|---|---|---|---|
| COCO `yolo26n`, sem fine-tuning* | 0,114 | 0,088 | 0,05–0,17 |
| A: só real | 0,995 | 0,804 | 0,75–0,86 |
| B: real + sintético | 0,989 | 0,844 | 0,78–0,90 |
| C: B + pseudo-labels | 0,969 | 0,829 | 0,74–0,90 |

\* Avaliado sem olhar à classe, porque o COCO não tem a classe "caixa": é o melhor caso possível para este modelo.

**No domínio do treino, A, B e C são estatisticamente equivalentes:** os intervalos do bootstrap emparelhado para as diferenças incluem o zero. **Fora do domínio, a diferença é clara:** o A não reconhece cartão castanho, o B chama-lhe saco e o C deteta-o.

![Domain shift: A, B e C em frames de vídeos nunca usados no treino](reports/figures/evaluation/domain_shift.jpg)

### Contagem

| | Real | A | B | C |
|---|---|---|---|---|
| 6 clips sintéticos (F1 de eventos) | 122 caixas | 0,912 | **0,957** | 0,907 |
| Vídeo real 332263 (animação 3D) | 2 | 0 | 1 | **2** |
| Vídeo real 5370836 (armazém) | 4 | 0 | 1 | **2** |

- **Clips sintéticos:** normal, caixas encostadas, distratores, paragens, oclusão e recuo. Os recuos e as paragens nunca geraram contagens duplicadas.
- **O B ganha no sintético** porque os clips usam o mesmo copy-paste do treino dele. Nos vídeos reais, o C é o melhor.
- **A posição da linha conta mais do que o modelo:** afastar a linha de um pilar sobe o F1 de 0,71 para 0,94.

### Velocidade em CPU (i7-13620H, modelo C, 1080p)

| Formato | Tamanho | Latência mediana | Pipeline completo | mAP50-95 |
|---|---|---|---|---|
| PyTorch FP32 | 5,5 MB | 34,7 ms | 23,5 fps | 0,862** |
| ONNX FP32 | 9,9 MB | 29,0 ms | 29,0 fps | 0,862 |
| OpenVINO INT8 | 3,3 MB | 18,1 ms | **43,2 fps** | 0,864 |

\*\* Com a mesma entrada quadrada de 640×640. Os detalhes estão em [resultados.md](reports/resultados.md#5-velocidade-em-cpu-modelo-c).

### Alertas operacionais
No turno sintético de 5 minutos da demo, os alertas apanham o que foi simulado:

| | Simulado | Detetado |
|---|---|---|
| Paragem | 240–246 s | 240,0–246,0 s |
| Abrandamento | 120–200 s | 124–204 s (carta c com janelas de 40 s) |

Não houve falsos alarmes de paragem ou encravamento nos restantes cenários.

## Limitações e próximos passos

**Limitações**
1. **Há poucos dados reais de teste:** 27 caixas, todas grandes, e 2 vídeos de contagem curtos. As diferenças entre modelos no mesmo domínio não são significativas, e as caixas pequenas não estão medidas.
2. **O domain shift é medido qualitativamente.** Não há anotações dos vídeos de domínio, por isso não há mAP fora do domínio.
3. **Caixas pequenas e distantes falham**, e são a causa da subcontagem no vídeo 5370836.
4. **As pseudo-labels trazem ruído na classe `bag`:** 23 falsos `bag` no teste sintético. Não afetam a contagem de caixas.
5. **A carta c só deteta quedas grandes** (para cerca de ¼ do ritmo nominal) e precisa de janelas com pelo menos 16 caixas.
6. **Caixas encostadas** podem ser detetadas como uma só, e a anotação de pilhas é ambígua: o que é "uma caixa"?

**Próximos passos, por ordem de impacto**
1. Anotar cerca de 100 frames de domínio com caixas pequenas. Isso permitiria medir o domain shift com mAP e treinar com esses frames, com o guia que já existe em [docs/anotacao.md](docs/anotacao.md).
2. Treinar com imagens a 960 px, ou aplicar SAHI (inferência por blocos), para as caixas pequenas.
3. Trocar ou complementar a carta c com cartas **CUSUM/EWMA**, que detetam abrandamentos subtis.
4. Juntar tracks partidos por oclusões (*track stitching*) nos casos em que não é possível mudar a linha de sítio.
5. Em produção numa CPU Intel, usar OpenVINO INT8.

## Como correr

Requisitos: [uv](https://docs.astral.sh/uv/). Para treinar, uma GPU NVIDIA (o projeto foi desenvolvido numa RTX 4060 Laptop com 8 GB). A demo e a avaliação correm em CPU.

```bash
uv sync                               # ambiente com Python 3.12 e as versões fixadas em uv.lock
uv run pytest                         # 89 testes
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

### Outras fontes

| Fonte | Uso | Licença | Link |
|---|---|---|---|
| COCO 2017 (val) | Recortes de sacos, malas, mochilas e garrafas para as classes `bag` e `bottle` | Anotações CC BY 4.0. Imagens com as licenças do Flickr indicadas em cada uma | <https://cocodataset.org> |
| Grounding DINO tiny (IDEA-Research) | Professor para as pseudo-labels; corre só offline | Apache-2.0 | <https://huggingface.co/IDEA-Research/grounding-dino-tiny> |

As imagens do COCO só são usadas para gerar dados de treino e não são redistribuídas.

### Vídeos

| Vídeo | Uso | Tipo | Fonte | Licença | Pasta |
|---|---|---|---|---|---|
| 5370836 | Teste de contagem (exemplo da demo) | Real, vista lateral | [Pexels](https://www.pexels.com/video/5370836/) | Licença Pexels | `data/raw/videos/contagem/` |
| 332263 | Teste de contagem (exemplo da demo) | Animação 3D | [Pexels](https://www.pexels.com/video/332263/) | Licença Pexels | `data/raw/videos/contagem/` |
| 5903898 | Domínio e pseudo-labels | Real, câmara em movimento | [Pexels](https://www.pexels.com/video/5903898/) | Licença Pexels | `data/raw/videos/dominio/` |
| 10472351 | Domínio (excluído das pseudo-labels) | Real, câmara em movimento | [Pexels](https://www.pexels.com/video/10472351/) | Licença Pexels | `data/raw/videos/dominio/` |
| mixkit-20770 | Domínio e pseudo-labels | Real, câmara em movimento | [Mixkit](https://mixkit.co/free-stock-video/parcels-on-a-conveyor-belt-20770/) | Mixkit Free License | `data/raw/videos/dominio/` |

- **Contagens reais**, feitas à mão frame a frame, com notas por objeto: `data/raw/videos/contagens.csv`.
- **Vídeos de domínio:** as pseudo-labels usam apenas os primeiros 60 % de cada vídeo. Os últimos 30 % ficam reservados para teste.

**Privacidade:** o dataset box_conveyor mostra trabalhadores. As imagens publicadas dele são recortadas à zona da passadeira **e** têm as pessoas desfocadas. Só a desfocagem não chega, porque o detetor de pessoas falha trabalhadores atrás dos corrimões ([detalhes](reports/resultados.md#6-privacidade-nas-figuras)). Nenhuma imagem com pessoas entra na demo.

## Estrutura

```
demo/                   demo Streamlit (app.py e requirements.txt só para CPU)
configs/                linha de contagem por vídeo, configuração do ByteTrack, Label Studio
src/conveyor_counter/   código (dados, treino, pipeline, contagem, alertas, avaliação)
tests/                  89 testes (pytest): contagem, divisão, alertas, avaliação, demo
docs/                   guia de anotação, como publicar a demo
reports/                relatórios por etapa, métricas (CSV) e figuras
data/samples/           exemplos já processados para a demo (única pasta de dados no Git)
models/                 só o modelo ONNX da demo está no Git
```

## Licenças e citações

- **Código deste projeto:** AGPL-3.0, herdada do Ultralytics.
- **Ultralytics YOLO:** [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). É uma licença *copyleft* forte. Quem distribui software que usa o Ultralytics, **ou o disponibiliza como serviço numa rede** (por exemplo, a demo), tem de publicar o código-fonte completo sob uma licença compatível. Num projeto de portfolio público, isto cumpre-se publicando o repositório. Uma empresa que quisesse usar este sistema num produto fechado teria três opções: abrir o código, comprar a licença Enterprise da Ultralytics ou trocar o detetor por um com licença permissiva (por exemplo, YOLOX ou RT-DETR, ambos Apache-2.0 nos repositórios originais).
- **Dados:** cada fonte mantém a sua licença (ver as tabelas acima). O CC BY 4.0 obriga a citar o autor, o que é feito acima.
- **Métodos:**
  - ByteTrack: Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
  - Grounding DINO: Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024.
  - Copy-paste: Ghiasi et al., *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*, CVPR 2021.
