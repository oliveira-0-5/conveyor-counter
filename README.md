# Contagem de caixas numa passadeira rolante com visão computacional

> 🚧 Projeto em construção. Este README é completado à medida que cada etapa fica concluída.

Deteção, seguimento (*tracking*) e contagem de caixas que atravessam uma linha virtual num vídeo de câmara fixa sobre uma passadeira rolante, com métricas de operação (contagem total, contagem por minuto e tempo de passagem) e uma medição de quanto o modelo perde quando muda de câmara e de ambiente (mudança de domínio).

## Problema

*A completar na etapa 8.*

## Dados

Nenhum vídeo ou imagem está no repositório (exceto uma amostra pequena em `data/samples/` para a demo). Para reproduzir, descarregue os ficheiros das fontes abaixo para as pastas indicadas.

### Dataset de treino (imagens anotadas)

| Dataset | Autor | Licença | Pasta | Link |
|---|---|---|---|---|
| box_conveyor (v4) | aimllearning-pe3ai (Roboflow Universe) | CC BY 4.0 | `data/raw/roboflow/` | <https://universe.roboflow.com/aimllearning-pe3ai/box_conveyor-o0ess/dataset/4> |
| count (v1) | cmp-vs (Roboflow Universe) | CC BY 4.0 | `data/raw/roboflow2/` | <https://universe.roboflow.com/cmp-vs/count-wh25l/dataset/1> |

- **box_conveyor:** 193 imagens de 2 câmaras de videovigilância de uma fábrica de papel, com 6 classes de produto agrupadas numa só, `box`.
- **count:** 71 imagens, que correspondem a 27 frames únicos de um vídeo promocional de um fabricante de equipamento industrial. As imagens deste dataset **não são mostradas** neste repositório nem na demo, porque contêm a marca de terceiros sobreposta ao vídeo. São usadas só para treino e avaliação.

### Recortes para dados sintéticos

| Dataset | Uso | Licença | Link |
|---|---|---|---|
| COCO 2017 (val) | Recortes de sacos, malas, mochilas e garrafas, colados sobre as imagens reais (classes `bag` e `bottle`) | Anotações: CC BY 4.0. Imagens: licenças do Flickr indicadas por imagem | <https://cocodataset.org> |

As imagens do COCO só são usadas para gerar dados de treino; não são redistribuídas.

Depois de remover duplicados e refazer a divisão por grupos, sem fugas entre conjuntos, ficam 139/39/26 imagens de treino/validação/teste. Detalhes em [`reports/dataset.md`](reports/dataset.md).

**Privacidade:** o dataset box_conveyor mostra trabalhadores da fábrica. Qualquer imagem dele publicada aqui tem as pessoas desfocadas.

### Vídeos

| Vídeo | Uso | Tipo | Fonte | Licença | Pasta |
|---|---|---|---|---|---|
| 5370836 | Teste de contagem | Real, vista lateral | [Pexels](https://www.pexels.com/video/5370836/) | Licença Pexels | `data/raw/videos/contagem/` |
| 332263 | Teste de contagem | Animação 3D (sintético) | [Pexels](https://www.pexels.com/video/332263/) | Licença Pexels | `data/raw/videos/contagem/` |
| 5903898 | Teste de domínio | Real, câmara em movimento | [Pexels](https://www.pexels.com/video/5903898/) | Licença Pexels | `data/raw/videos/dominio/` |
| 10472351 | Teste de domínio | Real, câmara em movimento | [Pexels](https://www.pexels.com/video/10472351/) | Licença Pexels | `data/raw/videos/dominio/` |
| mixkit-20770 | Teste de domínio | Real, câmara em movimento | [Mixkit](https://mixkit.co/free-stock-video/parcels-on-a-conveyor-belt-20770/) | Mixkit Free License | `data/raw/videos/dominio/` |

As contagens reais, feitas à mão, ficam em `data/raw/videos/contagens.csv` (colunas `video,contagem_real`).

Os frames dos vídeos de domínio anotados por mim ficam em `data/frames/dominio/` e `data/labels/dominio/` (fora do Git). Guia de anotação: [`docs/anotacao.md`](docs/anotacao.md).

## Abordagem

*A completar (diagrama do pipeline em Mermaid na etapa 8).*

## Resultados

*A completar na etapa 6. A tabela completa fica em `reports/resultados.md`.*

## Limitações e próximos passos

*A completar na etapa 8.*

## Como correr localmente

Requisitos: [uv](https://docs.astral.sh/uv/) e, para treinar, uma GPU NVIDIA (o projeto foi desenvolvido numa RTX 4060 Laptop com 8 GB).

```bash
uv sync                    # cria o ambiente com Python 3.12 e as versões fixadas em uv.lock
uv run pytest              # corre os testes
uv run streamlit run demo/app.py
```

## Estrutura

```
demo/                   demo Streamlit (app.py, requirements.txt só para CPU)
configs/                linha de contagem por vídeo (lines.yaml)
src/conveyor_counter/   código do projeto (pacote Python)
tests/                  testes (pytest)
data/raw/               dados originais (fora do Git)
data/frames, labels/    frames extraídos e anotações do teste de domínio
data/processed/         dataset unido e redividido (gerado por script)
data/samples/           amostra pequena para a demo
models/                 pesos treinados (fora do Git)
notebooks/              exploração
reports/                resultados e figuras
```

## Licenças

- **Código deste projeto:** AGPL-3.0, herdada do Ultralytics.
- **Ultralytics YOLO:** [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). É uma licença *copyleft* forte: quem distribui software que usa o Ultralytics, **ou o disponibiliza como serviço numa rede** (por exemplo, a demo Streamlit), tem de publicar o código-fonte completo sob uma licença compatível. Num projeto de portfolio público, isto cumpre-se publicando o repositório. Uma empresa que quisesse usar este sistema num produto fechado teria de abrir o código, comprar a licença Enterprise da Ultralytics ou trocar o detetor por um com licença permissiva (por exemplo, YOLOX ou o RT-DETR no repositório original, ambos com licença Apache-2.0).
- **Dados:** cada fonte mantém a sua licença (ver as tabelas acima). O CC BY 4.0 obriga a citar o autor, o que é feito acima.
