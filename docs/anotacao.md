# Guia de anotação dos frames de domínio

> **Opcional.** O projeto não depende destas anotações: sem elas, a mudança de domínio é analisada de forma qualitativa, com exemplos visuais. Se os 30 frames de teste forem anotados, o código passa a calcular também o mAP no domínio novo. Os frames de adaptação só seriam usados numa extensão futura (curva de adaptação).

Este guia explica como anotar os 75 frames extraídos dos vídeos de domínio. As anotações servem para duas coisas:

- **`data/frames/dominio/test/`** (30 frames): medir quanto o modelo perde num ambiente novo. **Nunca entram no treino.**
- **`data/frames/dominio/adapt/`** (45 frames): curva de adaptação, ou seja, quanto o modelo recupera quando juntamos 0, 10, 25 ou 45 destes frames ao treino.

Tempo estimado: cerca de 1 minuto por frame, ou seja, 1h15 a 1h30 no total. Comece pelos frames de **teste**, que são os mais importantes.

## 1. Ferramenta: Label Studio (local e gratuito)

**Porquê o Label Studio:** corre no seu computador, por isso as imagens não saem dele. É open source (Apache-2.0) e exporta diretamente em formato YOLO.

**Alternativas consideradas:**
- **CVAT:** é muito bom, mas a versão local precisa de Docker e a versão online envia as imagens para um servidor.
- **Roboflow (plano gratuito):** no plano gratuito os projetos são públicos, o que significaria redistribuir frames de vídeos da Pexels e da Mixkit. As licenças desses sites restringem a redistribuição do conteúdo noutras plataformas.

### Instalar e abrir
O Label Studio corre num ambiente próprio, separado do projeto, para não misturar as dependências:

```bash
uvx --python 3.12 label-studio
```

Abre-se o browser em <http://localhost:8080>. Crie uma conta local; fica só no seu computador.

### Criar o projeto
1. **Create Project**, com o nome `dominio-test`.
2. Separador **Data Import**: arraste todas as imagens de `data/frames/dominio/test/`.
3. Separador **Labeling Setup**: escolha **Custom template**, apague o conteúdo e cole o conteúdo de [`configs/label_studio.xml`](../configs/label_studio.xml). Os nomes das classes (`box`, `bag`, `bottle`) **têm de ficar em inglês**, porque o código usa esses nomes.
4. **Save**.

Repita para um segundo projeto, `dominio-adapt`, com as imagens de `data/frames/dominio/adapt/`.

### Anotar
- Carregue numa imagem, escolha a classe (teclas `1`, `2`, `3`) e arraste um retângulo à volta do objeto.
- `Ctrl+Z` desfaz; com o rato sobre a imagem, a roda faz zoom.
- No fim de cada imagem, carregue em **Submit**. Uma imagem **sem objetos** também se submete, porque também é informação.

### Exportar
1. No projeto: **Export**, formato **YOLO**.
2. Descomprima o zip para:
   - `data/labels/dominio/test/` (projeto de teste)
   - `data/labels/dominio/adapt/` (projeto de adaptação)

O zip traz `labels/`, `images/` e `classes.txt`. O código lê o `classes.txt` e converte para os IDs do projeto, por isso a ordem das classes no export não importa.

## 2. Regras de anotação

O mais importante é a **consistência**: a mesma situação deve ser anotada sempre da mesma forma. Se tiver dúvidas num caso, aplique a regra abaixo em vez de decidir caso a caso.

| Classe | O que é | Exemplos |
|---|---|---|
| `box` | Caixa rígida de cartão ou papel | Caixas castanhas, brancas, com marca impressa; resmas embaladas |
| `bag` | Volume mole, sem forma fixa | Envelopes de plástico (pretos, brancos), sacos, malas, mochilas |
| `bottle` | Garrafa | Não deve aparecer nestes vídeos |

**Desenhar o retângulo:**
1. **Justo ao objeto:** o retângulo toca nos limites visíveis do objeto, sem margem.
2. **Só a parte visível:** numa caixa tapada ou cortada pela borda da imagem, anote o que se vê. Não adivinhe a parte escondida.
3. **Um retângulo por objeto:** em caixas encostadas ou empilhadas, faça um retângulo para cada uma, desde que se veja a separação. Se não se vir, não anote essa pilha.

**Anotar ou não:**
4. **Anote** se conseguir dizer que é uma caixa ou um saco e onde estão os limites, mesmo que esteja desfocado.
5. **Não anote** objetos visíveis em menos de cerca de 25 %, nem objetos tão desfocados que não consiga traçar os limites. Isto aplica-se, por exemplo, às pilhas ao fundo no vídeo da Mixkit.
6. **Anote todos os objetos, não só os que estão na passadeira.** O modelo não sabe onde está a passadeira: se vir uma caixa no fundo e ela não estiver anotada, a métrica conta-a como erro. A linha de contagem trata disso mais tarde.

**Casos específicos destes vídeos:**
- **`10472351` (cestos azuis):** anote a caixa dentro do cesto, não o cesto. Os cestos não são nenhuma das 3 classes.
- **`5903898` (triagem):** os envelopes de plástico pretos e brancos são `bag`. Os sacos amarelos e brancos em primeiro plano, fora da passadeira, também são `bag` se cumprirem a regra 4.
- **`mixkit-20770`:** as caixas grandes desfocadas em primeiro plano são `box` se se virem os limites.

## 3. Depois de anotar

Diga-me quando os ficheiros estiverem em `data/labels/dominio/`. Antes de usar as anotações, vou verificá-las:
- confirmar que todos os frames têm ficheiro de anotação;
- procurar caixas minúsculas (cliques acidentais, como os encontrados no dataset 2);
- desenhar as anotações sobre as imagens, para as rever juntos.
