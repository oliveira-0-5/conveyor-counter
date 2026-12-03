# Como publicar a demo

A demo (`demo/app.py`) corre em CPU com o modelo ONNX (`models/yolo26n_pseudo.onnx`, 10 MB) e inclui 3 exemplos já processados (`data/samples/`, cerca de 8 MB). Com as dependências só de CPU, o pico de memória medido foi de **~730 MB** a processar um clip de 17 s em 1080p. As dependências de treino (PyTorch com CUDA, vários GB) não são precisas.

## Antes de publicar
1. **Repositório público no GitHub.** É obrigatório: o Ultralytics é AGPL-3.0, e uma demo acessível pela rede obriga a disponibilizar o código-fonte completo (ver a secção «Licenças» do README).
2. Confirmar que o Git contém:
   - `models/yolo26n_pseudo.onnx` (é o único modelo versionado; ver `.gitignore`);
   - `data/samples/*` (exemplos processados);
   - `demo/requirements.txt`, `packages.txt` e `.streamlit/config.toml`.
3. Testar localmente: `uv run streamlit run demo/app.py`.

## Opção 1: Streamlit Community Cloud (gratuito)

1. Entrar em <https://share.streamlit.io> com a conta do GitHub.
2. **Create app → Deploy a public app from GitHub**:
   - Repository: o repositório do projeto; Branch: `main`;
   - **Main file path: `demo/app.py`**;
   - **Advanced settings:** Python **3.12**. Em **Secrets**, colar a linha abaixo, que faz o rodapé da app ligar ao código-fonte:
     ```toml
     SOURCE_URL = "https://github.com/<utilizador>/<repositório>"
     ```
3. **Deploy.** A primeira instalação demora alguns minutos, porque o PyTorch para CPU tem cerca de 200 MB.

**Porque é que funciona com esta estrutura** ([documentação](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)):
- O Community Cloud procura o ficheiro de dependências **primeiro na pasta do entrypoint** (`demo/`) e só depois na raiz. Por isso usa o `demo/requirements.txt` (PyTorch só de CPU, versões iguais às do `uv.lock`) e ignora o `uv.lock` da raiz, que instalaria o PyTorch com CUDA.
- O `packages.txt` (pacotes do sistema) tem de estar **na raiz**. Instala o `libgl1`, de que o OpenCV precisa num servidor sem ambiente gráfico.
- O `.streamlit/config.toml` da raiz aumenta o limite de upload para 50 MB e desliga as estatísticas de utilização do Streamlit.

**Limites a ter em conta:**
- A documentação não indica a memória e o CPU disponíveis. Historicamente, cada app tem cerca de 1 GB de RAM, e a demo cabe nisso com pouca margem.
- O CPU é partilhado: espere 1 a 3 s de processamento por cada segundo de vídeo (foram 16 a 23 fps neste portátil).
- Uma app sem visitas durante alguns dias "adormece", e a primeira visita seguinte demora a acordar.

## Opção 2: Hugging Face Spaces (gratuito, mais memória)
O plano gratuito com CPU tem mais RAM, por isso é a alternativa se a opção 1 ficar sem memória.
1. Em <https://huggingface.co/new-space>, escolher o SDK **Docker**, com o modelo de Streamlit.
2. Usar o `demo/requirements.txt` no `Dockerfile` e instalar `libgl1` com `apt-get`.
3. Iniciar com `streamlit run demo/app.py --server.port 7860`.

## Privacidade e segurança
- Os vídeos carregados ficam numa pasta temporária do servidor, só durante a sessão. Não são guardados nem enviados a terceiros.
- A app define `YOLO_OFFLINE=1`, que desliga as verificações online e as estatísticas anónimas do Ultralytics, e `YOLO_AUTOINSTALL=False`, para que o servidor nunca instale pacotes enquanto corre.
- Os exemplos publicados não mostram pessoas (verificado frame a frame). As imagens do dataset 1, onde aparecem trabalhadores, nunca entram na demo.

## Atualizar os exemplos
```bash
uv run python -m conveyor_counter.synthetic_clips --demo   # turno sintético de 5 min
uv run python -m conveyor_counter.make_samples             # processa e grava em data/samples/
```
