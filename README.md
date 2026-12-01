# roteiro2video

Ferramenta open source que transforma um **roteiro em texto** em um **video
(mp4)** narrado, composto por imagens estaticas geradas por IA (uma por
cena, 5-10s cada, com transicao suave entre elas), legendas e musica de
fundo opcional.

Fase 1 (este repositorio): biblioteca Python (`src/roteiro2video/`) + um
notebook do Google Colab (`notebooks/roteiro2video_colab.ipynb`) que roda o
pipeline completo numa GPU T4 ou A100 gratuita/Pro do Colab.

Fase 2 (planejada, nao implementada aqui -- ver [Fase 2](#fase-2-planejada)).

## Restricoes do Colab (leia antes de usar)

Este projeto segue a FAQ oficial do Colab. Em particular, o notebook:

- **Nao** tenta evitar a desconexao por ociosidade (nada de scripts de
  "keep-alive", cliques automaticos, etc.).
- **Nao** expõe nenhum servico web a partir do Colab (sem ngrok,
  cloudflared, localtunnel, Gradio `share=True` ou qualquer outro tunel). A
  interface e o proprio notebook.
- **Nao** usa multiplas contas para contornar limites de uso.

Desconexoes do runtime sao tratadas de forma legitima: tudo e salvo no
Google Drive a cada etapa e a cada cena (`manifest.json`), e reexecutar o
notebook **retoma de onde parou**, sem refazer o que ja esta pronto (ver
[Checkpoint e retomada](#checkpoint-e-retomada)).

## Como usar no Colab

1. Abra `notebooks/roteiro2video_colab.ipynb` no Google Colab.
2. Em **Runtime > Change runtime type**, escolha um acelerador de GPU (T4 ou
   A100, dependendo do seu plano).
3. Rode a celula 1 (monta o Drive, instala dependencias, mostra a GPU e o
   perfil detectado).
4. Preencha o formulario da celula 2 (roteiro, voz, proporcao, legendas,
   musica) e rode a celula.
5. Rode a celula 3 ("Gerar video"). O progresso por etapa/cena aparece com
   barras `tqdm`; ao final, o video e exibido inline e o caminho no Drive e
   impresso.
6. Se o runtime cair ou alguma cena falhar, rode a celula 4
   ("Retomar/refazer falhas") -- ela reaproveita tudo que ja esta pronto.

### Teste manual pedido (T4 e depois A100)

Para validar o notebook de ponta a ponta:

1. Com GPU **T4**: rode as 4 celulas, do inicio ao fim, com um roteiro curto
   (2-3 paragrafos). Confirme que `gpu_profiles.detect_gpu_profile()` imprime
   `t4`, que as imagens saem em 1344x768 (16:9) e que `final.mp4` e gerado em
   `Drive/roteiro2video/<project_id>/final.mp4`.
2. No meio da geracao (ex.: apos a etapa de audio), interrompa o runtime
   manualmente (**Runtime > Interrupt execution** ou desconecte). Rode a
   celula 4 e confirme que as cenas ja prontas **nao** sao refeitas (os logs
   de `tqdm`/prints indicam "pulando" para elas).
3. Troque para GPU **A100** (**Runtime > Change runtime type**) e repita o
   passo 1. Confirme que o perfil detectado e `a100`, que o backend de
   imagem usado e FLUX.1-schnell (bf16) e que a resolucao passa a ser
   1360x768 (16:9).
4. Teste os tres modos de voz (`kokoro`, `clone` com um audio de referencia
   seu e confirmando o consentimento, `uploaded` com um audio de narracao
   pronto) e os dois estilos de legenda (`word_highlight`, `classic`).

## Instalacao local (desenvolvimento, sem GPU)

O nucleo do pipeline (divisao de cenas, manifest/checkpoint, config,
montagem com FFmpeg) nao depende de GPU nem dos modelos pesados -- so o
FFmpeg precisa estar instalado no PATH. Isso permite desenvolver e rodar os
testes (com backends falsos) em qualquer maquina:

```powershell
python -m pip install -e ".[dev]"
pytest
```

As dependencias pesadas (torch, diffusers, kokoro, chatterbox-tts,
faster-whisper, ...) ficam no extra `colab`, instalado automaticamente pela
celula 1 do notebook:

```powershell
python -m pip install -e ".[colab]"
```

## Estrutura do repositorio

```
roteiro2video/
  pyproject.toml
  README.md
  DECISIONS.md            # divergencias da documentacao, escolhas de projeto
  LICENSES.md             # licenca de cada modelo/dependencia
  src/roteiro2video/
    config.py              # JobSpec (dataclasses), carregar/salvar job.json
    scenes.py               # divisao do roteiro em cenas + prompts de imagem
    llm.py                   # LLM pequeno opcional (Qwen2.5-Instruct) p/ refinar prompts
    gpu_profiles.py          # deteccao de GPU (T4/A100) e parametros por perfil
    manifest.py              # checkpoint/retomada, escrita atomica
    storage.py               # armazenamento local (ou Drive montado) -- sem codigo de Colab
    tts/                      # kokoro_backend, chatterbox_backend, uploaded, fake
    images/                   # sdxl_backend, flux_backend, fake
    captions.py               # faster-whisper -> .srt / .ass (word_highlight)
    assemble.py                # montagem com FFmpeg (zoompan + xfade + mix de audio)
    pipeline.py                 # run_job(job, backends, storage, progress_cb)
  notebooks/roteiro2video_colab.ipynb
  tests/
```

## Duas resolucoes: geracao das imagens vs. video final exportado

`aspect_ratio` ("16:9", "9:16" ou "1:1") controla duas resolucoes
**independentes**:

- **Geracao das imagens** (SDXL/FLUX): a resolucao otimizada para o
  modelo/GPU, vinda de `gpu_profiles.resolution_for()` (ex.: 1344x768 na T4
  para 16:9) -- guardada em `JobSpec.image_resolution`.
- **Video final exportado** (`final.mp4`): o padrao de distribuicao do
  formato escolhido -- guardado em `JobSpec.video.width/height` (se
  definido) ou, por padrao, em `config.EXPORT_RESOLUTIONS`:
  - `16:9` -> **1280x720** (YouTube)
  - `9:16` -> **1080x1920** (TikTok / Reels / Shorts)
  - `1:1` -> 1080x1080 (feed quadrado)

A montagem (`assemble.py`) sempre reescala para a resolucao final na
montagem com FFmpeg, independente da resolucao em que as imagens foram
geradas -- `JobSpec.export_resolution()` / `JobSpec.generation_resolution()`
resolvem cada uma. O notebook ja preenche as duas automaticamente a partir
de `aspect_ratio` (celula 2).

## Pipeline

1. **Cenas**: o roteiro e dividido em cenas de 5-10s (heuristica de ~2,5
   palavras/segundo; frases curtas sao agrupadas, frases longas sao
   quebradas). Cada cena recebe um `image_prompt` (heuristica, ou refinado
   por um LLM pequeno opcional).
2. **Audio**: a narracao de cada cena e gerada (Kokoro, Chatterbox, ou
   alinhada a um audio enviado pelo usuario via faster-whisper), medindo a
   duracao real de cada cena.
3. **Imagens**: uma imagem por cena, com semente fixa
   (`seed_base + indice_da_cena`), liberando a GPU entre etapas.
4. **Legendas**: a narracao completa (todas as cenas concatenadas) e
   transcrita com `word_timestamps=True`; gera `.srt` e `.ass`
   (`word_highlight` destaca a palavra atual via karaoke `\k`).
5. **Montagem**: FFmpeg (chamado via `subprocess`, sem MoviePy) aplica Ken
   Burns (`zoompan`) e crossfade (`xfade`) entre as cenas, mistura
   narracao + musica (musica baixa) e queima a legenda se configurado.
6. **Exportacao**: `final.mp4`, mais `images/`, `audio/`, `captions/` e
   `scenes.json` separados, para reedicao em Kdenlive/DaVinci Resolve.

## Checkpoint e retomada

Tudo fica em `Drive/roteiro2video/<project_id>/`: `job.json`,
`manifest.json`, `scenes.json`, `images/`, `audio/`, `captions/`,
`final.mp4`. `manifest.json` guarda o status (`pending`/`done`/`failed`) e um
hash dos inputs de cada etapa e de cada cena; ao reexecutar, o que ja esta
`done` com o mesmo hash e pulado. Toda escrita e atomica (`.tmp` + rename).
Falha numa cena (ex.: GPU sem memoria) nao interrompe as outras: ela fica
`failed` e e listada ao final, podendo ser refeita sozinha.

## Modos de voz

- `kokoro`: voz padrao, nao clonada (Kokoro-82M, Apache-2.0).
- `clone`: clonagem de voz (Chatterbox Multilingual, MIT) a partir de ~10s
  de audio de referencia. **So funciona com `consent_confirmed=true`** --
  clone apenas vozes que voce tem permissao para usar. A saida leva uma
  marca d'agua inaudivel, conforme o projeto original.
- `uploaded`: voce envia uma narracao ja gravada; ela e transcrita e
  alinhada as cenas do roteiro (sem sintese de voz).

## Fase 2 (planejada)

Um site em **Next.js**, hospedado na **Vercel**, funcionando so como
interface: cria um `job.json` (o mesmo formato usado aqui) e o envia para
uma GPU sob demanda (Modal ou RunPod serverless), que executa
`roteiro2video.pipeline.run_job()` -- a mesma funcao usada pelo notebook,
sem alteracao. O resultado vai para um armazenamento de objetos (ex.: S3 /
R2), e o site consulta o status por polling (as Vercel Functions tem limite
de tempo de execucao, entao nao podem esperar a geracao terminar numa unica
chamada).

Para isso ser possivel sem reescrever o nucleo:

- `pipeline.run_job()` nunca importa nada especifico de Colab/Drive -- isso
  entra so via `storage.py` (uma implementacao futura poderia salvar em S3
  em vez de numa pasta local).
- `JobSpec` (config.py) e inteiramente serializavel em JSON
  (`JobSpec.to_dict()`/`from_dict()`/`save()`/`load()`), pronta para ser o
  corpo de uma requisicao de API.

## Licencas

Ver [LICENSES.md](LICENSES.md) para a licenca de cada modelo/dependencia e
suas restricoes. Este repositorio (o codigo em `src/` e `notebooks/`) e MIT.
