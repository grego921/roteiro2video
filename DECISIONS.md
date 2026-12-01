# Decisoes e divergencias da documentacao

Este arquivo registra onde a implementacao divergiu (ou precisou decidir
algo nao especificado) em relacao ao briefing original, e por que. Todas as
APIs externas foram verificadas por busca na documentacao atual antes de
escrever o codigo de integracao; mesmo assim, como as bibliotecas mudam,
**reconfirme os pontos abaixo contra o README/HF atual de cada projeto antes
de rodar em producao**, especialmente se o notebook falhar numa chamada de
API.

## 1. FLUX na GPU T4 (opcao avancada) -- removida

O briefing original pedia uma opcao avancada de FLUX na T4 usando um
checkpoint quantizado NF4 em fp16. Na pesquisa, os unicos pacotes NF4
publicados e documentados para isso (ex.: `sayakpaul/flux.1-dev-nf4-pkg`,
`diffusers/FLUX.1-dev-bnb-4bit`) sao todos baseados em **FLUX.1-dev**, cuja
licenca (`flux-1-dev-non-commercial-license`) e explicitamente nao
comercial -- e o briefing lista FLUX.1-dev como **proibido** por esse
motivo.

Decisao: a opcao de FLUX na T4 nao foi implementada. O perfil T4
(`gpu_profiles.T4_PROFILE`) usa somente SDXL (fp16), que ja e a opcao
primaria da tabela do briefing para essa GPU. `images/flux_backend.py` so
suporta `black-forest-labs/FLUX.1-schnell` (Apache-2.0) e e usado apenas no
perfil A100. Se mais tarde surgir um checkpoint NF4 de **schnell**
devidamente licenciado, `gpu_profiles.py`/`FluxBackend` podem ser estendidos
para oferecer FLUX como opcao avancada na T4.

## 2. Resolucoes do perfil A100

O briefing so especificou resolucoes para a T4 (1344x768 / 768x1344 /
1024x1024). Para a A100 (FLUX.1-schnell), escolhemos 1360x768 / 768x1360 /
1024x1024 -- multiplos de 16 (requisito do FLUX) proximos as resolucoes da
T4, para manter a mesma proporcao visual entre os dois perfis. Ajuste
`gpu_profiles.A100_PROFILE.resolutions` se quiser outra resolucao.

## 3. LLM opcional de apoio (prompts de imagem)

Usamos `Qwen/Qwen2.5-0.5B-Instruct` como default em `llm.py`. Os tamanhos
0.5B/1.5B/7B/14B/32B da familia Qwen2.5 sao Apache-2.0; o tamanho **3B** usa
a "Qwen Research License" (uso nao comercial) e por isso **nao** foi
escolhido como default. Se trocar de modelo, confirme a licenca do tamanho
especifico antes de usar.

## 4. Vozes pt-BR do Kokoro

Nao foi possivel abrir o `VOICES.md` oficial do `hexgrad/Kokoro-82M`
diretamente durante a pesquisa; a existencia de `pf_dora` (feminina),
`pm_alex` e `pm_santa` (masculinas) como vozes brasileiras foi confirmada
por fontes secundarias (espelhos no Hugging Face, paginas de catalogo de
vozes). O briefing ja cita exatamente essas tres, e a pesquisa nao encontrou
nada contradizendo isso. Recomendacao: na primeira execucao real no Colab,
rode `KPipeline(lang_code="p")` e confira a lista de vozes suportada pela
versao instalada antes de depender de um `voice_id` especifico em produção.

## 5. Chatterbox Multilingual: caminho de import e API

A pesquisa indica import de `chatterbox.mtl_tts.ChatterboxMultilingualTTS`,
com `.from_pretrained(device=...)` e `.generate(texto, language_id=...,
audio_prompt_path=...)`, sample rate em `model.sr`. O README oficial
(`resemble-ai/chatterbox`) tambem menciona um parametro `t3_model` (V2 vs
V3) que nao foi exposto em `ChatterboxBackend` -- se a versao instalada
exigir esse parametro explicitamente, adicione-o em
`tts/chatterbox_backend.py`.

## 6. faster-whisper: `word_timestamps`

Confirmado: `word_timestamps=True` e passado para `WhisperModel.transcribe()`,
nao para o construtor de `WhisperModel`. `captions.py` segue esse padrao.

## 7. Grafo de filtros do FFmpeg (Ken Burns + crossfade + audio)

Nao existe uma unica fonte canonica que combine `zoompan` (Ken Burns) +
`xfade` (crossfade) + concatenacao de audio + mixagem de musica num unico
`filter_complex` para N imagens -- `assemble.py` foi escrito combinando os
filtros documentados individualmente (wiki do FFmpeg para `xfade` e
`zoompan`), com a seguinte escolha de design, derivada e verificada por
calculo (nao copiada de um tutorial):

- Cada clipe de imagem, **exceto o ultimo**, e renderizado com
  `crossfade_seconds` extras no final (`_rendered_clip_durations()`); esse
  tempo extra alimenta a transicao com o proximo clipe, em vez de ser
  "roubado" do tempo de tela da cena.
- Por telescopagem dos `xfade` sucessivos, isso faz a duracao final do
  video bater exatamente com a soma das duracoes das cenas -- a mesma
  duracao da narracao concatenada (concat simples, sem overlap). Sem esse
  ajuste, o video (encurtado pelos crossfades) e o audio (concatenado sem
  encurtar) ficariam dessincronizados ao final.
- A primeira versao deste calculo (sem o preenchimento extra) foi escrita,
  verificada manualmente por simulacao e descartada por produzir exatamente
  esse descompasso; o `test_assemble.py` cobre a duracao total esperada.

Este repositorio foi desenvolvido numa maquina sem GPU e, no inicio, sem
FFmpeg instalado -- os testes que dependem dele (`test_assemble.py`,
`test_e2e.py`) tem um marcador (`@requires_ffmpeg`) que os pula
automaticamente se `ffmpeg`/`ffprobe` nao estiverem no PATH. Depois, um
build real do FFmpeg foi baixado so para rodar esses testes de verdade, o
que revelou um bug real no `zoompan` -- ver secao 10.

## 8. `JobSpec` com `dataclasses`, nao `pydantic`

O briefing permitia dataclass ou pydantic. Optamos por `dataclasses` da
stdlib (com `to_dict`/`from_dict`/`save`/`load` escritos a mao) para manter
o nucleo do pipeline sem nenhuma dependencia externa alem de `numpy` e
`pillow` -- o que facilita rodar os testes com backends falsos em qualquer
maquina, sem instalar nada pesado.

## 9. Resolucao de geracao vs. resolucao de exportacao (pedido depois do primeiro briefing)

Pediram explicitamente que o video final pudesse ser exportado em dois
formatos de distribuicao: vertical estilo TikTok e YouTube em 1280x720.
Isso e DIFERENTE da resolucao de geracao de imagem da tabela original
(1344x768 etc. na T4) -- aquela e otimizada para o modelo/GPU, nao para
distribuicao final.

Decisao: `JobSpec` agora separa as duas explicitamente --
`image_resolution` (geracao, opcional) e `video.width/height` (exportacao
final, opcional). Quando `video.width/height` nao e definido,
`JobSpec.export_resolution()` usa `config.EXPORT_RESOLUTIONS[aspect_ratio]`:
`16:9` -> 1280x720 (YouTube), `9:16` -> 1080x1920 (TikTok/Reels/Shorts),
`1:1` -> 1080x1080. Quando `image_resolution` nao e definido,
`JobSpec.generation_resolution()` cai de volta para a mesma resolucao de
exportacao (comportamento antigo, mantido para nao quebrar quem ja usava
`job.video.width/height` sozinho). O notebook preenche as duas a partir do
`aspect_ratio` escolhido: `image_resolution` vem do perfil de GPU,
`video.width/height` vem de `EXPORT_RESOLUTIONS`. A montagem com FFmpeg ja
reescala a imagem gerada para o tamanho final, entao as duas resolucoes
podem divergir livremente (e na pratica quase sempre divergem).

## 10. Bug real do zoompan: `d` e por FRAME DE ENTRADA, nao total

Verificado na pratica (ver secao 7 acima, depois de baixar um build real do
FFmpeg para testar): a primeira versao de `assemble.py` usava
`-loop 1 -t {duracao} -i imagem.png` como entrada de cada clipe. Isso faz o
ffmpeg decodificar dezenas de frames de entrada IDENTICOS (a ~25fps padrao)
durante `duracao` segundos. O parametro `d` do `zoompan` e "frames de saida
por frame de ENTRADA" -- com dezenas de frames de entrada identicos, cada
um gera `d` frames de saida, inflando a duracao em dezenas de vezes (um
clipe de 2.5s virou ~160s; o video de 3 cenas inteiro foi de ~6s esperados
para 104s reais). Corrigido usando `-loop 1 -framerate 1 -t 1` (garante
exatamente 1 frame de entrada) e controlando a duracao real so pelo filtro
(`zoompan`'s `d` ou, sem Ken Burns, `loop=loop=-1:size=1,trim=duration=X`).
Confirmado com `ffprobe` no clipe isolado e no pipeline de ponta a ponta
(25 testes, incluindo os 5 que dependem de FFmpeg, passando com um build
GPL real equivalente ao que o Colab instala).

## 11. Alinhamento de audio enviado pelo usuario (`voice.mode="uploaded"`)

O briefing pede para "alinhar o texto das cenas ao audio". A implementacao
(`tts/uploaded.py`) faz isso de forma simples: transcreve o audio inteiro
com `word_timestamps=True` e distribui as palavras transcritas
sequencialmente pelas cenas, na mesma contagem de palavras do roteiro de
cada cena. Isso assume que a narracao enviada segue o roteiro de perto (sem
grandes improvisos); roteiros muito diferentes do audio podem gerar cortes
levemente errados. Nao foi implementado um alinhamento fonetico/semantico
mais sofisticado (ex.: forced alignment), por estar fora do escopo da Fase 1.

## 12. chatterbox-tts fora do install padrao (conflito real de versao, achado testando no Colab)

Testando de verdade no Colab (Python 3.13), `pip install -e ".[colab]"`
com `chatterbox-tts` junto deu um conflito de resolucao de dependencias
sem solucao possivel dentro do mesmo ambiente:

- `chatterbox-tts==0.1.7` trava **varias** dependencias em versoes EXATAS:
  `torch==2.6.0`, `transformers==5.2.0`, `diffusers==0.29.0`,
  `safetensors==0.5.3`, `librosa==0.11.0`, `conformer==0.3.2`,
  `pykakasi==2.3.0`, `gradio==6.8.0`, entre outras.
- `diffusers==0.29.0` e INCOMPATIVEL com `diffusers>=0.31`, que o projeto
  exige para o `FluxPipeline` (perfil A100) existir -- `FluxPipeline` so
  foi adicionado ao diffusers na versao 0.30. Instalar chatterbox-tts
  junto do resto do stack quebraria FLUX (e, por tabela, bloquearia o
  modo `kokoro` padrao para QUALQUER usuario, ja que o pip aborta a
  resolucao inteira ao encontrar esse conflito -- isso foi o que
  realmente aconteceu ao rodar a Celula 1 pela primeira vez no Colab).

Decisao: `chatterbox-tts` saiu do extra `colab` do `pyproject.toml` e
virou um extra separado (`clone`), nao instalado por padrao. O notebook
(`tts.mode == "clone"`, Celula 3) instala sob demanda com
`pip install --no-deps chatterbox-tts`, assumindo o risco de rodar com
`diffusers`/`transformers` mais novos do que o pacote foi testado -- pode
falhar em tempo de execucao (nao so na instalacao) se o chatterbox-tts
usar alguma API interna que mudou entre as versoes. Se isso acontecer,
a alternativa seria rodar a clonagem de voz num Colab **separado**, numa
celula que instala SO chatterbox-tts (com suas versoes exatas) e nao usa
SDXL/FLUX naquela mesma sessao.

**Isso so foi descoberto rodando de verdade no Colab** -- os testes deste
repositorio usam backends falsos e nao instalam nenhuma dependencia
pesada, entao esse tipo de conflito de resolucao do pip nunca apareceria
neles. Ver tambem as secoes 1, 9 e 10, que documentam outros problemas
encontrados do mesmo jeito (so na execucao real).

## 13. kokoro/misaki: instalados --no-deps (o extra `misaki[en]` forca um spacy pre-release)

`kokoro` e `misaki` ja eram instalados direto do GitHub (nao do PyPI) por
causa do cap `Requires-Python <3.13`, desatualizado nos dois pacotes (ver
secao 4, sobre as vozes, onde isso e mencionado de passagem). Mesmo
instalando do GitHub, o pip ainda falhava: o `pyproject.toml` do kokoro
exige `misaki[en]>=0.9.4`, e o extra `en` do misaki traz
`spacy-curated-transformers` junto com `spacy`.

**Investigado ao vivo no Colab** (instalando pacotes isoladamente numa
celula de diagnostico, em vez de so ler a mensagem de erro): `spacy`
sozinho (3.8.18) instala sem problema no Python 3.13 -- tem wheel
manylinux para `cp313`, e todas as suas dependencias tambem (as que
pareciam nao ter wheel, como `srsly`/`wasabi`/`catalogue`/`typer`, sao
pacotes puramente Python, com wheel `py3-none-any`, entao funcionam em
qualquer versao). O problema real e que `spacy-curated-transformers`
(parte do extra `[en]`) tem um requisito de versao que faz o resolvedor do
pip **retroceder ate um pre-release do spacy** (`spacy==4.0.0.dev3`) para
tentar satisfazer os dois ao mesmo tempo -- e esse pre-release so tem
`.tar.gz` (sem wheel), e sua compilacao falha (`installing build
dependencies for spacy did not run successfully`, exit code 1, sem mais
detalhes no output -- essa falta de detalhe foi o que escondeu a causa
real por mais tempo).

Como a voz padrao deste projeto e em portugues (`lang_code="p"`), o G2P em
ingles de verdade (a parte que *usa* spacy para analise linguistica) nunca
chega a ser exercitado em tempo de execucao. O problema e que
`misaki/__init__.py` importa os submodulos `en` e `espeak`
incondicionalmente (nao sob demanda por idioma), entao so o *import* de
`misaki` ja exige que `spacy`, `num2words`, `phonemizer-fork` (pacote que
fornece o modulo `phonemizer`) e `espeakng-loader` estejam instalados --
mesmo que o codigo deles nunca rode de fato para portugues.

Decisao: `kokoro` e `misaki` sao instalados com `pip install --no-deps`
direto do GitHub (Celula 1), pulando o extra `[en]` do misaki (e portanto
`spacy-curated-transformers`) por completo. Os deps REAIS que os dois
precisam para serem **importados** (nao so para o G2P em ingles de
verdade funcionar) foram declarados diretamente no `pyproject.toml` deste
projeto -- `huggingface_hub`, `loguru` (kokoro); `addict`, `regex`,
`spacy` (plano, sem extras), `num2words`, `phonemizer-fork`,
`espeakng-loader` (misaki) -- para serem resolvidos normalmente junto com
o resto do stack, sem o `spacy-curated-transformers` que causava o
retrocesso. Confirmado ao vivo: `import kokoro` e
`KPipeline(lang_code="p")` funcionam com essa combinacao.

## 14. SDXLBackend: `pipe.enable_vae_slicing()` nao existe no diffusers 0.42.1 (achado testando no Colab)

Ao rodar a Celula 3 de verdade pela primeira vez (T4, SDXL), o construtor
de `SDXLBackend` falhou com `AttributeError: 'StableDiffusionXLPipeline'
object has no attribute 'enable_vae_slicing'` -- logo apos o modelo
`stabilityai/stable-diffusion-xl-base-1.0` terminar de baixar (7.11GB) e
carregar na GPU.

Confirmado ao vivo (instanciando o mesmo pipeline isoladamente numa
celula de diagnostico): no diffusers 0.42.1, `StableDiffusionXLPipeline`
perdeu o atalho de conveniencia `enable_vae_slicing()`/`enable_vae_tiling()`
que pipelines mais antigos do diffusers expunham. O VAE (`pipe.vae`, um
`AutoencoderKL`) continua implementando `enable_slicing()`/
`disable_slicing()` normalmente -- so o atalho no nivel do pipeline e que
sumiu.

Decisao: trocar `self._pipe.enable_vae_slicing()` por
`self._pipe.vae.enable_slicing()` em `sdxl_backend.py`, chamando o metodo
direto no VAE em vez do atalho do pipeline.

## 15. captions.py: faster-whisper quebrado com qualquer `av` novo (`metadata_errors` removido)

Apos corrigir o SDXL (secao 14), a Celula 3 avancou ate a etapa de
legendas e falhou com `TypeError: open() got an unexpected keyword
argument 'metadata_errors'`, dentro de `faster_whisper/audio.py`
(`decode_audio`), que chama `av.open(path, mode="r",
metadata_errors="ignore")`.

Testado ao vivo: o pacote `av` 19.0.2 (o que o pip resolve por padrao,
unica wheel manylinux cp313 na epoca) nao tem mais esse kwarg. Tentei
downgrade para `av==18.1.1` (ainda com wheel `cp311-abi3`, compativel) --
o erro persiste identico, entao a remocao e mais antiga do que essa
versao. Versoes mais antigas o suficiente para talvez ainda ter o kwarg
(ex.: 14.x) nao tem wheel pre-compilada para Python 3.13 (seria preciso
compilar do source, o que falha no Colab sem toolchain completa) --
perseguir a versao exata de `av` que ainda aceita `metadata_errors` E tem
wheel cp313 nao e um caminho confiavel.

Decisao: nao depender do caminho de decodificacao de audio do
faster-whisper (`decode_audio`, baseado em PyAV) de jeito nenhum.
`WhisperModel.transcribe()` so chama `decode_audio()` quando o argumento
`audio` NAO e um `np.ndarray` -- se receber o array ja pronto, pula esse
codigo inteiro. `captions.py` agora le o .wav com `soundfile` (ja uma
dependencia), reamostra para 16kHz (a taxa que o feature extractor do
Whisper espera; `scipy.signal.resample_poly`, nova dependencia leve) e
passa o array direto para `transcribe()`. Isso elimina a dependencia
funcional de `av` por completo (ele continua instalado, como dependencia
transitiva do faster-whisper/ctranslate2, so nao e mais chamado pelo
nosso codigo).

## 16. captions.py: faster-whisper em CUDA quebra por versao de cuBLAS (`libcublas.so.12`)

Depois de corrigir o `av`/`metadata_errors` (secao 15), a Celula 3 chegou
a decodificar o audio e chamar `WhisperModel.transcribe()`, e falhou com
`RuntimeError: Library libcublas.so.12 is not found or cannot be loaded`.

Causa: o `ctranslate2` (backend do faster-whisper) e distribuido com
binarios pre-compilados contra uma versao especifica da CUDA/cuBLAS
(cu12). O Colab instalou `torch` com `cu13` (CUDA 13) nesta imagem, entao
so existe `libcublas.so.13` no sistema -- `device="cuda"` no
`WhisperModel` falha ao carregar a lib que espera.

Decisao: trocar o default de `device` em `transcribe_with_timestamps` de
`"cuda"` para `"cpu"` (e `compute_type` de `"float16"` para `"int8"`,
mais rapido em CPU). A narracao de um video costuma ter poucos segundos a
poucos minutos de audio; transcrever isso com o modelo "small" em CPU e
rapido o bastante para nao valer a pena perseguir qual combinacao exata
de `torch`/`ctranslate2`/CUDA teria libs compativeis -- e essa
combinacao pode mudar a qualquer momento conforme o Colab atualiza a
imagem padrao.

## 17. Removido o suporte a Google Drive do notebook (pedido do usuario)

O usuario pediu explicitamente para tirar a opcao de usar o Google Drive
do notebook, ja que nunca vai usa-la: "tire a opcao de usar o google
drive pois nao farei uso dele". A opcao `usar_drive_para_salvar` (e o
`drive.mount()` condicional que ela controlava) foi removida por
completo da Celula 2 -- o armazenamento agora e incondicionalmente o
disco temporario do Colab (`/content/roteiro2video_output`). As Celulas
3 e 4 agora sempre chamam `files.download()` no video final (antes so
baixava se a opcao do Drive estivesse desmarcada). A Celula 2 tambem
passou a imprimir um resumo da configuracao usada no video (aspect
ratio, voz, fps, legendas, musica) junto com o caminho do projeto.
