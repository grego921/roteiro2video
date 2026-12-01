# Licencas

Este repositorio (codigo em `src/`, `notebooks/`, `tests/`) e licenciado sob
**MIT**. A tabela abaixo lista a licenca de cada modelo/dependencia externa
usada, e qualquer restricao relevante. **Confirme a licenca atual na fonte
antes de uso comercial** -- modelos de IA mudam de licenca com alguma
frequencia.

| Componente | Licenca | Observacoes |
|---|---|---|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (voz padrao) | Apache-2.0 | Nao clona voz. |
| [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) (voz clonada) | MIT | Clona a partir de ~10s de audio de referencia. Saida com marca d'agua inaudivel. So use com consentimento do dono da voz (`consent_confirmed=true`). |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (legendas) | MIT | Baseado no CTranslate2; os pesos do Whisper (OpenAI) usados por ele sao MIT. |
| [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (imagens, perfil T4) | CreativeML Open RAIL++-M | Permite uso comercial, com restricoes de uso indevido (geracao de conteudo ilegal, desinformacao, etc. -- ver licenca completa). |
| [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) (imagens, perfil A100) | Apache-2.0 | Distilado para poucos passos (`guidance_scale=0`, ~4 steps). |
| **FLUX.1-dev** | ~~flux-1-dev-non-commercial-license~~ | **Nao usado neste projeto** (licenca nao comercial) -- ver [DECISIONS.md](DECISIONS.md#1-flux-na-gpu-t4-opcao-avancada--removida). |
| **MusicGen** | ~~pesos nao comerciais~~ | **Nao usado**: musica de fundo e sempre um arquivo enviado pelo usuario. |
| **XTTS-v2** | ~~licenca Coqui (so uso nao comercial)~~ | **Nao usado**: ver Chatterbox acima para clonagem de voz. |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (LLM opcional de prompts) | Apache-2.0 | O tamanho 3B da mesma familia usa a Qwen Research License (nao comercial) -- evitado como default, ver DECISIONS.md. |
| [diffusers](https://github.com/huggingface/diffusers) | Apache-2.0 | |
| [transformers](https://github.com/huggingface/transformers) | Apache-2.0 | |
| [accelerate](https://github.com/huggingface/accelerate) | Apache-2.0 | |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | |
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU (HPND) | |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause | |
| [FFmpeg](https://ffmpeg.org/legal.html) | LGPL-2.1+ (ou GPL-2.0+, dependendo do build/dos componentes habilitados) | So e **chamado** via `subprocess` (nao e vinculado/redistribuido pelo nosso codigo); o Colab ja traz um binario de FFmpeg instalado via `apt`. Se algum dia este repositorio passar a **distribuir** um binario de FFmpeg (ex.: empacotado num instalador), reavalie a licenca do build especifico usado. |

## Sobre a clonagem de voz

O modo `voice.mode="clone"` (Chatterbox) **exige**
`voice.consent_confirmed=true` e so deve ser usado com audios de referencia
que voce tem permissao para clonar. O notebook exibe um aviso sobre isso
antes de habilitar essa opcao no formulario. `config.VoiceConfig.validate()`
recusa com erro explicativo qualquer `job.json` com `mode="clone"` e
`consent_confirmed` ausente/falso.
