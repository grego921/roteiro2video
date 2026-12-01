const GITHUB_URL = "https://github.com/grego921/roteiro2video";
const COLAB_URL =
  "https://colab.research.google.com/github/grego921/roteiro2video/blob/main/notebooks/roteiro2video_colab.ipynb";

const FEATURES = [
  {
    title: "Divisao automatica em cenas",
    description:
      "O roteiro e dividido em cenas de 5-10s por heuristica (ou por um LLM pequeno opcional), com um prompt de imagem por cena.",
  },
  {
    title: "Tres modos de voz",
    description:
      "Voz padrao (Kokoro-82M), clonagem com consentimento explicito (Chatterbox Multilingual) ou narracao enviada por voce.",
  },
  {
    title: "Imagens com IA",
    description: "SDXL (GPU T4) ou FLUX.1-schnell (GPU A100), com seed fixa por cena para manter coerencia visual.",
  },
  {
    title: "Legendas automaticas",
    description: "Transcricao por palavra (faster-whisper) exportada em .srt e .ass, com destaque de palavra atual.",
  },
  {
    title: "Ken Burns + crossfade",
    description: "Montagem com FFmpeg: zoom suave em cada imagem e transicao suave entre cenas.",
  },
  {
    title: "Checkpoint e retomada",
    description:
      "Tudo salvo no Google Drive a cada etapa/cena. Se o runtime cair, reexecutar retoma sem refazer o que ja esta pronto.",
  },
];

export default function Page() {
  return (
    <main>
      <span className="badge">Fase 1 -- biblioteca + notebook do Colab</span>
      <h1>Transforme um roteiro em texto em um video narrado</h1>
      <p className="lead">
        roteiro2video e uma ferramenta open source que gera um video (mp4) a partir de um roteiro: imagens
        estaticas feitas por IA, narracao, legendas e musica de fundo opcional. Roda numa GPU T4 ou A100 gratuita
        do Google Colab -- sem servidor, sem custo fixo.
      </p>

      <div className="cta-row">
        <a className="btn btn-primary" href={COLAB_URL} target="_blank" rel="noreferrer">
          Abrir o notebook no Colab
        </a>
        <a className="btn btn-secondary" href={GITHUB_URL} target="_blank" rel="noreferrer">
          Ver codigo no GitHub
        </a>
      </div>

      <section>
        <h2>Como funciona</h2>
        <div className="pipeline-steps">
          <span className="step">Roteiro</span>
          <span className="arrow">&rarr;</span>
          <span className="step">Cenas</span>
          <span className="arrow">&rarr;</span>
          <span className="step">Audio</span>
          <span className="arrow">&rarr;</span>
          <span className="step">Imagens</span>
          <span className="arrow">&rarr;</span>
          <span className="step">Legendas</span>
          <span className="arrow">&rarr;</span>
          <span className="step">Montagem (FFmpeg)</span>
          <span className="arrow">&rarr;</span>
          <span className="step">final.mp4</span>
        </div>
      </section>

      <section>
        <h2>O que ja funciona</h2>
        <div className="grid">
          {FEATURES.map((f) => (
            <div className="card" key={f.title}>
              <h3>{f.title}</h3>
              <p>{f.description}</p>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2>Dois formatos de exportacao</h2>
        <p className="lead" style={{ marginBottom: 16 }}>
          A resolucao final do video e automatica a partir do formato escolhido no notebook:
        </p>
        <div className="grid">
          <div className="card">
            <h3>16:9 -- YouTube</h3>
            <p>Exporta em 1280x720.</p>
          </div>
          <div className="card">
            <h3>9:16 -- TikTok / Reels / Shorts</h3>
            <p>Exporta em 1080x1920.</p>
          </div>
        </div>
      </section>

      <section>
        <div className="note">
          <strong>Regras do Colab respeitadas:</strong> este projeto nao usa nenhum mecanismo de "keep-alive"
          para evitar a desconexao por ociosidade, e nao expoe nenhum servico web a partir do Colab (sem
          ngrok/cloudflared/localtunnel). A interface e o proprio notebook; tudo e salvo no Google Drive a cada
          etapa, com checkpoint e retomada.
        </div>
      </section>

      <footer>
        <span>roteiro2video -- codigo MIT. Veja as licencas de cada modelo usado no repositorio.</span>
        <a href={GITHUB_URL} target="_blank" rel="noreferrer">
          github.com/grego921/roteiro2video
        </a>
      </footer>
    </main>
  );
}
