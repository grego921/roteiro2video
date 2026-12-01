import "./globals.css";

export const metadata = {
  title: "roteiro2video",
  description:
    "Roteiro em texto -> video narrado, com imagens de IA, legendas e musica opcional. Roda no Google Colab (T4/A100).",
};

export default function RootLayout({ children }) {
  return (
    <html lang="pt-BR">
      <body>{children}</body>
    </html>
  );
}
