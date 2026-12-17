// One typeset equation, drawn by KaTeX from LaTeX text, e.g. <Equation tex="S = A \log(A / B')" />.
// KaTeX turns the LaTeX into HTML; we insert that HTML into the page.

// First we'll import KaTeX itself.
import katex from "katex";

// The inputs this component expects.
type Props = {
  // The equation in LaTeX.
  tex: string;
  // true = centred on its own line (display maths); false = inline within a sentence.
  block?: boolean;
};

/**
 * Render one equation. Takes in Props; returns a <span> holding KaTeX's HTML.
 */
export default function Equation({ tex, block = false }: Props) {
  // Convert LaTeX to HTML. throwOnError: false shows a red error message instead of crashing the page.
  const html = katex.renderToString(tex, { displayMode: block, throwOnError: false });
  // dangerouslySetInnerHTML inserts raw HTML. It's safe here because the LaTeX is our own text, written in
  // ExplanationsSection.tsx, never user input or anything from the backend.
  return <span className={block ? "equation block" : "equation"} dangerouslySetInnerHTML={{ __html: html }} />;
}
