// The explanations section: what each card shows and the exact equations behind it, one collapsible
// group per card. The maths itself runs in Python (backend/tylerscope/camera.py); this is the
// human-readable version. Full design notes: docs/attention_camera_design.md.
//
// <details> and <summary> are plain HTML: the browser makes the group collapsible by itself.
// String.raw`...` keeps backslashes as typed, so LaTeX like \frac doesn't need double backslashes.

// The equation component (KaTeX).
import Equation from "./Equation";
// One picture per method, shown above its equations.
import { AttentionDiagram, BaselineDiagram, CameraDiagram, RankingDiagram, SourceDiagram, SurpriseDiagram } from "./ExplanationDiagrams";

/**
 * Draw the explanations section. Takes no props; returns the JSX.
 */
export default function ExplanationsSection() {
  // The whole section.
  return (
    <section className="explanations-section">
      {/* Section heading. */}
      <h2>How the attention camera works</h2>

      {/* ----- Attention source ----- */}
      <details>
        <summary>Attention source: raw or value-weighted</summary>
        {/* The picture first, then the equations below it. */}
        <SourceDiagram />
        <p>
          A head moves information in two steps: it mixes the value vectors <Equation tex="v_k" /> with the attention
          weights, then its slice of the output projection <Equation tex="W_O^h" /> turns that into what is written to the
          residual stream. A token can attract lots of attention yet carry almost nothing (a "no-op" sink or separator), so
          raw attention can overstate it. Value-weighting fixes that (Kobayashi et al., 2020, "Attention is Not Only a
          Weight").
        </p>
        <p>
          <strong>Contribution size</strong>, one number per key and head: how big a vector head{" "}
          <Equation tex="h" /> would add to the residual stream if it put all its attention on token{" "}
          <Equation tex="k" />.
        </p>
        <Equation block tex={String.raw`c_k = \left\lVert v_k W_O^h \right\rVert`} />
        <p>
          It's measured by running the layer's own output projection on a vector that is zero except for head{" "}
          <Equation tex="h" />'s slot, which works the same for full-precision and 4-bit weights.
        </p>
        <p>
          <strong>Weighted share.</strong> Scale each weight by its key's contribution size, then rescale each row so it
          sums to 1 again: each key's share of what row <Equation tex="q" /> wrote.
        </p>
        <Equation
          block
          tex={String.raw`T_q = \sum_{j} A_{q,j}\, c_j, \qquad \tilde{A}_{q,k} = \frac{A_{q,k}\, c_k}{T_q}`}
        />
        <p>
          With the toggle on, <Equation tex={String.raw`\tilde{A}`} /> replaces <Equation tex="A" /> for every card: the lag
          profile, the baseline, the surprise map and the camera are all computed from it. <Equation tex="T_q" /> (shown in
          the hover readout) is the total size of the pieces row <Equation tex="q" /> wrote; it can be larger than the size
          of their sum, because vectors pointing in different directions partly cancel:
        </p>
        <Equation block tex={String.raw`\Big\lVert \sum_j A_{q,j}\, v_j W_O^h \Big\rVert \ \le\ T_q`} />
      </details>

      {/* ----- Attention card ----- */}
      <details>
        <summary>Attention card: the raw map A</summary>
        {/* The picture first, then the equations below it. */}
        <AttentionDiagram />
        <p>
          Row <Equation tex="q" /> is the token doing the looking (the query), column <Equation tex="k" /> is the
          token being looked at (the key). Each row is a probability distribution over the keys it can see, and
          future keys are masked:
        </p>
        <Equation block tex={String.raw`\sum_{k=0}^{q} A_{q,k} = 1, \qquad A_{q,k} = 0 \ \text{for}\ k > q`} />
        <p>
          The map comes from one forward pass over prompt + answer. Because attention is causal, row{" "}
          <Equation tex="q" /> is exactly what the model computed at position <Equation tex="q" /> while generating.
          Generated token <Equation tex="t" /> was predicted from row
        </p>
        <Equation block tex={String.raw`\text{row}(t) = n_{\text{prompt}} - 1 + t`} />
        <p>which is the row the step slider outlines.</p>
      </details>

      {/* ----- Baseline card ----- */}
      <details>
        <summary>Baseline card: the lag profile and B′</summary>
        {/* The picture first, then the equations below it. */}
        <BaselineDiagram />
        <p>
          <strong>Lag view.</strong> Re-index each row by how far back each key is. The row is kept; only the
          column changes. Fixed-distance stripes become straight columns; a single key (the sink, a lookup) becomes a
          diagonal.
        </p>
        <Equation block tex={String.raw`L_{q,\ell} = A_{q,\,q-\ell}, \qquad \ell = q - k \ge 0`} />
        <p>
          <strong>Lag profile.</strong> Average each column of the lag view: the head's typical attention at each
          distance. Sink cells (<Equation tex="k = 0" />) are skipped because the sink has its own term. The rows
          that can look <Equation tex={String.raw`\ell`} /> back without hitting the sink are
        </p>
        <Equation
          block
          tex={String.raw`R_\ell = \{\, q : q - \ell \ge 1 \,\}, \qquad |R_\ell| = N - 1 - \ell, \qquad p_\ell = \frac{1}{|R_\ell|} \sum_{q \in R_\ell} A_{q,\,q-\ell}`}
        />
        <p>
          <strong>Pooled tail.</strong> Long lags have few rows behind them, and a single lookup could turn itself
          into a "habit" there and cancel its own surprise. So every lag with fewer than 20 rows shares one value:
          the average of every non-sink cell at those lags (grey bars in the chart).
        </p>
        <Equation block tex={String.raw`p_\ell = \bar{p}_{\text{tail}} \quad \text{if} \quad |R_\ell| < 20`} />
        <p>
          <strong>Baseline B′.</strong> What this head would do in each row if it only cared about position. The
          sink keeps exactly what it really got in that row:
        </p>
        <Equation block tex={String.raw`B'_{q,0} = A_{q,0}`} />
        <p>The rest of the row's attention is spread over keys 1 to q by the head's distance habits:</p>
        <Equation block tex={String.raw`\tilde{B}_{q,k} = p_{q-k} \cdot \frac{1 - A_{q,0}}{\sum_{j=1}^{q} p_{q-j}}, \qquad k = 1, \dots, q`} />
        <p>
          and blended with a little even attention (λ, the baseline control), which keeps every expected value above
          zero:
        </p>
        <Equation block tex={String.raw`B'_{q,k} = (1 - \lambda)\, \tilde{B}_{q,k} + \lambda \, \frac{1 - A_{q,0}}{q}, \qquad k = 1, \dots, q`} />
        <p>Both parts share the row's non-sink attention, so every row of B′ still sums to 1.</p>
      </details>

      {/* ----- Surprise card ----- */}
      <details>
        <summary>Surprise card: S</summary>
        {/* The picture first, then the equations below it. */}
        <SurpriseDiagram />
        <p>Score each cell by how much more attention it got than position predicts, weighted by how much it got:</p>
        <Equation block tex={String.raw`S_{q,k} = \max\!\left(0,\; A_{q,k} \log \frac{A_{q,k}}{B'_{q,k}}\right)`} />
        <ul>
          <li>
            <Equation tex={String.raw`A / B'`} /> asks "how many times more than expected?"
          </li>
          <li>The log makes "2× more" (+0.69) and "2× less" (−0.69) symmetric, with 0 meaning "as expected".</li>
          <li>Multiplying by A stops tiny-over-tiny ratios from winning over real, sizeable attention.</li>
          <li>Keeping only positive values means we hunt for extra attention, not missing attention.</li>
        </ul>
        <p>Summed over a whole row before clipping, the same terms give the KL divergence of the row from its baseline:</p>
        <Equation block tex={String.raw`\sum_{k} A_{q,k} \log \frac{A_{q,k}}{B'_{q,k}} = D_{\mathrm{KL}}\!\left(A_q \,\|\, B'_q\right)`} />
        <p>
          The sink's surprise is exactly zero by construction, because <Equation tex={String.raw`B'_{q,0} = A_{q,0}`} />{" "}
          gives <Equation tex={String.raw`A_{q,0} \log 1 = 0`} />. The λ blend caps how surprising one cell can be, since
          the baseline can never drop below
        </p>
        <Equation block tex={String.raw`B'_{q,k} \ \ge\ \lambda \, \frac{1 - A_{q,0}}{q}`} />
      </details>

      {/* ----- Camera ----- */}
      <details>
        <summary>Camera: oriented kernels and the boxes</summary>
        {/* The picture first, then the equations below it. */}
        <CameraDiagram />
        <p>
          A kernel is a line of <Equation tex="m" /> taps (the kernel length, odd) centred on a cell, with{" "}
          <Equation tex={String.raw`h = (m - 1)/2`} /> taps on each side. The three shapes, for{" "}
          <Equation tex={String.raw`t = -h, \dots, h`} />:
        </p>
        <Equation
          block
          tex={String.raw`\text{column: } (q+t,\ k) \qquad \text{diagonal: } (q+t,\ k+t) \qquad \text{row span: } (q,\ k+t)`}
        />
        <p>
          A tap is <strong>valid</strong> if it lands on the map and in the visible triangle. Invalid taps are skipped,
          not counted as zero, so patterns next to the diagonal aren't penalised:
        </p>
        <Equation block tex={String.raw`V(q,k) = \{\, t : 0 \le q' < N,\ \ 0 \le k' \le q' \,\}`} />
        <p>
          The response is the average surprise over the valid taps, at centres with enough evidence. The minimum
          comes from the kernel length and the evidence proportion <Equation tex={String.raw`\rho`} /> (0 = any
          evidence counts):
        </p>
        <Equation block tex={String.raw`\tau = \max\!\left(1,\ \lceil m \rho \rceil\right), \qquad R(q,k) = \frac{1}{|V|} \sum_{t \in V} S_{q',k'} \quad \text{if } |V| \ge \tau, \text{ else } 0`} />
        <p>
          <strong>Picking boxes.</strong> Take the highest response among the allowed shapes and the searched rows
          (generation rows, all rows, or just the selected step's row). Each box reports its shape, its score (pattern
          strength) and its valid-tap count (confidence). A box is never centred on key 0, the sink: its own surprise is
          zero by construction, so a box there could only be reporting its neighbours' surprise.
        </p>
        <p>
          <strong>One box per pattern.</strong> A pattern can be longer than the kernel (a lookup running for 20 rows
          with a 5-tap kernel), and blocking only the area around the box would let the rest of the same pattern win
          the next boxes. So before the next pick, the camera follows the winning pattern from the box's centre in both
          directions along the kernel's line, for as long as that kernel's response stays at or above a fraction{" "}
          <Equation tex={String.raw`f`} /> of the box's score (the "pattern ends below" control, default 25%):
        </p>
        <Equation block tex={String.raw`R_{\text{kind}}(q', k') \ \ge\ f \cdot R_{\text{kind}}(q^*, k^*)`} />
        <p>
          and blocks an <Equation tex={String.raw`m \times m`} /> square around every cell it followed, i.e. a strip as long
          as the pattern. Every extra box is therefore a distinct pattern. A separate burst further along the same line
          (after the response has dropped) still counts as its own pattern; <Equation tex="f = 0" /> merges everything on
          the line, and <Equation tex="f = 1" /> blocks only the square around each box.
        </p>
      </details>

      {/* ----- Token ranking ----- */}
      <details>
        <summary>Camera-centre ranking: which tokens the camera keeps landing on</summary>
        {/* The picture first, then the equations below it. */}
        <RankingDiagram />
        <p>
          The scan runs the camera on <strong>every layer and every head</strong> of each prompt, with the settings shown
          on the card (attention source, kernel, evidence, top-N, search mode), and counts how often each{" "}
          <strong>key</strong> token is the centre of a camera box. Every box counts once, so with top-N above 1 each head
          can add up to N boxes. For a token at position <Equation tex="k" />:
        </p>
        <Equation
          block
          tex={String.raw`\text{boxes}(k) = \sum_{\text{layer}} \sum_{\text{head}} \#\{\text{boxes centred on key } k\}, \qquad \text{share}(k) = \frac{\text{boxes}(k)}{\sum_j \text{boxes}(j)}`}
        />
        <p>
          The ranking can list each position separately, or merge every position with the same token text (e.g. all{" "}
          <code>"\n\n"</code> tokens together). Changing any setting afterwards marks the ranking out of date, because it
          was computed with the old settings.
        </p>
      </details>
    </section>
  );
}
