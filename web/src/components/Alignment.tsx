import { ChevronDown, ChevronLeft, ChevronRight, Download } from "lucide-react";
import { Fragment, useMemo, useState, type KeyboardEvent } from "react";
import { REFERENCES } from "../data/examples.ts";
import { pageStarts, spanTarget } from "../lib/reading.ts";
import { analyzeReading, profiles, type Word } from "../lib/reading-insights.ts";
import { exportText, exportJson } from "../lib/export.ts";
import { IGNORED_MARK, type Reading, type Span } from "../solver/types.ts";
import { CopyText } from "./Details";

let vocabularies: ReturnType<typeof profiles> | undefined;

interface Piece {
  readonly span: Span;
  readonly index: number;
  readonly hint: string;
}

function annotate(spans: readonly Span[], words: readonly Word[]): Piece[] {
  let offset = 0;
  let next = 0;
  return spans.map((span, index) => {
    offset += span.plainGap.length;
    while (words[next]?.end <= offset) next++;
    const word = words[next];
    const hint = word?.start <= offset && span.reading ? word.hint : "";
    offset += span.reading.length;
    return { index, span, hint };
  });
}

interface TrackProps {
  track: "plain" | "cipher";
  items: readonly Piece[];
  active?: Piece;
  cursor: number;
  focus: (index: number) => void;
  point: (index: number | null) => void;
  mark: boolean;
}

function navigate(event: KeyboardEvent<HTMLElement>, index: number, items: readonly Piece[]) {
  if (event.key === " " || event.key === "Enter") {
    event.preventDefault();
    event.currentTarget.click();
    return;
  }
  const target = spanTarget(event.key, index, items[0].index, items[items.length - 1].index);
  if (target === null) return;
  event.preventDefault();
  event.currentTarget.closest("[data-track]")?.querySelector<HTMLElement>(`[data-span="${target}"]`)?.focus();
}

function tracksText(span: Span, plain: boolean) {
  if (!plain) return span.code;
  if (span.reading === "_") return " ";
  return span.reading;
}

function readingLabel(span: Span): string {
  if (span.reading === "_") return "space";
  if (span.reading === IGNORED_MARK) return "ignored glyph";
  return span.reading || "null";
}

function spanAttributes({ span, index, hint }: Piece, active: Piece | undefined, mark: boolean) {
  const link = span.reading === IGNORED_MARK ? "·" : "reads as";
  const label = `${span.code} ${link} ${readingLabel(span)}`;
  const note = mark ? hint : "";
  const match = active?.span.code === span.code;
  return {
    className: active?.index === index ? "selected" : match ? "match" : "",
    "aria-label": note ? `${label}, ${note}` : label,
    "data-hint": note || undefined,
    title: note || label,
  };
}

function Track({ track, items, active, cursor, focus, point, mark }: TrackProps) {
  const plain = track === "plain";
  const label = plain ? "Deciphered text" : "Aligned ciphertext";
  return <div dir="auto" role="group" aria-label={label} data-track={track} className={plain ? "decoded" : "aligned"}
    onPointerLeave={() => point(null)}>
    {items.map((piece) => {
      const { span, index } = piece;
      const gap = plain ? span.plainGap : span.cipherGap;
      return <Fragment key={index}>
        {index !== items[0].index && gap}
        <span role="button" data-span={index} tabIndex={index === cursor ? 0 : -1}
          {...spanAttributes(piece, active, plain && mark)}
          onPointerEnter={() => point(index)} onFocus={() => focus(index)} onClick={() => focus(index)}
          onKeyDown={(event) => navigate(event, index, items)}>
          {tracksText(span, plain) || "∅"}
        </span>
      </Fragment>;
    })}
  </div>;
}

function PageButtons({ current, starts, go }: {
  current: number; starts: readonly number[]; go: (first: number) => void;
}) {
  if (starts.length <= 1) return null;
  return <div className="actions">
    <button className="icon-button" aria-label="Previous page" disabled={!current}
      onClick={() => go(starts[current - 1])}><ChevronLeft /></button>
    <span>Page {current + 1} of {starts.length}</span>
    <button className="icon-button" aria-label="Next page" disabled={current + 1 === starts.length}
      onClick={() => go(starts[current + 1])}><ChevronRight /></button>
  </div>;
}

function Insights({ info, mark, toggle }: {
  info: ReturnType<typeof analyzeReading>; mark: boolean; toggle: () => void;
}) {
  const cues = [...new Set(info.words.map(({ hint }) => hint).filter(Boolean))];
  if (!info.words.length) return null;
  return <div className="insights">
    <span title="Word matches use the reference and local vocabularies. They do not prove that the key is correct.">
      {info.language && `${info.language} · `}{info.known} of {info.words.length} words recognized
    </span>
    {!!cues.length && <button className="link" type="button" aria-pressed={mark} onClick={toggle}>
      {mark ? "Hide highlights" : "Show highlights"}
    </button>}
    {mark && <span>{cues.join(" · ")}</span>}
  </div>;
}

/** Link both text tracks by the same global Viterbi span, including repeated codes and nulls.
 * @example <Alignment reading={reading} reference="example text" />
 */
export function Alignment({ reading, reference }: { reading: Reading; reference: string }) {
  const { spans, decoded } = reading;
  const [mark, setMark] = useState(false);
  const [chosen, setChosen] = useState<number | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const info = useMemo(() => analyzeReading(decoded, reference, vocabularies ??= profiles(REFERENCES)), [decoded, reference]);
  const starts = useMemo(() => pageStarts(spans), [spans]);
  const all = useMemo(() => annotate(spans, info.words), [spans, info]);
  const cursor = chosen ?? 0;
  const page = starts.findLastIndex((first) => first <= cursor);
  const items = all.slice(starts[page], starts[page + 1]);
  const active = all[hover ?? chosen ?? -1];
  const focus = (index: number) => { setHover(null); setChosen(index); };
  const shared = { items, active, cursor, focus, point: setHover, mark };
  const selected = active?.span;
  const count = selected && spans.filter((span) => span.code === selected.code).length;
  return <section className="reading" aria-label="Candidate plaintext">
    <Track {...shared} track="plain" />
    {reading.wordBreaks === "none" && info.words.length === 1 && !info.known
      ? <div className="insights">
        <span>Unsegmented reading · Elements {items[0].index + 1} to {items.at(-1)!.index + 1} of {spans.length}</span>
      </div>
      : <Insights info={info} mark={mark} toggle={() => setMark(!mark)} />}
    <details className="comparison" open>
      <summary><ChevronDown /> Compare with ciphertext</summary>
      <Track {...shared} track="cipher" />
      <div className="compare-help">
        {selected ? <span>
          <bdi>{selected.code}</bdi> → <bdi>{readingLabel(selected)}</bdi> · Glyphs {selected.cipherStart + 1} to {selected.cipherEnd}
          {" · "}{count} {count === 1 ? "occurrence" : "occurrences"}
        </span> : <span>Point to a letter or select a cipher element to see its matches.</span>}
      </div>
    </details>
    <div className="row reading-actions">
      <PageButtons current={page} starts={starts} go={focus} />
      <div className="actions">
        <CopyText text={decoded} label="Copy" />
        <button className="inline-action" onClick={() => exportText(decoded)}><Download /> Text</button>
        <button className="inline-action" onClick={() => exportJson("cipher-lab-reading.json", reading)}>
          <Download /> JSON
        </button>
      </div>
    </div>
  </section>;
}
