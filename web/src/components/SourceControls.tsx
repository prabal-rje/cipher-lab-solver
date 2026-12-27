import { ArrowLeft, ArrowRight, FileUp, Pencil, X } from "lucide-react";
import { useRef, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import { EXAMPLES, REFERENCES, SAMPLE_REFERENCE, type Example } from "../data/examples.ts";
import { LANGUAGES, type Choice } from "../data/languages.ts";
import type { Preset } from "../data/presets.ts";
import { initialCompute, type Compute } from "../lib/compute.ts";
import { fitBudget, glyphCount, looksLikePuzzle, prepare, puzzleText, type FitEdits } from "../lib/input.ts";
import { browserPlan, positionCount } from "../solver/workload.ts";
import { DEFAULT_SETTINGS, type BoundaryMode, type Settings, type SolveInput } from "../solver/types.ts";
import { ComputeControls } from "./ComputeControls";
import { PROJECT } from "./Details";

interface EditorProps {
  running: boolean;
  complete: boolean;
  onEdit: () => void;
  onStart: (input: SolveInput, config: Compute) => void;
  onBack: () => void;
}

interface Editor {
  readonly example: Example | null;
  readonly ciphertext: string;
  readonly language: Choice;
  readonly custom: string;
  readonly clues: string;
  readonly settings: Settings;
  readonly manual: FitEdits;
  /** Who last set the cipher elements, widths and nulls. The page leaves a visitor's own choice alone. */
  readonly setBy: "page" | "visitor" | null;
}

function preset(example: Example | null, manual: FitEdits = {}, custom = ""): Editor {
  const source: Preset | null = example && EXAMPLES[example];
  const settings = { ...DEFAULT_SETTINGS, boundaries: source?.boundaries ?? "hidden", ...source?.settings };
  return {
    example, language: "en", custom, ciphertext: source?.ciphertext ?? "",
    clues: source?.clues ?? "", settings, manual, setBy: null,
  };
}

/** The shipboard notes share a short sample. The puzzle and a visitor's own text use the full reference. */
function isShipboard(example: Example | null): boolean {
  return example !== null && example !== "puzzle";
}

/** Keep the puzzle chosen while a visitor edits it, because its settings fit any newspaper puzzle. */
function afterEdit(example: Example | null): Example | null {
  return isShipboard(example) ? null : example;
}

/** Switch to the puzzle settings, or back to the usual ones. The other settings stay as they are. */
function switchTo(example: "puzzle" | null, settings: Settings): Pick<Editor, "example" | "settings"> {
  const { boundaries, maxCodeWidth, maxPlainWidth, allowNulls } = preset(example).settings;
  return { example, settings: { ...settings, boundaries, maxCodeWidth, maxPlainWidth, allowNulls } };
}

/** Take a new text. The page follows a newspaper puzzle by itself until the visitor picks other settings. */
function withText({ example, settings, setBy }: Editor, ciphertext: string): Partial<Editor> {
  const puzzle = setBy === "visitor" ? null : looksLikePuzzle(ciphertext);
  const over = puzzle === false || (setBy === "page" && glyphCount(ciphertext) < 10);
  if (example !== "puzzle" && puzzle) return { ciphertext, ...switchTo("puzzle", settings), setBy: "page" };
  if (example === "puzzle" && over) return { ciphertext, ...switchTo(null, settings), setBy: null };
  return { ciphertext, example: afterEdit(example) };
}

function referenceFor({ language, custom, example }: Editor): string {
  if (language === "custom") return custom;
  if (isShipboard(example) && language === "en") return SAMPLE_REFERENCE;
  return REFERENCES.find(({ code }) => code === language)!.text;
}

function LoadFile({ name, load }: { name: string; load: (text: string) => void }) {
  const file = useRef<HTMLInputElement>(null);
  const [error, setError] = useState("");
  const read = async (event: ChangeEvent<HTMLInputElement>) => {
    const selected = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (!selected) return;
    if (selected.size > 2_097_152) return setError("Choose a file smaller than 2 MiB.");
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(await selected.arrayBuffer());
      load(text.trim());
      setError("");
    } catch {
      setError("Choose a UTF-8 text file.");
    }
  };
  return <span className="upload">
    <input type="file" ref={file} hidden accept=".txt,text/plain" onChange={read} />
    <button type="button" className="inline-action" aria-label={`Load ${name} file`}
      onClick={() => file.current?.click()}><FileUp /> Load file</button>
    {error && <span role="alert">{error}</span>}
  </span>;
}

function showClues() {
  const clues = document.querySelector<HTMLTextAreaElement>("#clues");
  const panel = clues?.closest("details");
  if (!clues || !panel) return;
  panel.open = true;
  clues.focus({ preventScroll: true });
  clues.scrollIntoView({ block: "center" });
}

interface ExamplesProps {
  active: Example | null;
  choose: (key: Example | null) => void;
  switched: boolean;
  undo: () => void;
}

function Examples({ active, choose, switched, undo }: ExamplesProps) {
  const [hovered, hover] = useState<Example | null>(null);
  const [focused, focus] = useState<Example | null>(null);
  const preview = hovered ?? focused ?? active;
  const spotted = switched && preview === active;
  return <div className="example-row" role="group" aria-label="Examples">
    <span className="caption">Examples</span>
    {/* Phones show this field instead of the buttons. */}
    <select aria-label="Example" value={active ?? ""} onChange={({ target }) =>
      choose(Object.hasOwn(EXAMPLES, target.value) ? target.value as Example : null)}>
      {(Object.keys(EXAMPLES) as Example[]).map((id) => <option key={id} value={id}>{EXAMPLES[id].label}</option>)}
      <option value="">Your own text</option>
    </select>
    <div className="examples">
      {(Object.keys(EXAMPLES) as Example[]).map((id) => <button type="button" key={id} aria-pressed={active === id}
        aria-description={EXAMPLES[id].description}
        onPointerEnter={({ pointerType }) => { if (pointerType !== "touch") hover(id); }}
        onPointerLeave={() => hover(null)}
        onFocus={() => { hover(null); focus(id); }} onBlur={() => focus(null)}
        onClick={() => choose(id)}>{EXAMPLES[id].label}</button>)}
    </div>
    <button type="button" className="paste" onClick={() => choose(null)}>Paste your own</button>
    {/* Browser translation replaces text nodes. A new key swaps the whole line. */}
    <div className="example-hint" key={spotted ? "spotted" : preview} role={spotted ? "status" : undefined}>
      {spotted ? "This looks like a newspaper puzzle, so the page switched to puzzle settings."
        : preview ? EXAMPLES[preview].description
        : "Paste a transcription or a newspaper puzzle, or load a text file."}
      {spotted && <button className="link" type="button" onClick={undo}>Undo</button>}
      {active === "clues" && preview === active &&
        <button className="link" type="button" aria-controls="clues" onClick={showClues}>Edit clues</button>}
    </div>
  </div>;
}

const BOUNDARIES = {
  hidden: "Hidden boundaries", codes: "Spaces mark cipher elements", words: "Spaces mark words",
} as const;

interface ChoiceProps {
  editor: Editor;
  edit: (value: Partial<Editor>) => void;
  change: (fields: Partial<Settings>) => void;
}

function LanguageAndBoundaries({ editor, edit, change }: ChoiceProps) {
  const custom = editor.language === "custom";
  const example = afterEdit(editor.example);
  const load = (text: string) => edit({ custom: text, language: "custom", example });
  return <>
    <div className="source-pair">
      <div>
        <div className="row">
          <label htmlFor="language">Language</label>
          {!custom && <LoadFile name="reference text" load={load} />}
        </div>
        <select id="language" value={editor.language} onChange={({ target }) => {
          const language = target.value;
          if (language === "custom" || Object.hasOwn(LANGUAGES, language)) {
            edit({ language: language as Choice, example });
          }
        }}>
          {REFERENCES.map(({ label, code }) => <option key={code} value={code}>{label}</option>)}
          <option value="custom">Custom reference text...</option>
        </select>
      </div>
      <div>
        <div className="row"><label htmlFor="boundaries">Cipher elements</label></div>
        <select id="boundaries" value={editor.settings.boundaries} onChange={({ target }) =>
          change({ boundaries: target.value as BoundaryMode })}>
          {Object.entries(BOUNDARIES).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </div>
    </div>
    {custom && <div className="custom">
      <div className="row">
        <label htmlFor="reference">Reference text</label>
        <LoadFile name="reference text" load={load} />
      </div>
      <textarea id="reference" dir="auto" rows={5} required spellCheck={false}
        placeholder="Paste separate prose in the expected language." value={editor.custom}
        onChange={({ target }) => load(target.value)} />
    </div>}
  </>;
}

function useEditor(onEdit: () => void) {
  const [editor, setEditor] = useState(() => preset("note"));
  const [compute, setCompute] = useState(() => initialCompute(
    location.origin, !!document.querySelector('meta[name="cipher-lab-server"][content="local"]'),
  ));
  const [error, setError] = useState("");
  const edit = (fields: Partial<Editor>) => {
    setError("");
    setEditor((previous) => {
      const clear = previous.example === "clues" && previous.clues === EXAMPLES.clues.clues
        && (fields.example === null || fields.settings?.boundaries === "words");
      return { ...previous, ...(clear && { clues: "" }), ...fields };
    });
    onEdit();
  };
  const change = (fields: Partial<Settings>) => {
    const { steps, restarts, boundaries = "words", maxCodeWidth, maxPlainWidth, allowNulls } = fields;
    const manual = {
      ...editor.manual, ...(steps !== undefined && { steps }), ...(restarts !== undefined && { restarts }),
    };
    // The widths and nulls of a puzzle go together with its word spaces.
    const { example, settings } = editor.example === "puzzle" && boundaries !== "words"
      ? switchTo(null, editor.settings) : editor;
    const own = boundaries !== "words"
      || [maxCodeWidth, maxPlainWidth, allowNulls].some((value) => value !== undefined);
    edit({ example, settings: { ...settings, ...fields }, manual, setBy: own ? "visitor" : editor.setBy });
  };
  const connect = (next: Compute) => {
    setCompute(next);
    edit({});
  };
  const settings = { ...editor.settings, ...fitBudget(compute.mode === "browser", editor.manual) };
  return { editor, edit, settings, change, compute, connect, error, setError };
}

interface SummaryProps {
  editor: Editor;
  editing: boolean;
  toggle: () => void;
  onBack: () => void;
}

function InputSummary({ editor, editing, toggle, onBack }: SummaryProps) {
  const mode = editor.settings.boundaries;
  const count = positionCount(editor.ciphertext, mode);
  const label = editor.example ? EXAMPLES[editor.example].label : `${count} ${mode === "codes" ? "elements" : "glyphs"}`;
  const language = editor.language === "custom" ? "Custom reference" : LANGUAGES[editor.language];
  return <div className="row input-summary">
    <button className="back-solver" type="button" onClick={onBack}>
      <ArrowLeft aria-hidden="true" /> Back to solver
    </button>
    <span>{label} · {language}</span>
    <button type="button" className="inline-action" aria-controls="editor" aria-expanded={editing} onClick={toggle}>
      <Pencil /> {editing ? "Hide inputs" : "Edit inputs"}
    </button>
  </div>;
}

function FasterPreset({ editor, settings, change }: Pick<ChoiceProps, "editor" | "change"> & { settings: Settings }) {
  const { preset } = browserPlan(editor.ciphertext, referenceFor(editor).length, settings);
  if (!preset) return null;
  return <div className="advice row">
    <span>
      <span className="long">For a quicker fit, try </span>256 contexts
      {" · "}{preset.restarts} {preset.restarts === 1 ? "start" : "starts"}
      {" · "}{preset.steps} {preset.steps === 1 ? "update" : "updates"}
    </span>
    <button type="button" className="link" onClick={() => change(preset)}>Use faster browser preset</button>
  </div>;
}

/** Collect the transcription, independent reference and optional fitting choices.
 * @example <SourceControls {...props} />
 */
export function SourceControls({ running, complete, onStart, onEdit, onBack }: EditorProps) {
  const { editor, edit, settings, change, compute, connect, error, setError } = useEditor(onEdit);
  const [editing, setEditing] = useState(false);
  const cipher = useRef<HTMLTextAreaElement>(null);
  const choose = (example: Example | null) => {
    edit(preset(example, editor.manual, editor.custom));
    if (!example) cipher.current?.focus();
  };
  const replaceText = (ciphertext: string) => edit(withText(editor, ciphertext));
  const clear = () => {
    if (editor.example !== "puzzle" || editor.setBy) return choose(null);
    replaceText("");
    cipher.current?.focus();
  };
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (running) return;
    try {
      setError("");
      const ciphertext = editor.example === "puzzle" ? puzzleText(editor.ciphertext) : editor.ciphertext;
      const input = prepare({ ...editor, ciphertext, reference: referenceFor(editor), settings });
      setEditing(false);
      const english = compute.mode === "browser" && editor.language === "en" && !isShipboard(editor.example);
      onStart(english ? { ...input, builtinEnglish: true } : input, compute);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Check the inputs.");
    }
  };
  return <>
    {complete && <InputSummary editor={editor} editing={editing} toggle={() => setEditing(!editing)} onBack={onBack} />}
    <form id="editor" hidden={running || (complete && !editing)} onSubmit={submit} aria-label="Cipher input">
      <fieldset disabled={running} className="inputs">
        <Examples active={editor.example} choose={choose} switched={editor.setBy === "page"}
          undo={() => change({ boundaries: "hidden" })} />
        <div>
          <div className="row">
            <label htmlFor="ciphertext">Ciphertext</label>
            <div className="actions">
              <LoadFile name="ciphertext" load={replaceText} />
              <button type="button" className="inline-action" onClick={clear}><X /> Clear</button>
            </div>
          </div>
          <textarea id="ciphertext" ref={cipher} dir="auto" rows={4} required spellCheck={false}
            autoCapitalize="off" autoComplete="off" placeholder="Paste your ciphertext here."
            value={editor.ciphertext} onChange={({ target }) => replaceText(target.value)} />
        </div>
        <LanguageAndBoundaries editor={editor} edit={edit} change={change} />
      </fieldset>
      <div className="run-row">
        <ComputeControls config={compute} onChange={connect} settings={settings} change={change}
          clues={editor.clues} editClues={(clues) => edit({ clues })} disabled={running}
          resetBudget={() => edit({ manual: {} })} />
        {compute.mode === "browser" && <FasterPreset editor={editor} settings={settings} change={change} />}
        <button type="submit" className="primary" disabled={running}>Decipher <ArrowRight /></button>
      </div>
      {compute.mode === "browser" && <p className="compute-note">
        Preview in your browser. For larger ciphers, use the <a href={PROJECT}>Python library</a>,
        Local server or Modal GPU.
      </p>}
      {error && <p role="alert">{error}</p>}
    </form>
  </>;
}
