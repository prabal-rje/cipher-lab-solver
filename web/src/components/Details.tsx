import { ArrowUpRight, Check, ChevronDown, Copy, Share2, X } from "lucide-react";
import { useId, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

export const PROJECT = "https://github.com/prabal-rje/cipher-lab-solver";
const SKILL = "https://raw.githubusercontent.com/prabal-rje/cipher-lab-solver/main/SKILL.md";
const PROMPT = [
  `Read ${SKILL} and use ${PROJECT}.`,
  "Ask me for the ciphertext, language and any known plaintext clues.",
  "Run Cipher Lab locally on my CPU or CUDA GPU. Show the reading, key and scores.",
].join(" ");

const TITLE = "Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers";
const PAPER = "https://arxiv.org/abs/2612.38874";
const BIBTEX = `@misc{gupta2026unsupervisedjointsegmentationdecipherment,
  title         = {${TITLE}},
  author        = {Prabal Gupta},
  year          = {2026},
  eprint        = {2612.38874},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {${PAPER}},
}`;

/** Copy exactly the supplied text, including any line breaks.
 * @example <CopyText text="abc" label="Copy" />
 */
export function CopyText({ text, label }: { text: string; label: string }) {
  const [status, setStatus] = useState("");
  const timer = useRef<number>(undefined);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setStatus("Copied");
    } catch {
      setStatus("Select and copy manually");
    }
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setStatus(""), 2000);
  };
  return <button className="inline-action" type="button" translate="no" onClick={copy} aria-live="polite">
    {status === "Copied" ? <Check /> : <Copy />} {status || label}
  </button>;
}

/** Offer a fixed prompt that contains no material from the workspace.
 * @example <ShareWithAgent />
 */
export function ShareWithAgent() {
  const title = "Share with your AI agent";
  return <Dialog title={title} trigger={<><Share2 aria-hidden="true" />{title}</>}>
    <p>Coding agents can read Cipher Lab's SKILL.md and run a full solve on your local CPU or GPU.</p>
    <details className="prompt">
      <summary>Preview prompt <ChevronDown /></summary>
      <pre tabIndex={0}>{PROMPT}</pre>
    </details>
    <div className="row share-actions">
      <CopyText text={PROMPT} label="Copy prompt for your AI agent" />
      <a href={PROJECT + "/blob/main/SKILL.md"}>SKILL.md on GitHub <ArrowUpRight /></a>
    </div>
  </Dialog>;
}

interface DialogProps {
  title: string;
  trigger: ReactNode;
  children: ReactNode;
}

/** Keep focus inside the open dialog and return it to the trigger on close.
 * @example <Dialog title="Details" trigger="More">A short note.</Dialog>
 */
export function Dialog({ title, trigger, children }: DialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const id = useId();
  return <>
    <button type="button" className="link" aria-haspopup="dialog" onClick={() => {
      dialog.current?.showModal();
      dialog.current?.scrollTo(0, 0);
    }}>
      {trigger}
    </button>
    {createPortal(<dialog ref={dialog} aria-labelledby={id} onClick={({ target, currentTarget }) => {
      if (target === currentTarget) currentTarget.close();
    }}>
      <div className="dialog-content">
        <header className="row">
          <h2 id={id}>{title}</h2>
          <button type="button" className="icon-button" aria-label="Close" onClick={() => dialog.current?.close()}>
            <X />
          </button>
        </header>
        {children}
      </div>
    </dialog>, document.body)}
  </>;
}

/** Provide the preferred citation from CITATION.cff in plain text and BibTeX.
 * @example <Citation />
 */
export function Citation({ label = "Cite" }: { label?: string }) {
  return <Dialog title="Citation" trigger={label}>
    <p>Prabal Gupta (2026). <cite>{TITLE}.</cite> arXiv:2612.38874.</p>
    <a className="source-url" href={PAPER}>{PAPER} <ArrowUpRight /></a>
    <div className="row bib-heading">
      <h3>BibTeX</h3><CopyText text={BIBTEX} label="Copy BibTeX" />
    </div>
    <pre tabIndex={0}>{BIBTEX}</pre>
  </Dialog>;
}
