import { ChevronDown } from "lucide-react";
import { ORDERS, TIERS } from "../lib/input.ts";
import { DEFAULT_SETTINGS, type Settings } from "../solver/types.ts";
import { CopyText, PROJECT } from "./Details";
import { useEffect, useState } from "react";
import { DEPLOY_COMMAND, isLocalhostUrl, LOCAL_URL, localDevice } from "@/lib/compute";
import type { Compute } from "@/lib/compute";

interface Props {
  config: Compute;
  onChange: (next: Compute) => void;
}

const OPTIONS = [
  { mode: "browser", label: "In-Browser" },
  { mode: "local", label: "Local server" },
  { mode: "endpoint", label: "Modal GPU" },
] as const;

function choice(mode: Compute["mode"]): Compute {
  switch (mode) {
    case "browser": return { mode };
    case "local": return { mode, url: LOCAL_URL, viaModal: false };
    case "endpoint": return { mode, url: "", bearer: "" };
  }
}

function useDevice(config: Compute): string {
  const [device, setDevice] = useState("Local server");
  const local = config.mode === "local" && !config.viaModal ? config.url : "";
  useEffect(() => {
    if (!isLocalhostUrl(local) || new URL(local).origin !== location.origin) return;
    if (!document.querySelector('meta[name="cipher-lab-server"][content="local"]')) return;
    const controller = new AbortController();
    void localDevice(local, controller.signal).then(setDevice).catch(() => {
      if (!controller.signal.aborted) setDevice("Check server");
    });
    return () => controller.abort();
  }, [local]);
  if (config.mode === "browser") return "In-Browser";
  if (config.mode === "endpoint" || config.viaModal) return "Modal GPU";
  return isLocalhostUrl(local) && new URL(local).origin === location.origin ? device : "Local server";
}

function ServerField({ url, change }: { url: string; change: (value: string) => void }) {
  return <label>Local server URL
    <input type="url" required spellCheck={false} autoComplete="off" value={url}
      onChange={(event) => change(event.target.value)} placeholder={LOCAL_URL} />
  </label>;
}

function OriginHint() {
  return location.protocol === "https:"
    ? <p>Allow this site with <code>--allow-origin {location.origin}</code>.</p>
    : null;
}

function ModalFields({ config, onChange }: Props) {
  if (config.mode === "browser") return null;
  const direct = config.mode === "endpoint";
  return <div className="connect">
    <label>Connection
      <select value={direct ? "endpoint" : "profile"} onChange={({ target }) =>
        onChange(target.value === "endpoint" ? choice("endpoint") : { mode: "local", url: LOCAL_URL, viaModal: true })}>
        <option value="endpoint">My HTTPS endpoint</option>
        <option value="profile">My local Modal profile</option>
      </select>
    </label>
    {direct ? <>
      <label>Modal HTTPS endpoint
        <input type="url" required value={config.url} spellCheck={false} autoComplete="off"
          placeholder="https://…modal.run" onChange={({ target }) => onChange({ ...config, url: target.value })} />
      </label>
      <label>Endpoint bearer token <small>Optional</small>
        <input type="password" autoComplete="off" maxLength={512} spellCheck={false} value={config.bearer}
          onChange={({ target }) => onChange({ ...config, bearer: target.value })} />
      </label>
      <p>Use an endpoint you control. Keep your Modal account credentials out of this form.</p>
      <Command text={DEPLOY_COMMAND} />
      <a href={PROJECT + "/blob/main/docs/web.md#modal-gpu"}>Modal setup guide</a>
    </> : <>
      <ServerField url={config.url} change={(url) => onChange({ ...config, url })} />
      <p>Configure your Modal profile on your computer. Then run <code>cipher-lab ui --modal</code>.</p>
      <OriginHint />
    </>}
    <p>Decipher sends the inputs to your Modal account. GPU charges apply.</p>
  </div>;
}

function Fields({ config, onChange }: Props) {
  if (config.mode === "browser") return <p>
    Web Workers run on this device. For 100+ starts or 1,000 updates, use Local server or Modal GPU.
  </p>;
  if (config.mode === "endpoint" || config.viaModal) return <ModalFields config={config} onChange={onChange} />;
  return <div className="connect">
    <ServerField url={config.url} change={(url) => onChange({ ...config, url })} />
    <p>Run from your checkout. <a href={PROJECT}>Setup guide on GitHub</a></p>
    <Command text={'pip install ".[fast-gpu]" && cipher-lab ui'} />
    <p>With a package index that provides <code>cipher-lab</code></p>
    <Command text={'pip install "cipher-lab[fast-gpu]" && cipher-lab ui'} />
    <details>
      <summary>Docker setup</summary>
      <p>With Docker from the repository root</p>
      <Command text="docker build -t cipher-lab-solver . && docker run --rm -p 127.0.0.1:8765:8765 cipher-lab-solver" />
    </details>
    <OriginHint />
  </div>;
}

function Command({ text }: { text: string }) {
  return <div className="command"><code>{text}</code><CopyText text={text} label="Copy" /></div>;
}

interface Model {
  settings: Settings;
  change: (fields: Partial<Settings>) => void;
}

interface Controls extends Props, Model {
  clues: string;
  editClues: (value: string) => void;
  resetBudget: () => void;
  disabled: boolean;
}

const FIELDS = [
  ["maxCodeWidth", "Max glyphs per element", 1, 20, 4],
  ["maxPlainWidth", "Max letters per reading", 1, 20, 4],
  ["restarts", "Random starts", 1, 256, 24],
  ["steps", "Updates per start", 1, 1000, 100],
  ["seed", "Random seed", 0, 2147483647, 2147483647],
] as const;

function ModelSettings({ settings, change }: Model) {
  return <div className="settings-grid model-grid">
    <label>Speed vs. Quality
      <select id="charContexts" name="charContexts" value={settings.charContexts} onChange={({ target }) => {
        const tier = TIERS.find(({ value }) => value === Number(target.value));
        if (tier) change({ charContexts: tier.value });
      }}>
        {TIERS.map(({ label, value }) => <option key={value} value={value}>{label} · {value} contexts</option>)}
      </select>
    </label>
    <label>Character n-gram order
      <select id="lmOrder" value={settings.lmOrder} onChange={({ target }) => {
        const order = ORDERS.find((n) => n === Number(target.value));
        if (order) change({ lmOrder: order });
      }}>
        {ORDERS.map((order) => <option key={order} value={order}>{order}</option>)}
      </select>
    </label>
    <label className="toggle">SQUAREM acceleration
      <span>
        <input id="useSquarem" type="checkbox" role="switch" checked={settings.useSquarem}
          aria-label="SQUAREM acceleration" onChange={({ target }) => change({ useSquarem: target.checked })} />
        {settings.useSquarem ? "On" : "Off"}
      </span>
    </label>
  </div>;
}

function safeFraction(value: number, fallback: number): number {
  return value >= 0.01 && value <= 0.5 ? value : fallback;
}

function NullSettings({ settings, change }: Model) {
  const { allowNulls, learnNullFraction, nullPrior, maxNullFraction } = settings;
  const limit = safeFraction(maxNullFraction, DEFAULT_SETTINGS.maxNullFraction);
  return <div className="null-options">
    <label className="check">
      <input type="checkbox" checked={allowNulls} onChange={({ target }) => change({
        allowNulls: target.checked,
        nullPrior: safeFraction(nullPrior, DEFAULT_SETTINGS.nullPrior),
        maxNullFraction: limit,
      })} />
      Allow nulls (silent cipher elements)
    </label>
    {allowNulls && <details>
      <summary>Null fraction <ChevronDown /></summary>
      <div className="settings-grid">
        <label className="check">
          <input type="checkbox" checked={learnNullFraction} onChange={({ target }) => change({
            learnNullFraction: target.checked,
            maxNullFraction: limit,
          })} />
          Learn null fraction
        </label>
        <label>{learnNullFraction ? "Starting fraction" : "Fixed fraction"}
          <input id="nullPrior" type="number" required step="0.01" min="0.01"
            max={learnNullFraction ? limit : 0.5}
            value={Number.isFinite(nullPrior) ? nullPrior : ""}
            onChange={({ currentTarget }) => change({ nullPrior: currentTarget.valueAsNumber })} />
        </label>
        {learnNullFraction && <label>Maximum fraction
          <input id="maxNullFraction" type="number" required step="0.01" min="0.01" max="0.5"
            value={Number.isFinite(maxNullFraction) ? maxNullFraction : ""}
            onChange={({ currentTarget }) => change({ maxNullFraction: currentTarget.valueAsNumber })} />
        </label>}
      </div>
    </details>}
  </div>;
}

function FitSettings({ settings, change, config, clues, editClues, resetBudget }: Controls) {
  const browser = config.mode === "browser";
  return <>
    <div className="row">
      <h3>Fit settings</h3>
      <button type="button" className="link" onClick={resetBudget}>Reset starts and updates</button>
    </div>
    <div className="settings-grid">
      {FIELDS.map(([key, label, min, max, localMax]) => key === "maxCodeWidth" && settings.boundaries === "codes"
        ? <label key={key}>{label}<input id={key} disabled type="text" value="Auto (supplied)" /></label>
        : <label key={key}>
        {label}
        <input type="number" min={min} max={browser ? localMax : max} required step={1} id={key}
          value={Number.isFinite(settings[key]) ? settings[key] : ""}
          onChange={({ currentTarget }) => change({ [key]: currentTarget.valueAsNumber })} />
      </label>)}
      <label>Regularization
        <select id="regularization" value={settings.regularization}
          onChange={({ target }) => change({ regularization: target.value === "pr1" ? "pr1" : "none" })}>
          <option value="pr1">PR1</option><option value="none">None</option>
        </select>
      </label>
    </div>
    <NullSettings settings={settings} change={change} />
    <label htmlFor="clues">Known plaintext clues</label>
    <textarea id="clues" rows={3} spellCheck={false} dir="auto" placeholder="04 = e"
      aria-describedby="clue-help" value={clues} onChange={({ target }) => editClues(target.value)} />
    {/* Browser translation replaces text nodes. A new key swaps the whole line, so React never removes a lost one. */}
    <p id="clue-help" key={settings.boundaries === "words" ? "words" : "elements"}>
      Add, edit or remove any clue. Enter one per line. Use <code>∅</code> for a null
      {settings.boundaries !== "words" && <> and <code>_</code> for a space</>}.</p>
  </>;
}

/** Select the processor for the next run. Discard the token on a mode change.
 * @example <ComputeControls {...controls} />
 */
export function ComputeControls(props: Controls) {
  const { config, onChange, disabled } = props;
  const device = useDevice(config);
  const selected = config.mode === "local" && config.viaModal ? "endpoint" : config.mode;
  return <details className="compute">
    <summary>Compute & GPU <ChevronDown />{selected !== "browser" && <small>{device}</small>}</summary>
    <fieldset disabled={disabled} onInvalidCapture={({ target }) => {
      if (target instanceof HTMLElement) {
        for (let item = target.closest("details"); item; item = item.parentElement?.closest("details") ?? null) {
          item.open = true;
        }
      }
    }}>
      <legend className="visually-hidden">Compute mode</legend>
      <div className="modes">
        {OPTIONS.map(({ mode, label }) => <label key={mode}>
          <input type="radio" name="compute" value={mode} checked={selected === mode}
            onChange={() => onChange(choice(mode))} /> {label}
        </label>)}
      </div>
      <Fields config={config} onChange={onChange} />
      <ModelSettings {...props} />
      <FitSettings {...props} />
    </fieldset>
  </details>;
}
