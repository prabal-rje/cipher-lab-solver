import type { KeyRow, Reading } from "../solver/types.ts";

function download(filename: string, type: string, contents: string): void {
  const url = URL.createObjectURL(new Blob([contents], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1_000);
}

/** Save the fitted key or a complete run as JSON.
 * @example exportJson("run.json", progress)
 */
export function exportJson(filename: string, value: object): void {
  download(filename, "application/json", JSON.stringify(value, null, 2) + "\n");
}

function csvField(value: string): string {
  const safe = /^[\s﻿]*[=+\-@]|^[\t\r\n]/u.test(value) ? "'" + value : value;
  return '"' + safe.replaceAll('"', '""') + '"';
}

/** Save a key with the name of the displayed agreement measure.
 * @example exportCsv(rows, "agreement")
 */
export function exportCsv(rows: readonly KeyRow[], kind: Reading["probabilityKind"]): void {
  const header = [`code,reading,${kind},count`];
  const lines = rows.map(({ code, reading, probability, count }) =>
    [csvField(code), csvField(reading), probability, count].join(","));
  download("cipher-lab-key.csv", "text/csv;charset=utf-8", [...header, ...lines].join("\r\n") + "\r\n");
}

/** Save the complete reading, even when the alignment spans multiple pages.
 * @example exportText("meet me")
 */
export function exportText(decoded: string): void {
  download("cipher-lab-reading.txt", "text/plain;charset=utf-8", decoded + "\n");
}
