import { cpSync, rmSync } from "node:fs";

// Package the same static bundle for cipher-lab ui. Remove obsolete hashed chunks.
const source = new URL("./dist/", import.meta.url);
const target = new URL("../cipher_methods/ui/dist/", import.meta.url);
rmSync(target, { force: true, recursive: true });
cpSync(source, target, { recursive: true });
