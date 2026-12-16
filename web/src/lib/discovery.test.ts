import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

function source(path: string): string {
  return readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");
}

const page = source("index.html");
const [application, faq] = [...page.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)]
  .map(([, text]) => JSON.parse(text));

test("the application, social previews and sitemap share one canonical address", () => {
  const canonical = page.match(/<link rel="canonical" href="([^"]+)"/)?.[1];
  assert.equal(canonical, "https://prabal.ca/cipher-lab");
  assert.deepEqual(new Set(application["@type"]), new Set(["WebApplication", "SoftwareApplication"]));
  assert.equal(application.url, canonical);
  assert.equal(application.image, `${canonical}/preview.webp`);
  const meta = new Map([...page.matchAll(/<meta (?:name|property)="([^"]+)" content="([^"]+)"/g)]
    .map(([, key, value]) => [key, value]));
  const subtitle = page.match(/<div class="intro">[\s\S]*?<p>([^<]+)<\/p>/)?.[1];
  assert.ok(subtitle && application.description.startsWith(subtitle));
  assert.equal(meta.get("description"), application.description);
  for (const channel of ["og", "twitter"]) {
    assert.equal(meta.get(`${channel}:description`), application.description);
    assert.equal(meta.get(`${channel}:url`), canonical);
    assert.equal(meta.get(`${channel}:image`), application.image);
    assert.ok(meta.get(`${channel}:image:alt`));
  }
  assert.equal(meta.get("twitter:card"), "summary_large_image");
  assert.ok(source("public/sitemap.xml").includes(`<loc>${canonical}</loc>`));
  assert.ok(source("public/robots.txt").includes(`Sitemap: ${canonical}/sitemap.xml`));
  const manifest = JSON.parse(source("public/manifest.webmanifest"));
  assert.equal(manifest.short_name, application.name);
  assert.equal(manifest.description, application.description);
  assert.equal(new URL(manifest.start_url, canonical + "/").href, canonical + "/");
  assert.equal(manifest.scope, manifest.start_url);
});

test("each structured answer matches a question readers can open without scripts", () => {
  assert.equal(faq["@type"], "FAQPage");
  assert.equal(faq.url, application.url);
  assert.equal(faq.about["@id"], application["@id"]);
  const section = page.match(/<section id="faq"[^>]*>([\s\S]*?)<\/section>/)?.[1];
  assert.ok(section);
  const items = [...section.matchAll(/<summary>([^<]+)<\/summary>\s*<p>([^<]+)<\/p>/g)];
  assert.ok(items.length > 0);
  assert.deepEqual(faq.mainEntity, items.map(([, name, text]) => ({
    "@type": "Question", name, acceptedAnswer: { "@type": "Answer", text },
  })));
});

test("the paper and source metadata match the preferred citation", () => {
  const article = application.citation;
  assert.equal(article["@type"], "ScholarlyArticle");
  assert.equal(application.isBasedOn["@type"], "SoftwareSourceCode");
  assert.equal(application.isBasedOn.codeRepository, article.url);
  const citation = source("../CITATION.cff").split("preferred-citation:")[1];
  for (const [key, value] of Object.entries({
    title: article.headline, author: article.author.name, publication_date: article.datePublished, public_url: article.url,
  })) {
    assert.ok(page.includes(`name="citation_${key}" content="${value}"`));
    if (key === "author") assert.ok(String(value).split(" ").every((part) => citation.includes(part)));
    else assert.ok(citation.includes(String(value)));
  }
  assert.equal(faq.mainEntity.length, 8);
});
