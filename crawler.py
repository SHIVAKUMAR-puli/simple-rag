"""Crawl the AP State Portal (https://ap.gov.in/#/) and save page text to data/pages.jsonl.

The portal is an Angular single-page app: the HTML is an empty <app-root> shell and all
content is rendered by JavaScript from https://www.ap.gov.in/api/api/... So a plain
requests/BeautifulSoup crawler sees nothing; we render each route in headless Chromium
(Playwright) and read the text after the page settles.

Usage:
    python crawler.py                 # crawl up to 300 pages
    python crawler.py --max-pages 50
"""

import argparse
import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from playwright.async_api import async_playwright

START_URL = "https://ap.gov.in/#/home"
ALLOWED_HOSTS = {"ap.gov.in", "www.ap.gov.in"}
OUT_FILE = Path("data/pages.jsonl")

# Everything inside <app-websitelanding> except the shared menu and footer is page content.
# Accordions (e.g. MLA lists per district) keep their rows in the DOM but display:none,
# and innerText skips hidden nodes, so we force collapsed elements visible first.
EXTRACT_JS = r"""
() => {
  const root = document.querySelector('app-websitelanding') || document.querySelector('app-root');
  const skip = new Set(['APP-HEADERTWO', 'APP-FOOTER', 'ROUTER-OUTLET', 'SCRIPT', 'STYLE', 'NOSCRIPT']);
  const content = Array.from(root.children).filter(c => !skip.has(c.tagName));
  for (const c of content) {
    for (const el of c.querySelectorAll('*')) {
      if (getComputedStyle(el).display === 'none' && !skip.has(el.tagName)) el.style.display = 'block';
    }
  }
  const text = content.map(c => c.innerText || '').join('\n');
  const links = Array.from(document.querySelectorAll('a[href]')).map(a => a.href);
  return { text, links };
}
"""


def normalize(url: str) -> str | None:
    """Return a canonical https://ap.gov.in/#/<route> URL, or None if it should not be crawled."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or p.netloc.lower() not in ALLOWED_HOSTS:
        return None
    frag = p.fragment
    if not frag.startswith("/") or frag == "/":
        # '#', '#modalslide', '#profile' etc. are in-page anchors/modals, not routes
        return START_URL if frag in ("", "/") and p.path in ("", "/") else None
    route = frag.rstrip("/")
    if route.startswith("/admin"):
        return None
    return f"https://ap.gov.in/#{route}"


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("▼", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # Pages start with "<Heading>\nHome\n<Heading>\n" (heading + breadcrumb); keep one heading.
    return re.sub(r"^(.+)\nHome\n\1\n", r"\1\n", text)


def make_title(text: str, route: str) -> str:
    """Page heading (first line), plus the sub-page name for deep routes like /history/details/kakatiyas."""
    if route.strip("/") == "home":
        return "Home - AP State Portal"
    heading = text.split("\n", 1)[0].strip()[:120]
    slug = route.rstrip("/").rsplit("/", 1)[-1]
    sub = slug.replace("-", " ").title()
    deep = route.strip("/").count("/") >= 2
    if deep and re.sub(r"\W", "", slug.lower()) not in re.sub(r"\W", "", heading.lower()):
        return f"{heading} - {sub}"
    return heading or sub


CONTENT_READY_JS = r"""
() => {
  const root = document.querySelector('app-websitelanding');
  if (!root) return false;
  return Array.from(root.children).some(c =>
    !['APP-HEADERTWO', 'APP-FOOTER', 'ROUTER-OUTLET'].includes(c.tagName) && (c.innerText || '').trim().length > 0);
}
"""


async def fetch(context, url: str, settle_ms: int, retries: int = 2) -> dict:
    for attempt in range(retries + 1):
        page = await context.new_page()
        try:
            # A fresh page per URL forces Angular to render the route from scratch.
            # Not 'networkidle': the home page's Google Map keeps the network busy.
            await page.goto(url, wait_until="load", timeout=60000)
            await page.wait_for_function(CONTENT_READY_JS, timeout=30000)
            try:  # give API-driven tables a moment to fill in
                await page.wait_for_load_state("networkidle", timeout=10000)
            except Exception:
                pass
            await page.wait_for_timeout(settle_ms)
            return await page.evaluate(EXTRACT_JS)
        except Exception:
            if attempt == retries:
                raise
            await asyncio.sleep(3)
        finally:
            await page.close()


async def crawl(max_pages: int, concurrency: int, settle_ms: int) -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    queue: asyncio.Queue[str] = asyncio.Queue()
    seen: set[str] = {START_URL}
    content_hashes: set[str] = set()
    await queue.put(START_URL)
    saved = 0
    lock = asyncio.Lock()

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(user_agent="simple-rag-learning-crawler/1.0 (+playwright)")

        with OUT_FILE.open("w", encoding="utf-8") as out:

            async def worker(wid: int):
                nonlocal saved
                while True:
                    url = await queue.get()
                    try:
                        if saved >= max_pages:
                            continue
                        try:
                            data = await fetch(context, url, settle_ms)
                        except Exception as e:  # timeouts, navigation errors
                            print(f"[w{wid}] FAIL {url}: {type(e).__name__}: {e}".splitlines()[0])
                            continue

                        for link in data["links"]:
                            n = normalize(link)
                            if n and n not in seen:
                                seen.add(n)
                                await queue.put(n)

                        text = clean_text(data["text"])
                        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
                        async with lock:
                            if len(text) < 80 or digest in content_hashes or saved >= max_pages:
                                print(f"[w{wid}] skip {url} ({len(text)} chars, empty or duplicate)")
                                continue
                            content_hashes.add(digest)
                            route = url.split("#", 1)[1]
                            record = {
                                "url": url,
                                "route": route,
                                "section": route.strip("/").split("/")[0] or "home",
                                "title": make_title(text, route),
                                "text": text,
                                "crawled_at": datetime.now(timezone.utc).isoformat(),
                            }
                            out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            out.flush()
                            saved += 1
                            print(f"[w{wid}] saved #{saved} {url} ({len(text)} chars)")
                        await asyncio.sleep(0.5)  # be polite to a government server
                    finally:
                        queue.task_done()

            workers = [asyncio.create_task(worker(i)) for i in range(concurrency)]
            await queue.join()
            for w in workers:
                w.cancel()

        await browser.close()

    print(f"\nDone. Discovered {len(seen)} routes, saved {saved} pages -> {OUT_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--settle-ms", type=int, default=1500, help="extra wait after network idle")
    args = ap.parse_args()
    asyncio.run(crawl(args.max_pages, args.concurrency, args.settle_ms))
