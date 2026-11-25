# Copied from Justin's LangChat (web_read.py, commit c5bcc0c) with his permission.
# Kept as-is so it can be updated from upstream; web.open_url is the only caller.
"""Turn a fetched web page into something an agent can actually research with.

read_url (agent.py) does the fetching; this module does everything after:

- ``extract(html)`` — find the page's MAIN content (dropping site navigation,
  sidebars, headers/footers, cookie banners) and render it as compact Markdown
  that keeps the structure documentation depends on: headings, lists, tables,
  inline ``code`` and fenced code blocks. Inline elements stay on their line, so
  "a <a>CAN controller</a> built in" reads as one sentence, not three fragments.
- ``paginate(text, size)`` — split long text into pages on line boundaries, so a
  100k-character reference page can be read in full, page by page, instead of
  being cut off after the first screen.
- ``outline(pages)`` — the page's headings with the page each one is on, so the
  agent can jump straight to "API Reference" instead of paging blindly.
- ``find(pages, term)`` — passages around each match of a term, labelled with
  page and section, for pulling one fact out of a long document.

Pure functions over strings — no network — so they're cheap to test.
"""

from __future__ import annotations

import re

# Never content: scripts, styling, non-rendered head data.
_SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "template", "button",
              "select", "option", "input", "canvas", "dialog"}
# Verbatim regions: whitespace IS the content (source code, ASCII art).
_VERBATIM_TAGS = {"pre", "textarea"}
# Site chrome: dropped outright, wherever it is.
_CHROME_TAGS = {"nav", "footer", "aside"}
_CHROME_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search",
                 "menu", "menubar", "dialog", "alertdialog"}
# Class/id words that mark chrome. Only applied to SMALL subtrees (see _prune),
# so a wrapper like <div class="has-sidebar"> around the whole page survives.
_CHROME_HINT = re.compile(
    r"(^|[\s_-])(nav|navbar|navigation|menu|sidebar|side-bar|sidenav|breadcrumbs?|"
    r"cookie|consent|gdpr|banner|footer|masthead|site-header|share|social|"
    r"related|newsletter|subscribe|advert|ads?|promo|popup|modal|skip-link|"
    r"comments?|pagination|pager|edit-on|version-?(?:switcher|selector))($|[\s_-])",
    re.I)
_BLOCK_TAGS = {"p", "div", "section", "article", "main", "header", "blockquote",
               "figure", "figcaption", "details", "summary", "dl", "dt", "dd",
               "address", "form", "fieldset", "center", "hgroup", "body", "html",
               "caption"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


def _soup(html: str):
    from bs4 import BeautifulSoup
    return BeautifulSoup(html or "", "html.parser")


def _text_len(el) -> int:
    return len(re.sub(r"\s+", "", el.get_text()))


def _attr_words(el) -> str:
    cls = el.get("class") or []
    if isinstance(cls, str):
        cls = [cls]
    return " ".join(cls) + " " + (el.get("id") or "")


def _prune(root) -> None:
    """Remove site chrome from ``root`` in place."""
    from bs4.element import Tag
    for el in root.find_all(_SKIP_TAGS):
        el.decompose()
    for el in root.find_all(_CHROME_TAGS):
        el.decompose()
    for el in root.find_all(attrs={"role": True}):
        if (el.get("role") or "").strip().lower() in _CHROME_ROLES:
            el.decompose()
    for el in root.find_all(attrs={"aria-hidden": "true"}):
        el.decompose()
    # A page-level <header> (outside any article/main) is the site masthead; an
    # article's own <header> holds its title and byline, so keep that one.
    for el in root.find_all("header"):
        if not el.find_parent(["article", "main"]):
            el.decompose()
    total = max(1, _text_len(root))
    for el in list(root.find_all(True)):
        if not isinstance(el, Tag) or el.decomposed:
            continue
        if el.name in ("html", "body", "main", "article") or el.get("role") == "main":
            continue
        if not _CHROME_HINT.search(_attr_words(el)):
            continue
        # Never drop something that holds the real content or most of the text.
        if el.find(["main", "article", "h1"]) or el.find(attrs={"role": "main"}):
            continue
        if _text_len(el) > 0.3 * total:
            continue
        el.decompose()


def _content_root(soup):
    """The element holding the page's main content, or the whole body."""
    body = soup.body or soup
    body_len = max(1, _text_len(body))
    cands = soup.find_all("main") + soup.find_all(attrs={"role": "main"})
    if not cands:
        cands = soup.find_all("article")
    if not cands:
        cands = soup.find_all(attrs={"itemprop": "articleBody"})
    best = max(cands, key=_text_len, default=None)
    # Only narrow to the candidate when it's substantial — a tiny <main> wrapper
    # around a hero banner shouldn't hide the actual page.
    if best is not None and (_text_len(best) >= 200 or _text_len(best) >= 0.5 * body_len):
        return best
    return body


class _Markdown:
    """Walks a cleaned tree and emits compact Markdown lines."""

    def __init__(self):
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.prefix = ""          # bullet for the next flushed line
        self.indent = ""          # continuation indent inside list items
        self.list_stack: list[list] = []   # [kind, counter]

    def flush(self):
        text = re.sub(r"[ \t\r\n\f\v]+", " ", "".join(self.buf)).strip()
        self.buf = []
        if text:
            self.lines.append((self.prefix or self.indent) + text)
            self.prefix = ""

    def blank(self):
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def walk(self, node):
        from bs4.element import Tag, NavigableString, Comment, Doctype, \
            ProcessingInstruction, Declaration, CData
        if isinstance(node, (Comment, Doctype, ProcessingInstruction, Declaration)):
            return
        if isinstance(node, (NavigableString, CData)) and not isinstance(node, Tag):
            self.buf.append(str(node))
            return
        if not isinstance(node, Tag):
            return
        name = node.name
        if name in _SKIP_TAGS:
            return
        if name in _VERBATIM_TAGS:
            self.flush()
            code = node.get_text().strip("\n")
            if code.strip():
                self.blank()
                self.lines.append("```\n" + code + "\n```")
                self.blank()
            return
        if name in _HEADINGS:
            self.flush()
            text = re.sub(r"\s+", " ", node.get_text(" ")).strip()
            # Sphinx/MkDocs append a "¶" or "#" permalink to every heading.
            text = re.sub(r"\s*[¶#§]\s*$", "", text).strip()
            if text:
                self.blank()
                self.lines.append("#" * _HEADINGS[name] + " " + text)
            return
        if name == "br":
            self.flush()
            return
        if name == "hr":
            self.flush()
            self.blank()
            return
        if name == "img":
            alt = (node.get("alt") or "").strip()
            if alt:
                self.buf.append(f" [image: {alt}] ")
            return
        if name == "code":
            text = node.get_text()
            if text.strip():
                self.buf.append("`" + re.sub(r"\s+", " ", text).strip() + "`")
            return
        if name == "table":
            self.flush()
            self._table(node)
            return
        if name in ("ul", "ol"):
            self.flush()
            self.list_stack.append([name, 0])
            for child in node.children:
                self.walk(child)
            self.flush()
            self.list_stack.pop()
            self.indent = "  " * len(self.list_stack)
            return
        if name == "li":
            self.flush()
            depth = max(0, len(self.list_stack) - 1)
            if self.list_stack and self.list_stack[-1][0] == "ol":
                self.list_stack[-1][1] += 1
                bullet = f"{self.list_stack[-1][1]}. "
            else:
                bullet = "- "
            self.prefix = "  " * depth + bullet
            self.indent = "  " * (depth + 1)
            for child in node.children:
                self.walk(child)
            self.flush()
            self.indent = "  " * depth
            return
        if name in ("strong", "b"):
            inner = re.sub(r"\s+", " ", node.get_text()).strip()
            if inner and not node.find(["code", "a", "img", "br"]):
                self.buf.append(f"**{inner}**")
                return
        block = name in _BLOCK_TAGS
        if block:
            self.flush()
        for child in node.children:
            self.walk(child)
        if block:
            self.flush()

    def _table(self, table):
        rows = []
        for tr in table.find_all("tr"):
            if tr.find_parent("table") is not table:
                continue          # a nested table's rows belong to that table
            cells = [re.sub(r"\s+", " ", c.get_text(" ")).strip().replace("|", "\\|")
                     for c in tr.find_all(["td", "th"]) if c.find_parent("tr") is tr]
            if any(cells):
                rows.append(cells)
        if not rows:
            return
        self.blank()
        width = max(len(r) for r in rows)
        for i, r in enumerate(rows):
            r = r + [""] * (width - len(r))
            self.lines.append("| " + " | ".join(r) + " |")
            if i == 0:
                self.lines.append("|" + "---|" * width)
        self.blank()

    def result(self) -> str:
        self.flush()
        text = "\n".join(self.lines)
        text = re.sub(r"[ \t]+\n", "\n", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(html: str, strip_chrome: bool = True):
    """Parse HTML into ``(markdown_text, iframes, images, title)``.

    iframes: embed src URLs (trinket.io editors, videos) — their content is
    JS-loaded, so the caller lists them for the agent to follow.
    images: ``(alt, src)`` for every <img>; srcs are left as written.
    Both are collected from the WHOLE page, before chrome is removed.
    """
    soup = _soup(html)
    iframes = [s for s in ((f.get("src") or "").strip() for f in soup.find_all("iframe")) if s]
    images = [((im.get("alt") or "").strip(), (im.get("src") or "").strip())
              for im in soup.find_all("img")]
    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()
    if strip_chrome:
        root = _content_root(soup)
        _prune(root)
        # Pruning can empty a page whose content all lived in "chrome" (some
        # landing pages). Fall back to the unpruned body rather than nothing.
        if _text_len(root) < 40:
            soup = _soup(html)
            root = soup.body or soup
            for el in root.find_all(_SKIP_TAGS):
                el.decompose()
    else:
        root = soup.body or soup
        for el in root.find_all(_SKIP_TAGS):
            el.decompose()
    md = _Markdown()
    md.walk(root)
    return md.result(), iframes, images, title


# ── Paging ────────────────────────────────────────────────────────────────────

def paginate(text: str, size: int) -> list[str]:
    """Split ``text`` into chunks of at most ~``size`` chars on line boundaries
    (preferring a blank line or heading near the end of each chunk). A single
    line longer than ``size`` is hard-split."""
    size = max(500, int(size))
    if len(text) <= size:
        return [text]
    pages, cur, cur_len = [], [], 0
    in_fence = False
    flags: list[bool] = []           # parallel to cur: line is inside a fence
    for line in text.split("\n"):
        while len(line) > size:              # pathological one-line page
            if cur:
                pages.append("\n".join(cur)); cur, flags, cur_len = [], [], 0
            pages.append(line[:size]); line = line[size:]
        if cur_len + len(line) + 1 > size and cur:
            # Prefer to break at the last heading/blank line in the back third,
            # so a section's heading starts the next page rather than ending this one.
            cut = None
            for i in range(len(cur) - 1, max(0, len(cur) * 2 // 3) - 1, -1):
                if not flags[i] and (cur[i].startswith("#") or cur[i] == ""):
                    cut = i
                    break
            if cut:
                pages.append("\n".join(cur[:cut]).rstrip())
                cur, flags = cur[cut:], flags[cut:]
                if cur and cur[0] == "":
                    cur, flags = cur[1:], flags[1:]
            else:
                pages.append("\n".join(cur).rstrip())
                cur, flags = [], []
            cur_len = sum(len(x) + 1 for x in cur)
        if line.startswith("```"):
            flags.append(True)
            in_fence = not in_fence
        else:
            flags.append(in_fence)
        cur.append(line)
        cur_len += len(line) + 1
    if cur and "\n".join(cur).strip():
        pages.append("\n".join(cur).rstrip())
    pages = [p for p in pages if p.strip()] or [""]
    # A code block longer than a page straddles the break: close its fence at the
    # end of one page and reopen it on the next, so each page is valid Markdown.
    open_fence = False
    for i, p in enumerate(pages):
        if open_fence:
            p = "```\n" + p
        open_fence = sum(1 for ln in p.split("\n") if ln.startswith("```")) % 2 == 1
        pages[i] = p + "\n```" if open_fence else p
    return pages


def _headings(text: str):
    """``[(offset, level, title)]`` for Markdown headings outside ``` fences."""
    out, pos, in_fence = [], 0, False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            m = re.match(r"^(#{1,6}) (.+)$", line)
            if m:
                out.append((pos, len(m.group(1)), m.group(2).strip()))
        pos += len(line) + 1
    return out


def outline(pages: list[str], max_items: int = 60) -> list[tuple[int, int, str]]:
    """``[(level, page_no, heading)]`` for every Markdown heading, 1-based pages.
    When there are more than ``max_items`` headings, the deepest levels are
    dropped first so the overview still spans the whole document."""
    items = [(lvl, pno, title) for pno, page in enumerate(pages, 1)
             for _, lvl, title in _headings(page)]
    for cutoff in (6, 5, 4, 3, 2, 1):
        kept = [it for it in items if it[0] <= cutoff]
        if len(kept) <= max_items:
            return kept
    return items[:max_items]


def find(pages: list[str], term: str, context: int = 400, max_hits: int = 8):
    """Passages around each case-insensitive match of ``term``.

    Returns ``(hits, total)`` where each hit is ``(page_no, section, snippet)``.
    Matches close together are merged into one passage. ``term`` is matched as
    plain text; several words separated by `` | `` are alternatives.
    """
    alts = [t.strip() for t in (term or "").split("|") if t.strip()]
    if not alts:
        return [], 0
    pat = re.compile("|".join(re.escape(a) for a in alts), re.I)
    hits, total = [], 0
    carried = ""          # last heading seen on earlier pages
    for pno, page in enumerate(pages, 1):
        page_heads = _headings(page)
        spans = []
        for m in pat.finditer(page):
            total += 1
            s, e = max(0, m.start() - context), min(len(page), m.end() + context)
            if spans and s <= spans[-1][1]:
                spans[-1][1] = e
            else:
                spans.append([s, e, m.start()])
        for s, e, at in spans:
            if len(hits) >= max_hits:
                continue
            # Snap to whole lines so a passage doesn't start mid-word.
            s2 = page.rfind("\n", 0, s) + 1 if s > 0 else 0
            e2 = page.find("\n", e)
            e2 = len(page) if e2 == -1 else e2
            if e2 - s2 > 3 * context + 400:
                s2, e2 = s, e
            heads = [t for off, _, t in page_heads if off < at]
            section = heads[-1] if heads else carried
            hits.append((pno, section, page[s2:e2].strip()))
        if page_heads:
            carried = page_heads[-1][2]
    return hits, total
