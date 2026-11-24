"""Web tools for general mode: search (DuckDuckGo, no key), read a page, and a calculator.

Output is kept short and plain so a 4B model can use it without getting lost.
open_url only fetches public internet addresses: it refuses localhost and the LAN, so a
page (or the model) can't make the agent poke Home Assistant, Ollama or the router.
"""
from __future__ import annotations

import ast
import asyncio
import ipaddress
import math
import operator
import re
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import aiohttp

try:  # use Windows' own certificate store; Python's bundled list is missing on this install
    import truststore
    _SSL = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
except ImportError:
    _SSL = True

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ha-agent/0.1"
PAGE_CHARS = 5000      # how much page text goes back to the model
MAX_BYTES = 2_000_000  # stop downloading after this


# ---------- search ----------
async def web_search(query: str, limit: int = 5) -> str:
    query = query.strip()
    if not query:
        return "error: empty search"

    try:
        from ddgs import DDGS
    except ImportError:
        # Not a passing failure: retrying can't help, and "try again" made the model loop.
        return ("error: web search isn't installed on this computer (pip install ddgs). "
                "Don't retry; answer from what you know and say it may be out of date.")

    def run():
        return DDGS().text(query, max_results=limit)

    # DuckDuckGo often rejects the first request of a session, so retry once before giving up.
    for attempt in range(2):
        try:
            hits = await asyncio.wait_for(asyncio.to_thread(run), 20)
            break
        except Exception as e:  # ddgs raises its own types; the model only needs a short reason
            if attempt:
                return f"error: search failed ({type(e).__name__}). Try again or reword."
            await asyncio.sleep(1)
    if not hits:
        return f"no results for '{query}'"
    lines = []
    for i, h in enumerate(hits, 1):
        body = " ".join((h.get("body") or "").split())[:220]
        lines.append(f"{i}. {h.get('title', '')} - {h.get('href', '')}\n   {body}")
    return "\n".join(lines)


# ---------- reading a page ----------
async def _public(host: str) -> bool:
    """True only if every address the host resolves to is on the public internet."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    addrs = {ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos}
    return bool(addrs) and all(a.is_global for a in addrs)


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.out.append(data)

    def text(self) -> str:
        lines = (" ".join(l.split()) for l in "".join(self.out).splitlines())
        return "\n".join(l for l in lines if l)


async def open_url(url: str, session: aiohttp.ClientSession) -> str:
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    # Redirects are followed by hand so every hop gets the same public-address check.
    for _ in range(5):
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            return "error: only http(s) links can be opened"
        if not await _public(u.hostname):
            return "error: blocked on purpose: this assistant never opens local-network or private addresses, only public websites"
        try:
            async with session.get(url, allow_redirects=False, ssl=_SSL, headers={"User-Agent": _UA},
                                   timeout=aiohttp.ClientTimeout(total=20)) as r:
                if r.status in (301, 302, 303, 307, 308) and "Location" in r.headers:
                    url = urljoin(url, r.headers["Location"])
                    continue
                if r.status >= 400:
                    return f"error: the site answered {r.status}"
                kind = r.headers.get("Content-Type", "")
                raw = await r.content.read(MAX_BYTES)
                try:
                    body = raw.decode(r.charset or "utf-8", errors="replace")
                except LookupError:   # the page named a charset Python doesn't know
                    body = raw.decode("utf-8", errors="replace")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return f"error: couldn't load the page ({type(e).__name__})"
        if "html" in kind:
            p = _Text()
            p.feed(body)
            title, text = " ".join(p.title.split()), p.text()
        elif kind.startswith("text/") or "json" in kind:
            title, text = "", body
        else:
            return f"error: not a web page ({kind or 'unknown type'})"
        cut = " …[cut]" if len(text) > PAGE_CHARS else ""
        return f"{title or url}\n{url}\n\n{text[:PAGE_CHARS]}{cut}"
    return "error: too many redirects"


# ---------- calculator ----------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_NAMES = {"pi": math.pi, "e": math.e}
_FUNCS = {f: getattr(math, f) for f in ("sqrt", "sin", "cos", "tan", "log", "log10", "exp",
                                        "floor", "ceil", "radians", "degrees")} | {"abs": abs, "round": round}
# About 1000 digits. Bigger integers are useless to the model, slow to build, and past Python's
# 4300-digit limit they can't even be printed (str() raises ValueError).
_MAX_BITS = 3400


def calc(expr: str) -> str:
    """Safe arithmetic: numbers, + - * / // % ** ^, parentheses, a few math functions. No eval()."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("exponent too large")
            if (isinstance(n.op, ast.Pow) and isinstance(a, int) and isinstance(b, int)
                    and abs(a) > 1 and b * math.log2(abs(a)) > _MAX_BITS):
                raise ValueError("result too large")
            v = _OPS[type(n.op)](a, b)
            if isinstance(v, int) and v.bit_length() > _MAX_BITS:
                raise ValueError("result too large")
            return v
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name) and n.id in _NAMES:
            return _NAMES[n.id]
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS
                and not n.keywords):
            return _FUNCS[n.func.id](*(ev(a) for a in n.args))
        raise ValueError("unsupported")

    try:
        clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr.replace("^", "**"))  # 1,234 -> 1234
        tree = ast.parse(clean.strip(), mode="eval")
        v = ev(tree.body)
    except ZeroDivisionError:
        return "error: division by zero"
    except (SyntaxError, ValueError, TypeError, OverflowError) as e:
        return f"error: can't calculate that ({e or 'bad expression'}). Use numbers and + - * / ** ( )."
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    elif isinstance(v, float):
        v = round(v, 10)
    return f"{expr.strip()} = {v}"
