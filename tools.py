"""Callable research tools (web search, page fetching, parsing) available to the agent."""

from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from bs4 import BeautifulSoup

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_DDG_HTML_URL = "https://html.duckduckgo.com/html/"
_STRIP_TAGS = ("script", "style", "nav", "footer", "header")


def _decode_result_url(href: str) -> str:
    """Resolve a DuckDuckGo redirect link to its underlying target URL."""
    if href.startswith("//"):
        href = "https:" + href
    target = parse_qs(urlsplit(href).query).get("uddg")
    return unquote(target[0]) if target else href


def search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search DuckDuckGo's HTML endpoint and return up to max_results results.

    Each result is a dict with keys "title", "url", and "snippet". Returns an
    empty list on any network or parsing error.
    """
    if not query.strip() or max_results <= 0:
        return []
    try:
        response = httpx.get(
            _DDG_HTML_URL,
            params={"q": query},
            headers={"User-Agent": _USER_AGENT},
            timeout=10.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        results: list[dict[str, str]] = []
        for block in soup.select("div.result"):
            if "result--ad" in (block.get("class") or []):
                continue
            link = block.select_one("a.result__a")
            if link is None:
                continue
            href = link.get("href")
            if not isinstance(href, str) or not href:
                continue
            snippet = block.select_one(".result__snippet")
            results.append(
                {
                    "title": link.get_text(" ", strip=True),
                    "url": _decode_result_url(href),
                    "snippet": snippet.get_text(" ", strip=True) if snippet else "",
                }
            )
            if len(results) >= max_results:
                break
        return results
    except Exception:
        return []


def read_page(url: str, max_chars: int = 4000) -> dict[str, str]:
    """Fetch a web page and return its cleaned, whitespace-collapsed text.

    Removes script, style, nav, footer, and header elements before extracting
    text and truncates the result to max_chars. On any error returns a dict
    with keys "url" and "error" and never raises.
    """
    try:
        response = httpx.get(
            url,
            headers={"User-Agent": _USER_AGENT},
            timeout=10.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup.find_all(list(_STRIP_TAGS)):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = " ".join(soup.get_text(" ").split())
        return {
            "url": str(response.url),
            "title": title,
            "text": text[: max(0, max_chars)],
        }
    except Exception as exc:
        return {"url": url, "error": f"{type(exc).__name__}: {exc}"}
