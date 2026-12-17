"""Network lookups and narrowly scoped macOS actions."""

import asyncio
import base64
from html import unescape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree

from tools.manager import Tool, ToolError


class TemporaryQueryError(ToolError):
    """A transient failure on an idempotent lookup."""


async def fetch(url, params, headers=None):
    try:
        import httpx2 as http
    except ImportError:
        import httpx as http

    try:
        async with http.AsyncClient(
            timeout=8, follow_redirects=True, max_redirects=5
        ) as client:
            async with client.stream(
                "GET", url, params=params, headers=headers
            ) as response:
                response.raise_for_status()
                data = bytearray()
                async for block in response.aiter_bytes(chunk_size=16384):
                    data.extend(block)
                    if len(data) > 1_500_000:
                        raise ToolError("查询结果过大。")
                return data.decode("utf-8", "replace")
    except http.TimeoutException:
        raise TimeoutError from None
    except http.ConnectError:
        raise TemporaryQueryError(
            "无法连接查询服务，请检查网络、DNS 和代理。"
        ) from None
    except http.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (408, 500, 502, 503, 504):
            raise TemporaryQueryError(f"服务暂时异常（HTTP {code}）。") from None
        raise ToolError(f"查询服务返回 HTTP {code}，请检查访问权限或限流。") from None
    except http.ProxyError:
        raise TemporaryQueryError("代理连接失败。") from None
    except (http.TransportError, http.DecodingError) as exc:
        raise TemporaryQueryError(
            f"连接中断或响应异常（{type(exc).__name__}）。"
        ) from None
    except http.HTTPError as exc:
        raise ToolError(f"查询请求失败（{type(exc).__name__}）。") from None


async def weather_json(stage, url, params):
    # Retry only the failed GET, on the same host. Avoid compressed responses on
    # retry in case the network or a proxy truncated the first stream.
    for attempt in range(2):
        try:
            async with asyncio.timeout(2.8):
                headers = {"Accept-Encoding": "identity"} if attempt else None
                data = json.loads(await fetch(url, params, headers))
                if not isinstance(data, dict):
                    raise TemporaryQueryError("返回内容不完整。")
                return data
        except TimeoutError:
            reason = "请求超时。"
        except json.JSONDecodeError:
            reason = "返回内容无法解析。"
        except TemporaryQueryError as exc:
            reason = str(exc)
        except ToolError as exc:
            raise ToolError(f"{stage}失败，{exc}") from None
        if attempt == 0:
            await asyncio.sleep(0.15)
    raise ToolError(f"{stage}重试后仍失败，{reason}")


def conditions(code):
    for codes, word in (
        ((0, 1), "晴"),
        ((2,), "多云"),
        ((3,), "阴"),
        ((45, 48), "雾"),
        ((51, 53, 55), "毛毛雨"),
        ((56, 57, 66, 67), "冻雨"),
        ((61, 63, 65), "雨"),
        ((71, 73, 75, 77), "雪"),
        ((80, 81, 82), "阵雨"),
        ((85, 86), "阵雪"),
        ((95, 96, 99), "雷暴"),
    ):
        if code in codes:
            return word
    return "未知"


async def weather(args):
    city = args["city"].strip()
    locations = await weather_json(
        "城市定位",
        "https://geocoding-api.open-meteo.com/v1/search",
        dict(name=city, count=1, language="zh"),
    )
    places = locations.get("results")
    if not places:
        raise ToolError("没找到这个城市，请换一个地名。")
    place = places[0]
    data = await weather_json(
        "天气预报查询",
        "https://api.open-meteo.com/v1/forecast",
        dict(
            latitude=place["latitude"],
            longitude=place["longitude"],
            timezone="auto",
            forecast_days=7,
            current="temperature_2m,weather_code",
            daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        ),
    )
    now, daily = data["current"], data["daily"]
    forecast = [
        dict(
            date=date,
            sky=conditions(daily["weather_code"][i]),
            high=daily["temperature_2m_max"][i],
            low=daily["temperature_2m_min"][i],
            rain_pct=daily["precipitation_probability_max"][i],
        )
        for i, date in enumerate(daily["time"])
    ]
    location = " ".join(
        dict.fromkeys(
            filter(None, (place.get("country"), place.get("admin1"), place["name"]))
        )
    )
    return dict(
        source="Open-Meteo",
        location=location,
        unit="°C",
        local_time=now["time"],
        current=now["temperature_2m"],
        sky=conditions(now["weather_code"]),
        forecast=forecast,
    )


BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
BROWSER_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}
EN_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)
ZH_FILLERS_RE = re.compile(
    r"请问|帮我|一下|为什么|有什么|什么|怎么|如何|哪些|哪个|哪里|哪儿|多少|几个"
)
ZH_SPLIT_RE = re.compile(r"[^\u4e00-\u9fff]+|[的了吗呢吧啊呀哦嗯着过地得在是有和与及也都很么啥这那]+")
CHALLENGE_WORDS = (
    "captcha",
    "verify you are human",
    "are you a robot",
    "人机验证",
    "安全验证",
    "访问验证",
    "验证码",
)


def link(value):
    value = value.strip()
    if value.startswith("//"):
        value = "https:" + value
    try:
        parsed = urlsplit(value)
        if parsed.hostname in (
            "duckduckgo.com",
            "html.duckduckgo.com",
            "lite.duckduckgo.com",
        ) or value.startswith("/l/"):
            value = parse_qs(parsed.query).get("uddg", [""])[0]
            parsed = urlsplit(value)
        elif parsed.hostname in (
            "bing.com",
            "www.bing.com",
            "cn.bing.com",
        ) and parsed.path.startswith("/ck/a"):
            encoded = parse_qs(parsed.query).get("u", [""])[0]
            if encoded.startswith("a1"):
                raw = encoded[2:]
                padded = raw + "=" * (-len(raw) % 4)
                try:
                    value = base64.urlsafe_b64decode(padded.encode("ascii")).decode(
                        "utf-8"
                    )
                except (ValueError, UnicodeDecodeError):
                    return ""
                parsed = urlsplit(value)
        if (
            parsed.scheme in ("https", "http")
            and parsed.hostname
            and len(value) <= 1500
        ):
            return value
    except ValueError:
        pass  # One malformed link should not discard the rest of a result page.
    return ""


def clean(text):
    return " ".join(unescape(re.sub("<[^>]*>", "", text or "")).split())


def has_cjk(text):
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _latin_matches(terms, text):
    return sum(
        1
        for term in terms
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text)
    )


def is_relevant(query, items):
    """Reject completely unrelated or truncated fallback results."""
    q = (query or "").strip().casefold()
    if not q or not items:
        return bool(items)
    raw_latin = list(dict.fromkeys(re.findall(r"[a-z0-9]+", q)))
    latin = [t for t in raw_latin if t not in EN_STOP_WORDS] or raw_latin
    specific_latin = [
        t for t in latin if len(t) >= 3 and any(ch.isalpha() for ch in t)
    ]
    q_zh = ZH_FILLERS_RE.sub(" ", q)
    cjk_runs = [r for r in ZH_SPLIT_RE.split(q_zh) if r]
    if not cjk_runs:
        cjk_runs = re.findall(r"[\u4e00-\u9fff]+", q)
    cjk_chars = list(dict.fromkeys("".join(cjk_runs)))
    cjk_bigrams = list(
        dict.fromkeys(
            run[i : i + 2] for run in cjk_runs for i in range(len(run) - 1)
        )
    )
    if not latin and not cjk_chars:
        return True

    texts = [
        f"{item.get('title', '')} {item.get('snippet', '')}".casefold()
        for item in items
    ]
    corpus = " ".join(texts)

    corpus_lat = _latin_matches(latin, corpus)
    corpus_cjk = sum(1 for ch in cjk_chars if ch in corpus)
    if corpus_lat == 0 and corpus_cjk == 0:
        return False

    if specific_latin:
        corpus_spec = _latin_matches(specific_latin, corpus)
        if corpus_spec == 0:
            if not cjk_chars or corpus_lat == 0 or corpus_cjk < 2:
                return False
        elif not cjk_chars and len(specific_latin) >= 3 and corpus_spec < 2:
            return False

    if not latin and len(cjk_chars) >= 5:
        best_chars = max(sum(1 for ch in cjk_chars if ch in text) for text in texts)
        best_bigrams = max(
            sum(1 for bg in cjk_bigrams if bg in text) for text in texts
        )
        ratio = best_chars / len(cjk_chars)
        if best_chars < 3 or ratio < 0.45:
            return False
        if len(cjk_bigrams) >= 3 and best_bigrams < 2 and ratio < 0.60:
            return False

    return True


def results(source, rows, *, query=None):
    items = []
    seen = set()
    for row in rows:
        title = " ".join((row.get("title") or "").split())[:150]
        url = row.get("url") or ""
        if not title or not url:
            continue
        key = (title.casefold(), url)
        if key in seen:
            continue
        seen.add(key)
        item = dict(row, title=title, url=url)
        if "snippet" in item:
            item["snippet"] = " ".join((item.get("snippet") or "").split())[:220]
        items.append(item)
        if len(items) >= 4:
            break
    if not items:
        raise ToolError("没有可用的搜索结果。")
    if query is not None and not is_relevant(query, items):
        raise ToolError("返回结果与查询不相关。")
    return dict(source=source, items=items)


def rss_items(xml):
    if "<!DOCTYPE" in xml.upper():
        raise ToolError("返回的页面不是有效的 RSS。")
    try:
        channel = ElementTree.fromstring(xml).find("./channel")
    except ElementTree.ParseError:
        channel = None
    if channel is None:
        raise ToolError("返回的页面不是有效的 RSS。")
    return channel.findall("item")[:12]


async def news(args):
    xml = await fetch(
        "https://news.google.com/rss/search",
        dict(q=args["query"], hl="zh-CN", gl="CN", ceid="CN:zh-Hans"),
    )
    return results(
        "Google News",
        [
            dict(
                title=clean(item.findtext("title"))[:150],
                date=(item.findtext("pubDate") or "")[:35],
                url=link(item.findtext("link") or ""),
            )
            for item in rss_items(xml)
        ],
    )


class SearchPage(HTMLParser):
    """DuckDuckGo HTML and Lite results, ignoring navigation links."""

    def __init__(self):
        super().__init__()
        self.items = []
        self.field = self.end_tag = None
        self.challenge = self.no_matches = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        classes = (attr.get("class") or "").split()
        if (
            attr.get("id") == "challenge-form"
            or "anomaly-modal" in classes
            or "/anomaly.js" in (attr.get("action") or "")
        ):
            self.challenge = True
        if "no-results" in classes or "no-results__message" in classes:
            self.no_matches = True
        if tag == "a" and ("result__a" in classes or "result-link" in classes):
            self.items.append(
                dict(title="", snippet="", url=link(attr.get("href") or ""))
            )
            self.field, self.end_tag = "title", tag
        elif self.items and (
            "result__snippet" in classes or "result-snippet" in classes
        ):
            self.field, self.end_tag = "snippet", tag

    def handle_endtag(self, tag):
        if tag == self.end_tag:
            self.field = self.end_tag = None

    def handle_data(self, data):
        if self.field:
            self.items[-1][self.field] = (self.items[-1][self.field] + data)[:220]


async def duck_search(query):
    html = await fetch(
        "https://html.duckduckgo.com/html/", {"q": query}, BROWSER_HEADERS
    )
    page = SearchPage()
    page.feed(html)
    page.close()
    if page.challenge:
        raise ToolError("返回人机验证页")
    if page.no_matches:
        raise ToolError("没有匹配结果")
    if not page.items:
        raise ToolError("未识别搜索结果页面" if html.strip() else "返回空页面")
    return results("DuckDuckGo", page.items, query=query)


class BingPage(HTMLParser):
    """Bing HTML organic results (<li class="b_algo">)."""

    def __init__(self):
        super().__init__()
        self.items = []
        self.challenge = self.no_matches = False
        self._algo_depth = 0
        self._in_h2 = False
        self._caption_depth = 0
        self._current = None
        self._field = None
        self._field_tag = None
        self._field_depth = 0
        self._skip_stack = []
        self._in_title = False
        self._page_title = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        classes = set((attr.get("class") or "").split())
        elem_id = (attr.get("id") or "").lower()
        action = (attr.get("action") or "").lower()
        if (
            elem_id in ("b_captcha", "challenge-form", "turnstile-widget")
            or "b_captcha" in classes
            or (
                tag == "form"
                and any(word in action for word in ("captcha", "challenge", "verify"))
            )
        ):
            self.challenge = True
        if tag == "li" and "b_no" in classes:
            self.no_matches = True
        if tag == "title":
            self._in_title = True
            return
        if tag in ("script", "style", "noscript"):
            self._skip_stack.append(tag)
            return
        if self._skip_stack:
            if tag == self._skip_stack[-1]:
                self._skip_stack.append(tag)
            return

        if tag == "li":
            if self._algo_depth > 0:
                self._algo_depth += 1
            elif "b_algo" in classes:
                self._algo_depth = 1
                self._current = dict(title="", snippet="", url="")
                self._in_h2 = False
                self._caption_depth = 0
                self._field = self._field_tag = None
                self._field_depth = 0
            return

        if self._algo_depth == 0 or self._current is None:
            return

        if tag == "div":
            if self._caption_depth > 0:
                self._caption_depth += 1
            elif "b_caption" in classes:
                self._caption_depth = 1

        if tag == "h2":
            self._in_h2 = True
            return

        if self._field is not None:
            if (
                (tag == "a" and "b_algoReadMore" in classes)
                or (tag == "span" and "algoSlug_icon" in classes)
            ):
                self._skip_stack.append(tag)
                return
            if tag == self._field_tag:
                self._field_depth += 1
            return

        if self._in_h2 and tag == "a" and not self._current["url"]:
            url = link(attr.get("href") or "")
            if url:
                self._current["url"] = url
                self._field, self._field_tag, self._field_depth = "title", "a", 1
        elif (
            tag == "p"
            and not self._current["snippet"]
            and (
                self._caption_depth > 0
                or any(c.startswith("b_lineclamp") for c in classes)
            )
        ):
            self._field, self._field_tag, self._field_depth = "snippet", "p", 1

    def handle_endtag(self, tag):
        if tag == "title" and self._in_title:
            self._in_title = False
            title = "".join(self._page_title).lower()
            if any(word in title for word in CHALLENGE_WORDS):
                self.challenge = True
            return
        if self._skip_stack:
            if tag == self._skip_stack[-1]:
                self._skip_stack.pop()
            return
        if self._algo_depth == 0:
            return
        if self._field is not None and tag == self._field_tag:
            self._field_depth -= 1
            if self._field_depth <= 0:
                if self._current is not None:
                    self._current[self._field] = " ".join(
                        self._current[self._field].split()
                    )
                self._field = self._field_tag = None
                self._field_depth = 0
        if tag == "h2":
            self._in_h2 = False
        if tag == "div" and self._caption_depth > 0:
            self._caption_depth -= 1
        if tag == "li":
            self._algo_depth -= 1
            if self._algo_depth == 0 and self._current is not None:
                self._current["title"] = " ".join(self._current["title"].split())[:150]
                self._current["snippet"] = " ".join(
                    self._current["snippet"].split()
                )[:220]
                if self._current["title"] and self._current["url"]:
                    self.items.append(self._current)
                self._current = None
                self._field = self._field_tag = None
                self._field_depth = 0

    def handle_data(self, data):
        if self._in_title:
            self._page_title.append(data)
            return
        if self._skip_stack or self._field is None or self._current is None:
            return
        if len(self._current[self._field]) < 320:
            self._current[self._field] += data


class SoPage(HTMLParser):
    """360 Search (www.so.com/s) organic results (<li class="res-list">)."""

    def __init__(self):
        super().__init__()
        self.items = []
        self.challenge = self.no_matches = False
        self._ad_depth = 0
        self._item_depth = 0
        self._in_res_title = False
        self._current = None
        self._field = None
        self._field_tag = None
        self._field_depth = 0
        self._skip_stack = []
        self._in_title = False
        self._page_title = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        classes = set((attr.get("class") or "").split())
        elem_id = (attr.get("id") or "").lower()
        action = (attr.get("action") or "").lower()
        if (
            any(w in elem_id for w in ("captcha", "seccode"))
            or any(w in c.lower() for c in classes for w in ("captcha", "seccode"))
            or (
                tag == "form"
                and any(w in action for w in ("captcha", "seccode", "verify"))
            )
        ):
            self.challenge = True
        if "so-notfound" in classes or "no-result" in classes:
            self.no_matches = True
        if tag == "title":
            self._in_title = True
            return
        if tag in ("script", "style", "noscript"):
            self._skip_stack.append(tag)
            return
        if self._skip_stack:
            if tag == self._skip_stack[-1]:
                self._skip_stack.append(tag)
            return

        if tag == "ul":
            if self._ad_depth > 0:
                self._ad_depth += 1
            elif elem_id == "e_idea_pp" or "e_result" in classes:
                self._ad_depth = 1
            return
        if self._ad_depth > 0:
            return

        if tag == "li":
            if self._item_depth > 0:
                self._item_depth += 1
            elif "res-list" in classes:
                self._item_depth = 1
                self._current = dict(title="", snippet="", url="")
                self._in_res_title = False
                self._field = self._field_tag = None
                self._field_depth = 0
            return

        if self._item_depth == 0 or self._current is None:
            return

        if tag == "h3" and "res-title" in classes:
            self._in_res_title = True
            return

        if self._field is not None:
            if tag == self._field_tag:
                self._field_depth += 1
            return

        if self._in_res_title and tag == "a" and not self._current["url"]:
            url = link(attr.get("data-mdurl") or "") or link(attr.get("href") or "")
            if url:
                self._current["url"] = url
                self._field, self._field_tag, self._field_depth = "title", "a", 1
        elif tag == "p" and "res-desc" in classes and not self._current["snippet"]:
            self._field, self._field_tag, self._field_depth = "snippet", "p", 1
        elif (
            tag == "span"
            and "res-list-summary" in classes
            and not self._current["snippet"]
        ):
            self._field, self._field_tag, self._field_depth = "snippet", "span", 1

    def handle_endtag(self, tag):
        if tag == "title" and self._in_title:
            self._in_title = False
            title = "".join(self._page_title).lower()
            if any(word in title for word in CHALLENGE_WORDS):
                self.challenge = True
            return
        if self._skip_stack:
            if tag == self._skip_stack[-1]:
                self._skip_stack.pop()
            return
        if tag == "ul" and self._ad_depth > 0:
            self._ad_depth -= 1
            return
        if self._ad_depth > 0 or self._item_depth == 0:
            return
        if self._field is not None and tag == self._field_tag:
            self._field_depth -= 1
            if self._field_depth <= 0:
                if self._current is not None:
                    self._current[self._field] = " ".join(
                        self._current[self._field].split()
                    )
                self._field = self._field_tag = None
                self._field_depth = 0
        if tag == "h3":
            self._in_res_title = False
        if tag == "li":
            self._item_depth -= 1
            if self._item_depth == 0 and self._current is not None:
                self._current["title"] = " ".join(self._current["title"].split())[:150]
                self._current["snippet"] = " ".join(
                    self._current["snippet"].split()
                )[:220]
                if self._current["title"] and self._current["url"]:
                    self.items.append(self._current)
                self._current = None
                self._field = self._field_tag = None
                self._field_depth = 0

    def handle_data(self, data):
        if self._in_title:
            self._page_title.append(data)
            return
        if self._skip_stack or self._field is None or self._current is None:
            return
        if len(self._current[self._field]) < 320:
            self._current[self._field] += data


async def bing_search(query):
    params = {"q": query}
    if has_cjk(query):
        params["setlang"] = "zh-hans"
    html = await fetch("https://www.bing.com/search", params, BROWSER_HEADERS)
    page = BingPage()
    page.feed(html)
    page.close()
    if page.challenge:
        raise ToolError("返回人机验证页")
    if page.no_matches:
        raise ToolError("没有匹配结果")
    if not page.items:
        raise ToolError("未识别搜索结果页面" if html.strip() else "返回空页面")
    return results("Bing", page.items, query=query)


async def so_search(query):
    html = await fetch("https://www.so.com/s", {"q": query}, BROWSER_HEADERS)
    page = SoPage()
    page.feed(html)
    page.close()
    if page.challenge:
        raise ToolError("返回人机验证页")
    if page.no_matches:
        raise ToolError("没有匹配结果")
    if not page.items:
        raise ToolError("未识别搜索结果页面" if html.strip() else "返回空页面")
    return results("360", page.items, query=query)


async def search(args):
    query = args["query"].strip()
    key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if key:
        data = json.loads(
            await fetch(
                "https://api.search.brave.com/res/v1/web/search",
                dict(q=query, count=4),
                {"X-Subscription-Token": key},
            )
        )
        return results(
            "Brave Search",
            [
                dict(
                    title=clean(r.get("title"))[:120],
                    snippet=clean(r.get("description"))[:220],
                    url=link(r["url"]),
                )
                for r in data.get("web", {}).get("results", [])[:4]
            ],
        )

    # Reserve time across providers within the tool's 12 second budget.
    # Cancellation is deliberately not a reason to send another request.
    providers = (
        (
            ("DuckDuckGo", duck_search, 3.0),
            ("360", so_search, 4.5),
            ("Bing", bing_search, 3.5),
        )
        if has_cjk(query)
        else (
            ("DuckDuckGo", duck_search, 3.0),
            ("Bing", bing_search, 4.5),
            ("360", so_search, 3.5),
        )
    )
    failures = []
    for name, provider, seconds in providers:
        try:
            async with asyncio.timeout(seconds):
                data = await provider(query)
        except TimeoutError:
            reason = "请求超时"
        except ToolError as exc:
            reason = str(exc).rstrip("。")
        else:
            if failures:
                data["fallback"] = "；".join(failures)
            return data
        failures.append(f"{name} {reason}")
    raise ToolError("，".join(failures) + "。")


async def mac(*argv):
    if sys.platform != "darwin":
        raise ToolError("此操作仅支持 macOS。")
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        data, _ = await proc.communicate()
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
    if proc.returncode:
        raise ToolError("Mac 未完成操作，请检查应用或音频设备权限。")
    return data.decode().strip()


ALIASES = {
    "访达": "Finder",
    "系统设置": "System Settings",
    "设置": "System Settings",
    "日历": "Calendar",
    "计算器": "Calculator",
    "备忘录": "Notes",
    "邮件": "Mail",
    "音乐": "Music",
    "信息": "Messages",
    "照片": "Photos",
    "终端": "Terminal",
    "地图": "Maps",
    "提醒事项": "Reminders",
    "时钟": "Clock",
    "天气": "Weather",
    "浏览器": "Safari",
    "谷歌浏览器": "Google Chrome",
    "chrome": "Google Chrome",
    "微信": "WeChat",
    "飞书": "Lark",
    "vscode": "Visual Studio Code",
}


def app_path(name):
    name = name.strip().removesuffix(".app").casefold()
    if not re.fullmatch(r"[\w][\w .()+-]{0,79}", name) or ".." in name:
        raise ToolError("请只提供应用名称。")
    targets = [ALIASES.get(name, name).casefold(), name]
    for root in (
        Path("/System/Applications"),
        Path("/System/Applications/Utilities"),
        Path("/Applications"),
        Path("/System/Cryptexes/App/System/Applications"),
        Path.home() / "Applications",
        Path("/System/Library/CoreServices"),
    ):
        for path in root.glob("*.app"):
            if path.stem.casefold() in targets and path.is_dir():
                return path
    raise ToolError("在应用程序目录中没有找到这个应用。")


async def open_app(args):
    path = app_path(args["app"])
    await mac("/usr/bin/open", str(path))
    return {"message": f"已请求打开 {path.stem}。"}


READ_VOLUME = "output volume of (get volume settings)"


async def read_volume():
    current = await mac("/usr/bin/osascript", "-e", READ_VOLUME)
    if not current.isdecimal() or not 0 <= int(current) <= 100:
        raise ToolError("当前设备不支持读取系统音量。")
    return int(current)


async def volume(args):
    level, delta = args.get("level"), args.get("delta")
    if (level is None) == (delta is None):
        raise ToolError("请指定目标音量或调节幅度，二选一。")
    if delta is not None:
        current = await read_volume()
        level = max(0, min(100, current + delta))
    if type(level) is not int or not 0 <= level <= 100:
        raise ToolError("音量必须是零到一百的整数。")
    actual = await mac(
        "/usr/bin/osascript",
        "-e",
        f"set volume output volume {level}",
        "-e",
        READ_VOLUME,
    )
    if not actual.isdecimal() or abs(int(actual) - level) > 1:
        raise ToolError("无法确认音量变化，请检查当前输出设备。")
    return {"message": f"系统音量已调到百分之{int(actual)}。"}


def parameters(required, **props):
    return dict(
        type="object", properties=props, required=required, additionalProperties=False
    )


def builtins():
    query = parameters(
        ["query"],
        query=dict(
            type="string", minLength=1, maxLength=180, description="简短搜索词"
        ),
    )
    yield Tool(
        "weather",
        "天气预报",
        "天气、气温、降雨问题优先使用本工具。查询当前天气和未来七天预报。缺少城市时先询问。",
        parameters(
            ["city"],
            city=dict(
                type="string",
                minLength=1,
                maxLength=60,
                description="只传城市名，如上海，不含日期和天气关键词",
            ),
        ),
        weather,
        "Open-Meteo",
        allow_auto=True,
    )
    yield Tool(
        "news_search",
        "新闻搜索",
        "按主题搜索近期新闻，返回标题、时间和来源。",
        query,
        news,
        "Google News",
        allow_auto=True,
    )
    yield Tool(
        "web_search",
        "网页搜索",
        "联网查询最新信息，返回网页标题和摘要。",
        query,
        search,
        "Brave Search"
        if os.environ.get("BRAVE_SEARCH_API_KEY")
        else "DuckDuckGo / Bing / 360",
        allow_auto=True,
    )
    yield Tool(
        "open_app",
        "打开应用",
        "打开 Mac 已安装的应用，只传应用名称。",
        parameters(
            ["app"],
            app=dict(
                type="string",
                minLength=1,
                maxLength=80,
                description="应用名，如 Safari",
            ),
        ),
        open_app,
        "macOS",
        timeout=6,
        allow_auto=True,
    )
    levels = parameters(
        [],
        level=dict(type="integer", minimum=0, maximum=100, description="目标百分比"),
        delta=dict(
            type="integer", minimum=-100, maximum=100, description="增加或减少的百分点"
        ),
    )
    levels["oneOf"] = [{"required": ["level"]}, {"required": ["delta"]}]
    yield Tool(
        "set_volume",
        "调节音量",
        "调节 Mac 系统输出音量。只传 level 或 delta 之一，使用阿拉伯整数。",
        levels,
        volume,
        "macOS",
        timeout=6,
        allow_auto=True,
    )


async def check_tools():
    """Probe only explicitly listed lookups and read-only Mac operations."""
    queries = {
        "weather": {"city": "上海"},
        "news_search": {"query": "科技"},
        "web_search": {"query": "Python documentation"},
    }

    async def probe(tool):
        label = (
            tool.title
            if tool.name == "web_search" and tool.source != "Brave Search"
            else f"{tool.title} · {tool.source}"
        )
        try:
            async with asyncio.timeout(tool.timeout):
                if tool.name == "open_app":
                    app_path("Safari")
                    label = "应用定位 · Safari"
                elif tool.name == "set_volume":
                    label = "读取系统音量"
                    await read_volume()
                else:
                    data = await tool.run(queries[tool.name])
                    if tool.name == "web_search":
                        label = (
                            f"{tool.title} · {data['source']} · {len(data['items'])} 条"
                        )
                        if data.get("fallback"):
                            label += f"（{data['fallback']}，已切换）"
        except TimeoutError:
            error = "请求超时"
        except ToolError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"检查失败（{type(exc).__name__}）"
        else:
            print(f"通过 · {label}")
            return True
        print(f"失败 · {label} · {error}")
        return False

    print("正在用固定关键词查询天气、新闻和网页，并检查本机应用路径与音量读取。")
    selected = {*queries, "open_app", "set_volume"}
    checks = await asyncio.gather(*(probe(t) for t in builtins() if t.name in selected))
    print(f"自检通过 {sum(checks)}/{len(checks)} 项。未打开应用、修改音量或启动语音。")
    return all(checks)
