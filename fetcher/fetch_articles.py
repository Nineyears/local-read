#!/usr/bin/env python3
"""
Principled Reader — Financial Article Fetcher
==============================================
支持三个数据源：
  1. Apollo Academy  (RSS + HTML fallback)
  2. Visual Capitalist (RSS)
  3. Haver Analytics  (HTML scrape)

用法：
  python3 fetch_articles.py                     # 拉取最近7天
  python3 fetch_articles.py --days 14           # 拉取最近14天
  python3 fetch_articles.py --from 2026-03-01 --to 2026-03-31  # 指定时间范围
  python3 fetch_articles.py --source apollo     # 只拉取 Apollo
  python3 fetch_articles.py --daemon            # 定时循环拉取
"""

import argparse
import json
import os
import re
import sys
import time
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin

import feedparser
import requests
from bs4 import BeautifulSoup

# AI 翻译模块（延迟导入，按需加载）
AI_TRANSLATE_AVAILABLE = False
try:
    from fetcher.ai_translate import process_new_articles as ai_process, load_ai_config
    AI_TRANSLATE_AVAILABLE = True
except ImportError:
    try:
        from ai_translate import process_new_articles as ai_process, load_ai_config
        AI_TRANSLATE_AVAILABLE = True
    except ImportError:
        pass

# ─── Paths ───────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
CONFIG_PATH = SCRIPT_DIR / "config.json"
ARTICLES_JSON = PROJECT_DIR / "data" / "articles.json"
ARTICLES_DIR = PROJECT_DIR / "articles"

# ─── Logging helpers ─────────────────────────────────────
def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}")

def log_ok(msg):   log(msg, "✓")
def log_err(msg):  log(msg, "✗")
def log_warn(msg): log(msg, "⚠")

# ─── Config ──────────────────────────────────────────────
def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)

# ─── Existing articles index ────────────────────────────
def load_articles_index():
    if ARTICLES_JSON.exists():
        with open(ARTICLES_JSON, "r") as f:
            data = json.load(f)
            return data.get("articles", [])
    return []

def save_articles_index(articles):
    ARTICLES_JSON.parent.mkdir(parents=True, exist_ok=True)
    # Sort by date descending
    articles.sort(key=lambda a: a.get("date", ""), reverse=True)
    with open(ARTICLES_JSON, "w") as f:
        json.dump({"articles": articles}, f, indent=2, ensure_ascii=False)
    log_ok(f"更新 articles.json — 共 {len(articles)} 篇文章")

# ─── Utility ─────────────────────────────────────────────
def make_id(title):
    """Generate a URL-safe slug from title."""
    slug = re.sub(r'[^a-z0-9]+', '-', title.lower().strip())
    slug = slug.strip('-')
    if len(slug) > 60:
        slug = slug[:60].rsplit('-', 1)[0]
    return slug or hashlib.md5(title.encode()).hexdigest()[:12]

def get_session(config):
    s = requests.Session()
    s.headers.update({
        "User-Agent": config["fetch"].get("user_agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
        "Accept-Encoding": "gzip, deflate, br",
        "Cache-Control": "no-cache",
        "Sec-Ch-Ua": '"Chromium";v="131", "Not_A Brand";v="24"',
        "Sec-Ch-Ua-Mobile": "?0",
        "Sec-Ch-Ua-Platform": '"macOS"',
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    })
    return s

def parse_date_flexible(date_str):
    """尝试多种格式解析日期字符串"""
    if not date_str:
        return None
    # feedparser's time_struct
    if hasattr(date_str, "tm_year"):
        import calendar
        return datetime(*date_str[:6], tzinfo=timezone.utc)
    
    for fmt in [
        "%a, %d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S %Z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%B %d, %Y",
        "%b %d, %Y",
    ]:
        try:
            dt = datetime.strptime(str(date_str), fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None

def in_date_range(dt, date_from, date_to):
    """检查日期是否在范围内"""
    if dt is None:
        return True  # 没有日期信息时默认包含
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if date_from and dt < date_from:
        return False
    if date_to and dt > date_to:
        return False
    return True

def extract_article_text(html_content):
    """从 HTML 中提取文章正文为 Markdown 格式"""
    soup = BeautifulSoup(html_content, "html.parser")
    
    # 移除 script, style, nav, footer 等无关元素
    for tag in soup.find_all(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    
    # 尝试找到主内容区域
    content = (
        soup.find("article") or
        soup.find("div", class_=re.compile(r"(content|article|post|entry|body)", re.I)) or
        soup.find("main") or
        soup.body
    )
    
    if not content:
        return ""
    
    lines = []
    for el in content.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre"]):
        text = el.get_text(strip=True)
        if not text:
            continue
        
        tag = el.name
        if tag == "h1":
            lines.append(f"\n# {text}\n")
        elif tag == "h2":
            lines.append(f"\n## {text}\n")
        elif tag == "h3":
            lines.append(f"\n### {text}\n")
        elif tag == "h4":
            lines.append(f"\n#### {text}\n")
        elif tag == "blockquote":
            lines.append(f"\n> {text}\n")
        elif tag == "li":
            lines.append(f"- {text}")
        elif tag == "pre":
            lines.append(f"\n```\n{text}\n```\n")
        else:
            lines.append(f"\n{text}\n")
    
    return "\n".join(lines).strip()

def save_article_md(folder, filename, title, author, source, date, content, url=""):
    """保存文章为 Markdown 文件"""
    dir_path = ARTICLES_DIR / folder
    dir_path.mkdir(parents=True, exist_ok=True)
    
    file_path = dir_path / filename
    
    header = f"""# {title}

**Author**: {author}
**Source**: {source}
**Date**: {date}
"""
    if url:
        header += f"**URL**: [{url}]({url})\n"
    
    header += "\n---\n\n"
    
    full_content = header + content
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(full_content)
    
    return str(file_path)


# ═══════════════════════════════════════════════════════════
#  SOURCE: Apollo Academy (RSS)
# ═══════════════════════════════════════════════════════════
def fetch_apollo(config, session, date_from, date_to, max_articles):
    src = config["sources"]["apollo"]
    if not src.get("enabled"):
        log_warn("Apollo Academy 已禁用，跳过")
        return []
    
    log(f"📊 正在拉取 Apollo Academy...")
    articles = []
    
    # 尝试 RSS feed
    try:
        feed = feedparser.parse(src["url"])
        entries = feed.entries
        log(f"  RSS 获取到 {len(entries)} 条")
    except Exception as e:
        log_warn(f"  RSS 失败: {e}, 尝试 HTML 抓取...")
        entries = []
    
    # 如果 RSS 没有数据或失败，fallback 到 HTML scrape
    if not entries:
        try:
            resp = session.get(src.get("list_url", src["url"]), timeout=30)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            
            # Apollo Academy Daily Spark 文章列表
            article_links = soup.find_all("a", href=re.compile(r"/the-daily-spark/|/apollo-academy/"))
            for link in article_links[:max_articles]:
                href = urljoin(src.get("list_url", src["url"]), link.get("href", ""))
                title = link.get_text(strip=True)
                if title and len(title) > 10:
                    entries.append({
                        "_type": "html",
                        "title": title,
                        "link": href,
                    })
            log(f"  HTML 抓取到 {len(entries)} 条链接")
        except Exception as e:
            log_err(f"  Apollo HTML 抓取失败: {e}")
            return []
    
    count = 0
    for entry in entries:
        if count >= max_articles:
            break
        
        # RSS entry
        if hasattr(entry, "title"):
            title = entry.title
            link = entry.get("link", "")
            published = entry.get("published_parsed") or entry.get("updated_parsed")
            dt = parse_date_flexible(published)
            summary = entry.get("summary", "")
        elif isinstance(entry, dict) and entry.get("_type") == "html":
            title = entry["title"]
            link = entry["link"]
            dt = None
            summary = ""
        else:
            continue
        
        if not in_date_range(dt, date_from, date_to):
            continue
        
        date_str = dt.strftime("%Y-%m") if dt else datetime.now().strftime("%Y-%m")
        date_full = dt.strftime("%Y-%m-%d") if dt else datetime.now().strftime("%Y-%m-%d")
        
        # 抓取文章全文
        content = ""
        try:
            time.sleep(1)  # 礼貌延迟
            resp = session.get(link, timeout=30, headers={
                "Referer": "https://www.apolloacademy.com/",
            })
            resp.raise_for_status()
            content = extract_article_text(resp.text)
        except Exception as e:
            log_warn(f"  无法获取全文 [{title[:40]}]: {e}")
            # 用 summary 作为 fallback
            if summary:
                soup = BeautifulSoup(summary, "html.parser")
                content = soup.get_text(strip=True)
        
        if not content or len(content) < 50:
            log_warn(f"  跳过空内容 [{title[:40]}]")
            continue
        
        article_id = make_id(title)
        folder = date_str
        filename = f"{article_id}-en.md"
        
        save_article_md(folder, filename, title, "Apollo Academy / Torsten Slok", 
                       "Apollo Academy", date_full, content, link)
        
        articles.append({
            "id": article_id,
            "title_en": title,
            "title_zh": title,  # 暂不翻译
            "author": "Torsten Slok",
            "source": "Apollo Academy",
            "source_key": "apollo",
            "date": date_full,
            "tags": ["economics", "macro", "daily-spark"],
            "folder": folder,
            "files": {"en": filename},
            "summary_en": content[:200].replace("\n", " ") + "...",
            "summary_zh": "",
            "url": link,
            "icon": src.get("icon", "📊"),
            "color": src.get("color", "#2563eb"),
        })
        count += 1
        log_ok(f"  [{count}] {title[:60]}")
    
    log_ok(f"Apollo Academy 完成，获取 {len(articles)} 篇")
    return articles


# ═══════════════════════════════════════════════════════════
#  SOURCE: Visual Capitalist (RSS)
# ═══════════════════════════════════════════════════════════
def fetch_visualcapitalist(config, session, date_from, date_to, max_articles):
    src = config["sources"]["visualcapitalist"]
    if not src.get("enabled"):
        log_warn("Visual Capitalist 已禁用，跳过")
        return []
    
    log(f"📈 正在拉取 Visual Capitalist...")
    articles = []
    
    try:
        feed = feedparser.parse(src["url"])
        entries = feed.entries
        log(f"  RSS 获取到 {len(entries)} 条")
    except Exception as e:
        log_err(f"  RSS 失败: {e}")
        return []
    
    count = 0
    for entry in entries:
        if count >= max_articles:
            break
        
        title = entry.get("title", "")
        link = entry.get("link", "")
        published = entry.get("published_parsed") or entry.get("updated_parsed")
        dt = parse_date_flexible(published)
        
        if not in_date_range(dt, date_from, date_to):
            continue
        
        date_str = dt.strftime("%Y-%m") if dt else datetime.now().strftime("%Y-%m")
        date_full = dt.strftime("%Y-%m-%d") if dt else datetime.now().strftime("%Y-%m-%d")
        
        # 从 RSS 的 content:encoded 或 summary 提取
        raw_content = ""
        if entry.get("content"):
            raw_content = entry.content[0].get("value", "")
        elif entry.get("summary"):
            raw_content = entry.summary
        
        # Visual Capitalist RSS content:encoded 通常已包含完整文章（1万-8万字符）
        # 网站有 Cloudflare 防护，直接用 RSS 内容更稳定
        content = raw_content
        if raw_content and len(raw_content) > 500:
            # RSS 内容够丰富，直接用，不抓网页
            pass
        else:
            # RSS 内容太短，尝试抓全文
            try:
                time.sleep(1.5)
                resp = session.get(link, timeout=30, headers={
                    "Referer": "https://www.visualcapitalist.com/",
                })
                resp.raise_for_status()
                full_content = extract_article_text(resp.text)
                if len(full_content) > len(raw_content):
                    content = full_content
            except requests.exceptions.HTTPError as e:
                if e.response is not None and e.response.status_code == 403:
                    log_warn(f"  全文被 Cloudflare 拦截，使用 RSS 内容 [{title[:40]}]")
                else:
                    log_warn(f"  无法获取全文 [{title[:40]}]: {e}")
            except Exception as e:
                log_warn(f"  无法获取全文 [{title[:40]}]: {e}")
        
        # 清理 HTML tags from RSS content
        if "<" in content:
            soup = BeautifulSoup(content, "html.parser")
            content = soup.get_text(separator="\n\n", strip=True)
        
        if not content or len(content) < 50:
            log_warn(f"  跳过空内容 [{title[:40]}]")
            continue
        
        # 提取标签（从 RSS category 或 title）
        tags = ["visual-data", "infographic"]
        if hasattr(entry, "tags"):
            tags.extend([t.get("term", "").lower() for t in entry.tags if t.get("term")])
        tags = list(set(tags))[:6]
        
        # 提取作者
        author = "Visual Capitalist"
        if hasattr(entry, "author"):
            author = entry.author or "Visual Capitalist"
        
        article_id = make_id(title)
        folder = date_str
        filename = f"{article_id}-en.md"
        
        save_article_md(folder, filename, title, author, 
                       "Visual Capitalist", date_full, content, link)
        
        articles.append({
            "id": article_id,
            "title_en": title,
            "title_zh": title,
            "author": author,
            "source": "Visual Capitalist",
            "source_key": "visualcapitalist",
            "date": date_full,
            "tags": tags,
            "folder": folder,
            "files": {"en": filename},
            "summary_en": content[:200].replace("\n", " ") + "...",
            "summary_zh": "",
            "url": link,
            "icon": src.get("icon", "📈"),
            "color": src.get("color", "#059669"),
        })
        count += 1
        log_ok(f"  [{count}] {title[:60]}")
    
    log_ok(f"Visual Capitalist 完成，获取 {len(articles)} 篇")
    return articles


# ═══════════════════════════════════════════════════════════
#  SOURCE: Haver Analytics (HTML Scrape)
# ═══════════════════════════════════════════════════════════
def fetch_haver(config, session, date_from, date_to, max_articles):
    src = config["sources"]["haver"]
    if not src.get("enabled"):
        log_warn("Haver Analytics 已禁用，跳过")
        return []
    
    log(f"🌍 正在拉取 Haver Analytics...")
    articles = []
    
    # 尝试 RSS feed 先
    rss_entries = []
    try:
        feed = feedparser.parse("https://www.haver.com/feed/")
        if feed.entries:
            rss_entries = feed.entries
            log(f"  RSS 获取到 {len(rss_entries)} 条")
    except:
        pass
    
    # HTML scrape 多个页面
    scrape_entries = []
    urls = src.get("urls", {})
    for section_name, url in urls.items():
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            
            # 找文章链接 — Haver 通常是带日期的文章列表
            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                text = a_tag.get_text(strip=True)
                
                # 过滤：需要是文章链接（通常包含 /articles/ 或日期模式）
                if not text or len(text) < 10:
                    continue
                if any(skip in href.lower() for skip in ["#", "javascript:", "mailto:", ".pdf"]):
                    continue
                
                full_url = urljoin(url, href)
                
                # 只要看起来像文章的链接
                if any(p in full_url for p in ["/articles/", "/economy-in-brief/", "/viewpoints/", "/research/"]):
                    scrape_entries.append({
                        "title": text,
                        "link": full_url,
                        "section": section_name,
                    })
            
            log(f"  [{section_name}] 找到 {len([e for e in scrape_entries if e['section'] == section_name])} 条链接")
        except Exception as e:
            log_warn(f"  [{section_name}] 抓取失败: {e}")
    
    # 合并 RSS + scrape 结果，去重
    all_entries = []
    seen_urls = set()
    
    for entry in rss_entries:
        link = entry.get("link", "")
        if link and link not in seen_urls:
            seen_urls.add(link)
            published = entry.get("published_parsed") or entry.get("updated_parsed")
            all_entries.append({
                "title": entry.get("title", ""),
                "link": link,
                "dt": parse_date_flexible(published),
                "summary": entry.get("summary", ""),
                "from_rss": True,
            })
    
    for entry in scrape_entries:
        if entry["link"] not in seen_urls:
            seen_urls.add(entry["link"])
            all_entries.append({
                "title": entry["title"],
                "link": entry["link"],
                "dt": None,
                "summary": "",
                "from_rss": False,
            })
    
    log(f"  合并去重后共 {len(all_entries)} 条")
    
    count = 0
    for entry in all_entries:
        if count >= max_articles:
            break
        
        title = entry["title"]
        link = entry["link"]
        dt = entry.get("dt")
        
        if not in_date_range(dt, date_from, date_to):
            continue
        
        # 抓取全文
        content = ""
        try:
            resp = session.get(link, timeout=30)
            resp.raise_for_status()
            
            page_soup = BeautifulSoup(resp.text, "html.parser")
            
            # 尝试从页面提取日期（如果 RSS 没给）
            if dt is None:
                date_meta = page_soup.find("meta", {"property": "article:published_time"})
                if date_meta:
                    dt = parse_date_flexible(date_meta.get("content", ""))
                else:
                    # 从 URL 或页面文本提取日期
                    date_match = re.search(r'(\d{4}-\d{2}-\d{2})', resp.text[:5000])
                    if date_match:
                        dt = parse_date_flexible(date_match.group(1))
            
            if not in_date_range(dt, date_from, date_to):
                continue
            
            content = extract_article_text(resp.text)
            
            # 尝试获取更好的标题
            h1 = page_soup.find("h1")
            if h1 and len(h1.get_text(strip=True)) > len(title):
                title = h1.get_text(strip=True)
            
        except Exception as e:
            log_warn(f"  无法获取 [{title[:40]}]: {e}")
            continue
        
        if not content or len(content) < 100:
            continue
        
        # 提取作者
        author = "Haver Analytics"
        
        date_str = dt.strftime("%Y-%m") if dt else datetime.now().strftime("%Y-%m")
        date_full = dt.strftime("%Y-%m-%d") if dt else datetime.now().strftime("%Y-%m-%d")
        
        article_id = make_id(title)
        folder = date_str
        filename = f"{article_id}-en.md"
        
        save_article_md(folder, filename, title, author,
                       "Haver Analytics", date_full, content, link)
        
        articles.append({
            "id": article_id,
            "title_en": title,
            "title_zh": title,
            "author": author,
            "source": "Haver Analytics",
            "source_key": "haver",
            "date": date_full,
            "tags": ["economics", "global-macro", "commentary"],
            "folder": folder,
            "files": {"en": filename},
            "summary_en": content[:200].replace("\n", " ") + "...",
            "summary_zh": "",
            "url": link,
            "icon": src.get("icon", "🌍"),
            "color": src.get("color", "#7c3aed"),
        })
        count += 1
        log_ok(f"  [{count}] {title[:60]}")
    
    log_ok(f"Haver Analytics 完成，获取 {len(articles)} 篇")
    return articles


# ═══════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════
FETCHERS = {
    "apollo": fetch_apollo,
    "visualcapitalist": fetch_visualcapitalist,
    "haver": fetch_haver,
}

def run_fetch(sources=None, days=None, date_from_str=None, date_to_str=None):
    """执行一次抓取"""
    config = load_config()
    session = get_session(config)
    max_articles = config["fetch"].get("max_articles_per_source", 20)
    
    # 计算日期范围
    now = datetime.now(timezone.utc)
    
    if date_from_str:
        date_from = parse_date_flexible(date_from_str)
    elif days:
        date_from = now - timedelta(days=days)
    else:
        default_days = config["fetch"].get("default_days", 7)
        date_from = now - timedelta(days=default_days)
    
    if date_to_str:
        date_to = parse_date_flexible(date_to_str)
    else:
        date_to = now + timedelta(days=1)  # 包含今天
    
    # Ensure timezone
    if date_from and date_from.tzinfo is None:
        date_from = date_from.replace(tzinfo=timezone.utc)
    if date_to and date_to.tzinfo is None:
        date_to = date_to.replace(tzinfo=timezone.utc)
    
    log(f"═══ 拉取时间范围: {date_from.strftime('%Y-%m-%d')} → {date_to.strftime('%Y-%m-%d')} ═══")
    
    # 确定要拉取的数据源
    if sources:
        active_sources = [s.strip().lower() for s in sources.split(",")]
    else:
        active_sources = [
            key for key, src in config["sources"].items()
            if src.get("enabled", True)
        ]
    
    log(f"活跃数据源: {', '.join(active_sources)}")
    
    # 加载已有文章（用于去重）
    existing = load_articles_index()
    existing_ids = {a["id"] for a in existing}
    existing_urls = {a.get("url", "") for a in existing if a.get("url")}
    
    new_articles = []
    
    for source_key in active_sources:
        if source_key not in FETCHERS:
            log_warn(f"未知数据源: {source_key}")
            continue
        
        try:
            fetched = FETCHERS[source_key](config, session, date_from, date_to, max_articles)
            
            # 去重
            for article in fetched:
                if article["id"] in existing_ids:
                    log_warn(f"  跳过已存在: {article['id']}")
                    continue
                if article.get("url") and article["url"] in existing_urls:
                    log_warn(f"  跳过重复URL: {article['url'][:60]}")
                    continue
                new_articles.append(article)
                existing_ids.add(article["id"])
                existing_urls.add(article.get("url", ""))
        except Exception as e:
            log_err(f"拉取 {source_key} 出错: {e}")
            import traceback
            traceback.print_exc()
    
    # 合并并保存
    if new_articles:
        all_articles = existing + new_articles
        save_articles_index(all_articles)
        log_ok(f"═══ 本次新增 {len(new_articles)} 篇，总计 {len(all_articles)} 篇 ═══")

        # AI 翻译 & 解读（如果启用）
        if AI_TRANSLATE_AVAILABLE:
            ai_cfg = load_ai_config()
            if ai_cfg.get("enabled", False):
                config_with_ai = dict(config)
                config_with_ai["ai"] = ai_cfg
                log("🤖 启动 AI 翻译 & 解读...")
                try:
                    ai_count = ai_process(new_articles, config_with_ai)
                    if ai_count > 0:
                        save_articles_index(all_articles)  # AI 处理后重新保存
                        log_ok(f"AI 处理完成，成功 {ai_count} 项")
                except Exception as e:
                    log_err(f"AI 处理出错: {e}")
            else:
                log("💡 AI 翻译未启用 — 如需启用，修改 config.json 的 ai.enabled=true")
    else:
        log(f"═══ 没有新文章 ═══")
    
    return new_articles


def run_daemon(interval_hours):
    """定时循环拉取"""
    log(f"🔄 守护模式启动，每 {interval_hours} 小时拉取一次")
    log(f"   按 Ctrl+C 停止")
    
    while True:
        try:
            run_fetch()
        except Exception as e:
            log_err(f"拉取失败: {e}")
        
        next_run = datetime.now() + timedelta(hours=interval_hours)
        log(f"⏰ 下次拉取: {next_run.strftime('%Y-%m-%d %H:%M:%S')}")
        time.sleep(interval_hours * 3600)


# ═══════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Principled Reader — 金融文章抓取器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python3 fetch_articles.py                     拉取最近7天所有数据源
  python3 fetch_articles.py --days 14           拉取最近14天
  python3 fetch_articles.py --source apollo     只拉取 Apollo Academy
  python3 fetch_articles.py --source apollo,haver  拉取指定数据源
  python3 fetch_articles.py --from 2026-03-01 --to 2026-03-31
  python3 fetch_articles.py --daemon            定时循环拉取
  python3 fetch_articles.py --list-sources      列出所有数据源
        """
    )
    
    parser.add_argument("--days", type=int, help="拉取最近N天的文章")
    parser.add_argument("--from", dest="date_from", help="起始日期 (YYYY-MM-DD)")
    parser.add_argument("--to", dest="date_to", help="截止日期 (YYYY-MM-DD)")
    parser.add_argument("--source", "-s", help="数据源 (逗号分隔: apollo,visualcapitalist,haver)")
    parser.add_argument("--daemon", "-d", action="store_true", help="守护模式: 定时循环拉取")
    parser.add_argument("--interval", type=float, default=None, help="守护模式间隔（小时）")
    parser.add_argument("--list-sources", action="store_true", help="列出所有数据源")
    parser.add_argument("--max", type=int, default=None, help="每个数据源最多拉取N篇")
    parser.add_argument("--translate", "-t", action="store_true", 
                        help="对已有文章运行 AI 翻译 & 解读（不拉取新文章）")
    parser.add_argument("--translate-limit", type=int, default=None,
                        help="翻译模式下最多处理N篇")
    parser.add_argument("--translate-mode", choices=["all", "zh", "analysis"], default="all",
                        help="翻译模式: all/zh/analysis")
    
    args = parser.parse_args()
    
    if args.list_sources:
        config = load_config()
        print("\n可用数据源:")
        print("─" * 50)
        for key, src in config["sources"].items():
            status = "✓ 启用" if src.get("enabled") else "✗ 禁用"
            print(f"  {src.get('icon', '')} {key:20s} {src['name']:25s} [{status}]")
            print(f"     {src.get('description', '')}")
        print()
        return
    
    # Override max articles if specified
    if args.max:
        config = load_config()
        config["fetch"]["max_articles_per_source"] = args.max
        with open(CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║    Principled Reader — Financial Article Fetcher  ║")
    print("╚══════════════════════════════════════════════════╝")
    print()
    
    if args.translate:
        # 翻译模式：对已有文章补翻译
        if not AI_TRANSLATE_AVAILABLE:
            print("❌ AI 翻译模块不可用，请检查 ai_translate.py")
            sys.exit(1)
        from ai_translate import run_batch
        run_batch(mode=args.translate_mode, limit=args.translate_limit)
        return

    if args.daemon:
        config = load_config()
        interval = args.interval or config["schedule"].get("interval_hours", 6)
        run_daemon(interval)
    else:
        new_articles = run_fetch(
            sources=args.source,
            days=args.days,
            date_from_str=args.date_from,
            date_to_str=args.date_to,
        )
        
        if new_articles:
            print(f"\n新增文章列表:")
            print("─" * 60)
            for a in new_articles:
                print(f"  {a.get('icon', '')} [{a['source']}] {a['title_en'][:50]}")
                print(f"     📅 {a['date']}  🔗 {a.get('url', 'N/A')[:50]}")
            print()


if __name__ == "__main__":
    main()
