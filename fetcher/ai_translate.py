#!/usr/bin/env python3
"""
AI Translate & Analysis Generator
==================================
为 Principled Reader 文章生成：
  1. 中文翻译 (zh)
  2. 深度解读 (analysis)

支持多个 LLM 后端（通过 litellm 或直接 openai SDK）。
可独立运行，也可被 fetch_articles.py 调用。

用法：
  python3 ai_translate.py                        # 处理所有缺翻译的文章
  python3 ai_translate.py --id <article-id>      # 处理指定文章
  python3 ai_translate.py --limit 3              # 最多处理 3 篇
  python3 ai_translate.py --mode zh              # 只生成翻译
  python3 ai_translate.py --mode analysis        # 只生成解读
  python3 ai_translate.py --dry-run              # 预览哪些文章需处理
"""

import argparse
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
CONFIG_PATH = SCRIPT_DIR / "config.json"
AI_CONFIG_PATH = SCRIPT_DIR / "ai_config.json"
ARTICLES_JSON = PROJECT_DIR / "data" / "articles.json"
ARTICLES_DIR = PROJECT_DIR / "articles"

# ─── Logging ─────────────────────────────────────────────
def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}")

def log_ok(msg):   log(msg, "✓")
def log_err(msg):  log(msg, "✗")
def log_warn(msg): log(msg, "⚠")


# ─── Config ──────────────────────────────────────────────
def load_config():
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
    # 合并 AI 配置（从独立文件加载）
    config["ai"] = load_ai_config()
    return config


def load_ai_config():
    """
    从独立的 ai_config.json 加载 AI 配置。
    该文件不提交 git（已在 .gitignore 中排除）。
    如果文件不存在，返回 disabled 配置。
    """
    if AI_CONFIG_PATH.exists():
        with open(AI_CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        return cfg
    else:
        log_warn(f"AI 配置文件不存在: {AI_CONFIG_PATH}")
        log_warn(f"请复制 ai_config.example.json → ai_config.json 并填入 API Key")
        return {"enabled": False}


def load_articles_index():
    if ARTICLES_JSON.exists():
        with open(ARTICLES_JSON, "r") as f:
            data = json.load(f)
            return data.get("articles", [])
    return []


_save_lock = threading.Lock()

def save_articles_index(articles):
    with _save_lock:
        ARTICLES_JSON.parent.mkdir(parents=True, exist_ok=True)
        articles.sort(key=lambda a: a.get("date", ""), reverse=True)
        with open(ARTICLES_JSON, "w") as f:
            json.dump({"articles": articles}, f, indent=2, ensure_ascii=False)


# ─── Progress Bar ────────────────────────────────────────
class ProgressBar:
    """终端实时进度条"""

    def __init__(self, total, width=40):
        self.total = total
        self.width = width
        self.done = 0
        self.failed = 0
        self.lock = threading.Lock()
        self._start = time.time()

    def update(self, success=True, label=""):
        with self.lock:
            if success:
                self.done += 1
            else:
                self.failed += 1
            self._render(label)

    def _render(self, label=""):
        completed = self.done + self.failed
        pct = completed / self.total if self.total else 1
        filled = int(self.width * pct)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = time.time() - self._start
        eta = (elapsed / completed * (self.total - completed)) if completed else 0
        status = f"\r  [{bar}] {completed}/{self.total}  ✓{self.done} ✗{self.failed}  ⏱{elapsed:.0f}s  ETA {eta:.0f}s"
        if label:
            status += f"  {label[:40]}"
        # 清行尾残留
        print(f"{status: <120}", end="", flush=True)

    def finish(self):
        elapsed = time.time() - self._start
        print()  # 换行
        log_ok(f"全部完成！✓{self.done} ✗{self.failed} / {self.total} 篇  耗时 {elapsed:.1f}s")


# ═══════════════════════════════════════════════════════════
#  LLM CLIENT
# ═══════════════════════════════════════════════════════════

class LLMClient:
    """统一的 LLM 调用接口，基于 OpenAI SDK（兼容任何 OpenAI 格式的代理）"""

    DEFAULT_BASE_URL = "http://v2.open.venus.oa.com/llmproxy"
    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(self, config):
        ai_cfg = config.get("ai", {})
        self.model = ai_cfg.get("model", self.DEFAULT_MODEL)
        self.api_key = (
            ai_cfg.get("api_key")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("AI_API_KEY")
        )
        self.base_url = ai_cfg.get("base_url") or self.DEFAULT_BASE_URL
        self.temperature = ai_cfg.get("temperature", 0.3)
        self.max_tokens = ai_cfg.get("max_tokens", 4096)
        self.retry_count = ai_cfg.get("retry_count", 2)
        self.retry_delay = ai_cfg.get("retry_delay", 3)

        if not self.api_key:
            raise ValueError(
                "未配置 AI API Key！\n"
                "请编辑 fetcher/ai_config.json 填入 api_key，\n"
                "或设置环境变量 OPENAI_API_KEY"
            )

        # 初始化 OpenAI 客户端
        from openai import OpenAI
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        log(f"LLM 已就绪 — 模型: {self.model} @ {self.base_url}")

    def chat(self, system_prompt, user_prompt):
        """发送 chat 请求，带重试"""
        for attempt in range(1, self.retry_count + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                content = resp.choices[0].message.content
                if content is None:
                    # 模型可能因内容审查拒绝返回
                    refusal = getattr(resp.choices[0].message, "refusal", None)
                    raise ValueError(f"模型返回空内容 (refusal={refusal})")
                return content.strip()
            except Exception as e:
                log_warn(f"  LLM 调用失败 (尝试 {attempt}/{self.retry_count}): {e}")
                if attempt < self.retry_count:
                    time.sleep(self.retry_delay)
        raise RuntimeError(f"LLM 调用失败，已重试 {self.retry_count} 次")


# ═══════════════════════════════════════════════════════════
#  PROMPTS
# ═══════════════════════════════════════════════════════════

TRANSLATE_SYSTEM = """你是一位专业的财经文章翻译专家。你的任务是将英文财经文章翻译成高质量的中文。

翻译要求：
1. 保持专业性：金融、经济术语使用标准中文译法，必要时在括号内保留英文原文
2. 流畅自然：译文应符合中文阅读习惯，不是逐字翻译
3. 保持格式：保留 Markdown 格式（标题、列表、引用、加粗等）
4. 数据准确：所有数字、日期、百分比必须完全准确
5. 保持原文的语气和论证风格
6. 不要添加原文中没有的内容
7. 不要省略任何段落或数据点

输出格式（纯 Markdown）：
# [中文标题]

**作者：** [作者名中文/音译]
**来源：** [来源名]
**日期：** [日期]

---

[翻译正文]
"""

TRANSLATE_USER = """请将以下英文财经文章翻译成中文：

---
{content}
---

请直接输出翻译后的 Markdown 内容，不要添加任何额外说明。"""


ANALYSIS_SYSTEM = """你是"小小多"，一位资深的宏观经济与金融市场分析师。你的任务是为财经文章撰写深度解读。

解读风格：
1. 轻松但专业 — 不是学术论文，而是给聪明的投资者写的分析
2. 有观点有判断 — 不做骑墙派，给出你的看法
3. 中英混合 — 关键术语用英文（如 Fed、CPI、yield curve）
4. 关注投资含义 — 这意味着什么？对市场有什么影响？
5. 提供背景 — 补充读者可能不了解的背景知识
6. 发现盲点 — 指出原文可能遗漏或回避的问题

输出格式（纯 Markdown）：
# 深度解读：[文章主题的中文概括]

**解读作者：** 小小多
**解读日期：** [今天日期]
**原文：** [作者] —《[原文标题]》

---

## 一、文章核心论点
[2-3段概括核心观点]

## 二、关键数据与论证解构
[分析文中的核心数据、图表含义、论证逻辑]

## 三、市场影响与投资含义
[这篇文章对投资者意味着什么？哪些资产类别受影响？]

## 四、被忽略的维度
[原文没有cover到但很重要的角度]

## 五、小小多的判断
[你自己的看法和结论，1-2段]
"""

ANALYSIS_USER = """请为以下财经文章撰写深度解读。今天日期是 {date}。

---
{content}
---

请直接输出解读的 Markdown 内容，不要添加任何额外说明。"""


TITLE_TRANSLATE_SYSTEM = "你是翻译助手。将英文标题翻译成简洁的中文，保持专业性。只输出翻译结果，不要任何额外说明。"

SUMMARY_TRANSLATE_SYSTEM = "你是翻译助手。将英文摘要翻译成简洁的中文（不超过150字），保持专业性。只输出翻译结果。"


# ═══════════════════════════════════════════════════════════
#  CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════

def read_article_content(article):
    """读取文章英文原文"""
    en_file = article.get("files", {}).get("en")
    if not en_file:
        return None
    filepath = ARTICLES_DIR / article["folder"] / en_file
    if not filepath.exists():
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def save_translation(article, content):
    """保存中文翻译文件，更新 article 索引"""
    folder_path = ARTICLES_DIR / article["folder"]
    folder_path.mkdir(parents=True, exist_ok=True)

    filename = f"{article['id']}-zh.md"
    filepath = folder_path / filename

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    article["files"]["zh"] = filename
    return str(filepath)


def save_analysis(article, content):
    """保存深度解读文件，更新 article 索引"""
    folder_path = ARTICLES_DIR / article["folder"]
    folder_path.mkdir(parents=True, exist_ok=True)

    filename = f"{article['id']}-analysis.md"
    filepath = folder_path / filename

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    article["files"]["analysis"] = filename
    return str(filepath)


def generate_translation(llm, article, en_content):
    """生成中文翻译"""
    log(f"  🌐 翻译中: {article['title_en'][:50]}...")

    result = llm.chat(
        TRANSLATE_SYSTEM,
        TRANSLATE_USER.format(content=en_content)
    )

    filepath = save_translation(article, result)
    log_ok(f"  翻译完成 → {Path(filepath).name}")
    return result


def generate_analysis(llm, article, en_content):
    """生成深度解读"""
    log(f"  🔍 解读中: {article['title_en'][:50]}...")

    today = datetime.now().strftime("%Y年%m月%d日")
    result = llm.chat(
        ANALYSIS_SYSTEM,
        ANALYSIS_USER.format(content=en_content, date=today)
    )

    filepath = save_analysis(article, result)
    log_ok(f"  解读完成 → {Path(filepath).name}")
    return result


def translate_title_and_summary(llm, article):
    """翻译标题和摘要（轻量级）"""
    changes = False

    # 翻译标题（如果 title_zh 仍然等于英文标题）
    if article.get("title_zh") == article.get("title_en") and article.get("title_en"):
        try:
            zh_title = llm.chat(
                TITLE_TRANSLATE_SYSTEM,
                article["title_en"]
            )
            # 清理可能的引号包裹
            zh_title = zh_title.strip('"\'""「」')
            article["title_zh"] = zh_title
            changes = True
        except Exception as e:
            log_warn(f"  标题翻译失败: {e}")

    # 翻译摘要
    if not article.get("summary_zh") and article.get("summary_en"):
        try:
            zh_summary = llm.chat(
                SUMMARY_TRANSLATE_SYSTEM,
                article["summary_en"]
            )
            article["summary_zh"] = zh_summary.strip()
            changes = True
        except Exception as e:
            log_warn(f"  摘要翻译失败: {e}")

    return changes


def process_article(llm, article, mode="all", delay=1.0):
    """处理单篇文章：翻译 + 解读"""
    article_id = article["id"]
    files = article.get("files", {})

    needs_zh = mode in ("all", "zh") and "zh" not in files
    needs_analysis = mode in ("all", "analysis") and "analysis" not in files

    if not needs_zh and not needs_analysis:
        return False  # 无需处理

    # 读取英文原文
    en_content = read_article_content(article)
    if not en_content:
        log_warn(f"  跳过 [{article_id}]: 无法读取英文原文")
        return False

    processed = False

    # 生成翻译
    if needs_zh:
        try:
            generate_translation(llm, article, en_content)
            processed = True
            if delay > 0:
                time.sleep(delay)  # API 限速保护
        except Exception as e:
            log_err(f"  翻译失败 [{article_id}]: {e}")

    # 生成解读
    if needs_analysis:
        try:
            generate_analysis(llm, article, en_content)
            processed = True
            if delay > 0:
                time.sleep(delay)
        except Exception as e:
            log_err(f"  解读失败 [{article_id}]: {e}")

    # 翻译标题和摘要
    if processed:
        try:
            translate_title_and_summary(llm, article)
        except Exception as e:
            log_warn(f"  标题/摘要翻译失败: {e}")

    return processed


# ═══════════════════════════════════════════════════════════
#  BATCH PROCESSING
# ═══════════════════════════════════════════════════════════

def find_articles_needing_processing(articles, mode="all"):
    """找出需要处理的文章列表"""
    needs = []
    for article in articles:
        files = article.get("files", {})
        needs_zh = mode in ("all", "zh") and "zh" not in files
        needs_analysis = mode in ("all", "analysis") and "analysis" not in files
        if needs_zh or needs_analysis:
            missing = []
            if needs_zh:
                missing.append("翻译")
            if needs_analysis:
                missing.append("解读")
            needs.append((article, missing))
    return needs


def _process_one(llm, article, mode, all_articles, progress):
    """线程池中处理单篇文章的 worker"""
    article_id = article["id"]
    short_title = article.get("title_en", article_id)[:35]
    try:
        processed = process_article(llm, article, mode, delay=0)
        if processed:
            save_articles_index(all_articles)
            progress.update(success=True, label=short_title)
        else:
            progress.update(success=False, label=f"SKIP {short_title}")
    except Exception as e:
        log_err(f"  处理失败 [{article_id}]: {e}")
        progress.update(success=False, label=f"FAIL {short_title}")


def run_batch(article_id=None, mode="all", limit=None, dry_run=False, delay=1.0, workers=4):
    """批量并发处理文章"""
    config = load_config()
    articles = load_articles_index()

    if not articles:
        log_warn("没有文章可处理")
        return

    # 筛选指定文章
    if article_id:
        articles = [a for a in articles if a["id"] == article_id]
        if not articles:
            log_err(f"找不到文章: {article_id}")
            return

    # 找出需要处理的
    needs = find_articles_needing_processing(articles, mode)

    if limit:
        needs = needs[:limit]

    if not needs:
        log_ok("所有文章已处理完毕，无需操作 🎉")
        return

    # Dry run
    if dry_run:
        log(f"📋 需要处理 {len(needs)} 篇文章：")
        for article, missing in needs:
            log(f"  • [{article['source']}] {article['title_en'][:55]}")
            log(f"    缺少: {', '.join(missing)}")
        return

    # 初始化 LLM
    try:
        llm = LLMClient(config)
    except ValueError as e:
        log_err(str(e))
        sys.exit(1)

    # 全量 articles 列表（因为要更新索引）
    all_articles = load_articles_index()
    articles_by_id = {a["id"]: a for a in all_articles}

    total = len(needs)
    actual_workers = min(workers, total)
    log(f"═══ 开始处理 {total} 篇文章 (模式: {mode}, 并发: {actual_workers}) ═══")
    print()

    progress = ProgressBar(total)

    with ThreadPoolExecutor(max_workers=actual_workers) as pool:
        futures = []
        for article, missing in needs:
            target = articles_by_id.get(article["id"], article)
            fut = pool.submit(_process_one, llm, target, mode, all_articles, progress)
            futures.append(fut)

        # 等待全部完成
        for fut in as_completed(futures):
            try:
                fut.result()  # 触发异常（如果有的话）
            except Exception as e:
                log_err(f"  线程异常: {e}")

    progress.finish()

    # 最终保存一次确保完整
    save_articles_index(all_articles)


# ═══════════════════════════════════════════════════════════
#  PUBLIC API (for fetch_articles.py to call)
# ═══════════════════════════════════════════════════════════

def process_new_articles(articles, config):
    """
    供 fetch_articles.py 调用：对新拉取的文章生成翻译和解读。
    
    参数：
        articles: list[dict] — 新拉取的文章列表（会被原地修改）
        config: dict — 完整配置
    返回：
        int — 成功处理的文章数
    """
    ai_cfg = config.get("ai", {})
    if not ai_cfg.get("enabled", False):
        log("AI 翻译已禁用 (ai.enabled = false)")
        return 0

    auto_modes = ai_cfg.get("auto_process", ["zh", "analysis"])
    if not auto_modes:
        return 0

    try:
        llm = LLMClient(config)
    except ValueError as e:
        log_warn(f"AI 初始化失败，跳过翻译: {e}")
        return 0

    workers = ai_cfg.get("workers", 10)
    total_tasks = len(articles) * len(auto_modes)
    success = 0
    lock = threading.Lock()

    def _do(article, m):
        nonlocal success
        try:
            process_article(llm, article, mode=m, delay=0)
            with lock:
                success += 1
        except Exception as e:
            log_err(f"  AI 处理失败 [{article['id']}]: {e}")

    log(f"🤖 并发处理 {len(articles)} 篇文章 × {len(auto_modes)} 模式 (workers={workers})")
    progress = ProgressBar(total_tasks)

    with ThreadPoolExecutor(max_workers=min(workers, total_tasks)) as pool:
        futures = []
        for article in articles:
            for m in auto_modes:
                fut = pool.submit(_do, article, m)
                futures.append(fut)
        for fut in as_completed(futures):
            try:
                fut.result()
                progress.update(success=True)
            except Exception:
                progress.update(success=False)

    progress.finish()
    return success


# ═══════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Principled Reader — AI 翻译 & 深度解读生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python3 ai_translate.py                        处理所有缺翻译的文章
  python3 ai_translate.py --id us-housing-outlook-higher-mortgage-rates-not-helpful
  python3 ai_translate.py --limit 3              最多处理 3 篇
  python3 ai_translate.py --mode zh              只生成翻译
  python3 ai_translate.py --mode analysis        只生成解读
  python3 ai_translate.py --dry-run              预览需处理的文章
  python3 ai_translate.py --delay 2              每篇间隔 2 秒
        """
    )

    parser.add_argument("--id", help="指定文章 ID")
    parser.add_argument("--mode", choices=["all", "zh", "analysis"], default="all",
                        help="处理模式: all=翻译+解读, zh=只翻译, analysis=只解读")
    parser.add_argument("--limit", type=int, help="最多处理 N 篇")
    parser.add_argument("--dry-run", action="store_true", help="预览需处理的文章，不实际执行")
    parser.add_argument("--delay", type=float, default=0, help="每次 API 调用间隔秒数 (默认 0)")
    parser.add_argument("--workers", "-w", type=int, default=10,
                        help="并发线程数 (默认 10)")

    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║    Principled Reader — AI Translate & Analysis    ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    run_batch(
        article_id=args.id,
        mode=args.mode,
        limit=args.limit,
        dry_run=args.dry_run,
        delay=args.delay,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
