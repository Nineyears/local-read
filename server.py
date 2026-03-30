#!/usr/bin/env python3
"""
Principled Reader — Dev Server with Fetch API
==============================================
集成静态文件服务 + 文章拉取 API。

启动：
  python3 server.py              # 默认端口 8899
  python3 server.py --port 9000  # 自定义端口

API:
  GET  /api/status           — 获取拉取状态（最后拉取时间、是否运行中）
  POST /api/fetch            — 触发拉取（body: {"sources": "all", "days": 7}）
  GET  /api/fetch/log        — 获取当前/最近一次拉取的日志
  GET  /api/sources          — 获取数据源列表与状态
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ─── 路径设置 ─────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
os.chdir(SCRIPT_DIR)  # 确保静态文件从项目根目录服务

# 将 fetcher 目录加入路径
sys.path.insert(0, str(SCRIPT_DIR / "fetcher"))

# ─── 全局状态 ─────────────────────────────────────────────
fetch_state = {
    "running": False,
    "last_fetch_time": None,
    "last_fetch_result": None,
    "last_fetch_sources": None,
    "last_fetch_count": 0,
    "log_lines": [],
    "error": None,
}

fetch_lock = threading.Lock()

# ─── 状态持久化 ───────────────────────────────────────────
STATE_FILE = SCRIPT_DIR / "data" / ".fetch_state.json"

def save_state():
    """持久化拉取状态到文件"""
    try:
        state_data = {
            "last_fetch_time": fetch_state["last_fetch_time"],
            "last_fetch_sources": fetch_state["last_fetch_sources"],
            "last_fetch_count": fetch_state["last_fetch_count"],
            "last_fetch_result": fetch_state["last_fetch_result"],
        }
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(state_data, f, ensure_ascii=False)
    except Exception:
        pass

def load_state():
    """从文件恢复拉取状态"""
    try:
        if STATE_FILE.exists():
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                fetch_state["last_fetch_time"] = data.get("last_fetch_time")
                fetch_state["last_fetch_sources"] = data.get("last_fetch_sources")
                fetch_state["last_fetch_count"] = data.get("last_fetch_count", 0)
                fetch_state["last_fetch_result"] = data.get("last_fetch_result")
    except Exception:
        pass

# ─── 拉取日志捕获 ────────────────────────────────────────
class LogCapture:
    """捕获 print 输出到 fetch_state["log_lines"]"""
    def __init__(self, original_stdout):
        self.original = original_stdout
        
    def write(self, text):
        self.original.write(text)
        if text.strip():
            fetch_state["log_lines"].append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "text": text.strip(),
            })
            # 只保留最新 200 行
            if len(fetch_state["log_lines"]) > 200:
                fetch_state["log_lines"] = fetch_state["log_lines"][-200:]
    
    def flush(self):
        self.original.flush()

# ─── 异步拉取线程 ────────────────────────────────────────
def run_fetch_thread(sources=None, days=None):
    """在后台线程执行拉取"""
    with fetch_lock:
        if fetch_state["running"]:
            return  # 已经在跑了
        fetch_state["running"] = True
        fetch_state["log_lines"] = []
        fetch_state["error"] = None
    
    # 重定向 stdout 以捕获日志
    old_stdout = sys.stdout
    sys.stdout = LogCapture(old_stdout)
    
    try:
        # 动态导入（每次都重新加载以获取最新 config）
        import importlib
        import fetcher.fetch_articles as fa
        importlib.reload(fa)
        
        source_str = sources if sources and sources != "all" else None
        new_articles = fa.run_fetch(
            sources=source_str,
            days=days,
        )
        
        fetch_state["last_fetch_time"] = datetime.now(timezone.utc).isoformat()
        fetch_state["last_fetch_result"] = "success"
        fetch_state["last_fetch_sources"] = sources or "all"
        fetch_state["last_fetch_count"] = len(new_articles) if new_articles else 0
        save_state()
        
    except Exception as e:
        fetch_state["error"] = str(e)
        fetch_state["last_fetch_result"] = "error"
        fetch_state["last_fetch_time"] = datetime.now(timezone.utc).isoformat()
        save_state()
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout = old_stdout
        fetch_state["running"] = False


# ─── HTTP Handler ─────────────────────────────────────────
class PrincipledReaderHandler(SimpleHTTPRequestHandler):
    """静态文件 + API 路由"""
    
    def log_message(self, format, *args):
        """静默静态文件请求日志，只打印 API 调用"""
        if "/api/" in str(args[0]) if args else False:
            super().log_message(format, *args)
    
    def send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    
    def do_OPTIONS(self):
        """CORS preflight"""
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
    
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        # ── API: 拉取状态
        if path == "/api/status":
            self.send_json({
                "running": fetch_state["running"],
                "last_fetch_time": fetch_state["last_fetch_time"],
                "last_fetch_result": fetch_state["last_fetch_result"],
                "last_fetch_sources": fetch_state["last_fetch_sources"],
                "last_fetch_count": fetch_state["last_fetch_count"],
                "error": fetch_state["error"],
            })
            return
        
        # ── API: 拉取日志
        if path == "/api/fetch/log":
            params = parse_qs(parsed.query)
            since = int(params.get("since", ["0"])[0])
            logs = fetch_state["log_lines"][since:]
            self.send_json({
                "running": fetch_state["running"],
                "logs": logs,
                "total": len(fetch_state["log_lines"]),
            })
            return
        
        # ── API: 数据源列表
        if path == "/api/sources":
            try:
                config_path = SCRIPT_DIR / "fetcher" / "config.json"
                with open(config_path, "r") as f:
                    config = json.load(f)
                sources = []
                for key, src in config.get("sources", {}).items():
                    sources.append({
                        "key": key,
                        "name": src.get("name", key),
                        "enabled": src.get("enabled", True),
                        "icon": src.get("icon", "📄"),
                        "description": src.get("description", ""),
                    })
                self.send_json({"sources": sources})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # ── 静态文件
        super().do_GET()
    
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        # ── API: 触发拉取
        if path == "/api/fetch":
            if fetch_state["running"]:
                self.send_json({
                    "ok": False,
                    "message": "拉取已在进行中，请稍候...",
                }, 409)
                return
            
            # 解析请求体
            content_length = int(self.headers.get("Content-Length", 0))
            body = {}
            if content_length > 0:
                raw = self.rfile.read(content_length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except:
                    body = {}
            
            sources = body.get("sources", "all")
            days = body.get("days", 7)
            
            # 启动后台拉取线程
            t = threading.Thread(
                target=run_fetch_thread,
                args=(sources, days),
                daemon=True,
            )
            t.start()
            
            self.send_json({
                "ok": True,
                "message": f"开始拉取 [{sources}]，最近 {days} 天",
            })
            return
        
        self.send_json({"error": "Not Found"}, 404)


# ─── Main ─────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Principled Reader Dev Server")
    parser.add_argument("--port", "-p", type=int, default=8899, help="端口 (默认 8899)")
    args = parser.parse_args()
    
    load_state()
    
    server = HTTPServer(("0.0.0.0", args.port), PrincipledReaderHandler)
    
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  Principled Reader — Dev Server + Fetch API         ║")
    print(f"║  http://localhost:{args.port}                           ║")
    print("║                                                      ║")
    print("║  API:                                                ║")
    print("║    GET  /api/status      — 拉取状态                 ║")
    print("║    POST /api/fetch       — 触发拉取                 ║")
    print("║    GET  /api/fetch/log   — 拉取日志                 ║")
    print("║    GET  /api/sources     — 数据源列表               ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
        server.server_close()


if __name__ == "__main__":
    main()
