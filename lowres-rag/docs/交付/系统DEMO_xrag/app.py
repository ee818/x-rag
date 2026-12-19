# -*- coding: utf-8 -*-
"""本地演示服务：只读当前目录的静态文件，绑定 127.0.0.1，不联网。

端口默认 8765；若被占用（例如其它本地工具），自动顺延到下一个空闲端口。
"""
import http.server
import os
import socket
import socketserver
import threading
import webbrowser

HOST = "127.0.0.1"
PORT = 8765


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _in_use(port):
    """端口上是否已有服务在答话（Windows 下仅靠 bind 探测不可靠）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((HOST, port)) == 0


def pick_port(start=PORT, tries=20):
    """从 start 开始找第一个空闲端口，避免与已运行程序冲突。"""
    for p in range(start, start + tries):
        if not _in_use(p):
            return p
    raise SystemExit("端口 %d~%d 都被占用，无法启动演示。" % (start, start + tries - 1))


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    port = pick_port()
    url = "http://%s:%d/index.html" % (HOST, port)
    print("演示已启动：" + url)
    print("关闭本窗口即停止。")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    with Server((HOST, port), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
