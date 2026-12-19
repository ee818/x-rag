# -*- coding: utf-8 -*-
"""本地演示服务：只读当前目录的静态文件，绑定 127.0.0.1，不联网。"""
import http.server
import os
import socketserver
import threading
import webbrowser

PORT = 8765


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    threading.Timer(0.8, lambda: webbrowser.open("http://127.0.0.1:%d/index.html" % PORT)).start()
    with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print("演示已启动：http://127.0.0.1:%d/" % PORT)
        print("关闭本窗口即停止。")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
