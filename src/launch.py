"""Double-click entry point for the local Windows installation."""

import socket
import sys
import webbrowser
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def running(url):
    try:
        with build_opener(ProxyHandler({})).open(f"{url}/_stcore/health", timeout=1) as response:
            return response.read(16).strip() == b"ok"
    except OSError:
        return False


def available(port):
    with socket.socket() as probe:
        try:
            probe.bind((HOST, port))
            return True
        except OSError:
            return False


def main():
    for port in (8502, 8503, 8504):
        url = f"http://{HOST}:{port}"
        if available(port):
            break
        if running(url):
            print(f"Сервер уже работает. Откройте {url}, если вкладка не появилась.")
            return 0 if webbrowser.open(url) else 1
    else:
        print("Порты 8502–8504 заняты. Закройте лишние локальные серверы и повторите запуск.")
        return 1
    print(f"Откройте {url} в браузере, если вкладка не появилась автоматически.", flush=True)
    print("Оставьте окно открытым. Чтобы остановить программу, нажмите Ctrl+C.", flush=True)
    from streamlit.web import cli
    return cli.main(args=[
        "run", str(ROOT / "app.py"), f"--server.address={HOST}", f"--server.port={port}",
        f"--browser.serverAddress={HOST}", "--server.headless=false",
        "--server.showEmailPrompt=false", "--logger.hideWelcomeMessage=true",
    ], standalone_mode=False)


if __name__ == "__main__":
    sys.exit(main())
