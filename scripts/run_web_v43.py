"""Start the full website locally with the v4.3 model and the 101-food nutrition catalog."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

from prepare_v43_web_release import SETTINGS, prepare, read

from food_assistant.config import PROJECT_ROOT, Settings


def wait_for(url, process, seconds=90):
    """Return once a child answers; stop early when it exits."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Tiến trình dừng sớm với mã {process.returncode}: {url}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"Không khởi động được: {url}")


def prepare_database(cfg):
    """Apply migrations and add missing foods; existing meals and defaults are kept."""
    from alembic import command
    from alembic.config import Config

    from food_assistant.persistence.database import make_engine, session_factory
    from food_assistant.persistence.seed import seed

    url = Settings().database_url
    if url is None:
        raise SystemExit("Chưa có DATABASE_URL trong tệp .env")
    engine = make_engine(url.get_secret_value())
    try:
        with engine.connect() as connection:
            config = Config(str(PROJECT_ROOT / "alembic.ini"))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        nutrition = PROJECT_ROOT / read(PROJECT_ROOT / cfg["demo"])["nutrition"]
        with session_factory(engine).begin() as session:
            return seed(session, nutrition, PROJECT_ROOT / cfg["labels"])
    finally:
        engine.dispose()


def main(open_browser=True):
    """Run API and website until either stops or the user presses Ctrl+C."""
    cfg = read(SETTINGS)
    for port in (cfg["api_port"], cfg["web_port"]):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Cổng {port} đang được dùng. Hãy đóng cửa sổ website cũ trước.")
    release = prepare()
    print("Dữ liệu:", prepare_database(cfg), flush=True)
    api, web = (f"http://127.0.0.1:{cfg[key]}" for key in ("api_port", "web_port"))
    environment = dict(
        os.environ,
        PYTHONPATH=str(PROJECT_ROOT / "src"),
        PYTHONUTF8="1",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        ARTIFACT_ROOT=str(release / "models"),
        MODEL_POINTER=str(release / "current.json"),
        DEFAULT_MODEL="production",
        INFERENCE_DEVICE="cpu",
        ALLOW_MOCK_AI="false",
        ALLOW_SMOKE_MODELS="false",
        API_BASE_URL=api,
    )
    local = ["--host", "127.0.0.1", "--port", str(cfg["api_port"])]
    page = [f"--server.port={cfg['web_port']}", "--server.address=127.0.0.1"]
    commands = (
        (["uvicorn", "food_assistant.api.main:app", *local], f"{api}/health"),
        (
            ["streamlit", "run", "src/food_assistant/app.py", *page, "--server.headless=true"],
            f"{web}/_stcore/health",
        ),
    )
    children = []
    try:
        for arguments, health in commands:
            child = subprocess.Popen(
                [sys.executable, "-m", *arguments], cwd=PROJECT_ROOT, env=environment
            )
            children.append(child)
            wait_for(health, child)
        print(f"Website: {web}  (Ctrl+C để dừng)", flush=True)
        if open_browser:
            webbrowser.open(web)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise SystemExit("API hoặc website đã dừng.")
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            child.terminate()
        for child in children:
            child.wait(timeout=20)


if __name__ == "__main__":
    main(open_browser="--no-browser" not in sys.argv)
