# serve_with_ngrok.py
import os, subprocess, time
from pyngrok import ngrok, conf

PORT = int(os.environ.get("PORT", "8501"))
ADDR = "0.0.0.0"

def main():
    token = os.environ.get("NGROK_AUTH_TOKEN", "")
    if not token:
        raise SystemExit("Please set NGROK_AUTH_TOKEN environment variable.")

    conf.get_default().auth_token = token
    public_url = ngrok.connect(PORT, "http").public_url
    print(f"\n✅ Public URL: {public_url}\n")

    cmd = ["streamlit", "run", "app.py", "--server.address", ADDR, "--server.port", str(PORT)]
    proc = subprocess.Popen(cmd)
    try:
        while proc.poll() is None:
            time.sleep(1)
    finally:
        ngrok.kill()

if __name__ == "__main__":
    main()
