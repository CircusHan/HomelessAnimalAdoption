"""Capture the running demo app with local headless Chrome over the DevTools protocol.
Usage: .venv-app/bin/python src/capture.py   (app must be running on localhost:8931)"""
import asyncio, base64, json, subprocess, sys, time, urllib.request
from pathlib import Path
import websockets

CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
OUT = Path(__file__).resolve().parents[1] / 'figures/shots'
SHOTS = [('scene1_prognosis', 'http://localhost:8931/?view=form', 1400, 1010), ('scene2_priority', 'http://localhost:8931/?view=list', 1400, 1010)]


async def shoot(ws_url, name, url, w, h):
    ws = await websockets.connect(ws_url, max_size=200 * 2 ** 20); n = 0
    async def call(method, **params):
        nonlocal n; n += 1; await ws.send(json.dumps({'id': n, 'method': method, 'params': params}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get('id') == n: return msg.get('result', {})
    await call('Emulation.setDeviceMetricsOverride', width=w, height=h, deviceScaleFactor=2, mobile=False)
    await call('Page.navigate', url=url)
    await asyncio.sleep(14)                                   # Streamlit renders over a websocket
    r = await call('Page.captureScreenshot', format='png')
    (OUT / f'{name}.png').write_bytes(base64.b64decode(r['data'])); await ws.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([CHROME, '--headless=new', '--remote-debugging-port=9377', '--user-data-dir=/private/tmp/claude-501/chrome-capture',
                          '--hide-scrollbars', 'about:blank'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(3)
        for name, url, w, h in SHOTS:
            tab = json.loads(urllib.request.urlopen(urllib.request.Request('http://localhost:9377/json/new?about:blank', method='PUT')).read())
            asyncio.run(shoot(tab['webSocketDebuggerUrl'], name, url, w, h)); print('saved', name)
    finally:
        p.terminate()


if __name__ == '__main__':
    main()
