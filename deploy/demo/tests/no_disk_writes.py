#!/usr/bin/env python3
"""Check that visitors' text, their recordings and the audio made from them never reach the disk.

strace watches every process of the demo server (the web server, the model processes and the text front end they
start) while this script sends requests in five ways: a normal job whose audio it downloads, a voice cloned from a
recording and streamed over a WebSocket, a job that waits in line and is cancelled, a request cut off halfway, and an
oversized request without a length header. If any server process opens a file for writing during that time, the file is listed and the script exits
with 1. The server's own log (the file its stdout and stderr go to) is checked too: it must not get any of the visitor
IP addresses the test sends (the way Cloudflare passes them), nor the test's text.

    # on the host (needs root for strace):
    sudo python3 deploy/demo/tests/no_disk_writes.py --pid "$(systemctl show -p MainPID --value bluemagpie-tts-demo)"
    # on a host without systemd (finds the uvicorn process of server:app on the port of --url, default 8002):
    sudo python3 deploy/demo/tests/no_disk_writes.py --pid auto
    # anywhere, against a stub model:
    python3 deploy/demo/tests/no_disk_writes.py --start

Only the standard library is used, so it runs with the system Python.
"""
from __future__ import annotations

import argparse
import array
import base64
import http.client
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

WRITE_FLAGS = ('O_WRONLY', 'O_RDWR', 'O_CREAT', 'O_TMPFILE', 'O_TRUNC', 'O_APPEND')
IGNORE = ('/dev/', '/proc/', '/sys/', '/run/user/')


TEST_IP = re.compile(rb'198\.51\.10\d\.\d+')     # every request of this test comes from 198.51.10x.y


def server_logs(pids: list[int]) -> dict[str, int]:
    """The regular files the server's stdout and stderr go to (keep.sh's log), with their size now.

    The server opened them before the test started, so strace cannot see writes to them; their new content is read
    after the test instead."""
    logs = {}
    for p in pids:
        for fd in (1, 2):
            try:
                path = os.readlink(f'/proc/{p}/fd/{fd}')
            except OSError:
                continue
            if path.startswith('/') and os.path.isfile(path):
                logs[path] = os.path.getsize(path)
    return logs


def read_from(path: str, start: int) -> bytes:
    with open(path, 'rb') as f:
        f.seek(start)
        return f.read()


MARK = f'編號{int(time.time() * 1000) % 1000000:06d}'     # in every test text; it must never show up in the log


def test_text() -> str:
    return f'這是一段測試用的句子，{MARK}，請把它唸出來。'


def body(text: str, **settings) -> bytes:
    return json.dumps({'text': text, 'lang': 'zh', 'voice': 'bright', 'seed': 0, 'rate': 1.0, **settings},
                      ensure_ascii=False).encode()


def recording(seconds: float = 6.) -> str:
    """A voice-like tone as the page sends a recording: base64 of 16 kHz mono 16-bit samples."""
    wave = (sum(math.sin(2 * math.pi * 150 * h * n / 16000) / h for h in range(1, 12)) for n in range(int(16000 * seconds)))
    loud = (3000 * (.55 + .45 * math.sin(2 * math.pi * 3 * n / 16000)) for n in range(int(16000 * seconds)))
    return base64.b64encode(array.array('h', (int(a * b) for a, b in zip(wave, loud))).tobytes()).decode()


def request(base: str, method: str, path: str, data: bytes | None = None, ip: str = '198.51.100.1') -> tuple[int, dict]:
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={'CF-Connecting-IP': ip, 'X-Forwarded-For': ip,   # as cloudflared sends them
                                          'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    if raw[:4] == b'RIFF':
        return code, {'audio_bytes': len(raw)}
    try:
        return code, json.loads(raw or b'{}')
    except ValueError:
        return code, {'text': raw.decode(errors='replace')}


def wait_final(base: str, job_id: str, timeout: float = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, j = request(base, 'GET', f'/api/jobs/{job_id}')
        if j.get('status') in ('done', 'error', 'cancelled'):
            return j
        time.sleep(0.5)
    raise TimeoutError(job_id)


def descendants(pid: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                ppid = int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [pid]
    while todo:
        p = todo.pop(); out.append(p); todo += kids.get(p, [])
    return out


def _is_server(pid: int, port: int) -> bool:
    try:
        cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')
    except OSError:
        return False
    on_port = any(a == b'--port' and b == str(port).encode() for a, b in zip(cmd, cmd[1:]))
    return any(c.endswith(b'uvicorn') for c in cmd[:3]) and b'server:app' in cmd and on_port


def scenarios(base: str, text: str) -> None:
    u = urllib.parse.urlsplit(base); host, port = u.hostname, int(u.port or 80)
    lanes = request(base, 'GET', '/api/status')[1].get('workers', 1)
    run = int(time.time()) % 200

    # 1. a normal job, all the way to the result, and its audio
    code, j = request(base, 'POST', '/api/jobs', body(text), ip=f'198.51.100.{run}')
    assert code == 200, (code, j)
    final = wait_final(base, j['id'])
    print('1. full job      ->', final['status'], final.get('message', ''))
    assert final['status'] == 'done', final
    code, a = request(base, 'GET', final['audio'], ip=f'198.51.100.{run}')
    print('   audio         ->', code, a.get('audio_bytes'), 'bytes')

    # 2. a cloned voice, streamed: a recording in, audio out while it is made (uvicorn would log the address of a WebSocket)
    code, j = request(base, 'POST', '/api/jobs', body(text, voice='clone', recording=recording(), consent=True, stream=True),
                      ip=f'198.51.106.{run}')
    assert code == 200, (code, j)
    s = socket.create_connection((host, port), timeout=60)
    s.sendall((f'GET /api/jobs/{j["id"]}/ws HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
               f'Sec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n'
               f'CF-Connecting-IP: 198.51.106.{run}\r\nX-Forwarded-For: 198.51.106.{run}\r\n\r\n').encode())
    first, n = s.recv(4096), 0
    while part := s.recv(65536):                     # the server closes the socket when the job is done
        n += len(part)
    s.close()
    final = wait_final(base, j['id'])
    print('2. cloned, stream ->', first.split(b'\r\n')[0].decode(errors='replace'), '|', n, 'bytes |', final['status'],
          final.get('message', ''))
    assert final['status'] == 'done' and final.get('voice_data') and n > 10000, final

    # 3. fill every model process, then queue one more and cancel it while it waits
    busy = []
    for k in range(lanes):
        code, j = request(base, 'POST', '/api/jobs', body(text), ip=f'198.51.101.{(run + k) % 250}')
        assert code == 200, (code, j); busy.append(j['id'])
    code, j = request(base, 'POST', '/api/jobs', body(text), ip=f'198.51.102.{run}')
    assert code == 200, (code, j)
    print('3. queued job    ->', j['status'], 'position', j.get('position'))
    request(base, 'POST', f'/api/jobs/{j["id"]}/cancel')
    print('   after cancel  ->', wait_final(base, j['id'])['status'])
    for b in busy:
        wait_final(base, b)

    # 4. a request with a recording, cut off halfway (the connection drops)
    data = body(text, voice='clone', recording=recording(), consent=True)
    s = socket.create_connection((host, port))
    s.sendall((f'POST /api/jobs HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n'
               f'CF-Connecting-IP: 198.51.103.{run}\r\nX-Forwarded-For: 198.51.103.{run}\r\n'
               f'Content-Length: {len(data)}\r\n\r\n').encode())
    s.sendall(data[:len(data) // 2]); time.sleep(1); s.close()
    print('4. cut-off request -> connection closed halfway')

    # 5. an oversized request with no length header (chunked): the server must stop reading at its cap
    c = http.client.HTTPConnection(host, port, timeout=30)
    c.putrequest('POST', '/api/jobs'); c.putheader('Transfer-Encoding', 'chunked')
    c.putheader('CF-Connecting-IP', f'198.51.104.{run}'); c.putheader('X-Forwarded-For', f'198.51.104.{run}')
    c.endheaders()
    status = 'connection closed by server'
    try:
        for part in [body(text)[:-2]] + [b'a' * 65536] * 16:
            c.send(b'%x\r\n%s\r\n' % (len(part), part))
        c.send(b'0\r\n\r\n')
        status = c.getresponse().status
    except OSError:
        pass
    print('5. oversized chunked request ->', status)
    time.sleep(1)
    assert request(base, 'GET', '/healthz')[0] == 200


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pid', help="main PID of a running demo server, or 'auto' to find the uvicorn process of server:app")
    g.add_argument('--start', action='store_true', help='start a stub server (TTS_FAKE=1) for the check')
    ap.add_argument('--url', default='http://127.0.0.1:8002')
    a = ap.parse_args()

    server = None
    if a.start:
        a.url = 'http://127.0.0.1:8799'
        here = os.path.dirname(os.path.abspath(__file__))
        # uvicorn's default logging, into a file like keep.sh does, so the log check below covers server.py itself
        server_log = tempfile.NamedTemporaryFile(prefix='tts-server-', suffix='.log')
        server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'server:app', '--app-dir', os.path.dirname(here),
                                   '--host', '127.0.0.1', '--port', '8799'], stdout=server_log, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'TTS_FAKE': '1', 'TTS_WORKERS': '1', 'TTS_TRUST_CF': '1'})
        for _ in range(60):
            try:
                if request(a.url, 'GET', '/api/status')[1].get('ready'):
                    break
            except OSError:
                pass
            time.sleep(0.5)
        a.pid = server.pid

    if a.pid == 'auto':
        port = urllib.parse.urlsplit(a.url).port or 80
        found = [int(d) for d in os.listdir('/proc') if d.isdigit() and _is_server(int(d), port)]
        if len(found) != 1:
            print(f'FAIL: expected one uvicorn server:app process on port {port}, found {found}; pass --pid'); return 1
        a.pid = found[0]
    pids = descendants(int(a.pid))
    logs = server_logs(pids)
    log = tempfile.NamedTemporaryFile(prefix='tts-strace-', suffix='.log', delete=False).name
    errf = tempfile.TemporaryFile()
    # accept4 is traced only as a positive control: it proves strace really watched the server during the test.
    tracer = subprocess.Popen(['strace', '-f', '-qq', '-e', 'trace=open,openat,openat2,creat,accept,accept4', '-o', log]
                              + [x for p in pids for x in ('-p', str(p))], stderr=errf)
    time.sleep(2)
    errf.seek(0); err = errf.read().decode(errors='replace').strip()
    if tracer.poll() is not None or 'ptrace' in err or 'Operation not permitted' in err:
        print(f'FAIL: strace could not attach to the server processes: {err or "strace exited"}')
        if server is not None: server.terminate()
        return 1
    print(f'watching {len(pids)} processes: {pids}')
    text = test_text()
    print(f'test text: {text}')
    try:
        scenarios(a.url, text)
    finally:
        time.sleep(1)
        tracer.send_signal(signal.SIGINT); tracer.wait(timeout=10)
        if server is not None:
            server.terminate(); server.wait(timeout=10)

    writes, accepts = [], 0
    for line in open(log, errors='replace'):
        if re.search(r'\baccept4?\(', line) and '= -1' not in line:
            accepts += 1
        m = re.search(r'(?:open|openat|openat2|creat)\((?:[^,]*, )?"([^"]*)", ([^,)]*)', line)
        if not m or '= -1' in line:
            continue
        path, flags = m.group(1), m.group(2)
        if (any(f in flags for f in WRITE_FLAGS) or line.split('(')[0].endswith('creat')) and not path.startswith(IGNORE):
            writes.append(line.strip())
    os.unlink(log)
    if accepts == 0:
        print('\nFAIL: strace saw no connections, so it was not watching the server; the result would mean nothing')
        return 1
    if writes:
        print(f'\nFAIL: {len(writes)} file(s) opened for writing:'); print('\n'.join(writes[:20]))
        return 1
    leaks = [path for path, start in logs.items() if TEST_IP.search(read_from(path, start))]
    if leaks:
        print(f'\nFAIL: the server wrote visitor IP addresses to its log: {", ".join(leaks)}')
        return 1
    leaks = [path for path, start in logs.items() if MARK.encode() in read_from(path, start)]
    if leaks:
        print(f'\nFAIL: the server wrote the visitor text to its log: {", ".join(leaks)}')
        return 1
    print(f'\nPASS: no server process opened a file for writing, and its log ({", ".join(logs) or "not a file"}) '
          f'got no visitor IP address and no visitor text')
    return 0


if __name__ == '__main__':
    sys.exit(main())
