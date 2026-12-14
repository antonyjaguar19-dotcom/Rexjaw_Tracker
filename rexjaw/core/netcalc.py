"""Network calculation (Preferences > Network Calculation).

A RexJaw running as a *calculation node* listens on a TCP port and solves
projects sent to it; a RexJaw set to *send calculations* hands Calc > Calc All
From Scratch (and the other solves) to that node instead of solving locally,
falling back to the local machine when the node cannot be reached.

Only data crosses the wire, never code: a length-prefixed JSON message holding
the project file (.rjt JSON) and its arrays (.npz, loaded without pickle), and
in return the solved project plus a list naming what the solve changed. The
client rebuilds its undo commands from those names and the solved values. A
node only answers addresses inside its allowed IP ranges (address plus
netmask); with no range set it answers this machine only.
"""
from __future__ import annotations

import base64
import dataclasses
import ipaddress
import json
import logging
import os
import socket
import socketserver
import struct
import tempfile
import threading
from pathlib import Path

log = logging.getLogger(__name__)

MODES = ("off", "send", "node")
MODE_LABELS = {"off": "Off", "send": "Send Calculations To Node", "node": "Calculation Node"}
DEFAULT_PORT = 31410
MAX_MESSAGE = 1 << 31

# what the main window sets from the preferences
CLIENT = {"enabled": False, "mode": "off", "host": "", "port": DEFAULT_PORT, "timeout": 3600.0}


# ------------------------------------------------------------------ wire

def _send(sock: socket.socket, obj: dict) -> None:
    data = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack(">Q", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int, cancel=None) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(min(1 << 20, n - len(buf)))
        except socket.timeout:
            if cancel is not None and cancel():
                from rexjaw.core.solve.bundle import SolveCancelled

                raise SolveCancelled("network calculation cancelled") from None
            continue
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return bytes(buf)


def _recv(sock: socket.socket, cancel=None) -> dict:
    (n,) = struct.unpack(">Q", _recv_exact(sock, 8, cancel))
    if n > MAX_MESSAGE:
        raise ValueError("message too large")
    obj = json.loads(_recv_exact(sock, n, cancel).decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("bad message")
    return obj


def pack_project(project) -> dict:
    from rexjaw.core.project_io import save_project, sidecar_path

    with tempfile.TemporaryDirectory() as d:
        path = save_project(project, Path(d) / "calc.rjt")
        side = sidecar_path(path)
        return {"rjt": base64.b64encode(path.read_bytes()).decode("ascii"),
                "npz": base64.b64encode(side.read_bytes()).decode("ascii") if side.exists() else ""}


def unpack_project(msg: dict):
    from rexjaw.core.project_io import load_project, sidecar_path

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "calc.rjt"
        path.write_bytes(base64.b64decode(msg["rjt"]))
        if msg.get("npz"):
            sidecar_path(path).write_bytes(base64.b64decode(msg["npz"]))
        return load_project(path)


# ------------------------------------------------------------------ commands by name

def describe(cmds) -> list[dict]:
    """Name what each command changes (its values travel in the solved project)."""
    from rexjaw.core import commands as C

    out: list[dict] = []
    for c in cmds:
        if isinstance(c, C.Macro):
            out.append({"t": "macro", "label": c.label, "cmds": describe(c.commands)})
        elif isinstance(c, C.AddNode):
            out.append({"t": "add", "id": c.node.id, "parent": c.parent_id, "index": c.index})
        elif isinstance(c, C.RemoveNode):
            out.append({"t": "remove", "id": c.node_id})
        elif isinstance(c, C.SetCurve):
            out.append({"t": "curve", "id": c.node_id, "ch": c.channel})
        elif isinstance(c, C.SetLocked):
            out.append({"t": "locked", "id": c.node_id, "channels": list(c.channels), "locked": bool(c.locked)})
        elif isinstance(c, C.SetTrack):
            out.append({"t": "track", "pt": c.point_id, "cam": c.camera_id, "label": c.label})
        elif isinstance(c, C.SetData):
            out.append({"t": "data", "id": c.node_id, "field": c.field, "label": c.label})
        elif isinstance(c, C.SetResult):
            out.append({"t": "result", "id": c.node_id, "attr": c.attr})
        elif isinstance(c, C.SetAttr):
            out.append({"t": "attr", "id": c.node_id, "attr": c.attr})
        else:
            raise TypeError(f"{type(c).__name__} cannot be sent over the network")
    return out


def rebuild(desc: list[dict], solved) -> list:
    """Commands for the local project from `describe` names and the solved project."""
    import copy

    from rexjaw.core import commands as C

    def node(i):
        n = solved.try_find(i)
        if n is None:
            raise KeyError(f"solved project has no node {i}")
        return n

    out = []
    for d in desc:
        t = d["t"]
        if t == "macro":
            out.append(C.Macro(d["label"], rebuild(d["cmds"], solved)))
        elif t == "add":
            out.append(C.AddNode(copy.deepcopy(node(d["id"])), d.get("parent", ""), d.get("index")))
        elif t == "remove":
            out.append(C.RemoveNode(d["id"]))
        elif t == "curve":
            out.append(C.SetCurve(d["id"], d["ch"], node(d["id"]).curves.get(d["ch"])))
        elif t == "locked":
            out.append(C.SetLocked(d["id"], d["channels"], d["locked"]))
        elif t == "track":
            out.append(C.SetTrack(d["pt"], d["cam"], node(d["pt"]).tracks.get(d["cam"]), d.get("label", "Edit track")))
        elif t == "data":
            out.append(C.SetData(d["id"], d["field"], getattr(node(d["id"]), d["field"]), d.get("label", "")))
        elif t == "result":
            out.append(C.SetResult(d["id"], d["attr"], copy.deepcopy(getattr(node(d["id"]), d["attr"]))))
        elif t == "attr":
            out.append(C.SetAttr(d["id"], d["attr"], copy.deepcopy(getattr(node(d["id"]), d["attr"]))))
    return out


def _options_to_dict(opts) -> dict:
    return dataclasses.asdict(opts)


def _options_from_dict(d: dict):
    from rexjaw.core.solve.api import SolveOptions

    names = {f.name for f in dataclasses.fields(SolveOptions)}
    d = {k: v for k, v in d.items() if k in names}
    if d.get("frame_range") is not None:
        d["frame_range"] = tuple(d["frame_range"])
    return SolveOptions(**d)


# ------------------------------------------------------------------ node

def parse_ranges(pairs) -> list:
    """[(address, netmask)] text pairs to networks; blanks are skipped."""
    nets = []
    for addr, mask in pairs:
        addr, mask = (addr or "").strip(), (mask or "").strip()
        if not addr:
            continue
        try:
            nets.append(ipaddress.ip_network(f"{addr}/{mask}" if mask else addr, strict=False))
        except ValueError:
            log.warning("network calculation: bad address range %s / %s", addr, mask)
    return nets


def allowed(address: str, nets) -> bool:
    ip = ipaddress.ip_address(address)
    if ip.is_loopback:
        return True
    return any(ip in n for n in nets)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv = self.server
        if not allowed(self.client_address[0], srv.nets):
            log.warning("network calculation: refused %s (outside the allowed ranges)", self.client_address[0])
            return
        try:
            msg = _recv(self.request)
            if msg.get("kind") == "ping":
                _send(self.request, {"ok": True, "kind": "pong", "cores": os.cpu_count() or 1})
                return
            if msg.get("kind") != "solve":
                raise ValueError("unknown request")
            reply = solve_message(msg)
        except Exception as exc:                       # noqa: BLE001 - the client is told what failed
            log.exception("network calculation failed")
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            _send(self.request, reply)
        except OSError:
            pass


def solve_message(msg: dict) -> dict:
    """Solve a received project; the reply a node sends."""
    from rexjaw.core.commands import UndoStack
    from rexjaw.core.solve.api import solve

    project = unpack_project(msg)
    opts = _options_from_dict(msg.get("options") or {})
    res = solve(project, opts)
    cmds = res.commands()
    desc = describe(cmds)
    stack = UndoStack(project)
    for c in cmds:
        stack.push(c)
    return {"ok": True, "report": dataclasses.asdict(res.report), "cmds": desc, **pack_project(project)}


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class CalcNode:
    """A calculation node serving in a background thread."""

    def __init__(self, port: int = DEFAULT_PORT, ranges=(), host: str = "0.0.0.0"):
        self.server = _Server((host, int(port)), _Handler)
        self.server.nets = parse_ranges(ranges)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, name="rexjaw-calc-node", daemon=True)
        self.thread.start()
        log.info("network calculation node listening on port %d", self.port)

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


# ------------------------------------------------------------------ client

def probe(host: str, port: int, timeout: float = 0.25) -> dict | None:
    """Ping a calculation node and return its pong payload (including cores), or None."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as s:
            _send(s, {"kind": "ping"})
            reply = _recv(s)
            return reply if reply.get("kind") == "pong" else None
    except (OSError, ValueError):
        return None


def ping(host: str, port: int, timeout: float = 3.0) -> bool:
    return probe(host, port, timeout=timeout) is not None


def stats(used_cores: int = 0, use_network: bool = False, timeout: float = 0.2) -> tuple[int, int, int]:
    """Return (cores_in_use, cores_available, hosts) for the Parameter Adjustment Network Calc display."""
    local_cores = os.cpu_count() or 1
    if not use_network:
        return int(used_cores), int(local_cores), 1 if used_cores else 0
    c = CLIENT
    hosts = 0
    avail = 0
    if c.get("host"):
        pong = probe(c["host"], c["port"], timeout=timeout)
        if pong is not None:
            hosts += 1
            avail += max(1, int(pong.get("cores", 1)))
    if not hosts and c.get("enabled") and c.get("mode") == "node":
        hosts = 1
        avail = local_cores
    return min(int(used_cores), avail) if avail else 0, avail, hosts


def solve_remote(project, options, host: str, port: int, progress=None, cancel=None, timeout: float = 3600.0):
    """Solve on a calculation node; a SolveResult for the local project."""
    from rexjaw.core.solve.api import SolveOptions, SolveReport, SolveResult

    opts = options or SolveOptions()
    if progress is not None:
        progress(0.02, f"Sending the project to {host}:{port}")
    with socket.create_connection((host, int(port)), timeout=10.0) as s:
        _send(s, {"kind": "solve", "options": _options_to_dict(opts), **pack_project(project)})
        if progress is not None:
            progress(0.1, f"Calculating on {host}")
        s.settimeout(0.5)
        reply = _recv(s, cancel)
    if not reply.get("ok"):
        raise RuntimeError(f"calculation node {host}: {reply.get('error', 'failed')}")
    solved = unpack_project(reply)
    names = {f.name for f in dataclasses.fields(SolveReport)}
    report = SolveReport(**{k: v for k, v in (reply.get("report") or {}).items() if k in names})
    report.messages.insert(0, f"calculated on {host}:{port}")
    if progress is not None:
        progress(1.0, report.summary())
    return SolveResult(report, rebuild(reply["cmds"], solved))


def solve(project, options=None, progress=None, cancel=None):
    """Solve where the preferences say: on the calculation node when sending is
    on and the node answers, else on this machine."""
    from rexjaw.core.solve.api import solve as local

    c = CLIENT
    if c["enabled"] and c["mode"] == "send" and c["host"]:
        if ping(c["host"], c["port"]):
            return solve_remote(project, options, c["host"], c["port"], progress, cancel, c["timeout"])
        log.warning("network calculation: %s:%s does not answer, calculating here", c["host"], c["port"])
    return local(project, options, progress=progress, cancel=cancel)


def main(argv=None) -> int:
    """python -m rexjaw.core.netcalc --port N [--allow 10.0.0.0/255.0.0.0 ...]: a headless calculation node."""
    import argparse
    import time

    ap = argparse.ArgumentParser(description="RexJaw network calculation node")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--allow", action="append", default=[], help="address/netmask allowed to send work")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    node = CalcNode(a.port, [tuple((x.split("/") + [""])[:2]) for x in a.allow])
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        node.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
