"""Exercise the installed reconnect logic using fake interfaces and sockets."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


sys.path.insert(0, "/usr/local/libexec/piper-can-reconnect")
import passive_watch
import service


USB = {"idVendor": "ffff", "idProduct": "ffff", "serial": "fixture"}
OLD = {"port": "can0", "ifindex": 40, "usb": USB, "boot": "fixture"}
NEW = {**OLD, "ifindex": 41}
RENAMED = {**NEW, "port": "can1"}


def test_link_cycles():
    sequence = iter([[OLD], [], [RENAMED], [NEW], [NEW]])
    established = []
    writes = []
    cycles = {"count": 0}

    class EndFixture(Exception):
        pass

    def scan(identity):
        assert identity == USB
        return next(sequence)

    def configure(candidate):
        established.append(candidate)
        return {**candidate, "port": "can0"}

    def tick(_):
        cycles["count"] += 1
        if cycles["count"] == 5:
            raise EndFixture()

    present = iter([OLD, NEW, NEW, NEW])
    up = iter([True, True, True, False])
    with patch.multiple(service, approved_interfaces=scan, configure=configure,
                        identity=lambda _: next(present), link=lambda _: next(up),
                        compatible=bool, atomic_json=lambda _, v: writes.append(v)), \
            patch.object(service.time, "sleep", tick), contextlib.redirect_stdout(io.StringIO()):
        try:
            service.manage_link(USB)
        except EndFixture:
            pass
    assert established == [OLD, RENAMED]
    assert [row["state"] for row in writes] == ["ready", "disconnected", "ready", "unavailable"]
    assert writes[0]["binding"]["ifindex"] == 40 and writes[2]["binding"]["ifindex"] == 41


def test_configuring(directory):
    touches = []
    current = {"can1": RENAMED}
    down = {"flags": [], "ifindex": 41}

    def cmd(*args):
        touches.append(args[5:])
        if args[-2:] == ("name", "can0"):
            current["can0"] = {**current.pop("can1"), "port": "can0"}

    with patch.multiple(service, NET=directory, identity=current.get, command=cmd,
                        link=lambda name: down if name == "can1" else {}, compatible=lambda _: True):
        assert service.configure(RENAMED) == NEW
    assert touches == [("name", "can0"), ("type", "can", "bitrate", "1000000", "listen-only", "off", "restart-ms", "0"), ("up",)]
    touches.clear()
    (directory / "can0").mkdir()
    with patch.multiple(service, NET=directory, identity=lambda _: RENAMED, link=lambda _: down, command=cmd):
        try:
            service.configure(RENAMED)
        except RuntimeError as exc:
            assert "Cannot rename" in str(exc)
        else:
            raise AssertionError("An interface collision was accepted")
    with patch.multiple(service, identity=lambda _: {**NEW, "usb": {}}, command=cmd):
        try:
            service.configure(NEW)
        except RuntimeError as exc:
            assert "changed before configuration" in str(exc)
        else:
            raise AssertionError("A different USB adapter was accepted")
    assert not touches


def test_listener_reopen(directory):
    destination = directory / "can0_stop_binding.json"
    stop_state = directory / "link-status.json"
    receive_state = directory / "listen-status.json"
    archive = directory / "archive"
    service.atomic_json(destination, OLD)
    reopened = []

    @contextlib.contextmanager
    def fake_socket(port):
        reopened.append(port)
        yield object()

    with patch.multiple(service, LINK_STATUS=stop_state, LISTENER_STATUS=receive_state,
                        archive_location=lambda _: (destination, archive), approved_binding=lambda *_: True), \
            patch.object(passive_watch, "subscribe", fake_socket), \
            patch.object(service.select, "select", lambda *args: ([], [], [])), \
            contextlib.redirect_stdout(io.StringIO()):
        for binding in (OLD, NEW):
            with patch.object(service.time, "monotonic", side_effect=(0, 2)):
                service.listen_generation({"usb": USB}, binding)
            assert service.read_json(destination) == binding
            assert service.read_json(receive_state)["bound_ifindex"] == binding["ifindex"]
            assert service.read_json(archive / "ready.json")["receive_only"]
    assert reopened == ["can0", "can0"]


with tempfile.TemporaryDirectory(prefix="test-piper-reconnect-") as temp:
    path = Path(temp)
    test_link_cycles()
    test_configuring(path)
    test_listener_reopen(path)
print(json.dumps({"disconnect_and_changed_index": "passed", "manual_down_same_instance": "preserved",
                  "approved_adapter_rename_and_bitrate": "passed", "foreign_interface_protection": "passed",
                  "stop_binding_and_listener_reopen": "passed", "physical_interfaces_modified": 0}))
