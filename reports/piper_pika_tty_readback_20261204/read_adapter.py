"""Read only fixed USB control-IN registers on the identified, already active bridge."""
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import platform


class Control(ctypes.Structure):
    _fields_ = [("direction", ctypes.c_uint8), ("request", ctypes.c_uint8),
                ("value", ctypes.c_uint16), ("index", ctypes.c_uint16),
                ("length", ctypes.c_uint16), ("timeout", ctypes.c_uint32),
                ("data", ctypes.c_void_p)]


def query():
    tty = Path("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0").resolve(strict=True)
    dev = (Path("/sys/class/tty") / tty.name / "device").resolve(strict=True)
    assert (dev/"driver").resolve(strict=True).name == "ch341-uart"
    usb = next(p for p in dev.parents if (p/"idVendor").exists())
    prop = lambda name: (usb/name).read_text().strip()
    assert (prop("idVendor"), prop("idProduct"), prop("power/runtime_status")) == ("1a86","7522","active")
    assert platform.machine() == "x86_64" and ctypes.sizeof(Control) == 24
    node = Path("/dev/bus/usb") / f'{int(prop("busnum")):03d}' / f'{int(prop("devnum")):03d}'
    libc = ctypes.CDLL(None, use_errno=True)
    # USBDEVFS_CONTROL requires a writable usbfs fd even for device-recipient IN requests.
    # No tty open, interface claim, configuration change, buffer clear, reset or bulk transfer.
    fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
    result = {}
    reads = [("bridge_version",0x5f,0), ("baud",0x95,0x1312), ("line_control",0x95,0x2518),
             ("flow_register",0x95,0x2727), ("modem_status",0x95,0x0706)]
    try:
        for name, request, address in reads:
            buf = ctypes.create_string_buffer(2)
            setup = Control(0xc0, request, address, 0, 2, 500, ctypes.addressof(buf))
            n = libc.ioctl(fd, ctypes.c_ulong(0xc0185500), ctypes.byref(setup))
            result[name] = {"data":buf.raw[:n].hex()} if n >= 0 else {"errno":ctypes.get_errno()}
    finally:
        os.close(fd)
    return {"time":datetime.now().astimezone().isoformat(timespec="seconds"),"chip_reads":result}


if __name__=="__main__":
    print(json.dumps(query()))
