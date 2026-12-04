"""Inspect an existing Pika tty file description without opening its device node."""
from array import array
import ctypes
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import platform
import stat
import termios


def tty_configuration(fd):
    iflag, oflag, cflag, lflag, ispeed, ospeed, cc = termios.tcgetattr(fd)
    names = {getattr(termios, k): k[1:] for k in dir(termios) if k.startswith("B") and k[1:].isdigit()}
    raw_modem = array("i", [0])
    result = dict(input_baud=names.get(ispeed), output_baud=names.get(ospeed),
                  bits={termios.CS5:5,termios.CS6:6,termios.CS7:7,termios.CS8:8}[cflag & termios.CSIZE],
                  parity_enabled=bool(cflag & termios.PARENB), odd=bool(cflag & termios.PARODD),
                  stop_bits=2 if cflag & termios.CSTOPB else 1,
                  crtscts=bool(cflag & termios.CRTSCTS), ixon=bool(iflag & termios.IXON),
                  ixoff=bool(iflag & termios.IXOFF), ixany=bool(iflag & termios.IXANY),
                  flag_words=[hex(f) for f in (iflag, oflag, cflag, lflag)],
                  control_chars=[x if isinstance(x,int) else x[0] for x in cc])
    try:
        fcntl.ioctl(fd, termios.TIOCMGET, raw_modem, True)
        result.update(modem_bits=hex(raw_modem[0]), dtr=bool(raw_modem[0] & termios.TIOCM_DTR),
                      rts=bool(raw_modem[0] & termios.TIOCM_RTS))
    except OSError as exc:
        result["modem_error"] = exc.errno
    return result


def snapshot():
    node = Path("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0").resolve(strict=True)
    info = node.stat()
    assert stat.S_ISCHR(info.st_mode) and os.geteuid() == 0
    dev = (Path("/sys/class/tty") / node.name / "device").resolve(strict=True)
    driver = (dev/"driver").resolve(strict=True).name
    usb = next(p for p in dev.parents if (p/"idVendor").exists())
    usb_fields = {k:(usb/k).read_text().strip() for k in ("idVendor","idProduct","bcdDevice","busnum","devnum","power/runtime_status")}
    assert usb_fields["idVendor"] == "1a86" and driver == "ch341-uart"
    holders, inaccessible = [], 0
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            for entry in (proc/"fd").iterdir():
                try:
                    st = entry.stat()
                    if not stat.S_ISCHR(st.st_mode) or info.st_rdev != st.st_rdev:
                        continue
                    rec = {"pid":int(proc.name),"fd":int(entry.name),"comm":(proc/"comm").read_text().strip()}
                    holders.append(rec)
                    # pidfd_getfd duplicates the same file description without a tty open/close cycle.
                    assert platform.machine() == "x86_64"
                    pfd = os.pidfd_open(rec["pid"])
                    try:
                        lib = ctypes.CDLL(None, use_errno=True)
                        fd = lib.syscall(438,pfd,rec["fd"],0)
                        if fd < 0:
                            rec["dup_errno"] = ctypes.get_errno()
                        else:
                            try:
                                if os.fstat(fd).st_rdev == info.st_rdev:
                                    rec["config"] = tty_configuration(fd)
                            finally:
                                os.close(fd)
                    finally:
                        os.close(pfd)
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except (FileNotFoundError, ProcessLookupError):
            pass
        except PermissionError:
            inaccessible += 1
    proc_usb = Path("/proc/tty/driver/usbserial")
    port_properties = (dev/"uevent").read_text().splitlines()
    return dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),tty=node.name,
                kernel=platform.release(),driver=driver,usb=usb_fields,holders=holders,
                inaccessible_processes=inaccessible,port_properties=port_properties,
                usbserial=proc_usb.read_text().splitlines() if proc_usb.exists() else [])


if __name__=="__main__":
    print(json.dumps(snapshot()))
