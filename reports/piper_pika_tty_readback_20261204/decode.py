"""Recompute the serial comparison from the three saved, read-only observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def decode(owner, chip, tty):
    assert owner["tty"] == tty["port_name"] == "ttyUSB0"
    assert not owner["holders"] and not owner["inaccessible_processes"]
    assert tty["identity"] == "ttyUSB/188/0" and tty["tty_present"] == 0
    regs = {k:bytes.fromhex(v["data"]) for k,v in chip["chip_reads"].items()}
    assert all(len(v) == 2 for v in regs.values())
    prescaler, divider = regs["baud"]
    ps, fact = prescaler & 3, (prescaler >> 2) & 1
    rate = 48_000_000 / (2 ** (12 - 3*ps - fact) * (256-divider))
    line = regs["line_control"][0]
    assert regs["bridge_version"][0] == tty["chip_version"] >= 0x30
    assert line == tty["chip_lcr"]
    # Linux x86_64 termbits and ch341 output-state bits.
    cf, inf = tty["cflag"], tty["iflag"]
    return dict(input_baud=tty["ispeed"], output_baud=tty["ospeed"], driver_baud=tty["chip_baud"],
                divider_nominal_bps=round(rate,2), tty_data_bits=5+((cf>>4)&3),
                chip_data_bits=5+(line&3), tty_parity_enabled=bool(cf&0x100),
                chip_parity_enabled=bool(line&8), tty_stop_bits=2 if cf&0x40 else 1,
                chip_stop_bits=2 if line&4 else 1, tty_crtscts=bool(cf&0x80000000),
                tty_ixon=bool(inf&0x400), tty_ixoff=bool(inf&0x1000), tty_ixany=bool(inf&0x800),
                tty_hupcl=bool(cf&0x400), chip_flow_register=regs["flow_register"].hex(),
                driver_dtr_asserted=bool(tty["chip_mcr"]&0x20), driver_rts_asserted=bool(tty["chip_mcr"]&0x40))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    args=ap.parse_args()
    files=("tty_snapshot.json","ch341_snapshot.json","tty_saved.json")
    data=[(args.directory/name).read_bytes() for name in files]
    owner, chip, tty = map(json.loads, data)
    print(json.dumps(dict(owner=owner, adapter=chip, saved=tty, decoded=decode(owner,chip,tty),
                          observation_hashes={n:sha256(d).hexdigest() for n,d in zip(files,data)}),indent=2))
