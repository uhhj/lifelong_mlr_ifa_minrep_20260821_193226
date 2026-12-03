"""Exercise the pinned ROS callback with an in-memory sink and inspect launch defaults."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_pika_alt_mode_20261203"))
from verify_posvel import DRIVER_SHA256, HEADER, PROBE, extract, reference_packet


CASES = [
    ("default_zero", 0, False),
    ("exact_binary", .25, True),
    ("repeat_exact", .25, False),
    ("zero_after_nonzero", 0, False),
    ("decimal_low", .2, True),
    ("repeat_decimal_low", .2, True),
    ("decimal_high", .6, True),
    ("repeat_decimal_high", .6, True),
]


def probe(source):
    body = """
};
int main() {
    Probe p;
    p.enable = true;  // Simulated enabled telemetry.
    auto msg = std::make_shared<data_msgs::Gripper>();
    msg->enable = true;
    msg->distance = .084;
    for (double v : {VALUES}) {
        p.storage.frames.clear();
        msg->header.stamp.t += 2.;
        msg->velocity = v;
        p.gripperCtrlHandler(msg);
        for (const auto& frame : p.storage.frames) {
            for (uint8_t byte : frame) std::printf("%02x", byte);
            std::printf(" ");
        }
        std::puts("");
    }
}
""".replace("VALUES", ", ".join(str(float(v)) for _, v, _ in CASES))
    code = "".join([HEADER, extract(source, "enum Send_Flag", "enum Color"), PROBE,
                    extract(source, "template<typename T>", "RosOperator(){"),
                    extract(source, "void gripperCtrlHandler(", "std::string stringToHex("),
                    extract(source, "double getDistance(double angle){", "void receiving(){"), body])
    with tempfile.TemporaryDirectory() as folder:
        main = Path(folder) / "probe.cpp"
        executable = Path(folder) / "memory_probe"
        main.write_text(code, encoding="utf-8")
        subprocess.run(["c++", "-std=gnu++17", "-Wno-narrowing", str(main), "-o", str(executable)], check=True)
        output = subprocess.check_output([str(executable)], text=True).splitlines()
    assert len(output) == len(CASES)
    results = []
    for (label, value, writes_speed), line in zip(CASES, output):
        frames = [bytes.fromhex(token) for token in line.split()]
        expected = [struct.pack("<Bff2s", 0x0d, value, value, b"\r\n")] if writes_speed else []
        assert frames == expected + [reference_packet(84)], label
        results.append(dict(case=label, message_value=value, command_bytes=[frame.hex(" ") for frame in frames]))
    return results


def audit(repo):
    package = repo / "src" / "sensor_tools"
    driver = (package / "src" / "serial_gripper_imu.cpp").read_bytes()
    assert hashlib.sha256(driver).hexdigest() == DRIVER_SHA256
    defaults = {}
    for file in sorted((package / "launch").glob("*gripper.launch")):
        args = {a.get("name"): a.get("default") for a in ET.parse(file).getroot().findall("arg")}
        assert not any("speed" in key or "velocity" in key for key in args)
        defaults[file.name] = {k: args[k] for k in ("ctrl_rate", "mit_mode", "motor_current_limit")}
    assert len(defaults) == 3
    source = driver.decode("utf-8")
    assert "velocity = -1;" in source and "msg->velocity != 0 && msg->velocity != velocity" in source
    return dict(driver_sha256=DRIVER_SHA256, launch=defaults, memory_cases_at_84_mm=probe(source),
                hardware_trials=0, hardware_velocity_bound_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pika_ros", type=Path)
    print(json.dumps(audit(parser.parse_args().pika_ros), indent=2, sort_keys=True))
