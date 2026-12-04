"""Apply the complete-motor-report check to the pinned, otherwise unchanged ROS node."""
import argparse
import hashlib
from pathlib import Path


def patch(source):
    assert hashlib.sha256(source).hexdigest() == "12b2d1d054db45dd951f5285e528361d65f1e1fee6a0e63f4c394ca8f0f1f22f"
    needle = b'jsonReader.parse(str, root);'
    assert source.count(needle) == 1
    replacement = """if (!jsonReader.parse(str, root))
                            continue;
                        if (root.isMember("motor") || root.isMember("motorstatus")) {
                            const auto& m = root["motor"];
                            const auto& s = root["motorstatus"];
                            if (!m.isObject() || !s.isObject() ||
                                !m["Position"].isNumeric() || !m["Speed"].isNumeric() ||
                                !m["Current"].isNumeric() || !s["Voltage"].isNumeric() ||
                                !s["MotorTemp"].isNumeric() || !s["DriverTemp"].isNumeric() ||
                                !s["BusCurrent"].isNumeric() || !s["Status"].isString())
                                continue;
                        }"""
    return source.replace(needle, replacement.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(patch(args.original.read_bytes()))
