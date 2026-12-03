"""Compile pinned Pika ROS callback against an in-memory serial sink. No hardware I/O."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

DRIVER_SHA256 = "12b2d1d054db45dd951f5285e528361d65f1e1fee6a0e63f4c394ca8f0f1f22f"
WIDTHS = (55.0, 52.5, 60.0, 40.0, 60.0)
FIXTURE_VELOCITY = 0.25

HEADER = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <vector>
struct Sink {
    std::vector<std::vector<uint8_t>> frames;
    bool is_open() const { return true; }
};
namespace boost { namespace asio {
const std::vector<uint8_t>& buffer(const std::vector<uint8_t>& bytes) { return bytes; }
void write(Sink& sink, const std::vector<uint8_t>& bytes) { sink.frames.push_back(bytes); }
}}
namespace data_msgs {
struct Gripper {
    using ConstPtr = std::shared_ptr<const Gripper>;
    struct Header { struct Stamp {
        double t = 0.;
        double toSec() const { return t; }
    } stamp; } header;
    double angle=0., distance=0., effort=0., velocity=0.;
    bool enable=false, set_zero=false;
};
}
"""
PROBE = r"""
struct Probe {
    std::mutex receiveDataMtx, serialMtx;
    Sink storage;
    Sink* serial = &storage;
    bool enable=false, mitMode=false;
    float ctrlFreq=0.02f, effort=-1.f, velocity=-1.f, angle=0.f, motorCurrent=0.f, lastCommandAngle=-1.f;
"""
MAIN = r"""
};
int main() {
    Probe p;
    auto m=std::make_shared<data_msgs::Gripper>();
    m->enable=true;
    m->distance=.055;
    m->velocity=.25;  // An encoding fixture, never applied to a device.
    m->header.stamp.t=1.;
    p.gripperCtrlHandler(m);
    p.enable=true;   // Simulated enabled feedback before the next command.
    for (int round=0; round<30; ++round) {
        for (double mm: {55.,52.5,60.,40.,60.}) {
            m->header.stamp.t+=2.;
            m->distance=mm/1000.;
            p.gripperCtrlHandler(m);
        }
    }
    m->header.stamp.t+=2.;
    m->enable=false;
    p.gripperCtrlHandler(m);
    for (const auto& frame: p.storage.frames) {
        for (uint8_t byte: frame) std::printf("%02x",byte);
        std::printf("\n");
    }
}
"""

def extract(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a)]

def width_from_angle(rad):
    def distance(theta):
        a = math.radians(180.0-43.99)-theta
        return .0325*math.cos(a)+math.sqrt(.058**2-(.0325*math.sin(a)-.01456)**2)
    return 2000*(distance(rad)-distance(0.))

def reference_packet(mm):
    # Match the ROS callback's float distance and sqrtf32 before narrowing the final angle.
    def f32(x):
        return struct.unpack("<f",struct.pack("<f",x))[0]
    def distance(theta):
        a=math.radians(180.0-43.99)-theta
        squared=.058**2-(.0325*math.sin(a)-.01456)**2
        return f32(math.sqrt(f32(squared)))+.0325*math.cos(a)
    requested=distance(0.)+f32(mm/1000.)/2.
    left,right=0.,math.pi
    for _ in range(1000):
        mid=(left+right)/2
        actual=distance(mid)
        if abs(actual-requested)<1e-6:
            return struct.pack("<Bf2s",0x17,mid,b"\r\n")
        if actual<requested:
            left=mid
        else:
            right=mid
    raise ArithmeticError("angle did not converge")

def run(source):
    blob=source.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=DRIVER_SHA256:
        raise ValueError("Driver source does not match the audited upstream revision")
    text=blob.decode("utf-8")
    fixture = "".join([HEADER,extract(text,"enum Send_Flag","enum Color"),PROBE,
                    extract(text,"template<typename T>","RosOperator(){"),
                    extract(text,"void gripperCtrlHandler(","std::string stringToHex("),
                    extract(text,"double getDistance(double angle){","void receiving(){"), MAIN])
    with tempfile.TemporaryDirectory() as folder:
        main=Path(folder)/"probe.cpp"
        executable=Path(folder)/"memory_probe"
        main.write_text(fixture,encoding="utf-8")
        subprocess.run(["c++","-std=gnu++17","-Wno-narrowing",str(main),"-o",str(executable)],check=True)
        frames=[bytes.fromhex(s) for s in subprocess.check_output([str(executable)],text=True).splitlines()]
    codes=[b[0] for b in frames]
    assert codes==[0x0b,0x0d]+[0x17]*150+[0x0a]
    assert frames[0]==struct.pack("<Bf2s",0x0b,0.,b"\r\n")
    assert frames[-1]==struct.pack("<Bf2s",0x0a,0.,b"\r\n")
    assert frames[1]==struct.pack("<Bff2s",0x0d,FIXTURE_VELOCITY,FIXTURE_VELOCITY,b"\r\n")
    decoded={}
    for i,packet in enumerate(frames[2:-1]):
        width=WIDTHS[i%len(WIDTHS)]
        cmd,rad,tail=struct.unpack("<Bf2s",packet)
        assert cmd==0x17 and tail==b"\r\n" and abs(width_from_angle(rad)-width)<.003
        assert packet==reference_packet(width)
        assert decoded.get(width,{}).get("hex",packet.hex())==packet.hex()
        decoded[width]=dict(hex=packet.hex(), angle_rad=rad, decoded_mm=round(width_from_angle(rad),5))
    return dict(driver_sha256=DRIVER_SHA256, upstream_commit="1ec77880011af608f7f6af8d3c0e7c163b300984",
                callback="/gripper/ctrl", simulated_enabled_feedback=True, physical_writes=0,
                standalone_mode_switch_frames=0, enable_frame=frames[0].hex(), disable_frame=frames[-1].hex(),
                velocity_test_number=FIXTURE_VELOCITY, velocity_frame=frames[1].hex(), physical_velocity_bound_verified=False,
                counts={f"0x{c:02x}":codes.count(c) for c in sorted(set(codes))},
                positions=decoded, independent_position_byte_matches=150, offline_cycles=30, physical_cycles=0)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("serial_gripper_imu_cpp",type=Path)
    print(json.dumps(run(parser.parse_args().serial_gripper_imu_cpp),indent=2))
