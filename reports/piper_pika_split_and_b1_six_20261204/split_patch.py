"""Add an isolated, speed-only bench service to the previously verified ROS1 receiver."""
from pathlib import Path
import hashlib
import sys

original, destination = map(Path, sys.argv[1:])
source = original.read_bytes()
assert hashlib.sha256(source).hexdigest() == "a17f8ebb8117cf29e3bf4335fc005753ecf88abb20f99ebbe489fd17b28e452c"
def insert(anchor, prefix):
    global source
    assert source.count(anchor.encode()) == 1
    source = source.replace(anchor.encode(), (prefix + anchor).encode())
insert("ros::Subscriber subGripper;", "ros::ServiceServer benchSpeed;\n\t")
insert("subGripper = nh->subscribe", 'benchSpeed = nh->advertiseService("/bench/pika_speed_only", &RosOperator::benchSpeedHandler, this);\n\t\t\t')
insert("void gripperCtrlHandler(", """bool benchSpeedHandler(std_srvs::Trigger::Request&, std_srvs::Trigger::Response& out) {
        if (mitMode) return true;
        {
            std::lock_guard<std::mutex> stateLock(receiveDataMtx);
            if (!enable || status != "0x40" || voltage < 21 || voltage > 27) return true;
        }
        const auto cmd = createBinaryCommand<float>(VELOCITY_CTRL, std::vector<float>{0.2f, 0.2f});
        std::lock_guard<std::mutex> lock(serialMtx);
        if (serial && serial->is_open())
            out.success = boost::asio::write(*serial, boost::asio::buffer(cmd)) == cmd.size();
        return true;
    }
    """)
destination.write_bytes(source)
