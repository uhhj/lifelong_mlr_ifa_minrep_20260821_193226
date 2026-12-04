"""PTY-only ROS driver replay. No control publication, no physical device."""
import json,os,pty,signal,subprocess,time,tty
from collections import Counter
from pathlib import Path
import rospy
import rosgraph
from data_msgs.msg import Gripper

def main():
    master,slave=pty.openpty()
    tty.setraw(slave)
    port=os.ttyname(slave)
    assert port.startswith("/dev/pts/")
    rows=[]
    def receive(m):
        rows.append((time.time_ns(), m.header.stamp.to_nsec(), m.status, m.enable))
    core=subprocess.Popen(["roscore"],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    driver=None
    try:
        for _ in range(100):
            if rosgraph.is_master_online():break
            time.sleep(.05)
        rospy.init_node("passive_capture_replay",disable_signals=True)
        sub=rospy.Subscriber("/gripper/data",Gripper,receive,queue_size=50,tcp_nodelay=True)
        driver=subprocess.Popen(["/trial/official_gripper","_mit_mode:=false","_serial_port:="+port],stdout=subprocess.DEVNULL)
        end=time.monotonic()+5
        while sub.get_num_connections()!=1 and time.monotonic()<end:time.sleep(.01)
        assert sub.get_num_connections()==1
        payload=json.loads(Path("/trial/stream.json").read_bytes())
        data=payload["stream"]
        origin=time.time_ns()-data[0][0]+100_000_000
        for dt,h in data:
            time.sleep(max(0,(origin+dt-time.time_ns())/1e9))
            b=bytes.fromhex(h)
            assert os.write(master,b)==len(b)
        time.sleep(.1)
        section=[(rx-origin,stamp-origin,st,en) for rx,stamp,st,en in rows if 0<=rx-origin<=payload["off"]]
        active=[r for r in section if r[2]=="0x40" and r[3]]
        print(json.dumps(dict(ros_total=len(rows),within_enable=len(section),enabled=len(active),
            status_counts=dict(Counter(s[2] for s in section)),example=active[:2],
            max_callback_age_ms=max(((q[0]-q[1])/1e6 for q in section),default=None),
            off_ms=payload["off"]/1e6)))
    finally:
        if driver:
            driver.terminate()
            try:driver.wait(1)
            except subprocess.TimeoutExpired:driver.kill();driver.wait()
        os.killpg(core.pid,signal.SIGTERM)
        core.wait(6)
        os.close(slave);os.close(master)
if __name__=="__main__":main()
