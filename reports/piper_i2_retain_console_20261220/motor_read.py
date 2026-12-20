"""Read only the in-memory motor_history of the already-running Pika feedback broker."""
from stage import *
import socket, time
from collections import Counter

def inspect(s):
    sys.path.insert(0,str(s))
    from pika_usb17 import PORT
    folder=Path('/tmp')/f'pika-usb17-{os.getuid()}'
    sock=folder/(hashlib.sha256(os.fsencode(PORT)).hexdigest()[:20]+'.sock')
    assert sock.is_socket() and sock.stat().st_uid==os.getuid()
    t1=time.monotonic_ns()
    t=t1-20_000_000_000
    rows=[]
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET)as c:
        c.settimeout(2)
        c.connect(str(sock))
        while True:
            c.sendall(json.dumps(dict(op='motor_history',after=t,until=t1)).encode())
            batch=json.loads(c.recv(32768))['result']
            rows+=batch
            if len(batch)<64:break
            assert batch[-1][0]>t
            t=batch[-1][0]
    zero=[i for i,a in enumerate(rows)if a[1]==0.]
    details=[[rows[j][1:]for j in range(i-1,i+2)]for i in zero if i and i+1<len(rows)]
    result=dict(n=len(rows),zero=len(zero),duration_s=round((rows[-1][0]-rows[0][0])/1.e9,3),
                restored=sum(1 for a,b,c in details if a[1]==c[1]!=0 and b[1]==0),
                zero_moving=sum(1 for a,b,c in details if b[2]!=0),zero_current=sum(1 for a,b,c in details if b[3]!=0),
                status=dict(Counter(a[5]for a in rows)),newest_ns=rows[-1][0],source=digest(Path(__file__)))
    if '--record'in sys.argv:
        with (ROOT/'broker_private.jsonl').open('a')as f:f.write(json.dumps(result)+'\n')
    print(json.dumps([result,details[:1]]))
if __name__=='__main__':inspect(Path(sys.argv[1]))
