"""Offline byte journal and forensic decoder. Independent safety events remain visible."""
from inputs import *
from pika17_guard.boundary import motor_events,impossible_fields,width
from pika_limits import PIKA_MAX_WIDTH_MM
import hashlib,struct

class Journal:
    def __init__(self,sink):
        self.sink=sink
        self.pending=bytearray()
        self.history=collections.deque(maxlen=64)
        self.status=None

    def feed(self,stamp,packet):
        # Journal each read BEFORE parsing. Preserve chunk boundaries and timestamps.
        self.sink.write(struct.pack('<QI',stamp,len(packet))+packet)
        self.pending.extend(packet)
        for event in motor_events(self.pending):
            if not isinstance(event,dict):
                yield dict(kind=event.kind,observation_mm=None,raw=event.decoded)
                continue
            mot=event['motor']
            driver=event['motorstatus']
            invalid=impossible_fields(event,self.status)
            hi=int(mot['Current'])
            wordmatch=[stamp-t for t,speed in self.history
                       if struct.unpack('<II',struct.pack('<d',float(speed)))[1]==hi]
            original=width(mot['Position'])
            outside=not 0<=original<=PIKA_MAX_WIDTH_MM
            # Do not write a replacement width or convert corrupt telemetry to a valid sample.
            suspect='Current' in invalid.get('motor',set()) or 'Position' in invalid.get('motor',set())
            out=dict(kind='mixed_fields' if suspect else 'decoded',
                     original_mm=original,observation_mm=None if suspect or outside else original,
                     invalid={k:sorted(v) for k,v in invalid.items()},word_age_ns=wordmatch if suspect else [],
                     original_range_fault=outside,driver=driver,raw=event)
            if not suspect:self.history.append((stamp,mot['Speed']))
            self.status=driver
            yield out

def chunks(buf):
    import io
    reader=io.BytesIO(buf)
    while header:=reader.read(12):
        t,n=struct.unpack('<QI',header)
        packet=reader.read(n)
        assert len(packet)==n
        yield t,packet

def pack(r):
    stamp,mm,angle,speed,current,status,voltage,bus,dt,mt=r
    return json.dumps(dict(motor=dict(Position=angle,Speed=speed,Current=current),
        motorstatus=dict(Voltage=voltage,BusCurrent=bus,DriverTemp=dt,MotorTemp=mt,Status=hex(status)))).encode()+b'\n'

if __name__=='__main__':
    from io import BytesIO
    results=[]
    for k,f in enumerate(files):
        rows_motor=rd(f.with_suffix('')/'pika_motor_history.json')['rows']
        payload=b''.join(pack(row) for row in rows_motor)
        raw=BytesIO()
        j=Journal(raw)
        events=[]
        for row in rows_motor:events.extend(j.feed(row[0],pack(row)))
        assert len(events)==len(rows_motor)
        assert b''.join(buf for _,buf in chunks(raw.getvalue()))==payload
        assert max(abs(e['original_mm']-v[1]) for e,v in zip(events,rows_motor))<1e-5
        err=[i for i,e in enumerate(events) if e['observation_mm'] is None]
        for size in (23,275,4096):
            m=Journal(BytesIO())
            data=[e for i in range(0,len(payload),size) for e in m.feed(i,payload[i:i+size])]
            assert [(e['kind'],e['observation_mm'],e['original_range_fault']) for e in data]==[
                   (e['kind'],e['observation_mm'],e['original_range_fault']) for e in events]
        rec=dict(count=len(events),anomalies=err,sha256_reencoded=hashlib.sha256(payload).hexdigest())
        if err:
            e=events[err[0]]
            assert e['original_range_fault'] and e['observation_mm'] is None
            rec.update(original_mm=e['original_mm'],driver_status=e['driver']['Status'],
                    current=e['raw']['motor']['Current'],word_age_ns=e['word_age_ns'],
                    original_range_fault=e['original_range_fault'],inferred_width=None)
        results.append(rec)
    assert [len(x['anomalies']) for x in results]==[0,0,1,0]
    # An in-range, otherwise plausible packet cannot mask an independent driver flag.
    sample=rows_motor[0].copy()
    sample[5]=0x80
    test=next(Journal(BytesIO()).feed(0,pack(sample)))
    assert test['driver']['Status']=='0x80'
    save('usb_audit.json',dict(source='reencoded motor history, not original bytes',results=results,
         driver_flag_preserved=True,chunk_sizes=[23,275,4096],hardware_commands=0))
