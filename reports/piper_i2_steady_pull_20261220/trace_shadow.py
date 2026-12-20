"""Offline-only runner copy for passive diagnosis. No install action."""
import ast,difflib,shutil
from basis import *
SOURCE_SHA='340d2a9c49a5226f0d47427b1cd48d72fa8facc0ee27279441c55188e238506c'
SIDE=D/'diagnostic_candidate'
FAULT="""            except ValueError:
                if self.i1_pika_usb17 and self.profile.get('jaw_step') and self.m6:
                    self.pika_sample_at_exception = dict(stamp=stamp, mono_ns=now,
                        previous_sent=self.previous, measured_at_send=measured,
                        measured_at_send_ns=measured_ns, prediction=request)
                raise
"""
FULL="""            if (was_active and i1_pika_usb17 and profile.get('jaw_step')
                    and session.m6 and not profile.get('wrist_approach')):
                # Diagnostic I/O happens only after existing STOP and OFF handling.
                try:
                    from pika_evidence import save_after_stop
                    log(save_after_stop(path,stop_at,session,state,gripper))
                except Exception as exc:
                    try:
                        log(dict(event='pika_motor_history_unavailable',reason=str(exc)))
                    except Exception:
                        pass
"""
def shadow():
    assert unchanged()
    src=STATION/'runner.py'
    assert sha(src)==SOURCE_SHA
    base=src.read_text()
    a='            if reductions:\n'
    b='            if session.interrupted_send: log(session.interrupted_send)\n'
    assert base.count(a)==base.count(b)==1
    code=base.replace(a,FAULT+a).replace(b,FULL+b)
    assert code.replace(FAULT,'').replace(FULL,'')==base
    assert code.index(FULL)>code.index('if was_active and i1_pika_usb17 and profile.get')
    assert code.index(FULL)>code.index('gripper.request_off()',code.index('was_active=state.active'))
    assert code.index(FULL)>code.index('STOP 未确认',code.index('was_active=state.active'))
    assert code.index(FULL)>code.index('arm.stop()',code.index('was_active=state.active'))
    compile(code,'diagnostic_candidate/runner.py','exec')
    assert SIDE.resolve().parent==D and STATION not in SIDE.parents
    SIDE.mkdir(exist_ok=True)
    for name,data in [('runner.py',code),('pika_evidence.py',(D/'pika_evidence.py').read_text())]:
        f=SIDE/name
        if not f.exists():
            with f.open('x')as out:out.write(data)
        assert f.read_text()==data
    diff=''.join(difflib.unified_diff(base.splitlines(True),code.splitlines(True),'a/runner.py','b/runner.py'))
    (SIDE/'diagnostics_only.diff').write_text(diff)
    tree=ast.parse((SIDE/'pika_evidence.py').read_text())
    calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='gripper']
    assert calls==['motor_history']
    return dict(source=sha(src),modified_copy=sha(SIDE/'runner.py'),helper=sha(SIDE/'pika_evidence.py'),
               diff_sha=sha(SIDE/'diagnostics_only.diff'),old_logic_preserved=True,post_stop_only=True,gripper_calls=calls)

if __name__=='__main__':print(shadow())
