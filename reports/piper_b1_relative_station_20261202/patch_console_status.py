"""Preserve guard startup errors and detect camera ownership before spawning."""
from pathlib import Path
import sys
from prepare_relative_choice import edit

def patch(stage,live):
    s=(live/'desktop.py').read_text()
    s=edit(s,'        self.last_data=0','        self.startup_log=None\n        self.unexpected_exit=False\n        self.last_data=0')
    s=edit(s,"        a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)",'''        try:
            with (SYNC/'recorder.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.status.set('双相机正由录制台或另一预览占用。若示范已保存，请关闭录制台窗口，再点只读预览。')
            return
        except OSError as exc:
            self.status.set(f'无法检查相机占用：{exc}')
            return
        startup_dir=WORK/'policy_runs'/'.startup'
        self.unexpected_exit=False
        a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)''')
    s=edit(s,'                self.proc=subprocess.Popen(args,pass_fds=(b.fileno(),))','''                startup_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
                self.startup_log=startup_dir/f'{time.time_ns()}-{os.getpid()}.log'
                with self.startup_log.open('xb') as startup:
                    self.proc=subprocess.Popen(args,pass_fds=(b.fileno(),),stderr=startup)''')
    s=edit(s,'    def poll(self):','''    def disconnected(self):
        motion=self.mode in ('active','pending','stopping','confirm')
        self.mode='ended'
        self.ready=False
        self.unexpected_exit=True
        self.confirm.pack_forget()
        self.status.set('执行通信中断，请现场核对停机状态并使用独立急停。' if motion else
                        '只读预览后台已退出，正在读取启动原因。')
        self.controls()

    def exit_detail(self,rc):
        detail=''
        if self.startup_log and self.startup_log.is_file():
            with self.startup_log.open('rb') as file:
                file.seek(max(0,self.startup_log.stat().st_size-8192))
                lines=file.read().decode('utf-8','replace').splitlines()
                detail=next((v.strip() for v in reversed(lines) if v.strip()),'')
            if detail:
                self.detail.set(f'后台日志　{self.startup_log}')
            elif not self.startup_log.stat().st_size:
                self.startup_log.unlink(missing_ok=True)
        if self.unexpected_exit:
            self.status.set(self.status.get()+'　'+(detail or f'后台退出码 {rc}，未返回设备诊断。'))

    def poll(self):''')
    start=s.index('            except (EOFError,OSError):\n',s.index('    def poll(self):'))
    end=s.index('        if self.proc:\n',start)
    s=s[:start]+'''            except (EOFError,OSError):
                self.disconnected()
'''+s[end:]
    s=edit(s,"            if self.proc.poll() is not None:\n                if self.link: self.link.close()",'''            rc=self.proc.poll()
            if rc is not None:
                # The last error/done packet can arrive between select() and poll().
                if self.link and self.mode!='ended':
                    try:
                        while select.select([self.link],[],[],0)[0] and self.mode!='ended':
                            self.message(receive(self.link))
                    except (EOFError,OSError):
                        pass
                    if self.mode!='ended':
                        self.disconnected()
                self.exit_detail(rc)
                if self.link: self.link.close()''')
    compile(s,'desktop.py','exec')
    (stage/'desktop.py').write_text(s)

if __name__=='__main__':
    patch(*map(Path,sys.argv[1:]))
