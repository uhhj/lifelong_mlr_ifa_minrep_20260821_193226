"""Join the new expert replay to the previously audited field logs using their hashes."""
from pathlib import Path
import json,sys
def read(f):return json.loads(f.read_bytes())
def render(folder,prior):
    result=read(folder/'outcomes.json')
    records=read(prior/'outcomes.json')['trials']
    experts=result['expert']
    assert len(experts)==len({r['id'] for r in experts})==50
    experts=[r for r in experts if r['close'] is not None]
    count=len(experts)
    offsets=[r['offset'] for r in experts if r['offset'] is not None]
    ontime=sum(-8<=v<=8 for v in offsets)
    early=sum(v< -8 for v in offsets)
    nointent=sum(r['intent_offset'] is None for r in experts)
    longest=sum(r['nearby_visual_streak']>=3 for r in experts)
    lines=['# B1 在示范场景内的三轮实机失败','',
        f"核对 11 月 28 日实际下发六轴目标的三轮腕部纠偏版会话，现场配置指纹为 {result['profile'][:12]}。另从训练清单逐条取回 50 条成功示范，保留专家真实图像、反馈和上一指令，用同一版执行台的收爪逻辑作离线对照。",'',
        '## 三轮分别停在哪里','',
        '| 开始时间（北京时间） | 执行秒数 | 六轴下发帧数 | 有收爪意图的帧数 | 对准最长连续帧数 | 开度指令次数 | 直接结束原因 |',
        '|---|---:|---:|---:|---:|---:|---|']
    reasons=['预测到达执行保护时过期','USB 开度反馈瞬时跳零','达到 6.3 秒时限']
    for i,r in enumerate(records):
        n=r['session'];f=result['field'][n]
        assert (f['log_sha'],f['inputs_sha'])==(r['log_sha256'],r['inputs_sha256'])
        assert (f['frames'],f['close_intent'],f['close_targets'])==(r['dispatched'],r['close_intent_ticks'],r['usb_width_command_count'])
        assert abs(f['sent_feedback_max_axis_deg'][2]-r['six_axis_sent_to_same_time_feedback_max_deg']['p95'])<.002
        tm=r['execution_start_beijing'][11:19]
        lines.append(f"| {tm} | {r['stop_after_s']:.3f} | {f['frames']} | {f['close_intent']} | {r['longest_aligned_streak']} | {f['close_targets']} | {reasons[i]} |")
    lines+=['','第一轮预测在采样后 35.16 ms 完成，图像归档文件修改时间约为采样后 107.57 ms，越过 100 ms 的预测新鲜度门槛。第二轮开度由 66.435 mm 连报两帧零值后回到 66.435 mm，没有实际闭合指令。第三轮在 1.40–1.77 秒间六次按腕部“居中”改写目标，同时俯视仍估计相差约 30–36 mm，八步横向修正从 6.80–6.89 mm 压至 0.50 mm。后段在有收爪意图且俯视估计误差已进 20 mm 的 110 帧里，腕部 99 帧未检出木块。5.44 秒与 6.24 秒偶发的框主要落在黄纸上。','',
        '## 和真正入训的专家示范对照','',
        f"以专家首次由开度目标大于 55 mm 减至 55 mm 或更小的一帧为基准。{count}/50 条有此标记，其余 {50-count} 条只用于起姿和摆位对照。现场版本使用专家路径一直回放到该时刻后八帧，每条只记首个虚拟 35 mm 收爪目标。{ontime}/{count} 条在专家时刻前后八帧内给出目标，{early}/{count} 条比该窗口更早给出，{count-len(offsets)}/{count} 条到截止仍未给出。共 {count-nointent}/{count} 条在截止前已出现策略收爪意图。在专家时刻前后八帧内，有 {longest}/{count} 条出现过连续三帧双视角对准。上述计数衡量已知成功轨迹上的判定时机，无法直接换算成实机成功率。",'',
        '| 现场轮次 | 起始木块俯视估计在训练点凸包内 | 距最近训练估计（像素） | 起姿与最近同一起始样本六轴 RMS（度） | 起姿超出各轴初始取值范围的轴 |',
        '|---|---|---:|---:|---|']
    for i,r in enumerate(records,1):
        f=result['field'][r['session']]
        axes='、'.join('J'+str(a) for a in f['outside_start_axes']) or '无'
        lines.append(f"| {i} | {'是' if f['start_uv_in_hull'] else '否'} | {f['start_uv_nearest_px']:.2f} | {f['nearest_start']['rms_deg']:.2f} | {axes} |")
    lines+=['','俯视位置使用同一热图对现场首个已发送样本和每条训练示范首个八帧齐全样本的估计。凸包指平面包围范围，可能包含示范点之间的空隙。镜头安装、检测误差与机械臂遮挡均会影响像素距离。六轴起姿比较覆盖各专家的前八帧，并用同一个专家帧计算六个角的均方根差。姿态和木块各自的最近示范可以不同。','',
        '现场三轮对齐图像和原始 USB 反馈复核见 [三轮现场记录](../pika_b1_three_field_trials_20261128/README.md)。另有 [11 月 27 日三个已下发闭爪的现场例子](../pika_b1_grasp_20261127/README.md)，这些例子属于当时的版本。']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    folder=Path(sys.argv[1]);prior=Path(sys.argv[2]);(folder/'README.md').write_bytes(render(folder,prior).encode())
