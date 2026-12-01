"""Read-only check of the recorded CAN-window summary."""

from datetime import datetime
import json
from pathlib import Path


folder = Path(__file__).resolve().parent
record = json.loads((folder / 'evidence.json').read_bytes())
can = record['can']
flags = can['status_hex']
assert len(flags) == 1 and all(bytes.fromhex(status)[1] == 1 for status in flags)
assert len(can['motor_low_speed']) == 6
assert all(list(motor['flags']) == ['40'] for motor in can['motor_low_speed'].values())
assert len(can['position_mdeg']) == 6 and all(lo == hi for lo, hi in can['position_mdeg'])
assert all(number == 5000 for number in can['joint_feedback_frames'].values())
assert not any((can['standard_command_frames'], can['error_frames'], can['link_delta']['tx_packets']))
assert (datetime.fromisoformat(can['end']) - datetime.fromisoformat(can['start'])).total_seconds() >= 25
assert can['motor_high_speed']['4']['nonzero_speed'] == 50
assert can['motor_high_speed']['4']['encoder_raw'] == [-28, -27]
assert len(record['overhead_snapshots']) == 3 and all(len(item['sha256']) == 64 for item in record['overhead_snapshots'])
print('PASS: six unchanged joint ranges, controller STOP, six drive-enable flags, zero transmitted packets')
