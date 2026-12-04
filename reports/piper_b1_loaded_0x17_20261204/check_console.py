"""Exercise Session.prediction with archived seven-axis inputs. Only preview is used."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import runner


class NoDevice:
    def __getattr__(self, name):
        raise AssertionError(f"unexpected actuator access: {name}")


def main(log_path, expected_path):
    rows = [json.loads(line) for line in Path(log_path).open()]
    expected = json.loads(Path(expected_path).read_text())["field"]
    logs = []
    session = runner.Session(SimpleNamespace(active=False), NoDevice(), logs.append, 0,
                             profile=rows[0]["policy"])
    for record in rows:
        if record.get("event") != "prediction" or record.get("mode") != "execute":
            continue
        msg = {key: record[key] for key in ("stamp", "p", "q", "full")}
        assert msg["p"][6] == record["ode_raw_target"][6]
        session.requested = msg["stamp"]
        session.prediction(msg, msg["stamp"] + 1)
    assert len(logs) == 448 and all(row["mode"] == "preview" for row in logs)
    assert all(row["pika_17_preview"]["ready"] for row in logs)
    first = logs[0]["stamp"]
    edges = [[round((row["stamp"]-first)/1e9, 3), row["pika_17_preview"]["virtual_goal_mm"]]
             for row in logs if row["pika_17_preview"]["virtual_goal_mm"] is not None]
    assert edges == expected
    print(json.dumps(dict(predictions=len(logs),virtual_edges=edges,device_accesses=0)))


if __name__ == "__main__":
    main(*sys.argv[1:])
