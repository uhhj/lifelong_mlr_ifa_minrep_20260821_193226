"""Export the offline results without expert frames or per-sample data."""
import json
from pathlib import Path
import sys

root,out=map(Path,sys.argv[1:])
report=json.loads((root/"replay.json").read_bytes())
keep=("checkpoint_sha256","field_count","chunk_count","expert_count",
      "field_online_offline_max_joint_deg","field_online_offline_max_open_mm","expert_self",
      "field_raw_open_min_mm","same_previous_expert_reference","batch_start_image_distance",
      "selected_reference_RGB_mae","batch_teacher_replay")
public={key:report[key] for key in keep}
public["first_differences"]={k:{v:z[v] for v in ("frame","sec","delta")} for k,z in report["first_differences"].items()}
public["modality_delta"]=[{k:r[k] for k in ("frame","t_s","match","mode","shift_from_field","predicted_final_with_previous_side_reference_mm")}
                        for r in report["swaps"] if (
                            (r["frame"] in (0,15,19) and r["match"]=="elapsed") or
                            (r["frame"]==117 and r["match"] in ("same_z_precontact","expert_close","expert_contact")))]
out.write_bytes((json.dumps(public,indent=2,allow_nan=False)+"\n").encode())
