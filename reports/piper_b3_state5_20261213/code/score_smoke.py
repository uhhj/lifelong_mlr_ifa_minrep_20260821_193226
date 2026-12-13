from runner import GROUPS, launch, read, ROOT, log
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(lambda g: launch(g, "eval_smoke"), GROUPS))
assert all(read(ROOT / "variants" / g / "smoke/eval_pass.json")["passed"] for g in GROUPS)
log("score_smoke_complete")
