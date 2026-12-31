# MLR+IFA run concurrency in the original task order

Only the Random replay runs corresponding to the two local baseline rows are counted. Times are Beijing time, UTC+8. Training concurrency counts overlapping controller jobs, excluding feature preparation, evaluation and other selectors. Each training job runs a single worker on one GPU. The four stages within each run are sequential.

* Pre-Alignment (OBJECT/GOAL AUC 68.3/76.4). No overlap among the six training jobs bound by the [reproduction audit](../mlr_ifa_reproduction_audit_20261107/AUDIT.json). OBJECT 43 is the selected repeat. The two OBJECT queue logs give launch time plus elapsed time. The other four command logs give start and exit directly.
* Aligned (82.2/79.8). The [six Random cases](../debr_ex_diagnostics_20261227/cases.jsonl) match the December controller's result file hash. Peak concurrent baseline job count was two, with up to four training jobs when including RA and K-Center. The [queue](../align_controls_20261224/queue_run.py) assigns jobs to GPU 0. GOAL 42 had an interrupted segment and a successful continuation. The interrupted interval counts for concurrency only and creates no extra seed.

|Date (2026)|Suite and seeds|Controller overlap|GPU log samples during overlap|
|---|---|---|---:|
|Dec 24|GOAL 41/42|14:29:51–17:03:15|1656|
|Dec 25|OBJECT 41/42|02:04:05–02:48:31|514|
|Dec 25|OBJECT 42/43|03:02:27–05:13:27|1494|

Run `python -B check.py` to check row means and recompute interval intersections from [the timing extract](intervals.json). Aggregate GPU readings from shared jobs cannot establish per-run peak memory or isolated training speed. No training, evaluation or manuscript changes.
