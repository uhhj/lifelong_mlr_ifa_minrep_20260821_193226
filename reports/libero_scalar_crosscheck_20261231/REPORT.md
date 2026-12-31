# LIBERO scalar cross-check

This read-only check recomputes statistics from the archived LIBERO records for seeds 41, 42 and 43. All inputs were already in the MLR branch at commit `6ec155d1c7b603a163adb3d0a80be2d3ff2bdaa6`. No training, rollout or policy evaluation is involved. Run `python -B check.py` to verify [the saved statistics](results.json), or use `python -B check.py --print` to print the recalculation.

Each matrix has ten stage–task cells with twenty trials per cell. Acquisition is the mean of the four diagonal entries. NBT averages the acquisition score minus the mean of later scores for each of the first three tasks. AUC averages each task from acquisition onward, then gives each of the four tasks equal weight. Summary pairs contain the mean and sample standard deviation across seeds. Repeated records can occur under several archive keys and are never pooled as independent seeds.

## Original order

The aligned Random series comes from [the selector study](../debr_ex_diagnostics_20261227/per_seed.csv). DEBR is checked across the [rollout comparison](../gated_rollout_bc_20261229/final/cells.csv), [stage curves](../stage_success_curves_20261117/data/stage_task_success.csv) and [gate analyses](../main_text_figures_20261107/data/stage_task_success.csv). The AUC differences are evaluated before rounding.

|Suite|Aligned Random AUC (%)|DEBR AUC (%)|Difference (pp)|Accepted blocks|Blocks failing the retention test|
|---|---:|---:|---:|---:|---:|
|OBJECT|82.222222|86.493056|4.270833|12,375 / 27,300|3,058 / 27,300 (11.2015%)|
|GOAL|79.826389|87.256944|7.430556|9,678 / 20,100|1,530 / 20,100 (7.6119%)|

The retention counts sum the four [failure masks](../main_text_figures_20261107/data/gate_condition_patterns.csv) containing bit 4. The stage curves use standard-budget C. The cell differences use matched-budget C and ungated Q. The [archived contrast](../selector_contrasts_20261231/REPORT.md) and the [repeated selector study](../debr_ex_diagnostics_20261227/REPORT.md) have separate CADL records. The output preserves them as separate series. The selector study contains KCenter_EX only for GOAL.

The [pre-alignment selection](../random_kcenter_ra_20261109/FULL_METRICS.csv) and [weight sensitivity](../lambda_sensitivity_table_20261107/per_seed_metrics.csv) records supply seed-level metrics. The [Task 7 diagnostic](../task7_retention_diagnostic_20261230/REPORT.md) uses a single batch per method and suite–seed pair at the initial policy weights.

## Reversed order

The [reverse matrix archive](../reverse_order_main_protocol_20261110/FINAL_ANALYSIS.json) uses the original tasks 9, 8, 7 and 6. The two methods share an evaluator under the [protocol amendment](../reverse_order_main_protocol_20261110/PROTOCOL.md). Training and evaluation take separate paths in [the launcher](../reverse_order_main_protocol_20261110/run_case.py). The archived MLR inputs count all rows in each of the 24 stages across six runs. The checks inspect the archived call to the original policy loss and its final stored action target. The [input preparation code](../reverse_order_main_protocol_20261110/input_prepare_case.py) constructs explicit window-validity flags in its DEBR branch. These checks concern this archive only.
