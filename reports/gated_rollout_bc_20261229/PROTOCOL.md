# CADL + Rollout BC + Gating

This control asks whether cloning the actions executed on successful autonomous trajectories can replace DEBR's distributional history target when both policies have candidate gating. The comparison is against the archived full DEBR runs. No additional ungated variant or repeat of the reference policy is included.

## Design

- Run LIBERO-GOAL, then LIBERO-OBJECT. Within each suite use seeds 41, 42 and 43, with incremental Tasks 6 through 9 in order. Use the same suite checkpoint, accepted RA-Coreset manifests, valid next-action labels, IFA, old-demonstration execution supervision and training schedule.
- Use the base update on Task 6. For Tasks 7 through 9 compare base and augmented updates from the same training state on the same batches. Each block contains at most ten batches. Preserve support weighting, four history slots, the fixed denominator and retention coefficient 0.1.
- At each stage end allow ten collection attempts on initial states 20 through 29. The per-task capacity is 128 windows, with the same per-trajectory reservoir allocation. Keep only successful trajectories. Actual occupancy depends on success. Store each history with the sampled command passed to the simulator at that decision.
- Apply ordinary mixture negative log likelihood to the stored commands. Replace the distributional retention loss and its historical probe together. The added history term has no Gaussian-reference distance or historical routing term. Both current-task probes are unchanged. Accept the augmented branch only if neither current-task error rises and the weighted historical BC error strictly falls. Restore the selected full training state.
- Use up to 64 current training windows and up to eight history windows per prior task for the fixed probes. Simulation evaluations use 20 held-out initial states per seen task and stage, indices 0 through 19. Compare each episode's initial state, environment seed and noise stream with the archived full-policy reference. Each policy collects under its own successive checkpoints. Equal collection budgets do not guarantee identical trajectories.
- Report per-seed FWT, NBT, AUC, OldFinal, NewFinal and FinalAll, with the mean and sample standard deviation across seeds. The planned paired difference is DEBR minus the gated action-BC control. This tests the history target together with its matching gate metric under a shared decision rule.

## Reproducibility

The protocol specifies the dependency digests and run order. The preparation stage binds the existing private data, backbone, evaluator and reference records by digest. The public package contains no training data, model files, replay contents or server credentials. The offline checks verify inputs, log likelihood, variable-length histories and gate decisions without running optimizers or environments. The implementation stops on failed prerequisites or a failed case, with no automatic retraining or repeated formal evaluation. The per-case and aggregate verifiers check the recorded budgets, replay provenance, probe decisions and evaluation pairing.
