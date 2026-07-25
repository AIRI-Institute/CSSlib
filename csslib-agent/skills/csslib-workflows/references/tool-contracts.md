# CSSlib agent tool contracts

## Concentration semantics

Agent-facing percentages use the inclusive 0–100 scale. `total_atoms` means a percentage of all atoms in the requested supercell. `source_species` means a percentage of the substitutable source-species sites. The requested grid is `min + k * step` while the value remains at or below `max`; `max` is not added when it is off-grid. CSSlib ultimately requires integer atom counts, so several requested grid points can collapse to one achievable composition. Always show the returned `allowed_atom_counts` and `actual_percentages`.

The size estimate is the exact number of labelled substitutions before symmetry merging, not the final number of inequivalent structures. The final count cannot be known without running Supercell. Storage is a conservative uncompressed upper bound.

## Safe secret setup

Prefer an already loaded SSH agent. If an encrypted key needs a passphrase, set it in the environment that launches Codex/MCP and restart or reload the plugin:

```powershell
$env:CSSLIB_SSH_KEY_PASSPHRASE = Read-Host -MaskInput
```

For password authentication, use `CSSLIB_SSH_PASSWORD` in the same way. Never paste either value into the conversation, a JSON request, a config committed to Git, or a command-line argument. The MCP schema accepts only the fixed environment-variable names, never secret values.

## Mutation gates

- `generate_css` requires a current `estimate_id`; warning/critical estimates also require explicit confirmation.
- `build_dataset` refuses an existing output unless `overwrite_output` is explicitly true.
- `run_calculation` requires a current `plan_id` and explicit confirmation.
- CSS generation never overwrites an existing result directory.
