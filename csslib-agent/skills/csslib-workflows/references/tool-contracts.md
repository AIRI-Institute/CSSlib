# CSSlib agent tool contracts

## Concentration semantics

Agent-facing percentages use the inclusive 0–100 scale. `total_atoms` means a percentage of all atoms in the requested supercell. `source_species` means a percentage of the substitutable source-species sites. The requested grid is `min + k * step` while the value remains at or below `max`; `max` is not added when it is off-grid. CSSlib ultimately requires integer atom counts, so several requested grid points can collapse to one achievable composition. Always show the returned `allowed_atom_counts` and `actual_percentages`.

The size estimate is the exact number of labelled substitutions before symmetry merging, not the final number of inequivalent structures. The final count cannot be known without running Supercell. Storage and Python planning memory are conservative upper bounds. A missing Supercell binary is reported by estimation and blocks generation before the agent writes its config.

## Scientific constraints

`constraint_mode` is mandatory. `none` is an explicit user decision, not a default inferred by the agent. `enforce` requires charge data, an allowed-composition whitelist, or both.

Charge balance requires `oxidation_states` for every physical species that can occur, `target_net_charge`, and `charge_tolerance`. Never derive these values from pymatgen, the CIF, or common valences. `allowed_final_compositions` contains exact atom counts in the requested supercell; omitted species have count zero. Fictive atoms stay in CIF/DataLoader structures but are excluded from charge and physical-composition matching.

## Structure acquisition and provenance

`download_structure` accepts only a provider plus a validated MP material ID or AFLOW AUID. It never accepts arbitrary URLs. It writes a normalized CIF and `<name>.cif.provenance.json` as a rollback-protected pair, plus a content-addressed cache. Keep `refresh_cache=false` for reproducibility; use true only when the user requests a provider refresh or a cache-integrity error requires it. Do not overwrite an output unless the user explicitly approves that exact destination.

Materials Project reads only `MP_API_KEY` from the MCP environment. Set it outside chat, then restart or reload the plugin:

```powershell
$env:MP_API_KEY = Read-Host -MaskInput
```

AFLOW is credential-free. Preserve the provenance sidecar with downstream datasets and calculations.

## Safe SSH secret setup

Prefer an already loaded SSH agent. If an encrypted key needs a passphrase, set it in the environment that launches Codex/MCP and restart or reload the plugin:

```powershell
$env:CSSLIB_SSH_KEY_PASSPHRASE = Read-Host -MaskInput
```

For password authentication, use `CSSLIB_SSH_PASSWORD` in the same way. Never paste either value into the conversation, a JSON request, a config committed to Git, or a command-line argument. The MCP schema accepts only fixed environment-variable names, never secret values.

## Calculation preflight and lifecycle

`plan_calculation` is offline and fingerprints dataset, input-template, and POTCAR content with SHA-256. `preflight_calculation` then connects when needed and checks the exact launcher and simulation binary, local/remote free disk, best-effort user filesystem quota, Quantum Espresso parser support, and current scheduler capacity. Unknown quota is a visible warning; a missing executable, insufficient disk reserve, or explicit zero scheduler capacity is fatal. `run_calculation` repeats content validation and live checks immediately before launch and accepts only a successful preflight less than 15 minutes old.

Status, cancel, and resume use the original in-memory Calculator. Cancel can fail for individual jobs; report `not_cancelled_indices` and do not describe those jobs as cancelled. Resume accepts only cancelled jobs (or failed jobs when `retry_failed=true`), requires a new preflight and confirmation, and refuses unresolved RUNNING/UNKNOWN work. The atomic `calculation_state.pkl.gz` checkpoint supports diagnosis/manual recovery but is not automatic reattachment after an MCP restart.

## Mutation gates

- `generate_css` requires a current `estimate_id`; warning/critical estimates also require explicit confirmation.
- `build_dataset` refuses an existing output unless `overwrite_output` is explicitly true.
- `run_calculation` requires current `plan_id` and `preflight_id` values plus explicit confirmation.
- `cancel_calculation` and `resume_calculation` require explicit confirmation; resume also requires a fresh, unused `preflight_id`.
- CSS generation never overwrites an existing result directory.
