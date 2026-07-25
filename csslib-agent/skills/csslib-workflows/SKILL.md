---
name: csslib-workflows
description: Safely acquire MP/AFLOW structures, inspect CIFs, estimate and generate constrained CSSlib spaces, select or extend datasets, and preflight, launch, monitor, cancel, or resume local/remote VASP and Quantum Espresso calculations. Use for CSSlib, chemical substitutions or vacancies, CIF-to-CSS generation, dataset sampling, MPI/SLURM, and SSH-backed jobs.
---

# CSSlib Workflows

Use the CSSlib MCP tools as a staged workflow. Treat scientific parameters and compute launches as high-consequence inputs.

## Generate a CSS

1. Call `inspect_cif` first. Show the available species, cell atom counts, ordering status, and the limitation that selection is by species rather than an individual Wyckoff subset.
2. Collect every required field below. Ask the user for each missing or ambiguous value. Never infer one from chemistry or from a nearby example:
   - existing work directory, CIF path, and result name;
   - supercell as `AxBxC`;
   - every source and target species;
   - minimum, maximum, and step in percent on the 0–100 scale;
   - percentage basis: `total_atoms` or `source_species`;
   - `fictive_atoms`, explicitly including `[]` when none;
   - Supercell symmetry tolerance;
   - worker count;
   - `constraint_mode`: explicitly `none` or `enforce`.
3. When `constraint_mode=enforce`, ask for at least one exact scientific constraint. Never derive oxidation states from the CIF or chemistry:
   - charge balance: oxidation state for every possible physical species, target net charge, and tolerance;
   - allowed compositions: exact final atom counts in the requested supercell. Fictive atoms remain in CIF/DataLoader output but are excluded from charge and final physical composition.
4. If a user writes a fractional value such as `0.05`, ask whether it means `0.05%` or `5%`. Do not convert silently.
5. Call `estimate_css_space`. Report the atom-count grid, collapsed points, constraint rejections, raw pre-symmetry upper bound, conservative disk/memory bounds, Supercell availability, risk, and `estimate_id`.
6. For `warning` or `critical`, recommend reducing the supercell/range or increasing the step. Do not call `generate_css` until the user explicitly accepts that exact estimate. Set `confirmed_large_space=true` only after that acceptance.
7. Call `generate_css` with the unchanged request and matching `estimate_id`. It must find Supercell on `PATH`; never overwrite an existing result.

## Acquire a structure

Use `download_structure` only with provider `materials_project` and a positive-integer material ID such as `mp-149`, or provider `aflow` and an AUID (`aflow:<16 lowercase hex>`); never accept a user-supplied URL. Require explicit output CIF and cache paths. The call writes a provenance sidecar and verifies cached content.

For Materials Project, tell the user to set `MP_API_KEY` outside chat and install `.[sources]`. Never ask for or expose the key. AFLOW needs no credential. Keep the sidecar beside the CIF so CSS estimates/manifests link it by checksum. After download, call `inspect_cif` before planning CSS generation.

## Build or extend a dataset

Ask for source, output, and an explicit selection policy: symmetry only, random only, symmetry then random, or all rows. For symmetry selection, require an inclusive relation (`at_least` or `at_most`) and threshold 1–230. For random selection, require the count; state the seed and keep it reproducible. For do-selection, set `append_to` to the existing selected dataset and confirm the deduplication key. Never set `overwrite_output=true` unless the user explicitly requests replacement of that exact file.

Call `build_dataset` once all fields are clear. Report source, filtered, selected, appended, duplicate, and output counts.

## Run calculations

1. Collect engine, dataset, input templates, executable, local/remote target, execution and result paths, launcher resources, worker count, `loading_files` to retrieve, and the minimum free-disk reserve (default is 1 GiB only if the user accepts it). For SLURM require partition, nodes, tasks, CPUs per task, time limit, and MPI prefix. For VASP explicitly settle POTCAR assembly, directory, and mapping. For remote work explicitly settle SFTP versus SCP.
2. Prefer SSH agent authentication. A key filename is acceptable because it is not a secret.
3. Never ask for, receive, echo, store, or place a server password/private-key passphrase in chat or tool arguments. Tell the user to set `CSSLIB_SSH_PASSWORD` or `CSSLIB_SSH_KEY_PASSPHRASE` locally in the MCP server environment. Do not display its value. Read [tool-contracts.md](references/tool-contracts.md) for the safe setup.
4. Require the server host key to exist in system `known_hosts` or the supplied `host_keys_path`. Never bypass host-key verification.
5. Call `plan_calculation` without connecting. Present dataset size, target, executable, resources, paths, authentication mode, disk reserve, and `plan_id`.
6. Call `preflight_calculation`. Present every failed/unknown check, executable path, disk result, quota warning, and live worker capacity. Do not launch unless `ready=true`.
7. Call `run_calculation` only with the matching fresh `preflight_id` and explicit confirmation of that exact plan.
8. Use `status_calculation` for progress. `cancel_calculation` and `resume_calculation` both require explicit confirmation; resume also requires a new successful preflight. Never promise cancellation for indices returned in `not_cancelled_indices`.
9. Lifecycle control is scoped to the current MCP server process. `calculation_state.pkl.gz` is a diagnostic checkpoint, not automatic cross-restart reattachment. Never relaunch unresolved `RUNNING`/`UNKNOWN` work after a server restart.

## Fail safely

On validation errors, relay the missing/conflicting fields and stop. Do not repair scientific inputs by guessing. If the CIF or dataset changes, discard the old estimate/plan/preflight ID and plan again. Read [tool-contracts.md](references/tool-contracts.md) for exact concentration, provenance, secret, preflight, and lifecycle contracts.
