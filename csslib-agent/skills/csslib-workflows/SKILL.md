---
name: csslib-workflows
description: Safely inspect CIF structures, estimate and generate complete CSSlib configuration spaces, select or extend structure datasets by randomness or space-group threshold, and plan or launch local/remote VASP or Quantum Espresso calculations. Use for CSSlib, chemical substitution spaces, CIF-to-CSS generation, CSS dataset sampling, active-learning do-selection, MPI/SLURM calculations, or SSH-backed CSSlib jobs.
---

# CSSlib Workflows

Use the CSSlib MCP tools as a staged workflow. Treat scientific parameters and compute launches as high-consequence inputs.

## Generate a CSS

1. Call `inspect_cif` first. Show the available species, cell atom counts, ordering status, and the limitation that selection is by species rather than an individual Wyckoff subset.
2. Collect every required field below. Ask the user for each missing or ambiguous value. Never infer one from chemistry or from a nearby example:
   - CIF path and result name;
   - supercell as `AxBxC`;
   - every source and target species;
   - minimum, maximum, and step in percent on the 0–100 scale;
   - percentage basis: `total_atoms` or `source_species`;
   - `fictive_atoms`, explicitly including `[]` when none;
   - Supercell symmetry tolerance;
   - worker count.
3. If a user writes a fractional value such as `0.05`, ask whether it means `0.05%` or `5%`. Do not convert silently.
4. Call `estimate_css_space`. Report the exact atom-count grid, collapsed/unreachable percentage points, raw pre-symmetry upper bound, estimated storage upper bound, risk, and `estimate_id`.
5. For `warning` or `critical`, recommend reducing the supercell/range or increasing the step. Do not call `generate_css` until the user explicitly accepts that exact estimate. Set `confirmed_large_space=true` only after that acceptance.
6. Call `generate_css` with the unchanged request and matching `estimate_id`. Never overwrite an existing result; ask for a new result name.

## Build or extend a dataset

Ask for source, output, and selection method. For symmetry selection, require an inclusive relation (`at_least` or `at_most`) and threshold 1–230. For random selection, require the count; state the seed and keep it reproducible. For do-selection, set `append_to` to the existing selected dataset and confirm the deduplication key. Never set `overwrite_output=true` unless the user explicitly requests replacement of that exact file.

Call `build_dataset` once all fields are clear. Report source, filtered, selected, appended, duplicate, and output counts.

## Run calculations

1. Collect engine, dataset, input templates, executable, local/remote target, execution and result paths, launcher resources, worker count, and output files to retrieve. For SLURM require partition, nodes, tasks, CPUs per task, and time limit.
2. Prefer SSH agent authentication. A key filename is acceptable because it is not a secret.
3. Never ask for, receive, echo, store, or place a server password/private-key passphrase in chat or tool arguments. Tell the user to set `CSSLIB_SSH_PASSWORD` or `CSSLIB_SSH_KEY_PASSPHRASE` locally in the MCP server environment. Do not display its value. Read [tool-contracts.md](references/tool-contracts.md) for the safe setup.
4. Require the server host key to exist in system `known_hosts` or the supplied `host_keys_path`. Never bypass host-key verification.
5. Call `plan_calculation` without connecting. Present dataset size, target, executable, resources, paths, authentication mode, and `plan_id`.
6. Call `run_calculation` only after explicit confirmation of that exact plan. Never force-restart running/unknown jobs.

## Unsupported acquisition

Materials Project and AFLOW download is intentionally deferred. Do not invent a download tool or claim data was fetched. Ask for a local CIF until a dedicated provenance-aware acquisition call is implemented.

## Fail safely

On validation errors, relay the missing/conflicting fields and stop. Do not repair scientific inputs by guessing. If the CIF or dataset changes, discard the old estimate/plan ID and plan again.
