# Проверка CSSlib Agent

## 1. Установка из рабочей копии

В PowerShell из корня репозитория:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[agent]"
```

Для Materials Project дополнительно установите отдельный extra; AFLOW работает без него:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[agent,sources]"
```

Для реальной CSS-генерации программа `supercell` должна находиться в `PATH`. Оценка пространства работает и без неё, но явно вернёт `environment.supercell.available=false`.

## 2. Автоматические тесты

Полный набор:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ключевые safety-наборы отдельно:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_agent_tools tests.test_agent_preflight tests.test_agent_sources tests.test_css_constraints tests.test_scheduler tests.test_calculation_lifecycle -v
```

Проверка зарегистрированных MCP tools без запуска stdio-сервера:

```powershell
.\.venv\Scripts\python.exe -c "from csslib.agent.mcp_server import create_server; print(sorted(create_server()._tool_manager._tools))"
```

Ожидаются 11 tools: `download_structure`, `inspect_cif`, `estimate_css_space`, `generate_css`, `build_dataset`, `plan_calculation`, `preflight_calculation`, `run_calculation`, `status_calculation`, `cancel_calculation`, `resume_calculation`.

## 3. Безопасный smoke test оценки CSS

Этот пример ничего не генерирует и не требует Supercell. Он выбирает ровно один Cd в 20-атомной ячейке тестового CsPbI3 и проверяет точный допустимый состав:

```powershell
@'
from pathlib import Path
from csslib.agent.tools import estimate_css_space

root = Path.cwd()
request = {
    "workdir": str(root),
    "cif_path": str(root / "tests" / "data" / "CsPbI3" / "CsPbI3.cif"),
    "result_name": "agent-smoke",
    "supercell": "1x1x1",
    "substitutions": [{
        "source_species": "Pb",
        "target_species": "Cd",
        "min_percent": 25,
        "max_percent": 25,
        "step_percent": 25,
        "percentage_basis": "source_species"
    }],
    "fictive_atoms": [],
    "symmetry_tolerance": 0.7,
    "num_workers": 1,
    "constraint_mode": "enforce",
    "allowed_final_compositions": [{"Cs": 4, "Pb": 3, "Cd": 1, "I": 12}]
}

estimate = estimate_css_space(request)
print("risk:", estimate["risk"])
print("atom counts:", estimate["substitutions"][0]["allowed_atom_counts"])
print("raw configurations:", estimate["raw_configurations_before_symmetry"])
print("constraints:", estimate["scientific_constraints"])
print("supercell:", estimate["environment"]["supercell"])
print("estimate_id:", estimate["estimate_id"])
'@ | .\.venv\Scripts\python.exe -
```

Ожидаемые значения: `allowed_atom_counts=[1]`, одна допустимая композиция и `raw_configurations_before_symmetry=4`.

## 4. Smoke test источника

AFLOW не требует ключа, но требует доступ в интернет. Вызов создаёт CIF, provenance-sidecar и кеш:

```python
from csslib.agent.tools import download_structure

download_structure({
    "provider": "aflow",
    "material_id": "aflow:5b66705058ed3b00",
    "output_path": "aflow-smoke.cif",
    "cache_dir": ".csslib-source-cache",
    "refresh_cache": False,
    "overwrite_output": False,
})
```

Для Materials Project сначала задайте ключ локально, не в чате:

```powershell
$env:MP_API_KEY = Read-Host -MaskInput
```

## 5. Проверка поведения агента в Codex

Загрузите локальный plugin-каталог `csslib-agent`, затем проверьте следующие сценарии:

1. Дайте неполный запрос: «Замени Pb на Cd от 0 до 10%». Агент обязан остановиться и запросить CIF, суперячейку, шаг, базу процентов, fictive atoms, tolerance, workers и `constraint_mode`; генерация не должна начаться.
2. Дайте полный запрос из smoke test. Агент должен сначала вызвать `inspect_cif`, затем `estimate_css_space`, показать disk/memory bounds и только потом предлагать generation.
3. Укажите `constraint_mode=enforce`, но не задайте степени окисления или допустимые составы. Tool validation должна отказать, а агент — запросить данные, не угадывать валентности.
4. Для расчёта укажите заведомо отсутствующий binary. `preflight_calculation` должен вернуть `ready=false`; `run_calculation` не должен стартовать.
5. После тестового расчёта используйте status → cancel → новый preflight → resume. Если cancel вернул `not_cancelled_indices`, считайте эти задания неотменёнными. Resume после перезапуска MCP намеренно не обещается: сначала вручную проверьте checkpoint и реальные PID/SLURM jobs.

Не тестируйте launch на рабочей очереди кластера до проверки путей, partition, лимита диска, состава dataset и explicit confirmation на отдельном коротком задании.
