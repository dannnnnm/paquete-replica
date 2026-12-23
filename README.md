# Trajectory validation set (replication package)

This package checks a fixed set of 10 agent runs against their original sources. The runs come from
the [GAW-DS](https://huggingface.co/datasets/daguayo/gawDS) dataset of GitHub Agentic Workflows
(gh-aw). The validator re-reads logs and artifacts with
its own reader, not the miner's, and checks that the trajectory and result match.

The 10 runs were drawn with seed `1821733448` from the 9.297 runs the miner selected. The seed and
sample size are fixed in the script, so every run of the validator checks the same runs in the same
order.

| Repository | Run | Workflow | Engine |
|---|---|---|---|
| openvinotoolkit/openvino | 37388719244 | CI Doctor — Weekly Remediation | copilot |
| dotnet/maui | 40796388726 | Memory Leak Fixer | copilot |
| dotnet/aspnetcore | 41894498710 | ASP.NET Core Pull Request Review | copilot |
| dotnet/msbuild | 34971709509 | Flaky Test Auto-Fixer | copilot |
| aztfmod/terraform-provider-azurecaf | 38065693750 | Issue Arborist | copilot |
| z3prover/z3 | 42718453732 | Fstar NFV PR audit | copilot |
| dotnet/fsharp | 40149621867 | Repo Assist | copilot |
| dotnet/aspnetcore | 41467828303 | Issue Triage Agent for dotnet/aspnetcore | copilot |
| elastic/kibana | 41038531497 | Flaky Test Fixer | claude |
| opsmill/infrahub | 36757226923 | Issue triage labeler | claude |

## Running it

Python 3.10 or later is needed (tested on 3.12). Nothing additional needs to be installed.

```bash
python scripts/validate_trajectories.py
```



All 10 runs should pass. Failed tool calls are information about the run itself, not a fault.


## Layout


### `data/referencia`

Each of the 10 runs has its folder as it is in the dataset:

- `logs/`: the agent job log (`<n>_agent.txt`, named as in the run's log zip), which holds the
  event stream for Claude runs, and the agent artifact's `agent-stdio.log`. For Copilot runs it
  also holds the artifact files the trajectory was read from (`agent-session.jsonl`,
  `sandbox/agent/logs/process-*.log`), at their path in the artifact. A trajectory's `sources`
  names these `logs/` files. The parser and the validator still read the Copilot records from
  the agent artifact itself; the copies are byte-identical to the members of the zip.
- `artifacts/`: the run's gh-aw artifacts, as zips. The miner also unpacks the agent artifact
  into a folder next to its zip. Those folders are left out, as in the dataset: they are identical
  to the zips, and some of their paths are longer than Windows allows. The validator and the parser
  read the members straight from the zip.
- `summary/`: `gh aw audit` output, including the items the run created.
- `trajectory/`: `trajectory.json` and `trajectory_iterations.json`, the trajectory being checked.

The `actions_runs.json` files list all runs the miner selected, across 202 repositories. Only
the 10 drawn runs keep their full entries. The others are placeholders with no folder. They are there so the seed 
draws the same runs in the same order as with the full dataset.


### `data/replica`

| File | Contents |
|---|---|
| `report.html` | For each run: the check results, then every step next to the source lines it came from |
| `checks.csv` | One row per run per check: status and detail |
| `review.csv` | One row per run, with empty `verdict` and `notes` columns for a manual review |
| `sample.json` | Seed, pool size and the runs drawn, with their status and failed calls |
| `sources/<owner>/<repo>/<run id>/` | Copies of each run's source files; the checks read these copies |
| `intermediate/<owner>/<repo>/<run id>/` | For each source file, the lines holding calls, results, thoughts or final answers, as JSON lines |
| `reference builds/<owner>/<repo>/<run id>/trajectory.json` | A bare trajectory rebuilt from the intermediate files alone |

## What is checked


- **completeness, fidelity**: every tool call in the source is an action in the trajectory and
  nothing else is. Tool names, arguments and results match the source, in order.
- **pairing**: each result sits in the same step as the call it answers.
- **thoughts**: every reasoning or text block in the source shows up in some step's thought.
- **dropped-input**: source lines that couldn't be parsed, and calls with no result.
- **flattening**: `trajectory.json` is exactly the flattened `trajectory_iterations.json`.
- **output**: the trajectory's `output` matches the items the run created, and each item has a
  safe-output call behind it.
- **turns** (Claude), **copilot-source** and **cross-source**: bookkeeping checks, plus a comparison
  with the other records in the agent artifact.
- **determinism**: running the parser again reproduces the stored trajectory files exactly.
- **failed-calls**: information only. It lists which tool calls failed.

### The determinism check and `scripts/parser/`

Every check except one uses only the validator's own reader and `source_parts.py`, so it is an
independent reading of the sources. `determinism` is the exception: it runs the parser that
built the trajectories. `scripts/parser/` holds the smallest set of miner modules that make up that
parser, copied unchanged: `trajectory_extractor.py` and what it imports (`trajectory_adapters.py`,
`copilot_adapter.py`, `trajectory.py`, `extractor_logger.py`, `paths.py`). The re-extracted files go
to a temporary folder that is deleted afterwards. Nothing under `data/referencia` is written.
