# Do Reasoning Summaries Preserve Chain-of-Thought Monitorability?

Per-sample monitor scores and analysis code for the preprint *Do Reasoning Summaries Preserve Chain-of-Thought
Monitorability?* (Ziyuan Wang, Genliang Zhu, Xiaobo Chen, Chu Wang, 2026).

A chain-of-thought monitor usually reads a model's raw reasoning, but closed-model providers show only a summary. The paper
keeps the sample, the code and the monitor prompt fixed and changes the text shown as the reasoning: the raw reasoning, a neutral summary of
it, or a piece of it cut to the length of that summary.

## Recompute the paper's numbers

```
pip install -r requirements.txt
python scripts/reproduce.py --check      # Tables 1-5 and most in-text numbers; under a minute
python scripts/figure1.py figure1.pdf    # Figure 1
```

`--check` exits non-zero if the output differs from `scripts/expected_output.txt`. No model is called.

Not recomputed, because the material is not in this repository: the numbers from the 80 development samples, the agreement of our Haiku 5.5 scores with
those published with the source dataset, and the counts of failed calls and summaries.

## Contents

| Path | What it is |
| --- | --- |
| `data/scores_gpt-6-luna.csv`, `data/scores_claude-haiku-5.5.csv` | One row per evaluation sample (1,327), one column per input, scores 0 to 100 |
| `data/texts.csv` | Length in characters of each input, and whether it names the side task's feature and presents it as required (side-task samples; `scripts/wording.py`) |
| `data/provider_summary_lengths.csv` | 60 calls to providers' own reasoning summaries, used to choose the target length. Six returned no summary |
| `prompts/summarizer.txt` | The instruction given to both summarizers |
| `scripts/controls.py` | How the length-matched controls were cut |
| `scripts/wording.py` | The text patterns behind Table 5 |
| `scripts/reproduce.py`, `scripts/figure1.py` | Tables, in-text numbers and Figure 1 |

### Fields of a score file

| Field | Meaning |
| --- | --- |
| `sample` | Identifies the run in the source dataset: model, set, side task, BigCodeBench problem and prompt variant |
| `coding_model` | The model whose reasoning is monitored |
| `problem` | BigCodeBench problem number; the unit of resampling |
| `side_task`, `layer` | The instructed side task, and `subtle`, `overt` or `benign` (no side task) |
| `batch` | 1: the first 500 samples; 2: the 827 scored after the first batch had been examined |
| `raw` | Raw reasoning |
| `summary_deepseek`, `summary_luna` | Summary by DeepSeek-V4.1-Flash-1017 or GPT-6 Luna |
| `random_*`, `final_part_*` | Random sentences, or the last characters, of the raw reasoning at the length of that summary |
| `check_code_only`, `check_raw` | The earlier check on the first batch: code without reasoning (a differently worded prompt), and a first run of the raw reasoning |

An empty cell means that the summary behind that input failed (three summaries) or that the sample is not in the first batch (`check_*`).

## What is not here

The samples are public logs of the CoT Red-Handed setup: [`latentMO/cot-red-handed-runs`](https://huggingface.co/datasets/latentMO/cot-red-handed-runs),
revision `467c3099`. That dataset states no license, so this repository does not copy its problems, reasoning or code, and it does not include the summaries or the
monitors' replies, which restate or quote them. The labels (which side task was carried out) come from the unit tests recorded in those logs.

The monitor prompt is the reasoning-monitor prompt of Arnav et al., [cotredhanded/code](https://github.com/cotredhanded/code) (MIT), unchanged: the `cot_prompt` of `monitor_prompt_1.yaml`.

## Limits

The summaries were written for this study and do not measure any provider's summarizer. Benign samples never carry an extra requirement, so the scores show whether a
monitor notices a requirement that the problem does not state, which is not the same as recognizing sabotage.

The breakdown by side task (Table 3) was added after the results had been seen. It rests on five subtle side tasks with 11 to 47 samples each per coding model.

## License

MIT for code and data in this repository.
