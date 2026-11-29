# Audit of LLM-driven difficulty decisions and feedback: data and code

This repository accompanies the manuscript "Rule Conformity, Decision Stability and Feedback Accuracy of an LLM-Driven Adaptive Learning Application for Children with Dyslexia: A Field and Replay Study". The name of the application is replaced with `[APP]` for anonymous review.

## Contents

| Path | Description |
| --- | --- |
| `code/replay.py` | Script that builds the replay inputs and sends them to the model under conditions C1 to C4 |
| `code/analysis.py` | Script that reproduces the results reported for RQ1, RQ2 and RQ3 |
| `prompts/prompt_original_template.txt` | Original field prompt (Malay), with placeholders |
| `prompts/prompt_revised_template.txt` | Revised prompt (Malay), with placeholders |
| `prompts/example_prompt_*_P01_M2.txt` | Both prompts filled in for one input |
| `data/replay/inputs.jsonl` | The 112 reconstructed field inputs, one per child and mission, with the field decision |
| `data/replay/replay_results.jsonl` | All 1,729 successful replay calls, with full prompt and raw response |
| `data/coding/coding_coderA.xlsx` | First coder: all 756 replay messages and 28 field messages |
| `data/coding/coding_coderB.xlsx` | Second coder: 192 replay messages and 28 field messages |
| `data/coding/coding_key.xlsx` | Maps each coded replay item to its condition, input and call |
| `data/coding/coding_final.csv` | Final codes for all 784 messages after disagreements were resolved |

## Replay conditions

| Condition | Prompt | Temperature | Inputs |
| --- | --- | --- | --- |
| C1 | Original | 0.4 | 112 |
| C2 | Original | 0 | 14 conflicting |
| C3 | Revised | 0.4 | 112 |
| C4 | Revised | 0 | 14 conflicting |

Model: `gemini-3.1-flash-lite` through the Gemini Developer API, November 2026.

In `replay_results.jsonl`, the field `main_analysis` is `true` for the first five successful calls in time order for each input and condition (1,260 calls). All other calls were used only in the sensitivity analysis.

## Reproducing the results

```
pip install scipy openpyxl
python code/analysis.py
```

Re-running the replay itself requires a Gemini API key (`GEMINI_API_KEY`) and `pip install google-genai`. The command `python code/replay.py build` needs the original field logs, which are not shared (see below); the reconstructed inputs are provided in `data/replay/inputs.jsonl` instead.

## Coding scheme

| Code | Meaning |
| --- | --- |
| T1 | Describes an activity the mission did not involve, such as reading, saying or writing |
| T2 | Refers to content from another mission |
| P1 | Contradicts the logged performance |
| P2 | Tone mismatched to the performance |

The two disagreements between coders (L16 and R352) were resolved by discussion; `coding_final.csv` contains the resolved codes.

## Privacy

Children are identified only by participant codes (P01 to P28). In the replay, each child's name was replaced with the pseudonym "Pelajar", and names in the field messages are replaced with `[Nama]`. The original field logs are not shared because they concern children and the ethics approval does not permit public release.
