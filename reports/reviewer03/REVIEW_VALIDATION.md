# Reviewer 3 local release validation

The offline Windows regression command was `python -m unittest discover -s tests -v`. The suite exercised the real staging CLI, both CPU heads, R1 recipe parity, loss and gradient checks, checkpoint/threshold/ID validation, paired statistics and historical bundle regressions.

| Suite run | Methods | Passed | Failed | unittest skips | Exit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before test maintenance | 28 | 26 | 2 | 0 | 1 |
| Release candidate | 28 | 28 | 0 | 0 | 0 |

The canonical-config test now asserts the exact seven filenames and the F7/F8 projection types. The Strategy B notebook regression normalizes CRLF only for the two Python source comparisons. The archive digest, member digests and Emoji2Vec byte equality remain exact. The two legacy checkpoint branches remain conditional on fixture presence. This run lacked the historical A0 seed 42 and A3 seed 42/1/7 checkpoint binaries, so their header comparisons and the A0/A3 mixed-architecture subcheck did not execute.

The final run used Python 3.10.11, PyTorch 2.12.0+cpu, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, Gensim 4.4.0, PyYAML 6.0.3, Transformers 4.52.4, tokenizers 0.21.4 and huggingface-hub 0.36.2. Transformers, tokenizers and huggingface-hub came from an isolated dependency directory. To run all 28 methods, use the project dependencies with the tested tokenizer stack and place the authorized Reviewer 1 packet next to the checkout as `../Reviewer03_C0_C1_seed42_20261127`. The legacy tests read the tracked corpus and historical prediction fixtures.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m unittest discover -s tests -v
```

The original command records and stdout/stderr are in the review workstation's local artifact archive under `artifacts/reviewer03/runner_cpu/logs/`. Use step names `pr_readiness_baseline` and `pr_readiness_candidate`. [Scientific replay](REPORT.md#offline-replay)

The committed evaluator replayed the six verified bundles and 10,000 paired draws on CPU. All 26 scientific output files, including the draw array and both ensembles, matched the original SHA-256s. The run and comparison are recorded under `artifacts/reviewer03/pr_readiness/` on the review workstation. [Original output hashes](evidence/run_provenance.json)
