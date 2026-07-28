# Qualification policies

Every JSON file in this directory is validated by `QualificationPolicy.from_dict`.
Policy names can be passed to the CLI without a path:

```powershell
python main.py evaluate run benchmarks/corpus.public-smoke.local.json `
  --policy core_text `
  --split validation `
  --profile draft
```

Bundled policies:

- `exploratory` — no required metrics; development only;
- `core_text` — WER, CER, and RTF smoke evaluation;
- `boundary_safety` — short-utterance recall and boundary WER;
- `silence_safety` — hallucinations in reviewed silence;
- `alignment_quality` — word timestamp error and coverage;
- `diarization_quality` — DER and JER;
- `repair_safety` — harmful repair rate and acceptance precision;
- `full_release` — legacy fail-closed release qualification across all metric families;
- `multi_speaker_quality` — non-release diarization/alignment qualification requiring
  real speaker hypotheses, standard DER/JER, and MeetEval cpWER/tcpWER;
- `product_challenge_v1` — locked PCQ-v1 release policy for the complete multilingual
  product challenge.

`full_release` and `product_challenge_v1` have `"release": true`. Component policies
intentionally cannot authorize baseline promotion. The PCQ policy is content-addressed
by `../PCQ_V1_LOCK.json`; changing its bytes fails closed. Do not weaken a release policy
to make a draft corpus pass. Review and freeze the annotations, increase corpus coverage,
and then rerun the release workflow.

The public LibriSpeech seed created by `prepare_benchmark_data.ps1` is a draft smoke
corpus. Use it with `core_text`, never with `--release`.
