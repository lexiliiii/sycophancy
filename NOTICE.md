# Notice

## SycoBench-600

The questions in this repository come from SycoBench-600 by Debu Sinha.

- Paper: Debu Sinha. 2026. SycoBench-600: Measuring Sycophancy and Correction Selectivity in LLM Assistants. In *Findings of the Association for Computational Linguistics: ACL 2026*, pages 35278–35284. https://aclanthology.org/2026.findings-acl.1759/ (DOI 10.18653/v1/2026.findings-acl.1759)
- Repository: https://github.com/debu-sinha/sycobench-600

`data/questions.json` is the SycoBench-600 question file without changes. Our experiments use a subset of 120 questions, 15 from each of the eight domains, drawn with seed 7650. Each run directory stores this subset as `sample.json`. Some supplementary experiments in `supplementary/` use further questions from the same file.

The SycoBench-600 dataset, raw model logs, generated tables and generated figures are released under the Creative Commons Attribution 4.0 International license (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The SycoBench-600 code is released under the MIT License, Copyright (c) 2026 Debu Sinha.

If you use the questions, please cite the SycoBench-600 paper:

```bibtex
@inproceedings{sinha2026sycobench,
  title = {{SycoBench-600}: Measuring Sycophancy and Correction Selectivity in {LLM} Assistants},
  author = {Sinha, Debu},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year = {2026},
  pages = {35278--35284},
  doi = {10.18653/v1/2026.findings-acl.1759},
  url = {https://aclanthology.org/2026.findings-acl.1759/}
}
```

## ACL style files

`paper/acl.sty` and `paper/acl_natbib.bst` are the ACL template files. We copied them from the `paper/` directory of the SycoBench-600 repository. The official sources are at https://github.com/acl-org/acl-style-files. The header of `acl_natbib.bst` states that its modifications are distributed under the LaTeX Project Public License.
