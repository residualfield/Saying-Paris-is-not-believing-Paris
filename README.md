# Saying Paris is not believing Paris

Code and data for *Saying Paris is not believing Paris: transplanting a capital in Qwen2.5-3B*.

*Experiments and analysis by me; the code and the write-up were drafted with help from Claude (Anthropic) and checked by me.*

When France's neurons are patched into "The capital of X is", Qwen2.5-3B answers "Paris", but a linear truth direction still judges "The capital of X is Paris." false. A rank-one MLP edit at layer 32 that makes the model say Paris (or Tokyo) for 50 countries leaves the truth judgement unchanged as well. Asked directly in a few-shot true/false format, the edited model answers "false".

**It also holds at 70B.** A replication on Llama 3.3 70B Instruct traces the circuit again from scratch and gets the same result. The edited model says Paris (or Tokyo) for 100% of edited countries, yet the truth probe judges "X is Paris." true for 0% of them and the model answers "false" for 100% (section 11 and [`llama70b/`](llama70b/README.md)).

- [saying_paris_is_not_believing_paris.md](saying_paris_is_not_believing_paris.md): the full write-up.
- [how_to_reproduce_plots.md](how_to_reproduce_plots.md): how to redraw or recompute every figure.
- [ASSUMPTIONS.md](ASSUMPTIONS.md): the choices and approximations behind each script.
- [llama70b/](llama70b/README.md): the replication on Llama 3.3 70B. It holds its own code, results and figures, a claim-by-claim report ([REPORT.md](llama70b/REPORT.md)) and a log of every choice made during the run ([DECISIONS.md](llama70b/DECISIONS.md)).
- `figures/`: the 15 figures of the post.
- `results/`: the saved interactive figures, result tensors and model answers.

Quick start, no GPU needed:

```bash
pip install -r requirements.txt
python make_figures.py --html-dir results --out-dir figures
```

Rerunning the experiments needs a GPU with about 16 GB; see [how_to_reproduce_plots.md](how_to_reproduce_plots.md). The 70B replication needs about 160 GB of GPU memory (it ran on 2× H200); its figures can be redrawn without a GPU, see [llama70b/README.md](llama70b/README.md).

## Citing

If you use this work, please cite it with the repository's "Cite this repository" button (from [CITATION.cff](CITATION.cff)).

## License

Code: [MIT](LICENSE). Text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

