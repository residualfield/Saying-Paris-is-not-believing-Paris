# Saying Paris is not believing Paris

Code and data for *Saying Paris is not believing Paris: transplanting a capital in Qwen2.5-3B*.

*Experiments, code and analysis by me; the write-up was drafted with help from Claude (Anthropic) and checked by me.*

When France's neurons are patched into "The capital of X is", Qwen2.5-3B answers "Paris", but a linear truth direction still judges "The capital of X is Paris." false. A rank-one MLP edit at layer 32 that makes the model say Paris (or Tokyo) for 50 countries leaves the truth judgement unchanged as well. Asked directly in a few-shot true/false format, the edited model answers "false".

- [saying_paris_is_not_believing_paris.md](saying_paris_is_not_believing_paris.md): the full write-up.
- [how_to_reproduce_plots.md](how_to_reproduce_plots.md): how to redraw or recompute every figure.
- [ASSUMPTIONS.md](ASSUMPTIONS.md): the choices and approximations behind each script.
- `figures/`: the 15 figures of the post.
- `results/`: the saved interactive figures, result tensors and model answers.

Quick start, no GPU needed:

```bash
pip install -r requirements.txt
python make_figures.py --html-dir results --out-dir figures
```

Rerunning the experiments needs a GPU with about 16 GB; see [how_to_reproduce_plots.md](how_to_reproduce_plots.md).

## Citing

If you use this work, please cite it with the repository's "Cite this repository" button (from [CITATION.cff](CITATION.cff)).

## License

Code: [MIT](LICENSE). Text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

