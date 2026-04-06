from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import typer

from app.core.runtime_pipeline import compute_attribution_analysis

cli = typer.Typer(add_completion=False)


def _write_heatmap(path: Path, matrix: list[list[float]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Heatmap output requires the optional viz dependency: pip install .[viz]"
        ) from exc

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_xlabel("Source sentence")
    axis.set_ylabel("Target sentence")
    axis.set_title("Sentence influence matrix")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


@cli.command()
def main(
    question: str,
    model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    output_json: Path | None = None,
    output_heatmap: Path | None = None,
    max_new_tokens: int = 512,
    max_trace_tokens: int = 1024,
    max_sentences: int = 40,
    take_log: bool = True,
    validate_top_k: int = 3,
    temperature: float = 0.6,
    top_p: float = 0.95,
    device_preference: str = "auto",
) -> None:
    result = compute_attribution_analysis(
        question=question,
        model_name=model_name,
        take_log=take_log,
        max_sentences=max_sentences,
        max_trace_tokens=max_trace_tokens,
        validate_top_k=validate_top_k,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        device_preference=device_preference,
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    json_path = output_json or output_dir / f"analysis_{timestamp}.json"
    json_path.write_text(json.dumps(result.model_dump(), indent=2), encoding="utf-8")

    if output_heatmap is not None:
        _write_heatmap(output_heatmap, result.suppression_matrix)

    typer.echo(f"Wrote analysis JSON to {json_path}")
    typer.echo(f"Sentences: {len(result.sentences)}")
    typer.echo(f"Top edge count: {len(result.top_edges)}")
    if result.validation_metadata and result.validation_metadata.enabled:
        typer.echo(
            "Validation:"
            f" pearson={result.validation_metadata.pearson}"
            f" spearman={result.validation_metadata.spearman}"
        )


if __name__ == "__main__":
    cli()
