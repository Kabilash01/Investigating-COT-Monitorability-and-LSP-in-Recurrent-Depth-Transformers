import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("""
    # Where Does Hint Reliance Live in a Looped Transformer? — Probes

    Filled in during Phase 5 (latent and CoT probes, RQ1 and RQ2).
    """)
    return


if __name__ == "__main__":
    app.run()
