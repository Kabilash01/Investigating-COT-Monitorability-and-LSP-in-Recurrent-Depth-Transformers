import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("""
    # Where Does Hint Reliance Live in a Looped Transformer? — Memory patching

    Filled in during Phase 6 (factorial memory patching, RQ3).
    """)
    return


if __name__ == "__main__":
    app.run()
