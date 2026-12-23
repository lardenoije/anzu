"""Allow ``python -m anzu``, which ``anzu run`` uses to start each step in its own process."""

from anzu.cli import app

app()
