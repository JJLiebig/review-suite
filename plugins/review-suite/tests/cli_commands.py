import os
from pathlib import Path
import shlex


def command_args(command):
    if os.name != "nt":
        return shlex.split(command)
    # Only double quotes group Windows paths. Backslashes and apostrophes are literal.
    tokens = shlex.shlex(command, posix=True)
    tokens.whitespace_split = True
    tokens.commenters = tokens.escape = ""
    tokens.quotes = '"'
    return list(tokens)


def assert_grade_command(command):
    _, script, action, *_ = command_args(command)
    assert (Path(script).name, action) == ("review_suite_arena.py", "grade")
