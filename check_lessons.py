"""For lesson authors: run every code block in lessons/ and compare its output.

    python check_lessons.py          check all lessons
    python check_lessons.py --fix    also write the real outputs into the lessons

Rules for a ```python block:
  - normally it is executed, after all earlier blocks of the same lesson
  - a ```text block right after it must match what it prints
  - after <!-- from: file.py --> it must be an exact copy of lines in that file
  - after <!-- example --> it is only shown, never run
"""
import contextlib
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
BLOCK = re.compile(r"(<!-- (?:from: \S+|example) -->\n)?```python\n(.*?)```\n"
                   r"(\n(?:\*\*You should see\*\*\n\n)?```text\n(.*?)```\n)?", re.S)


def squeeze(code):
    return "\n".join(line.strip() for line in code.strip().splitlines())


def check(path, fix):
    text, memory, problems = path.read_text(), {"__name__": "lesson"}, []

    def visit(match):
        mark, code, shown, expected = match.groups()
        if mark and "example" in mark:
            return match[0]
        if mark:
            source = ROOT / mark.split()[2]
            if squeeze(code) not in squeeze(source.read_text()):
                problems.append(f"not an exact copy of {source.name}:\n{code}")
            return match[0]
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(code, path.name, "exec"), memory)
        except Exception as error:
            problems.append(f"{type(error).__name__}: {error}\n{code}")
            return match[0]
        real = "\n".join(line.rstrip() for line in printed.getvalue().rstrip().splitlines()) + "\n"
        if shown is None:
            if real.strip():
                problems.append(f"prints something but the lesson shows no output:\n{code}")
            return match[0]
        if real != expected and not fix:
            problems.append(f"output differs.\nlesson:\n{expected}\nreal:\n{real}")
        return match[0].replace(f"```text\n{expected}```", f"```text\n{real}```") if fix else match[0]

    new = BLOCK.sub(visit, text)
    if not BLOCK.search(text):
        problems.append("no code blocks found: is the file empty?")
    if fix and new != text:
        path.write_text(new)
    return problems


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    only = [a for a in sys.argv[1:] if a != "--fix"]
    bad = 0
    for lesson in sorted((ROOT / "lessons").glob("0*.md")):
        if only and not lesson.name.startswith(tuple(only)):
            continue
        problems = check(lesson, "--fix" in sys.argv)
        bad += len(problems)
        print(f"{'FAIL' if problems else 'ok':<5}{lesson.name}")
        for problem in problems:
            print("   " + problem.replace("\n", "\n   "))
    sys.exit(bool(bad))
