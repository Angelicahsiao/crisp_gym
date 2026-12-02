"""deploy_policy_align.py stays a copy of deploy_policy.py plus the alignment step.

The aligned deploy script is kept separate from deploy_policy.py on purpose,
so it can drift when deploy_policy.py changes. This checks, as text (both
scripts need ROS to import), that every line of deploy_policy.py is still in
the copy, in order, apart from its docstring and argparse description, and
that deploy_policy.py itself has no alignment code.

Run: python -m pytest tests/test_deploy_policy_align.py -v
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ORIGINAL = REPO / "crisp_gym" / "scripts" / "deploy_policy.py"
ALIGNED = REPO / "crisp_gym" / "scripts" / "deploy_policy_align.py"

# The only lines of deploy_policy.py the copy may change.
ALLOWED_CHANGES = {
    '"""Script showcasing how to record data in Lerobot Format."""',
    'description="Deploy a pretrained policy and record data in Lerobot Format"',
}


def test_every_line_of_deploy_policy_is_still_in_the_aligned_copy():
    original = ORIGINAL.read_text().splitlines()
    aligned = ALIGNED.read_text().splitlines()
    removed = [line[2:].strip() for line in difflib.ndiff(original, aligned)
               if line.startswith("- ") and line[2:].strip()]
    unexpected = [line for line in removed if line not in ALLOWED_CHANGES]
    assert not unexpected, (
        "deploy_policy.py changed and deploy_policy_align.py was not updated to match:\n"
        + "\n".join(unexpected)
    )


def test_the_aligned_copy_has_every_option_and_the_alignment_ones():
    options = lambda text: set(re.findall(r'"(--[a-z][a-z0-9-]*)"', text))  # noqa: E731
    original, aligned = options(ORIGINAL.read_text()), options(ALIGNED.read_text())
    assert original <= aligned
    assert {"--align-target", "--align-robotrack-repo", "--align-log-dir",
            "--align-record-repo-id", "--align-terminal"} <= aligned - original


def test_the_recording_managers_key_reader_is_paused_while_aligning():
    # With --align-terminal both read the terminal; r jogs the arm but would also
    # pause the recording. The alignment must run between pause and resume.
    text = ALIGNED.read_text()
    pause, run, resume = (text.index('"_pause_stdin"'), text.index("aligner.run("),
                          text.index('"_resume_stdin"'))
    assert pause < run < resume


def test_deploy_policy_itself_has_no_alignment():
    assert "align" not in ORIGINAL.read_text().lower().replace("alignment", "")
    assert "AlignSession" not in ORIGINAL.read_text()
