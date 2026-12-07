"""Isolate the test suite from whatever is configured on the developer's machine.

`sumo.config` calls `load_dotenv(override=False)` at import time, so a project
`.env` silently supplies any setting the environment has not already set.
pytest imports this file before any test module, which is early enough to claim
those names first - `override=False` then leaves them alone.

Without this, pinning `SUMO_LOCAL_MODEL` in `.env` (which the README now
recommends) makes the local-backend tests resolve the pinned model instead of
the one their stub server advertises, and they fail for a reason that has
nothing to do with the code under test.
"""

import os
import tempfile

# A throwaway home so a test run can never touch the real ~/.sumo database.
os.environ.setdefault("SUMO_HOME", tempfile.mkdtemp(prefix="sumo-test-"))

# Settings the tests make assertions about. Assigned rather than setdefault:
# an ambient shell variable should not get to decide the result either.
os.environ["SUMO_LOCAL_MODEL"] = ""  # discover the stub server's model
os.environ["SUMO_LOCAL_CONTEXT"] = "0"  # adopt the window the stub reports
os.environ["SUMO_LLM_PROVIDER"] = "auto"
os.environ["SUMO_FLM_MODEL"] = ""  # never try to start a real NPU runtime
