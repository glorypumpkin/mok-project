#!/usr/bin/env python3
import os, runpy
if __name__ == "__main__":
    here = os.path.dirname(__file__)
    runpy.run_path(os.path.join(here, "scripts", "anonymize_peep.py"), run_name="__main__")
