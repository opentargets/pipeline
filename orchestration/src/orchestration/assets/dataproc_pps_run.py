#!/usr/bin/env python3
# Submitted as a Dataproc PySpark job, as dataproc_pts_run.py: runs one pps step,
# `-s <step> -c <step>.yaml`, from the one-step config the job ships in its working dir.

import sys

from pps.core import main

if __name__ == '__main__':
    sys.exit(main())
