# oc: the Python front end. `python3 -m oc <file>` compiles .otx/.cu to a runnable form.
import sys

from . import main

sys.exit(main(sys.argv[1:]))
