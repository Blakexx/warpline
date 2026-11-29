"""A stamped run of one kernel (`helpers.stamped_run`: a producer and a consumer, every wait stamped, the launch's two edges with
ties) and its plain twin, written as a record to the path given: what the graph's run manifest (`//:run_manifest_example`) is
made of. The twin, its launch's cycles plain and stamped, is 1.25% over: within the floor's twin check."""
import sys

from tests.recorder.helpers import stamped_run
from warpline.recorder import record

if __name__ == "__main__":
    rec = stamped_run()
    rec.twin = {"plain": 12000, "recorded": 12150}
    record.dump(rec, sys.argv[1])
