# QC bridge: 3DE runs every .py dropped into bridge\in (oldest first) and
# writes bridge\out\<name>.log ("OK" or the traceback). Started with
#   3DE4.exe -run_script bridge3de.py
import glob, os, sys, time, traceback
import tde4

_QC_IN = r"E:\QC_3DE_vs_RexJaw\bridge\in"
_QC_OUT = r"E:\QC_3DE_vs_RexJaw\bridge\out"


def _qc_tick():
    for f in sorted(glob.glob(os.path.join(_QC_IN, "*.py"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if os.path.exists(f + ".lock"):
            continue
        code = open(f).read()
        os.remove(f)
        t0 = time.time()
        try:
            g = {"tde4": tde4, "__name__": "__qc__"}
            exec(compile(code, f, "exec"), g)
            msg = "OK %.1fs\n" % (time.time() - t0)
        except Exception:
            msg = "ERROR\n" + traceback.format_exc()
        fh = open(os.path.join(_QC_OUT, name + ".log"), "w")
        fh.write(msg)
        fh.close()


tde4.setTimerCallbackFunction("_qc_tick", 500)
open(os.path.join(_QC_OUT, "bridge_started.log"), "w").write("started\n")
