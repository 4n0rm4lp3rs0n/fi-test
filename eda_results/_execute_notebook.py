# -*- coding: utf-8 -*-
"""Execute notebook cells with Python (no nbclient dependency), embedding text and PNG outputs."""
import sys, json, io, base64, traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

notebook_path = Path(__file__).resolve().parent.parent / "eda.ipynb"
with notebook_path.open(encoding="utf-8") as f:
    notebook = json.load(f)
ns = {"__name__": "__main__"}
current_images = []
show_orig = plt.show

def capture_show(*args, **kwargs):
    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    current_images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    plt.close(fig)
plt.show = capture_show

for idx, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    stdout = io.StringIO()
    stderr = io.StringIO()
    current_images[:] = []
    cell["execution_count"] = idx + 1
    cell["outputs"] = []
    print("Executing cell", idx + 1, "of", len(notebook["cells"]), flush=True)
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exec(compile(source, "<cell-%d>" % (idx+1), "exec"), ns)
        s = stdout.getvalue()+stderr.getvalue()
        if s:
            cell["outputs"].append({"output_type":"stream", "name":"stdout", "text":s.splitlines(True)})
        for img in current_images:
            cell["outputs"].append({"output_type":"display_data", "data":{"image/png": img}, "metadata":{}})
    except Exception as exc:
        s = stdout.getvalue()+stderr.getvalue()
        if s:
            cell["outputs"].append({"output_type":"stream", "name":"stdout", "text":s.splitlines(True)})
        tb=traceback.format_exc()
        cell["outputs"].append({"output_type":"error", "ename":type(exc).__name__, "evalue":str(exc), "traceback":tb.splitlines()})
        with notebook_path.open("w", encoding="utf-8") as out:
            json.dump(notebook, out, indent=1, ensure_ascii=False)
        print(tb, file=sys.stderr)
        sys.exit(1)
    with notebook_path.open("w", encoding="utf-8") as out:
        json.dump(notebook, out, indent=1, ensure_ascii=False)
print("DONE. Executed notebook:", notebook_path)
