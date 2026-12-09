"""Build the D25 model-worker environment change against the deployed station source."""
import ast
import hashlib


PROFILE = 'B1-Train50-D25-20261209'
BASELINE_SHA256 = '227a655cac131a3777bb84e444911d8d8f74c116dff5c2b7026225856e9cc984'

ENV_HELPER = '''
def inference_environment(task):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if task in (B1_RELATIVE_GRIP, B1_SHARED_GRIP, B1_SMALL_GRIP):
        env["OPENBLAS_NUM_THREADS"] = "1"
    if task == "B1-Train50-D25-20261209" and env.get("PYTHONPATH"):
        # The Qt upper GUI exports Debian's Python modules. The D25 worker uses Conda.
        paths = env["PYTHONPATH"].split(os.pathsep)
        remaining = [p for p in paths if not p or os.path.realpath(p) != "/usr/lib/python3/dist-packages"]
        if remaining != paths:
            if remaining:
                env["PYTHONPATH"] = os.pathsep.join(remaining)
            else:
                env.pop("PYTHONPATH")
    return env


'''


def patched(raw):
    if hashlib.sha256(raw).hexdigest() != BASELINE_SHA256:
        raise ValueError('Unexpected runner revision')
    source = raw.decode('utf8')
    old = 'env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1", **({"OPENBLAS_NUM_THREADS":"1"} if task in (B1_RELATIVE_GRIP,B1_SHARED_GRIP,B1_SMALL_GRIP) else {}))'
    anchor = 'def guard(ui, task, python, height_only=False):'
    assert source.count(old)==1 and source.count(anchor)==1
    new = source.replace(old,'env=inference_environment(task)').replace(anchor,ENV_HELPER.lstrip('\n')+anchor)
    ast.parse(new)
    return new.encode('utf8')
