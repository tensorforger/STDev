import ctypes
import os

from stdev.training.run_paths import training_run_paths

logs = training_run_paths("ayvae_compact_v1").logs
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.inotify_init1(os.O_CLOEXEC)
assert libc.inotify_add_watch(fd, os.fsencode(logs), 128 | 256) >= 0
while True:
    for path in logs.glob("*.error"):
        print(path, path.read_text())
        print((logs / "supervisor.log").read_text()[-600:])
        raise RuntimeError(path)
    if (logs / "exit").exists():
        print((logs / "exit").read_text(), (logs / "supervisor.log").read_text()[-450:])
        break
    os.read(fd, 65536)
