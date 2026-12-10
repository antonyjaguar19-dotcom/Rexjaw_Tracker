"""Worker processes end when the app that started them dies.

A pool's workers wait for work forever; if the app is killed or crashes, nobody
tells them to stop and they keep their memory.
"""
import os
import threading


def exit_with_parent() -> None:
    """Call in a worker process: quit as soon as the parent process is gone."""
    import multiprocessing as mp

    parent = mp.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()
