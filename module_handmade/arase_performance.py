"""Optional cumulative wall-time and peak RSS measurements for a notebook run."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import wraps
from pathlib import Path
from threading import Lock
from time import perf_counter
import csv
import resource

_active = ContextVar('arase_performance',default=None)
_window = ContextVar('arase_performance_window',default='')


class Performance:
    def __init__(self):
        self.seconds=defaultdict(float)
        self.calls=defaultdict(int)
        self.peak={}
        self.start=perf_counter()
        self._lock=Lock()

    @contextmanager
    def measure(self, stage, window=None):
        name=_window.get() if window is None else str(window)
        token=_window.set(name)
        start=perf_counter()
        try:
            yield
        finally:
            key=(stage,name)
            wall=perf_counter()-start
            with self._lock:
                self.seconds[key]+=wall
                self.calls[key]+=1
                self.peak[key]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _window.reset(token)

    def save(self,path):
        # Stage measurements may be nested. The total is elapsed wall time.
        rows=[(stage,window,wall,self.calls[stage,window],self.peak[stage,window])
              for (stage,window),wall in sorted(self.seconds.items())]
        for stage in sorted({stage for stage,window in self.seconds if window and (stage,'') not in self.seconds}):
            keys=[(s,w) for s,w in self.seconds if s==stage and w]
            rows.append((stage,'',sum(self.seconds[k] for k in keys),
                         sum(self.calls[k] for k in keys),max(self.peak[k] for k in keys)))
        rows.append(('total','',perf_counter()-self.start,1,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        with Path(path).open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(('stage','window_id','wall_seconds','calls','process_peak_rss_kib'))
            writer.writerows(rows)


def start_profile():
    profile=Performance()
    _active.set(profile)
    return profile


@contextmanager
def measure(stage, window=None):
    profile=_active.get()
    if profile is None:
        yield
    else:
        with profile.measure(stage,window):
            yield


def submit(executor, func, *args, **kwargs):
    """Propagate the optional profiler to a thread without sharing its local context."""
    return executor.submit(copy_context().run,func,*args,**kwargs)


def timed(stage):
    def decorate(func):
        @wraps(func)
        def wrapped(*args,**kwargs):
            if _active.get() is None:
                return func(*args,**kwargs)
            with measure(stage):
                return func(*args,**kwargs)
        return wrapped
    return decorate
