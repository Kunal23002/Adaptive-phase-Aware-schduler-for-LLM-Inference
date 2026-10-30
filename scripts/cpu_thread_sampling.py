"""Read CPU time for this process's native Mach threads; macOS only."""

import ctypes as C
import threading
import time


class Basic(C.Structure):
    _fields_=[("user_sec",C.c_int), ("user_usec",C.c_int),
              ("sys_sec",C.c_int), ("sys_usec",C.c_int),
              ("usage",C.c_int), ("policy",C.c_int), ("state",C.c_int),
              ("flags",C.c_int), ("suspend",C.c_int), ("sleep",C.c_int)]


class Identity(C.Structure):
    _fields_=[("tid",C.c_uint64), ("handle",C.c_uint64), ("dispatch",C.c_uint64)]


class ThreadCPU:
    def __init__(self):
        self.lib=C.CDLL("/usr/lib/libSystem.B.dylib")
        self.task=C.c_uint.in_dll(self.lib,"mach_task_self_").value
        self.lib.task_threads.argtypes=[C.c_uint,C.POINTER(C.POINTER(C.c_uint)),C.POINTER(C.c_uint)]
        self.lib.thread_info.argtypes=[C.c_uint,C.c_int,C.c_void_p,C.POINTER(C.c_uint)]
        self.lib.mach_port_deallocate.argtypes=[C.c_uint,C.c_uint]
        self.lib.mach_vm_deallocate.argtypes=[C.c_uint,C.c_uint64,C.c_uint64]

    def snapshot(self):
        ports=C.POINTER(C.c_uint)()
        count=C.c_uint()
        error=self.lib.task_threads(self.task,C.byref(ports),C.byref(count))
        if error:
            raise RuntimeError(f"task_threads returned {error}")
        result={}
        try:
            for i in range(count.value):
                try:
                    ident=Identity(); n=C.c_uint(C.sizeof(ident)//4)
                    if self.lib.thread_info(ports[i],4,C.byref(ident),C.byref(n)):
                        continue
                    basic=Basic(); n=C.c_uint(C.sizeof(basic)//4)
                    if self.lib.thread_info(ports[i],3,C.byref(basic),C.byref(n)):
                        continue
                    result[int(ident.tid)]=(basic.user_sec+basic.sys_sec+
                                             (basic.user_usec+basic.sys_usec)/1e6)
                finally:
                    self.lib.mach_port_deallocate(self.task,ports[i])
        finally:
            self.lib.mach_vm_deallocate(self.task,C.cast(ports,C.c_void_p).value,count.value*4)
        return result


class CPUSampler:
    def __init__(self,reader,tids,start):
        self.reader=reader; self.tids=tids; self.start=start
        self.samples=[]; self.stop=threading.Event(); self.error=None

    def take(self):
        values=self.reader.snapshot()
        self.samples.append({"at_s":time.perf_counter()-self.start,
                             "cpu_s":{str(t):values.get(t) for t in self.tids if t is not None}})

    def loop(self):
        try:
            self.take()
            while not self.stop.wait(.1):
                self.take()
            self.take()
        except Exception as exc:
            self.error=str(exc)

    def begin(self):
        self.thread=threading.Thread(target=self.loop,name="CPU-time-observer",daemon=True)
        self.thread.start()

    def finish(self):
        self.stop.set(); self.thread.join()
        intervals=[]
        for a,b in zip(self.samples,self.samples[1:]):
            dt=b["at_s"]-a["at_s"]
            values=[b["cpu_s"].get(str(t),0)-a["cpu_s"].get(str(t),0)
                    for t in self.tids if t is not None and a["cpu_s"].get(str(t)) is not None and b["cpu_s"].get(str(t)) is not None]
            if dt>=.05 and len(values)==len(self.tids):
                intervals.append({"wall_s":dt,"cpu_s":values,"cpu_per_wall":sum(values)/dt})
        return {"mapped_tids":self.tids,"samples":self.samples,"error":self.error,
                "interval_count":len(intervals),
                "both_workers_cpu_intervals":sum(len(v["cpu_s"])==2 and min(v["cpu_s"])>.001 for v in intervals),
                "parallel_cpu_intervals":sum(len(v["cpu_s"])==2 and min(v["cpu_s"])>.001 and v["cpu_per_wall"]>1.1 for v in intervals),
                "max_tracked_cpu_per_wall":max((v["cpu_per_wall"] for v in intervals),default=0)}
