"""
RKNN线程池执行器
"""
from queue import Queue
from rknnlite.api import RKNNLite
from concurrent.futures import ThreadPoolExecutor


def initRKNN(rknnModel, id=0):
    """初始化RKNN实例并绑定到指定NPU核心"""
    rknn_lite = RKNNLite()
    ret = rknn_lite.load_rknn(rknnModel)
    if ret != 0:
        print(f"Failed to load RKNN model: {rknnModel}")
        exit(ret)
    
    if id == 0:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    elif id == 1:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_1)
    elif id == 2:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_2)
    elif id == -1:
        ret = rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    else:
        ret = rknn_lite.init_runtime()
    
    if ret != 0:
        print(f"Failed to init RKNN runtime, core_id={id}")
        exit(ret)
    
    print(f"{rknnModel}\t\tdone")
    return rknn_lite


def initRKNNs(rknnModel, TPEs=1):
    """初始化多个RKNN实例"""
    rknn_list = []
    for i in range(TPEs):
        rknn_list.append(initRKNN(rknnModel, i % 3))
    return rknn_list


class rknnPoolExecutor:
    """RKNN线程池执行器"""
    def __init__(self, rknnModel, TPEs, func):
        self.TPEs = TPEs
        self.queue = Queue()
        self.rknnPool = initRKNNs(rknnModel, TPEs)
        self.pool = ThreadPoolExecutor(max_workers=TPEs)
        self.func = func
        self.num = 0

    def put(self, frame):
        """提交帧到线程池处理"""
        self.queue.put(self.pool.submit(
            self.func, self.rknnPool[self.num % self.TPEs], frame))
        self.num += 1

    def get(self, timeout=None):
        """获取处理结果（阻塞等待）"""
        try:
            fut = self.queue.get(timeout=timeout)
            return fut.result(), True
        except:
            return None, False

    def release(self):
        """释放资源"""
        self.pool.shutdown()
        for rknn_lite in self.rknnPool:
            rknn_lite.release()
