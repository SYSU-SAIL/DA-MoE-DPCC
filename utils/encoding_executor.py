"""按提交顺序编码，并将后台异常传回调用线程。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


class EncodingExecutor:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.previous = None

    def __enter__(self):
        return self

    def check(self):
        # 仅检查已完成任务，正常推理时不等待后台编码。
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()

    def submit(self, fn, *args):
        self.check()
        # 限制积压，避免后台编码慢于推理时持续占用内存。
        if len(self.pending) >= 4:
            self.pending.popleft().result()
        previous = self.previous

        def run():
            # 前一任务失败后，后续任务不能继续修改编码器状态或写码流。
            if previous is not None:
                previous.result()
            return fn(*args)

        future = self.executor.submit(run)
        self.previous = future
        self.pending.append(future)
        return future

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                # 最后一批也必须检查成功，才能调用 AsyncEncoder.end()。
                while self.pending:
                    self.pending.popleft().result()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
