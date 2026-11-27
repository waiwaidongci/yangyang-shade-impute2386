"""领域层内部的小工具，不依赖应用框架与数据库。"""

from datetime import datetime, timezone


def utc_stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')
