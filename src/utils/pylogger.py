import logging
from typing import Mapping, Optional

from lightning_utilities.core.rank_zero import rank_prefixed_message, rank_zero_only


class RankedLogger(logging.LoggerAdapter):
    """Logger dòng lệnh thân thiện với môi trường nhiều GPU."""

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        """Khởi tạo logger dòng lệnh thân thiện với nhiều GPU, ghi log mọi tiến trình
        với tiền tố là thứ hạng (rank) trong thông điệp log.

        :param name: Tên logger. Mặc định là ``__name__``.
        :param rank_zero_only: Chỉ ghi log ở tiến trình rank 0 hay không. Mặc định `False`.
        :param extra: (Tùy chọn) Đối tượng giống dict cung cấp ngữ cảnh. Xem `logging.LoggerAdapter`.
        """
        logger = logging.getLogger(name)
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(self, level: int, msg: str, rank: Optional[int] = None, *args, **kwargs) -> None:
        """Ủy quyền lời gọi log cho logger nền, thêm tiền tố thứ hạng của tiến trình
        nơi thông điệp được ghi. Nếu cung cấp `'rank'`, log chỉ diễn ra ở rank/tiến trình đó.

        :param level: Mức log. Xem `logging.__init__.py` để biết thêm.
        :param msg: Thông điệp cần log.
        :param rank: Rank sẽ ghi log.
        :param args: Tham số bổ sung truyền cho hàm log bên dưới.
        :param kwargs: Tham số từ khóa bổ sung truyền cho hàm log bên dưới.
        """
        if self.isEnabledFor(level):
            msg, kwargs = self.process(msg, kwargs)
            current_rank = getattr(rank_zero_only, "rank", None)
            if current_rank is None:
                raise RuntimeError("The `rank_zero_only.rank` needs to be set before use")
            msg = rank_prefixed_message(msg, current_rank)
            if self.rank_zero_only:
                if current_rank == 0:
                    self.logger.log(level, msg, *args, **kwargs)
            else:
                if rank is None:
                    self.logger.log(level, msg, *args, **kwargs)
                elif current_rank == rank:
                    self.logger.log(level, msg, *args, **kwargs)
