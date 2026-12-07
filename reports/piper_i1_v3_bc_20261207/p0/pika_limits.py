"""Pika USB absolute width and the policy runner's gross tracking limit, in mm."""
PIKA_MAX_WIDTH_MM = 90
PIKA_TRACKING_LIMIT_MM = 12


def sdk_target_width(width):
    if not 0 <= width <= PIKA_MAX_WIDTH_MM:
        raise ValueError(f'Pika 目标开度超出 0–{PIKA_MAX_WIDTH_MM} mm：{width}')
    # The SDK inverse solver tolerates 0.01 mm per finger (0.02 mm full opening).
    return min(width, PIKA_MAX_WIDTH_MM - 0.02)
