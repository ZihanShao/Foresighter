"""Wall-clock cutoff independent of the learning-rate and data horizon."""

import math


def validate_stop_time(value):
    if value is not None and (
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
    ):
        raise ValueError("stop time must be a finite positive Unix timestamp")
    return value


def deadline_reached(stop_time, now):
    # An already-expired deadline still permits one atomic optimizer update,
    # then the trainer saves a resumable checkpoint before exiting.
    return stop_time is not None and now >= stop_time
