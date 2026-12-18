"""Local train-only normalization variant of the audited recovery experiment."""
from fit_stall_history import main

if __name__ == '__main__':
    main('rear_parking/runs/morai_stall_history_fit_20261110_02', epochs=2000, recalibrate=True)
