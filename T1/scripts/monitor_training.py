import os
import re
import signal
import subprocess
import time

TRAIN_LOG = "runs/seg/training.log"
PATIENCE = 8
CHECK_INTERVAL = 480  # 8 minutes

best_seen = -1.0
epochs_no_improve = 0
last_epoch = -1

print("Monitoring training (patience=8 epochs, check every 8min)...")

while True:
    if not os.path.exists(TRAIN_LOG):
        time.sleep(CHECK_INTERVAL)
        continue

    with open(TRAIN_LOG) as f:
        content = f.read()

    epoch_lines = re.findall(
        r'\[epoch (\d+)\].*?val_iou=([\d.]+).*?(\*NEW BEST\*)?',
        content
    )

    if not epoch_lines:
        time.sleep(CHECK_INTERVAL)
        continue

    latest_epoch = int(epoch_lines[-1][0])
    latest_iou = float(epoch_lines[-1][1])
    has_new_best = epoch_lines[-1][2] == '*NEW BEST*'

    if latest_epoch <= last_epoch:
        time.sleep(CHECK_INTERVAL)
        continue

    last_epoch = latest_epoch

    if has_new_best:
        best_seen = latest_iou
        epochs_no_improve = 0
        print(f"[{time.strftime('%H:%M:%S')}] epoch {latest_epoch}: val_iou={latest_iou:.4f} *NEW BEST*")
    elif latest_iou > best_seen + 1e-6:
        best_seen = latest_iou
        epochs_no_improve = 0
        print(f"[{time.strftime('%H:%M:%S')}] epoch {latest_epoch}: val_iou={latest_iou:.4f} (new best={best_seen:.4f})")
    else:
        epochs_no_improve += 1
        print(f"[{time.strftime('%H:%M:%S')}] epoch {latest_epoch}: val_iou={latest_iou:.4f} "
              f"(no improvement {epochs_no_improve}/{PATIENCE}, best={best_seen:.4f})")

    if epochs_no_improve >= PATIENCE:
        print(f"Stopping — val_iou hasn't improved for {PATIENCE} epochs")
        result = subprocess.run(["ps", "aux"], capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if "train_segmentation.py" in line and "grep" not in line:
                pid = int(line.split()[0])
                print(f"Killing PID {pid}")
                os.kill(pid, signal.SIGTERM)
                break
        break

    time.sleep(CHECK_INTERVAL)
