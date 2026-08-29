import time, sys
from datetime import datetime

path = r'C:\Users\HP\AppData\Local\Temp\claude\c--caira\b95c4258-2ab8-4e93-9a60-f0046ad100a7\tasks\b6pa2lm3j.output'
print(f'[{datetime.now().strftime("%H:%M:%S")}] Watching XGBoost output...', flush=True)
print('-' * 60, flush=True)
with open(path, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()
    if content.strip():
        for line in content.splitlines():
            print(f'[{datetime.now().strftime("%H:%M:%S")}] {line}', flush=True)
    while True:
        line = f.readline()
        if line:
            ts = datetime.now().strftime('%H:%M:%S')
            print(f'[{ts}] {line}', end='', flush=True)
        else:
            time.sleep(0.5)
