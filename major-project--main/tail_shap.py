import time
from datetime import datetime
path = r'C:\Users\HP\AppData\Local\Temp\claude\c--caira\b95c4258-2ab8-4e93-9a60-f0046ad100a7\tasks\b6m62rd4v.output'
print(f'[{datetime.now().strftime("%H:%M:%S")}] Watching GradCAM + SHAP...', flush=True)
print('-' * 60, flush=True)
with open(path, 'r', encoding='utf-8', errors='replace') as f:
    print(f.read(), end='', flush=True)
    while True:
        line = f.readline()
        if line:
            print(f'[{datetime.now().strftime("%H:%M:%S")}] {line}', end='', flush=True)
        else:
            time.sleep(0.5)
