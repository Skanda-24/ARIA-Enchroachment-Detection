import time, sys
path = r'C:\Users\HP\AppData\Local\Temp\claude\c--caira\b95c4258-2ab8-4e93-9a60-f0046ad100a7\tasks\bdrgull7m.output'
with open(path, 'r', encoding='utf-8', errors='replace') as f:
    # Print existing content first
    print(f.read(), end='', flush=True)
    # Then follow new lines
    while True:
        line = f.readline()
        if line:
            print(line, end='', flush=True)
        else:
            time.sleep(0.5)
