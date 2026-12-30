"""A stand-in for train_streaming.py: it trains nothing, but writes a log and
files as that does, half a second an epoch. A run called "slow" waits in epoch 3.
"""
import argparse, os, time
p = argparse.ArgumentParser()
p.add_argument('--data', nargs='+'); p.add_argument('--out'); p.add_argument('--epochs', type=int); p.add_argument('--resume')
a, rest = p.parse_known_args()
os.makedirs(a.out, exist_ok=True)
def log(text):
    with open(os.path.join(a.out, 'train.log'), 'a') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n')
said = {rest[i][2:].replace('-', '_'): rest[i + 1] for i in range(len(rest) - 1) if rest[i].startswith('--')}
log('start (streaming): ' + str({'data': a.data, 'out': a.out, 'epochs': a.epochs, 'batch_size': int(said['batch_size']), 'hidden': int(said['hidden']), 'factoriser': '--factoriser' in rest, 'threats': '--threats' in rest, 'lr': 0.001, 'lr_schedule': 'cosine', 'lr_min': 1e-05, 'resume': a.resume, 'init': None}))
first = 1
if a.resume:
    first = int(a.resume.split('tiki-')[-1][:-3]) + 1
    log(f'resumed from {a.resume} at epoch {first}')
for e in range(first, a.epochs + 1):
    log(f'epoch {e}: started, lr 0.001')
    time.sleep(60 if 'slow' in a.out and e == 3 and not a.resume else 0.5)
    for end in ('pt', 'nnue'):
        with open(os.path.join(a.out, f'tiki-{e}.{end}'), 'w') as f: f.write('x' * e)
    log(f'epoch {e}: train 0.002, validation 0.00{9 - e}, lr 0.001, 1s -> x')
log('finished')
