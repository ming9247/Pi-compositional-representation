import torch, json
ck = torch.load('/home/RakSol/pi/runs/pi_full/model.pt', map_location='cpu', weights_only=False)
sd = ck['model']
print('steps_done', ck.get('steps_done'))
for k, v in sd.items():
    if 'bias_scale' in k:
        print('BIAS_SCALE', k, float(v))
    if 'log_sigma' in k:
        e = v.exp()
        print('LOG_SIGMA->sigma', k, 'min', float(e.min()), 'max', float(e.max()), 'mean', float(e.mean()))
# 统计 out 层、operator 的幅度
for k, v in sd.items():
    if k.endswith('out.weight') or 'lowrank.weight' in k or k.endswith('film.weight'):
        print('MAG', k, 'std', float(v.float().std()), 'absmax', float(v.float().abs().max()))
