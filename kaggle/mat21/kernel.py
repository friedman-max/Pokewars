# Pokewars t21: matchup-matrix (src/hyb3.py MLP) jobs on 2 x T4, one worker process per GPU.
# JOBS (inlined by kaggle/mat21/build.py): name -> hyb3 args. Val jobs (no --full) save <name>_v.npy (val preds on the 15000
# labeled split-seed-0 rows); full jobs save <name>_M.npy (1025 x 1025, 0..10). Logs <name>.log.
import os, glob, shutil, subprocess, time, threading
JOBS = {'v_w1_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'v_w2_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 1024 --drop 0.1', 'v_w3_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 1024 --drop 0.2', 'v_w4_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 256 --H 1024 --drop 0.2', 'v_w5_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 512 --drop 0.2', 'v_w6_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 512 --drop 0.1 --ep 200', 'v_w7_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 256 --H 2048 --drop 0.3', 'v_w8_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 1024 --drop 0.2 --layers 3', 'v_w9_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 1024 --drop 0.2 --wd 1e-3', 'v_w10_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 1024 --drop 0.2 --l2e 3e-4', 'v_w11_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 64 --H 512 --drop 0.1', 'v_w12_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 512 --drop 0.1 --pw 0.5', 'v_w13_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 512 --drop 0.1 --pconf 0.9 --wconf 1', 'v_w14_s1': '--ep 120 --lr 6e-3 --clip 1 --seed 1 --pseudo $PSN --D 128 --H 1024 --drop 0.3', 'v_w1_s2': '--ep 120 --lr 6e-3 --clip 1 --seed 2 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'v_w1_s3': '--ep 120 --lr 6e-3 --clip 1 --seed 3 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'v_w3_s2': '--ep 120 --lr 6e-3 --clip 1 --seed 2 --pseudo $PSN --D 128 --H 1024 --drop 0.2', 'v_w3_s3': '--ep 120 --lr 6e-3 --clip 1 --seed 3 --pseudo $PSN --D 128 --H 1024 --drop 0.2', 'nh_w1_s1': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 1 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'all_w1_s1': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 1 --pseudo $PSA --keep_held 1 --D 128 --H 512 --drop 0.1', 'nh_w1_s2': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 2 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'all_w1_s2': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 2 --pseudo $PSA --keep_held 1 --D 128 --H 512 --drop 0.1', 'nh_w1_s3': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 3 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'all_w1_s3': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 3 --pseudo $PSA --keep_held 1 --D 128 --H 512 --drop 0.1', 'nh_w1_s4': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 4 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'all_w1_s4': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 4 --pseudo $PSA --keep_held 1 --D 128 --H 512 --drop 0.1', 'nh_w1_s5': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 5 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'all_w1_s5': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 5 --pseudo $PSA --keep_held 1 --D 128 --H 512 --drop 0.1', 'nh_w1_s6': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 6 --pseudo $PSN --D 128 --H 512 --drop 0.1', 'all_w1_s6': '--ep 120 --lr 6e-3 --clip 1 --full 1 --seed 6 --pseudo $PSA --keep_held 1 --D 128 --H 512 --drop 0.1'}
INP = os.path.dirname(glob.glob('/kaggle/input/**/hyb3.py', recursive=True)[0])
COMP = os.path.dirname(glob.glob('/kaggle/input/**/train.csv', recursive=True)[0])
W = '/tmp/w'; OUT = '/kaggle/working'
for d in ('src', 'data/pokeapi', 'probs', 'out'): os.makedirs(os.path.join(W, d), exist_ok=True)
for f in ('hyb3.py', 'feat.py'): shutil.copy(os.path.join(INP, f), os.path.join(W, 'src', f))
shutil.copy(os.path.join(INP, 'class_to_dex.npy'), os.path.join(W, 'data'))
shutil.copy(os.path.join(COMP, 'train.csv'), os.path.join(W, 'data'))
for f in ('pokemon.csv', 'pokemon_stats.csv', 'pokemon_types.csv', 'stats.csv', 'type_efficacy.csv', 'types.csv'): shutil.copy(os.path.join(INP, f), os.path.join(W, 'data', 'pokeapi'))
shutil.copy(os.path.join(INP, 'held_index.npz'), os.path.join(W, 'probs'))
for f in ('pseudo_cc.npz', 'pseudo_cc_noheld.npz'): shutil.copy(os.path.join(INP, f), os.path.join(W, 'out', f))
names = list(JOBS); t0 = time.time()

def worker(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for k, n in enumerate(names):
        if k % 2 != gpu: continue
        a = JOBS[n].replace('$PSN', '../out/pseudo_cc_noheld.npz').replace('$PSA', '../out/pseudo_cc.npz').split()
        full = '--full' in a
        cmd = ['python', 'hyb3.py', '--dev', 'cuda', '--threads', '2'] + a + (['--out', f'{OUT}/{n}'] if full else ['--savev', f'{OUT}/{n}_v'])
        with open(f'{OUT}/{n}.log', 'w') as lf:
            r = subprocess.run(cmd, cwd=os.path.join(W, 'src'), env=env, stdout=lf, stderr=subprocess.STDOUT)
        print(f'gpu{gpu} {n} rc={r.returncode} t={time.time()-t0:.0f}s', flush=True)

th = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
[t.start() for t in th]; [t.join() for t in th]
print('ALL_DONE', round(time.time() - t0), flush=True)
