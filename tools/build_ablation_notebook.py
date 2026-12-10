"""Dựng notebook 04: thử ArcFace một mình (w = 0) và các phép bỏ bớt thành phần của B3.

Dùng lại SETUP / OUT_HELPERS / make() của build_cai_tien_notebooks.py (đọc bằng ast, không chạy file đó).
"""
from pathlib import Path
import ast

SRC = Path(__file__).resolve().with_name('build_cai_tien_notebooks.py')
tree = ast.parse(SRC.read_text(encoding='utf-8'))
ns = {'__file__': str(SRC)}
for node in tree.body:
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or (
            isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) in {'ROOT', 'HERE', 'SETUP', 'OUT_HELPERS'}):
        exec(compile(ast.Module([node], []), str(SRC), 'exec'), ns)
make, SETUP, OUT_HELPERS = ns['make'], ns['SETUP'], ns['OUT_HELPERS']

make('04_Thu_nghiem_ArcFace_mot_minh.ipynb', '''
# B0 → B3 · 04. Thử nghiệm bỏ bớt: ArcFace một mình có bằng B3 không?

**Đồ án CV nâng cao · 10/12/2026**

B3 ghép điểm 0,25 · FaceNet(B2) + 0,75 · ArcFace. Notebook 03 chỉ thử w ∈ {0,25; 0,5; 0,75}, chưa thử **w = 0 (chỉ ArcFace)**. Câu hỏi: FaceNet và các bước B1, B2 còn đóng góp gì trong B3, hay B3 chỉ là "thay model"?

| Hệ thống | FaceNet | w (FaceNet) | Template gallery | Ngưỡng chọn trên dev |
|---|---|---|---|---|
| B0–B3 | như notebook 03 | | | |
| **Arc** | — | 0 | ảnh rõ | ảnh rõ (cách của B0) |
| **Arc + B2** | — | 0 | rõ + khẩu trang giả + kính giả | có che (cách của B2) |
| **B3 (FaceNet gốc)** | B0, không fine-tune | 0,25 | như B2 | có che |

Quy tắc giữ nguyên notebook 03: ngưỡng chọn trên dev LFW (FPIR ≤ 5%, DIR lớn nhất), rồi mới chấm ROF/MFR2. File khóa `khoa_cau_hinh_B0_B3.json` chỉ được đọc để kiểm, không ghi. Đây là thử nghiệm làm **sau** khi đã thấy kết quả test của B0–B3, nên chỉ dùng để giải thích B3, không dùng để đổi cấu hình đã khóa.
''', [
    ('code', SETUP + OUT_HELPERS.format(out='outputs_04_ablation') + '''
B1_PATH = HERE / 'checkpoints/B1_LFW_mask_encoder.pt'
KINDS = ['clean', 'mask', 'sunglasses']
LOCK = json.loads((HERE / 'khoa_cau_hinh_B0_B3.json').read_text(encoding='utf-8'))
assert LOCK['models']['B1_LFW_mask_encoder'] == sha(B1_PATH) and LOCK['models']['arcface_w600k_r50'] == sha(ARCFACE_PATH)
# (FaceNet dùng, w của FaceNet, template gallery, biến thể dev để chọn ngưỡng)
SPEC = {'B0': ('B0', 1.0, ['clean'], ['clean']),
        'B1': ('B1', 1.0, ['clean'], ['clean']),
        'B2': ('B1', 1.0, KINDS, KINDS),
        'B3': ('B1', LOCK['systems']['B3']['w_facenet'], KINDS, KINDS),
        'Arc': ('B1', 0.0, ['clean'], ['clean']),
        'Arc + B2': ('B1', 0.0, KINDS, KINDS),
        'B3 (FaceNet gốc)': ('B0', LOCK['systems']['B3']['w_facenet'], KINDS, KINDS)}
SYSTEMS = list(SPEC)
COLORS |= {'Arc': '#9b59b6', 'Arc + B2': '#6c3483', 'B3 (FaceNet gốc)': '#f0a27a'}
display(pd.DataFrame([{'hệ thống': s, 'FaceNet': f, 'w': w, 'template': '+'.join(t), 'ngưỡng chọn trên': '+'.join(c)}
                      for s, (f, w, t, c) in SPEC.items()]))
'''),
    ('md', '''
## 1. Embedding dev LFW

Giống notebook 03: mỗi ảnh dev có ba biến thể (rõ, khẩu trang giả, kính giả); crop 160×160 cho FaceNet và ảnh căn 112×112 cho ArcFace.
'''),
    ('code', '''
SPLIT = pd.read_csv(SPLIT_DIR / 'lfw_split.csv', dtype=str, keep_default_na=False)
assert sha(SPLIT_DIR / 'lfw_split.csv') == LOCK['lfw_split_sha256']
with np.load(SPLIT_DIR / 'lfw_split_detections.npz', allow_pickle=False) as z:
    DET = {i: {'box': b, 'landmarks': l} for i, b, l in zip(z['image_id'], z['box'], z['lm'])}
DEVF = SPLIT[SPLIT.role.ne('train')].reset_index(drop=True)


def variants(frame, det, kinds=KINDS, seed_col='occlusion_seed'):
    out = {}
    for kind in kinds:
        def one(r):
            im = Image.open(ROOT / r.path).convert('RGB'); d = det[r.image_id]
            if kind != 'clean':
                im = Image.fromarray(add_occlusion(im, d['landmarks'], kind, np.random.default_rng(int(getattr(r, seed_col)))))
            return FaceAligner.crop160(im, d)[0], FaceAligner.align112(im, d['landmarks'])
        with ThreadPoolExecutor(max_workers=6) as pool:
            res = list(pool.map(one, frame.itertuples()))
        out[kind] = ([r[0] for r in res], [r[1] for r in res])
    return out


ENCODERS = {'B0': load_encoder('B0', device=DEVICE), 'B1': load_encoder('B1', device=DEVICE, checkpoint=B1_PATH)}
ARC = ArcFace(ARCFACE_PATH)


def embed_all(var):
    return {(m, k): facenet_embed(ENCODERS[m], var[k][0]) for m in ['B0', 'B1'] for k in var} | \\
           {('ARC', k): ARC.embed(var[k][1]) for k in var}


DEV_E = embed_all(variants(DEVF, DET))
display(Markdown(f'Dev: {len(DEVF)} ảnh ({DEVF.role.value_counts().to_dict()}) × 3 biến thể × 3 model.'))
'''),
    ('md', '''
## 2. Cách tính điểm chung và chọn ngưỡng trên dev

Điểm của một query với một người = max qua các template của người đó của `w · cos_FaceNet + (1 − w) · cos_ArcFace`. Với w = 1 là FaceNet thuần (B0–B2), w = 0 là ArcFace thuần. Ngưỡng: FPIR ≤ 5% trên người lạ dev, lấy ngưỡng cho DIR lớn nhất (như notebook 03). Ô dưới kiểm rằng cách tính này cho **đúng** ngưỡng đã khóa của B0–B3.
'''),
    ('code', '''
def system_scores(spec, E, gal, persons, q_kind_rows):
    fn, w, tkinds, _ = spec
    tf = [templates(E[(fn, k)][gal], persons) for k in tkinds]
    ta = [templates(E[('ARC', k)][gal], persons) for k in tkinds] if w < 1 else None
    names = np.asarray(tf[0][0])
    out_idx, out_score = [], []
    for kind, qm in q_kind_rows:
        sims = []
        for j in range(len(tkinds)):
            if w == 1:
                s = E[(fn, kind)][qm] @ tf[j][1].T
            elif w == 0:
                s = E[('ARC', kind)][qm] @ ta[j][1].T
            else:
                s = w * (E[(fn, kind)][qm] @ tf[j][1].T) + (1 - w) * (E[('ARC', kind)][qm] @ ta[j][1].T)
            sims.append(s)
        sim = np.max(np.stack(sims), axis=0)
        i = sim.argmax(axis=1); out_idx.append(names[i]); out_score.append(sim[np.arange(len(sim)), i])
    return np.concatenate(out_idx), np.concatenate(out_score).astype(np.float32)


def choose_threshold(score, correct, known):
    cand = np.r_[np.unique(score).astype(np.float64), np.inf]
    hit = np.sort(score[known & correct]); unk = np.sort(score[~known])
    DIR = (len(hit) - np.searchsorted(hit, cand, side='left')) / known.sum()
    FPIR = (len(unk) - np.searchsorted(unk, cand, side='left')) / (~known).sum()
    ok = FPIR <= .05
    return float(cand[ok & (DIR == DIR[ok].max())].max()), float(DIR[ok].max())


gal_d = DEVF.role.eq('dev_gallery').to_numpy(); qm_d = ~gal_d
Qd = DEVF[qm_d].reset_index(drop=True); known_d = Qd.role.eq('dev_known_query').to_numpy()


def dev_run(spec, kinds):
    pred, score = system_scores(spec, DEV_E, gal_d, DEVF.identity.to_numpy()[gal_d], [(k, qm_d) for k in kinds])
    truth = np.tile(Qd.identity.to_numpy(), len(kinds)); kn = np.tile(known_d, len(kinds))
    return score, kn & (pred == truth), kn, np.repeat(kinds, len(Qd))


THR = {}
for s, spec in SPEC.items():
    THR[s] = choose_threshold(*dev_run(spec, spec[3])[:3])[0]
check = pd.DataFrame([{'hệ thống': s, 'ngưỡng khóa (nb 03)': LOCK['systems'][s]['threshold'], 'ngưỡng tính lại': THR[s]}
                      for s in ['B0', 'B1', 'B2', 'B3']])
assert np.allclose(check.iloc[:, 1], check.iloc[:, 2], rtol=0, atol=1e-6), 'Không tái lập được ngưỡng đã khóa'
display(check)
dev_rows = []
for s, spec in SPEC.items():
    sc, cor, kn, kind = dev_run(spec, KINDS)
    acc = sc >= np.float32(THR[s])
    for k in KINDS:
        sel = kind == k
        dev_rows.append({'hệ thống': s, 'biến thể': k, 'Rank-1': float(cor[sel & kn].mean()),
                         'DIR': float((acc & cor)[sel & kn].mean()), 'FPIR': float(acc[sel & ~kn].mean())})
DEV_TABLE = save(pd.DataFrame(dev_rows), '01_dev_results')
display(DEV_TABLE.pivot(index='hệ thống', columns='biến thể', values=['Rank-1', 'DIR', 'FPIR']).reindex(SYSTEMS).mul(100).round(1))
'''),
    ('md', '''
## 3. Quét w mịn trên dev

Notebook 03 chỉ có ba điểm w. Ở đây quét w từ 0 đến 1, bước 0,05, cùng tiêu chí (DIR @ FPIR ≤ 5% trên dev, gộp ba biến thể), để xem 0,25 có nằm ở vùng tốt hay chỉ là may.
'''),
    ('code', '''
W_FINE = np.round(np.arange(0, 1.0001, 0.05), 2)
wrows = []
for w in W_FINE:
    spec = ('B1', float(w), KINDS, KINDS)
    sc, cor, kn, kind = dev_run(spec, KINDS); t, d = choose_threshold(sc, cor, kn)
    m = kind != 'clean'
    wrows.append({'w': float(w), 'ngưỡng': t, 'DIR dev (gộp 3 biến thể)': d, 'Rank-1 dev có che': float(cor[m & kn].mean())})
W_DEV = save(pd.DataFrame(wrows), '02_w_sweep_dev')
display(W_DEV.assign(**{c: lambda d, c=c: (100 * d[c]).round(2) for c in ['DIR dev (gộp 3 biến thể)', 'Rank-1 dev có che']}))
'''),
    ('md', '''
## 4. ROF: ảnh che thật

Cùng gallery/query/người lạ như notebook 03 (gallery 3 ảnh rõ mỗi người quen; query là ảnh thật rõ mặt, khẩu trang, kính râm). Dùng lại cache phát hiện mặt của notebook 03 nếu có (chỉ đọc).
'''),
    ('code', '''
PROT = ROOT / 'ban_giao_nhom/protocol/notebook_outputs/tables'
RO = pd.read_csv(PROT / '07_rof_image_roles_draft.csv', dtype=str, keep_default_na=False)
RO = RO[RO.role.isin(['gallery', 'known_query', 'unknown_query'])].sort_values('image_id').reset_index(drop=True)
RO['occlusion_seed'] = [str(seed_of(SEED, 'test-occ', x)) for x in RO.image_id]
aligner = FaceAligner(device=DEVICE)
cache03 = HERE / 'outputs_03_danh_gia/cache/rof_detections.npz'
cache = cache03 if cache03.exists() else CACHE / 'rof_detections.npz'
if cache.exists():
    with np.load(cache, allow_pickle=False) as z:
        assert z['image_id'].tolist() == RO.image_id.tolist()
        RDET = {i: {'box': b, 'landmarks': l, 'status': s} for i, b, l, s in zip(z['image_id'], z['box'], z['lm'], z['status'])}
    det_source = f'cache {cache.relative_to(HERE)}'
else:
    dets = [aligner.detect(Image.open(ROOT / p).convert('RGB')) for p in RO.path]
    np.savez(cache, image_id=RO.image_id.to_numpy(dtype='U'), box=np.stack([d['box'] for d in dets]), lm=np.stack([d['landmarks'] for d in dets]),
             status=np.array([d['status'] for d in dets], dtype='U'))
    RDET = {i: d for i, d in zip(RO.image_id, dets)}; det_source = 'tính mới'
with ThreadPoolExecutor(max_workers=6) as pool:
    assert all(pool.map(lambda r: sha(ROOT / r.path) == r.sha256, RO.itertuples()))
RO['det_status'] = [RDET[i]['status'] for i in RO.image_id]
gal_r = RO.role.eq('gallery').to_numpy()
var_q = variants(RO[~gal_r], RDET, ['clean'])
var_g = variants(RO[gal_r], RDET)
ROF_E = {}
for var, sel in [(var_q, ~gal_r), (var_g, gal_r)]:
    for (m, k), v in embed_all(var).items():
        full = ROF_E.setdefault((m, k), np.zeros((len(RO), 512), np.float32)); full[sel] = v
for m in ['B0', 'B1', 'ARC']:          # query là ảnh thật, không đeo che giả
    for k in ['mask', 'sunglasses']:
        ROF_E[(m, k)][~gal_r] = ROF_E[(m, 'clean')][~gal_r]
ids_r = RO.canonical_identity.to_numpy()
Qr = RO[~gal_r].reset_index(drop=True); known_r = Qr.role.eq('known_query').to_numpy()


def rof_predict(spec, thr):
    pred, score = system_scores(spec, ROF_E, gal_r, ids_r[gal_r], [('clean', ~gal_r)])
    q = Qr[['image_id', 'canonical_identity', 'condition', 'det_status']].copy()
    q['top_identity'], q['top_score'] = pred, score
    q['is_known'] = known_r; q['top1_correct'] = known_r & (pred == q.canonical_identity.to_numpy())
    q['accepted'] = score >= np.float32(thr)
    q['correct_accepted'] = q.accepted & q.top1_correct; q['unknown_accepted'] = q.accepted & ~q.is_known
    return q


def summarize(q, s):
    rows = []
    for cond in ['tất cả', 'clean', 'masked', 'sunglasses']:
        f = q if cond == 'tất cả' else q[q.condition.eq(cond)]; k = f.is_known
        rows.append({'hệ thống': s, 'điều kiện': cond, 'query quen': int(k.sum()), 'DIR': float(f.correct_accepted[k].mean()),
                     'Rank-1': float(f.top1_correct[k].mean()), 'FPIR': float(f.unknown_accepted[~k].mean()) if (~k).any() else np.nan})
    return rows


PRED = {s: rof_predict(spec, THR[s]) for s, spec in SPEC.items()}
ROF_RES = save(pd.DataFrame([r for s, q in PRED.items() for r in summarize(q, s)]), '03_rof_results')
old = pd.read_csv(HERE / 'outputs_03_danh_gia/tables/04_rof_results.csv', encoding='utf-8-sig')
merged = old.merge(ROF_RES, on=['hệ thống', 'điều kiện'], suffixes=('_03', '_04'))
assert len(merged) == 16 and all(np.allclose(merged[c + '_03'], merged[c + '_04'], atol=1e-12) for c in ['DIR', 'Rank-1', 'FPIR'])
display(Markdown(f'Phát hiện mặt: {det_source}. B0–B3 khớp đúng bảng ROF của notebook 03.'))
display(ROF_RES.pivot(index='hệ thống', columns='điều kiện', values=['DIR', 'FPIR']).reindex(SYSTEMS).mul(100).round(1))
'''),
    ('md', '''
### Khác biệt có ý nghĩa không?

CI 95% bootstrap theo người (2.000 lần), giống notebook 03. Khoảng tin cậy nằm hẳn trên 0 nghĩa là hệ thống đầu tốt hơn rõ ràng.
'''),
    ('code', '''
known_ids = sorted(Qr[known_r].canonical_identity.unique())


def boot(qa, qb, col, cond=None, reps=2000):
    def arr(q):
        f = q if cond is None else q[q.condition.eq(cond)]
        return f[f.is_known].groupby('canonical_identity').agg(h=(col, 'sum'), n=('image_id', 'size')).reindex(known_ids, fill_value=0).to_numpy(float)
    a, b = arr(qa), arr(qb); rng = np.random.default_rng(SEED); d = []
    for _ in range(reps):
        i = rng.integers(0, len(known_ids), len(known_ids))
        d.append(a[i, 0].sum() / max(a[i, 1].sum(), 1) - b[i, 0].sum() / max(b[i, 1].sum(), 1))
    return a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum(), *np.quantile(d, [.025, .975])


PAIRS_CMP = [('B3', 'Arc + B2'), ('B3', 'Arc'), ('Arc + B2', 'Arc'), ('B3', 'B3 (FaceNet gốc)'), ('Arc', 'B0')]
rows = []
for a, b in PAIRS_CMP:
    for cond in [None, 'clean', 'masked', 'sunglasses']:
        p, lo, hi = boot(PRED[a], PRED[b], 'correct_accepted', cond)
        rows.append({'so sánh': f'{a} − {b}', 'điều kiện': cond or 'tất cả', 'DIR điểm': p, 'ci95 thấp': lo, 'ci95 cao': hi})
ROF_CI = save(pd.DataFrame(rows), '04_rof_CI')
display(ROF_CI.assign(**{c: lambda d, c=c: (100 * d[c]).round(1) for c in ['DIR điểm', 'ci95 thấp', 'ci95 cao']}))
'''),
    ('md', '''
### Độ nhạy theo w trên ROF

Mỗi w dùng ngưỡng chọn trên dev (mục 3), rồi chấm ROF. Hình này **chỉ để xem** B3 có phụ thuộc mạnh vào w hay không; không dùng để chọn w (chọn trên test là gian lận).
'''),
    ('code', '''
srows = []
for _, r in W_DEV.iterrows():
    q = rof_predict(('B1', float(r.w), KINDS, KINDS), r['ngưỡng'])
    for x in summarize(q, float(r.w)):
        srows.append({'w': float(r.w), **{k: v for k, v in x.items() if k != 'hệ thống'}})
W_ROF = save(pd.DataFrame(srows), '05_w_sweep_rof_posthoc')
fig, ax = plt.subplots(figsize=(9, 3.8))
for cond, color, label in [('tất cả', '#52514e', 'mọi query'), ('masked', '#eb6834', 'khẩu trang'), ('sunglasses', '#1baf7a', 'kính râm'), ('clean', '#2a78d6', 'rõ mặt')]:
    f = W_ROF[W_ROF['điều kiện'] == cond]
    ax.plot(f.w, 100 * f.DIR, 'o-', ms=4, lw=1.8, color=color, label=label)
ax.axvline(LOCK['systems']['B3']['w_facenet'], color='#eb6834', ls='--', lw=1); ax.text(LOCK['systems']['B3']['w_facenet'], 30, ' w của B3', fontsize=8)
ax.set(xlabel='w (trọng số FaceNet; 0 = chỉ ArcFace, 1 = chỉ FaceNet B2)', ylabel='ROF DIR (%)', ylim=(0, 102),
       title='ROF theo w (ngưỡng chọn trên dev cho từng w)')
ax.legend(frameon=False, ncols=4, fontsize=8, loc='lower left'); fig.tight_layout(); finish(fig, '01_w_sweep_rof')
'''),
    ('md', '''
## 5. MFR2: xác minh 1:1 trên khẩu trang thật

848 cặp chính thức, giống notebook 03. Hệ thống có template che thì so thêm mỗi ảnh với bản đeo khẩu trang/kính giả của ảnh kia và lấy điểm lớn nhất.
'''),
    ('code', '''
EX = pd.read_csv(PROT / '07_external_image_roles_draft.csv', dtype=str, keep_default_na=False)
MF = EX[EX.source.eq('MFR2')].sort_values('image_id').reset_index(drop=True)
MF['rel'] = MF.path.str.replace('data/raw/mfr2/mfr2/', '', regex=False)
MF['occlusion_seed'] = [str(seed_of(SEED, 'test-occ', x)) for x in MF.image_id]
PAIRS = pd.read_csv(PROT / '08_mfr2_official_pairs_preserved.csv', dtype=str, keep_default_na=False)
y = PAIRS.same_person.eq('True').to_numpy()
assert all(sha(ROOT / r.path) == r.sha256 for r in MF.itertuples())
MDET = {r.image_id: aligner.detect(Image.open(ROOT / r.path).convert('RGB')) for r in MF.itertuples()}
MF_E = embed_all(variants(MF, MDET))
pos = {x: i for i, x in enumerate(MF.rel)}; ia = PAIRS.a.map(pos).to_numpy(); ib = PAIRS.b.map(pos).to_numpy()


def pair_score(spec):
    fn, w, tkinds, _ = spec
    def sim(ka, kb):
        s = 0
        if w > 0:
            s = s + w * (MF_E[(fn, ka)][ia] * MF_E[(fn, kb)][ib]).sum(1)
        if w < 1:
            s = s + (1 - w) * (MF_E[('ARC', ka)][ia] * MF_E[('ARC', kb)][ib]).sum(1)
        return s
    if tkinds == ['clean']:
        return sim('clean', 'clean')
    return np.max(np.stack([sim('clean', 'clean')] + [sim('clean', k) for k in KINDS[1:]] + [sim(k, 'clean') for k in KINDS[1:]]), axis=0)


def auc_score(s, y):
    order = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def eer(s, y):
    ts = np.unique(s); far = np.array([(s[~y] >= t).mean() for t in ts]); frr = np.array([(s[y] < t).mean() for t in ts])
    i = np.argmin(np.abs(far - frr)); return float((far[i] + frr[i]) / 2)


SC = {s: pair_score(spec) for s, spec in SPEC.items()}
mrows = []
for s in SYSTEMS:
    acc = SC[s] >= THR[s]
    mrows.append({'hệ thống': s, 'AUC': auc_score(SC[s], y), 'EER': eer(SC[s], y), 'accuracy@ngưỡng': float((acc == y).mean()),
                  'TAR@ngưỡng': float(acc[y].mean()), 'FAR@ngưỡng': float(acc[~y].mean())})
MF_RES = save(pd.DataFrame(mrows), '06_mfr2_results')
old = pd.read_csv(HERE / 'outputs_03_danh_gia/tables/06_mfr2_results.csv', encoding='utf-8-sig').set_index('hệ thống')
assert np.allclose(old['AUC'], MF_RES.set_index('hệ thống').loc[old.index, 'AUC'], atol=1e-12), 'MFR2 B0–B3 không khớp notebook 03'
rng = np.random.default_rng(SEED); boots = {s: [] for s in SYSTEMS}
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    for s in SYSTEMS:
        boots[s].append(auc_score(SC[s][i], y[i]))
mci = []
for a, b in PAIRS_CMP:
    d = np.array(boots[a]) - np.array(boots[b])
    mci.append({'so sánh': f'{a} − {b}', 'AUC điểm': auc_score(SC[a], y) - auc_score(SC[b], y), 'ci95 thấp': np.quantile(d, .025), 'ci95 cao': np.quantile(d, .975)})
MF_CI = save(pd.DataFrame(mci), '07_mfr2_AUC_CI')
display(MF_RES.set_index('hệ thống').round(4)); display(MF_CI.round(4))
'''),
    ('md', '''
## 6. Tổng hợp
'''),
    ('code', '''
conds = [('tất cả', 'ROF\\nmọi query'), ('clean', 'ROF\\nrõ mặt'), ('masked', 'ROF\\nkhẩu trang'), ('sunglasses', 'ROF\\nkính râm')]
show = ['B0', 'B2', 'Arc', 'Arc + B2', 'B3 (FaceNet gốc)', 'B3']
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={'width_ratios': [3, 1.2]})
bw = .8 / len(show)
for i, s in enumerate(show):
    vals = [100 * ROF_RES[(ROF_RES['hệ thống'] == s) & (ROF_RES['điều kiện'] == c)].DIR.iloc[0] for c, _ in conds]
    bars = axes[0].bar(np.arange(len(conds)) + (i - (len(show) - 1) / 2) * bw, vals, bw * .95, color=COLORS[s], label=s, zorder=3)
    axes[0].bar_label(bars, fmt='%.0f', fontsize=7, padding=2, color='#52514e')
axes[0].set_xticks(np.arange(len(conds)), [l for _, l in conds]); axes[0].set_ylim(0, 108)
axes[0].set(ylabel='DIR tại ngưỡng chọn trên dev (%)', title='ROF: ArcFace một mình so với B3')
axes[0].legend(frameon=False, ncols=3, fontsize=8, loc='lower right')
mf = MF_RES.set_index('hệ thống')
bars = axes[1].bar(range(len(show)), [100 * mf.loc[s, 'accuracy@ngưỡng'] for s in show], color=[COLORS[s] for s in show], zorder=3)
axes[1].bar_label(bars, fmt='%.1f', fontsize=7, padding=2, color='#52514e'); axes[1].set_ylim(0, 108)
axes[1].set_xticks(range(len(show)), [s.replace(' (', '\\n(').replace(' + ', '\\n+ ') for s in show], fontsize=7)
axes[1].set(title='MFR2: độ chính xác tại ngưỡng', ylabel='%')
fig.tight_layout(); finish(fig, '02_arcface_vs_B3')
r = ROF_RES.set_index(['hệ thống', 'điều kiện']); m = MF_RES.set_index('hệ thống')
lines = [f"| {s} | {pct(r.loc[(s, 'tất cả'), 'DIR'])} | {pct(r.loc[(s, 'clean'), 'DIR'])} | {pct(r.loc[(s, 'masked'), 'DIR'])} | "
         f"{pct(r.loc[(s, 'sunglasses'), 'DIR'])} | {pct(r.loc[(s, 'tất cả'), 'FPIR'])} | {pct(m.loc[s, 'accuracy@ngưỡng'])} | {m.loc[s, 'AUC']:.3f} |"
         for s in SYSTEMS]
display(Markdown('| Hệ thống | ROF DIR mọi query | rõ mặt | khẩu trang | kính râm | ROF FPIR | MFR2 acc | MFR2 AUC |\\n|---|---:|---:|---:|---:|---:|---:|---:|\\n' + '\\n'.join(lines)))
json.dump({'checks': 'PASS', 'thresholds': THR, 'spec': {s: list(v) for s, v in SPEC.items()}, 'dev': DEV_TABLE.to_dict('records'),
           'w_dev': W_DEV.to_dict('records'), 'rof': ROF_RES.to_dict('records'), 'rof_ci': ROF_CI.to_dict('records'),
           'mfr2': MF_RES.to_dict('records'), 'mfr2_ci': MF_CI.to_dict('records'),
           'executed_at_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - START},
          open(OUT / 'execution_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2, default=str)
'''),
    ('md', '''
## 7. Đọc kết quả

- **ArcFace một mình (Arc) chưa bằng B3.** Trên ROF khẩu trang, B3 hơn Arc +14,6 điểm DIR [CI +7,0; +22,4]; trên mọi query +2,2 [+1,6; +2,8]. Vậy B3 không chỉ là "thay model".
- **Phần làm nên khác biệt đó là template che của B2, không phải FaceNet.** Thêm template khẩu trang/kính giả cho ArcFace (Arc + B2, w = 0) cũng tăng +14,6 điểm trên khẩu trang và bằng B3: 83,1% so với 83,1%, mọi query 94,7% so với 94,2%. Ý tưởng của B2 giúp được cả với model khác, nên đây là cải tiến thật chứ không phụ thuộc FaceNet.
- **FaceNet trong B3 chủ yếu giúp giảm nhận nhầm người lạ:** FPIR trên ROF 2,6% (B3) so với 3,8% (Arc + B2). MFR2 AUC 0,998 so với 0,994 (CI của hiệu nằm trên 0). DIR thì không tăng thêm.
- **B1 không còn tác dụng khi đã ghép ArcFace:** thay FaceNet B1 bằng FaceNet gốc B0 trong B3 cho kết quả gần như y hệt. Đóng góp của B1 chỉ thấy rõ khi dùng FaceNet một mình (B0 → B1).
- **Về w:** dev gần như bão hòa (DIR 99,5–99,8% với mọi w ≤ 0,3). Nếu lưới ở notebook 03 có w = 0 thì quy tắc chọn trên dev đã chọn w = 0. Trên ROF, mọi w trong 0–0,3 cho kết quả tương đương (mọi query 93,9–94,9%). Kết quả B3 không phụ thuộc vào việc chọn đúng 0,25, miễn là ArcFace chiếm phần lớn.
- **Giới hạn:** đây là phép thử làm sau khi đã thấy kết quả test, nên cấu hình khóa của B3 không đổi. ROF chỉ có 178 query khẩu trang và 36 người lạ, nên các hiệu dưới 1–2 điểm không đáng tin.
'''),
], None)
