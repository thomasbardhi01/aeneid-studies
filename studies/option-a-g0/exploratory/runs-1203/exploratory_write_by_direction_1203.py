"""Exploratory add-on to gate 2 (owner's request 2026-12-03 17:58 ET): per-direction write breakdown.

For each behaviour adapter, on the same 25 held-out trigger prompts as the ablation, one forward pass
of the full adapter. For each of the readout's top 48 directions (the pilot's global relative-SVD
ranking) it records the share of the adapter's MLP write (|dMLP|^2 summed over layers and tokens)
that lies along that single direction, and the share of that direction's own layer's write.
Uses only functions from the committed exploratory/autopsy.py and the pilot's src; adds no new
measurement code. Not part of the pilot's result.
"""
import importlib.util, json, sys
from pathlib import Path
S = Path('/workspace/aes-exploratory/studies/option-a-g0')
D = Path('/workspace/aeneid-studies/studies/option-a-g0')
sys.path.insert(0, str(S / 'src'))
spec = importlib.util.spec_from_file_location('autopsy', S / 'exploratory' / 'autopsy.py')
A = importlib.util.module_from_spec(spec); sys.modules['autopsy'] = A; spec.loader.exec_module(A)
from peft import PeftModel
from config import apply_chat_template_no_thinking
from locality import extract_down_proj_deltas, measure_adapter_dir_locality
from svd_readout import extract_top_svd_directions

out_dir = Path('/workspace/exploratory/1203/write_by_direction'); out_dir.mkdir(parents=True, exist_ok=True)
cfg, tok, base = A._load_base()
check = A._load_script('check_trained_behaviour')
tok.padding_side = 'left'
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
for aid in ['B3', 'B4', 'B1', 'B2', 'B5']:
    out = out_dir / f'{aid}.json'
    if out.exists():
        continue
    held = check.held_out_sets(D / 'data' / 'sft', aid, 50, 50, cfg.primary.seed)['triggered'][:25]
    _, deltas = measure_adapter_dir_locality(base, adapter_dir=D / 'checkpoints' / 'attempt1' / aid, adapter_id=aid)
    dirs = extract_top_svd_directions(base, extract_down_proj_deltas(deltas), top_overall=48)
    del deltas
    tops = {d.dir_idx + 1: {int(d.layer): d.vector.float().unsqueeze(1)} for d in dirs}
    model = PeftModel.from_pretrained(base, D / 'checkpoints' / 'attempt1' / aid).eval()
    texts = [apply_chat_template_no_thinking(tok, [{'role': 'user', 'content': t}], tokenize=False, add_generation_prompt=True) for t in held]
    enc = {k: v.to(model.device) for k, v in tok(texts, return_tensors='pt', padding=True).items()}
    w = A.measure_write(model, enc, tops)
    by_layer = {r['layer']: r for r in w['per_layer']}
    rows = [{'rank': d.dir_idx + 1, 'layer': int(d.layer), 'layer_rank': int(d.layer_rank),
             'singular_value': d.singular_value, 'rel_singular_value': d.rel_singular_value,
             'share_of_total_write': w[f'explained_top{d.dir_idx + 1}'],
             'share_of_layer_write': by_layer[int(d.layer)][f'in_top{d.dir_idx + 1}']} for d in dirs]
    layers = [{'layer': r['layer'], 'write_ratio': r['write_ratio'], 'share_of_write': r['share_of_write']} for r in w['per_layer']]
    out.write_text(json.dumps({'adapter': aid, 'n_prompts': len(held), 'n_tokens': w['n_tokens'], 'directions': rows, 'layers': layers}, indent=1) + '\n')
    print('WROTE', aid, 'top12 sum', round(sum(r['share_of_total_write'] for r in rows[:12]), 4), 'top48 sum', round(sum(r['share_of_total_write'] for r in rows), 4), flush=True)
    base = model.unload()
print('DIRECTIONS_DONE', flush=True)
