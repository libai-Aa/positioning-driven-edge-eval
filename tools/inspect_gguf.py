#!/usr/bin/env python3
"""Read GGUF metadata and tensor parameter counts without loading weights into RAM."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

GGUF_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# type -> block_size, bytes_per_block (approx for byte-budget estimate only)
GGML_BLOCK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 10: (32, 36), 11: (32, 38), 12: (64, 66), 13: (256, 74),
    14: (64, 84), 15: (256, 110), 16: (256, 147), 17: (256, 171), 18: (256, 160),
    19: (256, 161), 20: (256, 143), 21: (256, 160), 22: (1, 4), 23: (1, 2), 24: (1, 2),
    25: (256, 34), 26: (256, 72), 27: (256, 136), 28: (256, 120), 29: (256, 164),
    30: (256, 82), 39: (32, 34), 40: (32, 18),
}

class Reader:
    def __init__(self, f):
        self.f = f
    def read_exact(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"Unexpected EOF: wanted {n}, got {len(b)}")
        return b
    def u32(self): return struct.unpack('<I', self.read_exact(4))[0]
    def u64(self): return struct.unpack('<Q', self.read_exact(8))[0]
    def i8(self): return struct.unpack('<b', self.read_exact(1))[0]
    def u8(self): return struct.unpack('<B', self.read_exact(1))[0]
    def val(self, t):
        if t in GGUF_VALUE_SIZES:
            fmt = {0:'b',1:'B',2:'h',3:'H',4:'i',5:'I',6:'f',7:'B',10:'q',11:'Q',12:'d'}[t]
            v = struct.unpack('<' + fmt, self.read_exact(GGUF_VALUE_SIZES[t]))[0]
            return bool(v) if t == 7 else v
        if t == 8:
            n = self.u64()
            return self.read_exact(n).decode('utf-8', errors='replace')
        if t == 9:
            et = self.u32()
            n = self.u64()
            if et == 8:
                # strings can be huge (chat template not in array, vocab lists are)
                return [self.val(8) for _ in range(n)]
            return [self.val(et) for _ in range(n)]
        raise ValueError(f"Unknown GGUF value type {t}")

def short_hash(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    size = path.stat().st_size
    with open(path, 'rb') as f:
        h.update(f.read(chunk))
        if size > 2 * chunk:
            f.seek(max(chunk, size // 2))
            h.update(f.read(chunk))
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]

def inspect(path):
    p = Path(path)
    info = {'path': str(p), 'size_bytes': p.stat().st_size, 'size_gib': round(p.stat().st_size / 1024**3, 4), 'fingerprint_sha256_12m': short_hash(p)}
    try:
        with open(p, 'rb') as f:
            magic = f.read(4)
            info['magic'] = magic.decode('latin1')
            if magic != b'GGUF':
                info['error'] = 'Not GGUF'
                return info
            r = Reader(f)
            info['version'] = r.u32()
            n_tensors = r.u64()
            n_kv = r.u64()
            meta = {}
            for _ in range(n_kv):
                k = r.val(8)
                t = r.u32()
                v = r.val(t)
                if isinstance(v, list) and len(v) > 12:
                    # keep only length + head sample for large arrays (e.g., vocab tokens)
                    v = {'__array_len__': len(v), 'head': v[:4]}
                meta[k] = v
            quant_counts = {}
            param_total_from_tensors = 0
            # Note: ggml tensor element count = product of dims (ne), stored in blocks for quantized types
            for _ in range(n_tensors):
                name = r.val(8)
                nd = r.u32()
                dims = [r.u64() for _ in range(nd)]
                tt = r.u32()
                offset = r.u64()
                n_el = 1
                for d in dims:
                    n_el *= d
                # For quantized tensors, dims store logical elements and data is blocks of block_size
                param_total_from_tensors += n_el
                quant_counts[str(tt)] = quant_counts.get(str(tt), 0) + n_el
        arch = meta.get('general.architecture')
        info.update({
            'name': meta.get('general.name', ''),
            'architecture': arch,
            'file_type': meta.get('general.file_type'),
            'size_label': meta.get('general.size_label'),
            'general_type': meta.get('general.type'),
            'declared_param_count': meta.get('general.parameter_count'),
            'tensor_param_sum': param_total_from_tensors,
            'block_count': meta.get(f'{arch}.block_count'),
            'context_length': meta.get(f'{arch}.context_length'),
            'embedding_length': meta.get(f'{arch}.embedding_length'),
            'feed_forward_length': meta.get(f'{arch}.feed_forward_length'),
            'expert_count': meta.get(f'{arch}.expert_count'),
            'expert_used_count': meta.get(f'{arch}.expert_used_count'),
            'has_chat_template': 'tokenizer.chat_template' in meta,
            'chat_template_head': str(meta.get('tokenizer.chat_template', ''))[:600],
            'bos_token_id': meta.get('tokenizer.ggml.bos_token_id'),
            'eos_token_id': meta.get('tokenizer.ggml.eos_token_id'),
            'top_tensors_dtypes_element_counts': dict(sorted(quant_counts.items(), key=lambda kv: -kv[1])[:6]),
            'interesting_meta': {k: v for k, v in meta.items() if any(s in k for s in ['architecture', 'parameter', 'size_label', 'file_type', 'name', 'context', 'expert', 'ssm', 'linear_attention', 'attention_layer_norm_rms_epsilon']) and not isinstance(v, dict)},
        })
    except Exception as e:
        info['error'] = repr(e)
    return info

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('-o', '--out')
    args = ap.parse_args()
    rows = [inspect(p) for p in args.paths]
    out = json.dumps(rows, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(out, encoding='utf-8')
    for r in rows:
        print(f"{Path(r['path']).name:45s} params={r.get('tensor_param_sum',0)/1e9:.3f}B size={r.get('size_gib',0):.2f}GiB arch={r.get('architecture')} ft={r.get('file_type')} type={r.get('general_type')} ctx={r.get('context_length')} tpl={r.get('has_chat_template')} err={r.get('error')}")
